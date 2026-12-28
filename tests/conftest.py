# Typer paints colour codes into `--help` output whenever GITHUB_ACTIONS, FORCE_COLOR or PY_COLORS is
# set (typer/rich_utils.py FORCE_TERMINAL). On GitHub Actions that turned every plain-text help
# golden red while the same suite passed locally. The suite renders help the way a pipe sees it,
# everywhere; this must run before anything imports typer.
import os

os.environ.setdefault("_TYPER_FORCE_DISABLE_TERMINAL", "1")

import errno
import ipaddress
import logging
import socket
import sys
import pytest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from localharness.config.models import AgentConfig, OrgConfig
from localharness.core.bus import EventBus
from localharness.core.events import ScenarioCompleted
from localharness.bench.runner import resolve_run_path
from localharness.memory.sqlite import MemoryStore
from localharness.provider.autosense import GpuReading


@pytest.fixture
def default_sigint():
    """Skip a test that sends itself a real SIGINT unless the process holds Python's default handler."""
    import signal
    import sys

    if sys.platform == "win32":
        pytest.skip("POSIX signals")
    if signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        pytest.skip("SIGINT is not the default handler (an ignored launch, or an earlier test leaked one)")


@pytest.fixture(autouse=True)
def _isolate_memory_logger():
    """#20: the interactive REPL routes the memory subsystem's logs, and the context manager's, to a file via
    start_cmd._route_memory_logs_to_file and _route_context_logs — a deliberate mutation of the shared
    'localharness.memory' and 'localharness.agent.context' loggers (file handler, level; memory also
    propagate=False). Tests that drive the real _start_async trip that mutation; without isolation it
    leaks into later caplog-based tests. Snapshot and restore the loggers around every test."""
    loggers = [logging.getLogger(n) for n in ("localharness.memory", "localharness.agent.context")]
    saved = [(lg.handlers[:], lg.level, lg.propagate) for lg in loggers]
    try:
        yield
    finally:
        for lg, (handlers, level, propagate) in zip(loggers, saved):
            for h in lg.handlers[:]:
                if h not in handlers:
                    h.close()  # release the tmp log fd a _start_async drive opened
            lg.handlers[:] = handlers
            lg.setLevel(level)
            lg.propagate = propagate


@pytest.fixture(autouse=True)
def _restore_prompt_toolkit_key_table():
    """Spec 21 §10: prompt_toolkit's key table is process-wide. `install_wire_sequences()` writes two
    Shift+Enter encodings into `ANSI_SEQUENCES` (and clears the vt100 parser's prefix cache), so an
    install in one test must not reach the next, and the premise test must see prompt_toolkit's own
    table. Snapshot the dict, and after the test put it back IN PLACE (vt100_parser imported the same
    dict object, so rebinding would restore nothing it reads) and clear the cache again."""
    from prompt_toolkit.input import vt100_parser
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES

    snapshot = dict(ANSI_SEQUENCES)
    try:
        yield
    finally:
        if ANSI_SEQUENCES != snapshot:
            ANSI_SEQUENCES.clear()
            ANSI_SEQUENCES.update(snapshot)
            cache = getattr(vt100_parser, "_IS_PREFIX_OF_LONGER_MATCH_CACHE", None)
            if cache is not None:
                cache.clear()


@pytest.fixture(autouse=True)
def _embedding_model_cached(request, monkeypatch):
    """47-06: memory is a bundled plugin, so every `doctor` run now carries its `memory-embedding`
    row — and under the suite's fake HOME the Hugging Face cache is empty, so a doctor test that
    pins a healthy install would read a failure that is about the sandbox, not the code. Treat the
    model as cached suite-wide; the check's own behaviour (missing package, missing model, present)
    is tested against a real cache lookup in test_memory_plugin_doctor.py and test_memory_setup_step.py,
    which opt out here."""
    if request.module.__name__.endswith(("test_memory_plugin_doctor", "test_memory_setup_step")):
        yield
        return
    from localharness.memory import plugin as _mem_plugin
    from localharness.plugins.api import Check

    monkeypatch.setattr(_mem_plugin, "_embedding_check", lambda model: Check(
        name="memory-embedding", status="pass", detail=f"embedding model {model} is in the local cache"))
    yield


@pytest.fixture(autouse=True)
def _no_model_download(monkeypatch):
    """No test downloads a model. Memory's engine fetches a missing embedding model with
    `huggingface_hub.snapshot_download` (R24), and under the suite's fake HOME every model is missing:
    a test that reached it with a stand-in loader once pulled the real 1.2 GB model. A test that means
    to exercise the download patches it itself."""
    def refuse(repo_id, *args, **kwargs):
        raise RuntimeError(f"a test tried to download {repo_id} from the Hugging Face hub")

    monkeypatch.setattr("huggingface_hub.snapshot_download", refuse)


@pytest.fixture(autouse=True)
def _no_hub_calls(monkeypatch):
    """No test reaches the Hugging Face hub for a file or its metadata; a test that means to exercise
    the call patches it itself."""
    def refuse(name):
        def call(*args, **kwargs):
            raise RuntimeError(f"a test tried to call {name} on the Hugging Face hub")
        return call

    monkeypatch.setattr("huggingface_hub.hf_hub_download", refuse("hf_hub_download"))
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", refuse("HfApi.model_info"))
    monkeypatch.setattr("huggingface_hub.HfApi.get_paths_info", refuse("HfApi.get_paths_info"))


@pytest.fixture(autouse=True)
def _no_installer_spawn(monkeypatch):
    """No test spawns pip or uv through asyncio: any argv holding an `install` element raises, every
    other child (git, bash, a tool's own) runs for real. A test that installs a fake replaces this."""
    import asyncio

    real = asyncio.create_subprocess_exec

    async def guarded(*args, **kwargs):
        if "install" in map(str, args):
            raise AssertionError(f"spawned an installer {args}")
        return await real(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", guarded)


@pytest.fixture(autouse=True)
def _no_real_hf_cache_lookup(monkeypatch):
    """A vLLM launch looks a repo id's config.json up in the Hugging Face cache, and the suite's fake
    HOME does not cover an absolute HF_HOME inherited from the developer's shell. The lookup finds
    nothing unless a test that means to exercise the snapshot path patches it itself. Patched at
    tuning's own seam, not on `huggingface_hub`: memory's tests rely on the real library function."""
    monkeypatch.setattr("localharness.provider.tuning._hf_cached_config", lambda repo_id: None)


@pytest.fixture(autouse=True)
def _no_real_hf_cache_listing(monkeypatch):
    """The model library lists cached checkpoints when a vllm binary is found, and `scan_cache_dir`
    reads the developer's real cache whatever HOME the suite fakes. It lists nothing unless a test that
    means to exercise the checkpoints patches the seam itself."""
    monkeypatch.setattr("localharness.provider.model_library._cache_repos", lambda: ())


@pytest.fixture(autouse=True)
def _pin_terminal_color_env(monkeypatch):
    """#131: color-rendering tests build consoles with force_terminal=True but never pin
    color_system, so Rich still consults the AMBIENT environment for whether color is allowed.
    A shell exporting NO_COLOR, or TERM=dumb (CI runners, containers with TERM stripped, some
    editor terminals), silently strips the escape codes those tests assert on — the suite then
    passes or fails by who ran it, which makes a red run ambiguous. Pin the terminal environment
    for the whole suite so color assertions test the CODE, not the operator's shell."""
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)


@pytest.fixture(autouse=True)
def _disable_inference_probe():
    """#62: the inference gate runs a real TCP reachability probe before entering the queue.
    Unit/integration tests mock the HTTP layer against dead/unserved ports (127.0.0.1:9, :59999),
    so the probe — correctly — would fail them; it is a real-network feature with no applicable
    endpoint under mocks. Disable it suite-wide; the probe's own behaviour is covered by dedicated
    tests in test_inference_queue.py that re-enable it and drive real sockets."""
    from localharness.provider import client as _client
    saved = _client._INFERENCE_PROBE_ENABLED
    _client._INFERENCE_PROBE_ENABLED = False
    try:
        yield
    finally:
        _client._INFERENCE_PROBE_ENABLED = saved


@pytest.fixture(scope="session")
def _empty_proc_root(tmp_path_factory):
    """One empty directory the whole session points `procfs.PROC_ROOT` at."""
    root = tmp_path_factory.mktemp("empty-proc")
    return str(root)


@pytest.fixture(autouse=True)
def _no_box_processes(request, monkeypatch, _empty_proc_root):
    """D-60: the owner's box serves `llm.service` on :8080, so without this the init, start and
    `/model` tests would import that real process: they would read its `/proc/<pid>/environ`, its
    journal and its unit. For every test of the suite `procfs.PROC_ROOT` is an existing empty
    directory (no listener, no process), `units._run` answers None ("not checked") without running
    anything, and `XDG_CONFIG_HOME` is unset so llama-server's `config.ini` path resolves under the
    faked HOME, never a developer's real one (a test that needs it sets it). A module that must reach
    the real `units._run` seam through its own fake `subprocess.run` (test_units) carries
    `pytest.mark.real_units_seam` and opts out of that half only; `units._run_manager`, the runner the
    autostart unit is driven through (plan 14-05, D-27), answers None the same way, and a module that must
    reach it through its own fake `subprocess.run` (and a `MANAGER_DIRS` pointed at a tmp directory)
    carries `pytest.mark.real_manager_seam`. Plan 05-10 (D-08): `start` reads
    llama-server's `/props` at a llama.cpp attach, so `start_cmd._props_model_path` answers None for
    every test (no test dials a port for it; the socket guard below is the second line); the module is
    imported here, not looked up in `sys.modules`, so the stub never depends on import order
    (IN-02, IN-51). test_start_props_model_path holds the real function by its own import and drives it
    through a faked `httpx.get`. Plan 14-02 (D-27): `server.exec_server`, the one `os.execve` of a launch,
    raises AssertionError for every test, so none can replace the pytest process with a server."""
    import localharness.cli.start_cmd  # noqa: F401  (imported so the stub below can never be skipped)
    from localharness.provider import procfs, server, units

    monkeypatch.setattr(procfs, "PROC_ROOT", _empty_proc_root)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    if request.node.get_closest_marker("real_units_seam") is None:
        monkeypatch.setattr(units, "_run", lambda argv, *, timeout, cap: None)
    if request.node.get_closest_marker("real_manager_seam") is None:
        monkeypatch.setattr(units, "_run_manager", lambda argv, *, timeout, cap, **kw: None)
    monkeypatch.setattr("localharness.cli.start_cmd._props_model_path", lambda base_url, launch_key: None,
                        raising=True)

    def _refuse_exec(*args, **kwargs):
        raise AssertionError("a test reached os.execve through server.exec_server")

    monkeypatch.setattr(server, "exec_server", _refuse_exec, raising=True)
    yield


_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex

_EPHEMERAL_FLOOR = 32768
"""A fake server a test starts binds port 0 and the kernel hands it a port from the ephemeral range, whose
lowest bound on every platform is 32768. Everything below it is where real services live (:8080 a
llama-server, :11434 Ollama, :1234 LM Studio, :8000 vLLM, the owner's box serves one on :8080)."""


def _dial_is_refused(address) -> bool:
    """True for a destination no test may dial: any host that is not loopback or the unspecified
    address (the machine's network), and any loopback port below `_EPHEMERAL_FLOOR`. A UNIX socket path
    and a port the kernel handed a test's own fake server are left alone."""
    if not isinstance(address, tuple) or len(address) < 2:
        return False  # AF_UNIX, or something connect() itself rejects
    host, port = address[0], address[1]
    if not isinstance(host, str) or not isinstance(port, int):
        return False
    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return host != ""  # a name handed straight to connect(): not loopback, not a test's fake
        if not (ip.is_loopback or ip.is_unspecified):
            return True
    return 0 < port < _EPHEMERAL_FLOOR


@pytest.fixture(autouse=True)
def _no_real_sockets(request, monkeypatch):
    """WR-09: no test dials a real service. `socket.socket.connect` / `connect_ex` (what `httpx`,
    `asyncio` and `socket.create_connection` all end in) answer "connection refused" for a destination
    `_dial_is_refused` names, so a probe of :8080, :11434, :1234 or :8000 reads "nothing is listening"
    on every machine, including one whose llama-server, Ollama or LM Studio is up. A fake server a test
    starts on a port it asked the kernel for (port 0) is reachable as before, and so is a UNIX socket.
    A test that must reach a real socket carries `@pytest.mark.real_sockets`; every `live_*` marker
    opts in too (those tests exist to talk to a real server and are skipped unless asked for)."""
    if request.node.get_closest_marker("real_sockets") or any(
            mark.name.startswith("live") for mark in request.node.iter_markers()):
        yield
        return

    def connect(self, address):
        if _dial_is_refused(address):
            raise ConnectionRefusedError(errno.ECONNREFUSED, f"a test tried to dial {address!r}")
        return _REAL_CONNECT(self, address)

    def connect_ex(self, address):
        if _dial_is_refused(address):
            return errno.ECONNREFUSED
        return _REAL_CONNECT_EX(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    if sys.platform == "win32":
        monkeypatch.setattr(socket, "socketpair", _socketpair_that_dials_nothing)
    yield


def _socketpair_that_dials_nothing(family=socket.AF_INET, type=socket.SOCK_STREAM, proto=0):
    """Windows has no socketpair, so Python's own connects over loopback, and every asyncio loop makes one:
    a test that records what the session dials would see that. This one connects past the patched connect."""
    with socket.socket(family, type, proto) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(10)  # a connect that went wrong raises here rather than hanging the run
        client = socket.socket(family, type, proto)
        _REAL_CONNECT(client, listener.getsockname())
        server, _ = listener.accept()
    return server, client


@pytest.fixture(autouse=True)
def _no_real_gpu_query(request, monkeypatch):
    """No test runs the developer's nvidia-smi: autosense finds none, so `_smi` answers None and free memory is
    unknown, and `gpu_reading` finds no GPU unless the test carries `@pytest.mark.real_gpu_reading`. A test that fakes the GPU patches `which_outside_cwd`, `_smi` or `_run_nvidia_smi` after this, and a
    `live_*` or `real_sockets` test keeps the real lookup."""
    if request.node.get_closest_marker("real_sockets") or any(
            mark.name.startswith("live") for mark in request.node.iter_markers()):
        yield
        return
    monkeypatch.setattr("localharness.provider.autosense.which_outside_cwd", lambda name: None)
    if not request.node.get_closest_marker("real_gpu_reading"):
        monkeypatch.setattr("localharness.provider.autosense.gpu_reading", lambda: GpuReading())
    yield


@pytest.fixture
def minimal_agent_config() -> AgentConfig:
    return AgentConfig(name="test-agent", role="Test agent for unit tests.")


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    (tmp_path / "agents").mkdir()
    (tmp_path / "divisions").mkdir()
    return tmp_path


@pytest.fixture
def bus() -> EventBus:
    """In-memory event bus for tests. No JSONL persistence."""
    return EventBus()


@pytest.fixture
def bus_with_persistence(tmp_path: Path) -> EventBus:
    """Event bus with JSONL persistence to tmp dir."""
    return EventBus(persist_path=tmp_path / "events.jsonl")


_PLUGINS_OFF_ENV = "LOCALHARNESS_TEST_PLUGINS_OFF"


def _plugins_off() -> list[str]:
    """Plugin names in the comma-separated LOCALHARNESS_TEST_PLUGINS_OFF switch (unset -> [])."""
    return [n.strip() for n in os.environ.get(_PLUGINS_OFF_ENV, "").split(",") if n.strip()]


def _minimal_config(off: list[str] | None = None) -> str:
    """The config.yaml BOTH home fixtures seed (`_isolate_localharness_home`, `components_home`):
    a vllm provider, plus `<name>: {enabled: false}` for every plugin the switch names — so
    `LOCALHARNESS_TEST_PLUGINS_OFF=autoresearch pytest tests/` runs the suite with it off. Tests that
    write their own whole config are not covered (a documented limit of the switch). `off=[]` seeds
    no switch: for a module that swaps BUILTIN_PLUGINS for fakes, where the real plugins' sections
    are unknown names the loader refuses."""
    return ("version: '1'\n"
            "provider:\n"
            "  provider_type: vllm\n"
            "  base_url: http://localhost:8000/v1\n"
            "  default_model: test-model\n"
            + "".join(f"{name}:\n  enabled: false\n" for name in (_plugins_off() if off is None else off)))


# The home the developer actually has, captured at import time — before any fixture repoints the
# environment. Everything below exists to keep the suite from ever writing here. Held as a plain
# string and compared with `os.path`, never `pathlib`: `Path()` picks its flavour from `os.name` at
# instantiation, and test_tools' Windows-discovery tests patch `os.name` to "nt", which would make
# a `Path(...)` here raise NotImplementedError instead of checking anything.
_REAL_HOME = os.path.realpath(os.path.expanduser("~"))


def _real_profile_signature() -> dict[str, tuple[int, int]]:
    """(size, mtime_ns) for every file in the developer's REAL `~/.localharness`, or `{}` if there
    is none (a clean CI runner). Walked with `os.walk` for the same `os.name` reason as above."""
    sig: dict[str, tuple[int, int]] = {}
    for dirpath, _dirs, files in os.walk(os.path.join(_REAL_HOME, ".localharness")):
        for name in files:
            path = os.path.join(dirpath, name)
            try:
                st = os.stat(path)
            except OSError:  # a file that vanished mid-walk cannot have been written by this test
                continue
            sig[path] = (st.st_size, st.st_mtime_ns)
    return sig


def _point_home_at(monkeypatch, home: Path) -> Path:
    """Point EVERY variable `os.path.expanduser` consults at `home`, and return it.

    A fake home spelled `setenv("HOME", tmp)` alone is INERT on Windows and always was:
    `ntpath.expanduser` never reads `HOME` — it takes `USERPROFILE`, else `HOMEDRIVE` + `HOMEPATH`.
    So on Windows a test using that spelling ran against the developer's real profile, and the ones
    that also clear `LOCALHARNESS_DIR`/`LOCALHARNESS_HOME` (the vars that keep the rest of the suite
    off the real config dir) wrote into it: observed, a `default-bot.yaml` deployed into the real
    `~/.localharness/agents/` (4f77eb0) and a `swapped-model` fixture literal persisted into the
    real `~/.localharness/config.yaml`. Set all four and the fake home holds on every platform.
    """
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))                        # posixpath.expanduser
    monkeypatch.setenv("USERPROFILE", str(home))                 # ntpath.expanduser, first choice
    monkeypatch.setenv("HOMEDRIVE", home.drive or "")            # ntpath.expanduser, fallback pair
    monkeypatch.setenv("HOMEPATH", str(home)[len(home.drive):])
    return home


@pytest.fixture(scope="session", autouse=True)
def _no_real_home_for_the_whole_suite(tmp_path_factory):
    """THE BACKSTOP: `~` points at a session tmp dir for the entire run, so no test can reach the
    developer's real profile — not even one written with the inert `setenv("HOME", ...)` spelling,
    and not even a future one that fakes no home at all.

    Sweeping the known offenders onto `fake_home` fixes the tests that exist today; this fixes the
    ones that don't. It is a session-scoped `MonkeyPatch` rather than the function-scoped fixture
    because it has to be in force during collection-time imports and between tests too. A test that
    sets its own home still wins for its own duration — function-scoped `monkeypatch` layers on top
    and unwinds back to this floor.

    The floor is deliberately EMPTY (no seeded `.localharness`): a test that falls through to `~`
    should see what a clean machine sees, not whatever the developer happens to have installed.
    """
    mp = pytest.MonkeyPatch()
    home = _point_home_at(mp, tmp_path_factory.mktemp("no_real_home"))
    try:
        yield home
    finally:
        mp.undo()


@pytest.fixture(autouse=True)
def _the_real_profile_stays_unreachable(request, monkeypatch, _no_real_home_for_the_whole_suite):
    """Tripwire under the backstop: after every test, `~` must still not be the real home.

    The session pin above covers the vars `expanduser` reads; this catches the residue — a test that
    DELETES them (posixpath then falls back to the passwd database) or repoints one at the real
    profile. It requests `monkeypatch` so pytest builds that fixture first and therefore tears it
    down last: the check runs while the test's own env mutations are still standing, which is the
    only moment the offending state is visible. Cost is one `expanduser` call per test.

    A handful of tests unset the home vars ON PURPOSE — "no `$HOME`" is the behaviour under test.
    They mark themselves `@pytest.mark.unsets_home`, which swaps the env check for the expensive but
    exact one: the real `~/.localharness` tree is fingerprinted around the test and must come back
    byte-identical. Those tests genuinely escape the session pin, so they are the only ones that
    need the tree walk (~10ms each), and the marker is the reviewable record of which they are.
    """
    if request.node.get_closest_marker("unsets_home"):
        before = _real_profile_signature()
        yield
        changed = {p for p, v in _real_profile_signature().items() if before.get(p) != v}
        assert not changed, (
            f"this test unsets the home vars, so `~` was the developer's REAL profile — and it "
            f"WROTE there: {sorted(changed)}. Pin the directory under test explicitly "
            f"(LOCALHARNESS_HOME) so nothing resolves through `~`."
        )
        return
    yield
    reached = os.path.realpath(os.path.expanduser("~"))
    assert reached != _REAL_HOME, (
        f"this test left `~` resolving to the REAL home ({_REAL_HOME}) — anything it wrote under "
        f"`~/.localharness` landed in the developer's own profile. Take the `fake_home` fixture "
        f"instead of setting home vars by hand, or mark the test `unsets_home` if going without a "
        f"home IS the behaviour under test."
    )


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """A fake home every platform honors — the one supported way for a test to fake `~`.

    Call it: `home = fake_home()` for `tmp_path/"home"`, or `fake_home(some_path)` to put the home
    exactly where the test needs it. It creates the directory, points all four home vars at it (see
    `_point_home_at`), and by default clears `LOCALHARNESS_DIR`/`LOCALHARNESS_HOME` so discovery
    actually walks to the fake home instead of short-circuiting on the autouse override. Pass
    `clear_overrides=False` when the test only wants tilde-expansion or a walk boundary moved and
    means to keep the autouse `LOCALHARNESS_HOME` in force.
    """
    def _fake_home(home: Path | None = None, *, clear_overrides: bool = True) -> Path:
        if clear_overrides:
            monkeypatch.delenv("LOCALHARNESS_DIR", raising=False)
            monkeypatch.delenv("LOCALHARNESS_HOME", raising=False)
        return _point_home_at(monkeypatch, Path(home) if home is not None else tmp_path / "home")
    return _fake_home


@pytest.fixture(autouse=True)
def _isolate_localharness_home(tmp_path_factory, monkeypatch):
    """Hermetic home for EVERY test (autouse).

    Points LOCALHARNESS_HOME at a dedicated tmp dir (NOT the test's own
    tmp_path, so it never collides with paths a test builds) seeded with a
    minimal valid config.yaml. Keeps the suite from reading the developer's
    real ~/.localharness — the "works on my machine" CI break where config-
    loading tests passed locally but errored on a runner with no config.
    Tests that need an unset/custom env (test_overlay, test_config_loader,
    components_home) delenv/setenv it themselves; those run after this.
    """
    home = tmp_path_factory.mktemp("lh_home") / ".localharness"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(_minimal_config(), encoding="utf-8")
    monkeypatch.setenv("LOCALHARNESS_HOME", str(home))
    return home


@pytest.fixture
def components_home(tmp_path, monkeypatch):
    """Hermetic LocalHarness home dir under the test's tmp_path.

    For tests that assert on the home contents directly. Overrides the
    autouse isolation with a path the test can inspect. Yields the home Path.
    """
    home = tmp_path / ".localharness"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(_minimal_config(), encoding="utf-8")
    monkeypatch.setenv("LOCALHARNESS_HOME", str(home))
    return home


@dataclass
class FakeToolCall:
    """Minimal tool call object for mock LLM responses."""
    id: str
    name: str = ""
    arguments: dict = field(default_factory=dict)

    @property
    def function(self):
        import json
        class _Fn:
            pass
        fn = _Fn()
        fn.name = self.name
        fn.arguments = json.dumps(self.arguments)
        return fn


@dataclass
class FakeCompletionUsage:
    """Mirrors openai.types.completion_usage.CompletionUsage for tests."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class FakeLLMResponse:
    """Scripted LLM response for MockLLMClient."""
    content: str | None = None
    tool_calls: list[Any] = field(default_factory=list)
    usage: "FakeCompletionUsage | None" = None
    # Completion stop reason (#77): "length" == cut off at the output-token ceiling.
    # Defaults to "stop" so every existing scripted response is a clean completion and
    # the loop's truncation guard stays dormant unless a test opts into "length".
    finish_reason: str | None = "stop"


class MockLLMClient:
    """Fake LLM client that returns scripted responses in sequence.

    return_tuple defaults to True post-10-01 (production stream_complete returns
    (message, usage) tuples). Set False only for legacy tests that intentionally
    test the bare-message shape.
    """

    def __init__(self, responses: list[FakeLLMResponse], return_tuple: bool = True) -> None:
        self._responses = list(responses)
        self._index = 0
        self._return_tuple = return_tuple
        # Per-call kwargs the loop passed (e.g. the dynamic max_tokens override), in order.
        self.calls: list[dict] = []

        class _Config:
            tool_call_mode = "native"
            context_window = 128_000

        self.config = _Config()

    async def stream_complete(self, messages=None, tools=None, on_token=None, **kwargs):
        self.calls.append(dict(kwargs))
        if self._index >= len(self._responses):
            resp = FakeLLMResponse(content="Done.")
        else:
            resp = self._responses[self._index]
            self._index += 1
        if self._return_tuple:
            return resp, resp.usage
        return resp


@pytest.fixture
def mock_llm_client():
    """Factory fixture: call with a list of FakeLLMResponse objects."""
    def _factory(responses: list[FakeLLMResponse], return_tuple: bool = True) -> MockLLMClient:
        return MockLLMClient(responses, return_tuple=return_tuple)
    _factory.Response = FakeLLMResponse
    _factory.ToolCall = FakeToolCall
    _factory.Usage = FakeCompletionUsage
    return _factory


@pytest.fixture
async def memory_store(tmp_path: Path) -> MemoryStore:
    """Fresh MemoryStore with temporary database."""
    store = MemoryStore(
        agent_id="test-agent",
        division_id="test-div",
        org_id="default",
        base_dir=str(tmp_path),
    )
    await store.open()
    yield store
    await store.close()


# -----------------------------------------------------------------------------
# Phase 11 bench harness fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def bench_results_dir(tmp_path: Path) -> Path:
    """tmp_path-scoped bench/results/{model}/{scenario}/ tree."""
    root = tmp_path / "bench" / "results"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def fixture_scenario_path() -> Path:
    """Path to the static minimal_golden_scenario.yaml fixture."""
    return Path(__file__).parent / "fixtures" / "bench" / "minimal_golden_scenario.yaml"


@pytest.fixture
def fixture_rubric_scenario_path() -> Path:
    return Path(__file__).parent / "fixtures" / "bench" / "minimal_rubric_scenario.yaml"


@pytest.fixture
def fixture_invalid_scenario_path() -> Path:
    return Path(__file__).parent / "fixtures" / "bench" / "invalid_missing_prompt.yaml"


_BENCH_FIXTURE_SOURCE = Path(__file__).resolve().parent / "fixtures" / "bench"
_BENCH_FIXTURE_STAGED = Path("/tmp/bench_fixtures")


@pytest.fixture(scope="session", autouse=True)
def bench_fixtures_staged():
    """Stage non-YAML fixture data from tests/fixtures/bench/ to /tmp/bench_fixtures/ (and, on
    Windows, also under %TEMP%/bench_fixtures for git-bash-driven scenario steps) via the shared
    stage_bench_fixtures helper — the SAME staging `localharness bench run` performs (bench_cmd.py),
    so scenario-authored /tmp/bench_fixtures/<file> paths behave identically under pytest and a
    standalone bench invocation.

    Used by bench/scenarios/02_single_read.yaml, 05_file_exploration.yaml (and future fixtures)
    which reference that absolute path so the agentic loop's tools can find them at scenario-run
    time without dynamic-path injection.
    """
    from localharness.bench.fixtures import stage_bench_fixtures
    stage_bench_fixtures(_BENCH_FIXTURE_SOURCE)
    yield _BENCH_FIXTURE_STAGED
    # No teardown — /tmp is volatile; leaving the file present lets manual
    # bench runs after the test suite still find it.


@pytest.fixture
def fake_completed_runs():
    """Factory: produce a list[ScenarioCompleted]-shaped dicts for aggregator tests.

    Returns dicts (not events) so this fixture works before ScenarioCompleted is added.
    Tests that need the real event can model_validate after Wave 1 lands.
    """
    def _factory(
        n: int,
        success: list[bool] | None = None,
        latency_total: list[float] | None = None,
        latency_ttft: list[float] | None = None,
        tokens_in: list[int] | None = None,
        tokens_out: list[int] | None = None,
        iterations: list[int] | None = None,
        parse_failures: list[int] | None = None,
        stuck_recoveries: list[int] | None = None,
        tool_call_count: list[int] | None = None,
        scenario_name: str = "test_scenario",
        model: str = "test-model",
    ) -> list[dict]:
        out = []
        for i in range(n):
            out.append({
                "scenario_name": scenario_name,
                "model": model,
                "success": (success[i] if success else True),
                "latency_ttft": (latency_ttft[i] if latency_ttft else 0.1 + 0.01 * i),
                "latency_total": (latency_total[i] if latency_total else 1.0 + 0.05 * i),
                "tokens_in": (tokens_in[i] if tokens_in else 100 + i),
                "tokens_out": (tokens_out[i] if tokens_out else 50 + i),
                "iterations": (iterations[i] if iterations else 3),
                "parse_failures": (parse_failures[i] if parse_failures else 0),
                "stuck_recoveries": (stuck_recoveries[i] if stuck_recoveries else 0),
                "tool_call_count": (tool_call_count[i] if tool_call_count else 2),
                "internal_latencies": {},
                "tokens_estimated": False,
            })
        return out
    return _factory


# -----------------------------------------------------------------------------
# Phase 15 mutation-archive fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
async def archive_store(tmp_path: Path):
    """Fresh ArchiveStore with a temporary .localharness/archive.db.

    Mirrors the memory_store fixture (conftest.py:133-144). The store module
    lands in 15-02; until then this fixture xfails any test that requests it.
    """
    try:
        from localharness.autoresearch.archive import ArchiveStore
    except ImportError:
        pytest.skip("ArchiveStore not yet implemented (15-02)")
    store = ArchiveStore(tmp_path / ".localharness" / "archive.db")
    await store.open()
    yield store
    await store.close()


@pytest.fixture
def seeded_archive():
    """Factory: async helper that writes ArchiveEntry rows into a store.

    Usage: `entries = await seeded_archive(store, [dict(...), dict(...)])`.
    Each dict overrides ArchiveEntry defaults (id auto-uuid if omitted).
    Mirrors fake_completed_runs (conftest.py:210). Import is deferred so this
    file collects before 15-02 ships the module.
    """
    import json
    import time
    import uuid

    async def _seed(store, specs: list[dict]):
        from localharness.autoresearch.archive import ArchiveEntry
        written = []
        for spec in specs:
            tspf = spec.get("train_scores_per_fixture")
            entry = ArchiveEntry(
                id=spec.get("id", str(uuid.uuid4())),
                parent_id=spec.get("parent_id"),
                component=spec.get("component", "agents.main.system_prompt"),
                diff=spec.get("diff", json.dumps({"before": "a", "after": "b"})),
                train_score=spec.get("train_score"),
                train_scores_per_fixture=tspf,
                holdout_score=spec.get("holdout_score"),
                p_value=spec.get("p_value"),
                cost=spec.get("cost"),
                ts=spec.get("ts", int(time.time())),
                approved_by=spec.get("approved_by"),
                status=spec.get("status", "in_flight"),
            )
            written.append(await store.write(entry))
        return written

    return _seed


@pytest.fixture
def seeded_inflight():
    """Factory: write ONE in_flight ArchiveEntry (uuid id, single-component diff, null scores).

    Usage: `pid = await seeded_inflight(store, component="agent.role",
                before="old role", after="new role")`. Phase 17 experiment runner reads
    this row, runs the gate, then update_verdict()s status + scores back onto it.
    """
    import json, time, uuid
    from localharness.autoresearch.archive import ArchiveEntry

    async def _seed(store, *, component="agent.role", before="old", after="new",
                    diff=None, status="in_flight", id=None):
        d = diff if diff is not None else json.dumps({"before": before, "after": after})
        entry = ArchiveEntry(
            id=id or str(uuid.uuid4()), parent_id=None, component=component, diff=d,
            train_score=None, train_scores_per_fixture=None, holdout_score=None,
            p_value=None, cost=None, ts=int(time.time()), approved_by=None, status=status)
        written = await store.write(entry)
        return written.id

    return _seed


# -----------------------------------------------------------------------------
# Phase 16 proposer fixtures
# -----------------------------------------------------------------------------


class FakeLLMClient:
    """Spy LLM client for proposer tests.

    Exposes complete() — the method the proposer calls (NOT MockLLMClient's
    stream_complete) — and a complete_calls counter so seal tests can assert the
    model was never reached. Returns (message, usage) like the real LLMClient.
    """

    def __init__(self, content: str):
        self._content = content
        self.complete_calls = 0
        self.stream_calls = 0

        class _Cfg:
            tool_call_mode = "native"
            context_window = 128_000

        self.config = _Cfg()

    async def complete(self, messages, tools=None, stream=False):
        self.complete_calls += 1

        class _Msg:
            pass

        msg = _Msg()
        msg.content = self._content
        return msg, FakeCompletionUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20)

    async def stream_complete(self, messages, tools=None, on_token=None):
        # #18: the proposer migrated to the streaming path. Delegate to complete() so the
        # (message, usage) shape + complete_calls seal accounting are unchanged; stream_calls
        # lets a test assert the streaming route was actually taken.
        self.stream_calls += 1
        return await self.complete(messages, tools)


def _scenario_yaml(name: str, slice_: str) -> str:
    """A complete, VALID ScenarioSpec YAML (mirrors minimal_golden_scenario.yaml)."""
    return (
        f"name: {name}\n"
        'prompt: "What is 2 + 2? Give just the number."\n'
        'expected_outcome: "Returns 4."\n'
        "success_criteria:\n"
        '  golden_output: "4"\n'
        "budget:\n"
        "  max_actions: 5\n"
        "  max_duration_minutes: 1.0\n"
        "  max_context_tokens: 32000\n"
        "limits:\n"
        "  max_latency_s: 30.0\n"
        "  max_tool_calls: 0\n"
        "tools_allowed: []\n"
        f"slice: {slice_}\n"
        "category: tool_basics\n"
    )


@pytest.fixture
def proposer_corpus(tmp_path: Path) -> Path:
    """tmp corpus holding ONE train fixture + ONE holdout fixture (both valid ScenarioSpecs).

    Scenario names mirror the proposer_results run_ids: prop_train_fx / prop_holdout_fx.
    The slice line is the single source of truth the PROP-03 seal resolves through.
    """
    corpus = tmp_path / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / "prop_train_fx.yaml").write_text(
        _scenario_yaml("prop_train_fx", "train"), encoding="utf-8"
    )
    (corpus / "prop_holdout_fx.yaml").write_text(
        _scenario_yaml("prop_holdout_fx", "holdout"), encoding="utf-8"
    )
    return corpus


@pytest.fixture
def proposer_results(tmp_path: Path) -> dict:
    """tmp results tree with canned JSONL traces for the seal/evidence tests.

    Writes one FAILED ScenarioCompleted trace per scenario (a failed train run is
    real mutation signal). run_id syntax is the resolved Phase 16 contract
    `{model}/{scenario}/{timestamp}`.
    """
    results = tmp_path / "results"
    model = "fakemodel"
    timestamp = "20260529T000000Z"

    def _write(scenario_name: str, success: bool) -> None:
        path = resolve_run_path(results, model, scenario_name, timestamp)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = ScenarioCompleted(
            scenario_name=scenario_name,
            model=model,
            success=success,
            latency_ttft=1.0,
            latency_total=1.0,
            tokens_in=5,
            tokens_out=5,
            iterations=1,
            parse_failures=0,
            stuck_recoveries=0,
            tool_call_count=0,
        ).model_dump_json()
        path.write_text(line + "\n", encoding="utf-8")

    _write("prop_train_fx", success=False)
    _write("prop_holdout_fx", success=False)

    return {
        "results": results,
        "train_run_id": f"{model}/prop_train_fx/{timestamp}",
        "holdout_run_id": f"{model}/prop_holdout_fx/{timestamp}",
    }


# -----------------------------------------------------------------------------
# Phase 18 autoresearch-loop fixtures
#
# Hermetic seams for the loop driver / budget / adoption tests: a REAL tmp git repo
# (production's shape — .localharness/ gitignored), a monotonic-style FakeClock (budget wallclock + the 5h
# window boundary), a FakeWindowMeter (force token-window exhaustion without real math),
# and a FakeExperimentFn (returns a chosen gate exit code; a slow variant for the timeout
# test). Mirrors test_experiment.py's _make_git_repo + test_experiment_cmd.py's _fake seam.
# -----------------------------------------------------------------------------


@pytest.fixture
def tmp_git_repo(tmp_path: Path) -> Path:
    """A real `git init` repo in PRODUCTION's shape: `.localharness/` is GITIGNORED, never committed.

    This mirrors the real localharness checkout (and every project that keeps its dotdir out of
    git). The earlier fixture committed `.localharness/overrides.yaml` with no .gitignore — the
    exact inverse of production — which hid the crash where adoption's `git add` on an ignored
    path exits non-zero and kills the loop at its first success (F1).

    Adoption (AUTO-04) writes the GLOBAL user overlay (`components_home`), so tests assert against
    that file; this repo is `repo_root` (worktrees, HEAD, the journal dir) and is expected to stay
    unchanged by an adoption. The seed `{"agent": {"role": "initial"}}` project overlay is written
    but stays UNTRACKED — the value a worktree checkout therefore never carries. CI-safe (sets
    user.email/name). Returns the repo root Path.
    """
    import subprocess

    import yaml

    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.t"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True, capture_output=True)
    (repo / ".gitignore").write_text(".localharness/\n", encoding="utf-8")
    overlay = repo / ".localharness" / "overrides.yaml"
    overlay.parent.mkdir(parents=True, exist_ok=True)
    overlay.write_text(yaml.safe_dump({"agent": {"role": "initial"}}), encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "initial"], check=True, capture_output=True)
    return repo


@pytest.fixture
def FakeClock():
    """Factory for a monotonic-style callable clock injectable as `clock`.

    `c = FakeClock(); c()` reads the current time; `c.advance(dt)` moves it forward.
    The budget uses two clock readings — a monotonic for wallclock elapsed and a wall-epoch
    for the 5h window boundary; this single advanceable callable serves both in tests.
    """

    class _Clock:
        def __init__(self, t: float = 0.0):
            self._t = t

        def __call__(self) -> float:
            return self._t

        def advance(self, dt: float) -> None:
            self._t += dt

    return _Clock


@pytest.fixture
def FakeWindowMeter():
    """Factory for a token-window meter stub.

    record_tokens(n) accumulates self.spent; window_exhausted() returns the settable
    self._exhausted bool (default False) so budget tests force exhaustion without real
    token math; snapshot() exposes the counters for journal/summary assertions.
    """

    class _Meter:
        def __init__(self):
            self.spent = 0
            self._exhausted = False

        def record_tokens(self, n: int) -> None:
            self.spent += n

        def window_exhausted(self) -> bool:
            return self._exhausted

        def snapshot(self) -> dict:
            return {"tokens_spent": self.spent, "exhausted": self._exhausted}

    return _Meter


@pytest.fixture
def FakeExperimentFn():
    """Factory: make(exit_code=0, *, slow=False, record=None) → an async experiment_fn seam.

    The returned `async def _fn(proposal_id, **kwargs)` records its kwargs (if `record` is a
    list), optionally `await asyncio.sleep(big)` when slow=True (drives the proposal-timeout
    test), then returns the chosen gate exit code (0=promote .. 3=inconclusive, >=4 structural).
    Mirrors test_experiment_cmd.py's _fake seam so the loop is exercised without a real bench.
    """
    import asyncio

    def make(exit_code: int = 0, *, slow: bool = False, record: list | None = None):
        async def _fn(proposal_id, **kwargs):
            if record is not None:
                record.append({"proposal_id": proposal_id, **kwargs})
            if slow:
                await asyncio.sleep(3600)  # cancelled by the loop's proposal_timeout
            return exit_code

        return _fn

    return make


# -----------------------------------------------------------------------------
# Phase 21 bench/autoresearch audit fixtures (AUDIT-01)
#
# A prompt-conditioned faithful-fake LLM that drives the REAL bench spine, a
# tool-scenario corpus builder with non-empty tools_allowed, and the live_vllm
# opt-in marker. ADDITIVE — the existing MockLLMClient/FakeLLMClient/FakeToolCall/
# FakeCompletionUsage stubs above are unchanged (the 744 baseline depends on them).
# Consumed by 21-02 (AUDIT-01/06), 21-03 (AUDIT-02), 21-05 (AUDIT-04).
# -----------------------------------------------------------------------------


@dataclass
class _NativeMsg:
    """Minimal native-mode response message: .content + .tool_calls (loop.py:231-259, :621)."""
    content: str | None = None
    tool_calls: list = field(default_factory=list)


class FaithfulFakeLLM:
    """Prompt-conditioned native-mode fake. Emits tool_calls from `tool_plan` in order;
    the final answer ECHOES the last observed tool result (causal dependency on real dispatch).

    Unlike MockLLMClient (which blindly scripts the answer regardless of tools), a broken
    registry makes this fake echo the dispatch error, not the file content — so AUDIT-01's
    rubric assertion genuinely fails when the tool seam is broken (the green-check-trap guard).
    """

    def __init__(self, *, tool_plan, tool_call_mode: str = "native"):
        # tool_plan: list[tuple[str, dict]] — (tool_name, args) to emit in order.
        self._plan = list(tool_plan)
        self._emitted = 0

        class _Cfg:
            pass
        self.config = _Cfg()
        self.config.tool_call_mode = tool_call_mode
        self.config.context_window = 128_000

    @staticmethod
    def _last_tool_result(messages):
        for m in reversed(messages or []):
            role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
            if role == "tool":
                return m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
        return None

    async def complete(self, messages=None, tools=None, stream=False):
        if self._emitted < len(self._plan):
            name, args = self._plan[self._emitted]
            self._emitted += 1
            msg = _NativeMsg(
                content=None,
                tool_calls=[FakeToolCall(id=f"c{self._emitted}", name=name, arguments=args)],
            )
            return msg, FakeCompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        # No more tools to emit -> final answer is the echoed real tool result.
        result = self._last_tool_result(messages)
        return _NativeMsg(content=(result if result is not None else "no tool result"), tool_calls=[]), \
            FakeCompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)

    async def stream_complete(self, messages=None, tools=None, on_token=None):
        return await self.complete(messages, tools)


@pytest.fixture
def faithful_fake_llm():
    """Factory: faithful_fake_llm(tool_plan=[("read", {"path": "..."}), ...]) -> FaithfulFakeLLM.

    Reusable across AUDIT-01 (single read/write), AUDIT-02 (never-completes plan), AUDIT-04
    (prompt-conditioned divergence). Pass as accumulate_runs(..., llm_client_factory=lambda _s: fake).
    """
    def _make(*, tool_plan, tool_call_mode: str = "native"):
        return FaithfulFakeLLM(tool_plan=tool_plan, tool_call_mode=tool_call_mode)
    _make.cls = FaithfulFakeLLM
    return _make


def _tool_scenario_yaml(name: str, prompt: str, rubric_needle: str, tools_allowed_line: str) -> str:
    """A complete, VALID ScenarioSpec YAML with NON-EMPTY tools_allowed (mirrors
    _scenario_yaml / test_experiment_overlay_e2e._scenario_body, but drives real dispatch).

    Uses a `contains:` rubric (NOT golden_output) because SuccessCriteria.golden_output is
    EXACT-match (schema.py:136 `.strip() != .strip()`) — the echoed tool result is the full
    file/bash output (e.g. 'The fruit of the day is apricot.'), so success is True ONLY when the
    real tool returned content containing the needle. `tools_allowed_line` is a full YAML line
    (e.g. 'tools_allowed: [read]') passed verbatim so the non-empty list is literal in source.
    """
    return (
        f"name: {name}\n"
        f'prompt: "{prompt}"\n'
        'expected_outcome: "Reports the real tool result."\n'
        "success_criteria:\n"
        f'  rubric: ["contains:{rubric_needle}"]\n'
        "budget:\n"
        "  max_actions: 5\n"
        "  max_duration_minutes: 1.0\n"
        "  max_context_tokens: 32000\n"
        "limits:\n"
        "  max_latency_s: 30.0\n"
        "  max_tool_calls: 5\n"
        f"{tools_allowed_line}\n"
        "slice: train\n"
        "category: tool_basics\n"
    )


@pytest.fixture
def tool_scenario_corpus(tmp_path: Path) -> dict:
    """tmp corpus of VALID tool scenarios with NON-EMPTY tools_allowed (drives real dispatch).

    Returns {"corpus": <dir>, "single_read": <path>, "write_execute": <path>,
             "read_target": "/tmp/bench_fixtures/single_read_target.txt",  # staged, content "apricot"
             "write_target": "/tmp/bench_fixtures/hello_bench.py"}.
    Mirrors conftest._scenario_yaml structure (a valid ScenarioSpec) but with real tools.
    Each YAML is round-tripped through load_scenario so a malformed scenario fails LOUDLY
    here rather than silently resolving to an empty slice at bench-run time.
    """
    from localharness.bench.schema import load_scenario

    # load_scenario validates `category` against bench/categories.yaml relative to cwd; pin
    # the repo file so the fixture is hermetic regardless of the test runner's cwd (16-03 precedent).
    repo_categories = Path(__file__).resolve().parent.parent / "bench" / "categories.yaml"
    if repo_categories.exists():
        os.environ.setdefault("LOCALHARNESS_CATEGORIES_PATH", str(repo_categories))

    read_target = "/tmp/bench_fixtures/single_read_target.txt"  # staged by bench_fixtures_staged (content: apricot)
    write_target = "/tmp/bench_fixtures/hello_bench.py"

    corpus = tmp_path / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)

    single_read = corpus / "single_read.yaml"
    single_read.write_text(
        _tool_scenario_yaml(
            "single_read",
            f"Read the file at {read_target} and report its contents.",
            "apricot",
            "tools_allowed: [read]",
        ),
        encoding="utf-8",
    )

    write_execute = corpus / "write_execute.yaml"
    write_execute.write_text(
        _tool_scenario_yaml(
            "write_execute",
            f"Write a Python file to {write_target} that prints HELLO_BENCH_OK, then run it with python3.",
            "HELLO_BENCH_OK",
            "tools_allowed: [write, bash_exec]",
        ),
        encoding="utf-8",
    )

    # Validate loudly — a malformed ScenarioSpec must fail the fixture, not resolve empty downstream.
    for p in (single_read, write_execute):
        load_scenario(p)

    return {
        "corpus": corpus,
        "single_read": single_read,
        "write_execute": write_execute,
        "read_target": read_target,
        "write_target": write_target,
    }


# -----------------------------------------------------------------------------
# Phase 21: live_vllm opt-in marker + env-gate skip
#
# The marker is registered HERE (conftest pytest_configure), NOT in pyproject.toml:
# the Phase 21 boundary is tests/** + planning docs only, and pyproject is a non-test
# config file. addinivalue_line is the in-conftest equivalent of the pyproject `markers =`
# list and avoids PytestUnknownMarkWarning.
# -----------------------------------------------------------------------------


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_manager_seam: opt out of the stub of provider.units._run_manager (the autostart unit's "
        "service-manager runner); the module tests the real runner through its own fake subprocess.run "
        "and a MANAGER_DIRS pointed at a tmp directory",
    )
    config.addinivalue_line(
        "markers",
        "live_vllm: opt-in real-model spine test hitting a live vLLM endpoint; "
        "skipped by default unless LOCALHARNESS_LIVE_VLLM=1 is set",
    )
    config.addinivalue_line(
        "markers",
        "live_embed: opt-in embedder-only test of the skill cue against the local embedding model, no chat model; "
        "skipped by default unless LOCALHARNESS_LIVE_EMBED=1 is set",
    )
    config.addinivalue_line(
        "markers",
        "unsets_home: this test deletes the home env vars on purpose (going without a $HOME is the "
        "behaviour under test), so it escapes the session-wide fake home; the tripwire fingerprints "
        "the real ~/.localharness around it instead. Never add this to silence the tripwire",
    )
    config.addinivalue_line(
        "markers",
        "plugin(name): the test drives that plugin's surface; skipped when "
        "LOCALHARNESS_TEST_PLUGINS_OFF names the plugin",
    )


def plugin_off_reason(node) -> str | None:
    """The skip reason for a test marked `plugin(name)` whose plugin the switch turns off."""
    off = set(_plugins_off())
    for mark in node.iter_markers("plugin"):
        if mark.args and mark.args[0] in off:
            return f"plugin {mark.args[0]} is off ({_PLUGINS_OFF_ENV})"
    return None


@pytest.fixture(autouse=True)
def _skip_off_plugin(request):
    reason = plugin_off_reason(request.node)
    if reason:
        pytest.skip(reason)


@pytest.fixture(autouse=True)
def _skip_live_vllm(request):
    if request.node.get_closest_marker("live_vllm") and not os.environ.get("LOCALHARNESS_LIVE_VLLM"):
        pytest.skip("live_vllm opt-in (set LOCALHARNESS_LIVE_VLLM=1 with a vLLM endpoint up)")


LIVE_EMBED_SKIP = ("live_embed opt-in (set LOCALHARNESS_LIVE_EMBED=1 with the default embedding model in the local "
                   "Hugging Face cache)")


@pytest.fixture(autouse=True)
def _skip_live_embed(request):
    if request.node.get_closest_marker("live_embed") and not os.environ.get("LOCALHARNESS_LIVE_EMBED"):
        pytest.skip(LIVE_EMBED_SKIP)


# -----------------------------------------------------------------------------
# 0.10.0 provider certification: live_ollama / live_llamacpp / live_lmstudio opt-in markers —
# same contract as live_vllm above, one per non-vLLM provider family. Registered canonically in
# pyproject.toml (the Phase 23 `markers =` list), NOT re-registered here. All three resolve their
# actual (model, base_url) target through the SAME live_target() channel live_vllm uses — only
# one live provider is validated per invocation, so one pinned target is enough. Round-trip
# bodies live in tests/integration/test_live_providers.py.
# -----------------------------------------------------------------------------

LIVE_PROVIDER_GATES: dict[str, str] = {
    "live_ollama": "LOCALHARNESS_LIVE_OLLAMA",
    "live_llamacpp": "LOCALHARNESS_LIVE_LLAMACPP",
    "live_lmstudio": "LOCALHARNESS_LIVE_LMSTUDIO",
    # 0.11 Phase B: the harness SPAWNS llama.cpp itself (SpawnedProcessStrategy) — distinct from
    # live_llamacpp (which ATTACHES to an already-running server), so opting into the attach round
    # trip never also launches a second GPU process. Gated on its own env var.
    "live_llamacpp_lifecycle": "LOCALHARNESS_LIVE_LLAMACPP_LIFECYCLE",
    "live_discord": "LOCALHARNESS_LIVE_DISCORD",
}


@pytest.fixture(autouse=True)
def _skip_live_providers(request):
    for marker, gate in LIVE_PROVIDER_GATES.items():
        if request.node.get_closest_marker(marker) and not os.environ.get(gate):
            pytest.skip(f"{marker} opt-in (set {gate}=1 with a live endpoint up)")


def live_target() -> tuple[str, str]:
    """Single source of truth for the opted-in live (model_id, base_url) — the LOCALHARNESS_LIVE_*
    env channel. BOTH the preflight fixture (live_endpoint, below) and the tests
    (test_spine_real_e2e._live_provider) resolve through here, so they provably hit the SAME
    endpoint/model: no split-brain preflight, and no silent baked default that could test the wrong
    thing (issue #5). Hard-fails loud when an opted-in run is not pinned to a real target, per the
    CLAUDE.md 'fail explicitly, never placeholder data' rule.
    """
    model = os.environ.get("LOCALHARNESS_LIVE_MODEL")
    base_url = os.environ.get("LOCALHARNESS_LIVE_BASE_URL")
    if not model or not base_url:
        raise RuntimeError(
            "live tests are opted in (a LOCALHARNESS_LIVE_* gate is set) but the target is not "
            "pinned. Set BOTH LOCALHARNESS_LIVE_MODEL and LOCALHARNESS_LIVE_BASE_URL to your "
            "served model id and endpoint, e.g. LOCALHARNESS_LIVE_MODEL=qwen3.6-27b "
            "LOCALHARNESS_LIVE_BASE_URL=http://localhost:8000/v1"
        )
    return (model, base_url)


# -----------------------------------------------------------------------------
# Phase 23 (LIVE-01): reachability preflight for opted-in live runs.
#
# TWO INDEPENDENT GATES (they do NOT conflict — checker ISSUE 4):
#   1. ENV-GATE (_skip_live_vllm, above): env var UNSET -> the whole test SKIPS.
#      This fires FIRST, so default/network-less CI never reaches this fixture and
#      can never be reddened by it.
#   2. REACHABILITY-GATE (this fixture): runs ONLY when the user opted in (env SET).
#      An unreachable endpoint — or a pinned model the endpoint does not serve — is then
#      a REAL failure of an explicit request, so it HARD-FAILS via pytest.fail(); it does
#      NOT skip and does NOT leak a bare exception. (model, base_url) resolve from the ONE
#      source, live_target() (the LOCALHARNESS_LIVE_* env channel) — the same target the
#      tests hit, never a baked literal or a second, divergent config lookup.
# -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def live_endpoint():
    import httpx

    # ENV-GATE first: this fixture is module-scoped, so it sets up BEFORE the
    # function-scoped _skip_live_vllm autouse gate — without this self-skip it
    # would resolve the target and error at setup in default/CI runs (no opt-in)
    # before the skip could fire.
    if not os.environ.get("LOCALHARNESS_LIVE_VLLM"):
        pytest.skip("live_vllm opt-in (set LOCALHARNESS_LIVE_VLLM=1 with a vLLM endpoint up)")

    # Resolve the SAME (model, base) the tests hit — single source (issue #5), so the preflight and
    # the tests can never diverge. live_target() hard-fails loud if the opted-in run is not pinned.
    model, base = live_target()
    try:
        resp = httpx.get(base.rstrip("/") + "/models", timeout=3.0)
        resp.raise_for_status()
    except Exception as e:  # noqa: BLE001 — any failure to reach the opted-in endpoint is a hard fail
        pytest.fail(f"LOCALHARNESS_LIVE_VLLM is set but vLLM is unreachable at {base}: {e}")
    # The pinned model must actually be served — turns the confusing downstream capability-probe
    # 404 (issue #5 repro) into a clear, actionable preflight failure instead.
    served = {m.get("id") for m in resp.json().get("data", [])}
    if model not in served:
        pytest.fail(
            f"LOCALHARNESS_LIVE_MODEL={model!r} is not served at {base} (served: {sorted(served)}). "
            "Set LOCALHARNESS_LIVE_MODEL to a model the endpoint actually serves."
        )
    return base


@pytest.fixture(scope="module")
def live_embedder():
    if not os.environ.get("LOCALHARNESS_LIVE_EMBED"):
        pytest.skip(LIVE_EMBED_SKIP)
    from localharness.memory.resonance import DEFAULT_EMBEDDING_MODEL, ResonanceEngine

    engine = ResonanceEngine(DEFAULT_EMBEDDING_MODEL)
    try:
        folder = engine.ensure_local()
    except Exception as exc:  # noqa: BLE001 — an opted-in run that cannot load is a hard fail
        pytest.fail(f"LOCALHARNESS_LIVE_EMBED is set but {DEFAULT_EMBEDDING_MODEL} cannot load: {exc}")
    if folder is None:
        pytest.fail(f"LOCALHARNESS_LIVE_EMBED is set but {DEFAULT_EMBEDDING_MODEL} is not complete in the local "
                    "Hugging Face cache; the suite fakes HOME, so point HF_HOME at your real cache, or run "
                    f"`hf download {DEFAULT_EMBEDDING_MODEL}`")
    return engine, folder


# -----------------------------------------------------------------------------
# Tests that fail on this system today: tests/known_failures/<sys.platform>.txt, whose header has the rules.
# Linux has no list.
# -----------------------------------------------------------------------------

_LIST = f"tests/known_failures/{sys.platform}.txt"
_LISTED = Path(__file__).parent.parent / _LIST
KNOWN_FAILURES = {  # each line: its line number
    line: n for n, line in enumerate(_LISTED.read_text(encoding="utf-8").splitlines() if _LISTED.exists() else (), 1)
    if line and not line.startswith("#")}
_SEEN = {"files": 0, "tests": 0}


def _repo_path(path, config) -> str:
    """`path` as a list spells it: relative to the repository, with forward slashes."""
    return Path(os.path.relpath(path, config.rootpath)).as_posix()


@pytest.hookimpl(tryfirst=True)
def pytest_make_collect_report(collector):
    """A listed file is not imported, whether found in a folder or named on the command line.
    `test_known_failures` checks that it still cannot be."""
    if isinstance(collector, pytest.Module) and _repo_path(collector.path, collector.config) in KNOWN_FAILURES:
        from _pytest.reports import CollectReport
        _SEEN["files"] += 1
        return CollectReport(collector.nodeid, "passed", None, [])


@pytest.hookimpl(tryfirst=True)  # before -k, -m and --deselect drop any
def pytest_collection_modifyitems(config, items):
    """A listed test has to fail: one that passes fails the run until its line is deleted, so a list only shrinks.
    A line that names no test of a file collected in full fails the run as well."""
    found = set()
    for item in items:
        line = item.nodeid if item.nodeid in KNOWN_FAILURES else item.nodeid.partition("[")[0]
        if line in KNOWN_FAILURES:
            found.add(line)
            _SEEN["tests"] += 1
            split = "" if line == item.nodeid else (
                " That line names every parametrization: if only some pass, replace it with the ids of those that still fail.")
            item.add_marker(pytest.mark.xfail(strict=True, reason=(
                f"listed in {_LIST} line {KNOWN_FAILURES[line]}; if it passes on {sys.platform} now, delete that line.{split}")))
    picked = {_repo_path(Path(config.invocation_params.dir, arg.partition("::")[0]), config) for arg in config.args if "::" in arg}
    whole = {item.nodeid.partition("::")[0] for item in items} - picked
    stale = [f"{_LIST} line {n}: {line} is not a test of {line.partition('::')[0]}: delete that line, or correct it"
             for line, n in KNOWN_FAILURES.items() if line not in found and line.partition("::")[0] in whole]
    if stale:
        raise pytest.UsageError(*stale)


def pytest_terminal_summary(terminalreporter):
    if KNOWN_FAILURES:
        terminalreporter.write_line(
            f"{_LIST}: {_SEEN['files']} listed files not imported, {_SEEN['tests']} listed tests expected to fail")
