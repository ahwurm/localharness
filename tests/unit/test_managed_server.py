"""Managed vLLM server: refarch profiles, config schema, lifecycle, /model plumbing."""
from __future__ import annotations

import re
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from localharness.config.models import HarnessConfig, ManagedServerConfig, ProviderConfig
from localharness.provider import procfs, server
from localharness.provider.procfs import LaunchIdentity, ProcRecord
from localharness.provider.refarch import REF_ARCHS

REPO_ROOT = Path(__file__).resolve().parents[2]

# What a stop expects (R-13-15): a real child of this test is a python interpreter with `-c` on its
# command line; the faked-pid tests answer a matching record through `proc_matches`.
REAL_IDENT = LaunchIdentity(frozenset({"python*"}), None, ("-c",), None)
FAKE_IDENT = LaunchIdentity(frozenset({"python*"}), None, (), None)
DOCKER_IDENT = LaunchIdentity(frozenset({"docker"}), None, ("--name", server.DOCKER_CONTAINER_NAME), None)


def proc_matches(monkeypatch) -> None:
    monkeypatch.setattr(
        procfs, "read_process",
        lambda pid, **kw: ProcRecord(pid, os.getuid(), ("python3",), "/usr/bin/python3", None, 777,
                                     None, None, (), sid=pid))


# ---------------------------------------------------------------------------
# Reference architectures — data integrity
# ---------------------------------------------------------------------------


def test_refarch_profiles_complete():
    keys = [ra.key for ra in REF_ARCHS]
    assert len(keys) == len(set(keys))
    for ra in REF_ARCHS:
        assert ra.repo
        assert (REPO_ROOT / ra.page).exists(), f"{ra.key}: page {ra.page} missing"
        if ra.file:
            assert re.fullmatch("[0-9a-f]{40}", ra.revision)
            assert re.fullmatch("[0-9a-f]{64}", ra.sha256)
            assert ra.file.endswith(".gguf") and ra.bytes > 0
            continue
        assert ra.revision is None and ra.sha256 is None
        assert ra.context_tokens >= 8192
        assert "--max-model-len" in ra.serve_extra_args
        if ra.launch == "docker":
            assert ra.docker_image
        else:
            assert ra.pip_package


# ---------------------------------------------------------------------------
# Config schema
# ---------------------------------------------------------------------------


def _harness(server_cfg: ManagedServerConfig | None) -> HarnessConfig:
    return HarnessConfig(
        provider=ProviderConfig(
            provider_type="vllm",
            base_url="http://localhost:8081/v1",
            default_model="m",
        ),
        server=server_cfg,
    )


def test_server_block_roundtrips_yaml():
    from pydantic_yaml import parse_yaml_raw_as, to_yaml_str

    cfg = _harness(ManagedServerConfig(binary="/x/vllm", model="org/repo", extra_args=["--max-model-len", "65536"]))
    loaded = parse_yaml_raw_as(HarnessConfig, to_yaml_str(cfg))
    assert loaded.server is not None
    assert loaded.server.model == "org/repo"
    assert loaded.server.port == 8081


def test_server_block_optional_backcompat():
    assert _harness(None).server is None


def test_launch_target_validated():
    with pytest.raises(ValueError):
        ManagedServerConfig(launch="binary", model="m")  # no binary path
    with pytest.raises(ValueError):
        ManagedServerConfig(launch="docker", model="m")  # no image


def test_llamacpp_binary_is_optional():
    """A runtime=llamacpp record with no `binary` is declared, not launchable: it validates and
    loads, and whether it can launch is the one launch decision's call. A well-formed llamacpp
    spec (launch defaults to binary) constructs fine."""
    declared = ManagedServerConfig(runtime="llamacpp", model="/x/model.gguf")  # no binary
    assert declared.binary is None
    srv = ManagedServerConfig(runtime="llamacpp", binary="/x/llama-server", model="/x/model.gguf")
    assert srv.runtime == "llamacpp"
    assert srv.launch == "binary"  # unchanged default; runtime drives the command builder


# ---------------------------------------------------------------------------
# Serve command composition
# ---------------------------------------------------------------------------


def test_serve_command_binary():
    srv = ManagedServerConfig(binary="/opt/vllm", model="org/repo", port=8081, extra_args=["--max-model-len", "65536"])
    cmd = server.serve_command(srv)
    assert cmd[:3] == ["/opt/vllm", "serve", "org/repo"]
    assert "--port" in cmd and "8081" in cmd
    assert "--max-model-len" in cmd


def test_serve_command_docker():
    srv = ManagedServerConfig(launch="docker", docker_image="img:tag", model="org/repo", port=8081)
    cmd = server.serve_command(srv)
    assert cmd[:2] == ["docker", "run"]
    assert "img:tag" in cmd
    assert f"{8081}:8000" in " ".join(cmd)  # host port maps onto the container's 8000
    assert "--model" in cmd and "org/repo" in cmd


def test_serve_command_llamacpp_exact_argv():
    """0.11 Phase B: runtime=llamacpp emits `llama-server -m <gguf> --port <p>` with the
    alias/context/offload flags appended verbatim from extra_args and `--host 127.0.0.1` LAST
    (the server keeps the last `--host`, so `bind_all` is the only exposure switch) — no docker
    mount, no --served-model-name registry indirection (a GGUF file IS the model). EXACT argv."""
    srv = ManagedServerConfig(
        runtime="llamacpp",
        binary="/home/u/llama.cpp/build/bin/llama-server",
        model="/home/u/models/Qwen3.6-35B-A3B-GGUF/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
        port=8080,
        extra_args=["-c", "32768", "--parallel", "1", "-ngl", "99", "--jinja", "-a", "qwen3.6-35b-a3b"],
    )
    assert server.serve_command(srv) == [
        "/home/u/llama.cpp/build/bin/llama-server",
        "-m", "/home/u/models/Qwen3.6-35B-A3B-GGUF/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
        "--port", "8080",
        "-c", "32768", "--parallel", "1", "-ngl", "99", "--jinja", "-a", "qwen3.6-35b-a3b",
        "--host", "127.0.0.1",
    ]


# ---------------------------------------------------------------------------
# Lifecycle: start / pid / stop / log tail
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.name == "nt",
    reason="managed server lifecycle uses POSIX process groups; Windows support tracked separately",
)
def test_start_stop_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(procfs, "PROC_ROOT", "/proc")  # the suite points it at an empty dir; this child is the test's own
    cmd = [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"]
    pid = server.start_server(tmp_path, cmd, port=8099)
    try:
        assert server.server_pid(tmp_path) == pid
        assert server.pid_path(tmp_path).exists()
        pid_text, start_text, port_text = server.pid_path(tmp_path).read_text(encoding="utf-8").split()
        # `<pid> <starttime> <port>` (D-17, D-23)
        assert int(pid_text) == pid and int(start_text) > 0 and port_text == "8099"
    finally:
        assert server.stop_server(tmp_path, expect=REAL_IDENT) is True
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and server.server_pid(tmp_path) is not None:
        time.sleep(0.1)
    assert server.server_pid(tmp_path) is None
    assert not server.pid_path(tmp_path).exists()
    assert "launch:" in server.log_tail(tmp_path)


@pytest.mark.skipif(
    os.name == "nt",
    reason="managed server lifecycle uses POSIX process groups; Windows support tracked separately",
)
def test_server_pid_stale_file_cleared(tmp_path):
    server.server_dir(tmp_path).mkdir(parents=True)
    server.pid_path(tmp_path).write_text("999999999")
    assert server.server_pid(tmp_path) is None
    assert not server.pid_path(tmp_path).exists()


@pytest.mark.skipif(
    os.name == "nt",
    reason="managed server lifecycle uses POSIX process groups; Windows support tracked separately",
)
def test_stop_binary_raises_when_the_process_outlives_sigkill(tmp_path, monkeypatch):
    """VERIFIED death, the binary twin of the docker branch's #100 name check. SIGKILL delivery
    is ASYNCHRONOUS — a process unmapping tens of GiB of weights stays resident for seconds —
    so returning True right after signalling told free_accelerator the accelerator was free
    while the old model still held it (two heavies on unified memory), and unlinking the pidfile
    made the strategies' liveness report "no daemon" for a live process. Fail explicit, keep the
    pidfile: the REPL's `except (RuntimeError, TimeoutError)` swap guard exists for exactly this."""
    signals: list[int] = []
    server.server_dir(tmp_path).mkdir(parents=True)
    server.pid_path(tmp_path).write_text("4242")
    monkeypatch.setattr(server, "server_pid", lambda _cd: 4242)
    monkeypatch.setattr(server, "_alive", lambda _pid, **kw: True)  # never dies
    # a bare-pid pidfile adopts the start time of the process just verified, which stays the same one
    monkeypatch.setattr(server, "_proc_start_time", lambda _pid: 777)
    monkeypatch.setattr(server.os, "killpg", lambda pid, sig: signals.append(sig))
    monkeypatch.setattr(server.time, "sleep", lambda s: None)
    proc_matches(monkeypatch)

    with pytest.raises(RuntimeError, match="4242"):
        server.stop_server(tmp_path, launch="binary", timeout_seconds=0.5, expect=FAKE_IDENT)

    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert server.pid_path(tmp_path).exists()  # still ours to reclaim — never report it gone


@pytest.mark.skipif(
    os.name == "nt",
    reason="managed server lifecycle uses POSIX process groups; Windows support tracked separately",
)
def test_stop_binary_confirms_death_after_sigkill(tmp_path, monkeypatch):
    """The positive half, on a REAL process that ignores SIGTERM: the grace expires, SIGKILL
    lands, the confirm poll sees the corpse and only then reports stopped + drops the pidfile."""
    cmd = [
        sys.executable, "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ]
    monkeypatch.setattr(procfs, "PROC_ROOT", "/proc")  # the suite points it at an empty dir; this child is the test's own
    pid = server.start_server(tmp_path, cmd)
    time.sleep(0.3)  # let the handler install before the SIGTERM lands
    assert server.stop_server(tmp_path, launch="binary", timeout_seconds=1.0, expect=REAL_IDENT) is True
    assert not server._alive(pid)
    assert not server.pid_path(tmp_path).exists()


# ---------------------------------------------------------------------------
# Readiness polling
# ---------------------------------------------------------------------------


class _Resp:
    status_code = 200

    @staticmethod
    def json():
        return {"data": [{"id": "served-model"}]}


class _StubAsyncClient:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url, timeout=None):
        return _Resp()


@pytest.mark.asyncio
async def test_wait_ready_returns_served_models(monkeypatch):
    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _StubAsyncClient)
    models = await server.wait_ready("http://localhost:8081/v1", timeout_seconds=5.0)
    assert models == ["served-model"]


@pytest.mark.asyncio
async def test_wait_ready_fails_fast_when_process_died(tmp_path):
    server.server_dir(tmp_path).mkdir(parents=True)
    server.log_path(tmp_path).write_text("boom: CUDA out of memory\n")
    # No pidfile → managed process is dead → RuntimeError with log tail, no polling.
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        await server.wait_ready("http://localhost:1/v1", config_dir=tmp_path, timeout_seconds=5.0)


# ---------------------------------------------------------------------------
# Local model registry (in-REPL full swap): named local checkpoints with
# per-model args, mounted into the docker server; picker offers them by name
# ---------------------------------------------------------------------------


def _registry_srv(**over) -> ManagedServerConfig:
    kw = dict(
        launch="docker", docker_image="img:tag", model="qwen3.6-35b-a3b", port=8000,
        extra_args=["--kv-cache-dtype", "fp8"],
        local_models=[
            {"name": "qwen3.6-35b-a3b", "path": "/x/Qwen35",
             "extra_args": ["--moe-backend", "marlin"]},
            {"name": "qwen3.6-27b", "path": "/x/Qwen27"},
        ],
    )
    kw.update(over)
    return ManagedServerConfig(**kw)


def test_local_model_registry_roundtrip():
    srv = _registry_srv()
    assert srv.entry_for("qwen3.6-27b").path == "/x/Qwen27"
    assert srv.entry_for("qwen3.6-27b").extra_args == []
    assert srv.entry_for("nope") is None


def test_serve_command_docker_registry_entry_mounts_and_names():
    srv = _registry_srv()
    joined = " ".join(server.serve_command(srv))
    assert "-v /x/Qwen35:/models/serving:ro" in joined      # checkpoint mounted read-only
    assert "--model /models/serving" in joined               # container path, not host path
    assert "--served-model-name qwen3.6-35b-a3b" in joined   # picker name == served id
    assert "--moe-backend marlin" in joined                  # per-model args appended
    assert "--kv-cache-dtype fp8" in joined                  # shared args retained

    srv.model = "qwen3.6-27b"
    joined27 = " ".join(server.serve_command(srv))
    assert "-v /x/Qwen27:/models/serving:ro" in joined27
    assert "--served-model-name qwen3.6-27b" in joined27
    assert "--moe-backend" not in joined27                   # MoE flag never leaks to the dense model


def test_serve_command_binary_registry_entry():
    srv = ManagedServerConfig(
        launch="binary", binary="/usr/bin/vllm", model="m27", port=8001,
        local_models=[{"name": "m27", "path": "/x/Q27", "extra_args": ["--enforce-eager"]}],
    )
    joined = " ".join(server.serve_command(srv))
    assert "serve /x/Q27" in joined
    assert "--served-model-name m27" in joined
    assert "--enforce-eager" in joined


class _SlowStubAsyncClient:
    """Fails twice, then answers — exercises the poll loop and its progress callback."""

    calls = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def get(self, url, timeout=None):
        import httpx

        type(self).calls += 1
        if type(self).calls < 3:
            raise httpx.ConnectError("not up yet")

        class _Resp:
            status_code = 200

            def json(self):
                return {"data": [{"id": "served-model"}]}

        return _Resp()


@pytest.mark.asyncio
async def test_wait_ready_reports_poll_progress(monkeypatch):
    import httpx

    _SlowStubAsyncClient.calls = 0
    monkeypatch.setattr(httpx, "AsyncClient", _SlowStubAsyncClient)
    seen: list[float] = []
    models = await server.wait_ready(
        "http://localhost:8081/v1", timeout_seconds=30.0, poll_seconds=0.01,
        on_poll=seen.append,
    )
    assert models == ["served-model"]
    assert len(seen) >= 2                      # called on each unready poll
    assert seen == sorted(seen)                # elapsed seconds are nondecreasing


def test_server_pid_zombie_is_dead(tmp_path):
    """#99: a crashed `docker run --rm` client sits as a ZOMBIE until the REPL reaps it —
    os.kill(pid, 0) succeeds on zombies, which defeated wait_ready's fail-fast (observed
    live: a quantization-mismatch crash left the loading line spinning toward the full
    1800s timeout instead of surfacing the crash log tail). A zombie is DEAD for
    lifecycle purposes: server_pid clears the stale pidfile and reports None."""
    server.server_dir(tmp_path).mkdir(parents=True)
    pid = os.fork()
    if pid == 0:
        os._exit(0)                # child dies instantly -> zombie until reaped
    time.sleep(0.2)
    server.pid_path(tmp_path).write_text(str(pid))
    try:
        assert server.server_pid(tmp_path) is None       # zombie == dead
        assert not server.pid_path(tmp_path).exists()    # stale pidfile cleared
    finally:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass


# ---------------------------------------------------------------------------
# #100: VERIFIED docker stop — the old container must be GONE (name free), not
# just signalled, before a swap may relaunch; --rm removal races `docker run`
# ---------------------------------------------------------------------------


class _FakeDocker:
    """Scripted `docker` CLI: inspect returns rc per call from a queue (0 = name in use,
    1 = gone); every invocation is recorded."""

    def __init__(self, inspect_rcs):
        self.inspect_rcs = list(inspect_rcs)
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        rc = 0
        if cmd[:2] == ["docker", "inspect"]:
            rc = self.inspect_rcs.pop(0) if self.inspect_rcs else 0

        class _R:
            returncode = rc
            stdout = b""
            stderr = b""
        return _R()


def _stop_docker(monkeypatch, tmp_path, inspect_rcs):
    fake = _FakeDocker(inspect_rcs)
    monkeypatch.setattr(server.subprocess, "run", fake)
    monkeypatch.setattr(server.time, "sleep", lambda s: None)
    server.stop_server(tmp_path, launch="docker", expect=DOCKER_IDENT)
    return fake


def test_docker_stop_verifies_name_free(monkeypatch, tmp_path):
    """Happy path: stop, then poll inspect until the name is gone. No force-remove."""
    fake = _stop_docker(monkeypatch, tmp_path, inspect_rcs=[0, 0, 1])
    joined = [" ".join(c) for c in fake.calls]
    assert any(c.startswith("docker stop") for c in joined)
    assert sum(c.startswith("docker inspect") for c in joined) == 3
    assert not any(c.startswith("docker rm") for c in joined)


def test_docker_stop_force_removes_when_name_sticks(monkeypatch, tmp_path):
    """--rm removal wedged: after the poll window, rm -f fires and the name frees."""
    stuck = [0] * 60 + [1]            # in use through the first poll window, freed after rm -f
    fake = _stop_docker(monkeypatch, tmp_path, inspect_rcs=stuck)
    joined = [" ".join(c) for c in fake.calls]
    assert any(c.startswith("docker rm -f") for c in joined)


def test_docker_stop_raises_when_name_never_frees(monkeypatch, tmp_path):
    """Fail explicit (#100): never return with the name still taken — a relaunch would
    race straight into the conflict this exists to prevent."""
    fake = _FakeDocker([0] * 1000)
    monkeypatch.setattr(server.subprocess, "run", fake)
    monkeypatch.setattr(server.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="still exists"):
        server.stop_server(tmp_path, launch="docker", expect=DOCKER_IDENT)


# ---------------------------------------------------------------------------
# 0.11 Phase A: NAME-based docker liveness — reads the CONTAINER, never the
# docker-run client pidfile pid (the fix for the orphan-client-pid bug class)
# ---------------------------------------------------------------------------


class _FakeInspect:
    """Scripted `docker inspect -f {{.State.Running}}`: one fixed (rc, stdout) verdict, argv
    recorded. Mirrors _FakeDocker's nested-_R style (returncode/stdout read from __call__ locals)."""

    def __init__(self, returncode, stdout):
        self.returncode_val = returncode
        self.stdout_val = stdout
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        rc = self.returncode_val
        out = self.stdout_val

        class _R:
            returncode = rc
            stdout = out
            stderr = b""

        return _R()


def test_docker_container_running_true_only_when_container_up(monkeypatch):
    """Verdict: running ('true', rc 0) -> True; stopped ('false', rc 0) and absent (rc 1) ->
    False. The name-scoped `docker inspect -f {{.State.Running}} <name>` argv is asserted so the
    check is provably name-based (a stopped OR missing container both read not-running)."""
    for returncode, stdout, expected in [(0, b"true\n", True), (0, b"false\n", False), (1, b"", False)]:
        fake = _FakeInspect(returncode, stdout)
        monkeypatch.setattr(server.subprocess, "run", fake)
        assert server.docker_container_running("localharness-vllm") is expected
        assert fake.calls == [["docker", "inspect", "-f", "{{.State.Running}}", "localharness-vllm"]]


def test_docker_container_running_defaults_to_module_container_name(monkeypatch):
    """No name arg -> the module constant DOCKER_CONTAINER_NAME is inspected (kept a constant)."""
    fake = _FakeInspect(0, b"true")
    monkeypatch.setattr(server.subprocess, "run", fake)
    assert server.docker_container_running() is True
    assert fake.calls[0][-1] == server.DOCKER_CONTAINER_NAME


# --- Phase D: serve_command builds the `ollama serve` daemon launch (no model arg) --- #


def test_serve_command_ollama_daemon_gpu():
    """runtime=ollama → env-prefixed `ollama serve` (NO model arg — models load lazily). GPU mode
    adds no CUDA override; `binary` defaults to PATH `ollama`."""
    from localharness.config.models import ManagedServerConfig
    cmd = server.serve_command(
        ManagedServerConfig(runtime="ollama", model="qwen2.5:7b", port=11434, gpu=True)
    )
    assert cmd == ["env", "OLLAMA_HOST=127.0.0.1:11434", "OLLAMA_KEEP_ALIVE=-1", "ollama", "serve"]


def test_serve_command_ollama_daemon_cpu_and_custom_binary():
    """gpu=False adds CUDA_VISIBLE_DEVICES= (CPU-only daemon → lifecycle-testable with no GPU
    window); a custom binary path and port are honored."""
    from localharness.config.models import ManagedServerConfig
    cmd = server.serve_command(
        ManagedServerConfig(runtime="ollama", model="m", port=11434, gpu=False)
    )
    assert cmd == ["env", "OLLAMA_HOST=127.0.0.1:11434", "OLLAMA_KEEP_ALIVE=-1",
                   "CUDA_VISIBLE_DEVICES=", "ollama", "serve"]
    cmd2 = server.serve_command(
        ManagedServerConfig(runtime="ollama", model="m", port=9999, binary="/opt/ollama", gpu=True)
    )
    assert cmd2 == ["env", "OLLAMA_HOST=127.0.0.1:9999", "OLLAMA_KEEP_ALIVE=-1", "/opt/ollama", "serve"]


# ---------------------------------------------------------------------------
# The vLLM install runs from the filesystem root, never in the folder the person stands in
# ---------------------------------------------------------------------------


class _FakeInstaller:
    """`subprocess.run` for the vLLM install: each call recorded with its keyword arguments, all succeed."""

    def __init__(self):
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, cmd, **kw):
        self.calls.append((list(cmd), kw))

        class _R:
            returncode = 0

        return _R()


def _install_vllm(monkeypatch, config_dir, uv):
    fake = _FakeInstaller()
    monkeypatch.setattr(server.subprocess, "run", fake)
    monkeypatch.setattr(server, "which_outside_cwd", lambda _name: uv)
    server.venv_vllm_bin(config_dir).parent.mkdir(parents=True)
    server.venv_vllm_bin(config_dir).touch()
    server.install_vllm_venv(config_dir, "vllm")
    return fake.calls


@pytest.mark.parametrize("uv", ["/opt/uv/bin/uv", None])
def test_the_vllm_install_runs_from_the_filesystem_root_and_not_the_folder_the_person_stands_in(monkeypatch, tmp_path, uv):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    calls = _install_vllm(monkeypatch, tmp_path / "cfg", uv)
    assert [kw.get("cwd", repo) for _, kw in calls] == ["/"] * 2


def test_the_stdlib_venv_fallback_does_not_let_the_current_folder_supply_venv(monkeypatch, tmp_path):
    (argv, _), _ = _install_vllm(monkeypatch, tmp_path / "cfg", None)
    assert argv[argv.index("-m") + 1] == "venv" and {"-P", "-I"} & set(argv[: argv.index("-m")])


def test_a_relative_config_dir_still_gets_its_vllm_venv_where_it_names_it(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (make, make_kw), (add, add_kw) = _install_vllm(monkeypatch, Path("cfg"), "/opt/uv/bin/uv")

    def seen_by_the_child(path, kw):
        return Path(os.getcwd(), kw.get("cwd") or "", path)

    venv = tmp_path / "cfg" / "vllm" / "venv"
    assert seen_by_the_child(make[-1], make_kw) == venv
    assert seen_by_the_child(add[add.index("--python") + 1], add_kw) == venv / "bin" / "python"
