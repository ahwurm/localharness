"""A Strata record launches through its row on a fake engine tree; Popen and HTTP are faked and nothing runs."""
from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from localharness.agent import context as agent_context
from localharness.config.models import AutosenseConfig
from localharness.provider import autosense, lifecycle, procfs, server, strata
from localharness.provider.autosense import FreeMemory
from localharness.provider.runtimes import RUNTIMES
from tests.unit.launch_support import popen  # noqa: F401
from tests.unit.procfs_support import fake_proc  # noqa: F401
from tests.unit.strata_fixture import CONFIG_NAME, confirm_machine, flash_next, strata_config, strata_record, strata_tree, private_group  # noqa: F401 — an autouse fixture
from tests.unit.trust_support import write_yaml

BASE = "http://127.0.0.1:8083/v1"
SERVED = "swift-1.5-iq3_xxs"


class World:
    def __init__(self, tmp_path: Path, monkeypatch, started: list, config: Callable[[Path], dict] | None = None, peer: str | None = None):
        shard, projector = flash_next(tmp_path)
        self.shard, self.projector = shard, projector
        self.engine = strata_tree(tmp_path, config=config(shard) if config else None, model=shard)
        self.config_dir = tmp_path / "cfg"
        self.config_dir.mkdir()
        self.spec = strata_record(self.engine, shard)
        self.peer = peer
        life = {"runtime": "strata", "engine_dir": str(self.engine), "engine_config": CONFIG_NAME, "model": str(shard)}
        write_yaml(self.config_dir / ("overrides.yaml" if peer else "config.yaml"), {
            "extra_endpoints": [{"name": peer, "base_url": BASE, "lifecycle": life}]} if peer else {"server": life})
        confirm_machine(self.config_dir)
        self.health = {"loaded": True, "service": "strata", "max_context": 65536}
        self.models = {"data": [{"id": SERVED, "meta": {"n_ctx": 65536}}]}
        self.requests: list[str] = []

        def answer(request: httpx.Request) -> httpx.Response:
            self.requests.append(request.url.path)
            body = {"/health": self.health, "/v1/models": self.models}.get(request.url.path)
            return httpx.Response(200 if body is not None else 404, json=body)

        monkeypatch.setattr(server, "_TRANSPORT", httpx.MockTransport(answer))
        monkeypatch.setattr(server, "server_pid", lambda config_dir: 4242 if started else None)

    async def activate(self, **kw):
        return await strata.StrataStrategy().activate(self.spec, self.config_dir, BASE, peer=self.peer, **kw)

    @property
    def copy(self) -> dict:
        return json.loads(strata.copy_path(self.config_dir, 8083).read_text("utf-8"))


@pytest.fixture
def make_world(tmp_path, monkeypatch, popen):  # noqa: F811
    return lambda config=None, **kw: World(tmp_path, monkeypatch, popen, config, **kw)


@pytest.fixture
def world(make_world):
    return make_world()


async def test_a_strata_record_launches_through_its_row_end_to_end(world, popen, monkeypatch):  # noqa: F811
    for name in ("STRATA_SKIP_SHA256", "STRATA_UPDATE_TRUSTED_KEYS", "STRATA_KEEP_LEFTOVERS", "HF_ENDPOINT"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("STRATA_NO_PRESET", "")
    live = await world.activate(autosense=None)
    engine, copy = str(world.engine), str(strata.copy_path(world.config_dir, 8083))
    assert popen[0]["cmd"] == [
        f"{engine}/.venv/bin/python", f"{engine}/serve/server.py", "--engine", "strata", "--config", copy,
        "--port", "8083", "--host", "127.0.0.1", "--offline"]
    assert popen[0]["cwd"] == engine
    assert popen[0]["env"]["STRATA_NO_PRESET"] == "1"
    assert not {n for n in popen[0]["env"] if n.startswith("STRATA_")} - {"STRATA_NO_PRESET"} and "HF_ENDPOINT" not in popen[0]["env"]
    assert live.dropped_env == ("HF_ENDPOINT", "STRATA_KEEP_LEFTOVERS", "STRATA_NO_PRESET", "STRATA_SKIP_SHA256", "STRATA_UPDATE_TRUSTED_KEYS")
    assert world.copy["model_name"] == SERVED
    assert world.copy["args"][world.copy["args"].index("--native") + 1] == str(world.shard)
    assert live.served_models == [SERVED] and live.handle == 4242 and "/health" in world.requests


GIB = 2**30
SENSED = AutosenseConfig()
MISMATCH = (f"{SERVED}'s Strata config serves another file than its `model:` path — "
            "re-run Strata's setup with --gguf-dir, or fix the record.")


@pytest.fixture
def sensing(monkeypatch):
    monkeypatch.setattr(autosense, "free_memory", lambda ratios: FreeMemory(24 * GIB, 32 * GIB, "nvidia-smi"))
    monkeypatch.setattr(autosense, "_read_meminfo", lambda: {"MemTotal": 64 * GIB, "MemAvailable": 60 * GIB})


def with_args(*extra: str) -> Callable[[Path], dict]:
    def build(shard: Path) -> dict:
        config = strata_config(shard)
        config["args"] += extra
        return config
    return build


@pytest.mark.parametrize("planned", [False, True])
async def test_a_config_serving_another_file_is_refused_before_anything_starts(
        make_world, popen, sensing, planned):  # noqa: F811
    world = make_world(lambda shard: strata_config("/elsewhere/other.gguf"))
    with pytest.raises(server.LaunchRefused) as refused:
        await world.activate(autosense=SENSED if planned else None)
    assert str(refused.value) == MISMATCH
    assert popen == [] and not strata.copy_path(world.config_dir, 8083).exists()


@pytest.mark.parametrize("config,named", [
    (lambda shard: strata_config(shard, env={"X": "1"}), "sets env"),
    (with_args("--open"), "passes --open"),
    (with_args("-x"), "passes -x"),
    (with_args("--api-key=abc"), "passes --api-key"),
])
async def test_an_unchecked_key_or_flag_refuses_naming_it(make_world, popen, config, named):  # noqa: F811
    world = make_world(config)
    with pytest.raises(server.LaunchRefused, match=named):
        await world.activate(autosense=None)
    assert popen == []


async def test_a_negative_number_after_a_flag_is_a_value_not_a_flag(make_world, popen):  # noqa: F811
    world = make_world(with_args("--prefill", "-1"))
    await world.activate(autosense=None)
    assert popen and world.copy["args"][-2:] == ["--prefill", "-1"]
    assert [strata.is_flag(t) for t in ("-1", "-0.5", "-x", "--kv", "q8_0", "-")] == [False, False, True, True, False, True]


def max_context(copy: dict) -> str:
    return copy["args"][copy["args"].index("--max-context") + 1]


@pytest.mark.parametrize("planned", [False, True])
async def test_a_record_context_over_the_configs_window_is_the_copys_window(world, sensing, planned):
    world.spec = world.spec.model_copy(update={"context": 32768})
    await world.activate(autosense=SENSED if planned else None)
    assert max_context(world.copy) == "32768"


@pytest.mark.parametrize("planned", [False, True])
async def test_without_a_record_context_the_copy_keeps_the_configs_window(world, sensing, planned):
    await world.activate(autosense=SENSED if planned else None)
    assert max_context(world.copy) == "65536"


def test_a_window_the_config_never_set_is_appended_to_its_arguments(tmp_path):
    shard, _ = flash_next(tmp_path)
    config = strata_config(shard)
    at = config["args"].index("--max-context")
    del config["args"][at:at + 2]
    engine = strata.EngineConfig(b"", config, "")
    copy = strata.copy_of(engine, strata_record(tmp_path, shard), context=8192, port=8083, config_dir=tmp_path)
    assert copy["args"][-2:] == ["--max-context", "8192"]


def served_window(monkeypatch, bodies: dict):
    def get(url, **kw):
        if url not in bodies:
            raise httpx.ConnectError("down")
        return SimpleNamespace(json=lambda: bodies[url])

    monkeypatch.setattr(httpx, "get", get)
    return lambda: agent_context._probe_strata("http://h/v1", SERVED, {})


def test_the_served_window_is_the_models_n_ctx_and_the_trained_one_its_n_ctx_train(monkeypatch):
    probe = served_window(monkeypatch, {"http://h/v1/models": {"data": [
        {"id": SERVED, "meta": {"n_ctx": 65536, "n_ctx_train": 262144}}]}})
    assert probe() == agent_context.WindowProbe(65536, 262144)


def test_without_an_n_ctx_the_served_window_is_the_healths_max_context(monkeypatch):
    probe = served_window(monkeypatch, {"http://h/v1/models": {"data": [{"id": SERVED}]},
                                        "http://h/health": {"max_context": 65536}})
    assert probe() == agent_context.WindowProbe(65536, None)
    assert served_window(monkeypatch, {})() == agent_context.WindowProbe(None, None)


def _running(fake_proc, spec, *, exe):  # noqa: F811
    argv = (strata.interpreter(spec), strata.serve_py(spec), "--engine", "strata", "--config", "/c/8083.json",
            "--port", str(spec.port), "--host", "127.0.0.1")
    fake_proc.process(4242, argv=argv, exe=exe)
    record = procfs.read_process(4242)
    assert isinstance(record, procfs.ProcRecord)
    return record


def test_the_venv_python_serving_strata_matches_the_identity_and_the_engine_child_does_not(fake_proc, world):  # noqa: F811
    spec = world.spec
    identity = lifecycle.record_identity(spec)
    assert identity == strata.StrataStrategy().launch_identity(spec)
    assert procfs.identity_mismatch(_running(fake_proc, spec, exe=strata.interpreter(spec)), identity) is None
    assert procfs.identity_mismatch(_running(fake_proc, spec, exe=f"{world.engine}/engine/strata"), identity)


def _plan(world, *, keyed=False):
    sensed = lifecycle.sense_launch(world.spec, world.config_dir, SENSED)
    decision = server.launch_decision(world.spec, keyed)
    return sensed, lifecycle.plan_launch(world.spec, sensed, decision, autosense=SENSED, api_key_held=keyed)


def _script(world, *, keyed=False, function=None, plan=None, spec=None):
    sensed, planned = _plan(world, keyed=keyed)
    spec = spec or world.spec
    copy = strata.copy_of(
        sensed.engine, spec, context=strata.launch_context(planned, spec), port=spec.port, config_dir=world.config_dir)
    return strata.render_script(
        plan or planned, spec, copy, strata.copy_path(world.config_dir, spec.port), name="swift", version="0.19.1",
        key_placeholder="key", visible=lambda text: text, function=function), strata.copy_text(copy)


def _heredoc(script: str) -> str:
    lines = script.split("\n")
    start = next(i for i, line in enumerate(lines) if line.endswith("<<'STRATA_COPY'")) + 1
    return "\n".join(lines[start:lines.index(strata.COPY_DELIMITER, start)]) + "\n"


def test_the_script_writes_the_copy_then_execs_the_venv_python_from_the_engine_dir(world, sensing):
    script, copy = _script(world, keyed=True)
    lines = script.split("\n")
    copy_file = strata.copy_path(world.config_dir, 8083)
    assert lines[0].startswith("# swift — ") and lines[0].endswith("(0.19.1)")
    assert lines[1] == ("# window: 65,536 (--max-context); environment: STRATA_NO_PRESET=1 set; STRATA_*/HF_ENDPOINT are dropped "
                        "when localharness launches it — your shell's are not removed by this script")
    assert lines[2] == (f"# writes {copy_file}, the file localharness start uses for this port — "
                        "stop the managed server first")
    assert lines[3] == "# STRATA_API_KEY=<key>"
    assert lines[4:6] == [f"mkdir -p -m 700 {copy_file.parent}", f"cat > {copy_file} <<'STRATA_COPY'"]
    assert lines[-2] == f"chmod 600 {copy_file}"
    assert lines[-1] == (f"cd {world.engine} && exec env STRATA_NO_PRESET=1 .venv/bin/python serve/server.py "
                         f"--engine strata --config {copy_file} --port 8083 --host 127.0.0.1 --offline")
    assert _heredoc(script) == copy


async def test_the_script_and_activate_start_the_same_process_from_the_same_bytes(world, sensing, popen):  # noqa: F811
    await world.activate(autosense=SENSED, api_key="k-secret-123")
    script, _ = _script(world, keyed=True)
    assert _heredoc(script) == strata.copy_path(world.config_dir, 8083).read_text("utf-8")
    assert shlex.split(script.split("\n")[-1]) == [
        "cd", str(world.engine), "&&", "exec", "env", "STRATA_NO_PRESET=1", ".venv/bin/python", "serve/server.py", *popen[0]["cmd"][2:]]
    assert popen[0]["env"]["STRATA_NO_PRESET"] == "1"
    assert "k-secret-123" not in script and popen[0]["env"]["STRATA_API_KEY"] == "k-secret-123"
    assert "k-secret-123" not in " ".join(popen[0]["cmd"])


def test_the_script_sets_the_launch_environment_it_names_in_its_head(world, sensing):
    script, _ = _script(world)
    env = " ".join(f"{k}={v}" for k, v in RUNTIMES['strata'].launch_env.items())
    assert f"environment: {env} set; {'/'.join(RUNTIMES['strata'].scrub)} are dropped" in script
    assert f"exec env {env} .venv/bin/python" in script


def test_an_unkeyed_script_prints_no_key_line(world, sensing):
    assert "STRATA_API_KEY=" not in _script(world)[0]


def test_the_delimiter_is_quoted_and_no_copy_line_equals_it(world, sensing):
    world.spec = world.spec.model_copy(update={"served_name": f"{strata.COPY_DELIMITER}$(id)`x`"})
    script, copy = _script(world)
    assert "<<'STRATA_COPY'" in script and "$(id)`x`" in _heredoc(script)
    assert strata.COPY_DELIMITER not in copy.split("\n")


def test_a_path_with_a_space_is_one_quoted_token(world, sensing):
    spec = world.spec.model_copy(update={"engine_dir": "/opt/my engine"})
    plan = SimpleNamespace(argv=strata.argv(spec, config_copy="/c/a b.json"), serve_kwargs={"context": None}, env_names=())
    script, _ = _script(world, plan=plan, spec=spec)
    assert script.split("\n")[-1].startswith("cd '/opt/my engine' && exec env STRATA_NO_PRESET=1 .venv/bin/python serve/server.py")
    assert "--config '/c/a b.json'" in script


def test_a_function_wraps_the_body_and_leaves_the_here_document_at_column_zero(world, sensing):
    script, copy = _script(world, function="serve_swift")
    lines = script.split("\n")
    assert lines[:2] == ["serve_swift() {", "  ("] and lines[-2:] == ["  )", "}"]
    assert _heredoc(script) == copy and strata.COPY_DELIMITER in lines
    assert lines[-3].startswith(f"    cd {world.engine} && exec")
    assert lines[-4].startswith("    chmod 600 ")
