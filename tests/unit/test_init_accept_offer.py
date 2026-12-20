"""`localharness init --no-input --accept-offer`: the download offer answered yes ahead of time, for the row `init --plan` shows.
The hub is never reached: `download_file` is a stub that returns a real tiny GGUF, whose size and sha256 sit on the row."""
from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

import localharness.cli.init_cmd as init_cmd
from localharness.cli import library, workspace
from localharness.cli.app import app
from localharness.cli.workspace import consent_given, decide_machine_trust
from localharness.config import trust
from localharness.config.models import ManagedServerConfig
from localharness.provider import model_library
from localharness.provider import server as managed_server
from localharness.provider.refarch import DGX_SPARK, RTX_4060
from localharness.tools.builtin.python_tool import _agent_command_marker
from tests.unit.test_init_discovery_records import _model
from tests.unit.test_init_plan import (  # noqa: F401  (fixtures)
    ANSWERING,
    GB10,
    MACHINES,
    Machine,
    lab,
    lines,
    tree,
)
from tests.unit.test_init_core_setup import _hermetic  # noqa: F401  (autouse fixture)

NO_FLAGS = ("--no-input", "--accept-offer")
OTHER = {"file": "agents/x.yaml", "kind": "mcp_server", "name": "srv", "shown": "cmd", "env": [], "headers": []}


@pytest.fixture
def hub(tmp_path, monkeypatch, lab):  # noqa: F811
    """A stub hub and a roomy disk; `row` is the 8 GB row with the stub file's size and sha256."""
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    hf = tmp_path / "hf"
    model = _model(hf / "model.gguf")
    data = model.read_bytes()
    row = replace(RTX_4060, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    calls: list[dict] = []

    def download_file(repo, file, *, revision=None):
        calls.append({"repo": repo, "file": file, "revision": revision})
        return str(model)

    monkeypatch.setattr(managed_server, "download_file", download_file)
    monkeypatch.setattr(library, "_cache_space", lambda: (tmp_path / "hfcache", 10**12))
    monkeypatch.setattr(init_cmd, "_unit_import", lambda config_path, only_port=None: (None, None))
    machine = Machine(llama=True, rows=(row, DGX_SPARK))

    def run(*flags, machine=machine, **kw):
        return lab(machine, *NO_FLAGS, *flags, plan=False, **kw)

    return SimpleNamespace(lab=lab, row=row, calls=calls, machine=machine, run=run, cfg=lab.cfg, home=lab.home, hf=hf)


def _config(cfg) -> None:
    (cfg / "config.yaml").write_text(
        "version: '1'\nprovider:\n  provider_type: unknown\n  base_url: http://h:1/v1\n  api_key: none\n"
        "  default_model: m\n  available_models: [m]\norg:\n  default_model: m\n")


def _recorded(cfg):
    return trust.recorded_machine(cfg)


def test_it_fetches_the_row_once_and_writes_a_record_that_is_adopted(hub) -> None:
    result = hub.run()
    assert result.exit_code == 0, result.output
    assert hub.calls == [{"repo": hub.row.repo, "file": hub.row.file, "revision": hub.row.revision}]
    assert (hub.cfg / "config.yaml").exists()
    rec = _recorded(hub.cfg)
    assert rec is not None and {"server.model", "server.runtime"} <= {e["name"] for e in rec["entries"]}
    assert f"Reference row {hub.row.key} is {hub.row.status}: {hub.row.page}" in result.stdout


def test_the_marker_makes_the_flag_count_as_not_given(hub, monkeypatch) -> None:
    monkeypatch.setattr(workspace, "_stdin_is_a_terminal", lambda: True)
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: True)
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    result = hub.run()
    assert result.exit_code == 1 and "No local LLM detected" in result.stdout
    assert hub.calls == [] and not (hub.cfg / "config.yaml").exists() and _recorded(hub.cfg) is None
    assert consent_given(True) is False


def test_the_python_tools_process_fetches_nothing(hub) -> None:
    with _agent_command_marker():
        result = hub.run()
    assert result.exit_code == 1 and hub.calls == [] and _recorded(hub.cfg) is None


def test_the_first_record_covers_every_kind_over_only_what_was_written(hub, monkeypatch) -> None:
    assert hub.run().exit_code == 0
    rec = _recorded(hub.cfg)
    assert set(rec["kinds"]) == trust.MACHINE_KINDS
    real = trust.machine_snapshot
    monkeypatch.setattr(trust, "machine_snapshot", lambda d: sorted([*real(d), OTHER], key=trust._entry_key))
    before = _recorded(hub.cfg)
    decided = decide_machine_trust(hub.cfg, ask=False, launching=True)
    assert ("mcp_server", "srv") in decided.withheld.get("agents/x.yaml", frozenset())
    assert _recorded(hub.cfg) == before


def test_a_binary_on_path_is_written_and_not_adopted(hub) -> None:
    result = hub.run()
    assert result.exit_code == 0
    names = {e["name"] for e in _recorded(hub.cfg)["entries"]}
    assert "server.binary" not in names and "server.model" in names
    assert "server.binary /opt/llama-server was found on PATH and is not confirmed: localharness start asks about it" in result.stdout
    assert "/opt/llama-server" in (hub.cfg / "config.yaml").read_text()
    decided = decide_machine_trust(hub.cfg, ask=False, launching=True)
    assert any(name == "server.binary" for _, name in decided.withheld.get("config.yaml", frozenset()))


def _managed(root):
    build = root / "runtimes" / "llamacpp" / "b1-cuda-12.8-x64"
    build.mkdir(parents=True)
    (build / "llama-server").write_text("#!/bin/sh\n")
    (root / "runtimes" / "llamacpp" / "current").symlink_to(build.name)


@pytest.mark.parametrize("linked", [False, True])
def test_a_binary_localharness_installed_is_adopted_also_through_a_symlinked_config(hub, tmp_path, linked) -> None:
    real = tmp_path / "real-cfg"
    real.mkdir()
    _managed(real)
    cfg = hub.cfg
    if linked:
        cfg.symlink_to(real)
    else:
        real.rename(cfg)
    result = hub.run(machine=replace(hub.machine, llama=False))
    assert result.exit_code == 0, result.output
    names = {e["name"] for e in _recorded(cfg)["entries"]}
    assert "server.binary" in names
    assert "was found on PATH" not in result.stdout
    assert decide_machine_trust(cfg, ask=False, launching=True).withheld == {}


@pytest.mark.parametrize("name", ["no gpu", "a card smaller than every row", "windows", "a card another process holds"])
def test_a_machine_that_cannot_serve_a_row_fetches_nothing_and_says_the_plan_result(hub, name) -> None:
    machine, code, expected = MACHINES[name]
    result = hub.run(machine=replace(machine, llama=True))
    assert (result.exit_code, hub.calls) == (1, [])
    assert "No local LLM detected" in result.stdout
    assert [x for x in expected if x.startswith("result: ")][0] in result.stderr
    assert not (hub.cfg / "config.yaml").exists()


@pytest.mark.parametrize("name", MACHINES)
def test_plan_and_accept_offer_pick_the_same_row(hub, name) -> None:
    machine, code, _ = MACHINES[name]
    machine = replace(machine, llama=True)
    plan = lines(hub.lab(machine))
    accepted = hub.lab(machine, *NO_FLAGS, plan=False)
    model = next((x for x in plan if x.startswith("model: ")), None)
    row = next((x for x in plan if x.startswith("row: ")), None)
    if model and row.startswith("row: rtx-4060 ") and not any(x.startswith(("found: ", "config: ")) for x in plan):
        assert [f"model: {c['repo']}/{c['file']}" for c in hub.calls] == [model.split(" · ")[0]], name
    else:
        assert hub.calls == [], name
        if code and not machine.detected.found:
            assert [x for x in plan if x.startswith("result: ")][0] in accepted.stderr, name


def test_a_gguf_under_the_model_roots_is_not_fetched_over(hub) -> None:
    _model(hub.home / "models" / "found.gguf")
    result = hub.run()
    assert (result.exit_code, hub.calls) == (1, [])
    assert result.stderr.startswith("a model is already on this machine (found, ~/models/found.gguf); --accept-offer fetches nothing here: "
                                    "run localharness init on a terminal. If ~/models/found.gguf is the file an earlier --accept-offer "
                                    "fetched before it stopped, delete it and run this again")
    assert not (hub.cfg / "config.yaml").exists()
    assert any("found: found — ~/models/found.gguf" in x for x in lines(hub.lab(hub.machine)))


def test_at_a_terminal_the_flag_alone_asks_nothing_about_a_model_found(hub, monkeypatch) -> None:
    monkeypatch.setattr(workspace, "_stdin_is_a_terminal", lambda: True)
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: True)
    monkeypatch.setattr(library.interview, "ask", lambda *a, **k: pytest.fail("a question"))
    _model(hub.home / "models" / "found.gguf")
    result = hub.lab(hub.machine, "--accept-offer", plan=False)
    assert (result.exit_code, hub.calls) == (1, [])
    assert "a model is already on this machine (found, ~/models/found.gguf)" in result.stderr
    assert not (hub.cfg / "config.yaml").exists() and not model_library.library_path(hub.cfg).exists()


def test_a_gguf_declined_earlier_is_not_fetched_over(hub) -> None:
    path = _model(hub.home / "models" / "found.gguf")
    lib = model_library.library_path(hub.cfg)
    seen = model_library.scan(["~/models"], frozenset(), lib, scope="all", rank=list, first_run=True)
    seen.library.marked(declined=[os.path.realpath(path)], dropped=()).save(lib, merge=True)
    result = hub.run()
    assert (result.exit_code, hub.calls) == (1, [])
    assert "a model is already on this machine (found, ~/models/found.gguf)" in result.stderr
    assert not (hub.cfg / "config.yaml").exists()


def test_a_user_unit_that_names_a_model_is_not_fetched_over(hub, monkeypatch) -> None:
    server = ManagedServerConfig(runtime="llamacpp", model="/srv/m.gguf", served_name="m", port=8081, binary="/opt/llama-server")
    unit = library.InitRecords(server=server, served="m")
    monkeypatch.setattr(init_cmd, "_unit_import", lambda config_path, only_port=None: (unit, None))
    result = hub.run()
    assert (result.exit_code, hub.calls) == (1, [])
    assert "a model is already on this machine (m, /srv/m.gguf); --accept-offer fetches nothing here" in result.stderr
    assert not (hub.cfg / "config.yaml").exists()


def test_a_server_that_answers_is_used_and_its_record_is_not_adopted(hub, monkeypatch) -> None:
    server = ManagedServerConfig(runtime="llamacpp", model="/srv/m.gguf", served_name="m1", port=8081, binary="/x/llama-server")
    listener = library.InitRecords(server=server, served="m1", block_in_receipt=True)
    monkeypatch.setattr(init_cmd, "_import_listener", lambda config_path, result: listener)
    result = hub.run(machine=replace(hub.machine, detected=ANSWERING))
    assert result.exit_code == 0, result.output
    assert "a server already answers at http://localhost:8081/v1; init uses it" in result.stdout
    assert hub.calls == [] and (hub.cfg / "config.yaml").exists() and _recorded(hub.cfg) is None


def test_a_server_that_answers_and_lists_no_model_stops(hub, monkeypatch) -> None:
    monkeypatch.setattr(init_cmd, "_import_listener", lambda config_path, result: None)
    result = hub.run(machine=replace(hub.machine, detected=replace(ANSWERING, models=[])))
    assert result.exit_code == 1 and "No models available at detected endpoint" in result.stderr
    assert hub.calls == [] and not (hub.cfg / "config.yaml").exists()


@pytest.mark.parametrize("flag", [["--endpoint", "http://h:1/v1"], ["--model", "m"], ["--workspace"], ["-e", "http://h:1/v1"]])
@pytest.mark.parametrize("env", [{}, {"LOCALHARNESS_ENDPOINT": "http://h:1/v1"}])
def test_a_flag_that_names_another_server_is_refused_and_nothing_is_written(hub, flag, env) -> None:
    result = hub.run(*flag, env=env)
    assert (result.exit_code, result.stderr.strip()) == (
        2, "--accept-offer fetches the reference model, so it takes no --workspace, --endpoint or --model")
    assert hub.calls == [] and not hub.cfg.exists()


@pytest.mark.parametrize("variables", [["LOCALHARNESS_ENDPOINT"], ["LOCALHARNESS_MODEL"], ["LOCALHARNESS_ENDPOINT", "LOCALHARNESS_MODEL"]])
def test_a_variable_that_names_another_server_is_named_and_nothing_is_fetched(hub, variables) -> None:
    result = hub.run(env={v: "http://h:1/v1" if "ENDPOINT" in v else "m" for v in variables})
    assert result.exit_code == 1 and hub.calls == [] and not hub.cfg.exists()
    for v in variables:
        assert (f"{v} is set, and it decides what init sets up; --accept-offer fetches the reference model: "
                "unset it, or run without --accept-offer") in result.stderr


def test_a_kept_config_stops_the_flag_and_the_folder_is_as_it_was(hub) -> None:
    hub.cfg.mkdir()
    _config(hub.cfg)
    before = tree(hub.cfg)
    result = hub.run()
    assert result.exit_code == 1 and hub.calls == []
    assert result.stderr.strip() == (f"a config already exists at {hub.cfg}/config.yaml, so init keeps it and fetches nothing; "
                                     "to start over: localharness init --force --no-input --accept-offer")
    assert tree(hub.cfg) == before
    kept = hub.lab(hub.machine, "--no-input", plan=False)
    assert kept.exit_code == 0, kept.output
    assert hub.lab(hub.machine, *NO_FLAGS, "--force", plan=False).exit_code == 0 and len(hub.calls) == 1


def test_a_kept_config_and_a_model_here_name_the_model_and_never_force(hub) -> None:
    hub.cfg.mkdir()
    _config(hub.cfg)
    _model(hub.home / "models" / "found.gguf")
    hub.lab(hub.machine, "--no-input", plan=False)
    result = hub.run()
    assert result.exit_code == 1
    assert "and a model is here (found, ~/models/found.gguf); init keeps the one and fetches nothing: " \
           "localharness model --autostart on --yes, then localharness doctor" in result.stderr
    assert "--force" not in result.stderr
    planned = hub.lab(hub.machine)
    assert "--force" not in planned.stdout


def test_an_unreadable_config_keeps_its_own_exit(hub) -> None:
    hub.cfg.mkdir()
    (hub.cfg / "config.yaml").write_text(": : not yaml [")
    result = hub.run()
    assert result.exit_code == 1 and "exists but cannot be read" in result.stdout + result.stderr and hub.calls == []


def test_without_llama_cpp_nothing_is_fetched(hub) -> None:
    result = hub.run(machine=replace(hub.machine, llama=False))
    assert (result.exit_code, hub.calls) == (1, [])
    assert result.stderr.strip() == "llama.cpp is not installed: localharness runtime install llamacpp, then run this again"


def test_a_vllm_row_is_not_installed_unattended(hub) -> None:
    result = hub.run(machine=Machine(reading=GB10, arch="aarch64", vllm=True))
    assert (result.exit_code, hub.calls) == (1, [])
    assert result.stderr.strip() == ("NVIDIA DGX Spark — GB10, 128 GB unified needs vLLM, which init installs with questions: "
                                     "run localharness init on a terminal.")


def test_too_little_disk_stops_before_the_fetch(hub, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(library, "_cache_space", lambda: (tmp_path / "hfcache", 1))
    result = hub.run()
    assert (result.exit_code, hub.calls) == (1, [])
    assert result.stderr.strip() == f"need {library._gb(hub.row.bytes)} free in {tmp_path / 'hfcache'}, 0.0 GB is free"


def test_a_file_that_does_not_verify_exits_1_and_records_nothing(hub) -> None:
    result = hub.run(machine=replace(hub.machine, rows=(replace(hub.row, sha256="0" * 64), DGX_SPARK)))
    assert result.exit_code == 1 and "nothing recorded" in result.stdout
    assert not (hub.cfg / "config.yaml").exists() and _recorded(hub.cfg) is None


def test_a_failed_download_exits_1(hub, monkeypatch) -> None:
    def broken(*a, **k):
        raise OSError("no route")

    monkeypatch.setattr(managed_server, "download_file", broken)
    result = hub.run()
    assert result.exit_code == 1 and "download failed: no route" in result.stderr


def test_the_flag_has_no_variable_behind_it() -> None:
    import typer.main
    command = typer.main.get_command(app).commands["init"]
    option = next(p for p in command.params if p.name == "accept_offer")
    assert option.envvar is None and option.opts == ["--accept-offer"]
