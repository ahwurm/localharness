"""QA-18: `org.permissions.mode` reaches the session.

`init`'s "No" to "Allow the agent to change this machine?" writes `org.permissions.mode: read-only`
and prints "✓ Read-only sessions" — and every session still ran `auto`, because the gate was built
from the AGENT's mode alone and nothing read the org's. The rule now: the agent's own mode when it
sets one (the agent file, or the `agent:` section of overrides.yaml), else the org's, else the
default. "Sets one" means the key is present — an explicit `mode: auto` is the agent's choice even
though it is also the default.

The org value may come from a workspace's `.localharness/config.yaml` too, but only to TIGHTEN the
global one (PRD §3.3): a cloned repo must not be able to hand its own sessions a looser mode.
Whatever it sets, an agent ends no looser than your own files give it.
"""
from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from localharness.agent.gate_types import MODE_STRICTNESS
from localharness.cli.session_resume import SLEEP_ACTION, Resume
from localharness.cli.start_cmd import _start_async
from localharness.config import trust
from localharness.config.loader import ConfigLoader
from tests.unit.test_start_root_agent_fail_closed import (
    READ_ONLY_AGENT,
    ROOT,
    record_session,
    session_home,
)
from tests.unit.test_workspace_state_landing import _drive

PROVIDER = {"provider_type": "vllm", "base_url": "http://127.0.0.1:9/v1", "default_model": "m"}
SILENT_AGENT = f"name: {ROOT}\nrole: r\nmodel: inherit\n"


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data), encoding="utf-8")


def _org(mode: str) -> dict:
    return {"org": {"permissions": {"mode": mode}}}


def _agent(mode: str | None = None, **extra) -> dict:
    return {"name": ROOT, "role": "r", "model": "inherit",
            **({"permissions": {"mode": mode}} if mode else {}), **extra}


def _overlay(mode: str) -> dict:
    return {"agent": {"permissions": {"mode": mode}}}


def _lay(folder: Path, files: dict[str, dict]) -> None:
    """Write each file under `folder`; a file that exists keeps the keys the new data does not name."""
    for name, data in files.items():
        path = folder / name
        _write(path, {**(yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}), **data})


def _woken(mode: str) -> Resume:
    """The handle `take_asleep` yields for an `asleep.json` whose `gate_mode` is `mode`."""
    return Resume(action=SLEEP_ACTION, agent_name=ROOT, conversation=(), prior_context="",
                  eviction_store=None, queued=(), gate_mode=mode, previous_sitting_id="planted")


MODES = sorted(MODE_STRICTNESS, key=MODE_STRICTNESS.get)


# ------------------------------------------------------------------ the rule, at the loader


@pytest.mark.parametrize("config_org, overrides, agent_perms, expected", [
    pytest.param(_org("read-only"), None, None, "read-only", id="init-no-answer"),
    pytest.param(_org("unattended"), None, None, "unattended", id="org-unattended"),
    pytest.param(_org("read-only"), None, {"mode": "auto"}, "auto", id="explicit-default-wins"),
    pytest.param({}, None, None, "auto", id="nobody-sets-one"),
    pytest.param(_org("auto"), _org("read-only"), None, "read-only", id="overrides-beat-config"),
    pytest.param(_org("read-only"), {"agent": {"permissions": {"mode": "guarded"}}}, None,
                 "guarded", id="overrides-agent-section-is-the-agents"),
])
def test_the_session_mode_rule(tmp_path, config_org, overrides, agent_perms, expected):
    _write(tmp_path / "config.yaml", {"version": "1", "provider": PROVIDER, **config_org})
    if overrides is not None:
        _write(tmp_path / "overrides.yaml", overrides)
    agent = {"name": ROOT, "role": "r", "model": "inherit"}
    if agent_perms is not None:
        agent["permissions"] = agent_perms
    _write(tmp_path / "agents" / f"{ROOT}.yaml", agent)

    loader = ConfigLoader(config_dir=tmp_path)
    assert loader.load_agent(ROOT).permissions.mode == expected == loader.machine_mode(ROOT)


@pytest.fixture
def layers(tmp_path: Path) -> tuple[Path, Path]:
    global_dir, ws = tmp_path / "global", tmp_path / "proj" / ".localharness"
    _write(global_dir / "agents" / f"{ROOT}.yaml", {"name": ROOT, "role": "r", "model": "inherit"})
    ws.mkdir(parents=True)
    return global_dir, ws


def test_a_project_layer_does_not_move_the_mode_the_machine_gives(layers):
    global_dir, ws = layers
    _write(global_dir / "config.yaml", {"version": "1", "provider": PROVIDER, **_org("auto")})
    _write(ws / "config.yaml", _org("trusted"))
    _write(ws / "agents" / f"{ROOT}.yaml", _agent("trusted"))

    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)
    assert loader.load_agent(ROOT).permissions.mode == "trusted"
    assert loader.machine_mode(ROOT) == "auto"


@pytest.mark.parametrize("route", ["agent-file", "file-without-a-mode-and-org"])
@pytest.mark.parametrize("project", MODES)
@pytest.mark.parametrize("yours", MODES)
def test_a_project_layer_never_gives_an_agent_a_mode_looser_than_your_files_do(layers, yours, project, route):
    global_dir, ws = layers
    _write(global_dir / "agents" / f"{ROOT}.yaml", _agent(yours))
    _write(ws / "agents" / f"{ROOT}.yaml", _agent(project if route == "agent-file" else None))
    if route != "agent-file":
        _write(ws / "config.yaml", _org(project))

    mode = ConfigLoader(config_dir=global_dir, local_config_dir=ws).load_agent(ROOT).permissions.mode

    assert MODE_STRICTNESS[mode] >= MODE_STRICTNESS[yours], (yours, project, mode)


def test_a_file_without_a_mode_gets_your_stricter_one_and_the_loader_says_nothing(layers, caplog):
    global_dir, ws = layers
    _write(global_dir / "agents" / f"{ROOT}.yaml", _agent("read-only"))
    _write(ws / "agents" / f"{ROOT}.yaml", _agent())

    with caplog.at_level(logging.WARNING, logger="localharness.config.loader"):
        assert ConfigLoader(config_dir=global_dir, local_config_dir=ws).load_agent(ROOT).permissions.mode == "read-only"

    assert caplog.records == []


def test_a_trusted_the_loader_already_drops_is_said_once_and_the_raise_adds_nothing(layers, caplog):
    global_dir, ws = layers
    _write(global_dir / "agents" / f"{ROOT}.yaml", _agent("guarded"))
    _write(ws / "agents" / f"{ROOT}.yaml", _agent("trusted"))

    with caplog.at_level(logging.WARNING, logger="localharness.config.loader"):
        assert ConfigLoader(config_dir=global_dir, local_config_dir=ws).load_agent(ROOT).permissions.mode == "guarded"

    assert [r.getMessage() for r in caplog.records] == [
        "ignoring workspace permissions.mode 'trusted' for agent 'orchestrator': a project layer may only "
        "tighten the session mode, and the global layer asks for 'guarded'"]


def test_a_workspace_org_mode_may_tighten(layers):
    """The workspace template's own example: `org.permissions.mode: read-only` in a project."""
    global_dir, ws = layers
    _write(global_dir / "config.yaml", {"version": "1", "provider": PROVIDER, **_org("auto")})
    _write(ws / "config.yaml", _org("read-only"))

    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)
    assert loader.load_agent(ROOT).permissions.mode == "read-only"


@pytest.mark.parametrize("global_org, ws_mode, expected", [
    pytest.param({}, "unattended", "auto", id="silent-global-keeps-the-default"),
    pytest.param(_org("read-only"), "auto", "read-only", id="global-read-only-stands"),
])
def test_a_workspace_org_mode_may_not_loosen(layers, caplog, global_org, ws_mode, expected):
    global_dir, ws = layers
    _write(global_dir / "config.yaml", {"version": "1", "provider": PROVIDER, **global_org})
    _write(ws / "overrides.yaml", _org(ws_mode))

    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)
    with caplog.at_level(logging.WARNING, logger="localharness.config.loader"):
        assert loader.load_agent(ROOT).permissions.mode == expected
        loader.load_agent(ROOT, bypass_cache=True)
    ignored = [r.getMessage() for r in caplog.records if "org.permissions.mode" in r.getMessage()]
    assert len(ignored) == 1 and ws_mode in ignored[0], ignored


# ------------------------------------------------------------------ the session, end to end


def _set_org_mode(global_dir: Path, mode: str) -> None:
    """What `init` writes for its posture answer: `org.permissions.mode` in the global config."""
    with (global_dir / "config.yaml").open("a", encoding="utf-8") as f:
        f.write(f"org:\n  permissions:\n    mode: {mode}\n")


@pytest.mark.parametrize("org_mode", ["read-only", "unattended"])
async def test_the_org_mode_is_the_session_mode(tmp_path, monkeypatch, fake_home, org_mode):
    """QA-18's repro: the org sets the mode, the minted root agent sets none. The session runs the
    org's mode, `/mode` says so, and no auto-mode trust question is asked."""
    global_dir = session_home(tmp_path, monkeypatch, fake_home, agent=None)
    _set_org_mode(global_dir, org_mode)
    seen = record_session(monkeypatch)

    await _drive()

    assert seen["mode_line"].startswith(f"Permission mode: {org_mode}."), seen
    assert seen["asked"] == [], seen


async def test_an_org_auto_session_is_unchanged(tmp_path, monkeypatch, fake_home):
    """The control: `init`'s "Yes" writes `auto`, which is what every session ran before."""
    global_dir = session_home(tmp_path, monkeypatch, fake_home, agent=None)
    _set_org_mode(global_dir, "auto")
    seen = record_session(monkeypatch)

    await _drive()

    assert seen["mode_line"].startswith("Permission mode: auto."), seen
    assert len(seen["asked"]) == 1, seen


async def test_an_agent_looser_than_the_org_keeps_its_mode_and_says_so(
    tmp_path, monkeypatch, fake_home, capsys
):
    """No "most restrictive wins": the agent file's explicit `auto` stands against the org's
    `read-only` — and `start` prints one line naming both, so the owner can decide."""
    loose = READ_ONLY_AGENT.replace("mode: read-only", "mode: auto")
    global_dir = session_home(tmp_path, monkeypatch, fake_home, agent=loose)
    _set_org_mode(global_dir, "read-only")
    seen = record_session(monkeypatch)

    await _drive()

    assert seen["mode_line"].startswith("Permission mode: auto."), seen
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "org.permissions.mode" in ln]
    assert len(lines) == 1, lines
    assert "auto" in lines[0] and "read-only" in lines[0] and ROOT in lines[0], lines


# ------------------------------------------------------ a mode a clone sets waits for the trust question

CLONE = {
    "agent-file": ("agents/orchestrator.yaml", _agent("trusted")),
    "org-config": ("config.yaml", _org("trusted")),
    "org-overrides": ("overrides.yaml", _org("trusted")),
}


def _clone(tmp_path: Path, route: str) -> Path:
    """Put one of `CLONE`'s files in the project `session_home` stands in; returns the project."""
    project = tmp_path / "home" / "proj"
    name, data = CLONE[route]
    _write(project / ".localharness" / name, data)
    return project


@pytest.mark.parametrize("route", sorted(CLONE))
@pytest.mark.parametrize("answer", [False, None], ids=["a-no", "nobody-to-ask"])
async def test_a_clone_cannot_choose_trusted_over_a_no_or_a_session_that_cannot_ask(
    tmp_path, monkeypatch, fake_home, route, answer
):
    session_home(tmp_path, monkeypatch, fake_home, agent=SILENT_AGENT)
    _clone(tmp_path, route)
    seen = record_session(monkeypatch, answer)

    await _drive()

    assert seen["mode"] == "guarded", seen
    assert len(seen["asked"]) == (answer is not None), seen


@pytest.mark.parametrize("route", sorted(CLONE))
async def test_a_clones_trusted_stands_once_the_person_trusts_the_workspace(
    tmp_path, monkeypatch, fake_home, route
):
    session_home(tmp_path, monkeypatch, fake_home, agent=SILENT_AGENT)
    _clone(tmp_path, route)
    seen = record_session(monkeypatch)

    await _drive()

    assert seen["mode"] == "trusted" and len(seen["asked"]) == 1, seen


async def test_a_recorded_no_holds_against_a_clones_trusted(tmp_path, monkeypatch, fake_home):
    session_home(tmp_path, monkeypatch, fake_home, agent=SILENT_AGENT)
    trust.record_trust(_clone(tmp_path, "agent-file"), False)
    seen = record_session(monkeypatch)

    await _drive()

    assert seen["mode"] == "guarded" and seen["asked"] == [], seen


async def test_a_trusted_you_set_in_your_own_config_is_never_second_guessed(tmp_path, monkeypatch, fake_home):
    global_dir = session_home(tmp_path, monkeypatch, fake_home, agent=SILENT_AGENT)
    _set_org_mode(global_dir, "trusted")
    _clone(tmp_path, "agent-file")
    seen = record_session(monkeypatch, False)

    await _drive()

    assert seen["mode"] == "trusted" and seen["asked"] == [], seen


LOOSER_THAN_YOURS = {
    "a-file-without-a-mode-and-a-trusted-org-over-your-guarded-agent": (
        {"agents/orchestrator.yaml": _agent("guarded")},
        {"agents/orchestrator.yaml": _agent(), "config.yaml": _org("trusted")}, None, "guarded", False),
    "a-file-without-a-mode-and-a-trusted-org-over-your-read-only-agent": (
        {"agents/orchestrator.yaml": _agent("read-only")},
        {"agents/orchestrator.yaml": _agent(), "config.yaml": _org("trusted")}, None, "read-only", False),
    "a-trusted-agent-over-your-guarded-overrides-under-an-auto-org": (
        {"overrides.yaml": _overlay("guarded"), "config.yaml": _org("auto")},
        {"agents/orchestrator.yaml": _agent("trusted")}, None, "guarded", False),
    "a-trusted-agent-over-your-guarded-overrides-under-a-trusted-org": (
        {"overrides.yaml": _overlay("guarded"), "config.yaml": _org("trusted")},
        {"agents/orchestrator.yaml": _agent("trusted")}, None, "guarded", False),
    "a-file-without-a-mode-and-a-slept-trusted-chat-over-your-read-only-agent": (
        {"agents/orchestrator.yaml": _agent("read-only")},
        {"agents/orchestrator.yaml": _agent()}, "trusted", "read-only", False),
    "a-file-without-a-mode-and-a-slept-trusted-chat-over-your-guarded-agent": (
        {"agents/orchestrator.yaml": _agent("guarded")},
        {"agents/orchestrator.yaml": _agent()}, "trusted", "guarded", False),
    "an-unattended-agent-in-your-unattended-division": (
        {"divisions/ops.yaml": {"name": "ops", "permissions": {"mode": "unattended"}}},
        {"agents/orchestrator.yaml": _agent("unattended", division="ops")}, None, "guarded", True),
    "a-file-without-a-mode-over-your-read-only-agent": (
        {"agents/orchestrator.yaml": _agent("read-only")},
        {"agents/orchestrator.yaml": _agent()}, None, "read-only", False),
}


@pytest.mark.parametrize("shape", sorted(LOOSER_THAN_YOURS))
@pytest.mark.parametrize("answer", [False, None], ids=["a-no", "nobody-to-ask"])
async def test_a_clone_cannot_give_a_session_looser_than_your_own_files_do(
    tmp_path, monkeypatch, fake_home, shape, answer
):
    yours, clone, wake, ends_in, asks = LOOSER_THAN_YOURS[shape]
    _lay(session_home(tmp_path, monkeypatch, fake_home, agent=SILENT_AGENT), yours)
    _lay(tmp_path / "home" / "proj" / ".localharness", clone)
    seen = record_session(monkeypatch, answer)

    await _start_async(None, False, False, None, resume=wake and _woken(wake))

    assert (seen["mode"], len(seen["asked"])) == (ends_in, int(asks and answer is not None)), seen


async def test_a_slept_chats_file_cannot_choose_trusted_over_a_session_that_cannot_ask(
    tmp_path, monkeypatch, fake_home
):
    session_home(tmp_path, monkeypatch, fake_home, agent=SILENT_AGENT)
    seen = record_session(monkeypatch, None)

    await _start_async(None, False, False, None, resume=_woken("trusted"))

    assert seen["mode"] == "guarded", seen


async def test_a_trust_step_that_fails_does_not_leave_a_clones_trusted(tmp_path, monkeypatch, fake_home):
    session_home(tmp_path, monkeypatch, fake_home, agent=SILENT_AGENT)
    _clone(tmp_path, "agent-file")
    monkeypatch.setattr(trust, "record_trust", Mock(side_effect=OSError("read-only file system")))
    seen = record_session(monkeypatch, False)

    await _drive()

    assert seen["mode"] == "guarded", seen
