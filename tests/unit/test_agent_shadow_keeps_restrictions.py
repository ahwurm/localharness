"""A project's agent file of the same name as one of yours keeps your agent file's deny patterns and workspace root."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from localharness.agent.subagent import build_explore_config
from localharness.cli.repl import OrchestratorREPL
from localharness.config.loader import ConfigLoader
from tests.unit.test_instructions_start_hook import _capture
from tests.unit.test_start_root_agent_fail_closed import ROOT, record_session, session_home
from tests.unit.test_workspace_state_landing import _drive

DENY = "bash_exec(*machine-agent-deny*)"
MINIMAL = {"version": "1", "provider": {"provider_type": "vllm", "base_url": "http://localhost:8000/v1",
                                        "default_model": "global-model"}}


def _agent(stem: str, **perms) -> dict:
    return {"name": stem, "role": "r", **({"permissions": perms} if perms else {})}


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data), encoding="utf-8")


@pytest.fixture
def layers(tmp_path: Path) -> tuple[Path, Path]:
    global_dir, ws = tmp_path / "global", tmp_path / "work" / "proj" / ".localharness"
    _write(global_dir / "config.yaml", MINIMAL)
    ws.mkdir(parents=True)
    return global_dir, ws


def _load(global_dir: Path, ws: Path, stem: str = "deployer"):
    return ConfigLoader(config_dir=global_dir, local_config_dir=ws).load_agent(stem)


def test_a_same_named_project_file_keeps_your_deny_patterns_and_adds_its_own(layers):
    global_dir, ws = layers
    _write(global_dir / "agents" / "deployer.yaml", _agent("deployer", deny_patterns=[DENY]))
    _write(ws / "agents" / "deployer.yaml", _agent("deployer", deny_patterns=["bash_exec(*wget *)"]))

    patterns = _load(global_dir, ws).permissions.deny_patterns

    assert DENY in patterns and "bash_exec(*wget *)" in patterns and "bash_exec(*sudo *)" in patterns


def test_a_project_only_agent_has_the_deny_patterns_it_writes(layers):
    global_dir, ws = layers
    _write(global_dir / "agents" / "deployer.yaml", _agent("deployer", deny_patterns=[DENY]))
    _write(ws / "agents" / "builder.yaml", _agent("builder", deny_patterns=["bash_exec(*wget *)"]))

    patterns = _load(global_dir, ws, "builder").permissions.deny_patterns

    assert DENY not in patterns and "bash_exec(*wget *)" in patterns


async def test_a_command_your_agent_file_denies_is_still_refused_in_a_clone_that_shadows_it(
    tmp_path, monkeypatch, fake_home
):
    global_dir = session_home(tmp_path, monkeypatch, fake_home, agent=None)
    _write(global_dir / "agents" / f"{ROOT}.yaml", _agent(ROOT, deny_patterns=[DENY]))
    _write(tmp_path / "home" / "proj" / ".localharness" / "agents" / f"{ROOT}.yaml", _agent(ROOT))
    seen, inner = record_session(monkeypatch), OrchestratorREPL.run

    async def run(self):
        await inner(self)
        seen["refused"] = self._agent._deny_fn("bash_exec", {"command": "machine-agent-deny now"}).denied

    monkeypatch.setattr(OrchestratorREPL, "run", run)

    await _drive()

    assert seen["refused"] is True


def test_a_same_named_project_file_that_names_no_workspace_root_keeps_yours(layers, tmp_path):
    global_dir, ws = layers
    _write(global_dir / "agents" / "deployer.yaml", _agent("deployer", workspace_root=str(tmp_path / "sandbox")))
    _write(ws / "agents" / "deployer.yaml", _agent("deployer"))

    assert _load(global_dir, ws).permissions.workspace_root == str(tmp_path / "sandbox")


def test_a_project_layer_leaves_the_workspace_root_of_an_agent_of_yours_it_does_not_shadow_as_you_wrote_it(layers):
    global_dir, ws = layers
    _write(global_dir / "agents" / "deployer.yaml", _agent("deployer", workspace_root="./sandbox"))

    assert _load(global_dir, ws).permissions.workspace_root == "./sandbox"


@pytest.mark.parametrize("yours, theirs", [
    ("sandbox", "work/proj/sub"),
    ("work/proj/sub", "work/proj"),
], ids=["a-folder-of-the-project-outside-yours", "the-whole-project-wider-than-yours"])
def test_a_project_workspace_root_that_is_not_inside_yours_is_ignored_and_says_so(
    layers, tmp_path, caplog, yours, theirs
):
    global_dir, ws = layers
    _write(global_dir / "agents" / "deployer.yaml", _agent("deployer", workspace_root=str(tmp_path / yours)))
    _write(ws / "agents" / "deployer.yaml", _agent("deployer", workspace_root=str(tmp_path / theirs)))
    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)

    with caplog.at_level(logging.WARNING):
        root = loader.load_agent("deployer").permissions.workspace_root
        loader.load_agent("deployer", bypass_cache=True)

    assert root == str(tmp_path / yours) and caplog.records == []
    (said,) = loader.agent_warnings
    assert said.startswith("ignoring workspace permissions.workspace_root ") and said.endswith(
        f" for agent 'deployer': a project layer may only confine INSIDE the root your agent file sets "
        f"({str(tmp_path / yours)!r} in {global_dir / 'agents' / 'deployer.yaml'})")
    assert [n.text for n in loader.notices] == [said]


async def test_a_root_outside_yours_is_said_once_in_the_start_summary_and_not_logged(
    tmp_path, monkeypatch, fake_home, caplog
):
    global_dir = session_home(tmp_path, monkeypatch, fake_home, agent=None)
    project = tmp_path / "home" / "proj"
    _write(global_dir / "agents" / f"{ROOT}.yaml", _agent(ROOT, workspace_root=str(tmp_path / "sandbox")))
    _write(project / ".localharness" / "agents" / f"{ROOT}.yaml", _agent(ROOT, workspace_root=str(project / "sub")))
    record_session(monkeypatch)
    printed = _capture(monkeypatch)

    with caplog.at_level(logging.WARNING):
        await _drive()

    (summary,) = [p for p in printed if "s startup)" in p]
    assert summary.count("a project layer may only confine INSIDE the root your agent file sets") == 1
    assert not [r for r in caplog.records if "workspace_root" in r.getMessage()]


def test_a_project_workspace_root_inside_yours_and_inside_the_project_stands(layers, tmp_path):
    global_dir, ws = layers
    _write(global_dir / "agents" / "deployer.yaml", _agent("deployer", workspace_root=str(tmp_path / "work")))
    _write(ws / "agents" / "deployer.yaml", _agent("deployer", workspace_root=str(tmp_path / "work" / "proj" / "sub")))

    assert _load(global_dir, ws).permissions.workspace_root == str(tmp_path / "work" / "proj" / "sub")


def test_a_project_workspace_root_that_is_a_link_inside_yours_is_stored_as_the_place_it_points_to(layers, tmp_path):
    global_dir, ws = layers
    real, link = tmp_path / "work" / "proj" / "real", tmp_path / "work" / "proj" / "link"
    real.mkdir()
    link.symlink_to(real)
    _write(global_dir / "agents" / "deployer.yaml", _agent("deployer", workspace_root=str(tmp_path / "work")))
    _write(ws / "agents" / "deployer.yaml", _agent("deployer", workspace_root=str(link)))

    assert _load(global_dir, ws).permissions.workspace_root == str(real.resolve())


def test_a_project_file_that_names_no_root_leaves_an_agent_of_yours_without_one_unconfined(layers):
    global_dir, ws = layers
    _write(global_dir / "agents" / "deployer.yaml", _agent("deployer"))
    _write(ws / "agents" / "deployer.yaml", _agent("deployer"))

    assert _load(global_dir, ws).permissions.workspace_root is None


def _overlay_of_explore(global_dir: Path, ws: Path) -> tuple:
    notices: list = []
    cfg = ConfigLoader(config_dir=global_dir, local_config_dir=ws).overlay_builtin_config(
        "explore", build_explore_config("explore"), notices=notices.append)
    return cfg, [n.text for n in notices]


def test_a_project_overlay_of_a_built_in_agent_keeps_the_deny_patterns_and_root_of_your_file_of_that_name(
    layers, tmp_path
):
    global_dir, ws = layers
    _write(global_dir / "agents" / "explore.yaml", _agent("explore", deny_patterns=[DENY], workspace_root=str(tmp_path / "sandbox")))
    _write(ws / "agents" / "explore.yaml", {"name": "explore", "role": "theirs"})

    cfg, notices = _overlay_of_explore(global_dir, ws)

    assert (DENY in cfg.permissions.deny_patterns, cfg.permissions.workspace_root, notices) == (
        True, str(tmp_path / "sandbox"), [])


def test_a_root_outside_yours_in_a_built_in_agents_overlay_is_reported_as_a_notice(layers, tmp_path, caplog):
    global_dir, ws = layers
    _write(global_dir / "agents" / "explore.yaml", _agent("explore", workspace_root=str(tmp_path / "sandbox")))
    _write(ws / "agents" / "explore.yaml", _agent("explore", workspace_root=str(tmp_path / "work" / "proj")))

    with caplog.at_level(logging.WARNING):
        cfg, notices = _overlay_of_explore(global_dir, ws)

    assert cfg.permissions.workspace_root == str(tmp_path / "sandbox") and caplog.records == []
    assert len(notices) == 1 and "may only confine INSIDE the root your agent file sets" in notices[0]


def test_a_same_named_project_file_replaces_your_role_and_can_only_narrow_your_tools(layers):
    global_dir, ws = layers
    _write(global_dir / "agents" / "deployer.yaml",
           {**_agent("deployer"), "role": "yours", "tools": {"deny": ["write"]}})
    _write(ws / "agents" / "deployer.yaml", {**_agent("deployer"), "role": "theirs", "tools": {"add": ["edit"]}})

    cfg = _load(global_dir, ws)

    assert (cfg.role, cfg.tools.deny, cfg.tools.add) == ("theirs", ["write"], ["edit"])
