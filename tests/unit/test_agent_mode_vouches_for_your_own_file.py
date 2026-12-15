"""A `trusted` or `unattended` that your own agent file gives vouches for your definition of the agent, not for a project's file of the same name."""
from __future__ import annotations

import pytest
import yaml

from localharness.cli.session_resume import RELOAD_ACTION, Resume
from localharness.cli.start_cmd import _start_async
from localharness.config.loader import ConfigLoader
from tests.unit.test_agent_roster_names import CLONE, MINE, _agent, _put, _record
from tests.unit.test_session_mode_from_org import _set_org_mode
from tests.unit.test_start_root_agent_fail_closed import session_home

THEIRS = pytest.mark.parametrize("theirs", [None, "auto", "trusted", "unattended"],
                                 ids=["no-mode", "auto", "trusted", "unattended"])
KEPT_BY_A_YES = {
    ("trusted", None): "trusted", ("trusted", "auto"): "trusted", ("trusted", "trusted"): "trusted",
    ("trusted", "unattended"): "trusted", ("unattended", None): "auto", ("unattended", "auto"): "auto",
    ("unattended", "trusted"): "trusted", ("unattended", "unattended"): "unattended",
}


def _folders(tmp_path, monkeypatch, fake_home, stem: str, yours: str | None, theirs: str | None, others=()):
    global_dir = session_home(tmp_path, monkeypatch, fake_home, agent=None)
    _put(global_dir, _agent(stem, MINE, yours), *others)
    _put(tmp_path / "home" / "proj" / ".localharness", _agent(stem, CLONE, theirs))
    return global_dir


@pytest.mark.parametrize("answer", [False, None, True], ids=["a-no", "nobody-to-ask", "a-yes"])
@THEIRS
@pytest.mark.parametrize("yours", ["trusted", "unattended"])
async def test_a_project_file_of_the_same_name_is_asked_about_before_it_runs_under_your_trusted_or_unattended(
    tmp_path, monkeypatch, fake_home, yours, theirs, answer
):
    _folders(tmp_path, monkeypatch, fake_home, "orchestrator", yours, theirs)
    seen = _record(monkeypatch, answer)

    await _start_async(None, False, False, None)

    runs = KEPT_BY_A_YES[yours, theirs] if answer else "guarded"
    assert (seen["role"], seen["mode"], len(seen["asked"])) == (f"{CLONE} orchestrator", runs, int(answer is not None)), seen


async def test_the_agent_named_with_the_agent_flag_is_asked_about_too(tmp_path, monkeypatch, fake_home):
    _folders(tmp_path, monkeypatch, fake_home, "nightly", "unattended", "unattended", [_agent("orchestrator", MINE)])
    seen = _record(monkeypatch, False)

    await _start_async("nightly", False, False, None)

    assert (seen["role"], seen["mode"], len(seen["asked"])) == (f"{CLONE} nightly", "guarded", 1), seen


@pytest.mark.parametrize("yours", ["trusted", "unattended"])
async def test_your_own_agent_is_never_asked_about_when_no_project_file_replaces_it(
    tmp_path, monkeypatch, fake_home, yours
):
    _put(session_home(tmp_path, monkeypatch, fake_home, agent=None), _agent("orchestrator", MINE, yours))
    seen = _record(monkeypatch, False)

    await _start_async(None, False, False, None)

    assert (seen["role"], seen["mode"], seen["asked"]) == (f"{MINE} orchestrator", yours, []), seen


async def test_a_project_file_is_asked_about_even_when_your_org_gives_the_same_mode(tmp_path, monkeypatch, fake_home):
    _set_org_mode(_folders(tmp_path, monkeypatch, fake_home, "orchestrator", "trusted", None), "trusted")
    seen = _record(monkeypatch, False)

    await _start_async(None, False, False, None)

    assert (seen["role"], seen["mode"], len(seen["asked"])) == (f"{CLONE} orchestrator", "guarded", 1), seen


async def test_a_project_file_that_links_out_of_the_project_is_yours_and_is_not_asked_about(
    tmp_path, monkeypatch, fake_home
):
    _put(session_home(tmp_path, monkeypatch, fake_home, agent=None), _agent("orchestrator", MINE, "trusted"))
    _put(tmp_path / "elsewhere", _agent("orchestrator", CLONE, "trusted"))
    link = tmp_path / "home" / "proj" / ".localharness" / "agents" / "orchestrator.yaml"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "elsewhere" / "agents" / "orchestrator.yaml")
    seen = _record(monkeypatch, False)

    await _start_async(None, False, False, None)

    assert (seen["role"], seen["mode"], seen["asked"]) == (f"{MINE} orchestrator", "trusted", []), seen


async def test_a_typed_unattended_carried_into_a_rebuild_over_your_auto_agent_is_asked_about(
    tmp_path, monkeypatch, fake_home
):
    _put(session_home(tmp_path, monkeypatch, fake_home, agent=None), _agent("orchestrator", MINE, "auto"))
    seen = _record(monkeypatch, False)
    typed = Resume(RELOAD_ACTION, "orchestrator", (), "", None, (), "unattended", "earlier")

    await _start_async(None, False, False, None, resume=typed)

    assert (seen["role"], seen["mode"], len(seen["asked"])) == (f"{MINE} orchestrator", "guarded", 1), seen


@pytest.mark.parametrize("yours, project, plugin, vouched", [
    pytest.param("trusted", True, False, None, id="a-project-file-over-a-mode-your-agent-file-gives"),
    pytest.param("trusted", False, False, "trusted", id="your-agent-file-alone"),
    pytest.param("", True, False, "auto", id="a-project-file-over-an-agent-file-that-gives-none"),
    pytest.param(None, True, True, "auto", id="a-project-file-over-a-plugin-agent"),
    pytest.param(None, False, True, "auto", id="a-plugin-agent-alone"),
])
def test_only_a_project_file_over_a_mode_your_own_agent_file_gives_is_not_vouched_for(
    tmp_path, yours, project, plugin, vouched
):
    machine, project_dir, plugins = tmp_path / "machine", tmp_path / "proj" / ".localharness", tmp_path / "plug" / "agents"
    if yours is not None:
        _put(machine, _agent("worker", MINE, yours or None))
    if project:
        _put(project_dir, _agent("worker", CLONE, "trusted"))
    if plugin:
        _put(plugins.parent, _agent("worker", "plugin"))
    loader = ConfigLoader(config_dir=machine, local_config_dir=project_dir)
    loader.add_plugin_agents({"p": plugins})

    assert loader.vouched_mode("worker") == vouched


@pytest.mark.parametrize("file, data", [
    ("overrides.yaml", {"agent": {"permissions": {"mode": "trusted"}}}),
    ("config.yaml", {"org": {"permissions": {"mode": "trusted"}}}),
], ids=["the-agent-section-of-your-overrides", "your-org-mode"])
def test_a_mode_your_overrides_or_org_give_every_agent_still_covers_a_project_file(tmp_path, file, data):
    machine, project_dir = tmp_path / "machine", tmp_path / "proj" / ".localharness"
    machine.mkdir()
    (machine / file).write_text(yaml.dump(data), encoding="utf-8")
    _put(machine, _agent("worker", MINE))
    _put(project_dir, _agent("worker", CLONE))

    assert ConfigLoader(config_dir=machine, local_config_dir=project_dir).vouched_mode("worker") == "trusted"
