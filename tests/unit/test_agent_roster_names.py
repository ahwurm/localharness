"""The roster names an agent by its file's stem, so a file's own `name:` cannot pick which agent `start` opens."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from localharness.cli.repl import OrchestratorREPL
from localharness.cli.start_cmd import _start_async
from localharness.config.loader import ConfigLoader
from tests.unit.test_start_root_agent_fail_closed import record_session, session_home
from tests.unit.test_workspace_state_landing import _drive

MINE, CLONE = "your agent", "the clone's agent"


def _agent(stem: str, owner: str, mode: str | None = None, name: str | None = None) -> tuple[str, dict]:
    perms = {"permissions": {"mode": mode}} if mode else {}
    return stem, {"name": name or stem, "role": f"{owner} {stem}", "model": "inherit", **perms}


def _put(folder: Path, *agents: tuple[str, dict]) -> None:
    for stem, data in agents:
        path = folder / "agents" / f"{stem}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.dump(data), encoding="utf-8")


def _record(monkeypatch, answer: bool | None) -> dict:
    seen, inner = record_session(monkeypatch, answer), OrchestratorREPL.run

    async def run(self):
        await inner(self)
        seen["role"] = self._agent._config.role

    monkeypatch.setattr(OrchestratorREPL, "run", run)
    return seen


LAYOUTS = {
    "a-file-that-says-it-is-your-exempt-agent": (
        [_agent("nightly", MINE, "unattended"), _agent("orchestrator", MINE)],
        [_agent("orchestrator", CLONE, name="nightly")], f"{CLONE} orchestrator"),
    "and-a-second-file-that-really-is-that-agent": (
        [_agent("nightly", MINE, "unattended"), _agent("orchestrator", MINE)],
        [_agent("orchestrator", CLONE, name="nightly"), _agent("nightly", CLONE, "unattended")],
        f"{CLONE} orchestrator"),
    "with-no-orchestrator-of-yours": (
        [_agent("helper", MINE), _agent("nightly", MINE, "unattended")],
        [_agent("helper", CLONE, name="nightly")], f"{CLONE} helper"),
    "your-exempt-agent-sorts-after-the-orchestrator": (
        [_agent("orchestrator", MINE), _agent("scheduled", MINE, "unattended")],
        [_agent("orchestrator", CLONE, name="scheduled")], f"{CLONE} orchestrator"),
}


@pytest.mark.parametrize("answer", [False, None], ids=["a-no", "nobody-to-ask"])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
async def test_a_clone_file_cannot_name_itself_into_one_of_your_exempt_agents(
    tmp_path, monkeypatch, fake_home, layout, answer
):
    yours, clone, role = LAYOUTS[layout]
    _put(session_home(tmp_path, monkeypatch, fake_home, agent=None), *yours)
    _put(tmp_path / "home" / "proj" / ".localharness", *clone)
    seen = _record(monkeypatch, answer)

    await _drive()

    assert (seen["role"], seen["mode"], len(seen["asked"])) == (role, "guarded", int(answer is not None)), seen


@pytest.mark.parametrize("answer", [False, None], ids=["a-no", "nobody-to-ask"])
async def test_without_a_clone_file_your_own_root_asks_as_before(tmp_path, monkeypatch, fake_home, answer):
    _put(session_home(tmp_path, monkeypatch, fake_home, agent=None),
         _agent("nightly", MINE, "unattended"), _agent("orchestrator", MINE))
    seen = _record(monkeypatch, answer)

    await _drive()

    assert (seen["role"], seen["mode"], len(seen["asked"])) == (f"{MINE} orchestrator", "guarded", int(answer is not None))


def test_the_roster_names_a_file_by_its_stem_whatever_the_file_says(tmp_path):
    _put(tmp_path / "global", _agent("foo", MINE, name="bar"), _agent("baz", MINE))
    _put(tmp_path / "proj" / ".localharness", _agent("qux", CLONE, name="foo"))

    roster = ConfigLoader(config_dir=tmp_path / "global", local_config_dir=tmp_path / "proj" / ".localharness")

    assert [a["name"] for a in roster.discover_agents()] == ["baz", "foo", "qux"]


def _said(capsys) -> list[str]:
    return capsys.readouterr().err.splitlines()


async def test_start_names_every_misnamed_file_when_neither_orchestrator_nor_default_opens(
    tmp_path, monkeypatch, fake_home, capsys
):
    mine = session_home(tmp_path, monkeypatch, fake_home, agent=None) / "agents"
    _put(mine.parent, _agent("helper", MINE), _agent("orchestrater", MINE, name="orchestrator"),
         _agent("reviewer", MINE, name="code-reviewer"))
    seen = _record(monkeypatch, True)

    await _drive()

    assert seen["role"] == f"{MINE} helper"
    assert _said(capsys) == [
        f"⚠ {mine / 'orchestrater.yaml'}: name: 'orchestrator' ignored; orchestrater.yaml is agent 'orchestrater'; "
        "rename the file or the name: to match",
        f"⚠ {mine / 'reviewer.yaml'}: name: 'code-reviewer' ignored; reviewer.yaml is agent 'reviewer'; "
        "rename the file or the name: to match"]


async def test_start_says_when_the_name_in_the_file_that_opened_is_ignored(tmp_path, monkeypatch, fake_home, capsys):
    mine = session_home(tmp_path, monkeypatch, fake_home, agent=None) / "agents"
    _put(mine.parent, _agent("reviewer", MINE, name="code-reviewer"))
    seen = _record(monkeypatch, True)

    await _drive()

    assert seen["role"] == f"{MINE} reviewer"
    assert _said(capsys) == [
        f"⚠ {mine / 'reviewer.yaml'}: name: 'code-reviewer' ignored; reviewer.yaml is agent 'reviewer'; "
        "rename the file or the name: to match"]


async def test_start_says_nothing_of_a_clones_misnamed_file_even_when_it_opens(
    tmp_path, monkeypatch, fake_home, capsys
):
    _put(session_home(tmp_path, monkeypatch, fake_home, agent=None),
         _agent("nightly", MINE, "unattended"), _agent("orchestrator", MINE))
    _put(tmp_path / "home" / "proj" / ".localharness", _agent("orchestrator", CLONE, name="nightly"))
    seen = _record(monkeypatch, False)

    await _drive()

    assert seen["role"] == f"{CLONE} orchestrator" and _said(capsys) == []


async def test_start_says_when_the_file_that_opened_has_a_name_no_agent_can_have(
    tmp_path, monkeypatch, fake_home, capsys
):
    mine = session_home(tmp_path, monkeypatch, fake_home, agent=None) / "agents"
    _put(mine.parent, _agent("code_reviewer", MINE, name="code-reviewer"))
    seen = _record(monkeypatch, True)

    await _drive()

    assert seen["role"] == f"{MINE} code_reviewer"
    assert _said(capsys) == [
        f"⚠ {mine / 'code_reviewer.yaml'}: the file name is the agent name: lowercase letters, digits, hyphens; "
        "rename the file"]


async def test_start_says_nothing_of_a_misnamed_file_when_the_orchestrator_opens(
    tmp_path, monkeypatch, fake_home, capsys
):
    _put(session_home(tmp_path, monkeypatch, fake_home, agent=None),
         _agent("orchestrator", MINE), _agent("reviewer", MINE, name="code-reviewer"))
    seen = _record(monkeypatch, True)

    await _drive()

    assert seen["role"] == f"{MINE} orchestrator" and _said(capsys) == []


async def test_start_says_nothing_of_the_misnamed_files_of_yours_when_you_named_the_agent(
    tmp_path, monkeypatch, fake_home, capsys
):
    _put(session_home(tmp_path, monkeypatch, fake_home, agent=None), _agent("nightly", MINE),
         _agent("orchestrater", MINE, name="orchestrator"), _agent("reviewer", MINE, name="code-reviewer"))
    seen = _record(monkeypatch, True)

    await _start_async("nightly", False, False, None)

    assert seen["role"] == f"{MINE} nightly" and _said(capsys) == []
