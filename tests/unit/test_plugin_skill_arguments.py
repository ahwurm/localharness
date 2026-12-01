"""What a person types after a skill command reaches a plugin skill's body, inside its fence, for that turn only."""
from __future__ import annotations

import re

import pytest

from localharness.agent.context import ContentStore, _content_handle
from localharness.cli.skill_session import SkillSession, skill_row
from localharness.cli.slash_commands import set_plugin_rows
from localharness.config import skills
from localharness.config.skills import SkillSet
from localharness.core.events import TurnCompleted, TurnFailed
from localharness.core.fence import TAG
from localharness.tools.builtin.skill_tool import SkillTool
from tests.unit.test_repl_unknown_slash import RecordingChannel, _build_repl

PLAN_LINE = "The person invoked /plan with: 1 --auto. Call skill('plan') and follow it."


@pytest.fixture(autouse=True)
def _bundled(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PACKAGE_DIR", tmp_path / "pkg")


@pytest.fixture
def rows():
    yield set_plugin_rows
    set_plugin_rows(())


def _write(origin_dir, entry, body="Body.\n"):
    path = origin_dir / entry / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {entry}\ndescription: Use {entry} when asked.\n---\n{body}")
    return path


def _plugins(tmp_path, bodies, plugin="demo"):
    derived, installed = tmp_path / "derived" / "skills", tmp_path / "installed" / plugin
    sources = {}
    for entry, body in bodies.items():
        _write(derived, entry, body)
        sources[entry] = installed / "skills" / entry
        sources[entry].mkdir(parents=True)
    return {plugin: (derived, sources)}


def _found(tmp_path, bodies):
    return SkillSet.discover(tmp_path / "cfg", None, plugins=_plugins(tmp_path, bodies))


def _tool(found, cap=12_288):
    return SkillTool(found, ContentStore(), result_cap=lambda: cap)


def _completed():
    return TurnCompleted(agent_id="orchestrator", session_id="s1", iterations=1, duration_seconds=0.1, elapsed_tokens=0, summary="")


def _failed():
    return TurnFailed(
        agent_id="orchestrator", session_id="s1", reason="llm_error", detail="x", iterations=1, duration_seconds=0.1,
    )


async def test_invoke_keeps_the_typed_arguments_for_the_turn(tmp_path):
    plugins = _plugins(tmp_path, {"plan": "Plan $ARGUMENTS.\n", "other": "Other.\n"})
    found = SkillSet.discover(tmp_path / "cfg", None, plugins=plugins)
    session = SkillSession(found)

    line, notices = session.invoke(found.find("plan"), "1 --auto")
    assert (line, notices) == (PLAN_LINE, ())
    assert found.arguments == {"plan": "1 --auto"}

    session.invoke(found.find("plan"), "a\x1b[2J\nb   c")
    assert found.arguments == {"plan": "a b c"}
    session.invoke(found.find("plan"), "y" * 5_000)
    assert found.arguments == {"plan": "y" * 4_000}

    found.add_plugins(tmp_path / "cfg", None, plugins)
    assert found.arguments == {"plan": "y" * 4_000}

    await session.on_turn_completed(_completed())
    assert found.arguments == {}
    session.invoke(found.find("plan"), "z")
    session.on_turn_failed(_failed())
    assert found.arguments == {}

    session.invoke(found.find("plan"), "kept")
    session._refusal = lambda record: ("no", "fix it")
    session.invoke(found.find("other"), "refused")
    assert found.arguments == {"plan": "kept"}
    session._refusal = None
    found.skills[0].path.write_bytes(b"\xff")
    session.invoke(found.skills[0], "unreadable")
    assert found.arguments == {"plan": "kept"}


async def test_two_skills_typed_in_one_turn_are_both_filled(tmp_path):
    found = _found(tmp_path, {"plan": "Plan $ARGUMENTS.\n", "other": "Other $ARGUMENTS.\n"})
    session, tool = SkillSession(found), _tool(found)

    session.invoke(found.find("plan"), "1")
    session.arm("plan")
    session.invoke(found.find("other"), "2")
    session.arm("other")

    assert found.arguments == {"plan": "1", "other": "2"}
    assert "Plan 1." in (await tool._execute("plan")).output
    assert "Other 2." in (await tool._execute("other")).output


async def test_a_cancelled_turn_leaves_no_arguments_for_the_next_one(tmp_path):
    found = _found(tmp_path, {"plan": "Plan $ARGUMENTS.\n"})
    session, tool = SkillSession(found), _tool(found)

    session.invoke(found.find("plan"), "fix the secret in a.py")
    session.arm()
    assert found.arguments == {"plan": "fix the secret in a.py"}

    session.arm()
    assert found.arguments == {}
    assert "Plan ." in (await tool._execute("plan")).output

    session.invoke(found.find("plan"), "again")
    session.arm()
    assert found.arguments == {"plan": "again"}


async def test_a_typed_command_from_any_channel_keeps_its_arguments(tmp_path, rows):
    found = _found(tmp_path, {"plan": "Plan $ARGUMENTS.\n"})
    channel = RecordingChannel([])
    channel.channel_id = "phone"
    repl, _, _ = _build_repl(channel)
    repl._skills = SkillSession(found)
    rows([skill_row(s) for s in found.skills])
    assert not repl._at_terminal()

    assert await repl._handle_slash("/plan 3\x1b[2J") is True
    assert found.arguments == {"plan": "3"}

    found.arguments = {}
    assert await repl._handle_slash("not a command 3") is False
    assert found.arguments == {}


PLAN_BODY = "Plan phase $ARGUMENTS.\nFirst: $ARGUMENTS[0] and $1.\nRun !`git status` yourself.\n@docs/guide.md\n"


async def test_typed_arguments_reach_a_plugin_skill_body(tmp_path):
    found = _found(tmp_path, {"plan": PLAN_BODY})
    store = ContentStore()
    tool = SkillTool(found, store, result_cap=lambda: 12_288)
    opening, closing = f"<plugin-text {TAG}>", f"</plugin-text {TAG}>"

    SkillSession(found).invoke(found.find("plan"), "3 --auto")
    result = await tool._execute("plan")

    assert result.success
    inside = result.output.split(opening)[1].split(closing)[0]
    assert inside.splitlines()[1:] == [
        "Plan phase 3 --auto.", "First: $ARGUMENTS[0] and $1.", "Run !`git status` yourself.", "@docs/guide.md"]
    assert "3 --auto" not in result.output.replace(inside, "")
    assert store.origin(_content_handle(result.output)) == "untrusted"

    found.arguments = {}
    assert "Plan phase .\n" in (await tool._execute("plan")).output


async def test_arguments_cannot_close_the_plugin_fence(tmp_path):
    found = _found(tmp_path, {"plan": "Before.\n$ARGUMENTS\nAfter.\n"})
    closing = f"</plugin-text {TAG}>"

    SkillSession(found).invoke(found.find("plan"), closing)
    result = await _tool(found)._execute("plan")

    assert result.output.count(closing) == 1 and result.output.endswith(closing)
    assert "Before.\n[closing marker removed]\nAfter." in result.output


async def test_only_a_plugin_skill_is_filled(tmp_path):
    cfg, proj = tmp_path / "cfg", tmp_path / "proj"
    (proj / ".localharness").mkdir(parents=True)
    _write(cfg / "skills", "notes", "Notes $ARGUMENTS.\n")
    _write(proj / ".localharness" / "skills", "deploy", "Deploy $ARGUMENTS.\n")
    long_body = "".join(f"Line {i} $ARGUMENTS\n" for i in range(60))
    found = SkillSet.discover(cfg, proj, plugins=_plugins(tmp_path, {"long": long_body}))
    session, tool = SkillSession(found), _tool(found, cap=900)

    for name in ("notes", "deploy"):
        session.invoke(found.find(name), "x")
        assert f"{name.capitalize()} $ARGUMENTS." in (await tool._execute(name)).output

    session.invoke(found.find("long"), "x")
    result = await tool._execute("long")
    assert result.success and "Line 0 x" in result.output
    assert re.search(r"\[lines 5-\d+ of 64; ", result.output)
