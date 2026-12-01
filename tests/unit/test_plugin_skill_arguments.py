"""What a person types after a skill command reaches a plugin skill's body, inside its fence, for that turn only."""
from __future__ import annotations

import pytest

from localharness.cli.skill_session import SkillSession, skill_row
from localharness.cli.slash_commands import set_plugin_rows
from localharness.config import skills
from localharness.config.skills import SkillSet
from localharness.core.events import TurnCompleted, TurnFailed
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

    session.invoke(found.find("other"), "x")
    assert found.arguments == {"other": "x"}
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
