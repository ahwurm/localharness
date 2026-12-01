"""Whether a bring-up runs a plugin's session-start commands: carried results, and what has none."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.cli.session_resume import RELOAD_ACTION, SLEEP_ACTION, Resume, asleep_path, take_asleep, write_asleep
from localharness.plugins.hook_runner import Hook, Ran, context, for_session

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")


def counting(name: str, root: Path, counter: Path) -> SimpleNamespace:
    return SimpleNamespace(name=name, root=root, hooks=(Hook(f"echo {name} >> {counter}; printf {name}", 5.0, False),))


def resume(action, hooks=()) -> Resume:
    return Resume(action=action, agent_name="a", conversation=(), prior_context="", eviction_store=None, queued=(),
                  gate_mode="auto", previous_sitting_id="p", hooks=hooks)


async def start(loaded, carried, tmp_path):
    return await asyncio.wait_for(for_session(loaded, carried, cwd=tmp_path, session_id="s"), 15)


def ran(counter: Path) -> list[str]:
    return counter.read_text().split() if counter.exists() else []


async def test_for_session_carries_what_is_loaded_and_runs_the_rest(tmp_path):
    counter = tmp_path / "ran.txt"
    loaded = [counting(n, tmp_path, counter) for n in "abc"]
    assert await start(loaded[:2], None, tmp_path) == (Ran("a", "a"), Ran("b", "b"))
    assert sorted(ran(counter)) == ["a", "b"]

    note = "b: session-start command `x` exited with status 3 (boom); check it runs by hand."
    held = (Ran("a", "old"), Ran("gone", "x"), Ran("b", "", notes=(note,)))
    for action in (("enable", "c"), RELOAD_ACTION):
        counter.unlink()
        got = await start(loaded, resume(action, held), tmp_path)
        assert ran(counter) == ["c"]
        assert got == (Ran("a", "old"), Ran("b", "", notes=(note,)), Ran("c", "c"))

    counter.unlink()
    got = await start(loaded, resume(SLEEP_ACTION, held), tmp_path)
    assert sorted(ran(counter)) == ["a", "b", "c"]
    assert got == (Ran("a", "a"), Ran("b", "b"), Ran("c", "c"))

    quiet = SimpleNamespace(name="quiet", root=tmp_path, hooks=())
    assert await start([quiet], resume(("enable", "quiet")), tmp_path) == ()


def test_context_pairs():
    assert context((Ran("a", "t"), Ran("b", ""), Ran("e", "u"))) == (("a", "t"), ("e", "u"))


def test_resume_carries_hooks_in_memory_only(tmp_path):
    assert resume(SLEEP_ACTION).hooks == ()
    path = asleep_path(tmp_path / "sessions")
    write_asleep(path, resume(SLEEP_ACTION, (Ran("a", "private text"),)), workspace="/w")
    assert "private text" not in path.read_text()
    assert take_asleep(path, workspace="/w").hooks == ()
