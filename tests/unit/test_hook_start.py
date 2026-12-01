"""Whether a bring-up runs a plugin's session-start commands: carried results, and what has none."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.agent.context import WindowProbe
from localharness.cli.session_resume import RELOAD_ACTION, SLEEP_ACTION, Resume, asleep_path, take_asleep, write_asleep
from localharness.plugins import external
from localharness.plugins.hook_runner import ENV_TOTAL, Hook, Ran, context, for_session, left_out
from tests.external_plugin import enable, hooks_json, make_plugin
from tests.unit.test_start_cmd import _stub_start_boundaries

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")


def counting(name: str, root: Path, counter: Path) -> SimpleNamespace:
    command = f"echo {name} >> {counter}; printf {name}"
    return SimpleNamespace(name=name, root=root, hooks=(Hook(command, 5.0, False, command),))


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


async def test_carried_and_new_environments_share_the_total_cap(tmp_path):
    command = "printf 'export B=%s\\n' \"$(head -c 30000 /dev/zero | tr '\\0' a)\" >> \"$CLAUDE_ENV_FILE\""
    new = SimpleNamespace(name="b", root=tmp_path, hooks=(Hook(command, 5.0, False, command),))
    held = (Ran("a", env=(("A", "x" * 40000),)),)

    a, b = await start([SimpleNamespace(name="a", root=tmp_path, hooks=()), new], resume(("enable", "b"), held), tmp_path)

    assert a == held[0] and b.env == () and b.notes == (ENV_TOTAL.format(name="b"),)


def test_context_pairs():
    assert context((Ran("a", "t"), Ran("b", ""), Ran("e", "u"))) == (("a", "t"), ("e", "u"))


def test_resume_carries_hooks_in_memory_only(tmp_path):
    assert resume(SLEEP_ACTION).hooks == ()
    path = asleep_path(tmp_path / "sessions")
    write_asleep(path, resume(SLEEP_ACTION, (Ran("a", "private text"),)), workspace="/w")
    assert "private text" not in path.read_text()
    assert take_asleep(path, workspace="/w").hooks == ()


LEFT_OUT = ("{name}: session-start text left out: the start does not fit the served 14,000-token window with it; "
            "serve a larger window (context_window).")


def total(limit: int):
    return lambda pairs: sum(len(text) for _, text in pairs) <= limit


def test_left_out_drops_the_last_plugins_text_first_until_the_rest_fits():
    runs = (Ran("a", "aa", notes=("x",)), Ran("b", "bbbb"), Ran("c", "cc"), Ran("d", ""))

    assert left_out(runs, 14_000, lambda pairs: False) == (
        Ran("a", "", notes=("x", LEFT_OUT.format(name="a"))), Ran("b", "", notes=(LEFT_OUT.format(name="b"),)),
        Ran("c", "", notes=(LEFT_OUT.format(name="c"),)), Ran("d", ""))
    assert left_out(runs, 14_000, total(6)) == (*runs[:2], Ran("c", "", notes=(LEFT_OUT.format(name="c"),)), runs[3])
    assert left_out(runs, 14_000, total(2)) == (
        runs[0], Ran("b", "", notes=(LEFT_OUT.format(name="b"),)), Ran("c", "", notes=(LEFT_OUT.format(name="c"),)), runs[3])
    assert left_out(runs, 14_000, total(99)) == runs
    assert LEFT_OUT.format(name="a") == (
        "a: session-start text left out: the start does not fit the served 14,000-token window with it; serve a larger window (context_window).")


async def _start_serving(tmp_path, monkeypatch, window: int) -> SimpleNamespace:
    """A real start with plugin `demo` on, whose text raises the root's floor from 12,000 to 16,000, in a served window of `window`."""
    from localharness.cli import plugins_interview
    from localharness.cli.start_cmd import _start_async

    seen = SimpleNamespace(context=None, sessions=[], floors=[])

    async def drive(repl):
        seen.context = repl._agent.plugin_context
        await repl._on_plugin_switch("manage", "")

    async def screen(channel, session, should_reload):
        seen.sessions.append(session)
        return False

    async def launch_floor(agent_config, skills=(), **kw):
        return 4_000

    async def probe(llm, max_retries=3, delay=2.0):
        return (True, "native", None, None)

    def record_floor(path, floor, *a, **k):
        seen.floors.append(floor)

    _stub_start_boundaries(tmp_path, monkeypatch, real_plugins=True, repl_run=drive)
    (tmp_path / "config.yaml").write_text(
        "version: '1'\nprovider:\n  provider_type: llamacpp\n  base_url: http://localhost:8080/v1\n"
        "  default_model: test-model\n  api_key: none\n", encoding="utf-8")
    external.install(str(make_plugin(tmp_path / "src", "demo", files=hooks_json("printf 'demo context'"))), path=None, config_dir=tmp_path)
    enable(tmp_path, "demo")
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", probe)
    monkeypatch.setattr("localharness.agent.context.probe_window", lambda *a, **k: WindowProbe(window, None))
    monkeypatch.setattr("localharness.cli.start_serving.launch_floor", launch_floor)
    monkeypatch.setattr("localharness.agent.loop.AgentLoop.floor", lambda self: 16_000 if self.plugin_context else 12_000)
    monkeypatch.setattr("localharness.provider.lifecycle.record_floor", record_floor)
    monkeypatch.setattr(plugins_interview, "run", screen)

    await _start_async(None, False, False, str(tmp_path))
    return seen


async def test_text_that_does_not_fit_the_served_window_is_left_out(tmp_path, monkeypatch):
    seen = await _start_serving(tmp_path, monkeypatch, 14_000)

    assert seen.context == () and seen.floors == [12_000]
    assert seen.sessions[0].notes["demo"] == (LEFT_OUT.format(name="demo"),)


async def test_text_that_fits_the_served_window_is_kept(tmp_path, monkeypatch):
    seen = await _start_serving(tmp_path, monkeypatch, 20_000)

    assert seen.context == (("demo", "demo context"),) and seen.floors == [16_000]
    assert "demo" not in seen.sessions[0].notes
