"""The session loop races the channel's read against a schedule keeper's tick."""
from __future__ import annotations

import asyncio
import types
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest

from localharness.cli import repl as repl_module
from localharness.cli.repl import OrchestratorREPL
from localharness.core.bus import EventBus
from localharness.core.content import image_part
from tests.dispatch_support import build_dispatch_discord, install_fake_discord, isolate_discord_env
from tests.unit.test_image_content import png_bytes

DUE = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
TASK = "Say what day it is"


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


@pytest.fixture(autouse=True)
def at_the_due_time(monkeypatch):
    monkeypatch.setattr(repl_module, "datetime", types.SimpleNamespace(now=lambda tz=None: DUE))


class Keeper:
    """Stands in for the schedule keeper: hands over the outcomes it is given, one per tick."""

    def __init__(self, outcomes=(), text=TASK, fire=None, quiet=None):
        self.outcomes = list(outcomes)
        self.text = text
        self.quiet = quiet
        self.finished = []
        self.custom_fire = fire
        self.ticks = 0
        self.tasks = []
        self.fired = []
        self.ticks_at_fire = []
        self.wake = asyncio.Event()

    def add(self, outcome):
        self.outcomes.append(outcome)
        self.wake.set()

    async def tick(self):
        self.ticks += 1
        self.tasks.append(asyncio.current_task())
        while not self.outcomes:
            self.wake.clear()
            await self.wake.wait()
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def fire(self, due):
        self.fired.append(due)
        self.ticks_at_fire.append(self.ticks)
        text = await self.custom_fire(due) if self.custom_fire else self.text
        return text if text is None else types.SimpleNamespace(task=text, quiet=self.quiet)

    def finish(self, due, schedule, quiet):
        self.finished.append((due, quiet))


async def wait(awaitable):
    return await asyncio.wait_for(awaitable, 5)


async def settle():
    for _ in range(25):
        await asyncio.sleep(0)


@pytest.fixture
def polls(monkeypatch):
    """The loop's bracket poll, with its sleep turned into a yield and counted; `three` is set at the third poll."""
    real_sleep = asyncio.sleep
    seen = types.SimpleNamespace(n=0, three=asyncio.Event())

    async def sleep(delay, *args):
        if delay == 0.05:
            seen.n += 1
            if seen.n >= 3:
                seen.three.set()
        await real_sleep(0)

    shim = types.SimpleNamespace(**vars(asyncio))
    shim.sleep = sleep
    monkeypatch.setattr(repl_module, "asyncio", shim)
    return seen


@asynccontextmanager
async def session(fake, keeper=None, *, held=(), raises=(), channel=None):
    ch = channel or build_dispatch_discord(EventBus(), allow=("42",), channels=("7",), ack="✅", owner="42")
    if channel is None:
        await ch.start()
    kwargs = {} if keeper is None else {"keeper": keeper}
    repl = OrchestratorREPL(
        orchestrator=types.SimpleNamespace(active_workflow=None), agent_loop=None,
        channel=ch, bus=ch.bus, **kwargs)
    s = types.SimpleNamespace(
        ch=ch, repl=repl, keeper=keeper, held=set(held), raises=set(raises), events=[], started=[],
        dispatched=[], kept=[], reads=0, read_tasks=[], stops=[], task=None,
        begun=defaultdict(asyncio.Event), release=defaultdict(asyncio.Event), done=defaultdict(asyncio.Event))

    async def run_turn(task, on_token=None, **kw):
        s.events.append((task, kw.get("subtype"), ch._due))
        s.begun[task].set()
        if task in s.held:
            await s.release[task].wait()
        if task in s.raises:
            raise RuntimeError("turn failed")
        await ch.send_message(f"answered {task}")
        s.done[task].set()

    repl._agent = types.SimpleNamespace(
        _config=types.SimpleNamespace(name="a", context=types.SimpleNamespace(max_image_tokens=0)),
        current_session_id="s", run_turn=run_turn, stop_turn=lambda t: t.cancel())

    async def no_trust(*_a, **_k):
        return None

    real_dispatch = repl._dispatch_input

    async def dispatch(text):
        s.dispatched.append(text)
        return await real_dispatch(text)

    real_started, real_read, real_stop = ch.turn_started, ch.read_input, ch.stop

    async def turn_started(origin, due=None, **kept):
        s.started.append((origin, due))
        s.kept.append(kept)
        await real_started(origin, due, **kept)

    async def read_input(prompt=""):
        s.reads += 1
        s.read_tasks.append(asyncio.current_task())
        text = await real_read(prompt)
        if text == "bye":
            raise EOFError
        return text

    async def stop():
        s.stops.append([t.done() for t in s.read_tasks + (keeper.tasks if keeper else []) if t is not asyncio.current_task()])

    repl._establish_workspace_trust = no_trust
    repl._dispatch_input = dispatch
    ch.turn_started, ch.read_input, ch.stop = turn_started, read_input, stop
    s.start = lambda: setattr(s, "task", asyncio.ensure_future(repl._run_classic()))
    s.say = lambda text: fake.deliver(fake.message(42, 7, text))
    try:
        yield s
    finally:
        for event in s.release.values():
            event.set()
        pending = [s.task] if s.task is not None and not s.task.done() else []
        pending += [t for t in s.read_tasks + (keeper.tasks if keeper else []) if not t.done()]
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await real_stop()


def posts(fake, target):
    return [r[2] for r in fake.log if r[0] == "send" and r[1] == target]


async def test_keeper_tick_wins_over_idle_read(fake):
    keeper = Keeper([None, None, None, DUE])
    async with session(fake, keeper, held=[TASK]) as s:
        s.start()
        await wait(s.begun[TASK].wait())
        assert keeper.ticks == 4 and s.reads == 1
        assert not s.read_tasks[0].done()
        assert s.events == [(TASK, "typed", DUE)]
        assert s.started == [("schedule", DUE)] and keeper.fired == [DUE]
        s.release[TASK].set()
        await wait(s.done[TASK].wait())
        await s.say("hello")
        await wait(s.done["hello"].wait())
        assert s.events[1] == ("hello", "typed", None)
        assert keeper.ticks == 5 and not keeper.tasks[4].done()
        assert s.reads == 1 and s.dispatched == ["hello"]
        assert posts(fake, "c10042") == [f"answered {TASK}"] and posts(fake, "c7") == ["answered hello"]
        assert s.started == [("schedule", DUE), ("message", None)]
        await s.say("bye")
        await wait(s.task)
        assert keeper.ticks == 5


async def test_two_entries_due_together_run_one_turn_after_the_other(fake):
    first, second = "Give the morning brief.", "Wrap up the day's mail."
    texts = iter([first, second])

    async def fire(due):
        return next(texts)

    keeper = Keeper([DUE, DUE], fire=fire)
    async with session(fake, keeper, held=[first]) as s:
        s.start()
        await wait(s.begun[first].wait())
        await settle()
        assert s.started == [("schedule", DUE)] and not s.begun[second].is_set()
        s.release[first].set()
        await wait(s.done[second].wait())
        assert s.events == [(first, "typed", DUE), (second, "typed", DUE)]
        assert s.started == [("schedule", DUE), ("schedule", DUE)]
        assert posts(fake, "c10042") == [f"answered {first}", f"answered {second}"]
        await s.say("bye")
        await wait(s.task)


async def test_a_tick_pending_when_a_message_wins_is_kept_and_fires_after_it(fake):
    keeper = Keeper()
    async with session(fake, keeper, held=["hello"]) as s:
        s.start()
        await s.say("hello")
        await wait(s.begun["hello"].wait())
        assert keeper.ticks == 1 and not keeper.tasks[0].done()
        assert ("schedule", DUE) not in s.started
        keeper.add(DUE)
        await wait(asyncio.wait({keeper.tasks[0]}))
        await s.say("again")
        s.release["hello"].set()
        await wait(s.done["again"].wait())
        assert [e[0] for e in s.events] == ["hello", TASK, "again"]
        assert s.started == [("message", None), ("schedule", DUE), ("message", None)]
        assert keeper.ticks_at_fire == [1]
        assert posts(fake, "c7") == ["answered hello", "answered again"]
        assert posts(fake, "c10042") == [f"answered {TASK}"]
        assert not keeper.tasks[0].cancelled()
        await s.say("bye")
        await wait(s.task)


async def test_message_during_scheduled_turn_waits_and_is_answered(fake):
    keeper = Keeper([DUE])
    async with session(fake, keeper, held=[TASK]) as s:
        s.start()
        await wait(s.begun[TASK].wait())
        await s.say("hello")
        await wait(asyncio.wait({s.read_tasks[0]}))
        assert s.reads == 1
        assert not [r for r in fake.log if r[0] == "react"]
        assert [e[0] for e in s.events] == [TASK] and posts(fake, "c7") == []
        s.release[TASK].set()
        await wait(s.done["hello"].wait())
        kinds = [(r[0], r[1]) for r in fake.log if r[0] in ("send", "react")]
        assert kinds[0] == ("send", "c10042") and kinds[1][0] == "react" and kinds[2] == ("send", "c7")
        assert [(e[0], e[2]) for e in s.events] == [(TASK, DUE), ("hello", None)]
        await s.say("bye")
        await wait(s.task)


async def test_no_schedule_leaves_loop_unchanged(fake):
    async with session(fake) as s:
        assert s.repl._keeper is None and OrchestratorREPL._keeper is None
        s.start()
        await s.say("one")
        await wait(s.done["one"].wait())
        await s.say("two")
        await wait(s.done["two"].wait())
        assert posts(fake, "c7") == ["answered one", "answered two"]
        assert s.started == [("message", None), ("message", None)]
        await s.say("bye")
        await wait(s.task)
        assert s.reads == 3 and all(t is s.task for t in s.read_tasks)


async def test_a_tick_and_a_read_finishing_together_lose_neither(fake):
    keeper = Keeper([DUE])
    async with session(fake, keeper) as s:
        seen = []

        async def fire(due):
            seen.append((s.read_tasks[0].done(), s.reads))
            return TASK

        keeper.custom_fire = fire
        await s.say("hello")
        s.start()
        await wait(s.done["hello"].wait())
        assert seen == [(True, 1)]
        assert [e[0] for e in s.events] == [TASK, "hello"]
        sends = [r[1] for r in fake.log if r[0] == "send"]
        assert sends == ["c10042", "c7"]
        await s.say("bye")
        await wait(s.task)


async def test_a_scheduled_turn_leaves_the_staged_pictures_for_the_next_message(fake):
    keeper = Keeper([DUE])
    async with session(fake, keeper) as s:
        picture = image_part(png_bytes(8, 8), name="shot.png")
        s.repl._staged_images.append(picture)
        sent = {}
        inner = s.repl._agent.run_turn

        async def run_turn(task, **kw):
            sent[task] = kw.get("images")
            await inner(task, **kw)

        s.repl._agent.run_turn = run_turn
        s.start()
        await wait(s.done[TASK].wait())
        assert sent == {TASK: None} and s.repl._staged_images == [picture]
        await s.say("hello")
        await wait(s.done["hello"].wait())
        assert sent["hello"] == [picture] and s.repl._staged_images == []
        await s.say("bye")
        await wait(s.task)


@pytest.mark.parametrize("case", ["bracket", "bracket_and_turn", "fire_opens_it"])
async def test_a_schedule_does_not_open_over_a_parked_bracket(fake, polls, case):
    keeper = Keeper([DUE])
    async with session(fake, keeper) as s:
        sentinel = object()
        s.ch._kept = sentinel
        tokens = []
        turn_gate = asyncio.Event()
        if case == "bracket":
            tokens.append(await s.repl._open_bracket("parked"))
        elif case == "bracket_and_turn":
            turn = asyncio.ensure_future(turn_gate.wait())
            s.repl._turn_task = turn
            token = await s.repl._open_bracket("parked")
            tokens.append(token)
            turn.add_done_callback(lambda _t: s.repl._close_bracket(token))
        else:
            async def fire(due):
                tokens.append(await s.repl._open_bracket("parked"))
                return TASK

            keeper.custom_fire = fire
        s.start()
        if case == "bracket_and_turn":
            await settle()
        else:
            await wait(polls.three.wait())
        assert s.events == [] and s.repl._bracket is tokens[0]
        assert not [o for o, _ in s.started if o == "schedule"]
        assert s.ch._parked is sentinel
        assert keeper.fired == ([DUE] if case == "fire_opens_it" else [])
        if case == "bracket_and_turn":
            turn_gate.set()
        else:
            s.repl._close_bracket(tokens[0])
        await wait(s.done[TASK].wait())
        assert ("schedule", DUE) in s.started and [e[2] for e in s.events] == [DUE]
        await s.say("bye")
        await wait(s.task)


async def test_a_due_the_keeper_declines_runs_no_turn(fake):
    async def decline(due):
        return None

    keeper = Keeper([DUE], fire=decline)
    async with session(fake, keeper) as s:
        s.start()
        await s.say("hello")
        await wait(s.done["hello"].wait())
        assert keeper.fired == [DUE] and s.reads == 1
        assert [o for o, _ in s.started] == ["message"]
        assert [e[0] for e in s.events] == ["hello"]
        await s.say("bye")
        await wait(s.task)


async def test_a_scheduled_turn_skips_the_coauthor_step(fake):
    keeper = Keeper([DUE])
    async with session(fake, keeper) as s:
        async def coauthor():
            s.events.append("coauthor")

        async def effort():
            s.events.append("effort")

        s.repl._settle_pending_coauthor, s.repl._announce_rejected_effort_keys = coauthor, effort
        s.start()
        await wait(s.done[TASK].wait())
        await s.say("hello")
        await wait(s.done["hello"].wait())
        await s.say("bye")
        await wait(s.task)
        assert s.events == [(TASK, "typed", DUE), "effort", ("hello", "typed", None), "coauthor", "effort"]


@pytest.mark.parametrize("exit_, read_cancelled, tick_cancelled", [
    ("idle", True, [True]),
    ("scheduled_turn", True, [False]),
    ("tick_raises", False, [False]),
    ("quit", False, [True]),
])
async def test_pending_read_and_tick_are_cancelled_before_stop(fake, caplog, exit_, read_cancelled, tick_cancelled):
    keeper = Keeper([DUE] if exit_ == "scheduled_turn" else [RuntimeError("tick failed")] if exit_ == "tick_raises" else [])
    async with session(fake, keeper, held=[TASK]) as s:
        s.start()
        if exit_ == "scheduled_turn":
            await wait(s.begun[TASK].wait())
        else:
            await settle()
        if exit_ == "quit":
            await s.say("/quit")
            await wait(s.task)
        elif exit_ == "tick_raises":
            assert not s.task.done() and s.stops == []
            await s.say("hello")
            await wait(s.done["hello"].wait())
            assert s.reads == 1
            assert [r.levelname for r in caplog.records if r.name == "localharness.cli.repl"] == ["ERROR"]
            await s.say("bye")
            await wait(s.task)
        else:
            s.task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await s.task
        assert len(s.stops) == 1 and all(s.stops[0])
        assert s.read_tasks[0].cancelled() is read_cancelled
        assert [t.cancelled() for t in keeper.tasks] == tick_cancelled
        if exit_ == "scheduled_turn":
            await asyncio.wait({s.repl._turn_task})
            assert s.repl._turn_task.cancelled() and s.repl._bracket is None


@pytest.mark.parametrize("failure", ["turn", "fire"])
async def test_a_failing_scheduled_turn_leaves_the_session_running(fake, caplog, failure):
    async def broken(due):
        raise RuntimeError("fire failed")

    keeper = Keeper([DUE], fire=broken if failure == "fire" else None)
    async with session(fake, keeper, raises=[TASK] if failure == "turn" else []) as s:
        s.start()
        await s.say("hello")
        await wait(s.done["hello"].wait())
        errors = [r for r in caplog.records if r.name == "localharness.cli.repl" and r.levelname == "ERROR"]
        assert len(errors) == 1 and errors[0].exc_info is not None
        assert s.reads == 1 and not s.task.done()
        assert posts(fake, "c7") == ["answered hello"]
        await s.say("bye")
        await wait(s.task)
        assert s.repl._bracket is None


async def test_a_scheduled_task_starting_with_a_slash_is_a_message_not_a_command(fake):
    keeper = Keeper([DUE], text="/quit")
    async with session(fake, keeper) as s:
        s.start()
        await wait(s.done["/quit"].wait())
        assert s.dispatched == [] and s.events == [("/quit", "typed", DUE)]
        assert not s.task.done()
        await s.say("bye")
        await wait(s.task)


async def test_a_scheduled_turn_cancelled_by_the_user_closes_its_bracket_and_the_session_goes_on(fake):
    keeper = Keeper([DUE])
    async with session(fake, keeper, held=[TASK]) as s:
        s.start()
        await wait(s.begun[TASK].wait())
        assert s.repl._bracket is not None
        s.repl._cancelled_by_user = True
        s.repl._turn_task.cancel()
        await wait(asyncio.wait({s.repl._turn_task}))
        await s.say("hello")
        await wait(s.done["hello"].wait())
        assert not s.task.done()
        assert s.events == [(TASK, "typed", DUE), ("hello", "typed", None)]
        await s.say("bye")
        await wait(s.task)
        assert s.repl._bracket is None


async def test_the_due_time_is_cleared_when_a_scheduled_turn_ends(fake):
    keeper = Keeper([DUE])
    async with session(fake, keeper) as s:
        s.start()
        await wait(s.done[TASK].wait())
        await settle()
        assert s.events == [(TASK, "typed", DUE)] and s.ch._due is None
        await s.say("bye")
        await wait(s.task)


SENTENCE = "If there is nothing the owner needs to be told, reply with exactly: nothing and nothing else."
LATE_DUE = datetime(2026, 12, 3, 8, 30, tzinfo=timezone.utc)


async def test_a_quiet_entry_on_a_channel_that_keeps_it_gets_the_sentence_and_the_late_line_goes_with_the_bracket(fake):
    keeper = Keeper([LATE_DUE], quiet="nothing")
    async with session(fake, keeper) as s:
        s.start()
        await wait(s.done[f"{TASK}\n\n{SENTENCE}"].wait())
        await s.say("bye")
        await wait(s.task)
    late = "Scheduled for 2026-12-03 08:30, ran 2026-12-03 09:00 (UTC)."
    assert s.kept == [{"quiet": "nothing", "late": late}]
    assert posts(fake, "c10042") == [f"answered {TASK}\n\n{SENTENCE}"]


async def test_the_outcome_of_a_quiet_run_reaches_the_keeper(fake):
    keeper = Keeper([DUE], quiet="nothing")
    async with session(fake, keeper) as s:
        s.start()
        await wait(s.done[f"{TASK}\n\n{SENTENCE}"].wait())
        await settle()
        await s.say("bye")
        await wait(s.task)
    assert keeper.finished == [(DUE, False)]


async def test_a_channel_that_keeps_no_run_quiet_gets_the_plain_task_and_the_late_line_as_a_message(fake):
    keeper = Keeper([LATE_DUE], quiet="nothing")
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=("7",), ack="✅", owner="42")
    await ch.start()
    ch.keeps_quiet = False
    async with session(fake, keeper, channel=ch) as s:
        s.start()
        await wait(s.done[TASK].wait())
        await s.say("bye")
        await wait(s.task)
    assert s.kept == [{}] and s.started == [("schedule", LATE_DUE)] and keeper.finished == []
    assert posts(fake, "c10042")[0] == "Scheduled for 2026-12-03 08:30, ran 2026-12-03 09:00 (UTC)."


async def test_an_entry_without_quiet_gets_the_plain_task_and_no_outcome_is_recorded(fake):
    keeper = Keeper([DUE])
    async with session(fake, keeper) as s:
        s.start()
        await wait(s.done[TASK].wait())
        await s.say("bye")
        await wait(s.task)
    assert s.kept == [{}] and keeper.finished == []
