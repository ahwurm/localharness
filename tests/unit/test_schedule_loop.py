"""The session loop races the channel's read against a schedule keeper's tick."""
from __future__ import annotations

import asyncio
import types
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest

from localharness.cli.repl import OrchestratorREPL
from localharness.core.bus import EventBus
from tests.dispatch_support import build_dispatch_discord, install_fake_discord, isolate_discord_env

DUE = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
TASK = "Say what day it is"


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


class Keeper:
    """Stands in for the schedule keeper: hands over the outcomes it is given, one per tick."""

    def __init__(self, outcomes=(), text=TASK, fire=None):
        self.outcomes = list(outcomes)
        self.text = text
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
        return await self.custom_fire(due) if self.custom_fire else self.text


async def wait(awaitable):
    return await asyncio.wait_for(awaitable, 5)


@asynccontextmanager
async def session(fake, keeper=None, *, held=(), raises=()):
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=("7",), ack="✅", owner="42")
    await ch.start()
    kwargs = {} if keeper is None else {"keeper": keeper}
    repl = OrchestratorREPL(
        orchestrator=types.SimpleNamespace(active_workflow=None), agent_loop=None,
        channel=ch, bus=ch.bus, **kwargs)
    s = types.SimpleNamespace(
        ch=ch, repl=repl, keeper=keeper, held=set(held), raises=set(raises), events=[], started=[],
        dispatched=[], reads=0, read_tasks=[], stops=[], task=None,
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

    async def turn_started(origin, due=None):
        s.started.append((origin, due))
        await real_started(origin, due)

    async def read_input(prompt=""):
        s.reads += 1
        s.read_tasks.append(asyncio.current_task())
        text = await real_read(prompt)
        if text == "bye":
            raise EOFError
        return text

    async def stop():
        s.stops.append([t.done() for t in s.read_tasks + (keeper.tasks if keeper else [])])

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
