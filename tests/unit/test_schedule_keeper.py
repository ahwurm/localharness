"""An agent's schedule: its record, its approval and its due times."""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
import os
import re
import stat
import subprocess
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from localharness.cli import schedule
from localharness.cli.schedule import (
    CHANGED_LINE,
    SKIPPED_LINE,
    UNAPPROVED_LINE,
    DOWN_LINE,
    DOWN_LOG,
    Keeper,
    Record,
    approval_digest,
    entries,
    keeper_for,
    late_line,
    latest_due,
    load_record,
    plain_name,
    probe_for,
    read_approvals,
    read_records,
    record_key,
    write_approvals,
    write_records,
)
from localharness.config.models import ScheduleConfig
from localharness.core.cron import resolve_zone
from localharness.core.filelock import try_lock
from tests.unit.test_filelock import HOLDER
from localharness.dispatch.channel import OWNER_MESSAGES
from tests.unit.test_schedule_loop import Keeper as StandIn
from tests.unit.test_schedule_loop import fake, posts, session, settle, wait  # noqa: F401

TASK = "Say what day it is"
CRON = "0 9 * * *"
NOW = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)


def _z(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        pytest.skip(f"{name} is not in the system zone database")


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def _cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    return cfg


def _only(cfg: Path) -> Record | None:
    return next(iter(read_records(cfg, "orchestrator").values()), None)


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_approval_round_trips_and_covers_cron_zone_and_task(tmp_path: Path) -> None:
    _z("Europe/Berlin")
    cfg = _cfg(tmp_path)
    s = ScheduleConfig(cron=CRON, task=TASK)
    write_approvals(cfg, "orchestrator", [approval_digest(s)])
    assert read_approvals(cfg, "orchestrator") == {approval_digest(s)}
    assert _mode(cfg / "schedule") == 0o700
    assert _mode(cfg / "schedule" / "orchestrator.approved") == 0o600
    variants = (
        ScheduleConfig(cron="0 10 * * *", task=TASK),
        ScheduleConfig(cron=CRON, task="Say what time it is"),
        ScheduleConfig(cron=CRON, task=TASK, timezone="Europe/Berlin"),
    )
    digests = {approval_digest(v) for v in (s, *variants)}
    assert len(digests) == 4
    assert all(len(d) == 64 for d in digests)


def test_record_key_names_the_timing_not_the_task() -> None:
    key = record_key(CRON, "Europe/Berlin")
    assert key != record_key(CRON, "America/New_York")
    assert key != record_key("0 10 * * *", "Europe/Berlin")
    assert list(inspect.signature(record_key).parameters) == ["cron", "zone_name"]


def test_record_round_trips_private(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    key = record_key(CRON, "UTC")
    bare = Record(key, _utc(2026, 12, 3, 9, 0), None, None)
    full = Record(key, _utc(2026, 12, 3, 9, 0), _utc(2026, 12, 3, 9, 1), _utc(2026, 12, 3, 9, 2, 30))
    for record in (bare, full):
        write_records(cfg, "orchestrator", [record])
        assert _only(cfg) == record
    assert _mode(cfg / "schedule" / "orchestrator.json") == 0o600
    assert os.listdir(cfg / "schedule") == ["orchestrator.json"]


def test_several_missed_times_fire_once() -> None:
    berlin = _z("Europe/Berlin")
    base = _utc(2026, 12, 1, 0, 0)
    assert latest_due(base, _utc(2026, 12, 3, 10, 0), CRON, berlin) == _utc(2026, 12, 3, 8, 0)
    assert latest_due(base, _utc(2026, 12, 3, 7, 59), CRON, berlin) == _utc(2026, 12, 2, 8, 0)
    assert latest_due(_utc(2026, 12, 2, 8, 0), _utc(2026, 12, 3, 7, 59), CRON, berlin) is None
    assert latest_due(base, base + timedelta(hours=1), CRON, berlin) is None


KEY = record_key(CRON, "Europe/Berlin")


def _good(**over: object) -> bytes:
    fields = {"key": KEY, "armed_at": "2026-12-03T09:00:00+00:00", "last_due": None, "fired_at": None} | over
    return json.dumps(fields).encode()


def _plant(cfg: Path, name: str, data: bytes) -> Path:
    directory = cfg / "schedule"
    directory.mkdir(mode=0o700, exist_ok=True)
    (directory / name).write_bytes(data)
    return directory / name


def _link(cfg: Path, name: str, data: bytes) -> None:
    elsewhere = cfg.parent / "elsewhere"
    elsewhere.write_bytes(data)
    (cfg / "schedule").mkdir(mode=0o700, exist_ok=True)
    os.symlink(elsewhere, cfg / "schedule" / name)


def _directory(cfg: Path, name: str) -> None:
    (cfg / "schedule" / name).mkdir(parents=True)


UNREADABLE_RECORDS = {
    "no file": lambda cfg: None,
    "not json": lambda cfg: _plant(cfg, "orchestrator.json", b"not json"),
    "a list": lambda cfg: _plant(cfg, "orchestrator.json", b"[1, 2]"),
    "key not hex": lambda cfg: _plant(cfg, "orchestrator.json", _good(key="abc")),
    "armed_at not a time": lambda cfg: _plant(cfg, "orchestrator.json", _good(armed_at="yesterday")),
    "naive armed_at": lambda cfg: _plant(cfg, "orchestrator.json", _good(armed_at="2026-12-03T09:00:00")),
    "last_due a number": lambda cfg: _plant(cfg, "orchestrator.json", _good(last_due=5)),
    "over the cap": lambda cfg: _plant(cfg, "orchestrator.json", _good(pad="x" * 7000)),
    "a symlink": lambda cfg: _link(cfg, "orchestrator.json", _good()),
    "a directory": lambda cfg: _directory(cfg, "orchestrator.json"),
    "another cron's key": lambda cfg: _plant(cfg, "orchestrator.json", _good(key=record_key("0 10 * * *", "Europe/Berlin"))),
}


@pytest.mark.parametrize("plant", UNREADABLE_RECORDS.values(), ids=UNREADABLE_RECORDS)
def test_unreadable_record_rearms(tmp_path: Path, plant) -> None:
    cfg = _cfg(tmp_path)
    plant(cfg)
    assert load_record(read_records(cfg, "orchestrator"), KEY, NOW) == (Record(KEY, NOW, None, None), True)
    elsewhere = tmp_path / "elsewhere"
    assert not elsewhere.exists() or elsewhere.read_bytes() == _good()


def test_future_dated_record_is_reset(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    hour, day = timedelta(hours=1), timedelta(days=1)
    past = (NOW - 3 * hour, NOW - day, NOW - 2 * day)

    def stamp(armed, last_due, fired):
        return _good(armed_at=armed.isoformat(), last_due=last_due.isoformat(), fired_at=fired.isoformat())

    _plant(cfg, "orchestrator.json", stamp(NOW + hour, NOW + day, NOW + 2 * day))
    assert load_record(read_records(cfg, "orchestrator"), KEY, NOW) == (Record(KEY, NOW, NOW, NOW), False)
    _plant(cfg, "orchestrator.json", stamp(*past))
    assert load_record(read_records(cfg, "orchestrator"), KEY, NOW) == (Record(KEY, *past), False)
    _plant(cfg, "orchestrator.json", stamp(*past[:2], NOW + 2 * day))
    assert load_record(read_records(cfg, "orchestrator"), KEY, NOW) == (Record(KEY, past[0], past[1], NOW), False)


UNREADABLE_APPROVALS = {
    "no file": lambda cfg: None,
    "too short": lambda cfg: _plant(cfg, "orchestrator.approved", b"abc"),
    "upper case": lambda cfg: _plant(cfg, "orchestrator.approved", KEY.upper().encode()),
    "a symlink": lambda cfg: _link(cfg, "orchestrator.approved", KEY.encode()),
    "200 bytes": lambda cfg: _plant(cfg, "orchestrator.approved", b"a" * 200),
    "empty": lambda cfg: _plant(cfg, "orchestrator.approved", b""),
    "a second line that is not a digest": lambda cfg: _plant(cfg, "orchestrator.approved", f"{KEY}\nabc".encode()),
    "seven digests": lambda cfg: _plant(cfg, "orchestrator.approved", "\n".join([KEY] * 7).encode()),
}


@pytest.mark.parametrize("plant", UNREADABLE_APPROVALS.values(), ids=UNREADABLE_APPROVALS)
def test_an_unreadable_approval_counts_as_none(tmp_path: Path, plant) -> None:
    cfg = _cfg(tmp_path)
    plant(cfg)
    assert read_approvals(cfg, "orchestrator") == set()


GOLDEN_DIGEST = "6457a391f2f2375e15b0836e89a5b9f64f0d90cb5c9d1032ef59a22ef3cd5e73"
GOLDEN_APPROVED = "6457a391f2f2375e15b0836e89a5b9f64f0d90cb5c9d1032ef59a22ef3cd5e73"


def test_an_entry_has_the_digest_the_earlier_release_gave_it(tmp_path: Path) -> None:
    entry = ScheduleConfig(cron="0 7 * * *", timezone="Europe/Berlin", task="Give the morning brief.")
    assert approval_digest(entry) == GOLDEN_DIGEST
    cfg = _cfg(tmp_path)
    _plant(cfg, "orchestrator.approved", GOLDEN_APPROVED.encode())
    assert read_approvals(cfg, "orchestrator") == {GOLDEN_DIGEST}
    write_approvals(cfg, "orchestrator", [approval_digest(entry)])
    assert (cfg / "schedule" / "orchestrator.approved").read_bytes() == GOLDEN_APPROVED.encode()


def test_two_entries_make_a_two_line_file_and_a_change_keeps_the_other_digest(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    a, b = (ScheduleConfig(cron=c, timezone="UTC", task=TASK) for c in ("0 7 * * *", "0 17 * * *"))
    write_approvals(cfg, "orchestrator", [approval_digest(a), approval_digest(b)])
    assert (cfg / "schedule" / "orchestrator.approved").read_text() == f"{approval_digest(a)}\n{approval_digest(b)}"
    moved = ScheduleConfig(cron="0 18 * * *", timezone="UTC", task=TASK)
    assert approval_digest(moved) not in read_approvals(cfg, "orchestrator")
    assert approval_digest(a) in read_approvals(cfg, "orchestrator")


def test_reading_writes_nothing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert _only(cfg) is None
    assert load_record(read_records(cfg, "orchestrator"), KEY, NOW)[1] is True
    assert read_approvals(cfg, "orchestrator") == set()
    assert os.listdir(cfg) == []


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "../x", "x\0y"])
def test_a_name_that_is_not_a_plain_file_name_is_refused(tmp_path: Path, name: str) -> None:
    cfg = _cfg(tmp_path)
    assert not plain_name(name)
    record = Record(KEY, NOW, None, None)
    for call in (lambda: write_records(cfg, name, [record]), lambda: write_approvals(cfg, name, [KEY]),
                 lambda: read_records(cfg, name), lambda: read_approvals(cfg, name)):
        with pytest.raises(ValueError):
            call()
    assert os.listdir(cfg) == []
    assert plain_name("orchestrator")


def test_the_due_search_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = schedule.next_due

    def counted(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(schedule, "next_due", counted)
    assert latest_due(_utc(2025, 12, 3, 9, 0, 30), _utc(2026, 12, 3, 9, 0, 30), "* * * * *", UTC) == _utc(2026, 12, 3, 9, 0)
    assert len(calls) <= 40
    assert latest_due(_utc(2024, 3, 1), _utc(2028, 3, 1), "0 0 29 2 *", UTC) == _utc(2028, 2, 29)


class Clock:
    """A clock the test moves: `sleep` moves it by what was asked (or by `jump`), or, when manual, waits for `advance`."""

    def __init__(self, start: datetime, *, manual: bool = False, jump: timedelta | None = None) -> None:
        self.t, self.manual, self.jump, self.slept = start, manual, jump, []
        self._moved = asyncio.Event()

    def now(self) -> datetime:
        return self.t

    def advance(self, **delta: int) -> None:
        self.t += timedelta(**delta)
        self._moved.set()

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        if not self.manual:
            self.t += self.jump or timedelta(seconds=seconds)
            return
        deadline = self.t + timedelta(seconds=seconds)
        while self.t < deadline:
            self._moved.clear()
            await self._moved.wait()


def _keeper(cfg: Path, clock: Clock, *, schedule=None, approved=True, say=None, reachable=None):
    """A keeper over one schedule or a list of them; `approved` is True (all), False, or the ones the file approves."""
    schedules = schedule if isinstance(schedule, list) else [schedule or ScheduleConfig(cron=CRON, task=TASK, timezone="UTC")]
    if approved:
        write_approvals(cfg, "orchestrator", [approval_digest(s) for s in (schedules if approved is True else approved)])
    said, probe = [], types.SimpleNamespace(up=True, calls=0)

    async def tell(line: str) -> None:
        said.append(line)

    async def answer() -> bool:
        probe.calls += 1
        return probe.up

    keeper = Keeper(cfg, "orchestrator", schedules,
                    say=say or tell, reachable=reachable or answer, now=clock.now, sleep=clock.sleep)
    return keeper, said, probe


def _recorded(keeper: Keeper) -> Keeper:
    """The keeper with the tasks its ticks ran in kept, as the session helper reads them."""
    real, keeper.tasks = keeper.tick, []

    async def tick():
        keeper.tasks.append(asyncio.current_task())
        return await real()

    keeper.tick = tick
    return keeper


async def until(predicate) -> None:
    async def spin() -> None:
        while not predicate():
            await asyncio.sleep(0)

    await wait(spin())


async def test_first_seen_schedule_is_armed_not_fired(tmp_path: Path) -> None:
    _z("Europe/Berlin")
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, said, _ = _keeper(cfg, clock, schedule=ScheduleConfig(cron=CRON, task=TASK, timezone="Europe/Berlin"))
    assert await keeper.tick() is None
    assert said == ["schedule armed, next 2026-12-04 09:00 Europe/Berlin: Say what day it is"]
    assert _only(cfg) == Record(record_key(CRON, "Europe/Berlin"), _utc(2026, 12, 3, 8, 30), None, None)
    assert len(clock.slept) == 1 and clock.slept[0] <= 60
    clock.t = _utc(2026, 12, 4, 8, 0, 30)
    due = await keeper.tick()
    assert due == _utc(2026, 12, 4, 8, 0) and due.tzinfo.key == "Europe/Berlin"
    assert len(clock.slept) == 1 and len(said) == 1


async def test_record_written_before_turn(fake, tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(datetime.now(UTC).replace(second=0, microsecond=0), manual=True)
    ch_of = types.SimpleNamespace(ch=None)

    async def say(line: str) -> None:
        await ch_of.ch.send_to_owner(line)

    keeper, _, _ = _keeper(cfg, clock, schedule=ScheduleConfig(cron="* * * * *", task=TASK, timezone="UTC"), say=say)
    async with session(fake, _recorded(keeper)) as s:
        ch_of.ch = s.ch
        s.ch.background = True
        seen = []
        inner = s.repl._agent.run_turn

        async def run_turn(task, **kw):
            seen.append((_only(cfg), clock.now()))
            await inner(task, **kw)

        s.repl._agent.run_turn = run_turn
        s.start()
        await until(lambda: len(posts(fake, "c10042")) == 1)
        assert posts(fake, "c10042")[0].startswith("schedule armed, next ")
        clock.advance(minutes=1)
        await wait(s.done[TASK].wait())
        (record, at), = seen
        assert record.last_due == at == record.fired_at
        assert s.events == [(TASK, "typed", at)] and s.started == [("schedule", at)]
        assert posts(fake, "c10042")[1:] == [f"answered {TASK}"]
        await s.say("bye")
        await wait(s.task)
    keeper._lock.close()


async def test_restart_after_fire_does_not_fire_again(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    first, said, _ = _keeper(cfg, clock)
    assert await first.tick() is None
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await first.tick()
    assert due == _utc(2026, 12, 3, 9, 0) and (await first.fire(due)).task == TASK
    first._lock.close()
    second, said, _ = _keeper(cfg, clock)
    assert await second.tick() is None
    assert second._lock is not None and said == []
    assert _only(cfg).last_due == due
    second._lock.close()


def _stamp(cfg: Path, cron: str, zone: str, **at: datetime | None) -> bytes:
    fields = {"armed_at": _utc(2026, 12, 1, 8, 30), "last_due": None, "fired_at": None} | at
    write_records(cfg, "orchestrator", [Record(record_key(cron, zone), **fields)])
    return (cfg / "schedule" / "orchestrator.json").read_bytes()


async def test_no_approved_means_no_schedule_kept(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, said, _ = _keeper(cfg, clock, approved=False)
    assert await keeper.tick() is None
    assert said == [CHANGED_LINE] and keeper._lock is None
    try_lock(cfg / "schedule" / "orchestrator.lock").close()
    assert not (cfg / "schedule" / "orchestrator.json").exists()
    clock.t += timedelta(days=3)
    assert [await keeper.tick() for _ in range(5)] == [None] * 5
    assert said == [CHANGED_LINE]
    assert await keeper.fire(_utc(2026, 12, 6, 9, 0)) is None
    assert not (cfg / "schedule" / "orchestrator.json").exists()


async def test_a_session_that_keeps_no_schedule_frees_the_lock_and_takes_it_once_approved(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    plan = ScheduleConfig(cron=CRON, task=TASK, timezone="UTC")
    keeper, said, _ = _keeper(cfg, clock, approved=False)
    assert [await keeper.tick() for _ in range(3)] == [None] * 3
    assert said == [CHANGED_LINE] and keeper._lock is None and clock.slept == [60] * 3
    try_lock(cfg / "schedule" / "orchestrator.lock").close()
    write_approvals(cfg, "orchestrator", [approval_digest(plan)])
    assert await keeper.tick() is None
    assert keeper._slots and keeper._lock is not None and len(said) == 2 and said[1].startswith("schedule armed")
    keeper._lock.close()


async def test_a_record_that_cannot_be_first_written_frees_the_lock_and_says_so_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    keeper, said, _ = _keeper(cfg, Clock(_utc(2026, 12, 3, 8, 30)))

    def refuse(*_args) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(schedule, "write_records", refuse)
    assert [await keeper.tick() for _ in range(3)] == [None] * 3
    assert len(_warnings(caplog)) == 1 and "disk full" in _warnings(caplog)[0]
    assert keeper._lock is None and not keeper._slots and said == []
    try_lock(cfg / "schedule" / "orchestrator.lock").close()


async def test_changed_task_is_not_kept_until_approved(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    old, new = ScheduleConfig(cron=CRON, task=TASK, timezone="UTC"), ScheduleConfig(cron=CRON, task="Name the largest file here", timezone="UTC")
    write_approvals(cfg, "orchestrator", [approval_digest(old)])
    first, said, _ = _keeper(cfg, clock, schedule=new, approved=False)
    assert await first.tick() is None and said == [CHANGED_LINE]
    second, said, _ = _keeper(cfg, clock, schedule=new)
    assert await second.tick() is None
    assert second._lock is not None and CHANGED_LINE not in said and len(said) == 1
    clock.t = _utc(2026, 12, 4, 9, 0, 30)
    due = await second.tick()
    assert due == _utc(2026, 12, 4, 9, 0) and (await second.fire(due)).task == "Name the largest file here"
    second._lock.close()


async def test_changed_cron_rearms_and_says_so(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 0))
    _stamp(cfg, CRON, "UTC", last_due=_utc(2026, 12, 2, 9, 0), fired_at=_utc(2026, 12, 2, 9, 0, 5))
    keeper, said, _ = _keeper(cfg, clock, schedule=ScheduleConfig(cron="30 7 * * *", task=TASK, timezone="UTC"))
    assert await keeper.tick() is None
    assert said == ["schedule armed, next 2026-12-04 07:30 UTC: Say what day it is"]
    assert _only(cfg) == Record(record_key("30 7 * * *", "UTC"), _utc(2026, 12, 3, 8, 0), None, None)
    keeper._lock.close()


async def test_changed_task_does_not_rearm(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 0))
    before = _stamp(cfg, CRON, "UTC", last_due=_utc(2026, 12, 2, 9, 0), fired_at=_utc(2026, 12, 2, 9, 0, 5))
    keeper, said, _ = _keeper(cfg, clock, schedule=ScheduleConfig(cron=CRON, task="Name the largest file here", timezone="UTC"))
    assert await keeper.tick() is None
    assert said == [] and keeper._lock is not None
    assert (cfg / "schedule" / "orchestrator.json").read_bytes() == before
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await keeper.tick()
    assert due == _utc(2026, 12, 3, 9, 0) and (await keeper.fire(due)).task == "Name the largest file here"
    keeper._lock.close()


async def test_zone_move_rearms_without_new_approval(tmp_path: Path) -> None:
    _z("Europe/Berlin"), _z("America/New_York")
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 0))
    _stamp(cfg, CRON, "Europe/Berlin", last_due=_utc(2026, 12, 2, 8, 0), fired_at=_utc(2026, 12, 2, 8, 0, 5))
    keeper, said, _ = _keeper(cfg, clock, schedule=ScheduleConfig(cron=CRON, task=TASK, timezone="America/New_York"))
    assert await keeper.tick() is None
    assert said == ["schedule armed, next 2026-12-03 09:00 America/New_York: Say what day it is"]
    assert _only(cfg).key == record_key(CRON, "America/New_York")
    keeper._lock.close()


async def test_missed_time_fires_once_on_start(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 10, 0))
    _stamp(cfg, CRON, "UTC", armed_at=_utc(2026, 12, 1, 8, 30))
    keeper, said, _ = _keeper(cfg, clock)
    due = await keeper.tick()
    assert due == _utc(2026, 12, 3, 9, 0) and clock.slept == [] and said == []
    assert (await keeper.fire(due)).task == TASK
    assert await keeper.tick() is None
    keeper._lock.close()


async def test_clock_jump_fires_once(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 9, 30), jump=timedelta(days=7))
    keeper, _, _ = _keeper(cfg, clock)
    due = await keeper.tick()
    assert due == _utc(2026, 12, 10, 9, 0)
    assert (await keeper.fire(due)).task == TASK
    clock.jump = None
    assert await keeper.tick() is None
    keeper._lock.close()


async def test_a_clock_stepped_back_mid_session_still_fires_at_the_time_it_shows(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 9, 30))
    _stamp(cfg, CRON, "UTC", armed_at=_utc(2026, 12, 1, 8, 30), last_due=_utc(2026, 12, 3, 9, 0), fired_at=_utc(2026, 12, 3, 9, 0, 5))
    keeper, _, _ = _keeper(cfg, clock)
    assert await keeper.tick() is None
    clock.t = _utc(2026, 12, 2, 8, 0)
    assert await keeper.tick() is None
    clock.t = _utc(2026, 12, 2, 9, 0, 30)
    assert await keeper.tick() == _utc(2026, 12, 2, 9, 0)
    keeper._lock.close()


def test_keeper_for_keeps_only_a_schedule_with_cron_and_task(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _z("Europe/Berlin")

    def build(schedule, name: str = "orchestrator"):
        return keeper_for(tmp_path, types.SimpleNamespace(name=name, schedule=schedule and [schedule]), say=None, reachable=None)

    assert build(None) is None
    assert build(ScheduleConfig()) is None
    assert build(types.SimpleNamespace(cron=CRON, task=None, timezone=None)) is None
    assert caplog.records == []
    assert build(ScheduleConfig(cron=CRON, task=TASK), name="a/b") is None
    assert [r.levelname for r in caplog.records if r.name == "localharness.cli.schedule"] == ["WARNING"]
    for timezone in ("Europe/Berlin", None):
        keeper = build(ScheduleConfig(cron=CRON, task=TASK, timezone=timezone))
        assert isinstance(keeper, Keeper) and (keeper._entries[0].zone, keeper._entries[0].zone_name) == resolve_zone(timezone)


@pytest.mark.parametrize("approved", [True, False], ids=["armed line", "changed line"])
async def test_keeper_lines_go_to_the_owner_over_an_open_bracket(fake, tmp_path: Path, approved: bool) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(datetime.now(UTC).replace(second=0, microsecond=0), manual=True)
    ch_of = types.SimpleNamespace(ch=None)

    async def say(line: str) -> None:
        await ch_of.ch.send_to_owner(line)

    keeper, _, _ = _keeper(cfg, clock, schedule=ScheduleConfig(cron="* * * * *", task=TASK, timezone="UTC"), approved=approved, say=say)
    async with session(fake, _recorded(keeper)) as s:
        ch_of.ch = s.ch
        s.ch.background = True
        s.ch._kept = fake.channel(7)
        token = await s.repl._open_bracket("parked")
        await s.ch.send_message("probe")
        assert posts(fake, "c7") == ["probe"]
        s.start()
        await until(lambda: len(posts(fake, "c10042")) == 1)
        (line,) = posts(fake, "c10042")
        assert (line == CHANGED_LINE) if not approved else (line.startswith("schedule armed, next ") and TASK in line)
        assert posts(fake, "c7") == ["probe"]
        s.repl._close_bracket(token)
        await s.say("bye")
        await wait(s.task)
    if keeper._lock is not None:
        keeper._lock.close()


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "localharness.cli.schedule" and r.levelname == "WARNING"]


async def _armed(cfg: Path, clock: Clock, **kw):
    """A keeper that has armed at the clock's time."""
    keeper, said, probe = _keeper(cfg, clock, **kw)
    assert await keeper.tick() is None and keeper._slots
    return keeper, said, probe


async def test_a_held_lock_is_logged_once_and_tried_again_at_each_tick(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    keeper, said, _ = _keeper(cfg, Clock(_utc(2026, 12, 3, 8, 30)))
    holder = try_lock(cfg / "schedule" / "orchestrator.lock")
    assert [await keeper.tick(), await keeper.tick()] == [None, None]
    assert _warnings(caplog) == [f"session {os.getpid()} keeps the schedule"]
    assert said == [] and _only(cfg) is None and keeper._lock is None
    holder.close()
    assert await keeper.tick() is None
    assert keeper._lock is not None and len(said) == 1 and said[0].startswith("schedule armed")
    keeper._lock.close()


async def test_a_killed_holder_frees_the_schedule_lock(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    keeper, said, _ = _keeper(cfg, Clock(_utc(2026, 12, 3, 8, 30)))
    env = {k: v for k, v in os.environ.items() if k != "LOCALHARNESS_COMMIT"}
    child = subprocess.Popen([sys.executable, "-c", HOLDER, str(cfg / "schedule" / "orchestrator.lock")],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        assert await keeper.tick() is None
        assert _warnings(caplog) == [f"session {child.pid} keeps the schedule"] and keeper._lock is None
    finally:
        child.kill()
        child.wait()
    assert await keeper.tick() is None
    assert keeper._lock is not None and len(said) == 1
    keeper._lock.close()


async def test_a_lock_that_cannot_be_taken_keeps_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    keeper, said, _ = _keeper(cfg, Clock(_utc(2026, 12, 3, 8, 30)))
    (cfg / "schedule" / "orchestrator.lock").mkdir()
    assert [await keeper.tick(), await keeper.tick()] == [None, None]
    assert len(_warnings(caplog)) == 1 and said == []
    assert keeper._lock is None and not keeper._slots and _only(cfg) is None


async def test_down_server_leaves_record(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, _, probe = await _armed(cfg, clock)
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await keeper.tick()
    before = (cfg / "schedule" / "orchestrator.json").read_bytes()
    probe.up = False
    assert [await keeper.fire(due), await keeper.fire(due)] == [None, None]
    assert (cfg / "schedule" / "orchestrator.json").read_bytes() == before
    assert _warnings(caplog) == [DOWN_LOG]
    probe.up = True
    assert (await keeper.fire(due)).task == TASK
    assert _only(cfg).last_due == due
    probe.up = False
    assert await keeper.fire(due + timedelta(days=1)) is None
    assert _warnings(caplog) == [DOWN_LOG, DOWN_LOG]
    keeper._lock.close()


async def test_the_owner_is_told_once_for_each_outage_and_the_line_holds_no_task(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, said, probe = await _armed(cfg, clock)
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await keeper.tick()
    said.clear()
    probe.up = False
    await keeper.fire(due)
    await keeper.fire(due)
    assert said == [DOWN_LINE] and TASK not in DOWN_LINE
    probe.up = True
    assert (await keeper.fire(due)).task == TASK
    probe.up = False
    await keeper.fire(due + timedelta(days=1))
    assert said == [DOWN_LINE, DOWN_LINE]
    keeper._lock.close()


async def test_a_say_that_raises_leaves_the_outage_open_and_the_retry_set(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))

    async def broken(line: str) -> None:
        raise OSError("gateway down")

    keeper, _, probe = await _armed(cfg, clock, say=broken)
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await keeper.tick()
    probe.up = False
    assert await keeper.fire(due) is None
    assert keeper._down and keeper._retry_at == clock.t + timedelta(seconds=60)
    keeper._lock.close()


async def test_a_failed_probe_does_not_offer_the_same_due_at_once(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, _, probe = await _armed(cfg, clock)
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await keeper.tick()
    probe.up = False
    assert await keeper.fire(due) is None
    clock.slept.clear()
    assert await keeper.tick() == due
    assert clock.slept == [60]
    keeper._lock.close()


async def test_a_record_that_cannot_be_written_fires_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, _, _ = await _armed(cfg, clock)
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await keeper.tick()

    def refuse(*_a: object) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(schedule, "write_records", refuse)
    assert await keeper.fire(due) is None
    assert [r.levelname for r in caplog.records if r.name == "localharness.cli.schedule"] == ["ERROR"]
    assert _only(cfg).last_due is None
    clock.slept.clear()
    assert await keeper.tick() == due and clock.slept == [60]
    keeper._lock.close()


async def test_a_failing_say_does_not_stop_the_keeper(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))

    async def broken(line: str) -> None:
        raise RuntimeError("cannot send")

    keeper, _, _ = _keeper(cfg, clock, say=broken)
    assert await keeper.tick() is None
    assert _only(cfg) is not None and keeper._slots
    assert [r.levelname for r in caplog.records if r.name == "localharness.cli.schedule"] == ["ERROR"]
    clock.t = _utc(2026, 12, 4, 9, 0, 30)
    assert await keeper.tick() == _utc(2026, 12, 4, 9, 0)
    keeper._lock.close()


async def test_the_probe_asks_the_live_server_by_keywords(monkeypatch: pytest.MonkeyPatch) -> None:
    from localharness.provider import server

    calls, results = [], [[], TimeoutError("late"), ValueError("bad"), []]

    async def wait_ready(*args: object, **kw: object) -> list[str]:
        calls.append((args, kw))
        if isinstance(result := results.pop(0), Exception):
            raise result
        return result

    monkeypatch.setattr(server, "wait_ready", wait_ready)
    cfg = types.SimpleNamespace(base_url="http://127.0.0.1:9/v1/", api_key="k")
    probe = probe_for(lambda: cfg)
    assert await probe() is True
    assert calls == [(("http://127.0.0.1:9/v1",), {"timeout_seconds": 5, "poll_seconds": 1.0, "liveness": True, "api_key": "k"})]
    assert [await probe(), await probe()] == [False, False]
    cfg.base_url = "http://127.0.0.1:10/v1"
    assert await probe() is True and calls[-1][0] == ("http://127.0.0.1:10/v1",)

    async def hang(*_a: object, **_k: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "wait_ready", hang)
    monkeypatch.setattr(schedule, "PROBE_TIMEOUT_S", -0.99)
    assert await probe() is False


async def test_probe_runs_when_slot_is_free(fake, tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(datetime.now(UTC).replace(second=0, microsecond=0), manual=True)
    ch_of, asked = types.SimpleNamespace(ch=None), []

    async def say(line: str) -> None:
        await ch_of.ch.send_to_owner(line)

    async def reachable() -> bool:
        asked.append(posts(fake, "c7"))
        return True

    keeper, _, _ = _keeper(cfg, clock, schedule=ScheduleConfig(cron="* * * * *", task=TASK, timezone="UTC"), say=say, reachable=reachable)
    async with session(fake, _recorded(keeper), held=["hello"]) as s:
        ch_of.ch = s.ch
        s.ch.background = True
        s.start()
        await until(lambda: len(posts(fake, "c10042")) == 1)
        await s.say("hello")
        await wait(s.begun["hello"].wait())
        clock.advance(minutes=1)
        await wait(asyncio.wait({s.repl._keeper.tasks[-1]}))
        await settle()
        assert asked == []
        s.release["hello"].set()
        await wait(s.done[TASK].wait())
        assert asked == [["answered hello"]]
        assert [o for o, _ in s.started] == ["message", "schedule"]
        await s.say("bye")
        await wait(s.task)
    keeper._lock.close()


async def test_a_bracket_opened_during_the_probe_holds_the_scheduled_turn(fake, tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(datetime.now(UTC).replace(second=0, microsecond=0), manual=True)
    ch_of, probing, release_probe, asked = types.SimpleNamespace(ch=None), asyncio.Event(), asyncio.Event(), []

    async def say(line: str) -> None:
        await ch_of.ch.send_to_owner(line)

    async def reachable() -> bool:
        asked.append(1)
        probing.set()
        await release_probe.wait()
        return True

    keeper, _, _ = _keeper(cfg, clock, schedule=ScheduleConfig(cron="* * * * *", task=TASK, timezone="UTC"), say=say, reachable=reachable)
    async with session(fake, _recorded(keeper)) as s:
        ch_of.ch = s.ch
        s.ch.background = True
        sentinel = s.ch._kept = object()
        s.start()
        await until(lambda: len(posts(fake, "c10042")) == 1)
        clock.advance(minutes=1)
        await wait(probing.wait())
        token = await s.repl._open_bracket("parked")
        turn_gate = asyncio.Event()
        s.repl._turn_task = turn = asyncio.ensure_future(turn_gate.wait())
        turn.add_done_callback(lambda _t: s.repl._close_bracket(token))
        release_probe.set()
        await until(lambda: _only(cfg).last_due is not None)
        await settle()
        due = _only(cfg).last_due
        assert due == clock.now() and s.events == [] and s.repl._bracket is token and s.ch._parked is sentinel
        assert [o for o, _ in s.started] == ["parked"]
        turn_gate.set()
        await wait(s.done[TASK].wait())
        assert s.started == [("parked", None), ("schedule", due)] and s.events == [(TASK, "typed", due)]
        assert asked == [1] and posts(fake, "c10042")[1:] == [f"answered {TASK}"]
        await s.say("bye")
        await wait(s.task)
    keeper._lock.close()


async def test_a_down_server_does_not_spin_the_session_loop(fake, tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(datetime.now(UTC).replace(second=0, microsecond=0), manual=True)
    ch_of = types.SimpleNamespace(ch=None)

    async def say(line: str) -> None:
        await ch_of.ch.send_to_owner(line)

    keeper, _, probe = _keeper(cfg, clock, schedule=ScheduleConfig(cron="* * * * *", task=TASK, timezone="UTC"), say=say)
    probe.up = False
    async with session(fake, _recorded(keeper)) as s:
        ch_of.ch = s.ch
        s.ch.background = True
        s.start()
        await until(lambda: len(posts(fake, "c10042")) == 1)
        clock.advance(minutes=1)
        await until(lambda: probe.calls == 1)
        for _ in range(4):
            await settle()
        assert probe.calls == 1 and s.events == [] and clock.slept[-1] == 60
        clock.advance(seconds=60)
        await until(lambda: probe.calls == 2)
        probe.up = True
        clock.advance(seconds=60)
        await wait(s.done[TASK].wait())
        assert probe.calls == 3 and len(s.events) == 1
        await s.say("bye")
        await wait(s.task)
    keeper._lock.close()


LATE = r"Scheduled for 2026-01-01 09:00, ran \d{4}-\d\d-\d\d \d\d:\d\d \(Europe/Berlin\)\."


async def test_late_run_says_so(fake) -> None:
    due = datetime(2026, 12, 3, 9, 0, tzinfo=_z("Europe/Berlin"))
    assert late_line(due, due + timedelta(minutes=5)) is None and late_line(due, due - timedelta(hours=1)) is None
    assert late_line(due, _utc(2026, 12, 3, 8, 5, 1)) == "Scheduled for 2026-12-03 09:00, ran 2026-12-03 09:05 (Europe/Berlin)."
    assert late_line(datetime(2026, 12, 3, 9, 0, tzinfo=UTC), _utc(2026, 12, 3, 9, 6)) == "Scheduled for 2026-12-03 09:00, ran 2026-12-03 09:06 (UTC)."
    due = datetime(2026, 1, 1, 9, 0, tzinfo=due.tzinfo)
    owner, events = await _scheduled_run(fake, due)
    assert len(owner) == 2 and re.fullmatch(LATE, owner[0]) and owner[1] == "m0"
    assert events == [(TASK, "typed", due)]


async def test_a_late_line_that_cannot_be_sent_does_not_cost_the_run(fake, caplog: pytest.LogCaptureFixture) -> None:
    due = datetime(2026, 1, 1, 9, 0, tzinfo=_z("Europe/Berlin"))
    owner, events = await _scheduled_run(fake, due, late_fails=True)
    assert owner == ["m0"] and events == [(TASK, "typed", due)]
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR" and r.name == "localharness.cli.repl"] == ["the late line could not be sent"]


async def _scheduled_run(fake, due: datetime, sends: int = 1, late_fails: bool = False) -> tuple[list[str], list]:
    before = len(posts(fake, "c10042"))
    async with session(fake, StandIn([due])) as s:
        s.ch.background = True
        send = s.ch.send_message

        async def send_message(text, *args, **kw):
            if late_fails and text.startswith("Scheduled for"):
                raise OSError("the channel is gone")
            return await send(text, *args, **kw)

        s.ch.send_message = send_message

        async def run_turn(task, on_token=None, **kw):
            s.events.append((task, kw.get("subtype"), s.ch._due))
            for i in range(sends):
                await s.ch.send_message(f"m{i}")
            s.done[task].set()

        s.repl._agent.run_turn = run_turn
        s.start()
        await wait(s.done[TASK].wait())
        await s.say("bye")
        await wait(s.task)
        return posts(fake, "c10042")[before:], s.events


async def test_the_late_line_counts_toward_the_owners_cap(fake) -> None:
    due = datetime(2026, 1, 1, 9, 0, tzinfo=_z("Europe/Berlin"))
    late, _ = await _scheduled_run(fake, due, OWNER_MESSAGES + 1)
    on_time, _ = await _scheduled_run(fake, datetime.now(due.tzinfo), OWNER_MESSAGES + 1)
    assert late[1:OWNER_MESSAGES] == [f"m{i}" for i in range(OWNER_MESSAGES - 1)] and late[OWNER_MESSAGES].startswith("cut at")
    assert on_time[:OWNER_MESSAGES] == [f"m{i}" for i in range(OWNER_MESSAGES)] and on_time[OWNER_MESSAGES].startswith("cut at")


async def test_an_on_time_scheduled_run_says_nothing_first(fake) -> None:
    owner, _ = await _scheduled_run(fake, datetime.now(_z("Europe/Berlin")))
    assert owner == ["m0"]


def _names(node: ast.AST) -> set[str]:
    return {n.id if isinstance(n, ast.Name) else n.attr for n in ast.walk(node) if isinstance(n, (ast.Name, ast.Attribute))}


async def test_approved_has_one_writer(tmp_path: Path) -> None:
    root = Path(schedule.__file__).parents[1]
    defined, called, spelled = set(), set(), set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "write_approvals":
                defined.add(rel)
            if isinstance(node, ast.Call) and "write_approvals" in _names(node.func):
                called.add(rel)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".approved"):
                spelled.add(rel)
    assert (defined, called, spelled) == ({"cli/schedule.py"}, {"cli/session_autostart.py"}, {"cli/schedule.py"})

    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, _, _ = _keeper(cfg, clock)
    path = cfg / "schedule" / "orchestrator.approved"
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    assert await keeper.tick() is None
    clock.t = _utc(2026, 12, 4, 9, 0, 30)
    due = await keeper.tick()
    assert due is not None and (await keeper.fire(due)).task == TASK
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    keeper._lock.close()


def test_a_due_time_is_the_wall_clock_time_across_a_clock_change() -> None:
    berlin = _z("Europe/Berlin")
    before, after = _utc(2026, 3, 27, 0, 0), _utc(2026, 3, 30, 12, 0)
    assert latest_due(before, after, CRON, berlin) == _utc(2026, 3, 30, 7, 0)
    assert latest_due(before, _utc(2026, 3, 29, 12, 0), CRON, berlin) == _utc(2026, 3, 29, 7, 0)
    assert latest_due(_utc(2026, 3, 30, 7, 0), after, CRON, berlin) is None


def test_a_time_already_fired_is_not_due_again() -> None:
    due = _utc(2026, 12, 3, 8, 0)
    assert latest_due(due, due + timedelta(minutes=30), CRON, _z("Europe/Berlin")) is None


MORNING = ScheduleConfig(cron="0 7 * * *", timezone="UTC", task="Give the morning brief.")
EVENING = ScheduleConfig(cron="0 17 * * *", timezone="UTC", task="Wrap up the day's mail.")
GOLDEN_RECORD = ('{"key": "0db7fed1d0c6fd9b502e8ab43a76c132025d0c92efed8ebdc6ad1fd0c0012d85", "armed_at": "2026-12-01T05:00:00+00:00", '
                 '"last_due": "2026-12-19T05:00:00+00:00", "fired_at": "2026-12-19T05:00:03+00:00"}')


def test_entries_number_the_items_that_have_a_cron_and_a_task() -> None:
    same_time = ScheduleConfig(cron="0 7 * * *", timezone="UTC", task="Another.")
    found = entries([MORNING, same_time, EVENING, ScheduleConfig()])
    assert [(e.k, e.skipped_by) for e in found] == [(1, None), (2, 1), (3, None)]
    assert entries([ScheduleConfig(), MORNING])[0].k == 1 and entries(None) == [] and entries([ScheduleConfig()]) == []


def test_an_unset_zone_is_the_machines_for_the_time_two_entries_share(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(schedule, "resolve_zone", lambda configured: (UTC, "UTC"))
    unset = ScheduleConfig(cron="0 7 * * *", task="Another.")
    assert [e.skipped_by for e in entries([MORNING, unset])] == [None, 1]


def test_a_cron_is_shown_without_a_control_character() -> None:
    (entry,) = entries([ScheduleConfig(cron="*/5\r0 7 * *", timezone="UTC", task=TASK)])
    assert "\r" not in entry.cron_shown and entry.schedule.cron == "*/5\r0 7 * *"


def test_a_record_file_of_the_earlier_release_reads_and_a_lone_record_writes_the_same_bytes(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _plant(cfg, "orchestrator.json", GOLDEN_RECORD.encode())
    (record,) = read_records(cfg, "orchestrator").values()
    assert record.key == "0db7fed1d0c6fd9b502e8ab43a76c132025d0c92efed8ebdc6ad1fd0c0012d85"
    write_records(cfg, "orchestrator", [record])
    assert (cfg / "schedule" / "orchestrator.json").read_text() == GOLDEN_RECORD


def test_several_records_round_trip_as_a_list(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    one, two = Record(record_key(CRON, "UTC"), NOW, None, None), Record(record_key("0 10 * * *", "UTC"), NOW, NOW, NOW)
    write_records(cfg, "orchestrator", [one, two])
    assert (cfg / "schedule" / "orchestrator.json").read_text().startswith("[")
    assert read_records(cfg, "orchestrator") == {one.key: one, two.key: two}


async def test_an_agent_the_earlier_release_ran_keeps_running_and_is_not_asked_again(tmp_path: Path) -> None:
    _z("Europe/Berlin")
    cfg = _cfg(tmp_path)
    _plant(cfg, "orchestrator.approved", GOLDEN_APPROVED.encode())
    _plant(cfg, "orchestrator.json", GOLDEN_RECORD.encode())
    lone = ScheduleConfig(cron="0 7 * * *", timezone="Europe/Berlin", task="Give the morning brief.")
    clock = Clock(_utc(2026, 12, 20, 7, 0))
    keeper, said, _ = _keeper(cfg, clock, schedule=lone, approved=False)
    due = await keeper.tick()
    assert said == [] and due == _utc(2026, 12, 20, 6, 0)
    assert (await keeper.fire(due)).task == "Give the morning brief."
    assert len(read_records(cfg, "orchestrator")) == 1 and (cfg / "schedule" / "orchestrator.json").read_text().startswith("{")
    keeper._lock.close()


async def _two_fired(cfg: Path, clock: Clock):
    keeper, said, probe = _keeper(cfg, clock, schedule=[MORNING, EVENING])
    assert await keeper.tick() is None
    return keeper, said


async def test_two_entries_each_fire_at_their_time_with_their_own_record(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 6, 0))
    keeper, said = await _two_fired(cfg, clock)
    assert len(said) == 2 and all(line.startswith("schedule armed") for line in said)
    clock.t = _utc(2026, 12, 3, 7, 0, 30)
    due = await keeper.tick()
    assert due == _utc(2026, 12, 3, 7, 0) and (await keeper.fire(due)).task == MORNING.task
    clock.t = _utc(2026, 12, 3, 17, 0, 30)
    due = await keeper.tick()
    assert due == _utc(2026, 12, 3, 17, 0) and (await keeper.fire(due)).task == EVENING.task
    table = read_records(cfg, "orchestrator")
    assert table[record_key("0 7 * * *", "UTC")].last_due == _utc(2026, 12, 3, 7, 0)
    assert table[record_key("0 17 * * *", "UTC")].last_due == _utc(2026, 12, 3, 17, 0)
    keeper._lock.close()
    again, said, _ = _keeper(cfg, clock, schedule=[MORNING, EVENING])
    assert await again.tick() is None and said == []
    again._lock.close()
    reordered, said, _ = _keeper(cfg, clock, schedule=[EVENING, MORNING])
    assert await reordered.tick() is None and said == []
    reordered._lock.close()


async def test_a_changed_time_arms_that_entry_afresh_and_leaves_the_other_record(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 0))
    write_records(cfg, "orchestrator", [
        Record(record_key("0 7 * * *", "UTC"), _utc(2026, 12, 1, 8, 0), _utc(2026, 12, 3, 7, 0), _utc(2026, 12, 3, 7, 0, 2)),
        Record(record_key("0 17 * * *", "UTC"), _utc(2026, 12, 1, 8, 0), _utc(2026, 12, 2, 17, 0), _utc(2026, 12, 2, 17, 0, 2))])
    moved = ScheduleConfig(cron="30 17 * * *", timezone="UTC", task=EVENING.task)
    keeper, said, _ = _keeper(cfg, clock, schedule=[MORNING, moved])
    assert await keeper.tick() is None
    assert said == ["schedule armed, next 2026-12-03 17:30 UTC: Wrap up the day's mail."]
    table = read_records(cfg, "orchestrator")
    assert table[record_key("0 7 * * *", "UTC")].last_due == _utc(2026, 12, 3, 7, 0)
    assert table[record_key("30 17 * * *", "UTC")].armed_at == _utc(2026, 12, 3, 8, 0)
    assert record_key("0 17 * * *", "UTC") not in table
    keeper._lock.close()


async def test_a_write_for_one_entry_keeps_the_record_of_an_entry_that_waits(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 0))
    waiting = Record(record_key("0 17 * * *", "UTC"), _utc(2026, 12, 1, 8, 0), _utc(2026, 12, 2, 17, 0), _utc(2026, 12, 2, 17, 0, 2))
    write_records(cfg, "orchestrator", [Record(record_key("0 7 * * *", "UTC"), _utc(2026, 12, 1, 8, 0), None, None), waiting])
    keeper, said, _ = _keeper(cfg, clock, schedule=[MORNING, EVENING], approved=[MORNING])
    due = await keeper.tick()
    assert due == _utc(2026, 12, 3, 7, 0) and (await keeper.fire(due)).task == MORNING.task
    assert read_records(cfg, "orchestrator")[waiting.key] == waiting
    keeper._lock.close()


async def test_only_the_approved_entry_runs_and_the_owner_is_told_of_the_other_once(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 6, 0))
    keeper, said, _ = _keeper(cfg, clock, schedule=[MORNING, EVENING], approved=[MORNING])
    assert await keeper.tick() is None
    assert [line for line in said if not line.startswith("schedule armed")] == [UNAPPROVED_LINE.format(cron="0 17 * * *", zone="UTC")]
    clock.t = _utc(2026, 12, 3, 18, 0)
    assert await keeper.tick() == _utc(2026, 12, 3, 7, 0)
    assert (await keeper.fire(_utc(2026, 12, 3, 7, 0))).task == MORNING.task
    assert await keeper.tick() is None
    assert len(said) == 2
    keeper._lock.close()


async def test_a_session_keeping_no_entry_takes_the_lock_once_one_is_approved(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    keeper, said, _ = _keeper(cfg, Clock(_utc(2026, 12, 3, 6, 0)), schedule=[MORNING, EVENING], approved=False)
    assert [await keeper.tick(), await keeper.tick()] == [None, None]
    assert keeper._lock is None and not keeper._slots
    assert said == [UNAPPROVED_LINE.format(cron=c, zone="UTC") for c in ("0 7 * * *", "0 17 * * *")]
    try_lock(cfg / "schedule" / "orchestrator.lock").close()
    write_approvals(cfg, "orchestrator", [approval_digest(EVENING)])
    assert await keeper.tick() is None and len(keeper._slots) == 1 and keeper._lock is not None
    keeper._lock.close()


async def test_an_entry_at_the_time_of_an_earlier_one_is_skipped_and_the_owner_hears_only_when_it_had_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _cfg(tmp_path)
    clash = ScheduleConfig(cron="0 7 * * *", timezone="UTC", task="Another.")
    keeper, said, _ = _keeper(cfg, Clock(_utc(2026, 12, 3, 6, 0)), schedule=[MORNING, clash], approved=[MORNING])
    assert await keeper.tick() is None and len(keeper._slots) == 1
    assert [line for line in said if "skipped" in line] == []
    assert _warnings(caplog) == [SKIPPED_LINE.format(cron="0 7 * * *", zone="UTC")]
    keeper._lock.close()
    (tmp_path / "again").mkdir()
    other = _cfg(tmp_path / "again")
    keeper, said, _ = _keeper(other, Clock(_utc(2026, 12, 3, 6, 0)), schedule=[MORNING, clash], approved=[MORNING, clash])
    assert await keeper.tick() is None
    assert [line for line in said if "skipped" in line] == [SKIPPED_LINE.format(cron="0 7 * * *", zone="UTC")]
    keeper._lock.close()


async def test_a_copy_of_an_approved_entry_is_skipped_in_the_journal_and_the_owner_is_not_told(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    keeper, said, _ = _keeper(_cfg(tmp_path), Clock(_utc(2026, 12, 3, 6, 0)), schedule=[MORNING, MORNING], approved=[MORNING])
    assert await keeper.tick() is None and len(keeper._slots) == 1
    assert [line for line in said if "skipped" in line] == []
    assert _warnings(caplog) == [SKIPPED_LINE.format(cron="0 7 * * *", zone="UTC")]
    keeper._lock.close()


async def test_two_identical_unapproved_entries_tell_the_owner_once_and_the_journal_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    keeper, said, _ = _keeper(_cfg(tmp_path), Clock(_utc(2026, 12, 3, 6, 0)), schedule=[MORNING, MORNING], approved=False)
    assert [await keeper.tick(), await keeper.tick()] == [None, None]
    assert said == [UNAPPROVED_LINE.format(cron="0 7 * * *", zone="UTC")]
    assert _warnings(caplog) == [SKIPPED_LINE.format(cron="0 7 * * *", zone="UTC")]


async def test_entries_due_together_run_in_the_order_written_and_a_missed_older_one_goes_first(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 7, 6, 0))
    noon = ScheduleConfig(cron="0 12 * * *", timezone="UTC", task="Noon.")
    weekly = ScheduleConfig(cron="0 7 * * 1", timezone="UTC", task="Monday.")
    daily = ScheduleConfig(cron="0 7 * * *", timezone="UTC", task="Daily.")
    keeper, _, _ = _keeper(cfg, clock, schedule=[noon, weekly, daily])
    assert await keeper.tick() is None
    clock.t = _utc(2026, 12, 7, 12, 30)
    got = []
    for _ in range(3):
        due = await keeper.tick()
        got.append((due, (await keeper.fire(due)).task))
    assert got == [(_utc(2026, 12, 7, 7, 0), "Monday."), (_utc(2026, 12, 7, 7, 0), "Daily."), (_utc(2026, 12, 7, 12, 0), "Noon.")]
    assert await keeper.tick() is None
    keeper._lock.close()


async def test_a_failing_probe_holds_every_entry_and_a_due_nobody_has_writes_nothing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 6, 0))
    keeper, _, probe = _keeper(cfg, clock, schedule=[MORNING, EVENING])
    assert await keeper.tick() is None
    clock.t = _utc(2026, 12, 3, 18, 0)
    due = await keeper.tick()
    before = (cfg / "schedule" / "orchestrator.json").read_bytes()
    probe.up = False
    assert await keeper.fire(due) is None and await keeper.tick() == due
    probe.up = True
    assert await keeper.fire(_utc(2026, 12, 3, 9, 0)) is None
    assert (cfg / "schedule" / "orchestrator.json").read_bytes() == before
    keeper._lock.close()


async def test_the_owner_line_shows_a_cron_without_its_control_character(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    odd = ScheduleConfig(cron="*/5\r0 7 * *", timezone="UTC", task=TASK)
    keeper, said, _ = _keeper(cfg, Clock(_utc(2026, 12, 3, 6, 0)), schedule=[MORNING, odd], approved=[MORNING])
    assert await keeper.tick() is None
    assert UNAPPROVED_LINE.format(cron="*/5\\x0d0 7 * *", zone="UTC") in said and not any("\r" in line for line in said)
    keeper._lock.close()


@pytest.mark.parametrize("shape", ["mapping", "one-item list"])
async def test_an_approval_file_of_the_earlier_release_approves_the_entry_in_either_shape(tmp_path: Path, shape: str) -> None:
    import yaml

    from localharness.config.loader import ConfigLoader

    _z("Europe/Berlin")
    cfg = _cfg(tmp_path)
    block = {"cron": "0 7 * * *", "timezone": "Europe/Berlin", "task": "Give the morning brief."}
    (cfg / "agents").mkdir()
    (cfg / "agents" / "orchestrator.yaml").write_text(yaml.safe_dump(
        {"name": "orchestrator", "role": "keeps a diary", "schedule": block if shape == "mapping" else [block]}), encoding="utf-8")
    _plant(cfg, "orchestrator.approved", GOLDEN_APPROVED.encode())
    said = []

    async def tell(line: str) -> None:
        said.append(line)

    async def up() -> bool:
        return True

    keeper = keeper_for(cfg, ConfigLoader(config_dir=cfg, local_config_dir=None).load_agent("orchestrator"), say=tell, reachable=up)
    keeper._now, keeper._sleep = lambda: _utc(2026, 12, 20, 6, 30), Clock(_utc(2026, 12, 20, 6, 30)).sleep
    assert await keeper.tick() is None
    assert CHANGED_LINE not in said and keeper._slots and keeper._lock is not None
    keeper._lock.close()


QUIET_ENTRY = ScheduleConfig(cron=CRON, task=TASK, timezone="UTC", quiet="nothing")


def test_the_digest_of_an_entry_without_quiet_is_the_one_an_earlier_release_approved() -> None:
    assert approval_digest(ScheduleConfig(cron=CRON, task=TASK)) == "073798b2c688e9d22aa80b6026f54d43d2fcac79f947414af039108b6aabc7ea"


def test_quiet_is_part_of_what_the_owner_approves() -> None:
    bare = ScheduleConfig(cron=CRON, task=TASK, timezone="UTC")
    digests = {approval_digest(bare), approval_digest(QUIET_ENTRY), approval_digest(QUIET_ENTRY.model_copy(update={"quiet": "none"}))}
    assert len(digests) == 3 and approval_digest(bare) == entries([bare])[0].digest


def test_the_sentence_is_added_only_for_a_quiet_entry_on_a_channel_that_keeps_it() -> None:
    sentence = "If there is nothing the owner needs to be told, reply with exactly: nothing and nothing else."
    assert schedule.turn_text(QUIET_ENTRY, True) == f"{TASK}\n\n{sentence}" and schedule.QUIET_SENTENCE.format(quiet="nothing") == sentence
    assert schedule.turn_text(QUIET_ENTRY, False) == TASK
    assert schedule.turn_text(ScheduleConfig(cron=CRON, task=TASK), True) == TASK


def test_a_record_of_four_keys_loads_and_the_outcome_round_trips(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _plant(cfg, "orchestrator.json", _good())
    assert _only(cfg).quiet is None
    for outcome in (True, False, None):
        write_records(cfg, "orchestrator", [Record(KEY, NOW, None, None, outcome)])
        assert _only(cfg).quiet is outcome
    _plant(cfg, "orchestrator.json", _good(quiet="yes"))
    assert _only(cfg).quiet is None
    _plant(cfg, "orchestrator.json", _good(quiet=1))
    assert _only(cfg).quiet is None


async def test_fire_hands_back_the_schedule_and_clears_the_outcome_and_finish_writes_it(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, _, _ = _keeper(cfg, clock, schedule=QUIET_ENTRY)
    assert await keeper.tick() is None
    write_records(cfg, "orchestrator", [Record(record_key(CRON, "UTC"), _utc(2026, 12, 3, 8, 30), _utc(2026, 12, 2, 9, 0), _utc(2026, 12, 2, 9, 0), True)])
    keeper._table = read_records(cfg, "orchestrator")
    keeper._slots = [s._replace(record=keeper._table[s.entry.key]) for s in keeper._slots]
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await keeper.tick()
    fired = await keeper.fire(due)
    assert fired == QUIET_ENTRY and fired.task == TASK and _only(cfg).quiet is None
    with caplog.at_level("INFO", logger="localharness.cli.schedule"):
        keeper.finish(due, fired, True)
    assert _only(cfg).quiet is True
    quiet_lines = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert quiet_lines == [("WARNING", "scheduled run stayed quiet: cron=0 9 * * * due=2026-12-03 09:00")]
    keeper._lock.close()


async def test_a_run_that_was_sent_is_recorded_and_logs_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    keeper, _, _ = _keeper(cfg, clock, schedule=QUIET_ENTRY)
    assert await keeper.tick() is None
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    due = await keeper.tick()
    fired = await keeper.fire(due)
    with caplog.at_level("INFO", logger="localharness.cli.schedule"):
        keeper.finish(due, fired, False)
    assert _only(cfg).quiet is False and caplog.records == []
    keeper._lock.close()


async def test_the_outcome_lands_on_the_entry_that_ran_when_two_share_a_cron(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path)
    clock = Clock(_utc(2026, 12, 3, 8, 30))
    plain = ScheduleConfig(cron=CRON, task=TASK, timezone="UTC")
    loud = ScheduleConfig(cron="0 9 * * 1-5", task="Look at the tracker.", timezone="UTC", quiet="nothing")
    keeper, _, _ = _keeper(cfg, clock, schedule=[plain, loud])
    assert await keeper.tick() is None
    clock.t = _utc(2026, 12, 3, 9, 0, 30)
    with caplog.at_level("INFO", logger="localharness.cli.schedule"):
        for expected in (plain, loud):
            due = await keeper.tick()
            fired = await keeper.fire(due)
            assert fired == expected
            if fired is loud:
                keeper.finish(due, fired, True)
    records = read_records(cfg, "orchestrator")
    assert [records[e.key].quiet for e in keeper._entries] == [None, True]
    assert [r.getMessage() for r in caplog.records] == ["scheduled run stayed quiet: cron=0 9 * * 1-5 due=2026-12-03 09:00"]
    keeper._lock.close()
