"""An agent's schedule: its approval, its record and the due times that fire it."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, NamedTuple

from localharness.config.loader import ConfigLoader
from localharness.config.models import MAX_SCHEDULES
from localharness.core.cron import next_due, resolve_zone, zone_shown
from localharness.core.filelock import LockHeld, try_lock
from localharness.core.private_files import atomic_write_text, open_private_dir, read_private_text

log = logging.getLogger(__name__)

TICK_CAP_S = 60
PROBE_TIMEOUT_S = 5
ARMED_LINE = "schedule armed, next {time} {zone}: {task}"
CHANGED_LINE = ("this schedule has not been approved as it stands. "
                "Run at the machine: localharness start --channel discord --autostart on")
HELD_LINE = "session {pid} keeps the schedule"
NEXT_LINE = "next: {time} {zone}"
SCHEDULE_LINE = "schedule: {cron} in {zone}"
SCHEDULE_APPROVED_LINE = SCHEDULE_LINE + ", approved"
LAST_FIRED_LINE = "last fired: {time} {zone}"
NO_SESSION_LINE = "no background session is on, so nothing runs this schedule"
STILL_FIRES_LINE = "the running session still fires what was approved when it started."
BAD_NAME_LINE = "the agent's name is not a plain file name; its schedule is not kept"
LATE_AFTER = timedelta(minutes=5)
LATE_LINE = "Scheduled for {due}, ran {now} ({zone})."
DOWN_LOG = "the model server did not answer; the scheduled run waits and is offered again in a minute"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_RECORD_CAP = 1024
_APPROVALS = re.compile(r"[0-9a-f]{64}(\n[0-9a-f]{64})*")
_APPROVAL_CAP = 65 * MAX_SCHEDULES


class Record(NamedTuple):
    key: str
    armed_at: datetime
    last_due: datetime | None
    fired_at: datetime | None


def shown_time(t: datetime, zone: tzinfo, name: str) -> dict[str, str]:
    return {"time": t.astimezone(zone).strftime("%Y-%m-%d %H:%M"), "zone": zone_shown(zone, name)}


def next_line(schedule: Any, now: datetime) -> str | None:
    zone = resolve_zone(schedule.timezone)
    due = next_due(now, schedule.cron, zone[0])
    return None if due is None else NEXT_LINE.format(**shown_time(due, *zone))


def plain_name(agent: str) -> bool:
    return agent not in ("", ".", "..") and "\0" not in agent and Path(agent).name == agent


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def approval_digest(schedule: Any) -> str:
    return _sha("\0".join((schedule.cron, schedule.timezone or "local", schedule.task)))


def record_key(cron: str, zone_name: str) -> str:
    return _sha(f"{cron}\0{zone_name}")


def _file(agent: str, suffix: str) -> str:
    if not plain_name(agent):
        raise ValueError(f"{agent!r} is not a plain file name")
    return agent + suffix


def _read(config_dir: Path, name: str, cap: int, pattern: re.Pattern[str]) -> str | None:
    try:
        fd = open_private_dir(config_dir / "schedule", create=False)
    except OSError:
        return None
    try:
        return read_private_text(name, dir_fd=fd, cap=cap, pattern=pattern)
    finally:
        os.close(fd)


def _write(config_dir: Path, name: str, text: str) -> None:
    fd = open_private_dir(config_dir / "schedule")
    try:
        atomic_write_text(name, text, dir_fd=fd)
    finally:
        os.close(fd)


def _instant(value: Any) -> datetime:
    t = datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError("an instant carries a zone")
    return t.astimezone(UTC)


def _optional(value: Any) -> datetime | None:
    return None if value is None else _instant(value)


def _iso(t: datetime | None) -> str | None:
    return None if t is None else t.astimezone(UTC).isoformat()


def read_record(config_dir: Path, agent: str) -> Record | None:
    text = _read(config_dir, _file(agent, ".json"), _RECORD_CAP, _OBJECT)
    if text is None:
        return None
    try:
        d = json.loads(text)
        if not isinstance(d, dict) or not isinstance(d["key"], str) or not _DIGEST.fullmatch(d["key"]):
            return None
        return Record(d["key"], _instant(d["armed_at"]), _optional(d["last_due"]), _optional(d["fired_at"]))
    except (ValueError, TypeError, KeyError, RecursionError):
        return None


def write_record(config_dir: Path, agent: str, record: Record) -> None:
    name = _file(agent, ".json")
    _write(config_dir, name, json.dumps({
        "key": record.key, "armed_at": _iso(record.armed_at),
        "last_due": _iso(record.last_due), "fired_at": _iso(record.fired_at),
    }))


def _clamped(record: Record, now: datetime) -> Record:
    return Record(record.key, *(None if t is None else min(t, now) for t in record[1:]))


def load_record(config_dir: Path, agent: str, key: str, now: datetime) -> tuple[Record, bool]:
    """The record for `key`, with any time later than `now` reset to it; a fresh one armed at `now` and True when none is kept."""
    now = now.astimezone(UTC)
    record = read_record(config_dir, agent)
    if record is None or record.key != key:
        return Record(key, now, None, None), True
    return _clamped(record, now), False


def read_approvals(config_dir: Path, agent: str) -> set[str]:
    text = _read(config_dir, _file(agent, ".approved"), _APPROVAL_CAP, _APPROVALS)
    return set() if text is None else set(text.split("\n"))


def write_approvals(config_dir: Path, agent: str, digests: list[str]) -> None:
    _write(config_dir, _file(agent, ".approved"), "\n".join(digests))


def latest_due(base: datetime, now: datetime, cron: str, zone: tzinfo) -> datetime | None:
    """The latest due time in (base, now], in UTC, or None."""
    base, now = base.astimezone(UTC), now.astimezone(UTC)
    due = next_due(base, cron, zone)
    if due is None or due > now:
        return None
    lo, hi = base, now
    # Due times are at least a minute apart, so a window of one minute holds at most one: `due` is then the latest.
    while hi - lo > timedelta(minutes=1):
        mid = lo + (hi - lo) / 2
        after = next_due(mid, cron, zone)
        if after is not None and after <= now:
            lo, due = mid, after
        else:
            hi = mid
    return due


def schedule_lines(config_dir: Path, agent: str, *, unit: bool, running: bool, now: datetime | None = None) -> list[str]:
    """What `status` says of the agent's schedule; nothing is written and a schedule that does not load says nothing."""
    try:
        plan = (ConfigLoader(config_dir=config_dir, local_config_dir=None).load_agent(agent).schedule or [None])[0]
    except Exception:  # noqa: BLE001
        return []
    if plan is None or not (plan.cron and plan.task) or not plain_name(agent):
        return []
    zone, name = resolve_zone(plan.timezone)
    fields = {"cron": plan.cron, "zone": zone_shown(zone, name)}
    if not unit:
        return [SCHEDULE_LINE.format(**fields), NO_SESSION_LINE]
    if approval_digest(plan) not in read_approvals(config_dir, agent):
        return [SCHEDULE_LINE.format(**fields), CHANGED_LINE, *([STILL_FIRES_LINE] if running else [])]
    record = read_record(config_dir, agent)
    fired = None if record is None or record.fired_at is None else LAST_FIRED_LINE.format(**shown_time(record.fired_at, zone, name))
    return [line for line in (SCHEDULE_APPROVED_LINE.format(**fields), next_line(plan, now or datetime.now(UTC)), fired) if line]


def late_line(due: datetime, now: datetime) -> str | None:
    """What the owner is told first when a run starts more than `LATE_AFTER` after its due time."""
    if now - due <= LATE_AFTER:
        return None
    return LATE_LINE.format(due=due.strftime("%Y-%m-%d %H:%M"), zone=due.tzinfo,
                            now=now.astimezone(due.tzinfo).strftime("%Y-%m-%d %H:%M"))


class Keeper:
    def __init__(
        self, config_dir: Path, agent: str, schedule: Any, zone: tuple[tzinfo, str], *,
        say: Callable[[str], Awaitable[None]], reachable: Callable[[], Awaitable[bool]],
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._dir, self._agent, self._schedule = config_dir, agent, schedule
        self._zone, self._zone_name = zone
        self._say, self._reachable, self._now, self._sleep = say, reachable, now, sleep
        self._lock: Any = None
        self._kept = False
        self._down = False
        self._record: Record | None = None
        self._retry_at: datetime | None = None
        self._logged: set[str] = set()

    def _log_once(self, key: str, line: str) -> None:
        if key not in self._logged:
            self._logged.add(key)
            log.warning(line)

    async def _tell(self, line: str) -> None:
        try:
            await self._say(line)
        except Exception:
            log.exception("the schedule keeper could not tell the owner")

    def _release(self) -> None:
        self._lock.close()
        self._lock = None

    async def _take(self) -> None:
        path = self._dir / "schedule" / f"{self._agent}.lock"
        try:
            self._lock = try_lock(path)
        except LockHeld as held:
            return self._log_once("held", HELD_LINE.format(pid=held.pid))
        except OSError as exc:
            return self._log_once("lock", f"cannot lock {path}: {exc.strerror or exc}; this session keeps no schedule")
        if approval_digest(self._schedule) not in read_approvals(self._dir, self._agent):
            self._release()
            if "changed" not in self._logged:
                self._logged.add("changed")
                await self._tell(CHANGED_LINE)
            return
        record, first = load_record(self._dir, self._agent, record_key(self._schedule.cron, self._zone_name), self._now())
        if first:
            try:
                write_record(self._dir, self._agent, record)
            except Exception as exc:
                self._release()
                return self._log_once("record", f"the schedule record could not be written: {exc}; this session keeps no schedule")
        self._record, self._kept = record, True
        if first:
            due = next_due(record.armed_at, self._schedule.cron, self._zone)
            if due is not None:
                await self._tell(ARMED_LINE.format(
                    **shown_time(due, self._zone, self._zone_name), task=self._schedule.task.splitlines()[0]))

    def _base(self) -> datetime:
        return max(self._record.armed_at, self._record.last_due or self._record.armed_at)

    def _held_back(self) -> bool:
        return self._retry_at is not None and self._now() < self._retry_at

    def _due(self) -> datetime | None:
        if not self._kept or self._held_back():
            return None
        self._record = _clamped(self._record, self._now().astimezone(UTC))
        return latest_due(self._base(), self._now(), self._schedule.cron, self._zone)

    def _wait(self) -> float:
        if not self._kept:
            return TICK_CAP_S
        now = self._now()
        self._record = _clamped(self._record, now.astimezone(UTC))
        if self._held_back():
            ahead = self._retry_at
        else:
            ahead = next_due(max(self._base(), now), self._schedule.cron, self._zone)
        return TICK_CAP_S if ahead is None else max(0.0, min(TICK_CAP_S, (ahead - now).total_seconds()))

    async def tick(self) -> datetime | None:
        try:
            if self._lock is None:
                await self._take()
            due = self._due()
            if due is None:
                await self._sleep(self._wait())
                due = self._due()
            return None if due is None else due.astimezone(self._zone)
        except Exception:
            log.exception("the schedule keeper's tick failed")
            await self._sleep(TICK_CAP_S)
            return None

    async def fire(self, due: datetime) -> str | None:
        if not self._kept:
            return None
        try:
            if not await self._reachable():
                if not self._down:
                    self._down = True
                    log.warning(DOWN_LOG)
                self._retry_at = self._now() + timedelta(seconds=TICK_CAP_S)
                return None
            self._down = False
            record = self._record._replace(last_due=due.astimezone(UTC), fired_at=self._now().astimezone(UTC))
            write_record(self._dir, self._agent, record)
            self._record = record
            return self._schedule.task
        except Exception:
            log.exception("the scheduled run was not started")
            self._retry_at = self._now() + timedelta(seconds=TICK_CAP_S)
            return None


def keeper_for(
    config_dir: Path, agent_config: Any, *, say: Callable[[str], Awaitable[None]], reachable: Callable[[], Awaitable[bool]],
) -> Keeper | None:
    """A keeper for an agent whose schedule has both a cron and a task."""
    schedule = (agent_config.schedule or [None])[0]
    if schedule is None or not (schedule.cron and schedule.task):
        return None
    if not plain_name(agent_config.name):
        log.warning(BAD_NAME_LINE)
        return None
    return Keeper(config_dir, agent_config.name, schedule, resolve_zone(schedule.timezone), say=say, reachable=reachable)


def probe_for(config: Callable[[], Any]) -> Callable[[], Awaitable[bool]]:
    """Whether the model server answers, asked afresh each time with a client of its own."""
    async def reachable() -> bool:
        from localharness.provider import server

        try:
            cfg = config()
            await asyncio.wait_for(
                server.wait_ready(cfg.base_url.rstrip("/"), timeout_seconds=PROBE_TIMEOUT_S, poll_seconds=1.0,
                                  liveness=True, api_key=cfg.api_key),
                PROBE_TIMEOUT_S + 1)
            return True
        except Exception:
            return False
    return reachable
