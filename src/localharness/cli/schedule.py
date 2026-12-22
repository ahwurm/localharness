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
from localharness.config.models import MAX_SCHEDULES, ScheduleConfig
from localharness.core.cron import next_due, resolve_zone, zone_shown
from localharness.core.filelock import LockHeld, try_lock
from localharness.core.private_files import atomic_write_text, open_private_dir, read_private_text
from localharness.core.sanitize import visible_text

log = logging.getLogger(__name__)

TICK_CAP_S = 60
PROBE_TIMEOUT_S = 5
ARMED_LINE = "schedule armed, next {time} {zone}: {task}"
CHANGED_LINE = ("this schedule has not been approved as it stands. "
                "Run at the machine: localharness start --channel discord --autostart on")
UNAPPROVED_LINE = ("the schedule '{cron}' in {zone} has not been approved as it stands. "
                   "Run at the machine: localharness start --channel discord --autostart on")
SKIPPED_LINE = ("schedule '{cron}' in {zone} runs at the same time as an entry above it and is skipped; "
                "change one time, or put both tasks in one")
HELD_LINE = "session {pid} keeps the schedule"
NEXT_LINE = "next: {time} {zone}"
SCHEDULE_LINE = "schedule: {cron} in {zone}"
LAST_FIRED_LINE = "last fired: {time} {zone}"
ENTRY_LINE = "schedule {k} of {n}: {cron} in {zone}"
SEVERAL_CHANGED_LINE = ("schedules marked not approved have not been approved as they stand. "
                        "Run at the machine: localharness start --channel discord --autostart on")
SKIPPED_ROW = "skipped: it runs at the same time as schedule {j}; change one time, or put both tasks in one"
NO_SESSION_LINE = "no background session is on, so nothing runs this schedule"
STILL_FIRES_LINE = "the running session still fires what was approved when it started."
BAD_NAME_LINE = "the agent's name is not a plain file name; its schedule is not kept"
LATE_AFTER = timedelta(minutes=5)
QUIET_SENTENCE = "If there is nothing the owner needs to be told, reply with exactly: {quiet} and nothing else."
QUIET_LOG = "scheduled run stayed quiet: cron={cron} due={due}"
QUIET_RUN_LINE = "last run: stayed quiet"
SENT_RUN_LINE = "last run: was sent to you"
LATE_LINE = "Scheduled for {due}, ran {now} ({zone})."
DOWN_LINE = "The model server is not answering, so your scheduled run is waiting. It starts when the server is back."
DOWN_LOG = "the model server did not answer; the scheduled run waits and is offered again in a minute"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_RECORDS = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)
_RECORD_CAP = 1024 * MAX_SCHEDULES
_APPROVALS = re.compile(r"[0-9a-f]{64}(\n[0-9a-f]{64})*")
_APPROVAL_CAP = 65 * MAX_SCHEDULES


class Record(NamedTuple):
    key: str
    armed_at: datetime
    last_due: datetime | None
    fired_at: datetime | None
    quiet: bool | None = None


class Entry(NamedTuple):
    k: int
    schedule: Any
    digest: str
    zone: tzinfo
    zone_name: str
    key: str
    cron_shown: str
    skipped_by: int | None

    @property
    def where(self) -> str:
        return zone_shown(self.zone, self.zone_name)


class Slot(NamedTuple):
    entry: Entry
    record: Record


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
    base = _sha("\0".join((schedule.cron, schedule.timezone or "local", schedule.task)))
    return base if schedule.quiet is None else _sha(f"{base}\0{schedule.quiet}")


def turn_text(schedule: Any, keeps_quiet: bool) -> str:
    """The task, and for a quiet entry on a channel that keeps a run quiet the sentence that names the word."""
    if keeps_quiet and schedule.quiet is not None:
        return f"{schedule.task}\n\n{QUIET_SENTENCE.format(quiet=schedule.quiet)}"
    return schedule.task


def record_key(cron: str, zone_name: str) -> str:
    return _sha(f"{cron}\0{zone_name}")


def entries(schedules: Any) -> list[Entry]:
    """The entries of a schedule, numbered from 1; one at the time of an earlier entry has `skipped_by` set."""
    out: list[Entry] = []
    first: dict[str, int] = {}
    for schedule in schedules or ():
        if not (schedule.cron and schedule.task):
            continue
        zone, name = resolve_zone(schedule.timezone)
        key = record_key(schedule.cron, name)
        k = len(out) + 1
        out.append(Entry(k, schedule, approval_digest(schedule), zone, name, key, visible_text(schedule.cron), first.get(key)))
        first.setdefault(key, k)
    return out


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


def _parse_record(d: Any) -> Record | None:
    try:
        if not isinstance(d, dict) or not isinstance(d["key"], str) or not _DIGEST.fullmatch(d["key"]):
            return None
        quiet = d.get("quiet")
        return Record(d["key"], _instant(d["armed_at"]), _optional(d["last_due"]), _optional(d["fired_at"]),
                      quiet if isinstance(quiet, bool) else None)
    except (ValueError, TypeError, KeyError, RecursionError):
        return None


def read_records(config_dir: Path, agent: str) -> dict[str, Record]:
    text = _read(config_dir, _file(agent, ".json"), _RECORD_CAP, _RECORDS)
    if text is None:
        return {}
    try:
        d = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return {r.key: r for r in map(_parse_record, d if isinstance(d, list) else [d]) if r is not None}


def write_records(config_dir: Path, agent: str, records: list[Record]) -> None:
    name = _file(agent, ".json")
    shown = [{"key": r.key, "armed_at": _iso(r.armed_at), "last_due": _iso(r.last_due), "fired_at": _iso(r.fired_at),
              **({} if r.quiet is None else {"quiet": r.quiet})}
             for r in records]
    _write(config_dir, name, json.dumps(shown[0] if len(shown) == 1 else shown))


def _clamped(record: Record, now: datetime) -> Record:
    return Record(record.key, *(None if t is None else min(t, now) for t in record[1:4]), record.quiet)


def load_record(records: dict[str, Record], key: str, now: datetime) -> tuple[Record, bool]:
    """The record for `key`, with any time later than `now` reset to it; a fresh one armed at `now` and True when none is kept."""
    now = now.astimezone(UTC)
    record = records.get(key)
    return (Record(key, now, None, None), True) if record is None else (_clamped(record, now), False)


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
        found = entries(ConfigLoader(config_dir=config_dir, local_config_dir=None).load_agent(agent).schedule)
    except Exception:  # noqa: BLE001
        return []
    if not found or not plain_name(agent):
        return []
    one = len(found) == 1
    header = {e.k: (SCHEDULE_LINE if one else ENTRY_LINE).format(k=e.k, n=len(found), cron=e.cron_shown, zone=e.where) for e in found}
    if not unit:
        return [*header.values(), NO_SESSION_LINE]
    approved, records = read_approvals(config_dir, agent), read_records(config_dir, agent)
    waiting = [e.k for e in found if e.skipped_by is None and e.digest not in approved]
    out: list[str] = []
    for e in found:
        if e.skipped_by is not None:
            out += [header[e.k], SKIPPED_ROW.format(j=e.skipped_by)]
        elif e.k in waiting:
            out.append(header[e.k] if one else f"{header[e.k]}, not approved")
            if e.k == waiting[-1]:
                out += [CHANGED_LINE if one else SEVERAL_CHANGED_LINE, *([STILL_FIRES_LINE] if running else [])]
        else:
            record = records.get(e.key)
            fired = None if record is None or record.fired_at is None else LAST_FIRED_LINE.format(**shown_time(record.fired_at, e.zone, e.zone_name))
            ran = None if e.schedule.quiet is None or record is None or record.quiet is None else (
                QUIET_RUN_LINE if record.quiet else SENT_RUN_LINE)
            out += [line for line in (f"{header[e.k]}, approved", next_line(e.schedule, now or datetime.now(UTC)), fired, ran) if line]
    return out


def late_line(due: datetime, now: datetime) -> str | None:
    """What the owner is told first when a run starts more than `LATE_AFTER` after its due time."""
    if now - due <= LATE_AFTER:
        return None
    return LATE_LINE.format(due=due.strftime("%Y-%m-%d %H:%M"), zone=due.tzinfo,
                            now=now.astimezone(due.tzinfo).strftime("%Y-%m-%d %H:%M"))


class Keeper:
    def __init__(
        self, config_dir: Path, agent: str, schedules: Any, *,
        say: Callable[[str], Awaitable[None]], reachable: Callable[[], Awaitable[bool]],
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._dir, self._agent, self._entries = config_dir, agent, entries(schedules)
        self._say, self._reachable, self._now, self._sleep = say, reachable, now, sleep
        self._lock: Any = None
        self._slots: list[Slot] = []
        self._table: dict[str, Record] = {}
        self._down = False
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

    async def _not_kept(self, entry: Entry, approved: bool) -> None:
        mark = f"told {entry.k} {entry.digest}"
        if mark in self._logged:
            return
        fields = {"cron": entry.cron_shown, "zone": entry.where}
        if entry.skipped_by is not None:
            copy = any(e.digest == entry.digest for e in self._entries[: entry.k - 1])
            line, owner = SKIPPED_LINE.format(**fields), approved and not copy
        else:
            line, owner = CHANGED_LINE if len(self._entries) == 1 else UNAPPROVED_LINE.format(**fields), True
        if owner:
            self._logged.add(mark)
            await self._tell(line)
        else:
            self._log_once(mark, line)

    def _save(self, slots: list[Slot]) -> dict[str, Record]:
        table = {**self._table, **{s.entry.key: s.record for s in slots}}
        keys = dict.fromkeys(e.key for e in self._entries)
        table = {k: table[k] for k in keys if k in table}
        write_records(self._dir, self._agent, list(table.values()))
        return table

    async def _take(self) -> None:
        path = self._dir / "schedule" / f"{self._agent}.lock"
        try:
            self._lock = try_lock(path)
        except LockHeld as held:
            return self._log_once("held", HELD_LINE.format(pid=held.pid))
        except OSError as exc:
            return self._log_once("lock", f"cannot lock {path}: {exc.strerror or exc}; this session keeps no schedule")
        approved = read_approvals(self._dir, self._agent)
        kept = [e for e in self._entries if e.digest in approved and e.skipped_by is None]
        for entry in self._entries:
            if entry not in kept:
                await self._not_kept(entry, entry.digest in approved)
        if not kept:
            return self._release()
        table = read_records(self._dir, self._agent)
        now = self._now()
        loaded = [(e, *load_record(table, e.key, now)) for e in kept]
        slots = [Slot(e, record) for e, record, _ in loaded]
        self._table = table
        if any(first for *_, first in loaded):
            try:
                self._table = self._save(slots)
            except Exception as exc:
                self._table = {}
                self._release()
                return self._log_once("record", f"the schedule record could not be written: {exc}; this session keeps no schedule")
        self._slots = slots
        for entry, record, first in loaded:
            if first and (due := next_due(record.armed_at, entry.schedule.cron, entry.zone)) is not None:
                await self._tell(ARMED_LINE.format(
                    **shown_time(due, entry.zone, entry.zone_name), task=entry.schedule.task.splitlines()[0]))

    @staticmethod
    def _base(record: Record) -> datetime:
        return max(record.armed_at, record.last_due or record.armed_at)

    def _held_back(self) -> bool:
        return self._retry_at is not None and self._now() < self._retry_at

    def _clamp(self) -> datetime:
        now = self._now().astimezone(UTC)
        self._slots = [s._replace(record=_clamped(s.record, now)) for s in self._slots]
        return now

    def _pending(self) -> list[tuple[datetime, Slot]]:
        """The kept entries with a due not yet recorded, each with its latest due: the oldest first, then the file's order."""
        now = self._clamp()
        found = [(due, s) for s in self._slots
                 if (due := latest_due(self._base(s.record), now, s.entry.schedule.cron, s.entry.zone)) is not None]
        return sorted(found, key=lambda p: (p[0], p[1].entry.k))

    def _due(self) -> datetime | None:
        if not self._slots or self._held_back():
            return None
        pending = self._pending()
        return pending[0][0].astimezone(pending[0][1].entry.zone) if pending else None

    def _wait(self) -> float:
        if not self._slots:
            return TICK_CAP_S
        now = self._now()
        self._clamp()
        if self._held_back():
            ahead = self._retry_at
        else:
            ahead = min((a for s in self._slots
                         if (a := next_due(max(self._base(s.record), now), s.entry.schedule.cron, s.entry.zone)) is not None),
                        default=None)
        return TICK_CAP_S if ahead is None else max(0.0, min(TICK_CAP_S, (ahead - now).total_seconds()))

    async def tick(self) -> datetime | None:
        try:
            if self._lock is None:
                await self._take()
            due = self._due()
            if due is None:
                await self._sleep(self._wait())
                due = self._due()
            return due
        except Exception:
            log.exception("the schedule keeper's tick failed")
            await self._sleep(TICK_CAP_S)
            return None

    async def fire(self, due: datetime) -> ScheduleConfig | None:
        if not self._slots:
            return None
        try:
            if not await self._reachable():
                self._retry_at = self._now() + timedelta(seconds=TICK_CAP_S)
                if not self._down:
                    self._down = True
                    log.warning(DOWN_LOG)
                    await self._tell(DOWN_LINE)
                return None
            self._down = False
            slot = next((s for d, s in self._pending() if d == due), None)
            if slot is None:
                return None
            fired = slot._replace(record=slot.record._replace(last_due=due.astimezone(UTC), fired_at=self._now().astimezone(UTC), quiet=None))
            self._table = self._save([fired])
            self._slots = [fired if s.entry.k == slot.entry.k else s for s in self._slots]
            return slot.entry.schedule
        except Exception:
            log.exception("the scheduled run was not started")
            self._retry_at = self._now() + timedelta(seconds=TICK_CAP_S)
            return None

    def finish(self, due: datetime, schedule: Any, quiet: bool) -> None:
        """Record whether the run of `schedule` fired for `due` stayed quiet, and log it when it did."""
        try:
            slot = next((s for s in self._slots if s.entry.schedule is schedule), None)
            if slot is None:
                return
            done = slot._replace(record=slot.record._replace(quiet=quiet))
            self._table = self._save([done])
            self._slots = [done if s.entry.k == slot.entry.k else s for s in self._slots]
            if quiet:
                log.warning(QUIET_LOG.format(cron=slot.entry.cron_shown, due=due.strftime("%Y-%m-%d %H:%M")))
        except Exception:
            log.exception("the outcome of the scheduled run was not recorded")


def keeper_for(
    config_dir: Path, agent_config: Any, *, say: Callable[[str], Awaitable[None]], reachable: Callable[[], Awaitable[bool]],
) -> Keeper | None:
    """A keeper for an agent whose schedule has an entry with both a cron and a task."""
    if not entries(agent_config.schedule):
        return None
    if not plain_name(agent_config.name):
        log.warning(BAD_NAME_LINE)
        return None
    return Keeper(config_dir, agent_config.name, agent_config.schedule, say=say, reachable=reachable)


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
