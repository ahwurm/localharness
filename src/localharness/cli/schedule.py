"""An agent's schedule: its approval, its record and the due times that fire it."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, NamedTuple

from localharness.core.cron import next_due
from localharness.core.private_files import atomic_write_text, open_private_dir, read_private_text

_DIGEST = re.compile(r"[0-9a-f]{64}")
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_RECORD_CAP = 1024
_APPROVAL_CAP = 128


class Record(NamedTuple):
    key: str
    armed_at: datetime
    last_due: datetime | None
    fired_at: datetime | None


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


def load_record(config_dir: Path, agent: str, key: str, now: datetime) -> tuple[Record, bool]:
    """The record for `key`, with any time later than `now` reset to it; a fresh one armed at `now` and True when none is kept."""
    now = now.astimezone(UTC)
    record = read_record(config_dir, agent)
    if record is None or record.key != key:
        return Record(key, now, None, None), True
    return Record(key, *(None if t is None else min(t, now) for t in record[1:])), False


def read_approval(config_dir: Path, agent: str) -> str | None:
    return _read(config_dir, _file(agent, ".approved"), _APPROVAL_CAP, _DIGEST)


def write_approval(config_dir: Path, agent: str, digest: str) -> None:
    _write(config_dir, _file(agent, ".approved"), digest)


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
