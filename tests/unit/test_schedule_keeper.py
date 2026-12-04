"""An agent's schedule: its record, its approval and its due times."""
from __future__ import annotations

import inspect
import os
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from localharness.cli.schedule import (
    Record,
    approval_digest,
    latest_due,
    read_approval,
    read_record,
    record_key,
    write_approval,
    write_record,
)
from localharness.config.models import ScheduleConfig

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


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_approval_round_trips_and_covers_cron_zone_and_task(tmp_path: Path) -> None:
    _z("Europe/Berlin")
    cfg = _cfg(tmp_path)
    s = ScheduleConfig(cron=CRON, task=TASK)
    write_approval(cfg, "orchestrator", approval_digest(s))
    assert read_approval(cfg, "orchestrator") == approval_digest(s)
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
        write_record(cfg, "orchestrator", record)
        assert read_record(cfg, "orchestrator") == record
    assert _mode(cfg / "schedule" / "orchestrator.json") == 0o600
    assert os.listdir(cfg / "schedule") == ["orchestrator.json"]


def test_several_missed_times_fire_once() -> None:
    berlin = _z("Europe/Berlin")
    base = _utc(2026, 12, 1, 0, 0)
    assert latest_due(base, _utc(2026, 12, 3, 10, 0), CRON, berlin) == _utc(2026, 12, 3, 8, 0)
    assert latest_due(base, _utc(2026, 12, 3, 7, 59), CRON, berlin) == _utc(2026, 12, 2, 8, 0)
    assert latest_due(_utc(2026, 12, 2, 8, 0), _utc(2026, 12, 3, 7, 59), CRON, berlin) is None
    assert latest_due(base, base + timedelta(hours=1), CRON, berlin) is None
