"""An agent's schedule: its record, its approval and its due times."""
from __future__ import annotations

import inspect
import json
import os
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from localharness.cli import schedule
from localharness.cli.schedule import (
    Record,
    approval_digest,
    latest_due,
    load_record,
    plain_name,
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
    "over the cap": lambda cfg: _plant(cfg, "orchestrator.json", _good(pad="x" * 1900)),
    "a symlink": lambda cfg: _link(cfg, "orchestrator.json", _good()),
    "a directory": lambda cfg: _directory(cfg, "orchestrator.json"),
    "another cron's key": lambda cfg: _plant(cfg, "orchestrator.json", _good(key=record_key("0 10 * * *", "Europe/Berlin"))),
}


@pytest.mark.parametrize("plant", UNREADABLE_RECORDS.values(), ids=UNREADABLE_RECORDS)
def test_unreadable_record_rearms(tmp_path: Path, plant) -> None:
    cfg = _cfg(tmp_path)
    plant(cfg)
    assert load_record(cfg, "orchestrator", KEY, NOW) == (Record(KEY, NOW, None, None), True)
    elsewhere = tmp_path / "elsewhere"
    assert not elsewhere.exists() or elsewhere.read_bytes() == _good()


def test_future_dated_record_is_reset(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    hour, day = timedelta(hours=1), timedelta(days=1)
    past = (NOW - 3 * hour, NOW - day, NOW - 2 * day)

    def stamp(armed, last_due, fired):
        return _good(armed_at=armed.isoformat(), last_due=last_due.isoformat(), fired_at=fired.isoformat())

    _plant(cfg, "orchestrator.json", stamp(NOW + hour, NOW + day, NOW + 2 * day))
    assert load_record(cfg, "orchestrator", KEY, NOW) == (Record(KEY, NOW, NOW, NOW), False)
    _plant(cfg, "orchestrator.json", stamp(*past))
    assert load_record(cfg, "orchestrator", KEY, NOW) == (Record(KEY, *past), False)
    _plant(cfg, "orchestrator.json", stamp(*past[:2], NOW + 2 * day))
    assert load_record(cfg, "orchestrator", KEY, NOW) == (Record(KEY, past[0], past[1], NOW), False)


UNREADABLE_APPROVALS = {
    "no file": lambda cfg: None,
    "too short": lambda cfg: _plant(cfg, "orchestrator.approved", b"abc"),
    "upper case": lambda cfg: _plant(cfg, "orchestrator.approved", KEY.upper().encode()),
    "a symlink": lambda cfg: _link(cfg, "orchestrator.approved", KEY.encode()),
    "200 bytes": lambda cfg: _plant(cfg, "orchestrator.approved", b"a" * 200),
}


@pytest.mark.parametrize("plant", UNREADABLE_APPROVALS.values(), ids=UNREADABLE_APPROVALS)
def test_an_unreadable_approval_counts_as_none(tmp_path: Path, plant) -> None:
    cfg = _cfg(tmp_path)
    plant(cfg)
    assert read_approval(cfg, "orchestrator") is None


def test_reading_writes_nothing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    assert read_record(cfg, "orchestrator") is None
    assert load_record(cfg, "orchestrator", KEY, NOW)[1] is True
    assert read_approval(cfg, "orchestrator") is None
    assert os.listdir(cfg) == []


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "../x", "x\0y"])
def test_a_name_that_is_not_a_plain_file_name_is_refused(tmp_path: Path, name: str) -> None:
    cfg = _cfg(tmp_path)
    assert not plain_name(name)
    record = Record(KEY, NOW, None, None)
    for call in (lambda: write_record(cfg, name, record), lambda: write_approval(cfg, name, KEY),
                 lambda: read_record(cfg, name), lambda: read_approval(cfg, name)):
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
