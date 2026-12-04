"""An agent file's cron is parsed when it loads, and next_due answers when it comes due next."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from localharness.config.loader import ConfigLoader, ConfigValidationError
from localharness.core.cron import next_due

TASK = "Say what day it is"


def _load(tmp_path: Path, schedule: dict):
    agents = tmp_path / "agents"
    agents.mkdir(exist_ok=True)
    (agents / "clock.yaml").write_text(
        yaml.dump({"name": "clock", "role": "Clock agent", "schedule": schedule}), encoding="utf-8"
    )
    return ConfigLoader(config_dir=tmp_path).load_agent("clock")


def test_a_weekday_morning_cron_is_due_on_the_next_monday_after_a_friday_evening() -> None:
    after = datetime(2026, 12, 4, 18, 0, tzinfo=UTC)
    assert next_due(after, "30 5 * * 1-5", UTC) == datetime(2026, 12, 7, 5, 30, tzinfo=UTC)


def test_next_due_refuses_a_time_without_a_zone() -> None:
    with pytest.raises(ValueError):
        next_due(datetime(2026, 12, 4, 18, 0), "30 5 * * *", UTC)


def test_a_cron_that_names_a_day_is_refused_when_the_file_loads(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError) as exc:
        _load(tmp_path, {"cron": "0 9 * * MON", "task": TASK})
    assert "schedule.cron" in str(exc.value)
    assert "day of week" in str(exc.value)


def test_a_valid_cron_loads_as_written(tmp_path: Path) -> None:
    cfg = _load(tmp_path, {"cron": "30 5 * * 1-5", "task": TASK})
    assert cfg.schedule.cron == "30 5 * * 1-5"
