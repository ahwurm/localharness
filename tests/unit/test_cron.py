"""An agent file's cron is parsed when it loads, and next_due answers when it comes due next."""
from __future__ import annotations

import zoneinfo
from datetime import UTC, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest
import yaml
from pydantic import ValidationError

from localharness.config.loader import ConfigLoader, ConfigValidationError
from localharness.config.models import ScheduleConfig
from localharness.core.cron import local_zone, next_due, resolve_zone, zone_shown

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
    assert cfg.schedule[0].cron == "30 5 * * 1-5"


def _z(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        pytest.skip(f"{name} is not in the system zone database")


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


THURSDAY = _utc(2026, 12, 3, 0, 0)


@pytest.mark.parametrize(
    ("after", "cron", "expected"),
    [
        (THURSDAY, "*/15 * * * *", _utc(2026, 12, 3, 0, 15)),
        (THURSDAY, "0-30/10 8 * * *", _utc(2026, 12, 3, 8, 0)),
        (_utc(2026, 12, 3, 8, 0), "0-30/10 8 * * *", _utc(2026, 12, 3, 8, 10)),
        (_utc(2026, 12, 3, 9, 0), "0 9,17 * * *", _utc(2026, 12, 3, 17, 0)),
        (THURSDAY, "0 9 * * 7", _utc(2026, 12, 6, 9, 0)),
        (THURSDAY, "0 9 * * 0", _utc(2026, 12, 6, 9, 0)),
        (THURSDAY, "0 9 * * 5-7", _utc(2026, 12, 4, 9, 0)),
        (THURSDAY, "0 9 * * 1", _utc(2026, 12, 7, 9, 0)),
        (THURSDAY, "0 9 1 * 1", _utc(2026, 12, 7, 9, 0)),
        (THURSDAY, "0 9 2 * 0", _utc(2026, 12, 6, 9, 0)),
        (THURSDAY, "0 9 */2 * 1", _utc(2026, 12, 7, 9, 0)),
        (_utc(2026, 12, 7, 9, 0), "0 9 */2 * 1", _utc(2026, 12, 21, 9, 0)),
    ],
)
def test_next_due_in_utc(after: datetime, cron: str, expected: datetime) -> None:
    assert next_due(after, cron, UTC) == expected


@pytest.mark.parametrize(
    ("cron", "named"),
    [
        ("0 9 * * MON", "day of week"),
        ("0 9 * JAN *", "month"),
        ("5/15 * * * *", "minute"),
        ("60 * * * *", "minute"),
        ("0 24 * * *", "hour"),
        ("0 0 0 * *", "day of month"),
        ("0 0 * 13 *", "month"),
        ("0 0 * * 8", "day of week"),
        ("30-10 * * * *", "minute"),
        ("*/0 * * * *", "minute"),
        ("1,,2 * * * *", "minute"),
        ("\uff11 * * * *", "minute"),
        ("0 9 * *", "five fields"),
        ("0 9 * * * *", "five fields"),
    ],
)
def test_a_cron_outside_the_grammar_is_refused_naming_the_field(cron: str, named: str) -> None:
    with pytest.raises(ValueError, match=named):
        next_due(THURSDAY, cron, UTC)


@pytest.mark.parametrize("cron", ["@daily", "@hourly 9", "0 9 * * MON", "0 9 * JAN *", "0 9 * * mon-fri"])
def test_a_name_or_an_alias_is_refused_saying_it_is_not_supported(cron: str) -> None:
    with pytest.raises(ValueError, match="names and @ aliases are not supported: write five numeric fields, for example 0 0 \\* \\* \\*"):
        next_due(THURSDAY, cron, UTC)


def test_berlin_spring_day_fires_the_missing_time_at_the_shifted_instant() -> None:
    berlin = _z("Europe/Berlin")
    due = next_due(_utc(2026, 3, 29, 0, 0), "30 2 * * *", berlin)
    assert due == _utc(2026, 3, 29, 1, 30)
    assert due.astimezone(berlin).strftime("%H:%M") == "03:30"
    assert next_due(due, "30 2 * * *", berlin) == _utc(2026, 3, 30, 0, 30)


def test_berlin_autumn_day_fires_the_repeated_time_at_its_first_instant_only() -> None:
    berlin = _z("Europe/Berlin")
    due = next_due(_utc(2026, 10, 24, 23, 0), "30 2 * * *", berlin)
    assert due == _utc(2026, 10, 25, 0, 30)
    assert next_due(due, "30 2 * * *", berlin) == _utc(2026, 10, 26, 1, 30)


def test_berlin_spring_day_fires_a_shifted_and_a_real_wall_time_once() -> None:
    berlin = _z("Europe/Berlin")
    due = next_due(_utc(2026, 3, 29, 0, 0), "30 2,3 * * *", berlin)
    assert due == _utc(2026, 3, 29, 1, 30)
    assert next_due(due, "30 2,3 * * *", berlin) == _utc(2026, 3, 30, 0, 30)


def test_after_inside_the_second_pass_of_the_repeated_hour_never_goes_back() -> None:
    berlin = _z("Europe/Berlin")
    after = datetime(2026, 10, 25, 2, 40, tzinfo=berlin, fold=1)
    assert next_due(after, "45 2 * * *", berlin) == _utc(2026, 10, 26, 1, 45)


def test_new_york_spring_day_fires_the_missing_time_at_the_shifted_instant() -> None:
    new_york = _z("America/New_York")
    due = next_due(_utc(2026, 3, 8, 5, 0), "30 2 * * *", new_york)
    assert due == _utc(2026, 3, 8, 7, 30)
    assert due.astimezone(new_york).strftime("%H:%M") == "03:30"


def test_new_york_autumn_day_fires_the_repeated_time_at_its_first_instant_only() -> None:
    new_york = _z("America/New_York")
    due = next_due(_utc(2026, 11, 1, 4, 0), "30 1 * * *", new_york)
    assert due == _utc(2026, 11, 1, 5, 30)
    assert next_due(due, "30 1 * * *", new_york) == _utc(2026, 11, 2, 6, 30)


def test_a_cron_with_no_due_time_in_four_years_has_no_next_due() -> None:
    assert next_due(THURSDAY, "0 0 30 2 *", UTC) is None


def test_a_leap_day_cron_is_due_on_the_next_leap_day() -> None:
    assert next_due(THURSDAY, "0 0 29 2 *", UTC) == _utc(2028, 2, 29, 0, 0)


def test_a_leap_day_cron_is_due_on_the_same_date_four_years_on() -> None:
    assert next_due(_utc(2024, 2, 29, 0, 0, 1), "0 0 29 2 *", UTC) == _utc(2028, 2, 29, 0, 0)


def test_a_leap_day_cron_loads_whatever_day_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    class LeapDay(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2024, 2, 29, 0, 0, 1, tzinfo=tz)

    monkeypatch.setattr("localharness.config.models.datetime", LeapDay)
    assert ScheduleConfig(cron="0 0 29 2 *", task=TASK).cron == "0 0 29 2 *"


def test_a_cron_that_never_comes_due_is_refused_when_the_file_loads(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError) as exc:
        _load(tmp_path, {"cron": "0 0 30 2 *", "task": TASK})
    assert "schedule.cron" in str(exc.value)
    assert "four years" in str(exc.value)


def test_a_cron_that_never_comes_due_is_refused_by_the_model() -> None:
    with pytest.raises(ValueError, match="four years"):
        ScheduleConfig(cron="0 0 30 2 *", task=TASK)


def test_a_leap_day_cron_loads(tmp_path: Path) -> None:
    assert _load(tmp_path, {"cron": "0 0 29 2 *", "task": TASK}).schedule[0].cron == "0 0 29 2 *"


@pytest.fixture
def zone_root(tmp_path: Path):
    system = {}
    for name in ("Europe/Berlin", "Asia/Tokyo"):
        found = next((Path(r) / name for r in zoneinfo.TZPATH if (Path(r) / name).is_file()), None)
        if found is None:
            pytest.skip(f"{name} is not in the system zone database")
        system[name] = found.read_bytes()
    root = tmp_path / "zones"
    for rel, name in (("Europe/Berlin", "Europe/Berlin"), ("Asia/Tokyo", "Asia/Tokyo"),
                      ("posix/Asia/Tokyo", "Asia/Tokyo"), ("right/Europe/Berlin", "Europe/Berlin")):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(system[name])
    zoneinfo.reset_tzpath(to=[str(root)])
    zoneinfo.ZoneInfo.clear_cache()
    yield root
    zoneinfo.reset_tzpath()
    zoneinfo.ZoneInfo.clear_cache()


@pytest.fixture
def etc(tmp_path: Path) -> Path:
    (tmp_path / "etc").mkdir()
    return tmp_path / "etc"


UNREAD = (
    "UTC (this machine's zone could not be read; "
    "set `timezone` under `schedule` in the agent's file, for example Europe/Berlin)"
)


def test_unset_zone_is_the_machines(zone_root: Path, etc: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (etc / "localtime").symlink_to(Path("..") / "zones" / "Europe" / "Berlin")
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    assert ScheduleConfig(cron="0 9 * * *", task=TASK).timezone is None
    zone, name = resolve_zone(None, etc)
    assert (zone.key, name, zone_shown(zone, name)) == ("Europe/Berlin", "Europe/Berlin", "Europe/Berlin")
    assert next_due(_utc(2026, 12, 3), "0 9 * * *", zone) == _utc(2026, 12, 3, 8, 0)
    zone, name = resolve_zone("Asia/Tokyo", etc)
    assert (zone.key, name) == ("Asia/Tokyo", "Asia/Tokyo")


def test_zone_from_etc_timezone_when_localtime_is_a_file(zone_root: Path, etc: Path) -> None:
    (etc / "localtime").write_bytes((zone_root / "Europe" / "Berlin").read_bytes())
    (etc / "timezone").write_text("Asia/Tokyo\n")
    zone, name = local_zone(etc)
    assert (zone.key, name) == ("Asia/Tokyo", "Asia/Tokyo")


def _link_missing(etc: Path, root: Path) -> None:
    (etc / "localtime").symlink_to(root / "Nowhere" / "Land")


def _file_nowhere(etc: Path, root: Path) -> None:
    (etc / "localtime").write_bytes((root / "Europe" / "Berlin").read_bytes())
    (etc / "timezone").write_text("Nowhere/Land\n")


def _nothing(etc: Path, root: Path) -> None:
    pass


def _no_roots(etc: Path, root: Path) -> None:
    (etc / "localtime").symlink_to(root / "Europe" / "Berlin")
    (etc / "timezone").write_text("Europe/Berlin\n")
    zoneinfo.reset_tzpath(to=[])


@pytest.mark.parametrize("build", [_link_missing, _file_nowhere, _nothing, _no_roots])
def test_unreadable_zone_falls_back_to_utc_and_says_so(zone_root: Path, etc: Path, build) -> None:
    build(etc, zone_root)
    zone, name = local_zone(etc)
    assert zone is timezone.utc and name == "UTC"
    assert zone_shown(zone, name) == UNREAD


def _into(target: str):
    return lambda etc, root: (etc / "localtime").symlink_to(root / target)


def _via_a_link(etc: Path, root: Path) -> None:
    (etc / "hop").symlink_to(root / "right" / "Europe" / "Berlin")
    (etc / "localtime").symlink_to(etc / "hop")


@pytest.mark.parametrize(
    ("build", "named"),
    [
        (_into("posix/Asia/Tokyo"), "Asia/Tokyo"),
        (_via_a_link, "Europe/Berlin"),
        (lambda etc, root: (etc / "localtime").symlink_to(Path("..") / "zones" / "Asia" / "Tokyo"), "Asia/Tokyo"),
    ],
)
def test_chained_and_prefixed_links_name_the_zone(zone_root: Path, etc: Path, build, named: str) -> None:
    build(etc, zone_root)
    assert local_zone(etc)[1] == named


def test_a_task_is_stripped_when_it_loads() -> None:
    assert ScheduleConfig(cron="0 9 * * *", task="  Say what day it is\n").task == TASK


@pytest.mark.parametrize(
    ("task", "reason"),
    [
        ("", "empty"),
        ("   \n", "empty"),
        ("/review", "begins with `/`"),
        ("  /home/someone/task.md", "begins with `/`"),
        ("x" * 2001, "2,000"),
    ],
    ids=["empty", "blank", "command", "path", "too-long"],
)
def test_a_task_that_is_empty_a_command_or_too_long_is_refused_when_the_file_loads(
    tmp_path: Path, task: str, reason: str
) -> None:
    with pytest.raises(ConfigValidationError) as exc:
        _load(tmp_path, {"cron": "0 9 * * *", "task": task})
    assert "schedule.task" in str(exc.value)
    assert reason in str(exc.value)
    assert "x" * 2001 not in str(exc.value)


def test_a_task_of_2000_characters_loads_stripped(tmp_path: Path) -> None:
    assert _load(tmp_path, {"cron": "0 9 * * *", "task": f"  {'x' * 2000}  "}).schedule[0].task == "x" * 2000


@pytest.mark.parametrize(
    ("schedule", "missing"),
    [({"cron": "0 9 * * *"}, "task is missing"), ({"task": "Name the largest file here"}, "cron is missing")],
)
def test_schedule_with_only_one_of_cron_and_task_is_refused_naming_the_missing_one(
    tmp_path: Path, schedule: dict, missing: str
) -> None:
    with pytest.raises(ConfigValidationError) as exc:
        _load(tmp_path, schedule)
    assert "schedule" in str(exc.value)
    assert missing in str(exc.value)


def test_the_model_refuses_a_cron_without_a_task() -> None:
    with pytest.raises(ValidationError, match="task is missing"):
        ScheduleConfig(cron="0 9 * * *")


def test_a_schedule_that_sets_neither_loads(tmp_path: Path) -> None:
    assert ScheduleConfig().cron is None
    cfg = _load(tmp_path, {"timezone": "Europe/Berlin"})
    assert cfg.schedule[0].cron is None and cfg.schedule[0].timezone == "Europe/Berlin"


def test_the_field_descriptions_say_what_is_true() -> None:
    fields = ScheduleConfig.model_fields
    assert "path to" not in fields["task"].description and "task file" not in fields["task"].description
    assert "this machine's zone" in fields["timezone"].description
    assert "starts with *" in fields["cron"].description


def test_the_cron_module_imports_only_the_standard_library() -> None:
    import ast
    import sys

    from localharness.core import cron

    tree = ast.parse(Path(cron.__file__).read_text(encoding="utf-8"))
    roots = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    roots |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert roots <= set(sys.stdlib_module_names)
