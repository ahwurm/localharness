"""Five-field cron on the stdlib zone database."""
from __future__ import annotations

import re
import zoneinfo
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path

_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day of month", 1, 31),
    ("month", 1, 12),
    ("day of week", 0, 7),
)
_ITEM = re.compile(r"(?:\*|([0-9]+)(?:-([0-9]+))?)(?:/([0-9]+))?")
_NO_NAMES = "names and @ aliases are not supported: write five numeric fields, for example 0 0 * * *"
_FOUR_YEARS_IN_DAYS = 1461
_ZONE_UNREAD = (
    "UTC (this machine's zone could not be read; "
    "set `timezone` under `schedule` in the agent's file, for example Europe/Berlin)"
)


def _expand(text: str, name: str, lo: int, hi: int) -> frozenset[int]:
    def refuse(why: str) -> ValueError:
        return ValueError(f"{name} field {text!r}: {why}")

    values: set[int] = set()
    for item in text.split(","):
        if re.search("[A-Za-z]", item):
            raise refuse(_NO_NAMES)
        m = _ITEM.fullmatch(item)
        if not m:
            raise refuse(f"{item!r} is not *, a number or a-b")
        start, end, step = m.groups()
        if step is not None and start is not None and end is None:
            raise refuse(f"{item!r} has a step after a single number")
        if step is not None and int(step) < 1:
            raise refuse("a step must be at least 1")
        first, last = (int(start), int(end if end is not None else start)) if start is not None else (lo, hi)
        if not lo <= first <= hi or not lo <= last <= hi:
            raise refuse(f"{item!r} is outside {lo}-{hi}")
        if first > last:
            raise refuse(f"{item!r} runs backwards")
        values.update(range(first, last + 1, int(step) if step is not None else 1))
    return frozenset(values)


def _parse(cron: str) -> tuple[list[frozenset[int]], bool]:
    if cron.lstrip().startswith("@"):
        raise ValueError(_NO_NAMES)
    parts = cron.split()
    if len(parts) != 5:
        raise ValueError(f"expected five fields (minute hour day month weekday), got {len(parts)}")
    sets = [_expand(text, name, lo, hi) for text, (name, lo, hi) in zip(parts, _FIELDS)]
    sets[4] = frozenset(v % 7 for v in sets[4])
    return sets, not parts[2].startswith("*") and not parts[4].startswith("*")


def next_due(after: datetime, cron: str, tz: tzinfo) -> datetime | None:
    """The first instant strictly after `after` at which `cron`'s wall time occurs in `tz`, in UTC; None past four years."""
    if after.tzinfo is None:
        raise ValueError("`after` must carry a time zone")
    (minutes, hours, doms, months, dows), either_day = _parse(cron)
    after = after.astimezone(UTC)
    first = after.astimezone(tz).date()
    for offset in range(_FOUR_YEARS_IN_DAYS + 1):
        day = first + timedelta(days=offset)
        in_dom, in_dow = day.day in doms, (day.weekday() + 1) % 7 in dows
        if day.month not in months or not (in_dom or in_dow if either_day else in_dom and in_dow):
            continue
        # Default fold: a wall time in a gap lands at the shifted instant and a repeated one at its first (PEP 495).
        # Comparing in UTC matters: two datetimes sharing a zone compare by wall clock, ignoring fold.
        due = min(
            (t for t in (datetime(day.year, day.month, day.day, h, m, tzinfo=tz).astimezone(UTC)
                         for h in hours for m in minutes) if t > after),
            default=None,
        )
        if due is not None:
            return due
    return None


def _zone(name: str) -> zoneinfo.ZoneInfo | None:
    try:
        return zoneinfo.ZoneInfo(name)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError, OSError):
        return None


def _link_name(localtime: Path, roots: list[Path]) -> str | None:
    try:
        real = localtime.resolve()
    except (OSError, RuntimeError):
        return None
    for root in roots:
        if real != root and real.is_relative_to(root):
            parts = real.relative_to(root).parts
            return "/".join(parts[1:] if len(parts) > 1 and parts[0] in ("posix", "right") else parts)
    return None


def _file_name(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None


def local_zone(etc: Path = Path("/etc")) -> tuple[tzinfo, str]:
    """This machine's zone and its name, from `etc/localtime`'s link, else `etc/timezone`; UTC when neither names a zone that loads."""
    # The TZ variable is not read: a person's shell and the systemd unit must give the same answer.
    roots = [Path(p).resolve() for p in zoneinfo.TZPATH if Path(p).is_absolute()]
    if roots:
        for name in (_link_name(etc / "localtime", roots), _file_name(etc / "timezone")):
            if name and (zone := _zone(name)):
                return zone, name
    return UTC, "UTC"


def resolve_zone(configured: str | None, etc: Path = Path("/etc")) -> tuple[tzinfo, str]:
    return (zoneinfo.ZoneInfo(configured), configured) if configured is not None else local_zone(etc)


def zone_shown(zone: tzinfo, name: str) -> str:
    return _ZONE_UNREAD if zone is UTC else name
