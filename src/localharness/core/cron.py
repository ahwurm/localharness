"""Five-field cron on the stdlib zone database."""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, tzinfo

_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day of month", 1, 31),
    ("month", 1, 12),
    ("day of week", 0, 7),
)
_ITEM = re.compile(r"(?:\*|([0-9]+)(?:-([0-9]+))?)(?:/([0-9]+))?")
_FOUR_YEARS_IN_DAYS = 1461


def _expand(text: str, name: str, lo: int, hi: int) -> frozenset[int]:
    def refuse(why: str) -> ValueError:
        return ValueError(f"{name} field {text!r}: {why}")

    values: set[int] = set()
    for item in text.split(","):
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
    for offset in range(_FOUR_YEARS_IN_DAYS):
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
