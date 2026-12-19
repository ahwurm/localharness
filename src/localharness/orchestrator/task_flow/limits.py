"""The critic harness's table: the floors, the limits and the review levels."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

from localharness.config.models import CRITIC_NAME, ChildBudget


FLOORS: dict[str, tuple[str, ...]] = {"reply": ("jtbd",), "open": ("big-picture",), "check": ("spec-compliance",)}


class Limit(NamedTuple):
    floor: Any
    default: Any
    ceiling: Any


CRITICS_AT_FLOOR: frozenset[str] = frozenset()
_CRITIC = ChildBudget(actions=24, minutes=10)
_FLOOR = ChildBudget(actions=3, minutes=1)

LIMITS: dict[str, Limit] = {
    "critic": Limit(_FLOOR, _CRITIC, _CRITIC),
    "additions": Limit(0, 0, 3),
    "revisions.reply": Limit(0, 1, 10),
}
REVIEW_LEVELS = ("off", "1", "2", "3", "max")


def at_max(level: int) -> bool:
    return level >= LIMITS["revisions.reply"].ceiling


def pass_line(level: int) -> int:
    return 8 if at_max(level) else 7


def review_label(level: int) -> str:
    row = LIMITS["revisions.reply"]
    return "off" if level <= row.floor else "max" if at_max(level) else str(level)


def review_level(text: str) -> int | None:
    row = LIMITS["revisions.reply"]
    if text in ("off", "max"):
        return row.floor if text == "off" else row.ceiling
    return int(text) if text.isascii() and text.isdigit() and row.floor <= int(text) <= row.ceiling else None


@dataclass(frozen=True)
class Limits:
    additions: dict[str, tuple[str, ...]]
    critics: dict[str, ChildBudget]
    review_level: int

    def critic(self, name: str) -> ChildBudget:
        return self.critics.get(name, LIMITS["critic"].floor if name in CRITICS_AT_FLOOR else LIMITS["critic"].default)


def _clip(value: Any, low: Any, high: Any) -> Any:
    return min(max(value, low), high)


def _shown(b: Any) -> str:
    return f"({b.actions}, {b.minutes:g})"


def _refusal(name: Any, kept: list[str], floor: tuple[str, ...], known: Any) -> str | None:
    if not isinstance(name, str) or not CRITIC_NAME.fullmatch(name):
        return "is not a critic name"
    if name in floor or name in kept:
        return "is already on the panel"
    if known is not None and name not in known:
        return "is not a known critic"
    if len(kept) >= LIMITS["additions"].ceiling:
        return "is past the additions ceiling"
    return None


def limited(cfg: Any = None, known: Any = None) -> tuple[Limits, tuple[str, ...]]:
    notes: list[str] = []

    def note(key: str, what: str) -> None:
        notes.append(f"task_flow.{key}: {what}")

    def number(key: str, value: Any, limit: Limit) -> Any:
        out = _clip(value, limit.floor, limit.ceiling)
        if out != value:
            note(key, f"{value} is outside {limit.floor}..{limit.ceiling}; using {out}")
        return out

    def budget(key: str, value: Any, limit: Limit) -> ChildBudget:
        out = ChildBudget(actions=_clip(value.actions, limit.floor.actions, limit.ceiling.actions),
                          minutes=_clip(value.minutes, limit.floor.minutes, limit.ceiling.minutes))
        if (out.actions, out.minutes) != (value.actions, value.minutes):
            note(key, f"{_shown(value)} is outside {_shown(limit.floor)}..{_shown(limit.ceiling)}; using {_shown(out)}")
        return out

    def given(name: str) -> Any:
        return getattr(cfg, name, None)

    level = LIMITS["revisions.reply"].default
    for boundary, value in (given("revisions") or {}).items():
        if boundary == "reply":
            level = number("revisions.reply", value, LIMITS["revisions.reply"])
        else:
            note(f"revisions.{boundary}", "has no revisions to configure; dropped")
    critics: dict[str, ChildBudget] = {}
    for name, value in (given("critics") or {}).items():
        if not CRITIC_NAME.fullmatch(name) or (known is not None and name not in known):
            note(f"critics.{name}", "is not a known critic; dropped")
        else:
            critics[name] = budget(f"critics.{name}", value, LIMITS["critic"])
    additions: dict[str, tuple[str, ...]] = {}
    for boundary, names in (given("panels") or {}).items():
        if boundary not in FLOORS:
            note(f"panels.{boundary}", "is not a boundary; dropped")
            continue
        kept: list[str] = []
        for name in names:
            reason = _refusal(name, kept, FLOORS[boundary], known)
            if reason:
                note(f"panels.{boundary}", f"{name!r} {reason}; dropped")
            else:
                kept.append(name)
        additions[boundary] = tuple(kept)
    return Limits(additions, critics, level), tuple(notes)


def panel_critics(boundary: str, limits: Limits, sensed: tuple[str, ...] = ()) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*FLOORS[boundary], *sensed, *limits.additions.get(boundary, ()))))


def panel_minutes(critics: tuple[str, ...], limits: Limits | None = None) -> float:
    limits = limits or limited()[0]
    return sum(limits.critic(name).minutes for name in critics)


def printed_bound(minutes: float, remainder_seconds: float | None = None) -> int:
    seconds = minutes * 60 if remainder_seconds is None else min(minutes * 60, remainder_seconds)
    return math.floor(seconds / 60)
