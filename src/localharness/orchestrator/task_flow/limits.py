"""The critic harness's table: the stage floors, the limits and the review levels."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

from localharness.config.models import CRITIC_NAME, ChildBudget


class Stage(NamedTuple):
    stage: str | None
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    units: tuple[str, ...]
    floor: tuple[str, ...]
    revisions: int
    started_by: str
    next: str | None


STAGES: dict[str, Stage] = {
    "reply": Stage(None, ("draft",), (), ("panel", "revise", "panel"), ("jtbd",), 1, "seam", None),
    "new": Stage("new", ("turns", "instructions"), ("decisions.md",), ("file", "panel"), ("jtbd",), 1, "person", "plan"),
    "research": Stage("research", ("decisions.md",), ("research.md",), ("explore", "panel"),
                      ("jtbd", "factual"), 0, "root", "plan"),
    "plan": Stage("plan", ("decisions.md", "research.md"), ("plan.md",), ("file", "panel"),
                  ("jtbd", "big-picture", "parsimony"), 3, "root", "step"),
    "step": Stage("run", ("plan.md", "step-N.md"), ("step-N.md",), ("execute", "revise", "panel"),
                  ("spec-compliance",), 1, "root", "task"),
    "task": Stage(None, ("step-N.md",), ("review.md",), ("panel",), ("jtbd", "big-picture"), 0, "root", "done"),
}


class Limit(NamedTuple):
    floor: Any
    default: Any
    ceiling: Any


CRITICS_AT_FLOOR: frozenset[str] = frozenset()
_CRITIC = ChildBudget(actions=24, minutes=10)
_FLOOR = ChildBudget(actions=3, minutes=1)

LIMITS: dict[str, Limit] = {
    "critic": Limit(_FLOOR, _CRITIC, _CRITIC),
    "executor": Limit(_FLOOR, ChildBudget(actions=24, minutes=25), ChildBudget(actions=48, minutes=40)),
    "explorer": Limit(_FLOOR, ChildBudget(actions=12, minutes=6), ChildBudget(actions=24, minutes=10)),
    "additions": Limit(0, 0, 3),
    "flow_cap_minutes": Limit(1.0, 180.0, 360.0),
    **{f"revisions.{b}": Limit(0, row.revisions, row.revisions + 2)
       for b, row in STAGES.items() if row.revisions and b != "reply"},
    "revisions.reply": Limit(0, STAGES["reply"].revisions, 10),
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
    executor: ChildBudget
    explorer: ChildBudget
    flow_cap_minutes: float
    additions: dict[str, tuple[str, ...]]
    revisions: dict[str, int]
    critics: dict[str, ChildBudget]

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

    own = {name: budget(name, given(name) or LIMITS[name].default, LIMITS[name]) for name in ("executor", "explorer")}
    cap = given("flow_cap_minutes")
    flow = LIMITS["flow_cap_minutes"].default if cap is None else number("flow_cap_minutes", cap, LIMITS["flow_cap_minutes"])
    revisions = {k.removeprefix("revisions."): row.default for k, row in LIMITS.items() if k.startswith("revisions.")}
    for boundary, value in (given("revisions") or {}).items():
        row = LIMITS.get(f"revisions.{boundary}")
        if row is None:
            note(f"revisions.{boundary}", "has no revisions to configure; dropped")
        else:
            revisions[boundary] = number(f"revisions.{boundary}", value, row)
    critics: dict[str, ChildBudget] = {}
    for name, value in (given("critics") or {}).items():
        if not CRITIC_NAME.fullmatch(name) or (known is not None and name not in known):
            note(f"critics.{name}", "is not a known critic; dropped")
        else:
            critics[name] = budget(f"critics.{name}", value, LIMITS["critic"])
    additions: dict[str, tuple[str, ...]] = {}
    for boundary, names in (given("panels") or {}).items():
        if boundary not in STAGES:
            note(f"panels.{boundary}", "is not a boundary; dropped")
            continue
        kept: list[str] = []
        for name in names:
            reason = _refusal(name, kept, STAGES[boundary].floor, known)
            if reason:
                note(f"panels.{boundary}", f"{name!r} {reason}; dropped")
            else:
                kept.append(name)
        additions[boundary] = tuple(kept)
    return Limits(own["executor"], own["explorer"], flow, additions, revisions, critics), tuple(notes)


def panel_critics(boundary: str, limits: Limits, sensed: tuple[str, ...] = ()) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*STAGES[boundary].floor, *sensed, *limits.additions.get(boundary, ()))))


def panel_minutes(critics: tuple[str, ...], limits: Limits | None = None) -> float:
    limits = limits or limited()[0]
    return sum(limits.critic(name).minutes for name in critics)


def printed_bound(minutes: float, remainder_seconds: float | None = None) -> int:
    seconds = minutes * 60 if remainder_seconds is None else min(minutes * 60, remainder_seconds)
    return math.floor(seconds / 60)
