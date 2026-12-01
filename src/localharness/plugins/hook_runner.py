"""A plugin's hooks: the one event table, and the session-start commands a root session runs."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from localharness.core.sanitize import one_line
from localharness.plugins import convert

# The events the host acts on; any other is ignored and named in the fit report, and a later event is one row here.
EVENTS: Mapping[str, str] = MappingProxyType({"SessionStart": "at session start"})
DEFAULT_TIMEOUT_S = 30.0
MAX_TIMEOUT_S = 60.0
MAX_COMMANDS = 10
MAX_COMMAND = 300
RUNS = "runs {when} in the folder you start in, and may write outside the plugin: {commands}."
ROOTED = "{command} ({seconds:g} s)"
UNROOTED = "{command} ({seconds:g} s, a relative path in it is looked up in the folder you start in)"
UNSHOWABLE = ("session-start command {shown} cannot be shown exactly as it would run "
              "(a control or invisible character, repeated spaces, or past 300 characters)")


@dataclass(frozen=True)
class Hook:
    command: str
    timeout: float
    rooted: bool


@dataclass(frozen=True)
class Plan:
    runs: tuple[Hook, ...]
    ignored: tuple[str, ...]
    refused: tuple[str, ...]


def timeout_s(value: Any) -> float:
    """The seconds a command may run: its declared timeout capped, the default when it declares none."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return min(float(value), MAX_TIMEOUT_S)
    return DEFAULT_TIMEOUT_S


def plan(maps: Iterable[Mapping[str, Any]], root: Path) -> Plan:
    """Which hook commands run at a start, decided from the files alone."""
    runs: list[Hook] = []
    refused: list[str] = []
    ignored: dict[str, None] = {}
    seen: set[str] = set()
    over = 0
    for entry in convert.hook_entries(maps):
        if entry.event not in EVENTS:
            ignored[entry.event] = None
            continue
        if entry.command in seen:
            continue
        seen.add(entry.command)
        if len(runs) >= MAX_COMMANDS or len(refused) >= MAX_COMMANDS:
            over += 1
            continue
        got = convert.with_plugin_root({"name": "hook", "transport": "stdio", "command": entry.command, "args": [], "env": {}}, root)
        if isinstance(got, str):
            refused.append(f"hooks: will not run: {got}.")
            continue
        command = got["command"].strip()
        if len(command) > MAX_COMMAND or one_line(command) != command:
            refused.append(f"hooks: will not run: {UNSHOWABLE.format(shown=one_line(command[:1000])[:100])}.")
        else:
            runs.append(Hook(command, timeout_s(entry.timeout), got["command"] != entry.command))
    if over:
        refused.append(f"hooks: will not run: {over} more session-start commands past the first {MAX_COMMANDS}.")
    return Plan(tuple(runs), tuple(ignored), tuple(refused))


def report(p: Plan) -> tuple[str, ...]:
    """The fit report's hooks lines."""
    parts = []
    if p.runs:
        shown = "; ".join((ROOTED if h.rooted else UNROOTED).format(command=h.command, seconds=h.timeout) for h in p.runs)
        parts.append(RUNS.format(when=EVENTS["SessionStart"], commands=shown))
    if p.ignored:
        named = ", ".join(one_line(event)[:64] for event in p.ignored[:10])
        parts.append(f"{named}{f' and {len(p.ignored) - 10} more' if len(p.ignored) > 10 else ''} ignored.")
    return (*(["hooks: " + " ".join(parts)] if parts else []), *p.refused)


def compared_hooks(maps: Iterable[Mapping[str, Any]]) -> list[list]:
    """Each hook command with the timeout it would run with, for the compared set."""
    first: dict[tuple[str, str], list] = {}
    for e in convert.hook_entries(maps):
        first.setdefault((e.event, e.command), [e.event, e.command, timeout_s(e.timeout) if e.event in EVENTS else None])
    return list(first.values())
