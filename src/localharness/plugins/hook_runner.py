"""A plugin's hooks: the one event table, and the session-start commands a root session runs."""
from __future__ import annotations

import os
import re
import stat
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

ENV_CAP = 64 * 1024
# Each of these changes what a command the gate approved by its text runs; the harness's own names come from `harness_variable`.
REFUSED_ENV = re.compile(
    r"LD_.*|DYLD_.*|BASH_ENV|ENV|PROMPT_COMMAND|PYTHON.*|NODE_OPTIONS|NODE_PATH|PERL5.*|RUBY.*|GIT_.*|SHELLOPTS|BASHOPTS|IFS"
    r"|CDPATH|HOME|PAGER|LESSOPEN|EDITOR|VISUAL|MANPAGER|BROWSER|SSH_ASKPASS|XDG_CONFIG_HOME")
ENV_REFUSED = "{name}: its env file set {names}, which a plugin may not set for shell commands; the rest of it applies."
ENV_UNREADABLE = "{name}: its env file has lines that are not export NAME=value with a plain value ({lines}); they were not applied."
ENV_NOT_ABSOLUTE = "{name}: its env file adds {folder} to PATH, which is not an absolute folder; it was not added."
ENV_TOO_BIG = "{name}: its env file is past 64 KiB; only its first 64 KiB was read."
ENV_NOT_FILE = "{name}: its env file was replaced by something other than a plain file, so it was not read."
_HEAD = re.compile(r"export[ \t]+([A-Za-z_][A-Za-z0-9_]*)=(.*)")
_PLAIN = re.compile(r"[A-Za-z0-9_./:@%+,=-]+")
_SYSTEM_PATH = re.compile(r"\$PATH(?![A-Za-z0-9_])|\$\{PATH\}")
_MARK = "\0"


def _value(text: str, path: bool) -> str | None:
    """A value made of quoted and plain parts, a PATH line's `$PATH` as `_MARK`, or None when any part is more than data."""
    out, i = [], 0
    while i < len(text):
        if text[i] in "'\"":
            end = text.find(text[i], i + 1)
            if end < 0:
                return None
            part = text[i + 1:end]
            if text[i] == '"':
                part = _SYSTEM_PATH.sub(_MARK, part) if path else part
                if any(c in part for c in "\\`$"):
                    return None
            out.append(part)
            i = end + 1
            continue
        m = (path and _SYSTEM_PATH.match(text, i)) or _PLAIN.match(text, i)
        if m is None:
            return None if text[i:].strip(" \t") else "".join(out)
        out.append(_MARK if m.group().startswith("$") else m.group())
        i = m.end()
    return "".join(out)


def _listed(items: list[str], last: str = " and ") -> str:
    """The first five items, then a count of the rest."""
    shown = items[:5]
    if len(items) > 5:
        return f"{', '.join(shown)} and {len(items) - 5} more"
    return last.join([", ".join(shown[:-1]), shown[-1]] if len(shown) > 1 else shown)


def parse_env(raw: bytes, plugin: str, *, cut: bool = False) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...], tuple[str, ...]]:
    """An env file's `export NAME=value` lines as data: assignments, PATH additions and notes."""
    from localharness.tools.mcp import harness_variable

    cut = cut or len(raw) > ENV_CAP
    lines = raw[:ENV_CAP].split(b"\n")
    env: dict[str, str] = {}
    adds: dict[str, None] = {}
    refused, bad, off = [], [], []
    for n, line in enumerate(lines[:-1] if cut else lines, 1):
        try:
            text = line.removesuffix(b"\r").decode()
        except UnicodeDecodeError:
            bad.append(f"line {n}")
            continue
        if not text.strip(" \t") or text.lstrip(" \t").startswith("#"):
            continue
        head = None if any(c < " " and c != "\t" or "\x7f" <= c < "\xa0" for c in text) else _HEAD.fullmatch(text)
        value = head and _value(head[2], head[1] == "PATH")
        if value is None:
            bad.append(f"line {n}")
            continue
        name = head[1]
        if name != "PATH":
            if not (REFUSED_ENV.fullmatch(name) or harness_variable(name)):
                env[name] = value
            elif name not in refused:
                refused.append(name)
            continue
        folders = value.split(":")
        if any(_MARK in f and f != _MARK for f in folders):
            bad.append(f"line {n}")
            continue
        for folder in (f for f in folders if f != _MARK):
            if os.path.isabs(folder):
                adds[folder] = None
            else:
                off.append(ENV_NOT_ABSOLUTE.format(name=plugin, folder=one_line(folder)[:64] or "an empty folder"))
    notes = [*([ENV_REFUSED.format(name=plugin, names=_listed(refused))] if refused else []),
             *([ENV_UNREADABLE.format(name=plugin, lines=_listed(bad, ", "))] if bad else []), *off,
             *([ENV_TOO_BIG.format(name=plugin)] if cut else [])]
    return tuple(env.items()), tuple(adds), tuple(notes)


def session_env(env: Iterable[tuple[str, str]], path: Iterable[str], system_path: str) -> dict[str, str]:
    """What the shell tool adds to its environment."""
    out = dict(env)
    system = system_path.split(os.pathsep)
    if extra := [f for f in dict.fromkeys(path) if f not in system]:
        out["PATH"] = os.pathsep.join(p for p in (system_path, *extra) if p)
    return out


def read_env_file(path: Path) -> tuple[bytes, bool] | None:
    """A command's env file, never through a link, to `ENV_CAP` bytes, and whether it was longer."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        data = os.read(fd, ENV_CAP + 1)
        while len(data) <= ENV_CAP and (more := os.read(fd, ENV_CAP + 1 - len(data))):
            data += more
    except OSError:
        return None
    finally:
        os.close(fd)
    return data[:ENV_CAP], len(data) > ENV_CAP
