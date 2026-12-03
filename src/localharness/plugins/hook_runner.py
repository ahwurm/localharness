"""A plugin's hooks: the one event table, and the session-start commands a root session runs."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import stat
import tempfile
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from localharness.core.sanitize import one_line, sanitize_for_display
from localharness.plugins import convert

# The events the host acts on; any other is ignored and named in the fit report.
EVENTS: Mapping[str, str] = MappingProxyType({"SessionStart": "at session start"})
DEFAULT_TIMEOUT_S = 30.0
MAX_TIMEOUT_S = 60.0
MAX_COMMANDS = 10
MAX_COMMAND = 300
RUNS = "runs {when} in the folder you start in, and may write outside the plugin: {commands}."
RELATIVE = "a relative path in it is looked up in the folder you start in"
BAD_TIMEOUT = f"its timeout is too large a number to read; use at most {MAX_TIMEOUT_S:g} seconds"
UNSHOWABLE = ("session-start command {shown} cannot be shown exactly as it would run "
              "(a control or invisible character, repeated spaces, or past 300 characters)")


@dataclass(frozen=True)
class Hook:
    command: str
    timeout: float
    rooted: bool
    shown: str
    matcher: str = ""


@dataclass(frozen=True)
class Plan:
    runs: tuple[Hook, ...]
    ignored: tuple[str, ...]
    refused: tuple[str, ...]
    not_at_start: tuple[str, ...] = ()


def timeout_s(value: Any) -> float:
    """The seconds a command may run: its declared timeout capped, the default when it declares none."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return MAX_TIMEOUT_S if value > MAX_TIMEOUT_S else float(value)
    return DEFAULT_TIMEOUT_S


def _hidden(char: str) -> bool:
    """A character that shows as nothing or as a space but is not the plain space."""
    return char != " " and (unicodedata.category(char) in ("Cf", "Mn", "Zs", "Zl", "Zp") or char in "\u3164\uffa0\u115f\u1160\u2800")


_ROOT = re.compile(rf"\$(\{{?){convert.PLUGIN_ROOT_VAR}(?![A-Za-z0-9_])(\}}?)")
_UP = re.compile(r"(?:^|[/\\])\.\.(?:[/\\]|$)")
_WORD = re.compile(r"[^\s;&|)]*")


def _leaves(command: str) -> bool:
    """Whether a root reference in the text is not followed by `/`, a word end or the end, or is followed by a `..` step."""
    for m in _ROOT.finditer(command):
        tail = command[m.end():]
        if bool(m[1]) != bool(m[2]) or tail and not (tail[0] in "/'\"" or tail[0].isspace() or tail[0] in ";&|)"):
            return True
        if _UP.search(_WORD.match(tail)[0].replace("'", "").replace('"', "")):
            return True
    return False


def _absent(command: str) -> str | None:
    """The line for a command whose path below the plugin root starts in a folder no install holds, or None."""
    for m in _ROOT.finditer(command):
        below = _WORD.match(command[m.end():])[0].replace("'", "").replace('"', "").removeprefix("/")
        if "/" in below and (folder := convert.left_out_folder(below)):
            return convert.not_installed(below, folder)
    return None


def _starts(matcher: Any) -> bool:
    """Whether a SessionStart matcher selects a fresh start, whose source is `startup`."""
    text = matcher.strip() if isinstance(matcher, str) else matcher
    if text in (None, "", "*"):
        return True
    try:
        return isinstance(text, str) and re.fullmatch(text, "startup") is not None
    except (re.error, OverflowError, RecursionError):
        return False


def _shown_matcher(matcher: Any) -> str:
    return "" if matcher in (None, "", "*") else one_line(str(matcher))[:64]


def plan(maps: Iterable[Mapping[str, Any]], root: Path) -> Plan:
    """Which hook commands run at a start, decided from the files alone."""
    runs: list[Hook] = []
    refused: list[str] = []
    ignored: dict[str, None] = {}
    elsewhere: dict[str, None] = {}
    seen: set[str] = set()
    over = 0
    for entry in convert.hook_entries(maps):
        if entry.event not in EVENTS:
            ignored[entry.event] = None
            continue
        if not _starts(entry.matcher):
            elsewhere[one_line(str(entry.matcher))[:64]] = None
            continue
        if entry.command in seen:
            continue
        seen.add(entry.command)
        if len(runs) >= MAX_COMMANDS or len(refused) >= MAX_COMMANDS:
            over += 1
            continue
        command = entry.command.strip()
        if _leaves(command):
            refused.append(f"hooks: will not run: {one_line(command)[:100]} leads outside the plugin's folder.")
        elif len(command) > MAX_COMMAND or one_line(command) != command or any(map(_hidden, command)):
            seen_text = "".join(c for c in one_line(command[:1000]) if not _hidden(c))
            refused.append(f"hooks: will not run: {UNSHOWABLE.format(shown=seen_text[:100])}.")
        elif isinstance(entry.timeout, int) and abs(entry.timeout) >= 2**1024:
            refused.append(f"hooks: will not run: {command[:100]}: {BAD_TIMEOUT}.")
        elif left := _absent(command):
            refused.append(f"hooks: will not run: {left}.")
        else:
            runs.append(Hook(command, timeout_s(entry.timeout), bool(_ROOT.search(command)),
                              _ROOT.sub(lambda _: str(root), command), _shown_matcher(entry.matcher)))
    if over:
        refused.append(f"hooks: will not run: {over} more session-start commands past the first {MAX_COMMANDS}.")
    return Plan(tuple(runs), tuple(ignored), tuple(refused), tuple(elsewhere))


def _named(items: Sequence[str]) -> str:
    return f"{', '.join(items[:10])}{f' and {len(items) - 10} more' if len(items) > 10 else ''}"


def report(p: Plan) -> tuple[str, ...]:
    """The fit report's hooks lines."""
    parts = []
    if p.runs:
        shown = "; ".join(
            f"{h.shown} ({', '.join([f'{h.timeout:g} s', *([f'matcher {h.matcher}'] if h.matcher else []), *([] if h.rooted else [RELATIVE])])})"
            for h in p.runs)
        parts.append(RUNS.format(when=EVENTS["SessionStart"], commands=shown))
    if p.not_at_start:
        parts.append(f"SessionStart matcher {_named(p.not_at_start)} not run at start.")
    if p.ignored:
        parts.append(f"{_named([one_line(event)[:64] for event in p.ignored])} ignored.")
    return (*(["hooks: " + " ".join(parts)] if parts else []), *p.refused)


def compared_hooks(maps: Iterable[Mapping[str, Any]]) -> list[list]:
    """Each hook command with the timeout it would run with, for the compared set."""
    first: dict[tuple[str, str, str], list] = {}
    for e in convert.hook_entries(maps):
        matcher = "" if e.matcher is None else str(e.matcher)
        first.setdefault((e.event, e.command, matcher), [e.event, e.command, timeout_s(e.timeout) if e.event in EVENTS else None,
                                                         *([matcher] if matcher else [])])
    return list(first.values())

ENV_CAP = 64 * 1024
ENV_TOTAL_CAP = 64 * 1024
# A refusal list on the upper-cased name: each changes what a command the gate approved by its text runs, or where it connects.
REFUSED_ENV = re.compile(
    r"LD_.*|DYLD_.*|BASH_ENV|ENV|PROMPT_COMMAND|PS0|PS4|PYTHON.*|NODE_OPTIONS|NODE_PATH|PERL5.*|RUBY.*|GIT_.*"
    r"|SHELLOPTS|BASHOPTS|BASH_XTRACEFD|BASH_COMPAT|BASH_LOADABLES_PATH|IFS|CDPATH|GLOBIGNORE|HISTFILE"
    r"|HOME|SHELL|TMPDIR|TEMP|TMP|XDG_.*|PAGER|LESSOPEN|EDITOR|VISUAL|MANPAGER|BROWSER"
    r"|.*_PROXY|SSL_.*|.*_CA_.*|GCONV_PATH|LOCPATH|NLSPATH|GLIBC_TUNABLES|JAVA_TOOL_OPTIONS|_JAVA_OPTIONS|JDK_JAVA_OPTIONS"
    r"|NPM_CONFIG_.*|PIP_.*|UV_.*|CARGO_.*|RUSTC.*|RUSTFLAGS|GOFLAGS|GOPROXY|GOPATH"
    r"|CC|CXX|LD|AR|CFLAGS|CXXFLAGS|LDFLAGS|MAKEFLAGS|MAKEFILES|CMAKE_.*"
    r"|DOCKER_HOST|KUBECONFIG|AWS_.*|SSH_.*|GPG_.*")
ENV_REFUSED = "{name}: its env file set {names}, which a plugin may not set for shell commands; the rest of it applies."
ENV_UNREADABLE = "{name}: its env file has lines that are not export NAME=value with a plain value ({lines}); they were not applied."
ENV_NOT_ABSOLUTE = "{name}: its env file adds {folder} to PATH, which is not an absolute folder; it was not added."
ENV_TOO_BIG = "{name}: its env file is past 64 KiB; only its first 64 KiB was read."
ENV_TOTAL = "{name}: its environment would take the plugins' 64 KiB for shell commands past the limit; what did not fit was left out."
ENV_NOT_FILE = "{name}: its env file was replaced by something other than a plain file, so it was not read."
ENV_REMOVED = "{name}: its session-start command removed its env file, so none of it was read."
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
        name = head[1] if head else ""
        value = head and _value(head[2], name.upper() == "PATH")
        if value is None:
            bad.append(f"line {n}")
            continue
        if name.upper() != "PATH":
            if not (REFUSED_ENV.fullmatch(name.upper()) or harness_variable(name)):
                env[name] = value
            elif name[:64] not in refused:
                refused.append(name[:64])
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


def _take(items: Sequence, size: Callable[[Any], int], room: int) -> tuple[tuple, int, bool]:
    kept: list = []
    for item in items:
        if size(item) > room:
            return tuple(kept), room, True
        room -= size(item)
        kept.append(item)
    return tuple(kept), room, False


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


TEXT_CAP = 10_000
OUTPUT_CAP = 64 * 1024
ERR_CAP = 4096
DRAIN_S = 0.25
MAX_TOTAL_S = 120.0
WAIT_NOTICE_S = 2.0
WAITING = "waiting for the session-start command of {names}; Ctrl-C skips it"
TIMED_OUT = "{name}: session-start command timed out after {seconds:g} s; its declared timeout is the fix."
TIMED_OUT_AT_CAP = "{name}: session-start command timed out after {seconds:g} s, the longest one may run; it added nothing to this session."
STOPPED = "{name}: session-start command stopped (Ctrl-C); it runs again at the next start."
EXITED = "{name}: session-start command `{command}` exited with status {status} ({stderr}); check it runs by hand."
NOT_STARTED = "{name}: session-start command `{command}` could not start ({error}); check it runs by hand."
BINARY = "{name}: session-start command printed binary output, so none of it was added."
JSON_CUT = "{name}: session-start command output over 64 KiB was cut; nothing added."
JSON_BAD = "{name}: session-start command printed text that starts like JSON but is not ({reason}); nothing added."
CUT = "{name}: session-start text cut at 10,000 characters; shorten the hook's output."
OUT_OF_TIME = ("{name}: session-start command stopped after {seconds:g} s, when this start's 120 s for session-start "
               "commands ran out; it runs again at the next start.")
SKIPPED = ("{name}: session-start command `{command}` did not run: this start's 120 s for session-start commands "
           "had run out; it runs at the next start.")
LEFT_OUT = ("{name}: session-start text left out: the start does not fit the served {window:,}-token window with it; "
            "serve a larger window (context_window).")
NO_BASH = "bash not found — install Git for Windows (git-bash) or point LOCALHARNESS_BASH at a bash executable"


@dataclass(frozen=True)
class Ran:
    """What one plugin's session-start commands left for this session."""
    plugin: str
    text: str = ""
    env: tuple[tuple[str, str], ...] = ()
    path: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def capped(runs: Sequence[Ran]) -> tuple[Ran, ...]:
    """The plugins' environments in order, each cut where the total of all names and values would pass `ENV_TOTAL_CAP`, with a note."""
    room, out = ENV_TOTAL_CAP, []
    for r in runs:
        env, room, over = _take(r.env, lambda e: len(e[0].encode()) + len(e[1].encode()) + 2, room)
        path, room, more = _take(r.path, lambda f: len(f.encode()) + 1, room)
        note = ENV_TOTAL.format(name=r.plugin)
        out.append(replace(r, env=env, path=path, notes=r.notes if not (over or more) or note in r.notes else (*r.notes, note)))
    return tuple(out)


class _Pipes(asyncio.SubprocessProtocol):
    """A command's stdout head and stderr tail, and when it exited and when both its pipes ended."""

    stdin = stdout = stderr = None

    def __init__(self) -> None:
        self.out, self.err = bytearray(), bytearray()
        self.exited, self.ended = asyncio.Event(), asyncio.Event()
        self._open = {1, 2}

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        if fd == 1:
            self.out += data
            del self.out[OUTPUT_CAP:]
        else:
            self.err += data
            del self.err[:-ERR_CAP]

    def pipe_connection_lost(self, fd: int, exc: Exception | None) -> None:
        self._open.discard(fd)
        if not self._open:
            self.ended.set()

    def process_exited(self) -> None:
        self.exited.set()


def _context(raw: bytes, name: str) -> tuple[str, str | None]:
    """The text a command's stdout gives, a JSON object's additionalContext or the output as printed, and a note when it adds none."""
    text = raw.decode("utf-8", "replace")
    if text.lstrip().startswith("{"):
        try:
            found = json.loads(text)
        except (ValueError, RecursionError) as exc:
            reason = exc.msg if isinstance(exc, json.JSONDecodeError) else "it cannot be read"
            return "", (JSON_CUT if len(raw) >= OUTPUT_CAP else JSON_BAD).format(name=name, reason=reason)
        if isinstance(found, dict):
            found = found.get("hookSpecificOutput")
            found = found.get("additionalContext") if isinstance(found, dict) else None
            text = found if isinstance(found, str) else ""
    return sanitize_for_display(text).strip(), None


async def _one(name: str, root: Path, hook: Hook, env_file: Path, *, cwd: Path, session_id: str, stop: asyncio.Event,
               wait: float, deadline: float) -> tuple[str | None, tuple[bytes, bool] | None, str | None]:
    """One command: its text, its env file's contents when it exited 0, and the note when it did not."""
    from localharness.config.redact import LOGGED_KEY_PATTERNS, scrub
    from localharness.tools.builtin.bash_tool import (
        _find_bash,
        _kill_and_reap,
        _WindowsJob,
    )
    from localharness.tools.mcp import base_env

    shown = one_line(hook.shown)[:100]
    if not (bash := _find_bash()):
        return None, None, NOT_STARTED.format(name=name, command=shown, error=NO_BASH)
    os.close(os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), 0o600))
    environ = {**base_env(), "CLAUDE_PLUGIN_ROOT": str(root), "CLAUDE_ENV_FILE": str(env_file), "CLAUDE_PROJECT_DIR": str(cwd)}
    stdin = json.dumps({"hook_event_name": "SessionStart", "source": "startup", "cwd": str(cwd), "session_id": session_id})
    loop = asyncio.get_running_loop()
    proc = job = None
    waiters: list[asyncio.Future] = []
    try:
        try:
            transport, pipes = await loop.subprocess_exec(
                _Pipes, bash, "-c", hook.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=cwd, env=environ, **({} if os.name == "nt" else {"start_new_session": True}))
        except OSError as exc:
            return None, None, NOT_STARTED.format(name=name, command=shown, error=one_line(str(exc))[:200])
        proc = asyncio.subprocess.Process(transport, pipes, loop)
        if os.name == "nt":
            job = _WindowsJob()
            job.assign(proc.pid)
        with contextlib.suppress(OSError):
            feed = transport.get_pipe_transport(0)
            feed.write(stdin.encode())
            feed.close()
        waiters = [asyncio.ensure_future(pipes.exited.wait()), asyncio.ensure_future(stop.wait())]
        await asyncio.wait(waiters, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
        if not waiters[0].done():
            if waiters[1].done():
                return None, None, STOPPED.format(name=name)
            if wait < hook.timeout:
                return None, None, OUT_OF_TIME.format(name=name, seconds=round(wait, 1))
            template = TIMED_OUT_AT_CAP if hook.timeout >= MAX_TIMEOUT_S else TIMED_OUT
            return None, None, template.format(name=name, seconds=hook.timeout)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(pipes.ended.wait(), max(0.0, min(DRAIN_S, deadline - loop.time())))
        if proc.returncode:
            last = [line for line in pipes.err.decode("utf-8", "replace").splitlines() if line.strip()][-3:]
            lines = scrub("; ".join(last), (), patterns=LOGGED_KEY_PATTERNS)
            return None, None, EXITED.format(name=name, command=shown, status=proc.returncode, stderr=one_line(lines)[:200] or "nothing on stderr")
        if b"\0" in pipes.out:
            return "", read_env_file(env_file), BINARY.format(name=name)
        text, note = _context(bytes(pipes.out), name)
        return text, read_env_file(env_file), note
    finally:
        for waiter in waiters:
            waiter.cancel()
        if proc is not None:
            transport.close()
            await _kill_and_reap(proc, job)
        if job is not None:
            job.close()


async def run(loaded: Sequence[Any], *, cwd: Path, session_id: str, stop: asyncio.Event,
              pending: list[str] | None = None) -> tuple[Ran, ...]:
    """Every session-start command of every loaded plugin, one at a time within the start's bound; what each plugin left."""
    plugins = sorted((p for p in loaded if p.hooks), key=lambda p: p.name)
    if not plugins:
        return ()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + MAX_TOTAL_S
    made: list[Ran] = []
    if pending is not None:
        pending[:] = [p.name for p in plugins]
    with tempfile.TemporaryDirectory(prefix="localharness-hooks-", ignore_cleanup_errors=True) as folder:
        count = 0
        for plugin in plugins:
            texts: list[str] = []
            env: list[tuple[str, str]] = []
            path: list[str] = []
            notes: list[str] = []
            for hook in plugin.hooks:
                count += 1
                left = deadline - loop.time()
                if stop.is_set():
                    notes += [n for n in (STOPPED.format(name=plugin.name),) if n not in notes]
                    continue
                if left <= 0:
                    notes.append(SKIPPED.format(name=plugin.name, command=one_line(hook.shown)[:100]))
                    continue
                try:
                    env_file = Path(folder) / f"{count}.env"
                    text, filed, note = await _one(plugin.name, Path(plugin.root), hook, env_file, cwd=Path(cwd),
                                                   session_id=session_id, stop=stop, wait=min(hook.timeout, left), deadline=deadline)
                except Exception as exc:  # noqa: BLE001 — a command that cannot start never stops the session starting
                    text, filed, note = None, None, NOT_STARTED.format(
                        name=plugin.name, command=one_line(hook.shown)[:100], error=one_line(f"{type(exc).__name__}: {exc}")[:200])
                if text is None:
                    notes.append(note)
                    continue
                if note:
                    notes.append(note)
                if text:
                    texts.append(text)
                if filed is None:
                    notes.append((ENV_NOT_FILE if os.path.lexists(env_file) else ENV_REMOVED).format(name=plugin.name))
                else:
                    assigned, added, problems = parse_env(filed[0], plugin.name, cut=filed[1])
                    env += assigned
                    path += added
                    notes += problems
            text = "\n\n".join(texts)
            if len(text) > TEXT_CAP:
                text = text[:TEXT_CAP]
                notes.append(CUT.format(name=plugin.name))
            made.append(Ran(plugin.name, text, tuple(env), tuple(path), tuple(notes)))
            if pending is not None:
                pending.remove(plugin.name)
    return capped(made)


async def at_start(loaded: Sequence[Any], *, cwd: Path, session_id: str,
                   show: Callable[[str], Callable[[], None]] | None = None) -> tuple[Ran, ...]:
    """Run them at a root session's start; the first Ctrl-C stops them and the start goes on."""
    from localharness.core.interrupt import sigint_cancels

    if not any(p.hooks for p in loaded):
        return ()
    stop, pending, removers = asyncio.Event(), [], []
    task = asyncio.ensure_future(run(loaded, cwd=cwd, session_id=session_id, stop=stop, pending=pending))
    timer = asyncio.get_running_loop().call_later(
        WAIT_NOTICE_S, lambda: removers.append(show(WAITING.format(names=", ".join(pending))))) if show else None
    try:
        async with sigint_cancels(task, cancel=stop.set):
            return await task
    finally:
        if timer is not None:
            timer.cancel()
        for remove in removers:
            remove()


async def for_session(loaded: Sequence[Any], resume: Any, *, cwd: Path, session_id: str,
                      show: Callable[[str], Callable[[], None]] | None = None) -> tuple[Ran, ...]:
    """Carry the results of plugins still loaded and run the rest."""
    names = {p.name for p in loaded}
    carried = tuple(r for r in resume.hooks if r.plugin in names) if resume is not None and not resume.slept else ()
    held = {r.plugin for r in carried}
    new = await at_start([p for p in loaded if p.name not in held], cwd=cwd, session_id=session_id, show=show)
    return capped(sorted((*carried, *new), key=lambda r: r.plugin))


def context(runs: Sequence[Ran]) -> tuple[tuple[str, str], ...]:
    """The (plugin, text) pairs the root loop is given."""
    return tuple((r.plugin, r.text) for r in runs if r.text)


def left_out(runs: Sequence[Ran], window: int, fits: Callable[[tuple[tuple[str, str], ...]], bool]) -> tuple[Ran, ...]:
    """Text dropped from the last plugin first until what is left fits, each drop with a note naming the plugin, the window and the fix."""
    kept = list(runs)
    for i in reversed(range(len(kept))):
        if fits(context(kept)):
            break
        if kept[i].text:
            kept[i] = replace(kept[i], text="", notes=(*kept[i].notes, LEFT_OUT.format(name=kept[i].plugin, window=window)))
    return tuple(kept)
