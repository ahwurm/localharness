"""External plugins: the one walk over a plugin's files that installs, hashes, converts and reports."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import unicodedata
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

import yaml
from pydantic import ValidationError

from localharness.config import skills as skill_rules
from localharness.config.models import AgentConfig, MCPServerConfig
from localharness.config.plugin_sections import CORE_AGENT_KEYS, CORE_HARNESS_KEYS
from localharness.core.caps import capped
from localharness.core.content import MAX_REFERENCE_BYTES
from localharness.core.private_files import ensure_private_dir
from localharness.core.sanitize import one_line
from localharness.plugins import discovery, hook_runner, plan
from localharness.plugins.api import PLUGIN_NAME_RE
from localharness.plugins.builtin import bundled_plugins
from localharness.plugins.convert import (
    LEFT_OUT, NAME_RULE, PLUGIN_ROOT_VAR, SKILL_DIR_VAR, Layout, PluginAgent, convert_agent, convert_command, fill,
    _frame, hook_commands, map_tools, read_layout, resolve_includes, shaped, with_keys, with_plugin_root)
from localharness.tools.mcp import REFUSED_VAR, UNSET_VAR, VAR_REF, harness_variable, parse_mcp_servers, var_refs

MAX_FILES = 2_000
MAX_DIRS = 2_000
MAX_BYTES = 50 * 1024 * 1024
MAX_AGENTS = 100
MAX_COMMANDS = 400
MAX_DEPTH = 64
HIDDEN_AGENT = "agent {name}: hidden by {holder} of that name."
GIT_PROTOCOLS = "https:ssh"
CLONE_SECONDS = 120
CLONE_BYTES = 256 << 20
CLONE_FILES = 10_000
COUNT_CAP = 100_000
CLONE_ERR_BYTES = 1 << 20

LINK = "{} is a symbolic link; a plugin installs only from plain files and folders, so replace the link with what it points to."
NOT_REGULAR = "{} is not a regular file (a pipe, socket or device); remove it from the plugin."
UNREADABLE = "{} could not be read or copied ({}); fix that or remove it."
GIT_DASH = "a git URL, its host or its user name may not begin with '-'; check the URL."
GIT_USERINFO = ("a git URL with a name or token before '@' is not used, because the source is stored and shown; "
                "use an ssh URL or git's credential helper.")
GIT_MISSING = "git is not installed; install git, or download the plugin and install its folder."
CLONE_SLOW = "{url}: the clone took longer than {seconds} s and was stopped; clone it yourself and install its folder."
CLONE_BIG = ("{url}: the clone grew past {mib} MiB or {files:,} files and was stopped; "
             "clone it yourself, delete what the plugin does not use, and install that folder.")
CUT = "(tests/, docs/ and similar already left out); delete what it does not use, or install one subfolder with --path."
CLONE_NOISY = "{url}: git wrote more than {kib} KiB of messages and was stopped; clone it yourself and install its folder."
CLONE_FAILED = ("{url}: git clone failed ({tail}); check the URL opens in a browser, "
                "or clone it yourself and install its folder.")
_PROXIES = tuple(f"{p}_PROXY" for p in ("HTTP", "HTTPS", "NO", "ALL"))
_GIT_ENV = ("PATH", "HOME", "USERPROFILE", "XDG_CONFIG_HOME", "SYSTEMROOT", "TEMP", "LANG", "LANGUAGE",
            "SSH_AUTH_SOCK", *_PROXIES, *(p.lower() for p in _PROXIES))
_SCP_URL = re.compile(r"([A-Za-z0-9._-]+)@([A-Za-z0-9.-]+):(?!//)\S+")
_DRIVE = re.compile(r"[A-Za-z]:")
_SPECIAL_BITS = stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX
_BY_HANDLE = os.open in os.supports_dir_fd
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIR = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_READ = (os.O_RDONLY | _NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0)
         | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0))
_CREATE = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
           | getattr(os, "O_BINARY", 0))


class InstallError(ValueError):
    """The message is the whole line the person is shown."""


@dataclass(frozen=True)
class Walk:
    files: tuple[tuple[str, int, int], ...]
    converted: tuple[tuple[str, bytes], ...]
    hash: str
    lines: tuple[str, ...]
    layout: Layout
    skills: tuple[str, ...] = ()
    skill_sources: tuple[tuple[str, str], ...] = ()
    servers: tuple[dict, ...] = ()
    hooks: tuple[tuple[str, str], ...] = ()
    agents: tuple[str, ...] = ()
    commands: tuple[str, ...] = ()
    left_out: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Context:
    skills: Mapping[str, str]
    commands: frozenset[str]
    servers: frozenset[str]
    environ: Mapping[str, str]
    agents: Mapping[str, str] = MappingProxyType({})
    plugin_agents: Mapping[str, str] = MappingProxyType({})
    window: int | None = None


def _earlier_names(config_dir: Path, owner: str | None) -> list[str]:
    """The other turned-on plugins that sort before `owner`: the ones whose names win at start."""
    try:
        others = sorted(p.name for p in (Path(config_dir) / discovery.EXTERNAL_DIR_NAME).iterdir()) if owner else ()
    except OSError:
        return []
    return [other for other in others if other < owner and PLUGIN_NAME_RE.fullmatch(other)
            and (machine_record(config_dir, other) or {}).get("enabled") is True]


def _earlier(config_dir: Path, owner: str | None) -> skill_rules.Plugins:
    """The skills of `_earlier_names`, by the folders their last start derived."""
    found: dict[str, tuple[Path, dict[str, Path]]] = {}
    for other in _earlier_names(config_dir, owner):
        skills = Path(config_dir) / discovery.EXTERNAL_DIR_NAME / f"{other}.derived" / "skills"
        with suppress(OSError):
            found[other] = (skills, {entry: skills / entry for entry in os.listdir(skills)})
    return found


def _agent_holders(config_dir: Path, project_root: Path | None, owner: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """The agent names already taken, each with who holds it, and the names an earlier plugin's last start derived."""
    from localharness.config.loader import layer_files
    from localharness.config.paths import WORKSPACE_DIR_NAME, run_only
    from localharness.tools.builtin.agent_tool import BUILTIN_AGENT_NAMES

    holders = dict.fromkeys((*BUILTIN_AGENT_NAMES, "orchestrator"), "the built-in agent")
    holders |= {f.stem: "the machine agent" for f in layer_files(Path(config_dir), "agents")}
    project = Path(project_root) / WORKSPACE_DIR_NAME if project_root is not None else None
    if project is not None and project.is_dir() and not run_only(project):
        holders |= {f.stem: "the project agent" for f in layer_files(project, "agents", contained=True)}
    plugins: dict[str, str] = {}
    for other in _earlier_names(config_dir, owner):
        for f in layer_files(Path(config_dir) / discovery.EXTERNAL_DIR_NAME / f"{other}.derived", "agents", contained=True):
            plugins.setdefault(f.stem, other)
    return holders, plugins


def _window(config_dir: Path) -> int | None:
    """The window the machine's root agent file sets, or None when that file does not load."""
    from localharness.config.loader import ConfigLoader

    try:
        return ConfigLoader(config_dir=Path(config_dir)).load_agent("orchestrator").context.max_context_tokens
    except Exception:  # noqa: BLE001 - a file that does not load only means no window line
        return None


def context_for(config_dir: Path, project_root: Path | None = None, owner: str | None = None, *, priced: bool = True) -> Context:
    """What the machine already has: its skills by origin, agents, harness commands, own MCP servers and environment; with a project root and an owner, what hides the owner's skills and agents at start; `priced` adds the window the fit report prices agents against."""
    from localharness.cli.slash_commands import SLASH_COMMANDS
    from localharness.config import trust

    agents, plugin_agents = _agent_holders(config_dir, project_root, owner)
    return Context(
        skills={s.name: s.origin for s in skill_rules.SkillSet.discover(config_dir, project_root, _earlier(config_dir, owner)).skills},
        commands=frozenset(c.name.lstrip("/") for c in SLASH_COMMANDS),
        servers=frozenset(e["name"] for e in trust.machine_snapshot(config_dir) if e["kind"] == "mcp_server"),
        environ=dict(os.environ), agents=agents, plugin_agents=plugin_agents,
        window=_window(config_dir) if priced else None)


RECORD_KEYS = ("hash", "compared", "source")
CHANGED = "{name} changed since you enabled it; reinstall it or enable it again."
NOT_LOADED = "{name} could not be loaded ({reason}); reinstall it, or run localharness plugins disable {name}."
UNREVIEWED = ("mcp {server}: did not start; you have not reviewed it as part of {name}. "
              "Run localharness plugins enable {name} again to review it.")
DERIVED_FAILED = ("{name}: its derived copy could not be written ({reason}); free space or fix the folder's "
                  "permissions and restart.")


def copy_dir(config_dir: Path, name: str) -> Path:
    return Path(config_dir) / discovery.EXTERNAL_DIR_NAME / name


def source_of(config_dir: Path, name: str) -> dict:
    """What `plugins install` recorded as this plugin's source: {"source": text, "path": text or None}, or {} when unreadable."""
    try:
        fd = os.open(copy_dir(config_dir, name).with_name(f"{name}.source.json"), os.O_RDONLY | _NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as f:
            data = json.loads(f.read(65536))
        source, path = data["source"], data.get("path")
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {"source": source, "path": path} if isinstance(source, str) and (path is None or isinstance(path, str)) else {}


def compared(w: Walk) -> dict:
    """Each hook command and each MCP server's definition, with digests of its env and header values and never the values."""
    from localharness.config.trust import project_server_entry

    return {"hooks": hook_runner.compared_hooks(w.layout.hooks), "servers": [project_server_entry("", s) for s in w.servers]}


def enable_walk(config_dir: Path, name: str, project_root: Path | None = None) -> Walk:
    """The installed copy walked with its fit report: what is shown, hashed and recorded at enable."""
    return walk(copy_dir(config_dir, name), context_for(Path(config_dir), project_root, name))


def record(w: Walk, source: dict) -> dict:
    """The three keys an enable writes beside `<name>.enabled`, all from the one walk that was shown."""
    return {"hash": w.hash, "compared": compared(w), "source": source}


@dataclass(frozen=True)
class Loaded:
    """An enabled external plugin whose copy matched its recorded hash: where its files are and what it holds."""

    name: str
    root: Path
    skills_dir: Path
    skill_sources: Mapping[str, Path]
    servers: tuple[dict, ...]
    notes: tuple[str, ...] = ()
    agents_dir: Path | None = None
    hooks: tuple[hook_runner.Hook, ...] = ()


def unreviewed(name: str, servers: tuple[dict, ...], record: dict) -> tuple[tuple[dict, ...], tuple[str, ...]]:
    """The servers a yes covered, and one line for each that it did not."""
    from localharness.config.trust import project_server_entry

    approved = _items(record.get("compared"), "servers")
    kept = tuple(s for s in servers if project_server_entry("", s) in approved)
    return kept, tuple(UNREVIEWED.format(name=name, server=_name(s["name"])) for s in servers if s not in kept)


def machine_record(config_dir: Path, name: str) -> dict | None:
    """The plugin's section of the machine's own `overrides.yaml`, the one file an enable writes."""
    from localharness.config.overlay import load_overlay, resolve_overlay_path

    try:
        section = load_overlay(resolve_overlay_path(Path(config_dir))).get(name)
    except (OSError, ValueError):
        return None
    return section if isinstance(section, dict) else None


def server_config(server: dict, root: Path) -> MCPServerConfig | str:
    """One plugin server as a config with the installed folder filled in by the host, or why it must not run."""
    filled = with_plugin_root(server, root)
    if isinstance(filled, str):
        return filled
    config = MCPServerConfig.model_validate(filled)
    config._expand = True  # the plugin's own definition: its variables and destinations were in the report the person confirmed
    return config


def _matches(final: Path, converted: tuple[tuple[str, bytes], ...]) -> bool:
    want, seen, stack = dict(converted), set(), [final]
    try:
        while stack:
            for entry in os.scandir(stack.pop()):
                if entry.is_symlink():
                    return False
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                    continue
                rel = Path(entry.path).relative_to(final).as_posix()
                if rel not in want or Path(entry.path).read_bytes() != want[rel]:
                    return False
                seen.add(rel)
    except OSError:
        return False
    return seen == set(want)


def _derive(config_dir: Path, name: str, converted: tuple[tuple[str, bytes], ...]) -> Path:
    """The converted files in `<name>.derived`: left alone when they already match, else built under a unique name and swapped in whole."""
    holder = Path(config_dir) / discovery.EXTERNAL_DIR_NAME
    final = holder / f"{name}.derived"
    if _matches(final, converted):
        return final
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.derived-", dir=holder))
    old = holder / f".old-{staging.name}"
    try:
        os.mkdir(staging / "skills", 0o700)
        for rel, data in converted:
            parts = rel.split("/")
            if any(part in ("", ".", "..") for part in parts):
                raise OSError(errno.EINVAL, "a converted file named outside the copy")
            for i in range(1, len(parts)):
                with suppress(FileExistsError):
                    os.mkdir(staging.joinpath(*parts[:i]), 0o700)
            fd = os.open(staging.joinpath(*parts), _CREATE, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        if _matches(final, converted):
            return final
        with suppress(FileNotFoundError):
            os.rename(final, old)
        try:
            os.rename(staging, final)
        except OSError:
            if _matches(final, converted):
                return final
            raise
        return final
    finally:
        _remove(staging)
        _remove(old)


def not_loaded(name: str, exc: BaseException) -> str:
    return NOT_LOADED.format(name=name, reason=one_line(f"{type(exc).__name__}: {exc}")[:160])


def load(config_dir: Path, name: str, context: Context) -> Loaded | str:
    """The plugin ready to use, or the one line saying why it is not: its copy must hash to what the person enabled."""
    changed = CHANGED.format(name=name)
    record = machine_record(config_dir, name)
    if record is None or not isinstance(record.get("hash"), str) or not record["hash"]:
        return changed
    root = copy_dir(config_dir, name)
    try:
        walked = walk(root, context, expect=record["hash"])
        if walked.hash != record["hash"]:
            return changed
        servers, notes = unreviewed(name, walked.servers, record)
    except Exception as exc:  # noqa: BLE001 - whatever a plugin's files do, it is one plugin that does not load
        return not_loaded(name, exc)
    try:
        derived = _derive(config_dir, name, walked.converted)
    except Exception as exc:  # noqa: BLE001
        return DERIVED_FAILED.format(name=name, reason=getattr(exc, "strerror", None) or type(exc).__name__)
    return Loaded(name, root, derived / "skills", {skill: root / folder for skill, folder in walked.skill_sources},
                  servers, notes, derived / "agents",
                  hooks=hook_runner.plan(walked.layout.hooks, root).runs)


def integrity(config_dir: Path, name: str) -> str | None:
    """The line `load` refuses a plugin with when its copy changed or no hash was recorded, or None when the copy matches."""
    record = machine_record(Path(config_dir), name)
    expected = record.get("hash") if record else None
    try:
        if isinstance(expected, str) and expected and walk(copy_dir(config_dir, name), expect=expected).hash == expected:
            return None
    except Exception as exc:  # noqa: BLE001
        return not_loaded(name, exc)
    return CHANGED.format(name=name)


def _shown(text: str) -> str:
    return one_line(text)[:100]


def _control(text: str) -> bool:
    return any(unicodedata.category(c)[0] == "C" or unicodedata.category(c) in ("Zl", "Zp") for c in text)


def _at(parent: Any, name: str) -> str:
    return name if _BY_HANDLE else os.path.join(parent, name)


def _by(parent: Any) -> dict[str, Any]:
    return {"dir_fd": parent} if _BY_HANDLE else {}


def _enter(parent: Any, name: str) -> Any:
    if not _BY_HANDLE:
        path = name if parent is None else os.path.join(parent, name)
        if stat.S_ISLNK(os.lstat(path).st_mode):
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP))
        return path
    fd = os.open(name, _DIR, **({} if parent is None else {"dir_fd": parent}))
    if not stat.S_ISDIR(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(errno.ENOTDIR, os.strerror(errno.ENOTDIR))
    return fd


def _leave(handle: Any) -> None:
    if _BY_HANDLE and handle is not None:
        os.close(handle)


def _names(handle: Any) -> list[str]:
    with os.scandir(handle) as entries:
        return sorted((e.name for e in entries), reverse=True)


def _read(parent: Any, name: str, shown: str, room: int) -> tuple[bytes, int]:
    fd = os.open(_at(parent, name), _READ, **_by(parent))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise InstallError(NOT_REGULAR.format(shown))
        chunks: list[bytes] = []
        read = 0
        while chunk := os.read(fd, 1 << 16):
            read += len(chunk)
            if read > room:
                raise InstallError(f"the plugin is larger than {MAX_BYTES >> 20} MiB {CUT}")
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks), stat.S_IMODE(info.st_mode) & ~_SPECIAL_BITS


def _open(parent: Any, name: str) -> tuple[Any, Any] | None:
    try:
        handle = _enter(parent, name)
    except OSError:
        return None
    try:
        return handle, os.scandir(handle)
    except OSError:
        _leave(handle)
        return None


def _count(parent: Any, name: str) -> int:
    """The files under a left-out folder, by open handle: nothing is read or followed, and it stops at COUNT_CAP entries."""
    files = seen = 0
    frames = [top] if (top := _open(parent, name)) else []
    try:
        while frames and seen < COUNT_CAP:
            handle, entries = frames[-1]
            entry = None
            with suppress(OSError):
                entry = next(entries, None)
            if entry is None:
                entries.close()
                _leave(handle)
                frames.pop()
                continue
            seen += 1
            folder = False
            with suppress(OSError):
                folder = entry.is_dir(follow_symlinks=False)
            if not folder:
                files += 1
            elif len(frames) < MAX_DEPTH and (child := _open(handle, entry.name)):
                frames.append(child)
    finally:
        for handle, entries in frames:
            entries.close()
            _leave(handle)
    return COUNT_CAP if seen >= COUNT_CAP else files


def _left_line(left_out: tuple[tuple[str, int], ...]) -> tuple[str, ...]:
    parts = [f"{name}/ ({count:,}{'+' if count >= COUNT_CAP else ''}{(' file' if count == 1 else ' files') if i == 0 else ''})"
             for i, (name, count) in enumerate(item for item in left_out if item[1])]
    return (one_line(f"left out, not installed: {', '.join(parts)}."),) if parts else ()


def _write(parent: Any, name: str, data: bytes, mode: int) -> None:
    fd = os.open(_at(parent, name), _CREATE, 0o600, **_by(parent))
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        if hasattr(os, "fchmod"):
            os.fchmod(fd, mode)
    finally:
        os.close(fd)


def _top(folder: Path, parts: tuple[str, ...] = ()) -> Any:
    handle = None
    try:
        handle = _enter(None, str(folder))
        for part in parts:
            inner = _enter(handle, part)
            _leave(handle)
            handle = inner
        return handle
    except OSError as exc:
        _leave(handle)
        shown = _shown(posixpath.join(str(folder), *parts))
        raise InstallError(LINK.format(shown) if exc.errno == errno.ELOOP else f"{shown} is not a folder.") from exc


def _digest(contents: dict[str, bytes], modes: dict[str, int]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(contents):
        digest.update(f"{rel}\0{modes[rel]:o}\0{len(contents[rel])}\0".encode())
        digest.update(contents[rel])
    return "sha256:" + digest.hexdigest()


def _name(text: str) -> str:
    return one_line(text)[:64]


def _skill_folders(layout: Layout, contents: Mapping[str, bytes]) -> list[str]:
    found: list[str] = []
    for base in layout.skills:
        prefix = base + "/" if base else ""
        if prefix + "SKILL.md" in contents:
            found.append(base)
            continue
        found += sorted({k[:-9] for k in contents if k.startswith(prefix) and k.endswith("/SKILL.md")
                         and k[len(prefix):-9] and "/" not in k[len(prefix):-9]})
    return list(dict.fromkeys(found))


def _body(text: str) -> str:
    return "\n".join(_frame(text)[1])


def _text(data: bytes) -> str | None:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None


def _judge(path: Path, text: str | None, basename: str, bundled: frozenset[str]):
    """The skill's name, its derived text, the loader's verdict on it and the tool names with no local tool."""
    if text is None:
        return basename, "", skill_rules._skip(skill_rules.UNREADABLE, path.parent, path=path), []
    front = skill_rules._parse(text)
    chosen = front.get("name") if isinstance(front, dict) else None
    named = isinstance(chosen, str) and chosen.strip() != ""
    name = chosen if named else basename
    keys: dict[str, object] = {}
    dropped: list[str] = []
    if isinstance(front, dict):
        keys = {} if named else {"name": name}
        if front.get("tools") is not None:
            keys["tools"], dropped = map_tools(front["tools"])
        text = with_keys(text, keys) if keys else text
    if len(text.encode()) > MAX_REFERENCE_BYTES:
        return name, text, skill_rules._skip(skill_rules.TOO_LARGE, path.parent, path=path), []
    return name, text, skill_rules.check_text("plugin", name, text, path, bundled), dropped


def _commands(layout: Layout, contents: Mapping[str, bytes]):
    """Each command as (name, its file or "", its text or None when unreadable), or the line saying why it cannot be read."""
    for path in layout.commands:
        if shaped(path):
            yield posixpath.basename(path).removesuffix(".md"), path, _text(contents[path])
        else:
            yield f"command file {_name(path)}: will not run: a file or folder name is {NAME_RULE}; rename it."
    for key, entry in layout.command_map.items():
        entry = entry if isinstance(entry, dict) else {}
        content, source = entry.get("content"), entry.get("source")
        if isinstance(content, str):
            yield key, "", content
        elif isinstance(source, str):
            rel = posixpath.normpath(source)
            if rel.endswith(".md") and rel in contents and shaped(rel):
                yield key, rel, _text(contents[rel])
            else:
                yield f"command {_name(key)}: will not run: its source is not in the plugin."
        else:
            yield f"command {_name(key)}: will not run: its manifest entry has neither content nor source."


_SHELL_LINE = re.compile(r"!`[^`\n]+`")
_POSITIONAL = re.compile(r"\$ARGUMENTS\[\d+\]|(?<![\w$])\$\d")
_UNSUBSTITUTED = "{label} {name}: $ARGUMENTS also appears in {n} file{s} it reads, where nothing substitutes it."
_UNRUN = {
    "its !`…` lines are not run": _SHELL_LINE,
    "positional arguments such as $1 and $ARGUMENTS[0] are left as written": _POSITIONAL}


def _mentions(body: str, path: str) -> bool:
    return path in body and re.search(rf"(?:^|[ @/`'\"(]){re.escape(path)}(?:$|[ `'\")\,.;:])", body, re.M) is not None


def _unsubstituted(label: str, name: str, folder: str, body: str, files: list[str]) -> list[str]:
    """What a kept skill or command reads that leaves $ARGUMENTS as written, or does not run."""
    inside = folder + "/" if label == "skill" and folder else None
    n = sum(_mentions(body, f) or inside is not None and f.startswith(inside) and _mentions(body, f[len(inside):]) for f in files)
    lines = [_UNSUBSTITUTED.format(label=label, name=name, n=n, s="" if n == 1 else "s")] if n else []
    parts = [part for part, pattern in _UNRUN.items() if pattern.search(body)]
    return lines + ([f"{label} {name}: runs differently: {'; '.join(parts)}."] if parts else [])


def _skills(layout: Layout, contents: Mapping[str, bytes], context: Context, owner: str, base: Path):
    bundled = frozenset(n for n, origin in context.skills.items() if origin == "bundled")
    kept: dict[str, str] = {}
    labels: dict[str, str] = {}
    hidden: set[str] = set()
    said: set[str] = set()
    converted: list[tuple[str, bytes]] = []
    notes: dict[str, list[str]] = {"skill": [], "command": []}
    found = dict.fromkeys(notes, 0)
    dropped: dict[str, None] = {}
    reads: list[tuple[str, str, str, str, str]] = []
    over = dict.fromkeys(notes, 0)
    loaded = dict.fromkeys(notes, 0)
    allowing = 0

    def place(label: str, judged: tuple, folder: str, own: str) -> None:
        nonlocal allowing
        name, text, result, tools = judged
        if isinstance(result, skill_rules.Skipped):
            notes[label].append(f"{label} {_name(name)}: will not run: {one_line(result.reason)[:200]}; {result.fix}.")
        elif name in kept:
            if name not in said:
                said.add(name)
                notes[label].append(f"{label} {_name(name)}: will not run: another skill of this plugin has that name; "
                                    f"the one in {_name(kept[name] or '.')} loads.")
        elif name in hidden:
            return
        elif name in context.skills:
            hidden.add(name)
            notes[label].append(f"{label} {_name(name)}: hidden by the {context.skills[name]} skill of that name.")
        elif len(kept) >= skill_rules.MAX_PLUGIN or label == "command" and loaded[label] >= MAX_COMMANDS:
            over[label] += 1
        else:
            loaded[label] += 1
            allowing += isinstance(front := skill_rules._parse(text), dict) and "allowed-tools" in front
            if name in context.commands:
                notes[label].append(f"{label} {name}: /{name} is a harness command, so it loads only as skill('{name}').")
            kept[name], labels[name] = folder, label
            reads.append((label, name, folder, own, _body(text)))
            converted.append((f"skills/{name}/SKILL.md", text.encode()))
            dropped.update(dict.fromkeys(tools))

    def values(folder: str) -> dict[str, str]:
        return {PLUGIN_ROOT_VAR: str(base), SKILL_DIR_VAR: str(base / folder)}

    for folder in _skill_folders(layout, contents):
        found["skill"] += 1
        if not shaped(folder):
            notes["skill"].append(f"skill folder {_name(folder)}: will not run: a folder name is {NAME_RULE}; rename the folder.")
            continue
        text = _text(contents[f"{folder}/SKILL.md" if folder else "SKILL.md"])
        place("skill", _judge(Path(folder) / "SKILL.md", None if text is None else resolve_includes(fill(text, values(folder)), contents, base),
                              posixpath.basename(folder) or owner, bundled), folder, f"{folder}/SKILL.md" if folder else "SKILL.md")
    for item in _commands(layout, contents):
        found["command"] += 1
        if isinstance(item, str):
            notes["command"].append(item)
            continue
        stem, file, text = item
        folder = posixpath.dirname(file)
        made = None if text is None else convert_command(stem, text, values(folder))
        if isinstance(made, str):
            notes["command"].append(f"command {_name(stem)}: will not run: {made}.")
            continue
        place("command", _judge(Path(file or f"{stem}.md"), None if made is None else resolve_includes(made[1], contents, base), stem, bundled), folder, file)
    lines: list[str] = []
    for label in notes:
        count = sum(kind == label for kind in labels.values())
        if found[label]:
            lines.append(f"{label}s ({count}): works." if count else f"{label}s (0): none will load; the lines below say why.")
        lines += notes[label]
    if dropped:
        lines.append(f"skills: {', '.join(capped(list(dropped), 8))} dropped from tool lists (no local tool).")
    if allowing:
        lines.append(f"skills: allowed-tools is ignored; it grants nothing here. {allowing} of {len(kept)} loaded skills carry it.")
    holding = [rel for rel, data in contents.items() if b"$ARGUMENTS" in data]
    for label, name, folder, own, body in reads:
        lines += _unsubstituted(label, name, folder, body, [rel for rel in holding if rel != own])
    for label, cap in (("skill", skill_rules.MAX_PLUGIN), ("command", MAX_COMMANDS)):
        if over[label]:
            lines.append(f"{label}s: only the first {cap} load; {over[label]} more will not run.")
    commands = tuple(name for name, kind in labels.items() if kind == "command")
    return tuple(converted), tuple(kept.items()), tuple(name for name in kept if name not in commands), commands, tuple(lines)


def _agents(layout: Layout, contents: Mapping[str, bytes], context: Context, plugin_root: Path, owner: str):
    from localharness.agent.subagent import UNFIT_AGENT, offline_floor
    from localharness.provider.autosense import window_phrase

    kept: dict[str, tuple[str, PluginAgent]] = {}
    hidden: set[str] = set()
    said: set[str] = set()
    converted: list[tuple[str, bytes]] = []
    notes: list[str] = []
    unfit: set[str] = set()
    over = 0
    for path in layout.agents:
        stem = posixpath.basename(path).removesuffix(".md")
        refused = f"agent {_name(stem)}: will not run: "
        if not shaped(path):
            notes.append(f"agent file {_name(path)}: will not run: a file or folder name is {NAME_RULE}; rename it.")
            continue
        try:
            text = contents[path].decode("utf-8-sig")
        except UnicodeDecodeError:
            notes.append(refused + "it is not UTF-8 text.")
            continue
        agent = convert_agent(stem, text, {PLUGIN_ROOT_VAR: str(plugin_root)})
        if isinstance(agent, str):
            notes.append(f"{refused}{agent}.")
            continue
        name = agent.name
        refused = f"agent {name}: will not run: "
        holder = context.agents.get(name) or (f"plugin {context.plugin_agents[name]}'s agent" if name in context.plugin_agents else None)
        if holder:
            if name not in hidden:
                hidden.add(name)
                notes.append(HIDDEN_AGENT.format(name=name, holder=holder))
            continue
        if name.startswith("mcp-"):
            notes.append(refused + "a name starting mcp- belongs to an MCP server's agent.")
            continue
        try:
            config = AgentConfig.model_validate(agent.config)
        except ValidationError as exc:
            notes.append(f"{refused}it does not make a valid agent: {one_line(exc.errors()[0]['msg'])[:120]}.")
            continue
        if name in kept:
            if name not in said:
                said.add(name)
                notes.append(f"{refused}another agent of this plugin has that name; the one in {_name(kept[name][0])} loads.")
            continue
        if len(kept) >= MAX_AGENTS:
            over += 1
            continue
        kept[name] = (path, agent)
        config._from_plugin = owner
        if context.window is not None and (needed := offline_floor(config)) > context.window:
            unfit.add(name)
            notes.append(UNFIT_AGENT.format(name=name, needed=window_phrase(needed), window=context.window))
        converted.append((f"agents/{name}.yaml", yaml.safe_dump(agent.config, sort_keys=False, allow_unicode=True).encode()))
    found = [agent for name, (_, agent) in kept.items() if name not in unfit]
    ignored = sorted({key for agent in found for key in agent.ignored})
    dropped = sorted({tool for agent in found for tool in agent.dropped})
    web, cannot = sum(agent.lost_web for agent in found), sum(agent.delegates for agent in found)
    parts = [part for part in (
        f"{', '.join(capped(ignored, 8))} ignored" if ignored else "",
        f"{web} lose web tools (they list Bash, Write or Edit)" if web else "",
        f"{', '.join(capped(dropped, 8))} dropped (no local tool)" if dropped else "",
        f"{cannot} cannot delegate (they list Task)" if cannot else "") if part]
    still = [f"{agent.name} still holds {', '.join(capped(list(agent.denied_held), 8))}, which it lists in tools"
             for agent in found if agent.denied_held]
    if still:
        notes.insert(0, f"disallowedTools ignored: {'; '.join(capped(still, 5))}.")
    if not found:
        head = ["agents (0): none will load; the lines below say why."] if layout.agents else []
    else:
        head = [f"agents ({len(found)}): " + (f"runs differently. {'; '.join(parts)}." if parts else "works.")]
    return tuple(converted), tuple(kept), (*head, *notes, *([f"agents: only the first {MAX_AGENTS} load; {over} more will not run."] if over else []))


def _dest(server: dict) -> str:
    if server["transport"] == "stdio":
        return "a local process"
    try:
        host = urlsplit(server["url"]).hostname
    except ValueError:
        host = None
    return _name(host or re.split(r"[?#]", server["url"])[0])


def _joined(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _judge_server(server: dict, context: Context, plugin_root: Path) -> tuple[bool, list[str]]:
    """Whether the server runs now, and its report lines: each shows the command or host that could later run."""
    shown = _name(server["name"])
    refusal = f"mcp {shown}: will not run: "
    filled = with_plugin_root(server, plugin_root)
    if isinstance(filled, str):
        return False, [refusal + filled + "."]
    config = MCPServerConfig(**server)
    refs = var_refs(config)
    for where, var in refs:
        if harness_variable(var):
            return False, [refusal + REFUSED_VAR.format(where=where, var=var)]
    dest = _dest(server)
    names = [var for var in dict.fromkeys(var for _, var in refs) if var != PLUGIN_ROOT_VAR]
    goes = f" {_joined(names)} {'goes' if len(names) == 1 else 'go'} to {dest}." if names else ""
    if server["transport"] == "stdio":
        shows = f" runs a local process: {one_line(shlex.join([filled['command'], *filled.get('args', [])]))[:100]}."
    else:
        shows = "" if names else f" connects to {dest}."
    if server["name"] in context.servers:
        return False, [refusal + f"you already have a server named {shown}; rename yours to keep both." + shows + goes]
    found = [m.groups() for v in (*config.env.values(), *config.headers.values()) for m in VAR_REF.finditer(v.get_secret_value())]
    unset = dict.fromkeys(var for var, default in found if default is None and var != PLUGIN_ROOT_VAR and var not in context.environ)
    if unset:
        return True, ["mcp " + UNSET_VAR.format(name=shown, var=var) + shows + f" It goes to {dest}." for var in unset]
    return True, [f"mcp {shown}: works.{shows}{goes}"]


def _servers(layout: Layout, context: Context, plugin_root: Path) -> tuple[tuple[dict, ...], list[str]]:
    entries: dict[str, dict | str] = {}
    lines: list[str] = []
    for where, text in layout.mcp:
        servers, skipped = parse_mcp_servers(text)
        for name, reason in skipped:
            if name == "" and reason.startswith("not "):
                lines.append(f"mcp: will not run: {_name(where)} is {reason}; fix the file.")
            else:
                entries[name] = reason
        entries.update((server["name"], server) for server in servers)
    running: list[dict] = []
    for name, entry in entries.items():
        if isinstance(entry, str):
            lines.append(f"mcp {_name(name)}: will not run: {entry}.")
            continue
        runs, shown = _judge_server(entry, context, plugin_root)
        running += [entry] if runs else []
        lines += shown
    return tuple(running), lines


def _report(layout: Layout, contents: Mapping[str, bytes], context: Context, plugin_root: Path, owner: str) -> dict[str, Any]:
    """Every report line in its order, and what each component converts to; a later phase's component adds its line here."""
    converted, sources, skills, commands, lines = _skills(layout, contents, context, owner, plugin_root)
    servers, mcp_lines = _servers(layout, context, plugin_root)
    agent_files, agents, agent_lines = _agents(layout, contents, context, plugin_root, owner)
    hooks = hook_commands(layout.hooks)
    hook_lines = hook_runner.report(hook_runner.plan(layout.hooks, plugin_root))
    return {"converted": (*converted, *agent_files), "lines": (*lines, *mcp_lines, *agent_lines, *hook_lines, *layout.unread),
            "servers": servers, "hooks": hooks, "skills": skills, "skill_sources": sources,
            "commands": commands, "agents": agents}


def walk(root: Path, context: Context | None = None, *, copy_to: Path | None = None, plugin_root: Path | None = None,
         owner: str | None = None, expect: str | None = None, parts: tuple[str, ...] = (),
         left_out: tuple[tuple[str, int], ...] = ()) -> Walk:
    """One pass over a plugin's files, by open folder handles so no link is ever followed: copy, cap, hash, read the layout, and with a context convert and report; a hash other than `expect` returns before anything is parsed; `parts` are folders entered below `root` by handle; a copy leaves out the `LEFT_OUT` folders at `root` and counts their files, and `left_out` is what an earlier copy counted, for the report."""
    contents: dict[str, bytes] = {}
    modes: dict[str, int] = {}
    folders = total = 0
    left = list(left_out)
    stack: list[list[Any]] = []
    try:
        stack.append([_top(root, parts), None, "", []])
        stack[0][3] = _names(stack[0][0])
        if copy_to is not None:
            stack[0][1] = _top(copy_to)
        while stack:
            src, dst, prefix, names = stack[-1]
            if not names:
                stack.pop()
                _leave(src)
                _leave(dst)
                continue
            name = names.pop()
            if name == ".git" and copy_to is not None:
                continue
            rel = prefix + name
            shown = _shown(rel)
            if _control(rel):
                raise InstallError(f"{shown} has a control character in its name; rename it.")
            try:
                mode = os.stat(_at(src, name), follow_symlinks=False, **_by(src)).st_mode
                if stat.S_ISLNK(mode):
                    raise InstallError(LINK.format(shown))
                if stat.S_ISDIR(mode) and copy_to is not None and not prefix and name in LEFT_OUT:
                    left.append((name, _count(src, name)))
                elif stat.S_ISDIR(mode):
                    folders += 1
                    if folders > MAX_DIRS:
                        raise InstallError(f"the plugin holds more than {MAX_DIRS:,} folders; a plugin installs only below that.")
                    if len(stack) > MAX_DEPTH:
                        raise InstallError(f"the plugin nests folders more than {MAX_DEPTH} deep; a plugin installs only below that.")
                    frame = [_enter(src, name), None, rel + "/", []]
                    stack.append(frame)
                    frame[3] = _names(frame[0])
                    if dst is not None:
                        os.mkdir(_at(dst, name), 0o700, **_by(dst))
                        frame[1] = _enter(dst, name)
                elif stat.S_ISREG(mode):
                    if len(contents) >= MAX_FILES:
                        raise InstallError(f"the plugin holds more than {MAX_FILES:,} files {CUT}")
                    contents[rel], modes[rel] = _read(src, name, shown, MAX_BYTES - total)
                    total += len(contents[rel])
                    if dst is not None:
                        _write(dst, name, contents[rel], modes[rel])
                else:
                    raise InstallError(NOT_REGULAR.format(shown))
            except OSError as exc:
                raise InstallError(LINK.format(shown) if exc.errno == errno.ELOOP else UNREADABLE.format(shown, exc.strerror)) from exc
    finally:
        for src, dst, *_ in stack:
            _leave(src)
            _leave(dst)
    files = tuple((rel, modes[rel], len(contents[rel])) for rel in sorted(contents))
    digest = _digest(contents, modes)
    if expect is not None and digest != expect:
        return Walk(files=files, hash=digest, layout=Layout(None, (), (), {}, (), (), (), ()), converted=(), lines=())
    try:
        layout = read_layout(root, contents)
        report = {"converted": (), "lines": ()} if context is None else _report(
            layout, contents, context, plugin_root or root, layout.name or owner or root.name)
    except RecursionError:
        raise InstallError("a file of the plugin nests data too deeply to be read; fix or remove it.") from None
    lines = (*report["lines"], *_left_line(tuple(left))) if context is not None else ()
    return Walk(files=files, hash=digest, layout=layout, **{**report, "lines": lines}, left_out=tuple(left))


def plugin_name(raw: str) -> str:
    """The name a plugin's author chose, lower-cased, or the line saying why it cannot be one."""
    name = raw.strip().lower()
    if not PLUGIN_NAME_RE.fullmatch(name):
        raise InstallError(f"'{_shown(raw)}' is not a valid plugin name (a lower-case letter, then up to 63 "
                           "lower-case letters, digits, '_' or '-'); give the plugin a manifest name that is.")
    return name


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


_LEFTOVER = re.compile(r"\.(staging-|clone-|old-|source-)|\.[a-z0-9_-]+\.derived-")


def _sweep(holder: Path) -> None:
    """Remove what a killed install or start left under `holder`, once it is older than a few minutes."""
    discovery.recover_swaps(holder)
    for entry in holder.iterdir():
        if _LEFTOVER.match(entry.name) and discovery.stale(entry):
            _remove(entry)


def _subfolder(named: Path, path: str) -> tuple[Path, tuple[str, ...]]:
    shown = _shown(path)
    rel = posixpath.normpath(path)
    if path.startswith(("/", "\\")) or _DRIVE.match(path) or rel == ".." or rel.startswith("../"):
        raise InstallError(f"--path {shown} leads outside what you named; name a folder inside it.")
    here, walked = named, ""
    parts = tuple(p for p in rel.split("/") if p != ".")
    for part in parts:
        here, walked = here / part, f"{walked}{part}"
        try:
            mode = os.lstat(here).st_mode
        except OSError:
            raise InstallError(f"--path {shown} is not a folder in what you named; name a folder inside it.") from None
        if stat.S_ISLNK(mode):
            raise InstallError(LINK.format(_shown(walked)))
        if not stat.S_ISDIR(mode):
            raise InstallError(f"--path {shown} is not a folder in what you named; name a folder inside it.")
        walked += "/"
    return here, parts


def _name_refusal(name: str, config_dir: Path) -> str | None:
    candidates = [(c.manifest.name, "built in") for c in bundled_plugins()]
    candidates += [(d.name, d.from_label) for d in discovery.discover(config_dir) if d.source != "external"]
    candidates.append((name, "external"))
    return plan.name_refusals(candidates, CORE_HARNESS_KEYS | CORE_AGENT_KEYS)[-1]


def is_git_url(text: str) -> bool:
    """An https or ssh URL, or the scp form `user@host:path`."""
    return text.startswith(("https://", "ssh://")) or _SCP_URL.fullmatch(text) is not None


def _check_url(url: str) -> None:
    try:
        if url.startswith(("https://", "ssh://")):
            parts = urlsplit(url)
            user, host = parts.username, parts.hostname
            userinfo = parts.password is not None or (parts.scheme == "https" and "@" in parts.netloc)
        else:
            user, host = _SCP_URL.fullmatch(url).group(1, 2)  # type: ignore[union-attr]
            userinfo = False
    except ValueError:
        raise InstallError(f"{_shown(url)} is not a folder.") from None
    if (user or "").startswith("-") or (host or "").startswith("-"):
        raise InstallError(GIT_DASH)
    if userinfo:
        raise InstallError(GIT_USERINFO)


def _repo_name(url: str) -> str:
    last = posixpath.basename((urlsplit(url).path if url.startswith(("https://", "ssh://")) else url.split(":", 1)[1]).rstrip("/"))
    return last.removesuffix(".git")


def clone_argv(url: str, dest: Path) -> list[str]:
    return ["git", "-c", "core.hooksPath=/dev/null", "clone", "--depth", "1", "--single-branch",
            "--no-recurse-submodules", "--", url, str(dest)]


def clone_env() -> dict[str, str]:
    # an inherited GIT_* variable can re-point what git reads or runs, and nothing of the harness's own environment is git's business
    kept = {k: v for k, v in os.environ.items() if k in _GIT_ENV or k.startswith("LC_")}
    return kept | {"GIT_ALLOW_PROTOCOL": GIT_PROTOCOLS, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}


def _grown(dest: Path) -> tuple[int, int]:
    size = files = 0
    stack = [(str(dest), False)]
    while stack:
        here, in_git = stack.pop()
        with suppress(OSError), os.scandir(here) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    stack.append((entry.path, in_git or entry.name == ".git"))
                else:
                    size += info.st_size
                    files += not in_git
    return size, files


def _stop(proc: Any) -> None:
    if proc.poll() is not None:
        return
    if os.name == "posix":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:
        proc.kill()
    proc.wait()


def _await(proc: Any, dest: Path, shown: str, err: Any) -> None:
    start = time.monotonic()
    while True:
        done = proc.poll() is not None
        if os.fstat(err.fileno()).st_size > CLONE_ERR_BYTES:
            raise InstallError(CLONE_NOISY.format(url=shown, kib=CLONE_ERR_BYTES >> 10))
        size, files = _grown(dest)
        if size > CLONE_BYTES or files > CLONE_FILES:
            raise InstallError(CLONE_BIG.format(url=shown, mib=CLONE_BYTES >> 20, files=CLONE_FILES))
        if done:
            return
        if time.monotonic() - start > CLONE_SECONDS:
            raise InstallError(CLONE_SLOW.format(url=shown, seconds=CLONE_SECONDS))
        time.sleep(0.25)


def _tail(err: Any) -> str:
    from localharness.provider.server import strip_url_credentials  # pulls httpx: only on a failure

    err.seek(0, os.SEEK_END)
    err.seek(max(0, err.tell() - 4096))
    lines = [line for line in err.read().decode("utf-8", "replace").splitlines() if line.strip()]
    return strip_url_credentials(one_line(lines[-1]) if lines else "no message")[:200]


def clone(url: str, parent: Path) -> Path:
    """`git clone` of `url` into a new `.clone-*` folder under `parent`: no hooks, no submodules, https and ssh only."""
    if shutil.which("git") is None:
        raise InstallError(GIT_MISSING)
    shown = one_line(url)[:200]
    work = Path(tempfile.mkdtemp(prefix=".clone-", dir=parent))
    dest = work / "repo"
    try:
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(clone_argv(url, dest), env=clone_env(), cwd=work, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=err, start_new_session=os.name == "posix")
            try:
                _await(proc, dest, shown, err)
            except BaseException:
                _stop(proc)
                raise
            if proc.returncode != 0:
                raise InstallError(CLONE_FAILED.format(url=shown, tail=_tail(err)))
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return dest


@dataclass(frozen=True)
class Staged:
    """A plugin copied and walked but not yet put in place: `walk` is what the person is shown, hashed and recorded."""

    name: str
    walk: Walk
    folder: Path
    source: dict


def stage(source: str, *, path: str | None, config_dir: Path, project_root: Path | None = None) -> Staged:
    """Copy a plugin from a folder or git URL into a `.staging-*` folder and walk it as the folder it will become, running none of its code."""
    if source.startswith("-"):
        raise InstallError(GIT_DASH)
    git = is_git_url(source)
    if git:
        _check_url(source)
    else:
        named = Path(source).expanduser().resolve()
        if not named.is_dir():
            raise InstallError(f"{_shown(source)} is not a folder.")
        root, parts = _subfolder(named, path) if path is not None else (named, ())
    holder = config_dir / discovery.EXTERNAL_DIR_NAME
    work: Path | None = None
    try:
        ensure_private_dir(holder)
        _sweep(holder)
        if git:
            named = clone(source, holder)
            work = named.parent
            root, parts = _subfolder(named, path) if path is not None else (named, ())
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=holder))
        try:
            copied = walk(named, copy_to=staging, parts=parts)
            name = plugin_name(copied.layout.name or (_repo_name(source) if git and root == named else root.name))
            if (why := _name_refusal(name, config_dir)) is not None:
                raise InstallError(f"{name}: {why}")
            shown = walk(staging, context_for(config_dir, project_root, name), plugin_root=holder / name, owner=name,
                         left_out=copied.left_out)
        except BaseException:
            _remove(staging)
            raise
    except OSError as exc:
        raise InstallError(f"could not install into {_shown(str(holder))} ({exc.strerror}); check that it is writable.") from exc
    finally:
        if work is not None:
            _remove(work)
    return Staged(name, shown, staging, {"source": source if git else str(named), "path": path})


def commit(staged: Staged) -> None:
    """Put the staged copy in place of any installed one and record where it came from."""
    holder = staged.folder.parent
    final = holder / staged.name
    old = holder / f".old-{staged.name}.{staged.folder.name.removeprefix('.staging-')}"
    try:
        if os.path.lexists(final):
            os.rename(final, old)
        try:
            os.rename(staged.folder, final)
        except OSError:
            if os.path.lexists(old) and not os.path.lexists(final):
                os.rename(old, final)
            raise
        _remove(old)
        fd, temp = tempfile.mkstemp(prefix=".source-", dir=holder)
        with os.fdopen(fd, "w", encoding="utf-8") as record:
            json.dump(staged.source, record)
        os.replace(temp, holder / f"{staged.name}.source.json")
    except OSError as exc:
        raise InstallError(f"could not install into {_shown(str(holder))} ({exc.strerror}); check that it is writable.") from exc
    finally:
        _remove(staged.folder)


def discard(staged: Staged) -> None:
    _remove(staged.folder)


def install(source: str, *, path: str | None, config_dir: Path) -> tuple[str, Walk]:
    """Copy a plugin from a folder or git URL into `<config dir>/external-plugins/<name>/`, running none of its code."""
    staged = stage(source, path=path, config_dir=config_dir)
    commit(staged)
    return staged.name, staged.walk


def _items(compared_set: Any, key: str) -> list:
    value = compared_set.get(key) if isinstance(compared_set, dict) else None
    return value if isinstance(value, list) else []


def _listed(value: Any) -> str:
    return shlex.join(map(str, value)) if isinstance(value, list) else str(value or "")


def _server_changes(old: dict, new: dict) -> str:
    parts = [f"{key} {_shown(_listed(old.get(key)))} -> {_shown(_listed(new.get(key)))}"
             for key in ("command", "args", "url", "transport") if old.get(key) != new.get(key)]
    return ", ".join(parts + [f"{key} changed" for key in ("env", "headers") if old.get(key) != new.get(key)])


def _source_text(source: Any) -> str:
    from localharness.provider.server import strip_url_credentials  # pulls httpx: only when a source changed

    where = source.get("source") if isinstance(source, dict) else None
    path = source.get("path") if isinstance(source, dict) else None
    text = strip_url_credentials(re.split(r"[?#]", str(where or ""))[0])
    return _shown(text) + (f" (path {_shown(str(path))})" if path else "")


def diff_line(name: str, record: dict, staged_compared: dict, staged_source: dict) -> str | None:
    """What differs between the compared set and source recorded at enable and the staged ones, as one line, or None."""
    def hooks(c: Any) -> dict[tuple[str, str, str], Any]:
        return {(str(h[0]), str(h[1]), str(h[3]) if len(h) > 3 else ""): h[2] if len(h) > 2 else None
                for h in _items(c, "hooks") if isinstance(h, (list, tuple)) and len(h) >= 2}

    def named(h: tuple[str, str, str]) -> str:
        return _shown(h[1]) + (f" with matcher {_shown(h[2])}" if h[2] else "")

    def seconds(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def servers(c: Any) -> dict[str, dict]:
        return {str(s.get("name")): s for s in _items(c, "servers") if isinstance(s, dict)}

    before, after = hooks(record.get("compared")), hooks(staged_compared)
    old, new = servers(record.get("compared")), servers(staged_compared)
    parts = [f"new hook command {named(h)}" for h in after if h not in before]
    parts += [f"hook command {named(h)} removed" for h in before if h not in after]
    parts += [f"hook command {named(h)} timeout {before[h]:g} s -> {after[h]:g} s"
              for h in after if h in before and seconds(before[h]) and seconds(after[h]) and before[h] != after[h]]
    parts += [f"new server {_shown(n)}" for n in new if n not in old]
    parts += [f"server {_shown(n)} changed: {what}" for n, s in new.items() if n in old and (what := _server_changes(old[n], s))]
    parts += [f"server {_shown(n)} removed" for n in old if n not in new]
    if record.get("source") != staged_source:
        parts.append(f"source changed to {_source_text(staged_source)}")
    return f"{name}: " + "; ".join(parts) if parts else None
