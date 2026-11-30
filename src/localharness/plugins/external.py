"""External plugins: the one walk over a plugin's files that installs, hashes, converts and reports."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import posixpath
import re
import shutil
import stat
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from localharness.config.plugin_sections import CORE_AGENT_KEYS, CORE_HARNESS_KEYS
from localharness.core.private_files import ensure_private_dir
from localharness.core.sanitize import one_line
from localharness.plugins import discovery, plan
from localharness.plugins.api import PLUGIN_NAME_RE
from localharness.plugins.builtin import bundled_plugins
from localharness.plugins.convert import Layout, read_layout

MAX_FILES = 2_000
MAX_DIRS = 2_000
MAX_BYTES = 50 * 1024 * 1024
MAX_DEPTH = 64

LINK = "{} is a symbolic link; a plugin installs only from plain files and folders, so replace the link with what it points to."
NOT_REGULAR = "{} is not a regular file (a pipe, socket or device); remove it from the plugin."
UNREADABLE = "{} could not be read or copied ({}); fix that or remove it."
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
                raise InstallError(f"the plugin is larger than {MAX_BYTES >> 20} MiB; a plugin installs only below that.")
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks), stat.S_IMODE(info.st_mode) & ~_SPECIAL_BITS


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


def _top(folder: Path) -> Any:
    try:
        return _enter(None, str(folder))
    except OSError as exc:
        shown = _shown(str(folder))
        raise InstallError(LINK.format(shown) if exc.errno == errno.ELOOP else f"{shown} is not a folder.") from exc


def _digest(contents: dict[str, bytes], modes: dict[str, int]) -> str:
    digest = hashlib.sha256()
    for rel in sorted(contents):
        digest.update(f"{rel}\0{modes[rel]:o}\0{len(contents[rel])}\0".encode())
        digest.update(contents[rel])
    return "sha256:" + digest.hexdigest()


def walk(root: Path, *, copy_to: Path | None = None) -> Walk:
    """One pass over a plugin's files, by open folder handles so no link is ever followed: copy, cap, hash, read the layout."""
    contents: dict[str, bytes] = {}
    modes: dict[str, int] = {}
    folders = total = 0
    stack: list[list[Any]] = []
    try:
        stack.append([_top(root), None, "", []])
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
            rel = prefix + name
            shown = _shown(rel)
            if _control(rel):
                raise InstallError(f"{shown} has a control character in its name; rename it.")
            try:
                mode = os.stat(_at(src, name), follow_symlinks=False, **_by(src)).st_mode
                if stat.S_ISLNK(mode):
                    raise InstallError(LINK.format(shown))
                if stat.S_ISDIR(mode):
                    if name == ".git":
                        continue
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
                        raise InstallError(f"the plugin holds more than {MAX_FILES:,} files; a plugin installs only below that.")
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
    return Walk(files=files, converted=(), hash=_digest(contents, modes), lines=(), layout=read_layout(root, contents))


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


def _subfolder(named: Path, path: str) -> Path:
    shown = _shown(path)
    rel = posixpath.normpath(path)
    if path.startswith(("/", "\\")) or _DRIVE.match(path) or rel == ".." or rel.startswith("../"):
        raise InstallError(f"--path {shown} leads outside what you named; name a folder inside it.")
    here, walked = named, ""
    for part in (p for p in rel.split("/") if p != "."):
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
    return here


def _name_refusal(name: str, config_dir: Path) -> str | None:
    candidates = [(c.manifest.name, "built in") for c in bundled_plugins()]
    candidates += [(d.name, d.from_label) for d in discovery.discover(config_dir)] + [(name, "external")]
    return plan.name_refusals(candidates, CORE_HARNESS_KEYS | CORE_AGENT_KEYS)[-1]


def install(source: str, *, path: str | None, config_dir: Path) -> tuple[str, Walk]:
    """Copy a plugin from a folder into `<config dir>/external-plugins/<name>/`, running none of its code."""
    named = Path(source).expanduser().resolve()
    if not named.is_dir():
        raise InstallError(f"{_shown(source)} is not a folder.")
    root = _subfolder(named, path) if path is not None else named
    holder = config_dir / discovery.EXTERNAL_DIR_NAME
    try:
        ensure_private_dir(holder)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=holder))
        try:
            found = walk(root, copy_to=staging)
            name = plugin_name(found.layout.name or root.name)
            if (why := _name_refusal(name, config_dir)) is not None:
                raise InstallError(f"{name}: {why}")
            old = holder / (".old-" + staging.name.removeprefix(".staging-"))
            if os.path.lexists(holder / name):
                os.rename(holder / name, old)
            os.rename(staging, holder / name)
            _remove(old)
            fd, temp = tempfile.mkstemp(prefix=".source-", dir=holder)
            with os.fdopen(fd, "w", encoding="utf-8") as record:
                json.dump({"source": str(named), "path": path}, record)
            os.replace(temp, holder / f"{name}.source.json")
        finally:
            _remove(staging)
    except OSError as exc:
        raise InstallError(f"could not install into {_shown(str(holder))} ({exc.strerror}); check that it is writable.") from exc
    return name, found
