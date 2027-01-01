"""Shared user-path resolution for builtin file tools."""

import ntpath
import os
import posixpath
import re
import tempfile
import unicodedata
from pathlib import Path

from localharness.tools.base import UnsupportedPath


def folded(text: str) -> str:
    """`text` as a disk that ignores letter case and the form of an accent compares it."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", text).casefold())


class FileTooLarge(Exception):
    """A file the person or the model named holds more than one read may bring in."""


def read_user_file(path: str | Path, cap: int) -> bytes:
    """The bytes of a file the person or the model named, links followed (#187).

    `open_regular` refuses a pipe or a device without blocking on it. The read itself stops at `cap`,
    because a file can grow after a size check and a /proc file reports size 0."""
    from localharness.core.private_files import open_regular  # here, so the gate can import this module first

    with os.fdopen(open_regular(path), "rb") as f:
        data = f.read(cap + 1)
    if len(data) > cap:
        raise FileTooLarge(str(path))
    return data


def resolve_user_path(path: str) -> Path:
    """expanduser + resolve, with Windows-only remaps (:func:`git_bash_path`): POSIX-absolute
    `/tmp/...` goes to the OS temp dir instead of `<drive>\\tmp`, and `/c/...` to drive `C:`; a device path or
    a stream name is refused (:func:`user_path`).

    Models and scenario prompts speak POSIX `/tmp`. On Windows, pathlib anchors that at the
    current drive's root while git-bash (the bash_exec interpreter) mounts `/tmp` at %TEMP% —
    so the write tool and bash silently operated on two different trees (observed live: a
    file written to C:\\tmp\\... that `python3 /tmp/...` under bash could never find, three
    identical retry cycles, scenario green only because event counts don't check outcomes).
    Mapping `/tmp` to tempfile.gettempdir() puts every native tool in the one place bash
    already looks. POSIX behavior is unchanged.
    """
    return Path(user_path(path)).expanduser().resolve()


def user_path(path: str) -> str:
    """A file tool's path as Windows spells it (:func:`git_bash_path`), or :class:`UnsupportedPath` when the text
    as typed names a file by another route (:func:`unsupported_reason`)."""
    if (reason := unsupported_reason(path)) is not None:
        raise UnsupportedPath(reason)
    return git_bash_path(path)


_DEVICE_PREFIX = re.compile(r"(?:[\\/]{2,}[?.]|[\\/]+\?\?)[\\/]+")
"""A Windows device path's prefix: `\\\\?\\`, `\\\\.\\`, `//?/`, `//./` and `\\??\\`, with either slash and with more of
them (a bash_exec command reaches Git Bash with each `\\\\` halved)."""


def is_device_path(path: str) -> bool:
    """Whether `path` starts with a device path's prefix; never off Windows, where these are ordinary names."""
    return os.name == "nt" and _DEVICE_PREFIX.match(path) is not None


def unsupported_reason(path: str) -> str | None:
    """Why a file tool refuses `path` as typed, before any mapping, or None. Windows only: a device path
    (`\\\\?\\C:\\...`, `\\\\.\\C:\\...`, `//?/C:/...`, `//./C:/...`) reaches a file by a route the gate's
    reading does not follow, and a `:` after the drive names an NTFS stream (`config.yaml::$DATA` is config.yaml
    itself; `resolve()` drops the name). `C:/...`, drive-relative `C:x` and UNC `//server/share/...` pass."""
    if os.name != "nt":
        return None
    if is_device_path(path):
        return f"device paths are not supported: {path!r}"
    if ":" in ntpath.splitdrive(path)[1]:
        return f"stream names are not supported: {path!r} (a `:` after the drive names an NTFS stream)"
    return None


def without_device_prefix(path: str) -> str:
    """A shell word that names a drive through a device prefix (`//?/C:/x`, `\\\\?\\C:\\x`, `\\??\\C:\\x`,
    `//./C:/x`) read as the plain path after it (`C:/x`): Git Bash opens `//?/C:/x` and `\\??\\C:\\x` as that
    file. Anything else, and any path off Windows, as is."""
    prefix = _DEVICE_PREFIX.match(path) if os.name == "nt" else None
    return path[prefix.end():] if prefix and re.match(r"[A-Za-z]:", path[prefix.end():]) else path


_GIT_BASH_DRIVE = re.compile(r"(?:/proc/cygdrive)?/([A-Za-z])(?=/|$)")


def git_bash_path(path: str) -> str:
    """`path` as Windows spells what git-bash means by it, so the gate judges the file bash and
    the file tools touch: `/tmp/...` is %TEMP%, and every drive is mounted at `/<letter>` and
    `/proc/cygdrive/<letter>` (`/c/Users`, `/C/Users` and `/proc/cygdrive/c/Users` are `C:/Users`).
    A path that starts with `/` is first read as bash reads it: `\\` is `/`, and `.`, `..` and repeated
    slashes fold (`/./c/x`, `/tmp/../c/x` and `/proc/cygdrive//c/x` are `C:/x`); exactly two leading slashes stay UNC.
    Anything else, and any path off Windows, is returned as is."""
    if os.name != "nt" or not path.startswith("/"):
        return path
    posix = posixpath.normpath(path.replace("\\", "/"))
    if posix == "/tmp" or posix.startswith("/tmp/"):
        rest = posix[len("/tmp"):].lstrip("/")
        base = Path(tempfile.gettempdir())
        return str(base / rest) if rest else str(base)
    if drive := _GIT_BASH_DRIVE.match(posix):
        return f"{drive[1].upper()}:/{posix[drive.end() + 1:]}"
    return path


def git_bash_home() -> str | None:
    """On Windows the folder `~` and `$HOME` name in a bash_exec command: Git Bash's HOME when it is set
    (`/d/x` spelled `D:/x`), USERPROFILE only when it is not. None elsewhere, where the shell's `~` is
    Python's. A file tool's `~` stays Python's (:func:`resolve_user_path`), on Windows USERPROFILE."""
    if os.name != "nt":
        return None
    return git_bash_path(os.environ.get("HOME") or os.path.expanduser("~"))
