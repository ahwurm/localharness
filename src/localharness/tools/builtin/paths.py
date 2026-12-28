"""Shared user-path resolution for builtin file tools."""

import os
import posixpath
import re
import tempfile
from pathlib import Path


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
    `/tmp/...` goes to the OS temp dir instead of `<drive>\\tmp`, and `/c/...` to drive `C:`.

    Models and scenario prompts speak POSIX `/tmp`. On Windows, pathlib anchors that at the
    current drive's root while git-bash (the bash_exec interpreter) mounts `/tmp` at %TEMP% —
    so the write tool and bash silently operated on two different trees (observed live: a
    file written to C:\\tmp\\... that `python3 /tmp/...` under bash could never find, three
    identical retry cycles, scenario green only because event counts don't check outcomes).
    Mapping `/tmp` to tempfile.gettempdir() puts every native tool in the one place bash
    already looks. POSIX behavior is unchanged.
    """
    return Path(git_bash_path(path)).expanduser().resolve()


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
