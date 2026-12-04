"""A non-blocking exclusive lock on one file, held while the returned file stays open."""
from __future__ import annotations

import errno
import os
import re
import stat
from pathlib import Path
from typing import BinaryIO

from localharness.core.private_files import PRIVATE_FILE_MODE, NotRegularFile, open_private_dir

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]

_CONTENDED = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES})
_PID_BYTES = 32
_DIGITS = re.compile(rb"[0-9]{1,10}")


class LockHeld(Exception):
    """Another open file holds the lock; `pid` is what its holder wrote, as digits, for a message only."""

    def __init__(self, pid: str) -> None:
        super().__init__(pid)
        self.pid = pid


def _open(path: Path) -> int:
    if os.name == "nt":
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0)
        return os.open(path, flags, PRIVATE_FILE_MODE)
    dir_fd = open_private_dir(path.parent)
    try:
        flags = (os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOCTTY)
        return os.open(path.name, flags, PRIVATE_FILE_MODE, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def _take(fd: int) -> None:
    if fcntl is not None:
        # flock belongs to the open file description: a second open in this process is refused too,
        # and closing another descriptor of the file does not drop it (a POSIX record lock does both wrong)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        # Windows byte locks are mandatory: the locked byte sits past the pid, where another opener can still read
        os.lseek(fd, _PID_BYTES, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)


def _holder_pid(fd: int) -> str:
    os.lseek(fd, 0, os.SEEK_SET)
    found = _DIGITS.match(os.read(fd, _PID_BYTES))
    return found.group().decode("ascii") if found else "?"


def try_lock(path: Path) -> BinaryIO:
    """Lock `path` without waiting and return the open file that holds it; LockHeld if another does, OSError for any other failure."""
    if fcntl is None and msvcrt is None:
        raise OSError(errno.ENOTSUP, "this platform has no file locking", str(path))
    fd = _open(path)
    try:
        st = os.fstat(fd)
        # taking the lock truncates the file: a hard link planted at the name would truncate what it points to
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise NotRegularFile(errno.EINVAL, "not a regular file with one link", str(path))
        try:
            _take(fd)
        except OSError as exc:
            if exc.errno not in _CONTENDED:
                raise
            raise LockHeld(_holder_pid(fd)) from None
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()}\n".encode())
        return os.fdopen(fd, "r+b", buffering=0)
    except BaseException:
        os.close(fd)
        raise
