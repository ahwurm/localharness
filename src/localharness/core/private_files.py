"""Owner-only files and directories, from the moment they exist — best effort.

A link at a file's name is dealt with by what the file is for: an append or a truncating write refuses it
(`private_opener`, `write_private_bytes`, `PrivateFileHandler`), a read refuses it (`read_capped`,
`read_capped_text`, and `open_regular(nofollow=True)` where a read streams), a whole-file rewrite replaces it
(`atomic_write_text`) unless the rewrite keeps part of what the file held, in which case the refused read
leaves it as it is (MEMORY.md), a file a library opens by name is checked first (`is_symlink()`, refused with
`link_refusal`), and only config a person authored is written through one (`follow_links=True`). A read's cap
is `MAX_REFERENCE_BYTES` for text bound for the prompt and `READ_CAP` for anything else the harness reads back.

The config directory holds keys, the phone token, grants, the trust store and every session log, so
it is 0700 and the files in it are 0600. Creating with the mode (never write-then-chmod) leaves no
moment in which another account on the machine could read a file. Best effort everywhere: a
filesystem that cannot express modes (Windows, some mounts), a read-only mount, or a directory
another account owns is left as it is and the call raises nothing — tightening a file must never
stop the harness from working (orchestrator ruling R16); doctor reports what is still open."""
from __future__ import annotations

import errno
import logging
import os
import re
import secrets
import shutil
import stat
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import grp
    import pwd
except ImportError:
    grp = pwd = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

PRIVATE_FILE_MODE = 0o600
PRIVATE_DIR_MODE = 0o700
OPEN_TO_OTHERS = 0o077  # any permission bit for the group or for other accounts


class NotRegularFile(OSError):
    """The path names something other than a regular file (a FIFO, a device, a directory)."""


_LINK_REMEDY = "remove the link, or link the folder instead"


def link_refusal(path: str | os.PathLike[str], effect: str = "", remedy: str = _LINK_REMEDY) -> str:
    """The sentence for a refused link: the path (what happened), `effect` (what it costs, starting ", so"), `remedy` (what to do)."""
    return f"{path} is a link and is not followed{effect}; {remedy}"


class LinkRefused(OSError):
    """A link sits at a file name the harness will not follow; `str()` is the sentence a person reads."""

    def __init__(self, path: str | os.PathLike[str], effect: str = "", remedy: str = _LINK_REMEDY) -> None:
        super().__init__(errno.ELOOP, link_refusal(path, effect, remedy), str(path))

    def __str__(self) -> str:
        return self.strerror


_said: set[str] = set()


def say_once(message: str) -> None:
    (log.debug if message in _said else log.warning)("%s", message)
    _said.add(message)


def open_regular(path: str | os.PathLike[str], *, dir_fd: int | None = None, nofollow: bool = False) -> int:
    """The one opener for a file the harness will READ and whose type it does not trust.

    A plain `open()` on a FIFO blocks before any check can run, and a symlink to a device hands back
    a stream with no end. `O_NONBLOCK` makes the open of a FIFO return at once (a regular file
    ignores the flag, so reads stay ordinary), `O_NOCTTY` keeps a terminal device from becoming the
    controlling terminal, and `fstat` on the descriptor — not a `stat` of the name, which could be
    swapped between the check and the open — decides: anything but a regular file is closed and
    refused with `NotRegularFile`. Callers wrap the returned descriptor with `os.fdopen(fd, "rb")`.
    A missing or unreadable path raises its own OSError, left as it is.

    With `dir_fd` the path is a name inside that directory and the open adds `O_NOFOLLOW`, so a link
    planted at the name is refused (ELOOP) rather than followed. `nofollow` does the same for a plain
    path: the last name is not followed, a link in a folder above it still is."""
    if os.name == "nt":  # no FIFOs, no controlling terminal: only the type check below applies
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    else:
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC
    if dir_fd is not None or nofollow:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, dir_fd=dir_fd)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise NotRegularFile(errno.EINVAL, "not a regular file", str(path))
    return fd


def open_private_dir(path: str | os.PathLike[str], *, create: bool = True) -> int:
    """A descriptor for the directory `path`, opened `O_DIRECTORY | O_NOFOLLOW`: a symlink at `path`
    is refused (ELOOP), never followed. With `create` a missing directory is made 0700 first
    (missing parents at the default mode). ELOOP, ENOTDIR and ENOENT propagate as OSError for the
    caller to read as "no directory"."""
    if create:
        try:
            Path(path).mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
        except FileExistsError:  # a non-directory (or a dangling link) is there; the open below says which
            pass
    flags = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0))
    return os.open(path, flags)


def read_private_text(name: str, *, dir_fd: int, cap: int, pattern: "re.Pattern[str]") -> Optional[str]:
    """The stripped text of the small file `name` inside the directory `dir_fd`, or None.

    The file is opened through `open_regular(dir_fd=)` (no link followed, a FIFO never blocks) and at
    most `cap + 1` bytes are read: more than `cap` bytes, bytes that are not UTF-8, any OSError, or a
    stripped text that does not `pattern.fullmatch` all read as None."""
    try:
        with os.fdopen(open_regular(name, dir_fd=dir_fd), "rb") as fh:
            raw = fh.read(cap + 1)
    except OSError:
        return None
    if len(raw) > cap:
        return None
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    return text if pattern.fullmatch(text) else None


READ_CAP = 128 << 20


def read_capped(path: str | os.PathLike[str], cap: int, *, effect: str, offset: int = 0, chunk: bool = False) -> bytes | None:
    """The bytes of `path` from `offset`, or None when it is absent or refused (said once, with `effect`); `chunk` takes the first `cap` bytes of a longer file instead of refusing it."""
    try:
        with os.fdopen(open_regular(path, nofollow=True), "rb") as fh:
            fh.seek(offset)
            data = fh.read(cap + 1)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except NotRegularFile:
        why = f"{path} is not a regular file{effect}; remove it"
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            raise
        why = link_refusal(path, effect)
    else:
        if chunk or len(data) <= cap:
            return data[:cap]
        why = f"{path} is longer than {cap} bytes{effect}; shorten or remove it"
    say_once(why)
    return None


def read_capped_text(path: str | os.PathLike[str], cap: int, *, effect: str, errors: str = "replace") -> str | None:
    """`read_capped` decoded as UTF-8, newlines translated as `Path.read_text` does; a bad byte becomes U+FFFD, or raises with `errors="strict"`."""
    data = read_capped(path, cap, effect=effect)
    return None if data is None else data.decode("utf-8", errors=errors).replace("\r\n", "\n").replace("\r", "\n")


def refuse_unwritable(path: Path) -> None:
    """Raise PermissionError when `path` (a symlink's target) exists and may not be written, or
    its directory may not be entered and written, as `write_text` would refuse it. Replacing a
    read-only file through its directory would quietly override a read-only bit the owner set, and
    a caller that keeps an undo (migrate's backup) asks this BEFORE making one, so a file that will
    be refused never leaves a copy behind."""
    path = Path(path).expanduser()
    target = Path(os.path.realpath(path)) if path.is_symlink() else path
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
    parent = target.parent
    if parent.exists() and not os.access(parent, os.W_OK | os.X_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(parent))


def _restrict_tmp(path: Path) -> None:
    """Best-effort chmod of a temp file to :data:`PRIVATE_FILE_MODE` (POSIX only; never raises)."""
    if os.name != "posix":
        return
    try:
        os.chmod(path, PRIVATE_FILE_MODE)
    except OSError:
        log.debug("could not restrict %s to %o", path, PRIVATE_FILE_MODE, exc_info=True)


def _fsync_dir(directory: Path) -> None:
    """fsync `directory` so a rename into it survives a power cut. POSIX only, best effort: the
    file itself is already whole, and some filesystems refuse a directory fsync."""
    if os.name != "posix":
        return
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        log.debug("could not fsync directory %s", directory, exc_info=True)
    finally:
        os.close(fd)


def atomic_write_text(path: Path | str, text: str, *, refuse_read_only: bool = False,
                      follow_links: bool = False, dir_fd: int | None = None, newline: str | None = None) -> None:
    """Replace the file `path` names with `text`, atomically. The one writer every small file the
    harness owns goes through (IN-21, D-28): a same-directory temp file (a cross-filesystem temp
    file would defeat `os.replace`'s atomicity on container/NFS mounts), fsynced, restricted to
    :data:`PRIVATE_FILE_MODE` BEFORE the rename, then `os.replace`d over the target, and the
    directory fsynced after it (best effort). A crash, Ctrl-C or a full disk leaves the old file or
    the new one, never a truncated one, and never a stranded temp file.

    By default a symlink at `path` is REPLACED in place by a regular file, and the file it pointed
    at is never touched (CR-31). A project's `.localharness/` comes from a cloned repository, and
    git keeps symlinks: following one would let a repository redirect a `--workspace` write into
    the machine overlay, or into any file the user can write, and create directories wherever it
    points. Only migrate and init pass `follow_links=True`: they rewrite files in the machine's own
    config dir, and a symlinked one keeps its link. `refuse_read_only` refuses a
    file (or directory) the caller may not write (:func:`refuse_unwritable`) rather than replacing
    it through the directory.

    With `dir_fd` (an open directory, see :func:`open_private_dir`) `path` is a bare file name
    inside that directory: the temp file is created `O_EXCL | O_NOFOLLOW` in it, 0600, and renamed
    over the name by descriptor, so a link planted at the name or a directory swapped for a link
    after the open is never followed. `refuse_read_only` and `follow_links` do not apply to a
    directory-relative write and raise ValueError, as does a `path` holding a separator."""
    if dir_fd is not None:
        _atomic_write_in_dir(str(path), text, refuse_read_only, follow_links, dir_fd)
        return
    path = Path(path).expanduser()
    if follow_links:
        target = Path(os.path.realpath(path)) if path.is_symlink() else path
    else:
        target = path
        target.parent.mkdir(parents=True, exist_ok=True)
    if refuse_read_only:
        refuse_unwritable(target)
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline=newline,  # "" writes `text` byte for byte; the default translates newlines on Windows
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Tightened BEFORE the rename, so the file at `path` is never briefly group-readable — and
        # stated rather than inherited: `NamedTemporaryFile` happens to create at 0600 today, which
        # is not a guarantee this module should be resting an api_key on.
        _restrict_tmp(tmp_path)
        os.replace(str(tmp_path), str(target))
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    _fsync_dir(target.parent)


def _atomic_write_in_dir(name: str, text: str, refuse_read_only: bool, follow_links: bool,
                         dir_fd: int) -> None:
    """The `dir_fd` form of :func:`atomic_write_text`."""
    if refuse_read_only or follow_links:
        raise ValueError("a directory-relative write neither follows links nor checks read-only bits")
    if not name or "/" in name or os.sep in name or name in (".", ".."):
        raise ValueError(f"dir_fd write needs a bare file name, not {name!r}")
    tmp = f".{name}.{secrets.token_hex(6)}.tmp"
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0))
    fd = os.open(tmp, flags, PRIVATE_FILE_MODE, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            if hasattr(os, "fchmod"):
                try:
                    os.fchmod(fh.fileno(), PRIVATE_FILE_MODE)
                except OSError:
                    log.debug("could not restrict %s to %o", tmp, PRIVATE_FILE_MODE, exc_info=True)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    try:
        os.fsync(dir_fd)
    except OSError:
        log.debug("could not fsync the directory holding %s", name, exc_info=True)


def private_opener(path: str, flags: int) -> int:
    """For open()/anyio.open_file(opener=...): a created file is 0600; a link at `path` raises `LinkRefused` where O_NOFOLLOW exists."""
    try:
        return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), PRIVATE_FILE_MODE)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise LinkRefused(path) from None
        raise


def nofollow_opener(dir_fd: int) -> Callable[[str, int], int]:
    """For open(name, opener=...): `name` is opened inside the directory `dir_fd` with `O_NOFOLLOW`
    (a link planted at the name is refused with ELOOP, never followed), and a file this call creates
    is 0600."""
    def opener(name: str, flags: int) -> int:
        return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0), PRIVATE_FILE_MODE, dir_fd=dir_fd)
    return opener


class PrivateFileHandler(logging.FileHandler):
    """A log file opened through `private_opener`; a link at its name is refused with one warning and the records are dropped."""

    def _open(self):
        try:
            return open(self.baseFilename, self.mode, encoding=self.encoding, errors=self.errors, opener=private_opener)
        except LinkRefused:
            say_once(link_refusal(self.baseFilename, ", so nothing is logged there"))
            return open(os.devnull, self.mode, encoding=self.encoding, errors=self.errors)


def write_private_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `path`: created 0600, or an existing file set to 0600 before a byte is
    written (the mode change is best effort; the write itself raises as a write would)."""
    with open(path, "wb", opener=private_opener) as fh:
        if hasattr(os, "fchmod"):  # an existing file keeps its old mode through O_CREAT
            try:
                os.fchmod(fh.fileno(), PRIVATE_FILE_MODE)
            except OSError:
                pass
        fh.write(data)


def touch_private(path: Path) -> None:
    """Create `path` empty at 0600 when it does not exist, so the write that follows lands in an
    owner-only file. An existing file, or a link at the name, is left alone. Any OSError is swallowed:
    the real write after it reports a real problem exactly as it did before."""
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE_MODE))
    except OSError:
        pass


def ensure_private_dir(path: Path) -> Optional[int]:
    """Create `path` at 0700 (missing parents at the default mode — `mkdir(mode=, parents=True)`
    does not make the leaf private on its own), or tighten an existing directory that others can
    reach to 0700. Returns the mode it had when it tightened one, else None — including when the
    change was refused (read-only, owned by another account): OSError is swallowed."""
    try:
        path.mkdir(mode=PRIVATE_DIR_MODE, parents=True)
        return None
    except FileExistsError:
        pass
    except OSError:
        return None
    if os.name == "nt":  # mode bits are not what guards a folder there; nothing to tighten
        return None
    try:
        before = os.stat(path)
        if not stat.S_ISDIR(before.st_mode) or not before.st_mode & OPEN_TO_OTHERS:
            return None
        os.chmod(path, PRIVATE_DIR_MODE)
        if os.stat(path).st_mode & OPEN_TO_OTHERS:  # a mount that ignores modes: nothing changed
            return None
    except OSError:
        return None
    return stat.S_IMODE(before.st_mode)


def readable_by_others(root: Path, limit: int = 10_000) -> list[Path]:
    """Files under `root` whose mode lets a group or other account read them (mode & 0o044),
    walking at most `limit` entries; unreadable entries and symlinks are skipped. Folders are not
    listed: a folder holds names, not contents, and below an owner-only root nobody else can
    reach one."""
    found: list[Path] = []
    seen = 0
    for top, dirs, files in os.walk(root):
        seen += len(dirs)
        for name in files:
            seen += 1
            if seen > limit:
                return found
            path = Path(top) / name
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_mode & 0o044:
                found.append(path)
        if seen >= limit:
            break
    return found


_DIR_FLAGS = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
              | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
_MAX_HELD = 64  # one descriptor per depth level


def in_background(fn: Callable[..., Any], *args: Any) -> "Future[Any]":
    """Run `fn(*args)` on a daemon thread; the future carries its result or its exception."""
    fut: Future[Any] = Future()

    def run() -> None:
        try:
            fut.set_result(fn(*args))
        except BaseException as e:  # noqa: BLE001 - handed to whoever waits on the future
            fut.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    return fut


def _open_dir(name: str, dir_fd: int) -> int:
    """Open the directory `name` inside `dir_fd` without following a link, first making one its mode keeps us out of 0700 (Linux)."""
    try:
        return os.open(name, _DIR_FLAGS, dir_fd=dir_fd)
    except PermissionError:
        if not sys.platform.startswith("linux") or not hasattr(os, "O_PATH"):
            raise
    held = os.open(name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
    try:
        st = os.fstat(held)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid():
            raise PermissionError(errno.EACCES, "not a directory of ours", name)
        os.chmod(f"/proc/self/fd/{held}", PRIVATE_DIR_MODE)
    finally:
        os.close(held)
    return os.open(name, _DIR_FLAGS, dir_fd=dir_fd)


def _own(fd: int, dev: int) -> bool:
    """True when the open directory is on the base device and ours; a mode lacking u+rwx is fixed."""
    st = os.fstat(fd)
    if st.st_dev != dev or st.st_uid != os.geteuid():
        return False
    if st.st_mode & 0o700 != 0o700:
        os.fchmod(fd, PRIVATE_DIR_MODE)
    return True


@dataclass
class _Frame:
    fd: int
    path: str
    names: list[str]
    relisted: bool = False
    kept: bool = False


def empty_dir(fd: int, label: str = ".") -> tuple[str, ...]:
    """Empty the open directory `fd` without following a link or leaving its device; returns what could not be removed."""
    dev = os.fstat(fd).st_dev
    if not _own(fd, dev):
        return (label,)
    left: list[str] = []
    stack = [_Frame(fd, label, os.listdir(fd))]

    def skip(frame: _Frame, here: str) -> None:
        left.append(here)
        frame.kept = True

    while stack:
        frame = stack[-1]
        if frame.names:
            name = frame.names.pop()
            here = f"{frame.path}/{name}"
            try:
                is_dir = stat.S_ISDIR(os.lstat(name, dir_fd=frame.fd).st_mode)
            except FileNotFoundError:
                continue
            except OSError:
                skip(frame, here)
                continue
            if not is_dir:
                try:
                    os.unlink(name, dir_fd=frame.fd)
                except FileNotFoundError:
                    pass
                except OSError:
                    skip(frame, here)
                continue
            if len(stack) >= _MAX_HELD:  # no descriptor left for this depth: empty it from the root
                try:
                    os.rename(name, moved := f".deleting-{secrets.token_hex(6)}", src_dir_fd=frame.fd, dst_dir_fd=fd)
                    stack[0].names.append(moved)
                except OSError:
                    skip(frame, here)
                continue
            try:
                child = _open_dir(name, frame.fd)
            except FileNotFoundError:
                continue
            except OSError as e:
                try:
                    if e.errno in (errno.ELOOP, errno.ENOTDIR):  # swapped for a link since the lstat
                        os.unlink(name, dir_fd=frame.fd)
                        continue
                except OSError:
                    pass
                skip(frame, here)
                continue
            try:
                if _own(child, dev):
                    stack.append(_Frame(child, here, os.listdir(child)))
                    continue
            except OSError:
                pass
            os.close(child)
            skip(frame, here)
            continue
        if len(stack) == 1:
            break
        stack.pop()
        os.close(frame.fd)
        parent = stack[-1]
        name = frame.path.rsplit("/", 1)[1]
        if frame.kept:
            parent.kept = True
            continue
        try:
            os.rmdir(name, dir_fd=parent.fd)
        except FileNotFoundError:
            pass
        except OSError as e:
            if e.errno in (errno.ENOTEMPTY, errno.EEXIST) and not frame.relisted:
                try:  # something landed since the listing: one more pass over the same folder
                    again = _open_dir(name, parent.fd)
                    stack.append(_Frame(again, frame.path, os.listdir(again), relisted=True))
                    continue
                except OSError:
                    pass
            skip(parent, frame.path)
    return tuple(left)


def remove_dir(name: str, dir_fd: "int | Path") -> tuple[str, ...]:
    """Remove the directory `name` inside `dir_fd` (a descriptor; a checked Path on Windows) and all it holds; a link or file at `name` is just unlinked."""
    if isinstance(dir_fd, Path):
        target = dir_fd / name
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            return ()
        if not stat.S_ISDIR(st.st_mode) or getattr(st, "st_file_attributes", 0) & 0x400:
            target.unlink()
        else:
            shutil.rmtree(target)
        return ()
    try:
        kind = os.lstat(name, dir_fd=dir_fd).st_mode
    except FileNotFoundError:
        return ()
    if not stat.S_ISDIR(kind):
        os.unlink(name, dir_fd=dir_fd)
        return ()
    try:
        fd = _open_dir(name, dir_fd)
    except FileNotFoundError:
        return ()
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR):
            os.unlink(name, dir_fd=dir_fd)
            return ()
        return (name,)
    try:
        left = empty_dir(fd, name)
    finally:
        os.close(fd)
    if left:
        return left
    try:
        os.rmdir(name, dir_fd=dir_fd)
    except FileNotFoundError:
        pass
    except OSError:
        return (name,)
    return ()


def has_acl(path: str | os.PathLike[str], st: os.stat_result) -> bool:
    """Whether `path` carries a POSIX ACL; a read that fails for another reason than "unsupported" says yes."""
    try:
        names = os.listxattr(path, follow_symlinks=False)
    except OSError as e:
        return e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP)
    except AttributeError:
        return True
    return "system.posix_acl_access" in names or (stat.S_ISDIR(st.st_mode) and "system.posix_acl_default" in names)


def others_can_write(path: str | os.PathLike[str], st: os.stat_result) -> bool:
    """Whether another account can write `path`; where accounts cannot be read, it says yes."""
    if st.st_mode & stat.S_IWOTH:
        return True
    if not st.st_mode & stat.S_IWGRP:
        return False
    if grp is None or pwd is None:
        return True
    try:
        members = set(grp.getgrgid(st.st_gid).gr_mem)
    except KeyError:
        return True
    users = pwd.getpwall()
    me = {u.pw_name for u in users if u.pw_uid == os.geteuid()}
    # with an ACL the group bit is the mask, so a group-write bit may stand for a named user's write
    return (bool(members - me) or any(u.pw_gid == st.st_gid and u.pw_uid != os.geteuid() for u in users)
            or has_acl(path, st))
