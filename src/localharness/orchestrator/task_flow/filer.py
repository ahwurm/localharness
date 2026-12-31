"""The task flow's filer: the no-follow walk to an agent's folders, its session docs, its scratch and a task's spine."""
from __future__ import annotations

import errno
import os
import re
import secrets
import stat
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

from localharness.channels.base import one_line
from localharness.core.caps import Caps
from localharness.core.private_files import (
    PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, NotRegularFile, atomic_write_text, in_background, open_private_dir,
    open_regular, remove_dir,
)
from localharness.core.run_folder import gitignore

if TYPE_CHECKING:
    from localharness.orchestrator.task_flow.panel import Finding

TRUNCATION_MARKER = "\n[truncated]\n"
SESSION_DOCS = ("jtbd.md", "reply-review.md", "reply-draft.md", "task-review.md")
_BOUND = Caps.DOC + len(TRUNCATION_MARKER.encode())
_DIR = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
_ATTEMPTS = 8
_SPINE = re.compile(r"t([0-9]{1,6})\.md")
_CEILING = 999_999
NOT_REWRITTEN = "the gate would not let this write to {path} through, so the note is as it was"
_NO_FOLDER = "no folder can hold a task note ({why}: {path}); no task can be opened until one can"
_REOPEN = "the folder that held t{n} cannot be used ({why}); close the task and open it again"
_NO_NOTE = "the folder that held t{n} cannot be used ({why}); no task note can be kept until it can"
_SCRATCH_COUNT_CAP = 100
NO_REVIEW = "no review yet"
_SECTION_BREAK = re.compile(r"(?m)^(?=##(?!#))")
FENCE_RUN = re.compile(r"`{3,}")
VERDICTS = ("pass", "blocked", "accepted", "unreviewed")


class Refused(Exception):
    """A path the walk will not follow, or a doc the filer will not touch: one line for the task call."""


def valid_component(name: str) -> bool:
    return bool(name) and "/" not in name and os.sep not in name and "\x00" not in name and name not in (".", "..")


def _open_dir(path: str | os.PathLike[str], nofollow: bool, dir_fd: int | None = None) -> int:
    try:
        return os.open(path, _DIR | (getattr(os, "O_NOFOLLOW", 0) if nofollow else 0), dir_fd=dir_fd)
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR):
            raise Refused(f"{Path(path).name} is a link or not a folder; the filer does not follow it") from e
        raise


def _is_link(st: os.stat_result) -> bool:
    """A symlink, or on Windows a junction; other reparse points (OneDrive placeholders) are ordinary folders."""
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) in (
        getattr(stat, "IO_REPARSE_TAG_SYMLINK", -1), getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1))


def _check_dir(path: Path, nofollow: bool) -> Path:
    st = os.lstat(path) if nofollow else os.stat(path)
    if (nofollow and _is_link(st)) or not stat.S_ISDIR(st.st_mode):
        raise Refused(f"{path.name} is a link or not a folder; the filer does not follow it")
    return path


def _walk_paths(root: Path, workspace_layer: bool, parts: tuple[str, ...], create: bool) -> Path:
    """Windows: no `dir_fd` and no `os.open` of a folder, so each component is checked by path with the same follow rules."""
    path = _check_dir(Path(root), workspace_layer)
    for i, name in enumerate(parts):
        path = path / name
        if create:
            try:
                os.mkdir(path, PRIVATE_DIR_MODE)
            except FileExistsError:
                pass
        _check_dir(path, workspace_layer or i > 0)
    return path


def _walk(root: Path, workspace_layer: bool, parts: tuple[str, ...], create: bool) -> int | Path:
    """An open descriptor for `root/parts`, one component at a time; only the root and `agents` of the machine layer follow a link."""
    if os.name == "nt":
        return _walk_paths(root, workspace_layer, parts, create)
    fd = _open_dir(root, workspace_layer)
    for i, name in enumerate(parts):
        try:
            if create:
                try:
                    os.mkdir(name, PRIVATE_DIR_MODE, dir_fd=fd)
                except FileExistsError:
                    pass
            nxt = _open_dir(name, workspace_layer or i > 0, fd)
        finally:
            os.close(fd)
        fd = nxt
    return fd


def _listing(fd: int | Path) -> list[str]:
    return os.listdir(fd)


# A folder handle is an open descriptor on POSIX and a checked Path on Windows (see `_walk`); these act on a name inside one.
def _enter(fd: int | Path, name: str) -> int | Path:
    return _check_dir(fd / name, True) if isinstance(fd, Path) else _open_dir(name, True, fd)


def _mkdir_in(fd: int | Path, name: str) -> None:
    os.mkdir(fd / name, PRIVATE_DIR_MODE) if isinstance(fd, Path) else os.mkdir(name, PRIVATE_DIR_MODE, dir_fd=fd)


def _unlink_in(fd: int | Path, name: str) -> None:
    os.unlink(fd / name) if isinstance(fd, Path) else os.unlink(name, dir_fd=fd)


def _open_regular_in(fd: int | Path, name: str) -> int:
    if not isinstance(fd, Path):
        return open_regular(name, dir_fd=fd)
    if _is_link(checked := os.lstat(fd / name)):
        raise OSError(errno.ELOOP, "a link", str(fd / name))
    descriptor = open_regular(fd / name)
    if not os.path.samestat(checked, os.fstat(descriptor)):
        os.close(descriptor)
        raise OSError(errno.ELOOP, "not the file that was checked", str(fd / name))
    return descriptor


def open_beneath(root: Path, parts: tuple[str, ...]) -> int:
    """A descriptor of the regular file `root/parts`, reached through no link and with no folder made; every refusal is an OSError."""
    try:
        folder = _walk(root, True, parts[:-1], False)
    except Refused as e:
        raise OSError(str(e)) from e
    try:
        return _open_regular_in(folder, parts[-1])
    finally:
        if not isinstance(folder, Path):
            os.close(folder)


def _write_in(fd: int | Path, name: str, text: str) -> None:
    atomic_write_text(fd / name, text, newline="") if isinstance(fd, Path) else atomic_write_text(name, text, dir_fd=fd)


def _session(name: str) -> str:
    if name not in SESSION_DOCS:
        raise Refused(f"{name} is not a session doc")
    return name


def cut(text: str) -> tuple[str, bool]:
    raw = text.encode()
    return (text, False) if len(raw) <= Caps.DOC else (raw[: Caps.DOC].decode(errors="ignore") + TRUNCATION_MARKER, True)


def _clip(text: str, limit: int) -> str:
    return text.encode()[:limit].decode(errors="ignore")


def _slurp(fd: int | Path, name: str) -> str | None:
    """The doc `name` inside `fd`, or None when it is missing or longer than a doc can be."""
    try:
        with os.fdopen(_open_regular_in(fd, name), "rb") as fh:
            raw = fh.read(_BOUND + 1)
    except FileNotFoundError:
        return None
    except NotRegularFile as e:
        raise Refused(f"{name} is not a regular file") from e
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR):
            raise Refused(f"{name} is a link; the filer does not follow it") from e
        raise
    if len(raw) > _BOUND:
        return None
    try:
        return raw.decode()
    except UnicodeDecodeError as e:
        raise Refused(f"{name} is not UTF-8") from e


def flat(text: str, cap: int = Caps.LINE) -> str:
    """One sanitised line cut to `cap`, with no backtick run long enough to open or close a fence."""
    return " ".join(FENCE_RUN.sub("", one_line(text)).split())[:cap]


def render_section(round_n: int | None, findings: Iterable[Finding], verdict: str, blockers: int, scores: str = "",
                   cut: Iterable[str] = ()) -> str:
    if verdict not in VERDICTS:
        raise ValueError(f"{verdict!r} is not a review verdict")
    head = "## accepted by the person" if round_n is None else f"## round {round_n} · blockers {blockers}"
    rows = (f"- [{f.tag}] {flat(' — '.join(p for p in (f.rule, f.evidence, getattr(f, 'fix', '') and f'to 9: {f.fix}') if p), 3 * Caps.FINDING)}"
            + (f" ({flat(f.critic)})" if f.critic else "") for f in findings)
    return "\n".join([head, *([flat(scores, Caps.BLOCK)] if scores else []), *rows, *(f"- {c}" for c in cut),
                      f"verdict: {verdict}"])


def _newest(sections: list[str]) -> str:
    """The sections joined, the oldest dropped until they fit a doc, so the latest verdict is never the cut."""
    while len("".join(sections).encode()) > Caps.DOC and len(sections) > 1:
        sections = sections[1:]
    return "".join(sections)


def _remove_and_close(name: str, fd: int) -> None:
    try:
        remove_dir(name, fd)
    finally:
        os.close(fd)


def scratch_clause(n: int) -> str:
    return "" if n <= 0 else f"{'100+' if n > 100 else n} scratch file{'s' * (n != 1)}"


@dataclass
class Docs:
    state_dir: Path
    workspace_layer: bool
    agent: str
    scratch_root: Path | None = None

    def __post_init__(self) -> None:
        if not valid_component(self.agent):
            raise Refused(f"{self.agent!r} is not one folder name")

    @contextmanager
    def _dir(self, *parts: str, create: bool):
        fd = _walk(self.state_dir, self.workspace_layer, ("agents", self.agent, *parts), create)
        try:
            yield fd
        finally:
            if not isinstance(fd, Path):
                os.close(fd)

    def read_session(self, name: str) -> str:
        try:
            with self._dir("sessions", create=False) as fd:
                return _slurp(fd, _session(name)) or ""
        except FileNotFoundError:
            return ""

    def write_session(self, name: str, text: str, whole: bool = False) -> None:
        """`whole` keeps a draft uncut: it is the person's reply, already bounded by the model's output cap."""
        with self._dir("sessions", create=True) as fd:
            _write_in(fd, _session(name), text if whole else cut(text)[0])

    def append_session(self, name: str, section: str, fresh: bool = False) -> None:
        old = "" if fresh else self.read_session(name).strip()
        text = "\n\n".join(p for p in (old, section.strip()) if p)
        body = _newest([f"{p.strip()}\n\n" for p in _SECTION_BREAK.split(text) if p.strip()])
        self.write_session(name, body.rstrip() + "\n")

    def session_path(self, name: str) -> Path:
        return self.state_dir / "agents" / self.agent / "sessions" / _session(name)

    def reset_sessions(self) -> None:
        for name in SESSION_DOCS:
            self.write_session(name, "")

    def scratch(self, task: int) -> Path | None:
        """Where a task's own output files go."""
        return self.scratch_root / f"t{task}" if self.scratch_root else None

    def make_scratch(self, task: int) -> None:
        if self.scratch_root is None:
            return
        fd = open_private_dir(self.scratch_root)
        try:
            with suppress(FileExistsError):
                os.mkdir(f"t{task}", PRIVATE_DIR_MODE, dir_fd=fd)
        finally:
            os.close(fd)

    def scratch_files(self, task: int) -> int:
        """Files under the task's scratch, counted without following a link and stopped at 101."""
        root, n = self.scratch(task), 0
        stack = [root] if root and not root.is_symlink() else []
        while stack and n <= _SCRATCH_COUNT_CAP:
            with suppress(OSError), os.scandir(stack.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    else:
                        n += 1
        return min(n, _SCRATCH_COUNT_CAP + 1)

    def remove_scratch(self, task: int) -> None:
        """Renames the task's scratch aside, so a task reusing the id gets a fresh one, and hands it to the remover on a daemon thread."""
        if self.scratch_root is None:
            return
        with suppress(OSError):
            fd = open_private_dir(self.scratch_root, create=False)
            try:
                os.rename(f"t{task}", gone := f".deleting-{secrets.token_hex(6)}", src_dir_fd=fd, dst_dir_fd=fd)
            except OSError:
                os.close(fd)
                raise
            in_background(_remove_and_close, gone, fd)


def _free_spine(fd: int | Path, tried: int = 0) -> int | None:
    """The highest number taken plus one while it fits six digits, else the lowest one free; `tried` counts as taken."""
    taken = {tried, *(int(m[1]) for n in _listing(fd) if (m := _SPINE.fullmatch(n)))}
    n = max(taken) + 1
    return n if n <= _CEILING else next((i for i in range(1, _CEILING + 1) if i not in taken), None)


def _close(fd: int | Path) -> None:
    if not isinstance(fd, Path):
        os.close(fd)


def _claim(fd: int | Path, name: str) -> None:
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_BINARY", 0))
    os.close(os.open(fd / name, flags, PRIVATE_FILE_MODE) if isinstance(fd, Path)
             else os.open(name, flags, PRIVATE_FILE_MODE, dir_fd=fd))


def _rmdir_in(fd: int | Path, name: str) -> None:
    os.rmdir(fd / name) if isinstance(fd, Path) else os.rmdir(name, dir_fd=fd)


@contextmanager
def _project_tasks(project: Path, create: bool):
    """`(handle, ignored)` for the project's `tasks/`; with `create`, `tasks/` is made, and given a `.gitignore` of `*` only when this call made it."""
    if not create:
        handle = _walk(project, True, ("tasks",), False)
        try:
            yield handle, False
        finally:
            _close(handle)
        return
    parent = _walk(project, True, (), False)
    try:
        made = True
        try:
            _mkdir_in(parent, "tasks")
        except FileExistsError:
            made = False
        handle = _enter(parent, "tasks")
        try:
            ignored = False
            if made:
                try:
                    ignored = gitignore(handle)
                except BaseException:
                    with suppress(OSError):
                        _unlink_in(handle, ".gitignore")
                    with suppress(OSError):
                        _rmdir_in(parent, "tasks")
                    raise
            yield handle, ignored
        finally:
            _close(handle)
    finally:
        _close(parent)


def _spine_name(n: int) -> str:
    return f"t{n}.md"


def _harness_tasks(docs: Docs) -> Path:
    return docs.state_dir / "agents" / docs.agent / "tasks"


def _tasks_in(project: Path) -> Path:
    return Path(project) / "tasks"


def _place(fd: int | Path, n: int, text: str) -> bool:
    """Claims `tN.md` and writes `text` to it; False when the name is taken, and a claim whose write fails is unlinked."""
    name = _spine_name(n)
    try:
        _claim(fd, name)
    except FileExistsError:
        return False
    try:
        _write_in(fd, name, text)
    except BaseException:
        with suppress(OSError):
            _unlink_in(fd, name)
        raise
    return True


def line_piece(text: str) -> str:
    """A piece of a spine fit for one line of the person's: sanitised, the separator replaced, cut at 60 characters."""
    return re.sub(r"( ·)+ ", " ", one_line(text))[:60].rstrip()


@dataclass
class Spine:
    docs: Docs
    project: Path | None
    n: int
    path: Path
    written: str | None = None
    at: float | None = None
    ignored: bool = False

    @property
    def in_project(self) -> bool:
        return self.project is not None and self.path.parent == _tasks_in(self.project)

    @contextmanager
    def _folder(self, create: bool = False):
        if self.in_project:
            with _project_tasks(self.project, create) as (fd, _):
                yield fd
        else:
            with self.docs._dir("tasks", create=create) as fd:
                yield fd

    @classmethod
    def make(cls, docs: Docs, project: Path | None, would_write: Callable[[str, str], bool], text: str, now: float) -> Spine:
        """Makes the spine where the gate lets the model's own `write` go and the project's folder can be used, else in the harness's folder; a link at the project's folders is `Refused`, not a reason to fall back."""
        ignored = False
        if project is not None:
            tasks = _tasks_in(project)
            try:
                with _project_tasks(project, False) as (fd, _):
                    n = _free_spine(fd)
            except (Refused, OSError):
                n = 1
            with suppress(FileNotFoundError, PermissionError):
                for _ in range(_ATTEMPTS):
                    if n is None or not would_write(str(tasks / _spine_name(n)), text):
                        break
                    with _project_tasks(project, True) as (fd, wrote):
                        ignored = ignored or wrote
                        if _place(fd, n, text):
                            return cls(docs, project, n, tasks / _spine_name(n), text, now, ignored)
                        n = _free_spine(fd, n)
                else:
                    raise Refused("no free task number")
        try:
            with docs._dir("tasks", create=True) as fd:
                n = _free_spine(fd)
                for _ in range(_ATTEMPTS):
                    if n is None:
                        break
                    if _place(fd, n, text):
                        return cls(docs, project, n, _harness_tasks(docs) / _spine_name(n), text, now)
                    n = _free_spine(fd, n)
        except (FileNotFoundError, PermissionError) as error:
            raise Refused(_NO_FOLDER.format(why=error.strerror, path=one_line(str(_harness_tasks(docs))))) from error
        raise Refused("no free task number")

    @classmethod
    def carried(cls, docs: Docs, project: Path | None, n: int, path: Path, written: str | None, at: float | None) -> Spine | None:
        """The spine a rebuild carries, only when it is `tN.md` directly in the project's `tasks/` or the harness's task folder."""
        homes = (_harness_tasks(docs), *(() if project is None else (_tasks_in(project),)))
        return cls(docs, project, n, path, written, at) if path.name == _spine_name(n) and path.parent in homes else None

    def write(self, text: str, would_write: Callable[[str, str], bool], now: float) -> str | None:
        """Replaces the spine with `text`; a project spine the gate would no longer let through is left as it was, and the sentence says so."""
        if self.in_project and not would_write(str(self.path), text):
            return NOT_REWRITTEN.format(path=one_line(str(self.path)))
        try:
            with self._folder(create=True) as fd:
                _write_in(fd, self.path.name, text)
        except (FileNotFoundError, PermissionError) as error:
            elsewhere = self.in_project and Path(self.project) != Path(self.docs.state_dir)
            return (_REOPEN if elsewhere else _NO_NOTE).format(n=self.n, why=error.strerror)
        self.written, self.at = text, now
        return None

    def read(self) -> tuple[str, int] | None:
        """The spine's first `Caps.BLOCK` bytes and its size, or None when it is a link, has a second link, or is not a readable regular file."""
        chunks: list[bytes] = []
        try:
            with self._folder() as fd:
                descriptor = _open_regular_in(fd, self.path.name)
                try:
                    st = os.fstat(descriptor)
                    if st.st_nlink != 1:
                        return None
                    left = Caps.BLOCK
                    while left > 0 and (chunk := os.read(descriptor, left)):
                        chunks.append(chunk)
                        left -= len(chunk)
                finally:
                    os.close(descriptor)
        except (Refused, OSError):
            return None
        return b"".join(chunks).decode(errors="ignore"), st.st_size

    def shown(self, started: float, now: float) -> tuple[str, str]:
        """The note's header line and the spine's text."""
        head = [f"task t{self.n}", one_line(str(self.path))]
        if self.at is not None and 0 <= now - self.at <= now - started:
            head.append(f"written {int((now - self.at) // 60)} min ago")
        got = self.read()
        if got is None:
            return " · ".join([*head, "not readable"]), ""
        text, size = got
        if self.written is not None and (size != len(self.written.encode()) or text != _clip(self.written, Caps.BLOCK)):
            head.append("edited since the tool wrote it")
        if size > Caps.BLOCK:
            head.append(f"first {Caps.BLOCK:,} of {size:,} bytes")
        return " · ".join(head), text
