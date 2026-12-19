"""The task flow's filer: the no-follow walk to an agent's task folders and every read and write of a task doc."""
from __future__ import annotations

import errno
import hashlib
import os
import re
import secrets
import stat
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

from localharness.channels.base import one_line, sanitize_for_display
from localharness.core.caps import Caps
from localharness.core.private_files import (
    PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, NotRegularFile, atomic_write_text, in_background, open_private_dir,
    open_regular, remove_dir,
)
from localharness.core.run_folder import gitignore
from localharness.orchestrator.task_flow.record import Counts, Record, Row

if TYPE_CHECKING:
    from localharness.orchestrator.task_flow.panel import Finding

TRUNCATION_MARKER = "\n[truncated]\n"
SESSION_DOCS = ("jtbd.md", "reply-review.md", "reply-draft.md")
_BOUND = Caps.DOC + len(TRUNCATION_MARKER.encode())
_DIR = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
_FOLDER = re.compile(r"t[0-9]+")
_TASK_DOC = re.compile(r"(?:(?:decisions|research|plan|step-[1-9][0-9]*)(?:-review)?|review)\.md")
_NAMEABLE = re.compile(r"(decisions|research|plan|step-([1-9][0-9]*)|review)\.md")
_RANK = {"decisions": 0, "research": 1, "plan": 2, "review": 4}
_ATTEMPTS = 8
_SPINE = re.compile(r"t([0-9]+)\.md")
NOT_REWRITTEN = "the gate would not let a write to {path} through now, so the note is as it was"
_SCRATCH_COUNT_CAP = 100
OLD_RECORD = "task.json"
PLAN_SHAPE = ("plan.md needs `## Step N` headings numbered 1..n in order, each with `files:` (under the task's scratch folder "
              "or the project, never the task folder), `depends_on:` (earlier steps only, or none) and `done:` lines")
NO_REVIEW = "no review yet"
_HEADING = re.compile(r"## Step ([1-9][0-9]*)(?:[:\s].*)?")
_FIELD = re.compile(r"(?:[-*] )?(files|depends_on|done):(.*)")
_SECTION_BREAK = re.compile(r"(?m)^(?=##(?!#))")
_STEP_KEY = re.compile(r"step-([1-9][0-9]*)")
_REVIEW_DOC = re.compile(r"(?:[a-z0-9-]+-)?review\.md")
_HEADING_LINE = re.compile(r"(?m)^#")
FENCE_RUN = re.compile(r"`{3,}")
VERDICTS = ("pass", "blocked", "accepted", "unreviewed")
UNANSWERED = "unanswered"


class Refused(Exception):
    """A path the walk will not follow, or a doc the filer will not touch: one line for the task call."""


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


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
def _mkdir_in(fd: int | Path, name: str) -> None:
    os.mkdir(fd / name, PRIVATE_DIR_MODE) if isinstance(fd, Path) else os.mkdir(name, PRIVATE_DIR_MODE, dir_fd=fd)


def _lstat_in(fd: int | Path, name: str) -> os.stat_result:
    return os.lstat(fd / name) if isinstance(fd, Path) else os.lstat(name, dir_fd=fd)


def _unlink_in(fd: int | Path, name: str) -> None:
    os.unlink(fd / name) if isinstance(fd, Path) else os.unlink(name, dir_fd=fd)


def _open_regular_in(fd: int | Path, name: str) -> int:
    if not isinstance(fd, Path):
        return open_regular(name, dir_fd=fd)
    if _is_link(os.lstat(fd / name)):
        raise OSError(errno.ELOOP, "a link", str(fd / name))
    return open_regular(fd / name)


def _write_in(fd: int | Path, name: str, text: str) -> None:
    atomic_write_text(fd / name, text, newline="") if isinstance(fd, Path) else atomic_write_text(name, text, dir_fd=fd)


def _highest(fd: int | Path) -> int:
    return max((int(n[1:]) for n in _listing(fd) if _FOLDER.fullmatch(n)), default=0)


def _folder(task: int, name: str) -> str:
    folder = f"t{task}"
    if not _FOLDER.fullmatch(folder) or not _TASK_DOC.fullmatch(name):
        raise Refused(f"{folder}/{name} is not a task doc")
    return folder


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


@dataclass(frozen=True)
class Section:
    n: int
    text: str  # as written; `digest` hashes the whitespace-normalised form
    files: tuple[str, ...]
    depends_on: tuple[int, ...]
    done: str
    digest: str


def _normal(chunk: str) -> list[str]:
    return [line for line in (" ".join(raw.split()) for raw in chunk.split("\n")) if line]


def _depends(value: str, step: int) -> tuple[int, ...] | None:
    if value.lower() == "none":
        return ()
    earlier = {str(k): k for k in range(1, step)}
    deps = tuple(dict.fromkeys(earlier.get(c.strip()) for c in value.split(",")))
    return None if None in deps else deps


def parse_plan(text: str) -> list[Section] | str:
    """The `## Step N` sections of a plan, or `PLAN_SHAPE`; text before the first heading is no section."""
    out: list[Section] = []
    for i, chunk in enumerate(_SECTION_BREAK.split(text)[1:], 1):
        head, *body = lines = _normal(chunk)
        heading, found = _HEADING.fullmatch(head), [m for line in body if (m := _FIELD.fullmatch(line))]
        if not heading or heading[1] != str(i) or sorted(m[1] for m in found) != ["depends_on", "done", "files"]:
            return PLAN_SHAPE
        fields = {m[1]: m[2].strip() for m in found}
        deps = _depends(fields["depends_on"], i)
        if deps is None:
            return PLAN_SHAPE
        out.append(Section(i, chunk.strip(), tuple(f.strip() for f in fields["files"].split(",") if f.strip()), deps,
                           fields["done"], digest("\n".join(lines))))
    return out or PLAN_SHAPE


def rerecord(record: Record, sections: list[Section]) -> list[int]:
    """A row per section, kept while its digest and every dependency are; returns the steps whose executed work is void."""
    kept: set[int] = set()
    reopened: list[int] = []
    for s in sections:
        key = ("plan.md", f"step-{s.n}")
        prior = record.filed.get(key)
        if prior and prior.digest == s.digest and kept.issuperset(s.depends_on):
            kept.add(s.n)
            continue
        record.filed[key] = Row(s.digest, "unreviewed", Counts())
        if record.filed.pop((f"step-{s.n}.md", None), None):
            reopened.append(s.n)
    live = {f"step-{s.n}" for s in sections}
    for key in [k for k in record.filed if k[0] == "plan.md" and k[1] and k[1] not in live]:
        del record.filed[key]
        record.filed.pop((f"{key[1]}.md", None), None)
    record.stopped_log = ""
    return reopened


def flat(text: str, cap: int = Caps.LINE) -> str:
    """One sanitised line cut to `cap`, with no backtick run long enough to open or close a fence."""
    return " ".join(FENCE_RUN.sub("", one_line(text)).split())[:cap]


def _quote(text: str) -> str:
    """Child text sanitised for display and with its heading marks escaped, so it cannot open a section of the doc that holds it."""
    return _HEADING_LINE.sub(lambda _: "\\#", sanitize_for_display(text))


def render_section(round_n: int | None, findings: Iterable[Finding], verdict: str, blockers: int, scores: str = "",
                   cut: Iterable[str] = ()) -> str:
    if verdict not in VERDICTS:
        raise ValueError(f"{verdict!r} is not a review verdict")
    head = "## accepted by the person" if round_n is None else f"## round {round_n} · blockers {blockers}"
    rows = (f"- [{f.tag}] {flat(' — '.join(p for p in (f.rule, f.evidence, getattr(f, 'fix', '') and f'to 9: {f.fix}') if p), 3 * Caps.FINDING)}"
            + (f" ({flat(f.critic)})" if f.critic else "") for f in findings)
    return "\n".join([head, *([flat(scores, Caps.BLOCK)] if scores else []), *rows, *(f"- {c}" for c in cut),
                      f"verdict: {verdict}"])


def _sections(text: str) -> list[str]:
    return [p for p in _SECTION_BREAK.split(text) if p.startswith("##")]


def last_section(text: str) -> str:
    parts = _sections(text)
    return parts[-1].strip() if parts else NO_REVIEW


def _newest(sections: list[str]) -> str:
    """The sections joined, the oldest dropped until they fit a doc, so the latest verdict is never the cut."""
    while len("".join(sections).encode()) > Caps.DOC and len(sections) > 1:
        sections = sections[1:]
    return "".join(sections)


class StepLog:
    """One line per tool event, kept in memory until the executor returns or is cancelled."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def add(self, line: str) -> None:
        self.lines.append(flat(line))

    def render(self, final: str, runtime: dict, stopped: str = "") -> str:
        files, tools = [flat(str(f)) for f in runtime.get("files", ())], runtime.get("tools", {})
        called = ", ".join(f"{flat(str(k))} x{v}" for k, v in tools.items())
        tail = "\n".join([
            *(["## stopped", f"stopped at {self.lines[-1] if self.lines else 'the start'} · {flat(stopped)}"] if stopped else []),
            *(["## final answer", _clip(_quote(final.strip()), Caps.BLOCK)] if final.strip() else []),
            "## runtime",
            f"files written: {len(files)}" + (f": {_clip(', '.join(files), Caps.BLOCK // 4)}" if files else ""),
            f"tools called: {_clip(called, Caps.BLOCK // 4) or 'none'}",
            f"compactions: {int(runtime.get('compactions', 0))}"])
        kept = self.lines
        while kept and len("\n".join(["## log", *kept, tail]).encode()) > Caps.DOC:
            kept = kept[1:]
        dropped = len(self.lines) - len(kept)
        return "\n".join(["## log", *([f"[{dropped} earlier events dropped]"] if dropped else []), *kept, tail])


def answered(answer: str) -> bool:
    return answer.strip().lower() not in ("", "none", "blocked")


def file_answer(text: str, n: int, question: str, explorer: str, answer: str, ended: str = "") -> str:
    """`research.md` with question `n`'s section written or replaced; `none`, `blocked` and empty leave it unanswered, an explorer that `ended` early files its reason and no answer."""
    body = f"stopped: {flat(ended)}" if ended else _clip(_quote(answer.strip()), Caps.BLOCK // 4) if answered(answer) else UNANSWERED
    section = "\n".join([f"## q{n} · {flat(question)}", body, f"explorer: {flat(explorer)}"])
    parts = [p.strip() for p in _SECTION_BREAK.split(text) if p.strip()]
    out = [section if p.startswith(f"## q{n} ·") else p for p in parts]
    return "\n\n".join(out if section in out else [*out, section]) + "\n"


def manifest(filed: Iterable[str], child: str = "", verdict: str = "", doc: str = "", findings: str = "",
             notes: Iterable[str] = (), next_line: str = "") -> str:
    """What the root reads from a unit: filed names, counts, verdicts and fenced findings, never a child's output."""
    names = ", ".join(filed)
    parts = (f"filed: {names}" if names else "", flat(child, Caps.FINDING), flat(verdict, Caps.FINDING),
             f"doc:\n{doc.strip()}" if doc.strip() else "", findings,
             *(f"note: {flat(n, Caps.FINDING)}" for n in notes), next_line)
    return "\n".join(p for p in parts if p)


def _remove_and_close(name: str, fd: int) -> None:
    try:
        remove_dir(name, fd)
    finally:
        os.close(fd)


def task_doc(state_dir: Path, agent: str, task: int | str, name: str) -> Path:
    return state_dir / "agents" / agent / "tasks" / f"t{task}" / name


@dataclass
class Docs:
    state_dir: Path
    workspace_layer: bool
    agent: str
    scratch_root: Path | None = None
    adopted: set[int] = field(default_factory=set, init=False)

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

    def new_task(self) -> int:
        with self._dir("tasks", create=True) as fd:
            n = _highest(fd) + 1
            for _ in range(_ATTEMPTS):
                try:
                    _mkdir_in(fd, f"t{n}")
                except FileExistsError:
                    n = max(n, _highest(fd)) + 1
                    continue
                self.adopted.add(n)
                return n
        raise Refused("no free task folder")

    def folders(self) -> list[int]:
        """The task numbers on disk, in integer order."""
        try:
            with self._dir("tasks", create=False) as fd:
                return sorted(int(n[1:]) for n in _listing(fd) if _FOLDER.fullmatch(n))
        except FileNotFoundError:
            return []

    def highest(self) -> int:
        return max(self.folders(), default=0)

    def names(self, task: int) -> list[str]:
        """The stems of a folder's task docs in pipeline order; review docs and every other name are left out."""
        if not _FOLDER.fullmatch(f"t{task}"):
            raise Refused(f"t{task} is not a task folder")
        try:
            with self._dir("tasks", f"t{task}", create=False) as fd:
                found = [m for n in _listing(fd) if (m := _NAMEABLE.fullmatch(n))]
        except FileNotFoundError:
            return []
        return [m[1] for m in sorted(found, key=lambda m: (_RANK.get(m[1], 3), int(m[2] or 0)))]

    def remove(self, task: int) -> list[str]:
        """Deletes a folder this session made, through the tasks folder's descriptor so no link is followed; returns the doc names it held."""
        if task not in self.adopted:
            raise Refused(f"t{task} was not made by this session; it is not removed")
        try:
            with self._dir("tasks", f"t{task}", create=False) as fd:
                held = sorted(_listing(fd))
            with self._dir("tasks", create=False) as fd:
                in_background(remove_dir, f"t{task}", fd).result()
        except FileNotFoundError:
            held = []
        except OSError as e:
            raise Refused(f"t{task} is a link or not a folder; the filer does not remove it") from e
        self.adopted.discard(task)
        return held

    def _old_record(self, drop: bool) -> bool:
        try:
            with self._dir(create=False) as fd:
                if stat.S_ISDIR(_lstat_in(fd, OLD_RECORD).st_mode):
                    return False
                if drop:
                    _unlink_in(fd, OLD_RECORD)
                return True
        except FileNotFoundError:
            return False

    def old_record(self) -> bool:
        """A `task.json` from before the task flow sits in the agent's folder."""
        return self._old_record(False)

    def drop_old_record(self) -> bool:
        return self._old_record(True)

    def writable(self, task: int) -> None:
        """Refuses unless this session made the task folder and the walk to it still follows no link."""
        if task not in self.adopted:
            raise Refused(f"t{task} was not made by this session; it is read-only")
        with self._dir("tasks", f"t{task}", create=False):
            pass

    def write(self, task: int, name: str, text: str) -> tuple[str, bool]:
        folder = _folder(task, name)
        if task not in self.adopted:
            raise Refused(f"{folder} was not made by this session; it is read-only")
        kept, truncated = cut(text)
        with self._dir("tasks", folder, create=False) as fd:
            _write_in(fd, name, kept)
        return digest(kept), truncated

    def read(self, task: int, name: str) -> str | None:
        folder = _folder(task, name)
        try:
            with self._dir("tasks", folder, create=False) as fd:
                return _slurp(fd, name)
        except FileNotFoundError:
            return None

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

    def path(self, task: int, name: str) -> Path:
        return task_doc(self.state_dir, self.agent, task, name)

    def scratch(self, task: int) -> Path | None:
        """Where a task's own output files go: the agent may write here, never in the task folder."""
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

    def append_section(self, task: int, doc: str, section: str) -> str:
        if not _REVIEW_DOC.fullmatch(doc):
            raise Refused(f"{doc} is not a review doc")
        text = "\n\n".join(p for p in ((self.read(task, doc) or "").strip(), section.strip()) if p)
        body = _newest([f"{p.strip()}\n\n" for p in _SECTION_BREAK.split(text) if p.strip()])
        return self.write(task, doc, body.rstrip() + "\n")[0]

    def write_step(self, task: int, n: int, log: StepLog, final: str, runtime: dict, stopped: str = "") -> tuple[str, bool]:
        return self.write(task, f"step-{n}.md", log.render(final, runtime, stopped))

    def verified(self, record: Record, key: tuple[str, str | None]) -> bool:
        """A doc's, or a plan section's, current text still has the digest it was filed with."""
        row = record.filed.get(key)
        try:
            text = self.read(record.id, key[0])
        except Refused:
            return False
        if row is None or text is None:
            return False
        if key[1] is None:
            return digest(text) == row.digest
        n, plan = _STEP_KEY.fullmatch(key[1]), parse_plan(text)
        return bool(n) and not isinstance(plan, str) and any(s.n == int(n[1]) and s.digest == row.digest for s in plan)


def _highest_spine(fd: int | Path) -> int:
    return max((int(m[1]) for n in _listing(fd) if (m := _SPINE.fullmatch(n))), default=0)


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
        handle = _walk(project, True, ("tasks",), False)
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


def _place(fd: int | Path, n: int, text: str) -> bool:
    """Claims `tN.md` and writes `text` to it; False when the name is taken, and a claim whose write fails is unlinked."""
    name = f"t{n}.md"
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
        return self.project is not None and self.path.parent == Path(self.project) / "tasks"

    @contextmanager
    def _folder(self, create: bool = False):
        if self.in_project:
            with _project_tasks(self.project, create) as (fd, _):
                yield fd
        else:
            with self.docs._dir("tasks", create=create) as fd:
                yield fd

    @classmethod
    def make(cls, docs: Docs, project: Path | None, would_write: Callable[[str], bool], text: str, now: float) -> Spine:
        """Makes the spine where the gate lets the model's own `write` go, else in the harness's folder; a link at the project's folders is `Refused`, not a reason to fall back."""
        ignored = False
        if project is not None:
            tasks = Path(project) / "tasks"
            try:
                with _project_tasks(project, False) as (fd, _):
                    n = _highest_spine(fd) + 1
            except (Refused, OSError):
                n = 1
            for _ in range(_ATTEMPTS):
                if not would_write(str(tasks / f"t{n}.md")):
                    break
                with _project_tasks(project, True) as (fd, wrote):
                    ignored = ignored or wrote
                    if _place(fd, n, text):
                        return cls(docs, project, n, tasks / f"t{n}.md", text, now, ignored)
                    n = max(n, _highest_spine(fd)) + 1
            else:
                raise Refused("no free task number")
        with docs._dir("tasks", create=True) as fd:
            n = _highest_spine(fd) + 1
            for _ in range(_ATTEMPTS):
                if _place(fd, n, text):
                    return cls(docs, project, n, docs.state_dir / "agents" / docs.agent / "tasks" / f"t{n}.md", text, now)
                n = max(n, _highest_spine(fd)) + 1
        raise Refused("no free task number")

    def write(self, text: str, would_write: Callable[[str], bool], now: float) -> str | None:
        """Replaces the spine with `text`; a project spine the gate would no longer let through is left as it was, and the sentence says so."""
        if self.in_project and not would_write(str(self.path)):
            return NOT_REWRITTEN.format(path=self.path)
        with self._folder() as fd:
            _write_in(fd, self.path.name, text)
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
