"""ReadTool: Read file contents with line numbers."""
import asyncio
import re
from collections.abc import Callable
from itertools import accumulate, takewhile

from localharness.core.artifacts import WHOLE_FILE
from localharness.tools.builtin.grep_tool import BINARY_SNIFF_BYTES
from localharness.tools.builtin.paths import FileTooLarge, read_user_file, resolve_user_path

from localharness.tools.base import Tool, ToolResult, ToolSchema

# Bounded-read guard — module-level so it's self-documenting and patchable in tests. Shares
# grep_tool's BINARY_SNIFF_BYTES (imported above) rather than duplicating the constant, so
# `read` and `grep` always agree on what counts as binary.
MAX_RETURNED_CHARS = 100_000   # hard char cap, independent of offset/limit (line count): a
# binary or no-newline file can pack an entire multi-hundred-KB payload into ONE "line",
# which bypasses the line-based limit entirely. Live incident (2026-08-30): `read` on a
# SQLite memory.db returned ~287,000 chars of replacement-character soup in one call,
# instantly overflowing the context budget — this cap is the defense-in-depth backstop
# for ANY oversized single result, binary or not.
MAX_READ_BYTES = 50 * 1024 * 1024  # a file larger than this is refused rather than loaded whole
NEXT_LINES = "[lines {first}-{last} of {total}; read {what} with offset={next}]"
LONG_LINE = (
    "[line {n} of {total} truncated at {shown} of its {length} characters, "
    "since read pages by whole lines; {then}]"
)


def cut_lines(rows: list[str], first: int, total: int, cap: int, what: str = "again") -> str | None:
    """The leading whole `rows` (file lines from `first`) that fit `cap` with the line naming where to read on; None when not one fits."""
    reserve = len(NEXT_LINES.format(first=first, last=total, total=total, what=what, next=total + 1))
    kept = len(list(takewhile(lambda used: used + reserve <= cap, accumulate((len(r) + 1 for r in rows)))))
    if not kept:
        return None
    last = first + kept - 1
    return "\n".join([*rows[:kept], NEXT_LINES.format(first=first, last=last, total=total, what=what, next=last + 1)])


def cut_long_line(line: str, n: int, total: int, cap: int, what: str = "again", head: str = "") -> str:
    """`head` and the front of file line `n`, cut to fit `cap` with the note that says how to read on."""
    length = len(line)
    then = f"read {what} with offset={n + 1} for the next line" if n < total else "no line follows"
    tail = "\n" + LONG_LINE.format(n=n, total=total, shown=length, length=length, then=then)
    shown = min(max(cap - len(head) - len(tail), 0), length)
    return head + line[:shown] + "\n" + LONG_LINE.format(n=n, total=total, shown=shown, length=length, then=then)


# The memory store's own file names (owner order 2026-09-18). `memory.db` covers the whole
# SQLite family — memory.db, -wal, -shm, .bak — because the check is a substring of the name.
MEMORY_STORE_FILENAMES: tuple[str, ...] = ("memory.db", "memory-archive")
MEMORY_STORE_READ_GUIDANCE = (
    "This is a memory store, and it is not readable from a tool that opens files — not with "
    "read, and not through a shell either. Use your memory tools instead: memory_search to "
    "find facts, memory_get to read one, remember to store one. They read the LIVE store; an "
    "archived or left-over store file is deliberately out of reach, so that stale facts cannot "
    "come back wearing the authority of current ones."
)


def _looks_binary(head: bytes) -> bool:
    """NUL-byte sniff on the first BINARY_SNIFF_BYTES of the file — the same heuristic
    grep_tool._read_text_guarded uses to skip binary files (same constant, imported above)."""
    return b"\x00" in head


def _is_memory_store_artifact(target) -> bool:
    """Is this path one of the memory store's own files? Name-based (case-folded), so it holds
    for any directory — a copy, a backup, another agent's store, a wiped-and-left-behind one."""
    name = target.name.lower()
    return any(stem in name for stem in MEMORY_STORE_FILENAMES)


def render_numbered(text: str, *, start: int = 0) -> str:
    """The read tool's view of ``text``: each line prefixed with its 1-based number and a tab.

    One rendering shared by ``read`` and the task record's reference snapshots, so a file the
    model has read whole is byte-identical to its snapshot.
    """
    return "\n".join(f"{start + i + 1}\t{line}" for i, line in enumerate(text.splitlines()))


_NUMBERED_RE = re.compile(r"^([0-9]+)\t")


def unnumbered(result: ToolResult) -> tuple[str, str]:
    """The file lines a `read` result shows, each with its newline and without its number, and the words for which lines those are.

    The registry may have put its own lines above them, and may have cut the result again inside a row."""
    rows = result.output.split("\n")
    rows = rows[[bool(_NUMBERED_RE.match(row)) for row in rows].index(True):]
    first = int(_NUMBERED_RE.match(rows[0])[1])
    last, part = first + result.metadata["lines_returned"] - 1, False
    if result.truncated:
        closing = rows.pop()
        if closing.startswith("... [output cut"):
            half = rows.pop() if len(rows) > 1 else ""
            part = len(rows) == 1 and not re.match(r"[0-9]|\[lines ", half)
            last = max(int(m[1]) for row in rows if (m := _NUMBERED_RE.match(row)))
        else:
            part = closing.startswith("[line ")
    whole = not result.truncated and (first, last) == (1, result.metadata["total_lines"])
    cover = f"the start of line {first} only" if part else WHOLE_FILE if whole else f"lines {first}-{last} only"
    return "".join(_NUMBERED_RE.sub("", row) + "\n" for row in rows), cover


class ReadTool(Tool):
    def __init__(self, result_cap: Callable[[], int] | None = None) -> None:
        super().__init__()
        self._result_cap = result_cap

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="read",
            group="fs.read",
            gate_family="allow", ingest="none", host="safe", result_origin="trusted",
            description=(
                "Read file contents. Returns the file as a string with line numbers "
                "prepended (format: 'N\\t<line>'). Supports optional line range. Refuses "
                "binary files (databases, images, archives, etc.) rather than dumping raw "
                "bytes — use bash_exec with a format-specific tool (e.g. sqlite3 for a "
                ".db file) to inspect those instead."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to the file to read.",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "First line to read (1-indexed). Default: 1.",
                        "default": 1,
                        "minimum": 1,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to read. Default: 2000.",
                        "default": 2000,
                        "minimum": 1,
                        "maximum": 10000,
                    },
                },
                "required": ["path"],
            },
            destructive=False,
            estimated_tokens=800,
        )

    async def _execute(self, path: str, offset: int = 1, limit: int = 2000) -> ToolResult:
        target = resolve_user_path(path)
        if not target.exists():
            return self.err(f"File not found: {target}", error_type="not_found")
        if target.is_dir():
            return self.err(f"Path is a directory, not a file: {target}")

        loop = asyncio.get_running_loop()
        try:
            # PRD §4: with an editor attached, read the BUFFER, not the disk — otherwise the
            # agent reasons about a version of the file the user is no longer looking at. The
            # binary sniff is a disk-path guard: a client that hands back text has already
            # decided the file is text, and an editor cannot open a SQLite database as a buffer.
            if self.file_read_hook is not None:
                text = await self.file_read_hook(target)
            else:
                raw = await loop.run_in_executor(None, read_user_file, target, MAX_READ_BYTES)
                if _looks_binary(raw[:BINARY_SNIFF_BYTES]):
                    head = (f"{target} looks like a binary file (a NUL byte in the first "
                            f"{BINARY_SNIFF_BYTES} bytes) — refusing to read it as text. ")
                    # The generic hint pointed at `bash_exec` + `sqlite3` — which, for a MEMORY
                    # STORE, is the one route the shipped deny patterns exist to close (owner
                    # order 2026-09-18). Handing the model a recipe for the blocked path is how
                    # a refusal turns into a retry loop, so the store gets its own sentence.
                    return self.err(
                        head + MEMORY_STORE_READ_GUIDANCE
                        if _is_memory_store_artifact(target)
                        else head + "For a SQLite database, use bash_exec with sqlite3 (e.g. "
                             "`sqlite3 <path> '.schema'`) instead of read.",
                        error_type="validation_error",
                    )
                text = raw.decode("utf-8", "replace")
        except FileTooLarge:
            return self.err(
                f"{target} is over {MAX_READ_BYTES} bytes, too large to read whole. Use grep to find what you "
                "need, or bash_exec with head, tail or sed -n to see part of it.",
                error_type="validation_error",
            )
        except PermissionError:
            return self.err(f"Permission denied: {target}", error_type="permission_denied")
        except OSError as exc:
            return self.err(str(exc))

        all_lines = text.splitlines()
        total_lines = len(all_lines)
        start = max(0, offset - 1)
        selected = all_lines[start : start + limit]

        numbered = render_numbered("".join(line + "\n" for line in selected), start=start)
        cap = MAX_RETURNED_CHARS if self._result_cap is None else min(self._result_cap(), MAX_RETURNED_CHARS)
        if len(numbered) <= cap:
            return self.ok(
                numbered, total_lines=total_lines, lines_returned=len(selected),
                truncated=False, original_length=None, paths=[str(target)],
            )
        n = start + 1
        cut = cut_lines(numbered.split("\n"), n, total_lines, cap)
        if cut is None:
            cut = cut_long_line(selected[0], n, total_lines, cap, head=f"{n}\t")
        return self.ok(
            cut, total_lines=total_lines, lines_returned=cut.count("\n"),
            truncated=True, original_length=len(numbered), paths=[str(target)],
        )
