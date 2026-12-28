"""The approval card: what a held call says about itself, built once and rendered at two sizes."""
from __future__ import annotations

import difflib
import math
import os
import time
import unicodedata
from dataclasses import replace
from pathlib import Path
from stat import S_ISREG
from typing import Callable, Optional

from localharness.agent.gate import call_text, escape_call_text
from localharness.agent.gate_types import (
    NOT_SHOWN_LINE,
    PROTECTED_KIND_FALLBACK,
    SYSTEM_FILE_KIND,
    TOOL_SCRIPT_UNCONFIRMED,
    Card,
    PermissionRequest,
    review_wait_s,
)
from localharness.agent.verdict import CODE_EXEC_TOOLS, SHELL_COMMAND_PARAMS
from localharness.tools.builtin.paths import git_bash_path

HELD_FALLBACK = "it needs your approval"
HELD_FALLBACK_LONG = "The harness has no longer explanation for this kind of call."

CLASS_REASONS: dict[str, tuple[str, str]] = {
    "shell-destructive": (
        "it deletes or overwrites something and cannot be undone",
        "A command that deletes or overwrites cannot be taken back, so it asks every time. A wrong yes loses the data it names.",
    ),
    "protected-path": (
        "it changes a file the harness protects",
        "A protected path is a file or folder that decides what runs or who you are signed in as, so it asks every time. A wrong yes lets the agent change what every later session does.",
    ),
    "no-boundary": (
        "it writes where there is no project boundary",
        "This session has no project boundary, so every write asks. A wrong yes lets the agent write anywhere you can.",
    ),
    "edit-outside": (
        "it writes outside the project",
        "A write outside the project reaches files this session was not opened for. A wrong yes changes something that is not part of this work.",
    ),
    "edit-unreviewed": (
        "it edits a file and this channel shows no diff to review",
        "This channel cannot show the edit before it is made. A wrong yes changes the file without you having seen how.",
    ),
    TOOL_SCRIPT_UNCONFIRMED: (
        "it runs a tool script that is new or changed",
        "The script is new or changed since you last confirmed your tool scripts. A wrong yes runs code you have not read.",
    ),
    "shell-unfamiliar": (
        "it runs a command not seen in this workspace before",
        "You have not yet answered for this command here. A wrong yes runs it with your permissions.",
    ),
    "interpreter-inline": (
        "it runs code typed into the command",
        "The code is inside the command, so the command's name says little about what it does. A wrong yes runs that code with your permissions.",
    ),
    "code-exec": (
        "it runs code",
        "The agent wrote code and asks to run it. A wrong yes runs it with your permissions.",
    ),
    "delegate": (
        "it hands work to another agent",
        "A subagent starts with its own instructions and its own tool calls. A wrong yes lets it act without you seeing each step first.",
    ),
    "tool-unfamiliar": (
        "it uses a tool not seen here before",
        "The harness cannot tell what this tool changes. A wrong yes lets it act without a closer check.",
    ),
    "mcp": (
        "it calls a tool from an MCP server",
        "An MCP server is a program the harness did not write, and what its tool does is its own business. A wrong yes lets it act with the access you gave the server.",
    ),
    "network-host": (
        "it contacts a host not seen here before",
        "The call reaches a host you have not answered for. A wrong yes sends a request there and reads what comes back.",
    ),
    "owner-review": (
        "you asked to approve each call of this kind",
        "you set this tool to ask you before each call",
    ),
    "workspace-trust": (
        "it asks you to trust this project",
        "A trusted project's own settings load and its agents and tools run. A wrong yes lets a stranger's files steer this session.",
    ),
}

KIND_CONSEQUENCE: dict[str, str] = {
    "a skill": "instructions every later session follows",
    "an agent file": "what the agent is and may do",
    "the harness's config": "settings it trusts at start",
    "a plugin": "code the harness loads",
    "your saved permissions": "what is already allowed",
    "a shell startup file": "it runs in every new terminal",
    "a git hook": "it runs on git commands",
    "git's own files": "they decide what git runs and where it pushes",
    "a credentials file": "keys that sign in as you",
    "a browser sign-in": "a session that signs in as you",
    "a runtime the harness installed": "code the harness launches",
    "a startup entry": "it runs at login",
    SYSTEM_FILE_KIND: "outside this project",
    PROTECTED_KIND_FALLBACK: "the harness keeps it out of the agent's hands",
}

SEE_KEY = "Press e to see all of it before you answer."
SEE_PENDING = "Run /pending {id} to see all of it before you answer."
SEE_REACT = "React 🔎 to see all of it before you answer."

SAYS_MAX_CHARS = 120
LINE_MAX_CHARS = 300
REVIEW_CLAUSE = "No answer within {minutes} minutes: not run, and no more are asked in this run."
SHELL_LIMIT = 300
TARGET_LIMIT = 80
DIFF_MAX_BYTES = 256 * 1024
CONTENT_PARAMS = frozenset({"old_string", "new_string", "content"})
NO_REASON = "(gave no reason)"
SECRET_REFUSAL = "diff not shown: a secret file"
LARGE_REFUSAL = "diff not shown: larger than 256 KB"
IRREGULAR_REFUSAL = "diff not shown: not a regular file"
UNREADABLE_REFUSAL = "diff not shown: not readable"
SIZE_UNKNOWN = "size unknown"


def parked_text(pending: object) -> str:
    """A parked call as a phone shows it: the brief card, else the call line."""
    card = getattr(getattr(pending, "request", None), "card", None)
    return brief(card, SEE_PENDING.format(id=pending.id)) if card is not None else getattr(pending, "rendering", "")


def cut(text: str, width: int) -> str:
    """The text, or its first characters and an ellipsis when it is wider than `width`."""
    return text if len(text) <= width else text[: max(width - 1, 0)] + "…"


def _target(request: PermissionRequest) -> str:
    params = request.tool_params
    for name in (SHELL_COMMAND_PARAMS.get(request.tool_name), "code", "path"):
        if isinstance(params.get(name), str):
            return params[name]
    return next((v for v in params.values() if isinstance(v, str)), "")


def _yes_means(request: PermissionRequest, parked: bool) -> str:
    if parked:
        return "this exact call, once; the agent runs it again"
    if request.grantable:
        return f"once, or always for {escape_call_text(request.key or request.tool_name, one_line=True)} in this workspace"
    return "this call, once; it is asked every time"


def build(
    request: PermissionRequest, purpose: object, *, parked: bool, stat: str, workspace: Path,
    label: str = "", source: Optional[str] = None, pending_id: Optional[int] = None, note: str = "",
    line: Optional[str] = None, ask_timeout_s: float | None = None,
) -> Card:
    if line is not None:
        clean = "".join(ch for ch in line if unicodedata.category(ch) not in ("Cc", "Cf"))[:LINE_MAX_CHARS]
        line = f"{clean} {REVIEW_CLAUSE.format(minutes=math.ceil(review_wait_s(ask_timeout_s) / 60))}"
    says = escape_call_text(purpose, one_line=True)[:SAYS_MAX_CHARS].rstrip() if isinstance(purpose, str) else ""
    held, held_long = CLASS_REASONS.get(request.klass, (HELD_FALLBACK, HELD_FALLBACK_LONG))
    if request.klass == "protected-path" and request.touched:
        verb, kind = request.touched
        held = f"it {verb} {kind}: {KIND_CONSEQUENCE.get(kind, KIND_CONSEQUENCE[PROTECTED_KIND_FALLBACK])}"
    more = len(request.asks) - 1
    if more > 0:
        held += f", and {more} more reason{'s' if more > 1 else ''}"
    long_lines = [
        f"{CLASS_REASONS.get(klass, (HELD_FALLBACK, HELD_FALLBACK_LONG))[1]} ({escape_call_text(phrase, one_line=True)})"
        for klass, phrase in request.asks] or [held_long]
    if request.trusts_pages:
        long_lines.append(
            "This run has read text from the web or an MCP server "
            f"({escape_call_text(source or '', one_line=True)}). That text can steer what the agent says and does.")
    tool = request.tool_name
    shown = {k: v for k, v in request.tool_params.items() if k not in CONTENT_PARAMS or tool not in ("edit", "write")}
    runs_code = tool in SHELL_COMMAND_PARAMS or tool in CODE_EXEC_TOOLS
    return Card(
        says=says or None,
        read_outside=request.trusts_pages,
        held=held,
        held_long="\n".join(long_lines),
        label=escape_call_text(label, "", one_line=True) + (" " if label else ""),
        tool=escape_call_text(tool, "", one_line=True),
        target=line if line is not None else escape_call_text(_target(request), one_line=True),
        change=stat,
        limit=len(line) if line is not None else SHELL_LIMIT if runs_code else TARGET_LIMIT,
        yes_means=_yes_means(request, parked),
        call=line if line is not None else call_text(tool, shown, workspace) + (f"\n{NOT_SHOWN_LINE}" if runs_code else ""),
        pending_id=pending_id,
        note=note,
    )


def _head(card: Card, wrap: Callable[[str], str], wrap_call: bool) -> list[str]:
    label = "Agent says (after reading web or MCP text):" if card.read_outside else "Agent says:"
    return [f"{label} {wrap(card.says) if card.says else NO_REASON}", f"Held because: {card.held}",
            wrap(card.call_line) if wrap_call else card.call_line]


def brief(card: Card, see: str = "", *, code: bool = False, wrap_call: bool = True) -> str:
    """Three lines, then a fourth saying part of the call is cut and how to see it."""
    lines = _head(card, (lambda text: f"`{text}`") if code else str, wrap_call)
    if card.cut:
        lines.append(f"Part of this call is not shown. {see}".rstrip())
    return "\n".join([*lines, *([card.note] if card.note else [])])


def full(card: Card, diff: str = "") -> str:
    """The card with the target whole, what a yes covers, the whole call, and the change."""
    head = f"All of #{card.pending_id}" if card.pending_id is not None else "All of this call"
    return "\n".join(filter(None, [
        head, brief(replace(card, limit=len(card.target))), card.held_long,
        f"Yes means: {card.yes_means}", card.call, diff]))


def _counts(old: str, new: str) -> str:
    ops = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines()).get_opcodes()
    added = sum(j2 - j1 for tag, i1, i2, j1, j2 in ops if tag != "equal")
    removed = sum(i2 - i1 for tag, i1, i2, j1, j2 in ops if tag != "equal")
    return f"+{added} −{removed} lines"


def _read(path: Path, secret: Callable[[str], bool]) -> tuple[Optional[str], str]:
    """The file's text and no refusal, no text and a refusal line, or no text and no refusal when it is absent."""
    try:
        real = Path(os.path.realpath(path))
        if secret(str(path)) or secret(str(real)):
            return None, SECRET_REFUSAL
        info = os.stat(real)
        if not S_ISREG(info.st_mode):
            return None, IRREGULAR_REFUSAL
        if info.st_size > DIFF_MAX_BYTES:
            return None, LARGE_REFUSAL
        fd = os.open(real, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0))
        with os.fdopen(fd, "rb") as fh:
            data = fh.read(DIFF_MAX_BYTES + 1)
    except FileNotFoundError:
        return None, ""
    except (OSError, ValueError):
        return None, UNREADABLE_REFUSAL
    return (None, LARGE_REFUSAL) if len(data) > DIFF_MAX_BYTES else (data.decode("utf-8", "replace"), "")


def _unified(old: str, new: str) -> str:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), n=3, lineterm=""))[2:]
    return f"diff against the file as of {time.strftime('%H:%M')}\n" + ("\n".join(lines) or "no change")


def change_text(
    request: PermissionRequest, workspace: Path, mask: Callable[[str], str], secret: Callable[[str], bool],
) -> tuple[str, str]:
    """The stat and the diff block for an edit or a write: the only place the card reads a file."""
    params = request.tool_params
    path = params.get("path")
    new = params.get("new_string" if request.tool_name == "edit" else "content")
    if request.tool_name not in ("edit", "write") or not isinstance(path, str) or not isinstance(new, str):
        return "", ""
    old_string = params.get("old_string")
    if request.tool_name == "edit" and not isinstance(old_string, str):
        return "", ""
    try:
        target = Path(git_bash_path(path)).expanduser()  # the file the write or edit tool opens
    except RuntimeError:
        target = Path(path)
    text, refusal = _read(target if target.is_absolute() else Path(workspace) / target, secret)
    if request.tool_name == "edit":
        stat_text = _counts(old_string, new)
        if refusal:
            return stat_text, escape_call_text(f"{refusal}\n" + "\n".join(f"+{line}" for line in mask(new).splitlines()))
        whole = text.replace(old_string, new, -1 if params.get("replace_all") else 1) if text and old_string in text else None
        before, after = (text, whole) if whole is not None else (old_string, new)
        return stat_text, escape_call_text(_unified(mask(before), mask(after)))
    if refusal:
        return SIZE_UNKNOWN, escape_call_text(f"{refusal}\n" + "\n".join(f"+{line}" for line in mask(new).splitlines()))
    appending = params.get("mode") == "append"
    if text is None:
        return f"new file, {len(new.splitlines())} lines", escape_call_text(_unified("", mask(new)))
    after = text + new if appending else new
    return (f"+{len(new.splitlines())} lines" if appending else _counts(text, new)), escape_call_text(_unified(mask(text), mask(after)))
