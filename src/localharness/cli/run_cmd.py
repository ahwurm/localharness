"""`localharness run`: do one task, write only the reply to standard output, exit by how the turn ended."""
from __future__ import annotations

from typing import Any

import typer

from localharness.cli.start_cmd import EXIT_FAILED, EXIT_LIMIT, EXIT_SOFTWARE, EXIT_UNAVAILABLE
from localharness.core.events import TurnCompleted
from localharness.core.sanitize import sanitize_for_display

MAX_TASK_BYTES = 1 << 20

STATUS_BY_REASON: dict[str, int] = {
    "budget_exceeded": EXIT_LIMIT,
    "kill_file": EXIT_LIMIT,
    "stuck_detected": EXIT_FAILED,
    "llm_error": EXIT_FAILED,
    "server_unavailable": EXIT_UNAVAILABLE,
    "internal_error": EXIT_SOFTWARE,
}


def exit_status(event: Any) -> int:
    if event is None:
        return EXIT_SOFTWARE
    return 0 if isinstance(event, TurnCompleted) else STATUS_BY_REASON[event.reason]


def _is_tty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def read_task(task: str | None, stdin: Any) -> str:
    if task is None and _is_tty(stdin):
        raise typer.BadParameter("give the task as an argument or on standard input", param_hint="TASK")
    raw = task.encode("utf-8", errors="replace") if task is not None else stdin.buffer.read(MAX_TASK_BYTES + 1)
    if len(raw) > MAX_TASK_BYTES:
        raise typer.BadParameter(f"the task is longer than {MAX_TASK_BYTES} bytes", param_hint="TASK")
    text = task if task is not None else raw.decode("utf-8", errors="replace")
    if not text.strip():
        raise typer.BadParameter("the task is empty", param_hint="TASK")
    return text


def write_reply(stream: Any, reply: str, *, stdout_tty: bool, stderr_tty: bool) -> None:
    if stdout_tty and stderr_tty:
        return
    text = sanitize_for_display(reply) if stdout_tty else reply
    try:
        stream.buffer.write(f"{text}\n".encode("utf-8", errors="replace"))
        stream.buffer.flush()
    except BrokenPipeError:
        pass
