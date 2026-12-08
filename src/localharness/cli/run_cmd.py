"""`localharness run`: do one task, write only the reply to standard output, exit by how the turn ended."""
from __future__ import annotations

import asyncio
import os
import sys
import traceback
from typing import Annotated, Any

import click
import typer

from localharness.channels.errors import ChannelStartError
from localharness.cli.acp_cmd import pin_logging_to_stderr, protect_stdout
from localharness.cli.start_cmd import (
    EXIT_FAILED,
    EXIT_LIMIT,
    EXIT_SOFTWARE,
    EXIT_UNAVAILABLE,
    _start_async,
    channel_start_exit,
    err_console,
)
from localharness.cli.workspace import run_home
from localharness.core import run_folder
from localharness.core.events import TurnCompleted
from localharness.core.sanitize import sanitize_for_display

RUN_HELP = """Do one task and exit. Nothing is asked: a call that needs your approval is
refused, and permissions.mode in config decides what runs without asking.
With no TASK, the task is read from standard input until it ends.

The reply is written to standard output and everything else to standard
error. On any status but 0, standard output is empty.

\b
  0    the model ended the turn with a reply; check the work
  3    stopped at a limit or a stop: actions, time, or the kill file
  4    the turn failed: the model was stuck, its output was unusable,
       or the server answered with an error or too slowly
  69   the model server became unavailable during the turn (refused,
       429, 502, 503, 504); try again later
  70   localharness failed
  78   no config.yaml, or a refusal only you can fix
  1    another start-up failure, such as a model server that is not
       running before the turn starts or does not serve the model
  2    usage error
  130, 143, 129   ended by Ctrl-C, TERM or HUP

A run stops after channels.unattended_max_actions tool calls per agent
(usually 100), the machine setting every unattended session shares.

Example: localharness run "fix the failing test" && pytest"""

DECLARATION_LINE = (
    "disposable machine declared: nothing is asked and the shipped deny list is off. Deny patterns you added "
    "beyond the shipped list still apply. NOT protected: the network, keys in config or environment, mounted "
    "directories."
)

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
    try:
        raw = task.encode("utf-8", errors="replace") if task is not None else stdin.buffer.read(MAX_TASK_BYTES + 1)
    except (AttributeError, ValueError):
        raise typer.BadParameter("standard input is closed", param_hint="TASK") from None
    if len(raw) > MAX_TASK_BYTES:
        raise typer.BadParameter(f"the task is longer than {MAX_TASK_BYTES} bytes", param_hint="TASK")
    text = task if task is not None else raw.decode("utf-8", errors="replace")
    if not text.strip():
        raise typer.BadParameter("the task is empty", param_hint="TASK")
    return text


def _silence(stream: Any) -> None:
    """Point a stream's descriptor at the null device so the flush at interpreter exit cannot fail."""
    try:
        fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(fd, stream.fileno())
        finally:
            os.close(fd)
    except (AttributeError, OSError, ValueError):
        pass


def write_reply(stream: Any, reply: str, *, stdout_tty: bool, stderr_tty: bool) -> None:
    if stdout_tty and stderr_tty:
        return
    text = sanitize_for_display(reply) if stdout_tty else reply
    try:
        stream.buffer.write(f"{text}\n".encode("utf-8", errors="replace"))
        stream.buffer.flush()
    except BrokenPipeError:
        _silence(stream)


def run_app(
    task: Annotated[str | None, typer.Argument(
        metavar="[TASK]", show_default=False,
        help="What to do. Without it, standard input is the task.")] = None,
    agent: Annotated[str | None, typer.Option("--agent", "-a", help="Run this agent")] = None,
    model: Annotated[str | None, typer.Option(
        "--model", "-m",
        help="Use this model for THIS run only (never persisted). Must already be served.")] = None,
    config_dir: Annotated[str | None, typer.Option(
        "--config-dir", envvar="LOCALHARNESS_DIR", show_default=False,
        help="Config directory. Default: $LOCALHARNESS_DIR, else $LOCALHARNESS_HOME, else ~/.localharness.",
    )] = None,
    trust_project: Annotated[bool, typer.Option(
        "--trust-project",
        help="Trust this project for this run: its MCP servers start. A project nobody has opened "
             "runs guarded and refuses most commands (not under --disposable-machine).")] = False,
    disposable_machine: Annotated[bool, typer.Option(
        "--disposable-machine",
        help="Declare this machine disposable: nothing is asked and the shipped deny list is off, for this run "
             "only. Patterns you added beyond the shipped list, and recorded refusals, stay (the agent's own code "
             "can still delete the file that holds them). NOT protected: "
             "the network, a key in the config or environment, a mounted Docker socket or directory. For a "
             "container or a VM; what other tools call --yolo.")] = False,
) -> None:
    """Do one task and exit."""
    from localharness.cli.repl import Once
    from localharness.config.paths import resolve_config_dir
    from localharness.core.interrupt import install

    text = read_task(task, sys.stdin)
    if disposable_machine:
        err_console.print(DECLARATION_LINE, markup=False, soft_wrap=True)
    pin_logging_to_stderr()
    run = run_folder.begin(resolve_config_dir(config_dir), private=False, home=run_home(config_dir))
    real_stdin, real_stdout = sys.stdin, sys.stdout
    stdout_tty, stderr_tty = _is_tty(sys.stdout), _is_tty(sys.stderr)
    status = [EXIT_SOFTWARE]
    ended = []
    devnull = undo = guard = None

    def say(line: str) -> None:
        err_console.print(line, style="dim", markup=False, soft_wrap=True)

    def on_end(event: Any, reply: str) -> None:
        ended.append(True)
        status[0] = exit_status(event)
        if status[0] == 0:
            write_reply(real_stdout, reply, stdout_tty=stdout_tty, stderr_tty=stderr_tty)

    try:
        sys.stdin = devnull = open(os.devnull)
        undo = protect_stdout()
        guard = install(("SIGINT", "SIGTERM", "SIGHUP"), lambda: run_folder.end(run, say=say))
        try:
            asyncio.run(_start_async(
                agent, False, False, config_dir, channel_mode="terminal", subagents=False, model_override=model,
                list_models=False, no_input=True, trust_project=trust_project, run=run, guard=guard,
                once=Once(text, on_end, disposable=disposable_machine)))
        finally:
            guard.idle()
    except ChannelStartError as exc:
        raise channel_start_exit(exc) from None
    except asyncio.CancelledError:
        pass
    except (typer.Exit, click.exceptions.Abort, click.ClickException):
        raise
    except Exception:
        traceback.print_exc()
        if not ended:
            status[0] = 1
    finally:
        run_folder.end(run, say=say)
        if undo:
            undo()
        sys.stdin = real_stdin
        if devnull:
            devnull.close()
        if guard:
            guard.restore()
    if status[0]:
        raise typer.Exit(status[0])
