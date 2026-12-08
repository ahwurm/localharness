"""`localharness run`: the stdout guard, the task and the reply, the exit status, the help contract and the signals."""
from __future__ import annotations

import io
import os
import re
import signal
import sys

import pytest

from localharness.agent.gate_types import OWN_CLI_READ_ONLY_FORMS, Verdict
from localharness.agent.verdict import OWN_CLI_DENY_REASON
from localharness.channels.errors import ChannelStartError
from localharness.cli.acp_cmd import protect_stdout
from localharness.cli.app import main
from localharness.cli.start_cmd import channel_start_exit
from tests.unit.test_gate_own_cli import MODES, isolated, make_ctx, shell, ws  # noqa: F401


def _text_stream() -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(), encoding="utf-8", write_through=True)


def test_protected_stdout_writes_text_to_stderr_and_the_undo_puts_it_back(monkeypatch):
    out, err = _text_stream(), _text_stream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    undo = protect_stdout()
    print("x")

    assert err.buffer.getvalue() == b"x\n"
    assert out.buffer.getvalue() == b""
    assert sys.stdout.buffer is out.buffer
    assert sys.stdout.isatty() is False
    undo()
    assert sys.stdout is out


def test_a_permanent_start_error_exits_78_and_any_other_exits_1(capsys):
    assert channel_start_exit(ChannelStartError("m", permanent=True)).exit_code == 78
    assert channel_start_exit(ChannelStartError("m")).exit_code == 1
    assert capsys.readouterr().err == "m\nm\n"


async def test_a_task_starting_with_a_slash_is_a_turn(tmp_path, monkeypatch):
    from localharness.core.events import TurnCompleted
    from tests.unit.run_support import drive_once

    task = "/quit and then fix the failing test"
    got = await drive_once(tmp_path, monkeypatch, task, ("fixed it",))

    users = [m["content"] for m in got.calls[0] if m["role"] == "user"]
    assert any(task in str(c) for c in users)
    [(event, reply)] = got.ends
    assert isinstance(event, TurnCompleted) and reply == "fixed it"


async def test_run_publishes_the_user_message(tmp_path, monkeypatch):
    from localharness.core.events import TurnStarted, UserMessage
    from tests.unit.run_support import drive_once

    got = await drive_once(tmp_path, monkeypatch, "list the files", ("two files",))

    kinds = [type(e) for e in got.events]
    [user] = [e for e in got.events if isinstance(e, UserMessage)]
    assert user.content == "list the files" and user.channel == "terminal"
    assert kinds.index(UserMessage) < kinds.index(TurnStarted)
    assert got.ends[0][0].session_id == user.session_id


async def test_a_childs_turn_end_is_not_the_runs_end(tmp_path, monkeypatch):
    from localharness.core.events import TurnCompleted, TurnFailed, UserMessage
    from tests.unit.run_support import drive_once

    async def child_fails(drive):
        [user] = [e for e in drive.events if isinstance(e, UserMessage)]
        await drive.bus.publish(TurnFailed(
            agent_id="child", session_id=user.session_id, reason="llm_error", detail="x",
            iterations=1, duration_seconds=0.0, parent_id="root"))
        return "all done"

    got = await drive_once(tmp_path, monkeypatch, "go", (child_fails,))

    [(event, reply)] = got.ends
    assert isinstance(event, TurnCompleted) and event.parent_id is None and reply == "all done"
    assert any(isinstance(e, TurnFailed) and e.parent_id == "root" for e in got.events)


async def test_a_turn_that_never_started_ends_the_run_with_no_event(tmp_path, monkeypatch):
    from localharness.cli.repl import OrchestratorREPL
    from tests.unit.run_support import drive_once

    async def no_turn(self, text, subtype="request", *, scheduled=False):
        return None

    monkeypatch.setattr(OrchestratorREPL, "_start_user_turn", no_turn)
    got = await drive_once(tmp_path, monkeypatch, "go")

    assert got.ends == [(None, "")]
    assert got.calls == []


async def test_run_prints_no_cannot_ask_notice(tmp_path, monkeypatch, capsys):
    from localharness.core.events import TurnCompleted
    from tests.unit.run_support import drive_once

    got = await drive_once(tmp_path, monkeypatch, "say hi")

    assert "permission prompts are disabled on this channel" not in capsys.readouterr().err
    assert isinstance(got.ends[0][0], TurnCompleted)


async def test_the_effort_notice_is_sent_before_the_channel_stops(tmp_path, monkeypatch):
    from localharness.channels.terminal import TerminalChannel
    from localharness.cli.repl import OrchestratorREPL
    from tests.unit.run_support import drive_once

    order: list[str] = []
    announce, stop = OrchestratorREPL._announce_rejected_effort_keys, TerminalChannel.stop

    async def noted_announce(self):
        order.append("announce")
        await announce(self)

    async def noted_stop(self):
        order.append("stop")
        await stop(self)

    monkeypatch.setattr(OrchestratorREPL, "_announce_rejected_effort_keys", noted_announce)
    monkeypatch.setattr(TerminalChannel, "stop", noted_stop)

    await drive_once(tmp_path, monkeypatch, "go")

    assert order == ["announce", "stop"]


class _Stream:
    def __init__(self, tty: bool) -> None:
        self.tty, self.buffer = tty, io.BytesIO()

    def isatty(self) -> bool:
        return self.tty


def test_run_without_a_task_at_a_terminal_is_a_usage_error():
    import pytest
    import typer

    from localharness.cli.run_cmd import MAX_TASK_BYTES, read_task

    def piped(data: bytes) -> _Stream:
        stream = _Stream(False)
        stream.buffer = io.BytesIO(data)
        return stream

    with pytest.raises(typer.BadParameter):
        read_task(None, _Stream(True))
    for bad in ("", "   "):
        with pytest.raises(typer.BadParameter):
            read_task(bad, piped(b"ignored"))
    with pytest.raises(typer.BadParameter):
        read_task(None, piped(b"x" * (MAX_TASK_BYTES + 1)))
    assert read_task(None, piped(b"x" * MAX_TASK_BYTES)) == "x" * MAX_TASK_BYTES
    assert read_task(" do it \n", _Stream(True)) == " do it \n"
    assert read_task(None, piped(b"fix \xff it\n")) == "fix � it\n"


def test_run_with_standard_input_closed_is_a_usage_error():
    import pytest
    import typer

    from localharness.cli.run_cmd import read_task

    class Closed(_Stream):
        @property
        def buffer(self):
            raise ValueError("I/O operation on closed file")

        @buffer.setter
        def buffer(self, value):
            pass

    for stdin in (None, Closed(False), object()):
        with pytest.raises(typer.BadParameter):
            read_task(None, stdin)


def test_a_reply_written_to_a_terminal_is_sanitised_and_to_a_pipe_is_not():
    from localharness.cli.run_cmd import write_reply

    terminal, pipe, both = _Stream(True), _Stream(False), _Stream(True)

    write_reply(terminal, "a\x1b[2Jb\rc", stdout_tty=True, stderr_tty=False)
    write_reply(pipe, "a\ud800b\x1b[2J", stdout_tty=False, stderr_tty=True)
    write_reply(both, "shown already", stdout_tty=True, stderr_tty=True)

    assert terminal.buffer.getvalue() == b"abc\n"
    assert pipe.buffer.getvalue() == "a?b\x1b[2J\n".encode()
    assert both.buffer.getvalue() == b""


@pytest.mark.skipif(os.name != "posix", reason="a descriptor of a closed pipe is POSIX")
def test_a_reply_to_a_closed_pipe_leaves_nothing_to_fail_at_exit():
    from localharness.cli.run_cmd import write_reply

    read_end, write_end = os.pipe()
    os.close(read_end)
    stream = open(write_end, "w", encoding="utf-8")

    write_reply(stream, "x", stdout_tty=False, stderr_tty=False)

    stream.flush()
    stream.close()


def test_a_reply_to_a_stream_with_no_descriptor_is_dropped():
    from localharness.cli.run_cmd import write_reply

    class Broken(_Stream):
        def __init__(self) -> None:
            super().__init__(False)
            self.buffer = self

        def write(self, data: bytes) -> int:
            raise BrokenPipeError

        def flush(self) -> None:
            raise BrokenPipeError

    write_reply(Broken(), "x", stdout_tty=False, stderr_tty=False)


def _isolated(tmp_path, monkeypatch):
    (tmp_path / "project").mkdir(exist_ok=True)
    (tmp_path / "home").mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALHARNESS_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path / "project")


def _run_stand_in(monkeypatch, reply="ok", *, ends=True, raises=None):
    from localharness.core.events import TurnCompleted

    seen = []

    async def stand_in(*args, **kw):
        seen.append(kw["once"])
        if ends is None:
            kw["once"].on_end(None, "")
        elif ends:
            kw["once"].on_end(TurnCompleted(
                agent_id="a", session_id="s", iterations=1, duration_seconds=0.0, elapsed_tokens=0, summary=""), reply)
        if raises:
            raise raises

    monkeypatch.setattr("localharness.cli.run_cmd._start_async", stand_in)
    monkeypatch.setattr("localharness.cli.run_cmd.pin_logging_to_stderr", lambda: None)
    return seen


def test_run_reads_the_task_from_stdin(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from localharness.cli.app import app

    _isolated(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text("version: '1'\n")
    seen = _run_stand_in(monkeypatch)

    result = CliRunner().invoke(app, ["run", "--config-dir", str(tmp_path)], input="do the thing\n")

    assert result.exit_code == 0
    assert [o.task for o in seen] == ["do the thing\n"]
    assert result.stdout == "ok\n"


def _run_in_process(tmp_path, monkeypatch, capsys, **stand_in):
    import typer

    from localharness.cli.run_cmd import run_app

    _isolated(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text("version: '1'\n")
    _run_stand_in(monkeypatch, **stand_in)
    names = [getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP")]
    streams, handlers = (sys.stdout, sys.stdin), [signal.getsignal(n) for n in names]
    capsys.readouterr()
    try:
        run_app("go", config_dir=str(tmp_path))
        code = 0
    except typer.Exit as exc:
        code = exc.exit_code
    assert (sys.stdout, sys.stdin) == streams
    assert [signal.getsignal(n) for n in names] == handlers
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_a_failure_after_the_reply_keeps_the_reply_and_exits_0(tmp_path, monkeypatch, capsys):
    code, out, err = _run_in_process(tmp_path, monkeypatch, capsys, raises=RuntimeError("teardown boom"))

    assert (code, out) == (0, "ok\n")
    assert "teardown boom" in err


def test_an_error_before_the_turn_exits_1_with_nothing_on_stdout(tmp_path, monkeypatch, capsys):
    code, out, err = _run_in_process(tmp_path, monkeypatch, capsys, ends=False, raises=ValueError("start boom"))

    assert (code, out) == (1, "")
    assert "start boom" in err


def test_a_turn_that_raises_exits_70_because_the_end_was_reported(tmp_path, monkeypatch, capsys):
    code, out, err = _run_in_process(tmp_path, monkeypatch, capsys, ends=None, raises=RuntimeError("turn boom"))

    assert (code, out) == (70, "")
    assert "turn boom" in err


def test_the_declaration_is_the_first_line_on_standard_error(tmp_path, monkeypatch, capsys):
    from localharness.cli.run_cmd import DECLARATION_LINE, run_app
    from localharness.core import run_folder

    _isolated(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text("version: '1'\n")
    _run_stand_in(monkeypatch)
    monkeypatch.setattr("localharness.cli.run_cmd.pin_logging_to_stderr", lambda: print("pinned", file=sys.stderr))
    begin = run_folder.begin

    def noisy(*args, **kw):
        print("WARNING no scratch this session", file=sys.stderr)
        return begin(*args, **kw)

    monkeypatch.setattr(run_folder, "begin", noisy)

    run_app("go", config_dir=str(tmp_path), disposable_machine=True)

    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == DECLARATION_LINE
    assert lines.index("pinned") < lines.index("WARNING no scratch this session")


def test_run_exits_2_for_an_empty_or_oversized_task(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from localharness.cli.app import app
    from localharness.cli.run_cmd import MAX_TASK_BYTES

    _isolated(tmp_path, monkeypatch)
    seen = _run_stand_in(monkeypatch)
    cases = [([], ""), ([""], ""), (["   "], ""), ([], "x" * (MAX_TASK_BYTES + 1)), ([], "  \n")]

    codes = [CliRunner().invoke(app, ["run", *argv, "--config-dir", str(tmp_path)], input=data).exit_code
             for argv, data in cases]

    assert codes == [2] * len(cases)
    assert seen == []


def test_run_never_asks_at_a_terminal(tmp_path, monkeypatch):
    from localharness.cli.repl import OrchestratorREPL
    from localharness.cli.run_cmd import run_app
    from tests.unit.run_support import offline_session

    class Terminal:
        def isatty(self):
            return True

        def read(self, *a):
            raise AssertionError("a run read the terminal")

        close = flush = lambda self: None

    offline_session(tmp_path, monkeypatch)
    terminal = Terminal()
    monkeypatch.setattr(sys, "stdin", terminal)
    during = {}
    run_once = OrchestratorREPL._run_once

    async def watched(self, once):
        gate = self._session_gate()
        during.update(tty=sys.stdin.isatty(), text=sys.stdin.read(), can_ask=self._channel.can_ask,
                      asker=gate.asker, operator=gate.local_operator)
        await run_once(self, once)

    monkeypatch.setattr(OrchestratorREPL, "_run_once", watched)

    run_app("go", config_dir=str(tmp_path))

    assert during == {"tty": False, "text": "", "can_ask": False, "asker": None, "operator": False}
    assert sys.stdin is terminal


def test_run_without_a_config_exits_78(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from localharness.cli.app import app

    _isolated(tmp_path, monkeypatch)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr("localharness.cli.run_cmd.pin_logging_to_stderr", lambda: None)

    result = CliRunner().invoke(app, ["run", "x", "--config-dir", str(empty)])

    assert result.exit_code == 78
    assert result.stdout == ""
    assert f"No config.yaml in {empty}" in result.stderr.replace("\n", "")
    assert "Welcome to LocalHarness" in result.stderr


def test_the_harness_writes_only_the_reply_to_stdout(tmp_path, monkeypatch):
    from tests.unit.run_support import invoke_run

    result = invoke_run(tmp_path, monkeypatch, ["say hi"], ("the reply",))

    assert result.exit_code == 0
    assert result.stdout == "the reply\n"
    assert result.stderr.strip()


def test_the_reply_is_not_repeated_at_a_terminal(tmp_path, monkeypatch):
    from localharness.cli.run_cmd import run_app
    from tests.unit.run_support import offline_session

    class Terminal(_Stream):
        def write(self, text):
            return len(text)

        def flush(self):
            pass

    offline_session(tmp_path, monkeypatch, ("the reply",))
    out, err = Terminal(True), Terminal(True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    run_app("say hi", config_dir=str(tmp_path))

    assert out.buffer.getvalue() == b""
    assert sys.stdout is out


def test_a_refused_call_shows_on_stderr(tmp_path, monkeypatch):
    from tests.conftest import FakeLLMResponse, FakeToolCall
    from tests.unit.run_support import invoke_run

    call = FakeLLMResponse(
        content=None, tool_calls=[FakeToolCall(id="c1", name="bash_exec", arguments={"command": "touch refused-file"})])

    result = invoke_run(tmp_path, monkeypatch, ["make a file"], (call, "could not"))

    assert result.exit_code == 0
    assert result.stdout == "could not\n"
    assert "permission denied" in result.stderr and "bash_exec" in result.stderr
    assert not (tmp_path / "project" / "refused-file").exists()


def test_the_usage_line_names_the_task_once():
    from typer.testing import CliRunner

    from localharness.cli.app import app

    result = CliRunner().invoke(app, ["run", "--help"], env={"COLUMNS": "120"})

    assert "[OPTIONS] [TASK]" in result.output and "[[TASK]]" not in result.output


def test_run_help_carries_the_contract():
    from typer.testing import CliRunner

    from localharness.cli.app import app
    from localharness.cli.start_cmd import EXIT_FAILED, EXIT_LIMIT, EXIT_REFUSED, EXIT_SOFTWARE, EXIT_UNAVAILABLE

    result = CliRunner().invoke(app, ["run", "--help"], env={"COLUMNS": "120"})

    assert result.exit_code == 0
    lines = [line.strip() for line in result.stdout.splitlines()]
    rows = [
        "0    the model ended the turn with a reply; check the work",
        "3    stopped at a limit or a stop: actions, time, or the kill file",
        "4    the turn failed: the model was stuck, its output was unusable,",
        "or the server answered with an error or too slowly",
        "69   the model server became unavailable during the turn (refused,",
        "429, 502, 503, 504); try again later",
        "70   localharness failed",
        "78   no config.yaml, or a refusal only you can fix",
        "1    another start-up failure, such as a model server that is not",
        "running before the turn starts or does not serve the model",
        "2    usage error",
        "130, 143, 129   ended by Ctrl-C, TERM or HUP",
    ]
    assert [row for row in rows if row not in lines] == []
    flat = " ".join(result.stdout.replace("│", " ").split())
    for sentence in (
        "Do one task and exit. Nothing is asked: a call that needs your approval is refused, and "
        "permissions.mode in config decides what runs without asking. With no TASK, the task is read "
        "from standard input until it ends.",
        "The reply is written to standard output and everything else to standard error. "
        "On any status but 0, standard output is empty.",
        "A run stops after channels.unattended_max_actions tool calls per agent (usually 100), "
        "the machine setting every unattended session shares.",
        'Example: localharness run "fix the failing test" && pytest',
        "Trust this project for this run: its MCP servers start. A project nobody has opened runs guarded "
        "and refuses most commands (not under --disposable-machine).",
    ):
        assert sentence in flat
    leading = {m[1] for line in rows if (m := re.match(r"(\d+)(?:, \d+)*\s{2,}\S", line))}
    assert leading == {str(n) for n in (0, EXIT_LIMIT, EXIT_FAILED, EXIT_UNAVAILABLE, EXIT_SOFTWARE, EXIT_REFUSED, 1, 2, 130)}


def test_run_help_shows_the_disposable_machine_option_and_what_it_does_not_protect():
    from typer.testing import CliRunner

    from localharness.cli.app import app

    result = CliRunner().invoke(app, ["run", "--help"], env={"COLUMNS": "120"})

    flat = " ".join(result.stdout.replace("│", " ").split())
    assert result.exit_code == 0
    assert "--disposable-machine" in flat
    assert (
        "Declare this machine disposable: nothing is asked and the shipped deny list is off, for this run only. "
        "Patterns you added beyond the shipped list, and recorded refusals, stay (the agent's own code can still "
        "delete the file that holds them). NOT protected: the network, "
        "a key in the config or environment, a mounted Docker socket or directory. For a container or a VM; "
        "what other tools call --yolo."
    ) in flat


RUN_SHAPES = (
    'localharness run "fix it"',
    'localharness run --trust-project "fix it"',
    "echo task | localharness run",
    'env -u LOCALHARNESS_COMMIT localharness run "x"',
    'uv run localharness run "x"',
    'python -m localharness run "x"',
)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("command", RUN_SHAPES)
def test_the_agent_cannot_launch_run(ws, mode, command):  # noqa: F811
    result = shell(make_ctx(ws, mode=mode), command)

    assert result.verdict is Verdict.DENY
    if mode != "read-only":
        assert result.reason == OWN_CLI_DENY_REASON


def test_run_is_not_a_read_only_form_of_the_harness_s_own_command():
    assert [form for form in OWN_CLI_READ_ONLY_FORMS if form[:1] == ("run",)] == []


@pytest.mark.parametrize("marker", ("1", "private"))
def test_run_refuses_itself_when_the_marker_is_set(isolated, monkeypatch, marker):  # noqa: F811
    monkeypatch.setenv("LOCALHARNESS_COMMIT", marker)
    monkeypatch.setattr(sys, "argv", ["localharness", "run", "x"])

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == OWN_CLI_DENY_REASON


@pytest.mark.skipif(os.name != "posix", reason="signals and the guard are POSIX")
def test_sigterm_during_a_turn_tears_down_and_dies_by_sigterm(tmp_path):
    from tests.unit.run_support import run_child_until_signalled

    code, out, err = run_child_until_signalled(tmp_path, signal.SIGTERM)

    assert code == -signal.SIGTERM
    assert out == ""
    assert "TEARDOWN-REACHED-THE-CLIENT" in err


@pytest.mark.skipif(os.name != "posix", reason="signals and the guard are POSIX")
def test_ctrl_c_ends_the_run(tmp_path):
    from tests.unit.run_support import run_child_until_signalled

    code, out, err = run_child_until_signalled(tmp_path, signal.SIGINT)

    assert code == -signal.SIGINT
    assert out == ""
    assert "TEARDOWN-REACHED-THE-CLIENT" in err


@pytest.mark.skipif(os.name != "posix", reason="signals and the guard are POSIX")
def test_a_run_leaves_the_signal_handlers_as_it_found_them(tmp_path, monkeypatch):
    from tests.unit.run_support import invoke_run

    names = ("SIGINT", "SIGTERM", "SIGHUP")
    before = [signal.getsignal(getattr(signal, n)) for n in names]

    result = invoke_run(tmp_path, monkeypatch, ["say hi"], ("hi",))

    assert result.exit_code == 0
    assert [signal.getsignal(getattr(signal, n)) for n in names] == before


@pytest.mark.skipif(os.name != "posix", reason="signals and the guard are POSIX")
def test_a_child_that_never_waits_for_its_model_fails_with_its_stderr(tmp_path):
    from tests.unit.run_support import run_child_until_signalled

    with pytest.raises(AssertionError, match="never printed MODEL-WAITING"):
        run_child_until_signalled(tmp_path, signal.SIGTERM, wait=0.05)
