"""The helpers `acp` and one-shot runs share: the stdout guard and the start-failure exit."""
from __future__ import annotations

import io
import sys

from localharness.channels.errors import ChannelStartError
from localharness.cli.acp_cmd import protect_stdout
from localharness.cli.start_cmd import channel_start_exit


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
