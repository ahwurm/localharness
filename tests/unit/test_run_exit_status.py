"""The exit status of a one-task run, read from the root turn's end."""
from __future__ import annotations

import typing

from typer.testing import CliRunner

from localharness.cli import start_cmd
from localharness.cli.app import app
from localharness.cli.run_cmd import STATUS_BY_REASON, exit_status
from localharness.core.events import TurnCompleted, TurnFailed, TurnFailReason
from localharness.provider.client import ProviderConnectionError, ProviderTimeoutError
from tests.conftest import FakeLLMResponse, FakeToolCall
from tests.unit.run_support import invoke_run, offline_session


def _failed(reason: str) -> TurnFailed:
    return TurnFailed(agent_id="a", session_id="s", reason=reason, detail="x", iterations=1, duration_seconds=0.0)


def test_each_turn_ending_has_its_exit_status():
    done = TurnCompleted(agent_id="a", session_id="s", iterations=1, duration_seconds=0.0, elapsed_tokens=0, summary="")
    reasons = ("budget_exceeded", "stuck_detected", "llm_error", "kill_file", "server_unavailable", "internal_error")

    assert exit_status(done) == 0
    assert [exit_status(_failed(r)) for r in reasons] == [3, 4, 4, 3, 69, 70]
    assert exit_status(None) == 70


def test_every_turn_failed_reason_has_a_status():
    named = {start_cmd.EXIT_LIMIT, start_cmd.EXIT_FAILED, start_cmd.EXIT_UNAVAILABLE, start_cmd.EXIT_SOFTWARE}

    assert set(typing.get_args(TurnFailReason)) == set(STATUS_BY_REASON)
    assert set(STATUS_BY_REASON.values()) <= named


def _call(n: int) -> FakeLLMResponse:
    return FakeLLMResponse(
        content=None, tool_calls=[FakeToolCall(id=f"c{n}", name="bash_exec", arguments={"command": f"echo {n}"})])


def _stand_in(monkeypatch, end):
    async def start(*args, **kw):
        end(kw["once"])

    monkeypatch.setattr("localharness.cli.run_cmd._start_async", start)


def test_a_run_ends_with_the_status_of_how_its_turn_ended(tmp_path, monkeypatch):
    def run(script, **kw):
        return invoke_run(tmp_path, monkeypatch, ["go"], script, **kw)

    done = run(("the reply",))
    assert (done.exit_code, done.stdout) == (0, "the reply\n")

    down = run((ProviderConnectionError("refused"), ProviderConnectionError("refused")), fail_fast=True)
    assert (down.exit_code, down.stdout) == (69, "")

    slow = run((ProviderTimeoutError("too slow"),))
    assert (slow.exit_code, slow.stdout) == (4, "")

    _stand_in(monkeypatch, lambda once: None)
    never = run(())
    assert (never.exit_code, never.stdout) == (70, "")

    _stand_in(monkeypatch, lambda once: once.on_end(None, ""))
    nothing = run(())
    assert (nothing.exit_code, nothing.stdout) == (70, "")


def test_a_run_stopped_by_the_action_limit_names_the_key_on_stderr(tmp_path, monkeypatch):
    script = (*(_call(n) for n in range(6)), "wrap up")

    result = invoke_run(tmp_path, monkeypatch, ["go"], script, config="channels:\n  unattended_max_actions: 3\n")

    assert result.exit_code == 3
    assert result.stdout == ""
    assert "channels.unattended_max_actions" in result.stderr


def test_a_model_server_down_before_the_turn_exits_1(tmp_path, monkeypatch):
    async def silent(llm, max_retries=3, delay=2.0):
        return (False, None, None, "Connection error.")

    offline_session(tmp_path, monkeypatch)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", silent)

    result = CliRunner().invoke(app, ["run", "go", "--config-dir", str(tmp_path)])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "model endpoint unreachable" in " ".join(result.stderr.split())


def test_a_start_up_error_exits_1_with_nothing_on_stdout(tmp_path, monkeypatch):
    offline_session(tmp_path, monkeypatch)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(cfg.read_text().replace("provider:\n", "provider:\n  timeout_seconds: 5\n", 1))

    result = CliRunner().invoke(app, ["run", "go", "--config-dir", str(tmp_path)])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "timeout >= 300" in " ".join(result.stderr.split())


async def _run_once_with(turn):
    import asyncio
    from types import SimpleNamespace

    from localharness.cli.repl import Once, OrchestratorREPL

    async def nothing(*_):
        pass

    async def start_turn(*_):
        return asyncio.ensure_future(turn())

    repl = object.__new__(OrchestratorREPL)
    repl._channel = SimpleNamespace(start=nothing, stop=nothing)
    repl._bus = SimpleNamespace(subscribe=lambda *a, **k: object(), unsubscribe=lambda s: None)
    repl._agent = SimpleNamespace(current_session_id="s")
    repl._establish_workspace_trust = nothing
    repl._start_user_turn = start_turn
    repl._announce_rejected_effort_keys = nothing
    ends = []
    try:
        await repl._run_once(Once("go", lambda event, reply: ends.append((event, reply))))
    except BaseException as exc:  # noqa: BLE001
        return ends, exc
    return ends, None


async def test_a_turn_that_raises_reports_its_end_once_and_reraises():
    async def turn():
        raise RuntimeError("turn boom")

    ends, exc = await _run_once_with(turn)

    assert ends == [(None, "")]
    assert isinstance(exc, RuntimeError)


async def test_a_cancelled_turn_reports_no_end():
    import asyncio

    async def turn():
        raise asyncio.CancelledError

    ends, exc = await _run_once_with(turn)

    assert ends == []
    assert isinstance(exc, asyncio.CancelledError)
