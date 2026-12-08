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
