"""The exit status of a one-task run, read from the root turn's end."""
from __future__ import annotations

import typing

from localharness.cli import start_cmd
from localharness.cli.run_cmd import STATUS_BY_REASON, exit_status
from localharness.core.events import TurnCompleted, TurnFailed, TurnFailReason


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
