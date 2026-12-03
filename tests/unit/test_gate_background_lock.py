"""A session no person at a terminal started cannot be loosened from its channel."""
from __future__ import annotations

import io
from pathlib import Path

import pytest

from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import Decision, PermissionRequest
from localharness.config.grants import GrantStore
from localharness.core.bus import EventBus


def _gate(tmp_path: Path, **kw) -> PermissionGate:
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    return PermissionGate(boundary=workspace, workspace=workspace,
                          grants=GrantStore(tmp_path / "grants.yaml"), mode="guarded", **kw)


class _Remote:
    can_ask = True

    def __init__(self, channel_id: str, answer: str = "allow_always") -> None:
        self.channel_id = channel_id
        self.answer = answer
        self.seen: list[PermissionRequest] = []
        self.sent: list[tuple[str, dict | None]] = []

    async def ask_permission(self, request: PermissionRequest) -> Decision:
        self.seen.append(request)
        return Decision(kind=self.answer)

    async def send_message(self, text, agent_id=None, metadata=None) -> None:
        self.sent.append((text, metadata))


class _Local(_Remote):
    local_operator = True


@pytest.mark.parametrize("channel_id", ["discord", "mobile"])
def test_background_session_is_headless_remote(tmp_path, channel_id):
    gate = _gate(tmp_path)
    gate.attach_channel(_Remote(channel_id), operator=False)
    assert gate.background is True


def test_discord_started_at_a_tty_is_not_background(tmp_path):
    gate = _gate(tmp_path)
    gate.attach_channel(_Remote("discord"), operator=True)
    assert gate.background is False


def test_piped_terminal_is_not_background(tmp_path, monkeypatch):
    from localharness.channels.terminal import TerminalChannel

    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO("do the thing\n"))
    channel = TerminalChannel(EventBus(), {}, history_file=str(tmp_path / ".h"))
    gate = _gate(tmp_path)
    gate.attach_channel(channel)
    assert channel.local_operator is False
    assert gate.background is False
    acp = _gate(tmp_path)
    acp.attach_channel(_Local("acp"))
    assert acp.background is False


def test_no_reading_means_background(tmp_path):
    gate = _gate(tmp_path)
    assert gate.background is False
    gate.attach_channel(_Remote("discord"))
    assert gate.background is True
