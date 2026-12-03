"""Bot-alone checks against the real Discord API, run with LOCALHARNESS_LIVE_DISCORD=1, _TOKEN and _OWNER set."""
from __future__ import annotations

import os

import pytest

from localharness.dispatch.adapters.discord import DiscordAdapter
from tests.dispatch_support import isolate_discord_env

pytestmark = pytest.mark.live_discord

LINE = "localharness live check"


def _env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        pytest.fail(f"{name} is not set")
    return value


def _target() -> tuple[str, str]:
    return _env("LOCALHARNESS_LIVE_DISCORD_TOKEN"), _env("LOCALHARNESS_LIVE_DISCORD_OWNER")


async def _ignore(*_args) -> None:
    return None


async def test_bot_logs_in(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    token, _owner = _target()
    adapter = DiscordAdapter(token)
    await adapter.connect(_ignore, _ignore)
    try:
        assert adapter._client.user is not None
    finally:
        await adapter.close()


async def test_bot_messages_the_owner(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    token, owner = _target()
    adapter = DiscordAdapter(token)
    await adapter.connect(_ignore, _ignore)
    try:
        conversation = await adapter.owner_conversation(owner)
        sent = await adapter.send(conversation, LINE)
        assert sent.id and sent.channel.id == conversation.id
    finally:
        await adapter.close()
