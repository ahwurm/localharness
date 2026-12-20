"""Bot-alone checks against the real Discord API, run with LOCALHARNESS_LIVE_DISCORD=1, _TOKEN and _OWNER set."""
from __future__ import annotations

import os

import pytest

from localharness.core.bus import EventBus
from localharness.dispatch.adapters.discord import DiscordAdapter, _read_images
from localharness.dispatch.channel import DispatchChannel
from tests.dispatch_support import isolate_discord_env
from tests.unit.test_image_content import png_bytes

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


async def test_owner_send_is_cut_at_2000_characters(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    token, owner = _target()
    adapter = DiscordAdapter(token)
    sent = []
    send = adapter.send

    async def keep(conversation, text):
        sent.append(await send(conversation, text))
        return sent[-1]

    adapter.send = keep
    channel = DispatchChannel(EventBus(), {"adapter": adapter, "allow": [owner], "owner": owner, "ack": ""})
    await channel.start()
    try:
        await channel.turn_started("schedule")
        text = "x" * 4500
        await channel.send_message(text)
        assert [len(m.content) for m in sent] == [2000, 2000, 500]
        assert "".join(m.content for m in sent) == text
    finally:
        await channel.stop()


async def test_bot_uploads_a_file_to_the_owner(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    token, owner = _target()
    picture = tmp_path / "check.png"
    picture.write_bytes(png_bytes(8, 8))
    adapter = DiscordAdapter(token)
    await adapter.connect(_ignore, _ignore)
    try:
        sent = await adapter.send_file(await adapter.owner_conversation(owner), picture, "image/png")
        assert len(sent.attachments) == 1
    finally:
        await adapter.close()


async def test_bot_logs_in_again_after_closing(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    token, owner = _target()
    first = DiscordAdapter(token)
    await first.connect(_ignore, _ignore)
    await first.close()
    second = DiscordAdapter(token)
    await second.connect(_ignore, _ignore)
    try:
        sent = await second.send(await second.owner_conversation(owner), LINE)
        assert sent.id
    finally:
        await second.close()


async def test_bot_reacts_to_its_own_message(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    token, owner = _target()
    adapter = DiscordAdapter(token)
    await adapter.connect(_ignore, _ignore)
    try:
        conversation = await adapter.owner_conversation(owner)
        sent = await adapter.send(conversation, LINE)
        await adapter.react(sent, "✅")
        shown = await conversation.fetch_message(sent.id)
        assert "✅" in [str(r.emoji) for r in shown.reactions]
    finally:
        await adapter.close()


async def test_bot_downloads_the_image_it_sent(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    token, owner = _target()
    picture = tmp_path / "check.png"
    picture.write_bytes(png_bytes(8, 8))
    adapter = DiscordAdapter(token)
    await adapter.connect(_ignore, _ignore)
    try:
        sent = await adapter.send_file(await adapter.owner_conversation(owner), picture, "image/png")
        parts, notes = await _read_images(sent)
        assert len(parts) == 1 and notes == []
    finally:
        await adapter.close()
