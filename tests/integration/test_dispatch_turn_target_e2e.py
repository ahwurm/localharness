"""A send answers the turn it belongs to, driven through the real start over the stand-in."""
from __future__ import annotations

import asyncio

from tests.conftest import FakeLLMResponse
from tests.dispatch_support import at_a_terminal, install_fake_discord, isolate_discord_env
from tests.integration.test_guardrails_from_global_dir_e2e import _let_the_stub_tokenizer_run_a_turn
from tests.integration.test_workspace_cli_surface_e2e import _offline_provider
from tests.unit.test_start_cmd import _capture_start_console, _stub_start_boundaries

SETTINGS = "dispatch:\n  enabled: true\n  discord:\n    token: tkn\n    allow: ['42']\n    channels: ['7']\n"
REPLY = "pong from the model"
LATE = "a line sent once the turn is over"


async def _wait_for(pred, what: str, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        if loop.time() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0.01)


async def test_target_belongs_to_running_turn(tmp_path, monkeypatch):
    isolate_discord_env(monkeypatch, tmp_path)
    fake = install_fake_discord(monkeypatch)
    at_a_terminal(monkeypatch)

    from localharness.cli.repl import OrchestratorREPL
    from localharness.plugins import resolve

    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda e: True)
    real_run = OrchestratorREPL.run

    async def feeder(repl):
        await _wait_for(lambda: fake.client is not None and "on_message" in fake.client.events,
                        "the channel to register its gateway handlers")
        await repl._channel.send_notice("a line sent before any turn")
        await fake.deliver(fake.message(42, 7, "hello"))
        await _wait_for(lambda: ("send", "c7", REPLY) in fake.log, "the reply to be posted")
        await _wait_for(lambda: repl._bracket is None, "the loop to close the turn's bracket")
        await repl._channel.send_notice(LATE)
        await fake.deliver(fake.message(42, 7, "/quit"))

    async def run(self):
        feed = asyncio.ensure_future(feeder(self))
        try:
            await real_run(self)
        finally:
            feed.cancel()

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=run)
    _offline_provider(tmp_path)
    with (tmp_path / "config.yaml").open("a", encoding="utf-8") as f:
        f.write(SETTINGS)
    _let_the_stub_tokenizer_run_a_turn(monkeypatch)
    _capture_start_console(monkeypatch)

    async def model(self, messages, tools=None, on_token=None, **_):
        return FakeLLMResponse(content=REPLY), None

    monkeypatch.setattr("localharness.provider.client.LLMClient.stream_complete", model)

    from localharness.cli.start_cmd import _start_async
    await asyncio.wait_for(
        _start_async(None, False, False, str(tmp_path), channel_mode="discord"), 60
    )

    assert ("send", "c7", REPLY) in fake.log, fake.log
    assert [r for r in fake.log if r[1] == "c10042"] == [("send", "c10042", LATE)], fake.log
    assert fake.owner_lookups == [42]


async def test_slash_reply_answers_its_message(tmp_path, monkeypatch):
    isolate_discord_env(monkeypatch, tmp_path)
    fake = install_fake_discord(monkeypatch)
    at_a_terminal(monkeypatch)

    from localharness.cli.repl import NOTHING_PENDING, OrchestratorREPL
    from localharness.plugins import resolve

    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda e: True)
    real_run = OrchestratorREPL.run

    async def feeder(repl):
        await _wait_for(lambda: fake.client is not None and "on_message" in fake.client.events,
                        "the channel to register its gateway handlers")
        await fake.deliver(fake.message(42, 7, "hello"))
        await _wait_for(lambda: ("send", "c7", REPLY) in fake.log, "the reply to be posted")
        await _wait_for(lambda: repl._bracket is None, "the loop to close the turn's bracket")
        await fake.deliver(fake.message(42, 8, "/pending"))
        await _wait_for(lambda: ("send", "c8", NOTHING_PENDING) in fake.log, "the slash reply")
        await fake.deliver(fake.message(42, 8, "/quit"))

    async def run(self):
        feed = asyncio.ensure_future(feeder(self))
        try:
            await real_run(self)
        finally:
            feed.cancel()

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=run)
    _offline_provider(tmp_path)
    with (tmp_path / "config.yaml").open("a", encoding="utf-8") as f:
        f.write(SETTINGS.replace("channels: ['7']", "channels: ['7', '8']"))
    _let_the_stub_tokenizer_run_a_turn(monkeypatch)
    _capture_start_console(monkeypatch)

    async def model(self, messages, tools=None, on_token=None, **_):
        return FakeLLMResponse(content=REPLY), None

    monkeypatch.setattr("localharness.provider.client.LLMClient.stream_complete", model)

    from localharness.cli.start_cmd import _start_async
    await asyncio.wait_for(
        _start_async(None, False, False, str(tmp_path), channel_mode="discord"), 60
    )

    assert ("send", "c7", REPLY) in fake.log and ("send", "c8", NOTHING_PENDING) in fake.log, fake.log
    assert [r for r in fake.log if r[1] == "c10042"] == [], fake.log
