"""A Discord session started with no person at a terminal is a background session, through the real start over the stand-in."""
from __future__ import annotations

import asyncio

import pytest

from tests.conftest import FakeLLMResponse
from tests.dispatch_support import at_a_terminal, install_fake_discord, isolate_discord_env
from tests.integration.test_guardrails_from_global_dir_e2e import _let_the_stub_tokenizer_run_a_turn
from tests.integration.test_workspace_cli_surface_e2e import _offline_provider
from tests.unit.test_start_cmd import _capture_start_console, _stub_start_boundaries

SETTINGS = "dispatch:\n  enabled: true\n  discord:\n    token: tkn\n    allow: ['42']\n    channels: ['7']\n"
REPLY = "pong from the model"
START_MODE = "guarded"
CANNOT_ASK_LINE = (
    "no trust record for this project and nobody can be asked: running guarded, which refuses what it "
    "would ask about. Pass --trust-project (it also starts the MCP servers the project names) or run "
    "localharness start here once.")
START_LINES_TO_OWNER = [("send", "c10042", CANNOT_ASK_LINE)]


async def _wait_for(pred, what: str, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        if loop.time() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("how", ["headless", "at_a_terminal"])
async def test_a_headless_discord_start_is_a_background_session(tmp_path, monkeypatch, how):
    isolate_discord_env(monkeypatch, tmp_path)
    fake = install_fake_discord(monkeypatch)
    if how == "at_a_terminal":
        at_a_terminal(monkeypatch)

    from localharness.cli.repl import OrchestratorREPL
    from localharness.plugins import resolve

    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda e: True)
    real_run = OrchestratorREPL.run
    seen: dict = {}
    hello = fake.message(42, 7, "hello")

    async def feeder(repl):
        await _wait_for(lambda: fake.client is not None and "on_message" in fake.client.events,
                        "the channel to register its gateway handlers")
        seen["gate"], seen["channel"] = repl._session_gate(), repl._channel
        await fake.deliver(hello)
        await _wait_for(lambda: ("send", "c7", REPLY) in fake.log, "the reply to be posted")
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

    background = how == "headless"
    assert seen["gate"].background is background
    assert seen["channel"].background is background
    assert seen["gate"].mode == START_MODE
    ack = ("react", f"m{hello.id}", "✅")
    assert ack in fake.log and ("send", "c7", REPLY) in fake.log, fake.log
    before_ack = [r for r in fake.log[:fake.log.index(ack)] if r[1] == "c10042"]
    assert before_ack == (START_LINES_TO_OWNER if background else []), fake.log
