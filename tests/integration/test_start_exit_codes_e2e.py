"""`localharness start`'s exit code tells a supervisor whether to start it again, driven through the real CLI."""
from __future__ import annotations

import errno
import os

import pytest
import typer
from typer.testing import CliRunner

from localharness.channels.errors import ChannelStartError
from localharness.cli.app import app
from localharness.core.bus import EventBus
from localharness.core.filelock import LockHeld, try_lock
from localharness.dispatch.adapters.discord import DiscordAdapter
from localharness.dispatch.channel import LOCK_HELD_LINE, DispatchChannel
from tests.dispatch_support import install_fake_discord, isolate_discord_env
from tests.integration.test_workspace_cli_surface_e2e import _offline_provider
from tests.unit.test_start_cmd import _stub_start_boundaries

TOKEN = "tok-SENTINEL-exit-codes"
SETTINGS = f"dispatch:\n  enabled: true\n  discord:\n    token: {TOKEN}\n    allow: ['42']\n    channels: ['7']\n"


def _flat(text: str) -> str:
    return " ".join((text or "").replace("│", " ").split())


def _drive(tmp_path, monkeypatch, *, settings=SETTINGS, login=None, probe=None):
    isolate_discord_env(monkeypatch, tmp_path)
    fake = install_fake_discord(monkeypatch)

    from localharness.cli.repl import OrchestratorREPL
    from localharness.plugins import resolve

    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda e: True)
    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=OrchestratorREPL.run)
    if probe is not None:
        monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", probe)
    _offline_provider(tmp_path)
    with (tmp_path / "config.yaml").open("a", encoding="utf-8") as f:
        f.write(settings)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    if login is not None:
        fake.module.Client.start = login(fake)
    result = CliRunner().invoke(
        app, ["start", "--channel", "discord", "--no-input", "--config-dir", str(tmp_path)])
    return result, fake


def _ended_cleanly(result) -> None:
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)


@pytest.mark.parametrize(
    ("fails", "code"),
    [("LoginFailure", 78), ("PrivilegedIntentsRequired", 78), (None, 1)],
    ids=["rejected-token", "intent-off", "network-down"],
)
def test_a_discord_login_failure_exits_with_what_a_retry_can_do(tmp_path, monkeypatch, fails, code):
    def login(fake):
        async def start(self, token):
            if fails is None:
                raise OSError(errno.ENETUNREACH, "Network is unreachable")
            raise getattr(fake.module, fails)(f"Improper token has been passed: {token}")
        return start

    result, _ = _drive(tmp_path, monkeypatch, login=login)

    assert result.exit_code == code, result.output
    _ended_cleanly(result)
    assert "Discord login failed" in _flat(result.output)
    assert (fails or "OSError") in _flat(result.output)
    assert TOKEN not in result.output and TOKEN not in result.stderr


def _plugin_that_will_not_start(monkeypatch):
    from localharness.dispatch.plugin import DispatchPlugin

    async def start(self, ctx):
        raise RuntimeError("settings exploded")

    monkeypatch.setattr(DispatchPlugin, "start", start)


@pytest.mark.parametrize(
    ("settings", "says", "breaks"),
    [
        (SETTINGS.replace("['42']", "[]"), "allowlist empty", None),
        (SETTINGS.replace(f"    token: {TOKEN}\n", ""), "bot token missing", None),
        (SETTINGS.replace("enabled: true", "enabled: false"), "which is off", None),
        (SETTINGS, "which did not start", _plugin_that_will_not_start),
    ],
    ids=["empty-allowlist", "no-token", "plugin-off", "plugin-failed"],
)
def test_a_fault_only_a_person_can_fix_exits_78(tmp_path, monkeypatch, settings, says, breaks):
    if breaks is not None:
        breaks(monkeypatch)
    result, fake = _drive(tmp_path, monkeypatch, settings=settings)

    assert result.exit_code == 78, result.output
    _ended_cleanly(result)
    assert says in _flat(result.output)
    assert fake.client is None


def test_a_model_server_that_does_not_answer_exits_1(tmp_path, monkeypatch):
    async def silent(llm, max_retries=3, delay=2.0):
        return (False, None, None, "Connection error.")

    result, fake = _drive(tmp_path, monkeypatch, probe=silent)

    assert result.exit_code == 1, result.output
    assert fake.client is None


def test_second_session_on_token_refuses(tmp_path, monkeypatch):
    holder = try_lock(tmp_path / "dispatch" / "discord.lock")
    try:
        result, fake = _drive(tmp_path, monkeypatch)
    finally:
        holder.close()

    assert result.exit_code == 1, result.output
    _ended_cleanly(result)
    assert LOCK_HELD_LINE.format(channel="discord", pid=os.getpid()) in _flat(result.output)
    assert fake.client is None


def test_a_lock_that_cannot_be_taken_exits_78_and_names_the_file(tmp_path, monkeypatch):
    lock = tmp_path / "dispatch" / "discord.lock"
    lock.mkdir(parents=True)
    result, fake = _drive(tmp_path, monkeypatch)

    assert result.exit_code == 78, result.output
    _ended_cleanly(result)
    assert str(lock) in _flat(result.output)
    assert fake.client is None


@pytest.mark.parametrize("reading", [True, False])
def test_start_gives_the_gate_the_terminal_reading_when_it_attaches_the_channel(tmp_path, monkeypatch, reading):
    from localharness.agent.gate import PermissionGate

    seen = []

    def spy(self, channel, *, operator=False):
        seen.append(operator)
        raise typer.Exit(78)

    monkeypatch.setattr(PermissionGate, "attach_channel", spy)
    monkeypatch.setattr("localharness.cli.workspace.local_operator", lambda no_input: reading)
    _drive(tmp_path, monkeypatch)

    assert seen == [reading]


def _channel(tmp_path):
    return DispatchChannel(EventBus(), {"adapter": DiscordAdapter(token="t"), "allow": {"42"},
                                        "config_dir": tmp_path})


@pytest.mark.asyncio
async def test_a_started_channel_holds_the_lock_past_stop(tmp_path, monkeypatch):
    isolate_discord_env(monkeypatch, tmp_path)
    install_fake_discord(monkeypatch)
    ch = _channel(tmp_path)
    path = tmp_path / "dispatch" / "discord.lock"
    await ch.start()
    try:
        with pytest.raises(LockHeld) as held:
            try_lock(path)
        assert held.value.pid == str(os.getpid())
        await ch.stop()
        with pytest.raises(LockHeld):
            try_lock(path)
    finally:
        ch._lock.close()


@pytest.mark.asyncio
async def test_a_failed_login_holds_no_lock(tmp_path, monkeypatch):
    isolate_discord_env(monkeypatch, tmp_path)
    fake = install_fake_discord(monkeypatch)

    async def refused(self, token):
        raise RuntimeError("no gateway")

    monkeypatch.setattr(fake.module.Client, "start", refused)
    ch = _channel(tmp_path)
    with pytest.raises(ChannelStartError):
        await ch.start()
    again = try_lock(tmp_path / "dispatch" / "discord.lock")
    again.close()


@pytest.mark.asyncio
async def test_a_subscribe_that_fails_holds_no_lock(tmp_path, monkeypatch):
    isolate_discord_env(monkeypatch, tmp_path)
    install_fake_discord(monkeypatch)
    ch = _channel(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("bus closed")

    monkeypatch.setattr(ch.bus, "subscribe", broken)
    with pytest.raises(RuntimeError):
        await ch.start()
    try_lock(tmp_path / "dispatch" / "discord.lock").close()
