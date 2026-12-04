"""`localharness start`'s exit code tells a supervisor whether to start it again, driven through the real CLI."""
from __future__ import annotations

import errno

import pytest
from typer.testing import CliRunner

from localharness.cli.app import app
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
