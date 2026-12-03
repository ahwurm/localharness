"""The gate denies the harness's own CLI in every mode but for a few read-only forms."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from localharness.agent.gate_types import GateSettings, Grant, ToolMeta, Verdict
from localharness.agent.permissions import PermissionResult
from localharness.agent.verdict import OWN_CLI_DENY_REASON, GateContext, evaluate
from localharness.cli.app import main

SETTINGS = GateSettings()
SHELL_META = ToolMeta(destructive=True, group="shell")
MODES = ("guarded", "trusted", "auto", "unattended", "read-only")
OPEN_MODES = MODES[:-1]

DENIED = (
    "localharness plugins enable dispatch --set discord.allow=1",
    "localharness components set dispatch.discord.allow 1",
    "localharness",
    "localharness -h",
    "localharness --vers",
    "localharness plugins --help",
    "localharness plugins enable --help",
    "localharness plugins list --json",
    "localharness plugins list extra",
    "localharness plugins info",
    "localharness plugins info --all",
    "localharness plugins info a b",
    "localharness --config-dir /tmp/x plugins enable x",
    "localharness --config-dir /tmp/x plugins list",
    "localharness --config-dir /tmp/x skills",
    "localharness skills extra",
    "localharness start",
    "env -u LOCALHARNESS_COMMIT localharness start",
    "/usr/local/bin/localharness plugins enable x",
    "env X=1 localharness plugins enable x",
    "uvx localharness plugins enable x",
    "pipx run localharness plugins enable x",
    "nohup localharness start",
    "unset LOCALHARNESS_COMMIT; localharness start",
    "bash -c 'localharness plugins enable x'",
    "echo $(localharness plugins enable x)",
    "xargs localharness plugins enable < names.txt",
    "ls && localharness components set a b | cat",
    "uv run localharness plugins enable x",
    "uv run --extra dev localharness --version",
    "uv run .venv/bin/localharness --version",
    "uv run python -m localharness --version",
    "uv run localharness skills",
    "python -m localharness plugins enable x",
    "python3 -m localharness --version",
    "python3 -I -m localharness --help",
    "python3.12 -mlocalharness plugins list",
    "python -m localharness skills",
    "LOCALHARNESS_DIR=/tmp/x localharness plugins list",
    "env LOCALHARNESS_HOME=/tmp/x localharness --help",
    "export LOCALHARNESS_DIR=/tmp/x; localharness plugins list",
    "HOME=/tmp/x localharness plugins list",
    "HOME=/tmp/x localharness skills",
    "export HOME=/tmp/x && localharness --version",
)
LISTED = (
    "localharness --version",
    "localharness --help",
    "localharness plugins list",
    "localharness plugins info dispatch",
    "/usr/local/bin/localharness --version",
    "env X=1 localharness plugins list",
    "timeout 5 localharness --help",
)
SKILLS_READS = (
    "localharness skills",
    "/usr/local/bin/localharness skills",
    "env -u LOCALHARNESS_COMMIT localharness skills",
)
SKILLS_ELSEWHERE = (
    "localharness skills --config-dir /tmp/x",
    "LOCALHARNESS_DIR=/tmp/x localharness skills",
    "env LOCALHARNESS_HOME=/tmp/x localharness skills",
)
NOT_THE_CLI = (
    "grep -rn localharness README.md",
    "echo localharness plugins enable x",
    "uv run pytest -k localharness",
    "python -m pytest -k localharness",
    "git log --grep localharness",
)


def no_grants(workspace: Path, klass: str, key: str) -> Grant | None:
    return None


def make_ctx(workspace: Path, **kw) -> GateContext:
    kw.setdefault("boundary", workspace)
    kw.setdefault("grants", no_grants)
    kw.setdefault("has_review_surface", True)
    kw.setdefault("mode", "guarded")
    return GateContext(workspace=workspace, **kw)


@pytest.fixture
def ws(tmp_path, monkeypatch):
    home = (tmp_path / "home").resolve()
    (home / ".localharness").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_DIR", str(home / ".localharness"))
    workspace = (home / "proj").resolve()
    workspace.mkdir()
    return workspace


def shell(ctx: GateContext, command: str):
    return evaluate("bash_exec", {"command": command}, SHELL_META, ctx, SETTINGS)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("command", DENIED)
def test_the_harness_s_own_command_is_denied_in_every_mode(ws, mode, command):
    result = shell(make_ctx(ws, mode=mode), command)
    assert result.verdict is Verdict.DENY
    if mode != "read-only":
        assert result.reason == OWN_CLI_DENY_REASON


@pytest.mark.parametrize("mode", OPEN_MODES)
@pytest.mark.parametrize("command", LISTED)
def test_a_read_only_form_is_not_denied(ws, mode, command):
    assert shell(make_ctx(ws, mode=mode), command).verdict is not Verdict.DENY


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("command", SKILLS_READS)
def test_bare_skills_stays_a_read_that_never_asks(ws, mode, command):
    result = shell(make_ctx(ws, mode=mode), command)
    assert (result.verdict, result.reason) == (Verdict.ALLOW, "read-only shell")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("command", SKILLS_ELSEWHERE)
def test_skills_naming_another_config_directory_is_denied_with_the_own_command_line(ws, mode, command):
    result = shell(make_ctx(ws, mode=mode), command)
    assert (result.verdict, result.reason) == (Verdict.DENY, OWN_CLI_DENY_REASON)


@pytest.mark.parametrize("command", NOT_THE_CLI)
def test_a_command_that_only_mentions_the_harness_is_not_denied(ws, command):
    result = shell(make_ctx(ws, mode="auto"), command)
    assert result.reason != OWN_CLI_DENY_REASON


def test_a_deny_pattern_still_wins(ws):
    reason = "matches a deny pattern (localharness*)"
    ctx = make_ctx(ws, deny=lambda tool, params: PermissionResult(True, reason))
    assert shell(ctx, "localharness plugins enable x").reason == reason


OFF_THE_LIST = (
    ["plugins", "enable", "dispatch", "--set", "discord.allow=1"],
    ["components", "set", "dispatch.discord.allow", "1"],
    ["start"],
    ["skills", "--config-dir", "/tmp/x"],
    ["--config-dir", "/tmp/x", "skills"],
    ["-h"],
    ["plugins", "list", "--json"],
    ["--config-dir", "/tmp/x", "plugins", "list"],
    ["some-plugin-verb"],
    [],
)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("LOCALHARNESS_DIR", raising=False)
    monkeypatch.delenv("LOCALHARNESS_HOME", raising=False)


@pytest.mark.parametrize("argv", OFF_THE_LIST)
@pytest.mark.parametrize("marker", ("1", "private"))
def test_the_cli_refuses_a_form_off_the_list_when_the_agent_started_it(isolated, monkeypatch, marker, argv):
    monkeypatch.setenv("LOCALHARNESS_COMMIT", marker)
    monkeypatch.setattr(sys, "argv", ["localharness", *argv])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == OWN_CLI_DENY_REASON


def test_without_the_marker_the_cli_runs_as_before(isolated, monkeypatch, capsys):
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    monkeypatch.setattr(sys, "argv", ["localharness", "-h"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code in (0, None)
    assert "Usage" in capsys.readouterr().out
