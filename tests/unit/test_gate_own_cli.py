"""The gate denies the harness's own CLI in every mode but for a few read-only forms."""
from __future__ import annotations

from pathlib import Path

import pytest

from localharness.agent.gate_types import GateSettings, Grant, ToolMeta, Verdict
from localharness.agent.verdict import OWN_CLI_DENY_REASON, GateContext, evaluate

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
)
LISTED = (
    "localharness --version",
    "localharness --help",
    "localharness plugins list",
    "localharness plugins info dispatch",
)
SKILLS_READS = ("localharness skills",)
SKILLS_ELSEWHERE = ("localharness skills --config-dir /tmp/x",)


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
