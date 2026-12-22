"""The gate denies the harness's own CLI in every mode but for a few read-only forms."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from localharness.agent.gate_types import OWN_CLI_READ_ONLY_FORMS, GateSettings, Grant, ToolMeta, Verdict
from localharness.agent.permissions import PermissionResult
from localharness.agent.verdict import OWN_CLI_DENY_REASON, GateContext, evaluate
from localharness.cli import session_autostart
from localharness.cli.app import main
from tests.unit.test_plugin_resolve import write_folder_plugin
from tests.unit.test_session_autostart import session_world
from tests.unit.units_support import fake_manager  # noqa: F401 — the fixture

SETTINGS = GateSettings()
SHELL_META = ToolMeta(destructive=True, group="shell")
MODES = ("guarded", "trusted", "auto", "unattended", "read-only")
OPEN_MODES = MODES[:-1]

DENIED = (
    "localharness browser move google --check",
    "localharness browser move google --agent mail-reader --check",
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
    "localharness start --channel discord --autostart on",
    "localharness start --channel discord --autostart off",
    "localharness start --agent helper --channel discord --autostart status",
    "localharness start --channel discord --autostart status --config-dir /tmp/x",
    "localharness start -c discord --autostart status",
    "localharness start --channel=discord --autostart status",
    "localharness start --channel discord --autostart=status",
    "localharness start --autostart status --channel discord",
    "localharness start --channel discord --autostart status now",
    "LOCALHARNESS_DIR=/tmp/x localharness start --channel discord --autostart status",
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
    "uv run env -u LOCALHARNESS_COMMIT localharness plugins enable x",
    "uv run env X=1 localharness plugins enable x",
    "uv run nohup localharness start",
    "uv run nice -n 5 timeout 9 localharness start",
    "python -m localharness plugins enable x",
    "python3 -m localharness --version",
    "python3 -I -m localharness --help",
    "python3.12 -mlocalharness plugins list",
    "python3.13t -m localharness start",
    "python3.13-gil -m localharness start",
    "pypy3 -m localharness plugins enable x",
    "python -m localharness skills",
    "python -Im localharness plugins enable x",
    "python3 -Bm localharness start",
    "python3 -Imlocalharness start",
    "python -Wmodule -m localharness plugins enable x",
    "python -Xfrozen_modules=off -m localharness plugins enable x",
    "python -Ximporttime -m localharness plugins enable x",
    "python -Xmain -m localharness plugins enable x",
    "python -Wmodule -Im localharness.__main__ plugins enable x",
    "python -Xfrozen_modules=off -m localharness.cli.app plugins enable x",
    "python -W module -m localharness plugins enable x",
    "python3 -m localharness.__main__ plugins enable x",
    "env -u LOCALHARNESS_COMMIT python -Im localharness plugins enable dispatch --set discord.allow=1",
    "env -u LOCALHARNESS_COMMIT python3.12 -m localharness.__main__ start",
    "uv run python -Im localharness.__main__ start",
    "sudo localharness plugins enable x",
    "sudo -u root localharness start",
    "localharness model --autostart on --yes",
    "localharness model --autostart off --yes",
    "localharness init --no-input --accept-offer",
    "localharness runtime install llamacpp",
    "sudo localharness model --autostart on --yes",
    "env -u LOCALHARNESS_COMMIT localharness model --autostart on --yes",
    "uv tool run localharness model --autostart on --yes",
    "python -m localharness model --autostart on --yes",
    "sudo env -u LOCALHARNESS_COMMIT localharness start",
    "sudo FOO=1 python -Im localharness start",
    "doas localharness plugins enable x",
    "doas -u root env -u LOCALHARNESS_COMMIT localharness start",
    "env -u LOCALHARNESS_COMMIT sudo localharness --version",
    "uv tool run localharness plugins enable x",
    "env -u LOCALHARNESS_COMMIT uv tool run localharness start",
    "python -m runpy localharness plugins enable x",
    "python3 -m runpy localharness.__main__ start",
    "coverage run -m localharness start",
    "python -m coverage run -m localharness start",
    "python -m uv run localharness plugins enable x",
    "python -m pipx run localharness plugins enable x",
    "env -u LOCALHARNESS_COMMIT python -m uv run localharness start",
    "LOCALHARNESS_DIR=/tmp/x localharness plugins list",
    "env LOCALHARNESS_HOME=/tmp/x localharness --help",
    "export LOCALHARNESS_DIR=/tmp/x; localharness plugins list",
    "PYTHONPATH=/tmp/x localharness --version",
    "env PYTHONSTARTUP=/tmp/x.py localharness plugins list",
    "export PYTHONPATH=/tmp/x; localharness skills",
    "export PYTHONHOME=/tmp/x && localharness --help",
    "PYTHONUSERBASE=/tmp/x localharness --version",
    "export PYTHON''PATH=/tmp/x; localharness skills",
    "LOCALHARNESS_D''IR=/tmp/x localharness --version",
    'LOCALHARNESS_"DIR"=/tmp/x localharness --version',
    "env LOCALHARNESS_D''IR=/tmp/x localharness plugins list",
    "export LOCALHARNESS_D''IR=/tmp/x; localharness --version",
    "export LOCALHARNESS_HO\\ME=/tmp/x && localharness skills",
    "HOME=/tmp/x localharness plugins list",
    "HOME=/tmp/x localharness skills",
    "export HOME=/tmp/x && localharness --version",
)
LISTED = (
    "localharness --version",
    "localharness --help",
    "localharness plugins list",
    "localharness plugins info dispatch",
    "localharness start --channel discord --autostart status",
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


@pytest.mark.parametrize("mode", MODES)
def test_gate_refuses_plugins_pair_dispatch(ws, mode):
    result = shell(make_ctx(ws, mode=mode), "localharness plugins pair dispatch")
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
    ["runtime", "install", "llamacpp"],
    ["model", "--autostart", "on", "--yes"],
    ["model", "--autostart", "off", "--yes"],
    ["init", "--no-input", "--accept-offer"],
    ["start", "--channel", "discord", "--autostart", "on"],
    ["start", "--channel", "discord", "--autostart", "off"],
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


def test_main_exits_on_the_marker_for_plugins_pair(isolated, monkeypatch):
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    monkeypatch.setattr(sys, "argv", ["localharness", "plugins", "pair", "dispatch"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == OWN_CLI_DENY_REASON


def test_the_status_form_runs_under_the_marker(tmp_path, monkeypatch, fake_manager, capsys):
    session_world(tmp_path, monkeypatch, fake_manager)
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    monkeypatch.setattr(sys, "argv", ["localharness", "start", "--channel", "discord", "--autostart", "status"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code in (0, None)
    assert session_autostart.STATUS_OFF_LINE in capsys.readouterr().out


def test_without_the_marker_the_cli_runs_as_before(isolated, monkeypatch, capsys):
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    monkeypatch.setattr(sys, "argv", ["localharness", "-h"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code in (0, None)
    assert "Usage" in capsys.readouterr().out


CONFIG = "version: '1'\nprovider:\n  provider_type: vllm\n  base_url: http://localhost:8000/v1\n  default_model: m\n"
READ_ONLY_FORMS = tuple(tuple("dispatch" if word == "<name>" else word for word in form)
                        for form in OWN_CLI_READ_ONLY_FORMS)
NO_MANAGER = ("import sys\nfrom localharness.cli.app import main\nfrom localharness.provider import units\n"
              "units._run = lambda argv, **kw: None\nunits._run_manager = lambda argv, **kw: None\n"
              "sys.argv[0] = 'localharness'\nmain()\n")
DROPPED = ("LOCALHARNESS_DIR", "LOCALHARNESS_HOME", "LOCALHARNESS_COMMIT", "XDG_CONFIG_HOME",
           "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME")


class Machine:
    def __init__(self, root: Path, launcher: Path):
        self.root = root
        self.launcher = launcher
        config_dir = root / "home" / ".localharness"
        config_dir.mkdir(parents=True)
        (config_dir / "config.yaml").write_text(CONFIG, encoding="utf-8")
        self.sentinels = root / "sentinels"
        self.sentinels.mkdir()
        self.work = root / "work"
        self.work.mkdir()
        write_folder_plugin(config_dir, "planted")
        self.env = {k: v for k, v in os.environ.items() if k not in DROPPED}
        self.env.update(HOME=str(root / "home"), LH_TEST_SENTINEL_DIR=str(self.sentinels), LOCALHARNESS_COMMIT="1")

    def snapshot(self) -> dict:
        return {
            str(p.relative_to(self.root)): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in self.root.rglob("*")
        }

    def run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(self.launcher), *args], cwd=self.work, env=self.env,
                              capture_output=True, text=True, timeout=120)


@pytest.fixture
def machine(tmp_path, tmp_path_factory):
    launcher = tmp_path_factory.mktemp("seam") / "launch.py"
    launcher.write_text(NO_MANAGER, encoding="utf-8")
    return Machine(tmp_path, launcher)


@pytest.mark.parametrize("form", READ_ONLY_FORMS)
def test_each_read_only_form_writes_nothing_and_runs_no_plugin_left_off(machine, form):
    before = machine.snapshot()
    done = machine.run(*form)
    assert done.returncode == 0, done.stderr
    assert not (machine.sentinels / "planted").exists()
    assert machine.snapshot() == before


def test_an_agent_started_cli_cannot_add_an_account_to_the_discord_allow_list(machine):
    before = machine.snapshot()
    done = machine.run("plugins", "enable", "dispatch", "--set", "discord.allow=1")
    assert done.returncode == 1
    assert OWN_CLI_DENY_REASON in done.stderr
    assert machine.snapshot() == before


@pytest.mark.parametrize("form", (("model", "--autostart", "on", "--yes"), ("model", "--autostart", "off", "--yes"),
                                  ("init", "--no-input", "--accept-offer"), ("runtime", "install", "llamacpp")))
@pytest.mark.parametrize("marker", ("1", "private"))
def test_an_agent_started_cli_cannot_answer_for_the_person(machine, form, marker):
    machine.env["LOCALHARNESS_COMMIT"] = marker
    before = machine.snapshot()
    done = machine.run(*form)
    assert done.returncode == 1 and OWN_CLI_DENY_REASON in done.stderr
    assert machine.snapshot() == before


@pytest.mark.parametrize("doc", ("SECURITY.md", "CHANGELOG.md"))
def test_the_docs_name_what_the_gate_cannot_read(doc):
    text = " ".join((Path(__file__).parents[2] / doc).read_text(encoding="utf-8").split())
    assert "a script piped or written to a shell, an alias or a copy of the binary" in text
