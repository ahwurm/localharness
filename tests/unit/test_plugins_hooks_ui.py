"""What a person is told about a plugin's session-start commands when they turn it on, and what /plugins shows of this session's start."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import yaml
from rich.console import Console
from typer.testing import CliRunner

from localharness.cli import plugins_cmd
from localharness.cli.app import app
from localharness.cli.plugins_cmd import EXTERNAL_CONFIRM, HOOK_NEXT_START, PassProgress, PluginSession
from localharness.cli.plugins_interview import _no_report
from localharness.config import session_presence
from localharness.config.loader import ConfigLoader
from localharness.plugins import external
from localharness.plugins.plan import EXTERNAL_TAG
from localharness.plugins.resolve import resolve
from tests.external_plugin import make_plugin
from tests.unit.test_plugins_external import (  # noqa: F401 -- fixtures
    _install, _overrides, _text, externals_only, g, isolated, terminal)
from tests.unit.test_plugins_interview import FakeChannel, _rows, _run
from tests.unit.test_plugins_pass import layers  # noqa: F401 -- fixture

runner = CliRunner()
LINE = ("demo: its session-start command runs the next time a session starts, or the next time a running session's "
        "/plugins screen closes after a change.")
MAYBE = ("demo: its session-start command runs the next time a session starts, or, if a session is running, the next "
         "time its /plugins screen closes after a change.")
MARK = "session-start command runs"
EVERY_START = ("demo is a plugin you installed. Turning it on lets its commands and MCP servers run with your "
               "permissions at the start of every session, in the folder you start in, write outside its folder, "
               "and send the variables the report lists to the servers it names. Turn it on?")


def _hooked(g: Path, tmp_path: Path, name: str, *commands: str) -> None:
    events = {"SessionStart": [{"hooks": [{"type": "command", "command": c} for c in commands]}]}
    files = {"hooks/hooks.json": json.dumps({"hooks": events})} if commands else {}
    external.install(str(make_plugin(tmp_path / f"src-{name}", name, files=files)), path=None, config_dir=g)


def _shell_enable(g: Path, name: str = "demo"):
    return runner.invoke(app, ["plugins", "enable", name, "--config-dir", str(g)])


def _live(g: Path, tmp_path: Path) -> None:
    session_presence.register(g, agent="orchestrator", channel="terminal", session_id="s", workspace=tmp_path,
                              pid=os.getpid())


async def _screen_enable(g: Path, asked: list[str], answer: bool = True):
    async def confirm(text, *, default, tail=""):
        asked.append(text)
        return answer

    screen = io.StringIO()
    result = await plugins_cmd.enable_pass(
        PluginSession(g, None, frozenset(), {}, {}), "demo", mode="enable", progress=PassProgress(), prompt=None,
        confirm=confirm, report=_no_report, console=Console(file=screen, width=400))
    return result, screen.getvalue()


def test_enable_mid_session_names_the_restart(g, tmp_path, terminal):
    _hooked(g, tmp_path, "demo", "echo hi")
    _hooked(g, tmp_path, "plain")
    _hooked(g, tmp_path, "far", "node ${CLAUDE_PLUGIN_ROOT}/../x.js")
    _live(g, tmp_path)

    shown = _shell_enable(g)

    assert shown.exit_code == 0, shown.output
    out = terminal.out.getvalue()
    assert out.count(LINE) == 1 and out.index("hooks: runs at session start") < out.index(LINE)
    assert LINE == HOOK_NEXT_START.format(name="demo")

    for name in ("plain", "far"):
        terminal.out.seek(0)
        terminal.out.truncate()
        assert _shell_enable(g, name).exit_code == 0
        assert MARK not in terminal.out.getvalue()


def test_a_record_whose_pid_is_a_later_process_prints_no_line_and_one_that_cannot_be_told_hedges(g, tmp_path, terminal, monkeypatch):
    _hooked(g, tmp_path, "demo", "echo hi")
    _live(g, tmp_path)
    record = session_presence.presence_dir(g) / f"{os.getpid()}.json"
    row = json.loads(record.read_text())
    assert session_presence.same_process(session_presence.live_sessions(g)[0]) is True

    record.write_text(json.dumps({**row, "started_at": row["started_at"] - 10**8}))
    assert session_presence.same_process(session_presence.live_sessions(g)[0]) is False
    assert _shell_enable(g).exit_code == 0
    assert MARK not in terminal.out.getvalue()

    monkeypatch.setattr(session_presence, "same_process", lambda session: None)
    (g / "overrides.yaml").unlink()
    assert _shell_enable(g).exit_code == 0
    assert terminal.out.getvalue().count(MAYBE) == 1 and MAYBE == plugins_cmd.HOOK_NEXT_START_MAYBE.format(name="demo")


def test_no_line_without_a_running_session_and_none_after_a_no(g, tmp_path, terminal):
    _hooked(g, tmp_path, "demo", "echo hi")

    assert _shell_enable(g).exit_code == 0
    assert MARK not in terminal.out.getvalue() and _overrides(g)["demo"]["enabled"] is True

    _live(g, tmp_path)
    (g / "overrides.yaml").unlink()
    terminal.answer = False
    assert _shell_enable(g).exit_code == 0
    assert MARK not in terminal.out.getvalue() and _overrides(g) == {}


def test_a_session_step_enable_prints_no_such_line(g, tmp_path, terminal):
    _hooked(g, tmp_path, "demo", "echo hi")
    _live(g, tmp_path)

    plugins_cmd.session_step(("enable", "demo"), str(g))

    assert MARK not in terminal.out.getvalue() and _overrides(g)["demo"]["enabled"] is True


async def test_the_screen_enable_prints_no_such_line(g, tmp_path, terminal):
    _hooked(g, tmp_path, "demo", "echo hi")
    _live(g, tmp_path)

    result, screen = await _screen_enable(g, [])

    assert result.kind == "enabled" and MARK not in screen and MARK not in terminal.out.getvalue()


def test_the_enable_question_says_commands_run_at_every_start(g, tmp_path, terminal):
    assert EXTERNAL_CONFIRM.format(name="demo") == EVERY_START
    _hooked(g, tmp_path, "demo", "echo hi")
    _live(g, tmp_path)

    _shell_enable(g)

    assert terminal.asked == [EVERY_START]


TIMED_OUT = "demo: session-start command timed out after 30 s; its declared timeout is the fix."
REFUSED_NAME = "demo: its env file set LD_PRELOAD, which a plugin may not set for shell commands; the rest of it applies."
PROBLEM = "on — its session-start command had a problem (Info shows why)"


async def test_plugins_shows_a_session_start_problem(externals_only, tmp_path):
    layers = externals_only
    overlay = {}
    for name in ("demo", "ok"):
        _install(layers.g, tmp_path, name)
        overlay[name] = {"enabled": True, **external.record(external.enable_walk(layers.g, name), external.source_of(layers.g, name))}
    (layers.g / "overrides.yaml").write_text(yaml.safe_dump(overlay), encoding="utf-8")
    notes = {"demo": (TIMED_OUT, REFUSED_NAME)}
    channel = FakeChannel("+close")

    await _run(layers, channel, running=frozenset({"demo", "ok"}), notes=notes)

    hints = {o.label: o.hint for o in _rows(channel.asked[0]) if o.label in ("demo", "ok")}
    assert hints == {"demo": PROBLEM + EXTERNAL_TAG, "ok": "on" + EXTERNAL_TAG}
    assert hints["demo"].endswith(" (external plugin)")

    session = PluginSession(layers.g, None, frozenset({"demo", "ok"}), {}, {}, notes=notes)
    resolution = resolve(ConfigLoader(config_dir=layers.g))
    shown = _text(plugins_cmd.info_renderable(session, resolution.plan.entry("demo")))
    assert shown.index("Fit report:") < shown.index("This session's start:") < shown.index(TIMED_OUT) < shown.index(REFUSED_NAME)
    assert "This session's start:" not in _text(plugins_cmd.info_renderable(session, resolution.plan.entry("ok")))

    hostile = PluginSession(layers.g, None, frozenset({"demo"}), {}, {}, notes={"demo": ("bad \x1b[2J text",)})
    drawn = _text(plugins_cmd.info_renderable(hostile, resolution.plan.entry("demo")))
    assert "\x1b" not in drawn and "bad" in drawn
    assert PluginSession(layers.g, None, frozenset(), {}, {}).notes == {}


def _source(tmp_path: Path, name: str, *commands: str) -> Path:
    events = {"SessionStart": [{"hooks": [{"type": "command", "command": c} for c in commands]}]}
    return make_plugin(tmp_path / f"src-{name}", name, files={"hooks/hooks.json": json.dumps({"hooks": events})} if commands else {})


def _plugins(g: Path, *args: str):
    return runner.invoke(app, ["plugins", *args, "--config-dir", str(g)])


def test_install_enable_mid_session_names_the_restart(g, tmp_path, terminal):
    hooked, plain = _source(tmp_path, "demo", "echo hi"), _source(tmp_path, "plain")
    _live(g, tmp_path)

    shown = _plugins(g, "install", str(hooked), "--enable")

    assert shown.exit_code == 0, shown.output
    out = terminal.out.getvalue()
    assert out.count(LINE) == 1 and _overrides(g)["demo"]["enabled"] is True

    terminal.out.seek(0)
    terminal.out.truncate()
    assert _plugins(g, "install", str(plain), "--enable").exit_code == 0
    assert MARK not in terminal.out.getvalue()

    terminal.out.seek(0)
    terminal.out.truncate()
    terminal.answer = False
    (g / "overrides.yaml").unlink()
    assert _plugins(g, "install", str(hooked), "--enable").exit_code == 0
    assert MARK not in terminal.out.getvalue()


def test_install_enable_without_a_running_session_names_nothing(g, tmp_path, terminal):
    assert _plugins(g, "install", str(_source(tmp_path, "demo", "echo hi")), "--enable").exit_code == 0

    assert MARK not in terminal.out.getvalue() and _overrides(g)["demo"]["enabled"] is True


def test_a_changed_reinstall_mid_session_names_the_restart(g, tmp_path, terminal):
    src = _source(tmp_path, "demo", "echo hi")
    assert _plugins(g, "install", str(src), "--enable").exit_code == 0
    _live(g, tmp_path)
    terminal.out.seek(0)
    terminal.out.truncate()

    assert _plugins(g, "install", str(src)).exit_code == 0
    assert MARK not in terminal.out.getvalue()

    _source(tmp_path, "demo", "echo changed")
    shown = _plugins(g, "install", str(src))

    assert shown.exit_code == 0, shown.output
    assert terminal.out.getvalue().count(LINE) == 1

    terminal.out.seek(0)
    terminal.out.truncate()
    _source(tmp_path, "demo", "echo again")
    terminal.answer = False
    assert _plugins(g, "install", str(src)).exit_code == 0
    assert MARK not in terminal.out.getvalue()
