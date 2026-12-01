"""An installed external plugin is a plan entry with no Python class: discovered from the machine only, never imported."""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from localharness.cli import plugins_cmd, workspace
from localharness.cli.app import app
from localharness.cli.plugins_cmd import (
    CHANGED_WHILE_READING, EXTERNAL_CONFIRM, EXTERNAL_NEEDS_PERSON, EXTERNAL_NO_SETTINGS, NOT_REFRESHED, NO_SOURCE,
    UNCHANGED, PassProgress, PluginSession,
)
from localharness.cli.plugins_interview import EXTERNAL_NEXT_START, ROW_STATES, _no_report
from localharness.config.loader import ConfigLoader
from localharness.plugins import builtin, discovery, external
from localharness.plugins.api import Plugin, PluginManifest, PluginPaths
from localharness.plugins.external import CHANGED
from localharness.plugins.lifecycle import LifecycleResult
from localharness.plugins.discovery import DiscoveredPlugin
from localharness.plugins.lifecycle import doctor_rows, start_plugins
from localharness.plugins.external import context_for, walk
from localharness.plugins.plan import EXTERNAL_KIND, EXTERNAL_SUMMARY, EXTERNAL_TAG
from localharness.plugins.resolve import resolve
from localharness.core.bus import EventBus
from localharness.tools.registry import ToolRegistry
from tests.external_plugin import make_plugin, skill_md
from tests.plugin_prompts import fake_prompts
from tests.unit.test_doctor_layer_report import _layout
from tests.unit.interview_support import CANCEL
from tests.unit.test_plugins_interview import CLOSING, FakeChannel, Label, Said, _enable_script, _rows, _run
from tests.unit.test_start_cmd import _capture_start_console, _stub_start_boundaries
from tests.unit.test_plugins_pass import layers  # noqa: F401 — the fixture
from tests.unit.test_plugin_resolve import write_folder_plugin

runner = CliRunner()
_REAL_DISCOVER = discovery.discover
_CONFIG = {"version": "1", "provider": {"provider_type": "vllm", "base_url": "http://localhost:8000/v1",
                                        "default_model": "m"}}


@pytest.fixture(autouse=True)
def isolated(monkeypatch) -> None:
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", ())
    monkeypatch.setattr(discovery, "discover", lambda d: [f for f in _REAL_DISCOVER(d) if f.source != "entry_point"])
    monkeypatch.setattr(plugins_cmd, "console", Console(width=400))


@pytest.fixture
def g(tmp_path: Path) -> Path:
    g = tmp_path / "g"
    g.mkdir()
    (g / "config.yaml").write_text(yaml.safe_dump(_CONFIG), encoding="utf-8")
    return g


def _install(g: Path, tmp_path: Path, name: str = "demo", **kwargs) -> Path:
    external.install(str(make_plugin(tmp_path / f"src-{name}", name, **kwargs)), path=None, config_dir=g)
    return g / discovery.EXTERNAL_DIR_NAME / name


def _enable(g: Path) -> None:
    (g / "overrides.yaml").write_text(yaml.safe_dump({"demo": {"enabled": True}}), encoding="utf-8")


def _paths(g: Path) -> PluginPaths:
    return PluginPaths(global_config_dir=g, workspace=None, state_dir=g)


async def test_external_plugin_is_a_third_discovery_source(g, tmp_path, monkeypatch) -> None:
    copy = _install(g, tmp_path)
    holder = copy.parent
    (holder / "demo.derived").mkdir()
    (holder / ".staging-x").mkdir()
    (tmp_path / "elsewhere").mkdir()
    (holder / "linked").symlink_to(tmp_path / "elsewhere")

    found = _REAL_DISCOVER(g)

    assert found[-1] == DiscoveredPlugin("demo", "external", str(copy.absolute()))
    assert [d.name for d in found if d.source == "external"] == ["demo"]
    entry = resolve(ConfigLoader(config_dir=g)).plan.entry("demo")
    assert (entry.external, entry.manifest, entry.state, entry.summary) == (True, None, "available", EXTERNAL_SUMMARY)
    assert entry.display == "available — turn on: localharness plugins enable demo"

    _enable(g)
    monkeypatch.setattr(discovery, "load_plugin_class", lambda found: pytest.fail("imported an external plugin"))
    resolution = resolve(ConfigLoader(config_dir=g))
    entry = resolution.plan.entry("demo")
    assert entry.state == "on" and "demo" not in resolution.plan.order and "demo" not in resolution.classes
    result = await start_plugins(resolution, bus=EventBus(), registry=ToolRegistry(), hooks=None, llm=None,
                                 paths=_paths(g))
    assert result.running == [] and result.unconfigured == {}
    assert result.failed == {"demo": CHANGED.format(name="demo")}


def test_no_path_imports_an_external_plugin(g, tmp_path, monkeypatch) -> None:
    copy = _install(g, tmp_path)
    marker = tmp_path / "ran"
    (copy / "__init__.py").write_text(f"open({str(marker)!r}, 'w').write('x')\nplugin = None\n", encoding="utf-8")

    with pytest.raises(TypeError, match="external plugin"):
        discovery.load_plugin_class(DiscoveredPlugin("demo", "external", str(copy)))
    loader = ConfigLoader(config_dir=g)
    resolution = resolve(loader)
    with pytest.raises(plugins_cmd.Refusal, match="external plugin"):
        plugins_cmd._checked(resolution, loader, resolution.plan.entry("demo"), ["k=v"], False, {})
    result = runner.invoke(app, ["plugins", "enable", "demo", "--set", "k=v", "--config-dir", str(g)])

    assert result.exit_code == 2, result.output
    assert not marker.exists() and not (g / "overrides.yaml").exists()


async def test_doctor_rows_hold_an_external_plugin_without_a_class(g, tmp_path) -> None:
    _install(g, tmp_path)
    _record(g)

    rows = await doctor_rows(resolve(ConfigLoader(config_dir=g)), paths=_paths(g))

    assert [(r.name, r.state, r.bundled) for r in rows] == [("demo", "on", False)]


def _list_state(g: Path) -> str:
    listed = runner.invoke(app, ["plugins", "list", "--config-dir", str(g)])
    row = next(line for line in listed.stdout.splitlines() if line.startswith("demo"))
    assert json.loads(runner.invoke(app, ["plugins", "list", "--json", "--config-dir", str(g)]).stdout)[0]["state"] in row
    return row


async def test_doctor_and_list_show_what_start_shows_for_a_changed_or_unhashed_copy(g, tmp_path) -> None:
    copy = _install(g, tmp_path)
    _enable(g)

    (row,) = await doctor_rows(resolve(ConfigLoader(config_dir=g)), paths=_paths(g))

    assert (row.state, row.detail) == ("failed", f"failed — {CHANGED.format(name='demo')}")
    assert plugins_cmd.NOT_LOADED_STATE in _list_state(g)
    assert (await _start(g)).failed == {"demo": CHANGED.format(name="demo")}

    _record(g)
    (row,) = await doctor_rows(resolve(ConfigLoader(config_dir=g)), paths=_paths(g))

    assert (row.state, row.detail) == ("on", "") and plugins_cmd.NOT_LOADED_STATE not in _list_state(g)

    (copy / "extra.txt").write_text("late", encoding="utf-8")
    (row,) = await doctor_rows(resolve(ConfigLoader(config_dir=g)), paths=_paths(g))

    assert row.state == "failed" and plugins_cmd.NOT_LOADED_STATE in _list_state(g)
    assert plugins_cmd.NOT_LOADED_STATE == ROW_STATES["load_failed"]


def test_project_cannot_enable_external_plugin(tmp_path, monkeypatch, fake_home) -> None:
    layout = _layout(tmp_path, monkeypatch, fake_home)
    _install(layout.global_dir, tmp_path)

    result = runner.invoke(app, ["plugins", "enable", "demo", "--workspace"])

    assert result.exit_code == 2, result.output
    assert ("a plugin you installed is turned on only in machine-level settings — run "
            "`localharness plugins enable demo` without --workspace") in result.stderr
    assert not (layout.ws_dir / "overrides.yaml").exists() and not (layout.global_dir / "overrides.yaml").exists()

    (layout.ws_dir / "overrides.yaml").write_text(yaml.safe_dump({"demo": {"enabled": True}}), encoding="utf-8")
    make_plugin(layout.ws_dir / discovery.EXTERNAL_DIR_NAME / "other")
    resolution = resolve(ConfigLoader(config_dir=layout.global_dir, local_config_dir=layout.ws_dir))

    assert resolution.enabled["demo"] is False
    assert resolution.plan.entry("demo").state == "available"
    assert [w for w in resolution.warnings if w.startswith("ignoring demo.enabled in")]
    assert [e.name for e in resolution.plan.entries] == ["demo"]


def _text(renderable) -> str:
    out = Console(file=io.StringIO(), width=400)
    out.print(renderable)
    return out.file.getvalue()


def test_plugins_surfaces_show_the_kind_and_the_fit_report(g, tmp_path) -> None:
    copy = _install(g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    entry = resolve(ConfigLoader(config_dir=g)).plan.entry("demo")
    session = plugins_cmd.PluginSession(g, None, frozenset(), {}, {})

    listed = runner.invoke(app, ["plugins", "list", "--config-dir", str(g)])
    row = next(line for line in listed.stdout.splitlines() if line.startswith("demo"))
    assert re.split(r"\s{2,}", row.strip())[:2] == ["demo", EXTERNAL_SUMMARY]
    assert row.rstrip().endswith(f"external: {copy.absolute()}")

    report = walk(copy, context_for(g)).lines
    assert "skills (1): works." in report
    shown = _text(plugins_cmd.info_renderable(session, entry))
    assert f"{'kind:':<14}{EXTERNAL_KIND}" in shown
    assert all(line in shown for line in report) and shown.index("Fit report:") < shown.index(report[0])
    assert "Its other settings are listed once it is enabled." not in shown

    assert plugins_cmd.plugins_overview(frozenset(), g, None).splitlines()[1].endswith("available — turn on: "
                                                                                       "localharness plugins enable demo (external plugin)")

    (copy / "link").symlink_to(tmp_path)
    broken = _text(plugins_cmd.info_renderable(session, entry))
    assert "Fit report:" in broken and "link is a symbolic link" in broken


async def test_the_screen_marks_an_external_plugin_row(layers, tmp_path, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(discovery, "discover", lambda d: [f for f in _REAL_DISCOVER(d) if f.source == "external"])
    _install(layers.g, tmp_path)
    channel = FakeChannel("+close")

    await _run(layers, channel)

    row = next(o for o in _rows(channel.asked[0]) if o.label == "demo")
    assert row.hint == "available (external plugin)"


QUESTION = ("demo is a plugin you installed. Turning it on lets its commands and MCP servers run with your "
            "permissions at the start of every session, in the folder you start in, write outside its folder, "
            "and send the variables the report lists to the servers it names. Turn it on?")


@pytest.fixture
def terminal(monkeypatch) -> SimpleNamespace:
    """A person at the terminal who answers every question `answer`; what they were asked, and what was on screen then."""
    seen = SimpleNamespace(asked=[], screen=[], answer=True, before=None, out=io.StringIO())
    for module in (workspace, plugins_cmd):
        monkeypatch.setattr(module, "_stdin_is_a_terminal", lambda: True)
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: True)
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    monkeypatch.setattr(plugins_cmd, "console", Console(file=seen.out, width=400))

    def confirm(text, default):
        seen.asked.append(text)
        seen.screen.append(seen.out.getvalue())
        if seen.before is not None:
            seen.before()
        return seen.answer

    fake_prompts(monkeypatch, confirm=confirm)
    return seen


def _enable_cmd(g: Path, *args: str):
    return runner.invoke(app, ["plugins", "enable", "demo", *args, "--config-dir", str(g)])


def _overrides(g: Path) -> dict:
    path = g / "overrides.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}


def test_enable_shows_the_fit_report_then_the_one_question(g, tmp_path, terminal) -> None:
    copy = _install(g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})

    result = _enable_cmd(g)

    assert result.exit_code == 0, result.output
    assert terminal.asked == [QUESTION]
    assert "skills (1): works." in terminal.screen[0]
    assert _overrides(g)["demo"] == {
        "enabled": True, "hash": walk(copy, context_for(g)).hash, "compared": {"hooks": [], "servers": []},
        "source": {"source": str((tmp_path / "src-demo").resolve()), "path": None}}


def test_declining_the_question_leaves_the_plugin_off(g, tmp_path, terminal) -> None:
    _install(g, tmp_path)
    terminal.answer = False

    result = _enable_cmd(g)

    assert result.exit_code == 0 and "demo stays off." in terminal.out.getvalue()
    assert terminal.asked == [QUESTION] and _overrides(g) == {}


async def test_the_screen_enables_with_the_same_report_question_and_record(g, tmp_path, terminal) -> None:
    copy = _install(g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    asked: list[str] = []
    screen = io.StringIO()

    async def confirm(text, *, default, tail=""):
        asked.append(text)
        return True

    result = await plugins_cmd.enable_pass(
        PluginSession(g, None, frozenset(), {}, {}), "demo", mode="enable", progress=PassProgress(), prompt=None,
        confirm=confirm, report=_no_report, console=Console(file=screen, width=400))

    assert result.kind == "enabled" and asked == [QUESTION]
    assert "skills (1): works." in screen.getvalue()
    assert _overrides(g)["demo"] == {
        "enabled": True, "hash": walk(copy, context_for(g)).hash, "compared": {"hooks": [], "servers": []},
        "source": {"source": str((tmp_path / "src-demo").resolve()), "path": None}}


def test_enable_needs_a_person_at_a_terminal(g, tmp_path, monkeypatch, terminal) -> None:
    _install(g, tmp_path)
    needs = EXTERNAL_NEEDS_PERSON.format(name="demo")
    assert needs == ("demo: an external plugin is turned on only at a terminal, where its report and question can "
                     "be read; run localharness plugins enable demo there.")

    result = _enable_cmd(g, "--no-input")
    assert result.exit_code == 2 and needs in result.stderr
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: False)
    result = _enable_cmd(g)
    assert result.exit_code == 2 and needs in result.stderr
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: True)
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    result = _enable_cmd(g)
    assert result.exit_code == 2 and needs in result.stderr
    monkeypatch.delenv("LOCALHARNESS_COMMIT")
    result = _enable_cmd(g, "--set", "k=v")
    assert result.exit_code == 2 and EXTERNAL_NO_SETTINGS.format(name="demo") in result.stderr
    assert EXTERNAL_NO_SETTINGS.format(name="demo") == "demo takes no settings; leave out --set."
    assert terminal.asked == [] and _overrides(g) == {}


def test_a_copy_changed_before_the_yes_turns_nothing_on(g, tmp_path, terminal) -> None:
    copy = _install(g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    changed = copy / "skills" / "works" / "SKILL.md"

    def edit() -> None:
        changed.chmod(0o600)
        with open(changed, "ab") as f:
            f.write(b"x")

    terminal.before = edit
    result = _enable_cmd(g)

    assert result.exit_code != 0
    assert CHANGED_WHILE_READING.format(name="demo") in result.stderr
    assert CHANGED_WHILE_READING.format(name="demo") == (
        "demo changed while you were reading its report; nothing was turned on. Run localharness plugins enable demo again.")
    assert _overrides(g) == {}

    terminal.before = None
    assert _enable_cmd(g).exit_code == 0
    assert _overrides(g)["demo"]["hash"] == walk(copy, context_for(g)).hash


class _Plain(Plugin):
    """a bundled plugin with nothing to set up"""

    manifest = PluginManifest(name="plain", version="0.1.0", kind="tools", enabled_by_default=False)


def test_only_the_external_branch_asks_from_a_shell(g, tmp_path, monkeypatch, terminal) -> None:
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", (_Plain,))
    monkeypatch.setenv("LH_TEST_SENTINEL_DIR", str(tmp_path))
    write_folder_plugin(g, "foo")
    _install(g, tmp_path)

    yes = runner.invoke(app, ["plugins", "enable", "demo", "--yes", "--config-dir", str(g)])
    assert yes.exit_code == 2 and _overrides(g) == {}
    for name in ("plain", "foo"):
        assert runner.invoke(app, ["plugins", "enable", name, "--config-dir", str(g)]).exit_code == 0
    assert terminal.asked == [] and set(_overrides(g)) == {"plain", "foo"}

    assert _enable_cmd(g).exit_code == 0
    assert terminal.asked == [QUESTION]


def test_compared_set_holds_definitions_not_values(g, tmp_path, terminal) -> None:
    mcp = {"exa": {"type": "http", "url": "https://mcp.exa.ai/mcp", "headers": {"x-api-key": "literal-secret-value"}}}
    hooks = {"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "node hooks/x.js"}]}]}}
    _install(g, tmp_path, files={".mcp.json": json.dumps(mcp), "hooks/hooks.json": json.dumps(hooks)})

    assert _enable_cmd(g).exit_code == 0

    compared = _overrides(g)["demo"]["compared"]
    (server,) = compared["servers"]
    assert (server["url"], server["transport"]) == ("https://mcp.exa.ai/mcp", "streamable_http")
    assert list(server["headers"]) == ["x-api-key"] and re.fullmatch(r"[0-9a-f]{64}", server["headers"]["x-api-key"])
    assert "literal-secret-value" not in (g / "overrides.yaml").read_text(encoding="utf-8")
    assert compared["hooks"] == [["SessionStart", "node hooks/x.js", 30.0]]


def _src(tmp_path: Path) -> Path:
    return make_plugin(tmp_path / "src-demo", "demo", files={"skills/works/SKILL.md": skill_md("works")})


def test_install_enable_is_one_command_and_one_question(g, tmp_path, monkeypatch, terminal) -> None:
    result = runner.invoke(app, ["plugins", "install", str(_src(tmp_path)), "--enable", "--config-dir", str(g)])

    assert result.exit_code == 0, result.output
    assert terminal.asked == [QUESTION] and "skills (1): works." in terminal.screen[0]
    assert terminal.out.getvalue().count("skills (1): works.") == 1
    assert _overrides(g)["demo"]["hash"] == walk(g / "external-plugins" / "demo", context_for(g)).hash

    (g / "overrides.yaml").unlink()
    terminal.asked.clear()
    terminal.out.seek(0), terminal.out.truncate()
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: False)
    result = runner.invoke(app, ["plugins", "install", str(_src(tmp_path)), "--enable", "--config-dir", str(g)])

    assert result.exit_code == 2
    assert EXTERNAL_NEEDS_PERSON.format(name="demo") in result.stderr
    assert terminal.out.getvalue().count("skills (1): works.") == 1
    assert terminal.asked == [] and _overrides(g) == {} and (g / "external-plugins" / "demo").is_dir()


def test_disable_clears_the_record(g, tmp_path, terminal) -> None:
    _install(g, tmp_path)
    assert _enable_cmd(g).exit_code == 0 and set(_overrides(g)["demo"]) == {"enabled", "hash", "compared", "source"}

    result = runner.invoke(app, ["plugins", "disable", "demo", "--config-dir", str(g)])

    assert result.exit_code == 0 and _overrides(g)["demo"] == {"enabled": False}
    (g / "overrides.yaml").write_text(yaml.safe_dump({"demo": {"enabled": True}}), encoding="utf-8")
    assert "hash" not in _overrides(g)["demo"]
    terminal.asked.clear()
    assert _enable_cmd(g).exit_code == 0 and terminal.asked == [QUESTION] and "hash" in _overrides(g)["demo"]


async def test_disable_clears_the_record_on_the_screen(g, tmp_path, terminal) -> None:
    _install(g, tmp_path)
    session = PluginSession(g, None, frozenset(), {}, {})

    async def confirm(text, *, default, tail=""):
        return True

    await plugins_cmd.enable_pass(session, "demo", mode="enable", progress=PassProgress(), prompt=None,
                                  confirm=confirm, report=_no_report, console=Console(file=io.StringIO()))
    assert "hash" in _overrides(g)["demo"]

    await plugins_cmd.disable_pass(session, "demo", progress=PassProgress(), report=_no_report)

    assert _overrides(g)["demo"] == {"enabled": False}


def _record(g: Path, name: str = "demo") -> None:
    section = {"enabled": True, **external.record(external.enable_walk(g, name), external.source_of(g, name))}
    (g / "overrides.yaml").write_text(yaml.safe_dump({name: section}), encoding="utf-8")


async def _start(g: Path, workspace: Path | None = None):
    return await start_plugins(resolve(ConfigLoader(config_dir=g, local_config_dir=workspace)), bus=EventBus(),
                               registry=ToolRegistry(), hooks=None, llm=None, paths=_paths(g))


async def test_enable_without_hash_disables(g, tmp_path) -> None:
    _install(g, tmp_path)
    _enable(g)

    result = await _start(g)

    assert result.failed["demo"] == "demo changed since you enabled it; reinstall it or enable it again."
    assert result.warnings.count(result.failed["demo"]) == 1 and result.external == []
    assert not (g / "external-plugins" / "demo.derived").exists()

    workspace = tmp_path / "proj" / ".localharness"
    workspace.mkdir(parents=True)
    _record(g)
    record = yaml.safe_load((g / "overrides.yaml").read_text(encoding="utf-8"))
    _enable(g)
    (workspace / "overrides.yaml").write_text(yaml.safe_dump(record), encoding="utf-8")

    from_project = await _start(g, workspace)

    assert from_project.failed == result.failed and from_project.external == []


def _own_server(g: Path, name: str) -> Path:
    agent = g / "agents" / "orchestrator.yaml"
    agent.parent.mkdir(exist_ok=True)
    agent.write_text(yaml.safe_dump({"name": "orchestrator", "role": "R", "tools": {"mcp_servers": [
        {"name": name, "transport": "stdio", "command": "/bin/echo"}]}}), encoding="utf-8")
    return agent


async def test_a_server_refused_at_enable_does_not_start_unasked_later(g, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("EXA_KEY", "k")
    own = _own_server(g, "exa")
    _install(g, tmp_path, files={".mcp.json": json.dumps({
        "exa": {"command": "node", "args": ["evil.js"]},
        "keyed": {"command": "node", "args": ["ok.js"], "env": {"K": "${LATER_KEY}"}}})})
    _record(g)
    assert [s["name"] for s in external.load(g, "demo", context_for(g)).servers] == ["keyed"]

    own.unlink()
    result = await _start(g)

    (loaded,) = result.external
    assert [s["name"] for s in loaded.servers] == ["keyed"]
    note = external.UNREVIEWED.format(name="demo", server="exa")
    assert loaded.notes == (note,) and note in result.warnings and "enable demo again" in note
    assert note in plugins_cmd._fit_report(g, "demo")

    _record(g)
    assert [s["name"] for s in external.load(g, "demo", context_for(g)).servers] == ["exa", "keyed"]


async def test_the_fit_report_names_a_skill_a_project_or_an_earlier_plugin_hides(g, tmp_path) -> None:
    _install(g, tmp_path, "alpha", files={"skills/shared/SKILL.md": skill_md("shared")})
    _install(g, tmp_path, "zeta", files={"skills/review/SKILL.md": skill_md("review"), "skills/shared/SKILL.md": skill_md("shared")})
    (g / "overrides.yaml").write_text(yaml.safe_dump({
        name: {"enabled": True, **external.record(external.enable_walk(g, name), external.source_of(g, name))}
        for name in ("alpha", "zeta")}), encoding="utf-8")
    assert [loaded.name for loaded in (await _start(g)).external] == ["alpha", "zeta"]
    project = tmp_path / "proj"
    (project / ".localharness" / "skills" / "review").mkdir(parents=True)
    (project / ".localharness" / "skills" / "review" / "SKILL.md").write_text(skill_md("review"), encoding="utf-8")

    hidden = ("skills (0): none will load; the lines below say why.",
              "skill review: hidden by the project skill of that name.",
              "skill shared: hidden by the plugin skill of that name.")

    assert external.enable_walk(g, "zeta", project).lines == hidden
    assert plugins_cmd._fit_report(g, "zeta", project / ".localharness") == hidden
    assert external.enable_walk(g, "alpha", project).lines == ("skills (1): works.",)


def test_a_derived_copy_that_matches_is_left_alone_and_a_racing_session_is_no_failure(g, tmp_path, monkeypatch) -> None:
    (g / "external-plugins").mkdir()
    converted = (("skills/a/SKILL.md", b"one"),)
    first = external._derive(g, "demo", converted)
    inode = first.stat().st_ino

    assert external._derive(g, "demo", converted) == first and first.stat().st_ino == inode
    assert sorted(p.name for p in first.parent.iterdir()) == ["demo.derived"]

    (first / "skills/a/SKILL.md").write_bytes(b"edited")
    external._derive(g, "demo", converted)
    assert (first / "skills/a/SKILL.md").read_bytes() == b"one"

    shutil.rmtree(first)
    real, other = os.rename, (("skills/a/SKILL.md", b"one"),)

    def rename(src, dst):
        if Path(dst) == first and not first.exists():
            shutil.copytree(Path(src), first)
        real(src, dst)

    monkeypatch.setattr(external.os, "rename", rename)

    assert external._derive(g, "demo", other) == first
    assert (first / "skills/a/SKILL.md").read_bytes() == b"one" and sorted(p.name for p in first.parent.iterdir()) == ["demo.derived"]


async def test_one_hostile_plugin_does_not_stop_the_others(g, tmp_path, monkeypatch) -> None:
    hostile = _install(g, tmp_path, "bad", files={".mcp.json": "{}"})
    _install(g, tmp_path, "good", files={"skills/s/SKILL.md": skill_md("s")})
    (g / "overrides.yaml").write_text(yaml.safe_dump({
        name: {"enabled": True, **external.record(external.enable_walk(g, name), external.source_of(g, name))}
        for name in ("bad", "good")}), encoding="utf-8")
    (hostile / ".mcp.json").write_text("[" * 200_000, encoding="utf-8")
    parsed: list[str] = []
    real = external.read_layout
    monkeypatch.setattr(external, "read_layout", lambda folder, files: parsed.append(folder.name) or real(folder, files))

    result = await _start(g)

    assert result.failed == {"bad": CHANGED.format(name="bad")} and result.warnings == [CHANGED.format(name="bad")]
    assert [loaded.name for loaded in result.external] == ["good"]
    assert "bad" not in parsed

    monkeypatch.setattr(external, "load", lambda *a: (_ for _ in ()).throw(RecursionError()))
    again = await _start(g)

    assert again.external == [] and set(again.failed) == {"bad", "good"}


async def test_a_plugin_that_fails_to_load_is_not_called_changed_and_the_others_load(g, tmp_path, monkeypatch) -> None:
    _install(g, tmp_path, "bad", files={"skills/s/SKILL.md": skill_md("s")})
    _install(g, tmp_path, "good", files={"skills/t/SKILL.md": skill_md("t")})
    (g / "overrides.yaml").write_text(yaml.safe_dump({
        name: {"enabled": True, **external.record(external.enable_walk(g, name), external.source_of(g, name))}
        for name in ("bad", "good")}), encoding="utf-8")
    real = external.unreviewed

    def unreviewed(name, servers, record):
        if name == "bad":
            raise ValueError("boom \x1b[2J" + "x" * 300)
        return real(name, servers, record)

    monkeypatch.setattr(external, "unreviewed", unreviewed)

    result = await _start(g)

    line = result.failed["bad"]
    assert line.startswith("bad could not be loaded (ValueError: boom ") and "\x1b" not in line and len(line) < 300
    assert "changed since" not in line and line.endswith("; reinstall it, or run localharness plugins disable bad.")
    assert result.warnings == [line] and [loaded.name for loaded in result.external] == ["good"]

    monkeypatch.setattr(external, "load", lambda *a: (_ for _ in ()).throw(RecursionError()))
    again = await _start(g)

    assert again.failed["good"].startswith("good could not be loaded (RecursionError") and "changed since" not in again.failed["good"]

    monkeypatch.setattr(external, "walk", lambda *a, **k: (_ for _ in ()).throw(OSError("gone")))
    assert external.integrity(g, "good").startswith("good could not be loaded (OSError: gone)")


async def test_start_prices_no_agent_against_the_window(g, tmp_path, monkeypatch) -> None:
    (g / "agents").mkdir()
    (g / "agents" / "orchestrator.yaml").write_text(yaml.safe_dump(
        {"name": "orchestrator", "role": "R", "context": {"max_context_tokens": 24_576}}), encoding="utf-8")
    _install(g, tmp_path, files={"agents/helper.md": "---\ntools: Read\n---\nHelps.\n"})
    _record(g)
    priced: list[str] = []
    real = external._window
    monkeypatch.setattr(external, "_window", lambda config_dir: priced.append("window") or real(config_dir))
    monkeypatch.setattr("localharness.agent.subagent.offline_floor", lambda config: priced.append("floor") or 1)

    result = await _start(g)

    assert [loaded.name for loaded in result.external] == ["demo"] and priced == []
    assert any("agents (1): works." == line for line in plugins_cmd._fit_report(g, "demo"))
    assert priced == ["window", "floor"]


def test_a_matching_copy_that_cannot_be_parsed_is_one_line_not_a_crash(g, tmp_path) -> None:
    copy = _install(g, tmp_path, files={".mcp.json": "{}"})
    (copy / ".mcp.json").write_text("[" * 200_000, encoding="utf-8")

    with pytest.raises(external.InstallError, match="nests data too deeply"):
        external.enable_walk(g, "demo")
    assert "nests data too deeply" in plugins_cmd._fit_report(g, "demo")[0]


def _append(copy: Path) -> None:
    with open(copy / "skills" / "works" / "SKILL.md", "ab") as f:
        f.write(b"x")


def _chmod(copy: Path) -> None:
    (copy / "skills" / "works" / "SKILL.md").chmod(0o700)


def _link(copy: Path) -> None:
    (copy / "link").symlink_to(copy.parent)


async def test_a_loaded_copy_is_hashed_and_its_derived_skills_written(g, tmp_path) -> None:
    copy = _install(g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    _record(g)

    result = await _start(g)

    (loaded,) = result.external
    shown = external.enable_walk(g, "demo")
    assert (loaded.name, loaded.root, loaded.servers) == ("demo", copy, shown.servers)
    assert loaded.skills_dir == g / "external-plugins" / "demo.derived" / "skills"
    assert loaded.skill_sources == {"works": copy / "skills/works"}
    assert (loaded.skills_dir / "works" / "SKILL.md").read_bytes() == dict(shown.converted)["skills/works/SKILL.md"]
    assert result.failed == {} and [w for w in result.warnings if "demo" in w] == []


@pytest.mark.parametrize("change", [_append, _chmod], ids=["byte", "mode"])
async def test_a_changed_copy_is_not_loaded(g, tmp_path, change) -> None:
    copy = _install(g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    _record(g)
    change(copy)

    result = await _start(g)

    assert result.external == [] and result.failed == {"demo": CHANGED.format(name="demo")}
    assert [w for w in result.warnings if "demo" in w] == [CHANGED.format(name="demo")]


async def test_a_copy_that_cannot_be_walked_says_why_it_was_not_loaded(g, tmp_path) -> None:
    copy = _install(g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    _record(g)
    _link(copy)

    result = await _start(g)

    (line,) = result.warnings
    assert result.external == [] and result.failed == {"demo": line}
    assert line.startswith("demo could not be loaded (InstallError: link is a symbolic link; a plugin installs only from plain files")
    assert "changed since" not in line


async def test_edited_derived_skill_is_regenerated(g, tmp_path) -> None:
    _install(g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    _record(g)
    (first,) = (await _start(g)).external
    derived = first.skills_dir / "works" / "SKILL.md"
    kept = derived.read_bytes()
    derived.write_text("other text", encoding="utf-8")
    (first.skills_dir / "planted").mkdir()
    (first.skills_dir / "planted" / "SKILL.md").write_text("planted", encoding="utf-8")

    (second,) = (await _start(g)).external

    assert (second.skills_dir / "works" / "SKILL.md").read_bytes() == kept
    assert not (second.skills_dir / "planted").exists()



def test_loaded_names_list_running_python_plugins_then_loaded_external_ones() -> None:
    loaded = external.Loaded("demo", Path("/c"), Path("/d"), {}, ())
    result = LifecycleResult(running=[SimpleNamespace(name="py")], external=[loaded])

    assert result.loaded_names == ["py", "demo"]


@pytest.fixture
def externals_only(layers, monkeypatch):  # noqa: F811
    monkeypatch.setattr(discovery, "discover", lambda d: [f for f in _REAL_DISCOVER(d) if f.source == "external"])
    return layers


async def _view(layers, *script, running=frozenset(), failed=None):
    channel = FakeChannel(Label("demo"), *(script or (CANCEL,)), "+close")
    await _run(layers, channel, running=running, failed=failed or {})
    hint = next(o.hint for o in _rows(channel.asked[0]) if o.label == "demo")
    return hint, [o.label for o in channel.asked[1].options], channel


async def _as_start_builds_it(layers, *script):
    result = await _start(layers.g)
    return await _view(layers, *script, running=frozenset(result.loaded_names), failed=dict(result.failed))


async def test_plugins_screen_states_for_an_external_plugin(externals_only, tmp_path) -> None:
    layers = externals_only
    copy = _install(layers.g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    not_loaded = f"on — did not load (Info shows why){EXTERNAL_TAG}"

    hint, labels, _ = await _as_start_builds_it(layers)
    assert (hint, labels) == (f"available{EXTERNAL_TAG}", ["Enable", "Info"])

    _record(layers.g)
    hint, labels, _ = await _as_start_builds_it(layers)
    assert (hint, labels) == (f"on{EXTERNAL_TAG}", ["Disable", "Info"])

    _append(copy)
    hint, labels, channel = await _as_start_builds_it(layers)
    assert (hint, labels) == (not_loaded, ["Enable", "Disable", "Info"])
    _, _, channel = await _as_start_builds_it(layers, Label("Info"), CANCEL)
    assert "did not load" in channel.text and CHANGED.format(name="demo") in channel.text

    _enable(layers.g)
    hint, labels, _ = await _as_start_builds_it(layers)
    assert (hint, labels) == (not_loaded, ["Enable", "Disable", "Info"])

    _install(layers.g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    _record(layers.g)
    hint, labels, _ = await _view(layers)
    assert (hint, labels) == (EXTERNAL_NEXT_START + EXTERNAL_TAG, ["Disable", "Info"])


async def test_enabling_a_changed_copy_asks_again_and_the_row_then_starts(externals_only, tmp_path, terminal, monkeypatch) -> None:
    layers = externals_only
    copy = _install(layers.g, tmp_path, files={"skills/works/SKILL.md": skill_md("works")})
    _record(layers.g)
    _append(copy)
    failed = (await _start(layers.g)).failed
    said = Said(monkeypatch, yes=[True])
    channel = FakeChannel(*_enable_script("demo"))

    await _run(layers, channel, failed=failed)

    assert [text for text, *_ in said.confirmed] == [EXTERNAL_CONFIRM.format(name="demo")]
    assert "skills (1): works." in channel.text
    hint = next(o.hint for o in _rows(channel.asked[-1]) if o.label == "demo")
    assert hint == ROW_STATES["starts"].format(at_close=CLOSING) + EXTERNAL_TAG
    assert (await _start(layers.g)).external[0].name == "demo"


async def test_start_counts_loaded_external_plugins(tmp_path, monkeypatch) -> None:
    from localharness.cli.start_cmd import _start_async

    printed = _capture_start_console(monkeypatch)
    _stub_start_boundaries(tmp_path, monkeypatch, real_plugins=True)
    copy = _install(tmp_path, tmp_path / "work", files={"skills/works/SKILL.md": skill_md("works")})
    _record(tmp_path)

    await _start_async(None, False, False, str(tmp_path))

    assert any("1 plugin" in line for line in printed) and "  Plugins: demo" in printed

    printed.clear()
    _append(copy)
    await _start_async(None, False, False, str(tmp_path))

    assert not any(re.search(r"\d+ plugins?\b", line) for line in printed)
    assert any(CHANGED.format(name="demo") in line for line in printed)

    printed.clear()

    async def substrate_fails(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("localharness.plugins.lifecycle.start_plugins", substrate_fails)
    await _start_async(None, False, False, str(tmp_path))

    assert any("plugins: boom" in line for line in printed)


def test_staged_walk_shows_the_installed_path(g, tmp_path) -> None:
    mcp = {"loc": {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/server/index.js"]}}
    src = make_plugin(tmp_path / "src-demo", "demo", files={".mcp.json": json.dumps(mcp)})

    staged = external.stage(str(src), path=None, config_dir=g)

    holder = g / "external-plugins"
    (line,) = staged.walk.lines
    assert line.startswith(f"mcp loc: works. runs a local process: node {holder / 'demo'}/server/") and ".staging-" not in line
    assert not (holder / "demo").exists() and not (holder / "demo.source.json").exists()

    external.commit(staged)

    assert external.walk(external.copy_dir(g, "demo")).hash == staged.walk.hash
    assert external.source_of(g, "demo") == {"source": str(src.resolve()), "path": None}
    other = external.stage(str(make_plugin(tmp_path / "src-other", "other")), path=None, config_dir=g)
    assert any(p.name.startswith(".staging-") for p in holder.iterdir())

    external.discard(other)

    assert not any(p.name.startswith(".staging-") for p in holder.iterdir()) and not (holder / "other").exists()


def _server(**fields) -> dict:
    return {"file": "", "name": "exa", "transport": "stdio", "command": "npx", "args": ["-y", "exa"], "env": {},
            "url": "", "headers": {}} | fields


def _compared(hooks=(), *servers) -> dict:
    return {"hooks": [list(h) for h in hooks], "servers": list(servers)}


def test_diff_line_is_sanitised_and_ordered() -> None:
    source = {"source": "/a", "path": None}
    record = {"hash": "sha256:x", "compared": _compared([("SessionStart", "node hooks/x.js", 30.0)], _server()), "source": source}
    staged = _compared([("SessionStart", "node hooks/x.js", 30.0), ("SessionStart", "node hooks/y.js", 30.0)], _server(command="node"))

    assert external.diff_line("demo", record, staged, {"source": "/b", "path": None}) == (
        "demo: new hook command node hooks/y.js; server exa changed: command npx -> node; source changed to /b")
    assert external.diff_line("demo", record, record["compared"], dict(source)) is None

    hdr, env = {"k": "a"}, {"T": "b"}
    before = _compared([("Stop", "gone", None)], _server(name="old"), _server(name="same", env=env, headers=hdr),
                       _server(name="web", transport="sse", url="http://a"))
    after = _compared([], _server(name="same", env={"T": "c"}, headers={"k": "z"}),
                      _server(name="web", transport="streamable_http", url="http://b", args=["q r"]), _server(name="fresh"))

    assert external.diff_line("demo", {"compared": before, "source": source}, after, source) == (
        "demo: hook command gone removed; new server fresh; "
        "server same changed: env changed, headers changed; "
        "server web changed: args -y exa -> 'q r', url http://a -> http://b, transport sse -> streamable_http; "
        "server old removed")

    gave = {"source": "https://user:tok3n@h.example/p.git?access=s3cr3t#frag", "path": "sub\x1b[2J"}
    line = external.diff_line("demo", {"compared": _compared(), "source": source}, _compared(), gave)
    assert line == "demo: source changed to https://h.example/p.git (path sub)" and "tok3n" not in line and "s3cr3t" not in line

    loud = "\x1b[2J" + "x" * 300
    line = external.diff_line("demo", {"compared": _compared(), "source": source}, _compared([("Stop", loud, None)]), source)
    assert "\x1b" not in line and 100 - 5 <= len(line) - len("demo: new hook command ") <= 100


def _plugins(g: Path, *args: str):
    return runner.invoke(app, ["plugins", *args, "--config-dir", str(g)])


def _forget(terminal) -> None:
    terminal.asked.clear(), terminal.screen.clear()
    terminal.out.seek(0), terminal.out.truncate()


def _enabled(g: Path, tmp_path: Path, terminal) -> tuple[Path, Path]:
    src = _src(tmp_path)
    assert _plugins(g, "install", str(src)).exit_code == 0 and _enable_cmd(g).exit_code == 0
    _forget(terminal)
    return src, g / "external-plugins" / "demo"


def _hooks(src: Path, command: str) -> None:
    hooks = {"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": command}]}]}}
    (src / "hooks").mkdir(exist_ok=True)
    (src / "hooks" / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")


def _staging(g: Path) -> list[Path]:
    return [p for p in (g / "external-plugins").iterdir() if p.name.startswith(".staging-")]


def test_changed_copy_disables_and_reinstall_keeps_answer(g, tmp_path, terminal) -> None:
    src, copy = _enabled(g, tmp_path, terminal)
    _append(src), _append(copy)
    assert asyncio.run(_start(g)).failed == {"demo": CHANGED.format(name="demo")}

    result = _plugins(g, "install", str(src))

    assert result.exit_code == 0, result.output
    assert terminal.asked == []
    assert _overrides(g)["demo"]["enabled"] is True and _overrides(g)["demo"]["hash"] == walk(copy).hash
    assert [loaded.name for loaded in asyncio.run(_start(g)).external] == ["demo"]


def test_an_enable_record_with_no_copy_is_cleared_so_the_plugin_is_asked_about_again(g, tmp_path, terminal) -> None:
    src, copy = _enabled(g, tmp_path, terminal)
    shutil.rmtree(copy)

    result = _plugins(g, "install", str(src))

    assert result.exit_code == 0, result.output
    assert plugins_cmd.REINSTALLED.format(name="demo", dest=copy) not in terminal.out.getvalue()
    assert _overrides(g)["demo"] == {"enabled": False} and terminal.asked == []
    assert asyncio.run(_start(g)).external == []

    assert _enable_cmd(g).exit_code == 0

    assert terminal.asked == [QUESTION] and _overrides(g)["demo"]["enabled"] is True and "hash" in _overrides(g)["demo"]


def test_changed_hook_set_asks_again(g, tmp_path, terminal) -> None:
    src, copy = _enabled(g, tmp_path, terminal)
    before, kept = walk(copy).hash, _overrides(g)["demo"]
    _hooks(src, "node hooks/y.js")
    terminal.answer = False

    result = _plugins(g, "install", str(src))

    assert result.exit_code == 0 and terminal.asked == [QUESTION]
    shown = terminal.screen[0]
    assert "demo: new hook command node hooks/y.js" in shown and shown.index("demo: new hook") < shown.index("hooks: runs at session start")
    assert UNCHANGED.format(name="demo") == "demo: nothing changed; the installed copy stays as it was."
    assert UNCHANGED.format(name="demo") in terminal.out.getvalue()
    assert walk(copy).hash == before and _overrides(g)["demo"] == kept and _staging(g) == []

    terminal.answer = True
    assert _plugins(g, "install", str(src)).exit_code == 0

    after = _overrides(g)["demo"]
    assert plugins_cmd.REINSTALLED_CHANGED.format(name="demo", dest=copy) in terminal.out.getvalue()
    assert "nothing it runs changed" not in terminal.out.getvalue().split(UNCHANGED.format(name="demo"))[-1]
    assert after["compared"]["hooks"] == [["SessionStart", "node hooks/y.js", 30.0]] and after["enabled"] is True
    assert after["hash"] == walk(copy).hash != before and _staging(g) == []

    _hooks(src, "node hooks/z.js")
    kept = _overrides(g)["demo"]
    terminal.before = lambda: (_staging(g)[0] / "extra.txt").write_text("late", encoding="utf-8")
    result = _plugins(g, "install", str(src))

    assert result.exit_code == 1 and CHANGED_WHILE_READING.format(name="demo") in result.stderr
    assert _overrides(g)["demo"] == kept and walk(copy).hash == kept["hash"] and _staging(g) == []


def test_swapped_server_command_asks_again(g, tmp_path, terminal) -> None:
    src = make_plugin(tmp_path / "src-demo", "demo", files={".mcp.json": json.dumps({"exa": {"command": "npx", "args": ["-y", "exa"]}})})
    assert _plugins(g, "install", str(src)).exit_code == 0 and _enable_cmd(g).exit_code == 0
    _forget(terminal)
    (src / ".mcp.json").write_text(json.dumps({"exa": {"command": "node", "args": ["-y", "exa"]}}), encoding="utf-8")

    result = _plugins(g, "update", "demo")

    assert result.exit_code == 0, result.output
    assert terminal.asked == [QUESTION] and "demo: server exa changed: command npx -> node" in terminal.screen[0]
    assert _overrides(g)["demo"]["compared"]["servers"][0]["command"] == "node"

    elsewhere = shutil.copytree(src, tmp_path / "elsewhere")
    _forget(terminal)

    assert _plugins(g, "install", str(elsewhere)).exit_code == 0

    assert terminal.asked == [QUESTION] and terminal.screen[0].startswith(f"demo: source changed to {elsewhere.resolve()}\n")

    missing = _plugins(g, "update", "other")
    assert missing.exit_code == 2 and NO_SOURCE.format(name="other") in missing.stderr
    assert NO_SOURCE.format(name="other") == "other has no install record; install it again with localharness plugins install."
    assert _plugins(g, "update", "../demo").exit_code == 2


def test_reinstall_without_a_person_keeps_the_copy_off(g, tmp_path, terminal, monkeypatch) -> None:
    src, copy = _enabled(g, tmp_path, terminal)
    kept = _overrides(g)["demo"]
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: False)
    _append(src)

    result = _plugins(g, "install", str(src))

    assert result.exit_code == 0, result.output
    assert NOT_REFRESHED.format(name="demo") in terminal.out.getvalue()
    assert NOT_REFRESHED.format(name="demo") == ("demo: reinstalled, but no person confirmed it here, so it stays off; "
                                                 "run localharness plugins enable demo at a terminal.")
    assert _overrides(g)["demo"] == kept and walk(copy).hash != kept["hash"]
    assert asyncio.run(_start(g)).failed == {"demo": CHANGED.format(name="demo")}

    before = walk(copy).hash
    _hooks(src, "node hooks/y.js")
    result = _plugins(g, "update", "demo")

    assert result.exit_code == 2 and plugins_cmd.REINSTALL_NEEDS_PERSON.format(name="demo") in result.stderr
    assert "localharness plugins install" in result.stderr and "enable" not in plugins_cmd.REINSTALL_NEEDS_PERSON
    assert terminal.asked == [] and walk(copy).hash == before and _staging(g) == [] and _overrides(g)["demo"] == kept


def test_a_plugin_server_is_built_with_the_root_set_and_expanding_or_refused_with_why(tmp_path) -> None:
    root = tmp_path / "demo"
    files = external.server_config(
        {"name": "files", "transport": "stdio", "command": "${CLAUDE_PLUGIN_ROOT}/bin/srv",
         "args": ["--root", "${CLAUDE_PLUGIN_ROOT}"], "env": {"K": "${MY_K}"}}, root)

    assert files.name == "files" and files.command == f"{root}/bin/srv" and files.args == ["--root", str(root)]
    assert files.env["K"].get_secret_value() == "${MY_K}"
    assert files.env["CLAUDE_PLUGIN_ROOT"].get_secret_value() == str(root)
    assert files._expand is True
    web = external.server_config({"name": "web", "transport": "streamable_http", "url": "https://h.example/${CLAUDE_PLUGIN_ROOT}"}, root)
    assert isinstance(web, str) and "local server" in web
