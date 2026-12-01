"""An installed external plugin is a plan entry with no Python class: discovered from the machine only, never imported."""
from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from localharness.cli import plugins_cmd
from localharness.cli.app import app
from localharness.config.loader import ConfigLoader
from localharness.plugins import builtin, discovery, external
from localharness.plugins.api import PluginPaths
from localharness.plugins.discovery import DiscoveredPlugin
from localharness.plugins.lifecycle import doctor_rows, start_plugins
from localharness.plugins.external import context_for, walk
from localharness.plugins.plan import EXTERNAL_KIND, EXTERNAL_SUMMARY
from localharness.plugins.resolve import resolve
from localharness.core.bus import EventBus
from localharness.tools.registry import ToolRegistry
from tests.external_plugin import make_plugin, skill_md
from tests.unit.test_doctor_layer_report import _layout
from tests.unit.test_plugins_interview import FakeChannel, _rows, _run
from tests.unit.test_plugins_pass import layers  # noqa: F401 — the fixture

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
    assert result.running == [] and result.failed == {} and result.unconfigured == {}


def test_no_path_imports_an_external_plugin(g, tmp_path, monkeypatch) -> None:
    copy = _install(g, tmp_path)
    marker = tmp_path / "ran"
    (copy / "__init__.py").write_text(f"open({str(marker)!r}, 'w').write('x')\nplugin = None\n", encoding="utf-8")

    with pytest.raises(TypeError, match="external plugin"):
        discovery.load_plugin_class(DiscoveredPlugin("demo", "external", str(copy)))
    result = runner.invoke(app, ["plugins", "enable", "demo", "--set", "k=v", "--config-dir", str(g)])

    assert result.exit_code == 2, result.output
    assert not marker.exists() and not (g / "overrides.yaml").exists()


async def test_doctor_rows_hold_an_external_plugin_without_a_class(g, tmp_path) -> None:
    _install(g, tmp_path)
    _enable(g)

    rows = await doctor_rows(resolve(ConfigLoader(config_dir=g)), paths=_paths(g))

    assert [(r.name, r.state, r.bundled) for r in rows] == [("demo", "on", False)]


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
