"""An installed external plugin is a plan entry with no Python class: discovered from the machine only, never imported."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from localharness.cli.app import app
from localharness.config.loader import ConfigLoader
from localharness.plugins import builtin, discovery, external
from localharness.plugins.api import PluginPaths
from localharness.plugins.discovery import DiscoveredPlugin
from localharness.plugins.lifecycle import doctor_rows, start_plugins
from localharness.plugins.plan import EXTERNAL_SUMMARY
from localharness.plugins.resolve import resolve
from localharness.core.bus import EventBus
from localharness.tools.registry import ToolRegistry
from tests.external_plugin import make_plugin

runner = CliRunner()
_REAL_DISCOVER = discovery.discover
_CONFIG = {"version": "1", "provider": {"provider_type": "vllm", "base_url": "http://localhost:8000/v1",
                                        "default_model": "m"}}


@pytest.fixture
def g(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", ())
    monkeypatch.setattr(discovery, "discover", lambda d: [f for f in _REAL_DISCOVER(d) if f.source != "entry_point"])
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
