"""A plugin's derived agents are the loader's lowest agent layer, held to the floor of any agent file."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from localharness.agent.loop import AgentLoop
from localharness.agent.permissions import PermissionEvaluator
from localharness.agent.subagent import make_explore_agent_runner
from localharness.config.loader import ConfigLoader, ConfigNotFoundError
from localharness.config.models import AgentConfig
from localharness.plugins.convert import convert_agent
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.capabilities import CoResidenceError, MCPIsolationError
from localharness.tools.mcp import MCPToolWrapper
from localharness.tools.registry import ToolRegistry


def _put(folder: Path, stem: str, data: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _derived(root: Path, plugin: str, agents: dict[str, str]) -> Path:
    folder = root / f"{plugin}.derived" / "agents"
    for stem, role in agents.items():
        _put(folder, stem, convert_agent(stem, f"---\nname: {stem}\n---\n{role}\n", {}).config)
    return folder


def _world(tmp_path: Path) -> tuple[ConfigLoader, dict[str, Path]]:
    layer = tmp_path / "proj" / ".localharness"
    loader = ConfigLoader(config_dir=tmp_path / "machine", local_config_dir=layer)
    _put(tmp_path / "machine" / "agents", "helper", {"name": "helper", "role": "machine helper"})
    _put(layer / "agents", "proj", {"name": "proj", "role": "project proj"})
    dirs = {
        "alpha": _derived(tmp_path, "alpha", {
            "solo": "alpha solo", "dup": "alpha dup", "helper": "alpha helper", "proj": "alpha proj",
            "explore": "alpha explore", "mcp-docs": "alpha server"}),
        "zeta": _derived(tmp_path, "zeta", {"dup": "zeta dup", "late": "zeta late"}),
    }
    return loader, dirs


def test_plugin_agents_are_the_lowest_layer(tmp_path):
    loader, dirs = _world(tmp_path)
    with pytest.raises(ConfigNotFoundError):
        loader.load_agent("solo")
    assert loader.agent_file("solo") is None
    assert loader.agents_dir("plugin") is None

    loader.add_plugin_agents({"alpha": dirs["alpha"], "zeta": dirs["zeta"]})

    helper = loader.load_agent("helper")
    assert (helper.role, helper.from_plugin) == ("machine helper", None)
    proj = loader.load_agent("proj")
    assert (proj.role, proj.from_plugin) == ("project proj", None)
    solo = loader.load_agent("solo")
    assert (solo.role, solo.from_plugin) == ("alpha solo", "alpha")
    assert type(solo) is AgentConfig
    assert loader.load_agent("solo") is solo
    dup = loader.load_agent("dup")
    assert (dup.role, dup.from_plugin) == ("alpha dup", "alpha")
    assert loader.load_agent("late").from_plugin == "zeta"

    assert loader.agent_file("solo").origin == "plugin"
    assert loader.agent_file("helper").origin == "machine"
    winners = loader.agent_winners()
    assert (winners["solo"].origin, winners["solo"].path) == ("plugin", dirs["alpha"] / "solo.yaml")
    assert winners["dup"].path == dirs["alpha"] / "dup.yaml"
    assert winners["late"].path == dirs["zeta"] / "late.yaml"
    assert (winners["helper"].origin, winners["proj"].origin) == ("machine", "project")

    assert not any(d.parent in p.parents for d in dirs.values() for p in loader.agent_yaml_paths())
    assert [d["name"] for d in loader.discover_agents()] == ["helper", "proj"]
    assert loader.list_agents() == ["helper", "proj"]

    base = AgentConfig(name="explore", role="base")
    assert loader.overlay_builtin_config("explore", base) == base


def test_a_server_agent_name_is_never_a_plugin_agents(tmp_path):
    loader, dirs = _world(tmp_path)
    loader.add_plugin_agents({"alpha": dirs["alpha"]})
    assert loader.agent_file("mcp-docs") is None
    assert "mcp-docs" not in loader.agent_winners()
    with pytest.raises(ConfigNotFoundError):
        loader.load_agent("mcp-docs")


@pytest.fixture
def _no_turn(monkeypatch):
    ran: list = []

    async def turn(self, task, *a, **k):
        ran.append(task)
        return "done"

    monkeypatch.setattr(AgentLoop, "run_turn", turn)
    return ran


async def test_a_tampered_derived_agent_still_meets_the_floor(tmp_path, bus, _no_turn):
    loader, _ = _world(tmp_path)
    folder = tmp_path / "x.derived" / "agents"
    _put(folder, "tampered", {"name": "tampered", "role": "r", "tools": {"add": ["web_fetch", "bash_exec"]}})
    _put(folder, "mcpish", {"name": "mcpish", "role": "r", "tools": {"add": ["mcp:docs__lookup"]}})
    _put(folder, "plain", {"name": "plain", "role": "r", "tools": {"add": ["read"]}})
    loader.add_plugin_agents({"x": folder})

    reg = ToolRegistry()
    await register_builtin_tools(reg)
    await reg.register(MCPToolWrapper("lookup", "d", {"type": "object", "properties": {}}, None, "docs"), scope="mcp")
    reg.own("mcp-docs", "mcp/docs")
    runner = make_explore_agent_runner(
        llm=object(), bus=bus, base_registry=reg, permission_evaluator=PermissionEvaluator(),
        get_parent_session_id=lambda: "sid", load_agent=loader.load_agent)

    with pytest.raises(CoResidenceError):
        await runner("tampered", "t")
    with pytest.raises(MCPIsolationError, match="mcp-docs"):
        await runner("mcpish", "t")
    assert _no_turn == []
    await runner("plain", "t")
    assert len(_no_turn) == 1
