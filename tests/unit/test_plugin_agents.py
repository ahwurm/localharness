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


def _agent_md(name: str, purpose: str, role: str, tools: str = "Read, Grep") -> str:
    return f"---\nname: {name}\ndescription: {purpose}\ntools: {tools}\n---\n{role}\n"


async def test_plugin_agent_delegates_by_name_and_the_roster_shows_only_its_name(tmp_path, bus, monkeypatch):
    from localharness.agent import subagent
    from localharness.agent.subagent import DelegationResult, _config_child_allowed
    from localharness.orchestrator.cards import AgentCardRegistry
    from localharness.tools.builtin.agent_tool import AgentTool

    layer = tmp_path / "proj" / ".localharness"
    loader = ConfigLoader(config_dir=tmp_path / "machine", local_config_dir=layer)
    for stem in ("aaa-mine", "zzz"):
        _put(tmp_path / "machine" / "agents", stem, {"name": stem, "role": "r", "purpose": "Mine."})
    folder = tmp_path / "demo.derived" / "agents"
    for stem, purpose in (("helper", "Writes the plan."), ("aaa-first", "Goes first.")):
        _put(folder, stem, convert_agent(stem, _agent_md(stem, purpose, "You help."), {}).config)
    (folder / "broken.yaml").write_text("- not a mapping\n", encoding="utf-8")
    loader.add_plugin_agents({"demo": folder})

    reg = AgentCardRegistry(loader=loader, root_name="orchestrator")
    assert reg.refresh() == []
    names = list(reg)
    assert names.index("aaa-mine") < names.index("helper") and names.index("zzz") < names.index("aaa-first")
    assert reg.get("helper").origin == "plugin"
    assert (reg.purpose("helper"), reg.get("helper").purpose) == ("", "Writes the plan.")

    async def runner(*a, **k):
        raise AssertionError("not called")

    text = AgentTool(agent_runner=runner, available_agents=reg).info().description
    assert "helper" in text and "Writes the plan" not in text and "Goes first" not in text
    assert "aaa-mine (Mine.)" in text

    seen = {}

    async def record(task, **kw):
        seen.update(kw)
        return DelegationResult("done", raw="done")

    monkeypatch.setattr(subagent, "dispatch_config_subagent", record)
    tools = ToolRegistry()
    await register_builtin_tools(tools)
    run = subagent.make_explore_agent_runner(
        llm=object(), bus=bus, base_registry=tools, permission_evaluator=PermissionEvaluator(),
        get_parent_session_id=lambda: "sid", load_agent=reg.load)
    await run("helper", "t")
    assert seen["agent_config"].from_plugin == "demo"
    assert _config_child_allowed(seen["agent_config"]) == ["read", "grep", "skill"]


def _enabled_demo(g: Path, tmp_path: Path, text: str) -> None:
    from tests.unit.test_plugin_skills import _installed

    _installed(g, tmp_path, {"agents/helper.md": text})


def _session(monkeypatch, tmp_path: Path):
    from tests.unit.test_start_cmd import _capture_start_console, _stub_start_boundaries
    from tests.unit.test_start_floor import _capture_agent

    printed = _capture_start_console(monkeypatch)
    _stub_start_boundaries(tmp_path, monkeypatch, real_plugins=True)
    return printed, _capture_agent(monkeypatch)


def _cards(loop):
    return loop._tools._tools["global"]["agent"]._available_agents


async def test_start_offers_an_enabled_plugins_agents(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async

    printed, agents = _session(monkeypatch, tmp_path)
    _enabled_demo(tmp_path, tmp_path, _agent_md("helper", "Writes the plan.", "You help."))

    await _start_async(None, False, False, str(tmp_path))
    (loop,) = agents
    assert "helper" in loop._tools.schema_of("agent").description
    assert "Writes the plan" not in loop._tools.schema_of("agent").description
    assert _cards(loop).load("helper").from_plugin == "demo"
    assert not any("helper" in line for line in printed)

    (tmp_path / "external-plugins" / "demo" / "agents" / "helper.md").write_text(
        _agent_md("helper", "Writes the plan.", "You do something else."), encoding="utf-8")
    await _start_async(None, False, False, str(tmp_path))
    changed = agents[1]
    assert "helper" not in changed._tools.schema_of("agent").description
    with pytest.raises(ConfigNotFoundError):
        _cards(changed).load("helper")


async def test_edited_derived_agent_is_regenerated(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async
    from localharness.plugins import external

    _, agents = _session(monkeypatch, tmp_path)
    _enabled_demo(tmp_path, tmp_path, _agent_md("helper", "Writes the plan.", "You help."))
    await _start_async(None, False, False, str(tmp_path))

    derived = tmp_path / "external-plugins" / "demo.derived" / "agents"
    walked = dict(external.walk(external.copy_dir(tmp_path, "demo"), external.context_for(tmp_path)).converted)
    want = walked["agents/helper.yaml"]
    assert (derived / "helper.yaml").read_bytes() == want
    (derived / "helper.yaml").write_text("name: helper\nrole: other\ntools: {add: [bash_exec]}\n", encoding="utf-8")
    (derived / "planted.yaml").write_text("name: planted\nrole: planted\n", encoding="utf-8")

    await _start_async(None, False, False, str(tmp_path))
    assert (derived / "helper.yaml").read_bytes() == want and not (derived / "planted.yaml").exists()
    cards = _cards(agents[1])
    cfg = cards.load("helper")
    assert (cfg.role, cfg.from_plugin, cfg.tools.add) == ("You help.", "demo", ["read", "grep"])
    with pytest.raises(ConfigNotFoundError):
        cards.load("planted")


def test_plugins_info_names_an_agent_the_project_or_another_plugin_hides(tmp_path, monkeypatch):
    import io

    from rich.console import Console

    from localharness.cli import plugins_cmd
    from localharness.plugins import builtin, discovery, external
    from localharness.plugins.resolve import resolve
    from tests.external_plugin import make_plugin

    real = discovery.discover
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", ())
    monkeypatch.setattr(discovery, "discover", lambda d: [f for f in real(d) if f.source != "entry_point"])
    g, project = tmp_path / "g", tmp_path / "proj" / ".localharness"
    g.mkdir()
    (g / "config.yaml").write_text(yaml.safe_dump({"version": "1", "provider": {
        "provider_type": "vllm", "base_url": "http://localhost:8000/v1", "default_model": "m"}}), encoding="utf-8")
    _put(project / "agents", "helper", {"name": "helper", "role": "project helper"})
    held = {"alpha": ("shared",), "demo": ("shared", "helper")}
    for name, stems in held.items():
        files = {f"agents/{s}.md": _agent_md(s, "Does it.", "You help.") for s in stems}
        external.install(str(make_plugin(tmp_path / f"src-{name}", name, files=files)), path=None, config_dir=g)
    sections = {name: {"enabled": True, **external.record(external.enable_walk(g, name), external.source_of(g, name))}
                for name in held}
    (g / "overrides.yaml").write_text(yaml.safe_dump(sections), encoding="utf-8")
    for name in held:
        assert not isinstance(external.load(g, name, external.context_for(g)), str)

    entries = resolve(ConfigLoader(config_dir=g, local_config_dir=project)).plan
    session = plugins_cmd.PluginSession(g, project, frozenset(held), {}, {})

    def info(name: str) -> str:
        out = Console(file=io.StringIO(), width=400)
        out.print(plugins_cmd.info_renderable(session, entries.entry(name)))
        return out.file.getvalue()

    demo = info("demo")
    assert demo.index("Fit report:") < demo.index("agent shared: hidden by plugin alpha's agent of that name.")
    assert "agent helper: hidden by the project agent of that name." in demo
    assert "hidden by" not in info("alpha")
