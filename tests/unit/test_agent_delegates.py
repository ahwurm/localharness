"""An agent's file lists whom its `agent` tool may call: the key, the view, the root's wiring and the refusal."""
from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from localharness.cli.start_cmd import _start_async
from localharness.config.loader import ConfigLoader
from localharness.config.models import AgentConfig
from localharness.orchestrator.cards import AgentCardRegistry, ListedAgents
from localharness.tools.builtin.agent_tool import AGENT_ARGS, BUILTIN_AGENT_NAMES, AgentTool
from localharness.tools.mcp import server_agent
from tests.unit.test_project_agents import _agent, _layers, _write
from tests.unit.test_start_cmd import _capture_start_console, _stub_start_boundaries
from tests.unit.test_start_floor import _capture_agent


async def _start(tmp_path, monkeypatch, root, *others):
    from localharness.agent import subagent
    from localharness.agent.subagent import DelegationResult

    agents = tmp_path / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / "solo.yaml").write_text(yaml.safe_dump({"name": "solo", "role": "r", "model": "inherit", **root}))
    for name in others:
        (agents / f"{name}.yaml").write_text(yaml.safe_dump({"name": name, "role": "r", "model": "inherit"}))
    _stub_start_boundaries(tmp_path, monkeypatch)
    loops = _capture_agent(monkeypatch)
    printed = _capture_start_console(monkeypatch)
    seen: list[str] = []

    async def record(task, **kw):
        seen.append(kw["agent_config"].name)
        return DelegationResult("done", raw="done")

    monkeypatch.setattr(subagent, "dispatch_config_subagent", record)
    await _start_async("solo", False, False, str(tmp_path))
    return loops[0], printed, seen


def _tool(loop):
    return loop._tools._tools["global"]["agent"]


def _shown(loop):
    cfg = loop._config
    return set(loop._tools.get_tools_for_agent(cfg.name, cfg.division or "", cfg.tools))


def _refused(name):
    return f"you may delegate only to a-b, not {name!r}. Retry with one of those, or finish without delegating."


def test_delegates_is_unset_by_default_and_a_list_is_kept_with_hyphens():
    assert AgentConfig(name="a", role="r").delegates is None
    assert AgentConfig(name="a", role="r", delegates=["a_b", "c-d", "e_f_g"]).delegates == ["a-b", "c-d", "e-f-g"]
    assert AgentConfig(name="a", role="r", delegates=["a-b", "a_b", "c-d", "c_d"]).delegates == ["a-b", "c-d"]
    assert AgentConfig(name="a", role="r", delegates=["A-B"]).delegates == ["A-B"]
    assert AgentConfig(name="a", role="r", delegates=[""]).delegates == [""]
    empty = AgentConfig(name="a", role="r", delegates=[]).delegates
    assert empty == [] and empty is not None
    with pytest.raises(ValidationError):
        AgentConfig(name="a", role="r", delegates="a-b")
    description = AgentConfig.model_fields["delegates"].description
    assert isinstance(description, str) and description


def test_an_agent_file_carries_delegates_through_the_loader(tmp_path):
    loader, machine, _ = _layers(tmp_path)
    _write(machine, "solo", {**_agent("solo"), "delegates": ["a_b"]})
    _write(machine, "none", {**_agent("none"), "delegates": []})
    _write(machine, "plain", _agent("plain"))
    assert loader.load_agent("solo").delegates == ["a-b"]
    assert loader.load_agent("none").delegates == []
    assert loader.load_agent("plain").delegates is None


def test_the_view_lists_the_registrys_listed_agents_live_in_the_registrys_order_with_a_length_and_purposes():
    registry = AgentCardRegistry()
    view = ListedAgents(registry, ["web-researcher", "a-b", "late", "gone"])
    assert list(view) == ["web-researcher"] and len(view) == 1
    registry.register_from_config(AgentConfig(name="a-b", role="r", purpose="Does b."))
    registry.register_from_config(AgentConfig(name="zz", role="r"))
    assert list(view) == ["web-researcher", "a-b"] and len(view) == 2
    assert view.purpose("a-b") == "Does b." and view.purpose("web-researcher") == ""
    assert "zz" in list(registry) and "zz" not in list(view)
    undo = registry.register_generated(AgentConfig(name="late", role="r"))
    assert list(view) == ["web-researcher", "a-b", "late"]
    undo()
    assert list(view) == ["web-researcher", "a-b"]


async def _raises_key_error(*a, **k):
    raise KeyError


async def _raises_empty_value_error(*a, **k):
    raise ValueError("")


@pytest.mark.parametrize("runner", [_raises_key_error, _raises_empty_value_error])
async def test_the_roster_and_the_available_lines_of_the_tool_name_only_the_listed_agents(runner):
    registry = AgentCardRegistry()
    registry.register_from_config(AgentConfig(name="a-b", role="r", purpose="Does b."))
    registry.register_from_config(AgentConfig(name="c-d", role="r"))
    tool = AgentTool(agent_runner=runner, available_agents=ListedAgents(registry, ["a-b"]))
    text = tool.info().description
    assert "Available agents: a-b (Does b.). " in text
    listed = text.split("Available agents:")[1].split("Use this when")[0]
    assert "c-d" not in listed and "explore" not in listed
    result = await tool.run(agent_id="zz", task="t")
    assert not result.success and result.error == "Agent 'zz' not found. Available: a-b"


async def test_an_mcp_servers_agent_on_the_list_joins_the_roster_once_it_is_registered():
    registry = AgentCardRegistry()

    async def runner(*a, **k):
        return "x"

    tool = AgentTool(agent_runner=runner, available_agents=ListedAgents(registry, ["mcp-ctx"]))
    other = AgentTool(agent_runner=runner, available_agents=ListedAgents(registry, ["a-b"]))
    assert "mcp-ctx" not in tool.info().description and "Available agents: none configured." in tool.info().description
    undo = registry.register_generated(server_agent("ctx", ["ctx__a"]))
    assert "mcp-ctx (the ctx MCP server: a)" in tool.info().description
    assert "mcp-ctx" not in other.info().description
    undo()
    assert "mcp-ctx" not in tool.info().description


async def test_a_root_with_a_list_runs_a_b_under_either_spelling_and_is_refused_any_other_agent_with_the_existing_line(
    tmp_path, monkeypatch
):
    loop, _, seen = await _start(tmp_path, monkeypatch, {"delegates": ["a_b", "a-b"]}, "a-b", "c-d")
    assert loop._config.delegates == ["a-b"]
    assert isinstance(_tool(loop)._available_agents, ListedAgents)
    for spelling in ("a-b", "a_b"):
        assert (await _tool(loop).run(agent_id=spelling, task="t")).success
    assert seen == ["a-b", "a-b"]
    for name in ("c-d", "c_d", "explore", "cruncher", "mcp-ctx", "nobody", "A-B"):
        result = await _tool(loop).run(agent_id=name, task="t")
        assert not result.success and result.error_type == "validation_error"
        assert result.error == _refused(name)
    assert seen == ["a-b", "a-b"]
    empty = await _tool(loop).run(agent_id="", task="t")
    assert empty.error_type == "validation_error" and empty.error == AGENT_ARGS and seen == ["a-b", "a-b"]
    assert "Available agents: a-b. " in _tool(loop).info().description
    assert list(_tool(loop)._available_agents) == ["a-b"]


@pytest.mark.parametrize("root,listed", [({"delegates": ["a-b", "solo"]}, True), ({"delegates": ["a-b"]}, False)])
async def test_a_roots_own_name_is_an_agent_file_like_any_other_in_its_list(tmp_path, monkeypatch, root, listed):
    loop, _, seen = await _start(tmp_path, monkeypatch, root, "a-b")
    registry = AgentCardRegistry(loader=ConfigLoader(config_dir=tmp_path), root_name="solo")
    registry.refresh()
    assert "solo" in list(registry)
    result = await _tool(loop).run(agent_id="solo", task="t")
    assert ("solo" in list(_tool(loop)._available_agents)) is listed
    if listed:
        assert result.success and seen == ["solo"]
    else:
        assert result.error == _refused("solo") and seen == []


async def test_a_root_without_the_key_reaches_every_agent_as_before(tmp_path, monkeypatch):
    loop, _, seen = await _start(tmp_path, monkeypatch, {}, "a-b", "c-d")
    available = _tool(loop)._available_agents
    assert loop._config.delegates is None and "agent" not in loop._config.tools.deny
    assert isinstance(available, AgentCardRegistry)
    assert list(available)[:4] == list(BUILTIN_AGENT_NAMES) and {"a-b", "c-d"} <= set(available)
    for name in ("a-b", "c_d"):
        assert (await _tool(loop).run(agent_id=name, task="t")).success
    assert seen == ["a-b", "c-d"]
    result = await _tool(loop).run(agent_id="nobody", task="t")
    assert result.error.startswith("no agent 'nobody'. Agents: ") and "cruncher" in result.error
    assert "you may delegate only" not in result.error


@pytest.mark.parametrize(
    "root,holds",
    [
        ({}, True),
        ({"delegates": ["a-b"]}, True),
        ({"delegates": []}, False),
        ({"delegates": [], "tools": {"deny": ["agent"]}}, False),
    ],
    ids=["none", "listed", "empty", "empty_and_already_denied"],
)
async def test_delegates_empty_leaves_the_root_without_the_agent_tool(tmp_path, monkeypatch, root, holds):
    loop, _, _ = await _start(tmp_path, monkeypatch, root, "a-b")
    cfg = loop._config
    sentence = "Agents: listed in the agent tool" in loop._index
    assert ("agent" in _shown(loop)) is holds and sentence is holds
    assert (loop._tools.lookup_tool("agent", cfg.name, "", cfg.tools) is not None) is holds
    assert cfg.tools.deny.count("agent") == (0 if holds else 1)
    assert cfg.delegates == root.get("delegates")


async def test_a_call_of_the_agent_tool_by_a_root_with_an_empty_list_is_the_registrys_refusal_and_runs_nothing(
    tmp_path, monkeypatch
):
    from localharness.core.types import ToolCall

    args = {"agent_id": "a-b", "task": "t"}
    call = ToolCall(name="agent", arguments=args, id="c1")
    loop, _, seen = await _start(tmp_path, monkeypatch, {"delegates": []}, "a-b")
    cfg = loop._config
    result = await loop._tools.dispatch("agent", args, "solo", "", cfg.tools)
    assert not result.success and result.error_type == "permission_denied"
    assert result.error == "Tool 'agent' exists but is not permitted for agent 'solo'"
    refusal = loop._refusal(call)
    assert refusal is not None and not refusal.success and refusal.error == result.error and seen == []

    tmp = tmp_path / "listed"
    tmp.mkdir()
    loop, _, seen = await _start(tmp, monkeypatch, {"delegates": ["a-b"]}, "a-b")
    assert loop._refusal(call) is None
    assert (await loop._tools.dispatch("agent", args, "solo", "", loop._config.tools)).success
    assert seen == ["a-b"]
