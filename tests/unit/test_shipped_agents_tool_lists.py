"""Every shipped agent, built-in, critic and MCP server's agent is shown the tools it holds, and the sets are pinned."""
from pathlib import Path

import pytest
import yaml

from localharness.agent.subagent import (
    CHUNK_SUMMARIZER_TOOLS, _advertised_tools, _config_child_allowed, _with_held_tools_listed,
    _without_unoffered_optional_tools,
    build_chunk_summarizer_config, build_cruncher_config, build_explore_config, build_search_verifier_config,
    build_web_researcher_config, builtin_toolset,
)
from localharness.config.models import AgentConfig, ServerAgentConfig
from localharness.orchestrator.task_flow.panel import WEB_CRITIC_TOOLS, critic_names, load_critic
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.capabilities import apply_root_capability_floor
from localharness.tools.mcp import server_agent
from localharness.tools.registry import ToolRegistry
from tests.unit.test_registry import _mcp_tool
from tests.unit.test_tool_list_rule import _Plain, assert_shown_equals_run

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "agents"
CRITIC = {"glob", "grep", "read", "tool_result_get"}
WEB = {"skill", "web_fetch", "web_page_query", "web_search"}


def _example(name: str) -> AgentConfig:
    return AgentConfig.model_validate(yaml.safe_load((EXAMPLES / f"{name}.yaml").read_text(encoding="utf-8")))


async def _base() -> ToolRegistry:
    reg = ToolRegistry()
    await register_builtin_tools(reg, eviction_store=object())
    await reg.register(_Plain("skill"), scope="global")
    await reg.register(_mcp_tool(), scope="mcp")
    reg.own("mcp-ctx", "mcp/ctx")
    return reg


def _child(base, cfg):
    agent_id = cfg.name if isinstance(cfg, ServerAgentConfig) else None
    allowed = _config_child_allowed(cfg)
    child = ToolRegistry.from_allowed(allowed, base_registry=base, agent_id=agent_id)
    return child, _with_held_tools_listed(_without_unoffered_optional_tools(cfg, child), allowed, child)


def _held(reg, cfg, expected):
    assert_shown_equals_run(reg, cfg.name, cfg.division or "", cfg.tools)
    assert set(reg.get_tools_for_agent(cfg.name, cfg.division or "", cfg.tools)) == expected


@pytest.mark.parametrize("name, expected", [
    ("data-analyst", {"bash_exec", "glob", "grep", "read", "skill"}),
    ("frontend-designer", {"bash_exec", "edit", "glob", "grep", "read", "skill", "write"}),
])
async def test_an_example_agent_as_a_child_holds_what_it_is_shown(name, expected):
    child, cfg = _child(await _base(), _example(name))
    _held(child, cfg, expected)


async def test_hn_monitor_as_a_root_holds_what_it_is_shown_without_the_shell():
    base, cfg = await _base(), _example("hn-monitor")
    apply_root_capability_floor(cfg.tools, base.global_schemas(), enabled=True)
    _held(base, cfg, {"chunk", "edit", "glob", "grep", "load_document", "read", "skill", "tool_result_get", "write"})


async def test_hn_monitor_denies_the_shell_by_its_name():
    assert _example("hn-monitor").tools.deny == ["bash_exec"]


_BUILTINS = {
    "explore": (build_explore_config, {"glob", "grep", "read", "skill"}),
    "cruncher": (build_cruncher_config, {"chunk", "tool_result_get"}),
    "chunk-summarizer": (build_chunk_summarizer_config, {"tool_result_get"}),
    "web-researcher": (build_web_researcher_config, WEB),
    "search-verifier": (build_search_verifier_config, WEB),
}


@pytest.mark.parametrize("name", _BUILTINS)
async def test_a_builtin_holds_what_it_is_shown_and_says_so_in_its_diagnostic(name):
    build, expected = _BUILTINS[name]
    base, cfg = await _base(), build()
    toolset = CHUNK_SUMMARIZER_TOOLS if name == "chunk-summarizer" else builtin_toolset(name, base)
    child = ToolRegistry.from_allowed(toolset, base_registry=base)
    _held(child, cfg, expected)
    assert _advertised_tools(child, cfg) == sorted(expected)


@pytest.mark.parametrize("name", sorted(critic_names()))
async def test_a_critic_holds_the_read_only_set(name):
    child, cfg = _child(await _base(), load_critic(name))
    _held(child, cfg, CRITIC)


async def test_the_fact_critic_handed_the_web_tools_holds_them_too():
    child, cfg = _child(await _base(), load_critic("factual", WEB_CRITIC_TOOLS))
    _held(child, cfg, CRITIC | {"web_fetch", "web_page_query", "web_search"})


async def test_an_mcp_servers_agent_holds_its_tool_and_skill_on_a_base_registry():
    base, cfg = await _base(), server_agent("ctx", ["ctx__a"])
    _held(base, cfg, {"mcp:ctx__a", "skill"})


async def test_an_mcp_servers_agent_holds_its_tool_and_skill_as_a_child():
    child, cfg = _child(await _base(), server_agent("ctx", ["ctx__a"]))
    _held(child, cfg, {"mcp:ctx__a", "skill"})
