"""An agent's file lists whom its `agent` tool may call: the key, the view, the root's wiring and the refusal."""
from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from localharness.agent.permissions import PermissionEvaluator
from localharness.cli.start_cmd import _start_async
from localharness.config.loader import ConfigLoader
from localharness.config.models import AgentConfig
from localharness.orchestrator.cards import AgentCardRegistry, ListedAgents
from localharness.tools.builtin.agent_tool import AGENT_ARGS, BUILTIN_AGENT_NAMES, AgentTool
from localharness.tools.mcp import server_agent
from localharness.tools.registry import ToolRegistry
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
    for name in ("c-d", "c_d", "explore", "cruncher", "mcp-ctx", "nobody", "A-B", " a-b", "a-b\n", "\ta_b"):
        result = await _tool(loop).run(agent_id=name, task="t")
        assert not result.success and result.error_type == "validation_error"
        assert result.error == _refused(name)
    assert seen == ["a-b", "a-b"]
    empty = await _tool(loop).run(agent_id="", task="t")
    assert empty.error_type == "validation_error" and empty.error == AGENT_ARGS and seen == ["a-b", "a-b"]
    assert "Available agents: a-b. " in _tool(loop).info().description
    assert list(_tool(loop)._available_agents) == ["a-b"]


async def test_a_list_holds_a_name_exactly_as_written_so_a_spaced_name_reaches_no_agent(tmp_path, monkeypatch):
    loop, printed, seen = await _start(tmp_path, monkeypatch, {"delegates": [" a-b"]}, "a-b")
    assert loop._config.delegates == [" a-b"]
    refused = await _tool(loop).run(agent_id="a-b", task="t")
    assert refused.error_type == "validation_error" and refused.error.endswith("not 'a-b'. Retry with one of those, or finish without delegating.")
    spaced = await _tool(loop).run(agent_id=" a-b", task="t")
    assert not spaced.success and "you may delegate only" not in spaced.error and seen == []
    assert "delegates: no agent named ' a-b' (did you mean a-b?)" in _summary(printed)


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


def _runner(subagent, **kw):
    return subagent.make_explore_agent_runner(
        llm=object(), bus=object(), base_registry=ToolRegistry(),
        permission_evaluator=PermissionEvaluator(), get_parent_session_id=lambda: "sid",
        depth=0, max_subagent_depth=2, **kw)


def _only(*names):
    return lambda name: f"you may delegate only to {', '.join(names)}, not {name!r}. Retry with one of those, or finish without delegating."


async def test_the_nested_runner_of_a_built_in_that_may_delegate_is_given_its_own_list_and_never_the_roots(monkeypatch):
    from localharness.agent import subagent

    registry = AgentCardRegistry()
    registry.register_from_config(AgentConfig(name="a-b", role="r"))
    names = ["web-researcher", "a-b"]
    runner = _runner(subagent, available_agents=ListedAgents(registry, names), delegatees=names)
    nested: list[dict] = []
    tools: list = []
    real = subagent.make_explore_agent_runner

    def record(**kw):
        nested.append(kw)
        return real(**kw)

    async def web(task, **kw):
        tools.append(kw["child_agent_tool"])
        return "[web research] ok"

    monkeypatch.setattr(subagent, "make_explore_agent_runner", record)
    monkeypatch.setattr(subagent, "dispatch_web_subagent", web)
    await runner("web-researcher", "research x")
    (kw,) = nested
    assert kw["delegatees"] == ["search-verifier"] and kw["available_agents"] == ["search-verifier"]
    assert tools[0]._available_agents == ["search-verifier"]


async def test_a_listed_web_researcher_can_still_call_search_verifier_and_only_it(monkeypatch):
    from localharness.agent import subagent
    from localharness.tools.builtin.agent_tool import DelegationArgError

    refused: list[str] = []

    async def web(task, **kw):
        tool = kw["child_agent_tool"]
        out = await tool._agent_runner("search-verifier", "claim: x")
        with pytest.raises(DelegationArgError) as err:
            await tool._agent_runner("explore", "x")
        refused.append(str(err.value))
        return out

    async def verifier(task, **kw):
        return "[search-verifier] verdict=SUPPORTED"

    monkeypatch.setattr(subagent, "dispatch_web_subagent", web)
    monkeypatch.setattr(subagent, "dispatch_search_verifier_subagent", verifier)
    runner = _runner(subagent, available_agents=["web-researcher"], delegatees=["web-researcher"])
    assert await runner("web-researcher", "research x") == "[search-verifier] verdict=SUPPORTED"
    assert refused == [_only("search-verifier")("explore")]


async def test_a_built_in_that_may_not_delegate_is_given_no_agent_tool_whatever_the_root_lists(monkeypatch):
    from localharness.agent import subagent

    given: list = []

    async def spy(task, **kw):
        given.append(kw["child_agent_tool"])
        return "ok"

    monkeypatch.setattr(subagent, "dispatch_explore_subagent", spy)
    monkeypatch.setattr(subagent, "dispatch_search_verifier_subagent", spy)
    runner = _runner(subagent, delegatees=["explore", "search-verifier"])
    await runner("explore", "t")
    await runner("search-verifier", "t")
    assert given == [None, None]
    assert subagent.NON_LEAF_AGENTS == {"web-researcher": ["search-verifier"]}


async def test_a_config_child_reads_delegates_and_holds_no_agent_tool_either_way(monkeypatch, tmp_path):
    from localharness.agent.subagent import _config_child_allowed, dispatch_config_subagent
    from localharness.config.models import BudgetConfig, PermissionConfig, ToolConfig
    from tests.unit.test_capabilities import _builtin_registry
    from tests.unit.test_subagent_narrowing import install_fake_loop

    monkeypatch.setenv("LOCALHARNESS_VERIFICATION_LEDGER_DIR", str(tmp_path / "ledger"))
    base = await _builtin_registry()
    assert base.has("agent")
    children = []
    for extra in ({"delegates": ["x"]}, {}):
        cfg = AgentConfig(name="cfg", role="r", tools=ToolConfig(add=["read", "agent"]),
                          permissions=PermissionConfig(budget=BudgetConfig()), **extra)
        loops = install_fake_loop(monkeypatch)
        await dispatch_config_subagent(
            "t", agent_config=cfg, llm=object(), bus=object(), base_registry=base, parent_session_id="p",
            permission_evaluator=PermissionEvaluator())
        child = loops[-1]
        shown = set(child.tool_registry.get_tools_for_agent("cfg", "", child.config.tools))
        assert not child.tool_registry.has("agent") and "agent" not in shown
        assert "agent" not in _config_child_allowed(cfg)
        children.append((child, shown, _config_child_allowed(cfg)))
    (with_key, shown_a, allowed_a), (without, shown_b, allowed_b) = children
    assert shown_a == shown_b and allowed_a == allowed_b
    assert with_key.config.delegates == ["x"] and without.config.delegates is None


async def test_with_a_list_set_an_agent_file_a_built_in_and_an_mcp_servers_agent_each_have_to_be_on_it_to_be_called(
    monkeypatch,
):
    from localharness.agent import subagent
    from localharness.agent.subagent import DelegationResult
    from localharness.tools.builtin.agent_tool import DelegationArgError

    registry = AgentCardRegistry()
    for cfg in (AgentConfig(name="a-b", role="r"), AgentConfig(name="c-d", role="r"),
                server_agent("ctx", ["ctx__a"]), server_agent("other", ["other__x"])):
        registry.register_generated(cfg)
    ran: list[str] = []

    async def config(task, **kw):
        ran.append(kw["agent_config"].name)
        return DelegationResult("done", raw="done")

    async def explore(task, **kw):
        ran.append("explore")
        return "ok"

    monkeypatch.setattr(subagent, "dispatch_config_subagent", config)
    monkeypatch.setattr(subagent, "dispatch_explore_subagent", explore)
    names = ["explore", "a-b", "mcp-ctx"]
    runner = _runner(subagent, load_agent=registry.load, available_agents=ListedAgents(registry, names),
                     delegatees=names)
    for name in ("explore", "a-b", "a_b", "mcp-ctx"):
        await runner(name, "t")
    assert ran == ["explore", "a-b", "a-b", "mcp-ctx"]
    only = _only(*names)
    for name in ("cruncher", "web-researcher", "c-d", "mcp-other", "mcp_other"):
        with pytest.raises(DelegationArgError) as err:
            await runner(name, "t")
        assert str(err.value) == only(name)
    assert len(ran) == 4
    open_runner = _runner(subagent, load_agent=registry.load, delegatees=None)
    await open_runner("c-d", "t")
    await open_runner("mcp-other", "t")
    assert ran[4:] == ["c-d", "mcp-other"]
    assert set(ListedAgents(registry, names)) == set(names) and not {"cruncher", "web-researcher", "c-d"} & set(
        ListedAgents(registry, names))

    registry.register_generated(AgentConfig(name="late-one", role="r"))
    registry.register_generated(server_agent("late", ["late__x"]))
    view = ListedAgents(registry, names)
    assert {"late-one", "mcp-late"} <= set(registry) and not {"late-one", "mcp-late"} & set(view)
    before = len(ran)
    for name in ("late-one", "mcp-late"):
        with pytest.raises(DelegationArgError) as err:
            await runner(name, "t")
        assert str(err.value) == only(name)
    assert len(ran) == before
    await open_runner("late-one", "t")
    await open_runner("mcp-late", "t")
    await _runner(subagent, load_agent=registry.load, delegatees=["late-one"])("late-one", "t")
    assert ran[before:] == ["late-one", "mcp-late", "late-one"]


async def test_a_listed_name_resolves_to_the_agent_file_of_that_name_the_projects_where_only_a_project_has_one(
    tmp_path, monkeypatch
):
    from localharness.agent import subagent
    from localharness.agent.subagent import DelegationResult

    loader, machine, project = _layers(tmp_path)
    _write(project, "helper", {**_agent("helper"), "role": "the project's helper"})
    registry = AgentCardRegistry(loader=loader)
    roles: list[str] = []

    async def config(task, **kw):
        roles.append(kw["agent_config"].role)
        return DelegationResult("done", raw="done")

    monkeypatch.setattr(subagent, "dispatch_config_subagent", config)
    listed = _runner(subagent, load_agent=registry.load, delegatees=["helper"])
    await listed("helper", "t")
    _write(machine, "helper", {**_agent("helper"), "role": "the machine's helper"})
    await listed("helper", "t")
    await _runner(subagent, load_agent=registry.load, delegatees=None)("helper", "t")
    assert roles == ["the project's helper"] * 3


@pytest.mark.parametrize("delegatees", [["a-b"], []])
async def test_the_harness_runs_the_critics_whatever_the_list_says(monkeypatch, delegatees):
    from localharness.agent import subagent
    from localharness.agent.subagent import DelegationResult
    from localharness.orchestrator.task_flow.panel import load_critic
    from localharness.tools.builtin.agent_tool import DelegationArgError

    ran: list[str] = []

    async def config(task, **kw):
        ran.append(kw["agent_config"].name)
        return DelegationResult("done", raw="done")

    monkeypatch.setattr(subagent, "dispatch_config_subagent", config)
    runner = _runner(subagent, delegatees=delegatees)
    await runner.run_config_child(load_critic("security"), "t")
    assert ran == ["security"]
    with pytest.raises(DelegationArgError):
        await runner("security", "t")
    assert ran == ["security"]


async def test_deny_patterns_still_match_the_name_as_written_and_the_list_adds_none(tmp_path, monkeypatch):
    from localharness.config.models import PermissionConfig
    from localharness.core.types import ToolCall

    permissions = PermissionConfig(deny_patterns=["agent(web-researcher)"])

    def denied(name):
        return PermissionEvaluator().evaluate(ToolCall(name="agent", arguments={"agent_id": name, "task": "t"}), permissions).denied

    assert not denied("web_researcher") and denied("web-researcher")
    (tmp_path / "listed").mkdir()
    (tmp_path / "plain").mkdir()
    listed, _, _ = await _start(tmp_path / "listed", monkeypatch, {"delegates": ["a-b"]}, "a-b")
    plain, _, _ = await _start(tmp_path / "plain", monkeypatch, {}, "a-b")
    patterns = listed._config.permissions.deny_patterns
    assert patterns == plain._config.permissions.deny_patterns and patterns
    assert not any(p.startswith("agent(") for p in patterns)


def test_the_refusal_for_an_agent_nothing_answers_to_leaves_out_a_built_in_that_is_not_on_the_list():
    from localharness.agent.subagent import _not_wired_text

    def first(**kw):
        return _not_wired_text("zzzz", "zzzz", [], **kw).split("\n")[0]

    cards = ["a-b", "c-d"]
    assert first(available_agents=cards, delegatees=["a-b", "explore"]) == "no agent 'zzzz'. Agents: explore, a-b, c-d."
    open_line = "no agent 'zzzz'. Agents: explore, web-researcher, cruncher, search-verifier, a-b, c-d."
    assert first(available_agents=cards, delegatees=None) == first(available_agents=cards) == open_line
    assert first(available_agents=cards, delegatees=[]) == "no agent 'zzzz'. Agents: a-b, c-d."


async def test_a_root_whose_list_names_an_agent_with_no_file_is_told_only_the_listed_agents():
    from localharness.agent import subagent

    registry = AgentCardRegistry()
    registry.register_from_config(AgentConfig(name="a-b", role="r"))
    names = ["ghost-x", "a-b"]
    listed = _runner(subagent, load_agent=registry.load, available_agents=ListedAgents(registry, names), delegatees=names)
    with pytest.raises(ValueError) as err:
        await listed("ghost-x", "t")
    assert str(err.value).split("\n")[0] == "no agent 'ghost-x'. Agents: a-b."
    open_runner = _runner(subagent, load_agent=registry.load, available_agents=registry, delegatees=None)
    with pytest.raises(ValueError) as err:
        await open_runner("ghost-x", "t")
    assert str(err.value).split("\n")[0].startswith("no agent 'ghost-x'. Agents: explore, ")


def test_an_empty_roster_reads_none():
    from localharness.agent.subagent import _not_wired_text

    line = _not_wired_text("zzzz", "zzzz", [], available_agents=[], delegatees=["zzzz"]).split("\n")[0]
    assert line == "no agent 'zzzz'. Agents: none."


def test_the_close_names_come_from_one_function():
    import inspect

    from localharness.agent import subagent
    from localharness.agent.subagent import _not_wired_text, closest_agents

    assert closest_agents("web-reserch", ["explore", "web-researcher", "cruncher"])[0] == "web-researcher"
    assert closest_agents("zzzz", ["explore", "web-researcher"]) == []
    assert _not_wired_text("web-reserch", "web-reserch", []).split("\n")[0].startswith(
        "no agent 'web-reserch'. Agents: web-researcher, ")
    assert inspect.getsource(subagent).count("get_close_matches") == 1


SENTENCE = "Delegate over-window analysis to 'cruncher'."


class _Live:
    def __init__(self):
        self.names = ["explore"]

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


def _description(roster=None, **kw):
    from unittest.mock import AsyncMock

    return AgentTool(agent_runner=AsyncMock(), available_agents=roster, **kw).info().description


def test_the_cruncher_sentence_is_written_only_when_the_cruncher_is_an_available_agent():
    from unittest.mock import AsyncMock

    registry = AgentCardRegistry()
    registry.register_from_config(AgentConfig(name="a-b", role="r"))
    live = _Live()
    present = _description(["explore", "cruncher"])
    assert SENTENCE in present
    assert "bytes never enter your or its prompt. Delegate over-window analysis to 'cruncher'. For substantial work, add purpose/" in present
    assert SENTENCE in _description(ListedAgents(registry, ["cruncher"]))
    assert SENTENCE not in _description(live)
    live.names.append("cruncher")
    assert SENTENCE in _description(live)
    live.names.remove("cruncher")
    assert SENTENCE not in _description(live)
    for roster in (["explore"], ["search-verifier"], [], None, ListedAgents(registry, ["a-b"])):
        absent = _description(roster)
        assert SENTENCE not in absent
        assert "bytes never enter your or its prompt. For substantial work, add purpose/" in absent
    assert SENTENCE not in AgentTool(agent_runner=AsyncMock()).info().description


@pytest.mark.parametrize(
    "root,told",
    [({}, True), ({"delegates": ["a-b", "cruncher"]}, True), ({"delegates": ["a-b"]}, False)],
    ids=["no_list", "list_with_cruncher", "list_without"],
)
async def test_a_roots_list_decides_whether_the_agent_tool_tells_it_to_delegate_to_the_cruncher(
    tmp_path, monkeypatch, root, told
):
    loop, _, _ = await _start(tmp_path, monkeypatch, root, "a-b")
    description = loop._tools.schema_of("agent").description
    assert (SENTENCE in description) is told
    if not told:
        assert "Available agents: a-b. " in description


async def test_a_built_in_childs_agent_tool_is_not_told_to_delegate_to_the_cruncher(monkeypatch):
    from localharness.agent import subagent

    registry = AgentCardRegistry()
    names = ["web-researcher", "cruncher"]
    tools: list = []

    async def web(task, **kw):
        tools.append(kw["child_agent_tool"])
        return "[web research] ok"

    monkeypatch.setattr(subagent, "dispatch_web_subagent", web)
    runner = _runner(subagent, available_agents=ListedAgents(registry, names), delegatees=names)
    await runner("web-researcher", "t")
    assert SENTENCE not in tools[0].info().description
    assert SENTENCE in _description(ListedAgents(registry, names))


def _summary(printed):
    return next(line for line in printed if "startup)" in line)


async def test_a_listed_name_that_no_agent_answers_to_is_one_start_warning_with_the_nearest_name(tmp_path, monkeypatch):
    _, printed, _ = await _start(tmp_path, monkeypatch, {"delegates": ["web_reserch", "a-b", "explore"]}, "a-b")
    summary = _summary(printed)
    assert summary.count("delegates: no agent named 'web-reserch' (did you mean web-researcher?)") == 1
    assert summary.count("delegates: no agent named") == 1


def test_a_listed_built_in_a_card_and_an_mcp_agent_draw_no_warning():
    from localharness.cli.start_cmd import _delegates_warnings

    registry = AgentCardRegistry()
    registry.register_generated(AgentConfig(name="a-b", role="r"))
    registry.register_generated(server_agent("ctx", ["ctx__a"]))
    assert _delegates_warnings(["explore", "a-b", "mcp-ctx", "zzzz"], registry) == ["delegates: no agent named 'zzzz'"]
    assert len(_delegates_warnings(["mcp-late"], registry)) == 1
    registry.register_generated(server_agent("late", ["late__x"]))
    assert _delegates_warnings(["mcp-late"], registry) == []


def test_the_start_warning_names_no_agent_when_none_is_close_and_cuts_a_long_name():
    from localharness.cli.start_cmd import _delegates_warnings

    registry = AgentCardRegistry()
    registry.register_generated(AgentConfig(name="a-b", role="r"))
    assert _delegates_warnings(["zzzz"], registry) == ["delegates: no agent named 'zzzz'"]
    assert _delegates_warnings([""], registry) == ["delegates: no agent named ''"]
    (upper,) = _delegates_warnings(["A-B"], registry)
    assert upper.startswith("delegates: no agent named 'A-B'")
    (long,) = _delegates_warnings(["q" * 200], registry)
    assert repr("q" * 64) in long and "q" * 65 not in long
    for raw in ("x\x1b[2J", "a\nb", "a\rb\x00", "[red]x", " a-b"):
        (line,) = _delegates_warnings([raw], registry)
        assert line.startswith(f"delegates: no agent named {raw!r}")
        assert line.isprintable() and "\x1b" not in line


@pytest.mark.parametrize("root", [{}, {"delegates": []}])
async def test_no_warning_for_no_list_or_an_empty_list(tmp_path, monkeypatch, root):
    from localharness.cli.start_cmd import _delegates_warnings

    registry = AgentCardRegistry()
    assert _delegates_warnings(None, registry) == [] and _delegates_warnings([], registry) == []
    _, printed, _ = await _start(tmp_path, monkeypatch, root, "a-b")
    assert "delegates: no agent named" not in _summary(printed)


@pytest.mark.parametrize("raw", ["x\x1b[2J", "a\nb"])
async def test_a_control_character_in_a_listed_name_reaches_the_start_line_only_escaped_as_one_record(
    tmp_path, monkeypatch, raw
):
    _, printed, _ = await _start(tmp_path, monkeypatch, {"delegates": ["a-b", raw]}, "a-b")
    summary = _summary(printed)
    assert f"delegates: no agent named {raw!r}" in summary
    assert summary.count("delegates: no agent named") == 1 and "\x1b" not in summary
    assert len([line for line in printed if "startup)" in line]) == 1


async def test_a_second_start_in_one_process_adds_agent_to_deny_once_and_changes_no_other_agent(tmp_path, monkeypatch):
    first, _, _ = await _start(tmp_path, monkeypatch, {"delegates": []}, "a-b")
    second, _, _ = await _start(tmp_path, monkeypatch, {"delegates": []}, "a-b")
    assert first._config.tools.deny.count("agent") == 1 and second._config.tools.deny.count("agent") == 1
    loader = ConfigLoader(config_dir=tmp_path)
    assert loader.load_agent("a-b").tools.deny == [] and loader.load_agent("a-b").delegates is None
    assert "agent" not in loader.load_agent("solo").tools.deny
