"""A child runs in the parent's live window, read once at spawn."""
from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

import localharness.agent.subagent as subagent
from localharness.tools.registry import ToolRegistry


def _runner(window, **kw):
    return subagent.make_explore_agent_runner(
        llm=object(), bus=object(), base_registry=ToolRegistry(), permission_evaluator=object(),
        get_parent_session_id=lambda: "sid", window=window, max_subagent_depth=2, **kw,
    )


def _record(monkeypatch, name, seen):
    async def _fake(task, **kwargs):
        seen[name] = kwargs["context_manager"].max_context_tokens
        seen[name + ":tool"] = kwargs.get("child_agent_tool")
        return "ok"
    monkeypatch.setattr(subagent, name, _fake)


@pytest.mark.asyncio
async def test_children_spawn_at_the_refit_window(monkeypatch):
    root = types.SimpleNamespace(max_context_tokens=4_096)
    seen: dict = {}
    for n in ("dispatch_explore_subagent", "dispatch_web_subagent",
              "dispatch_search_verifier_subagent", "dispatch_cruncher_subagent"):
        _record(monkeypatch, n, seen)
    runner = _runner(lambda: root.max_context_tokens)
    root.max_context_tokens = 66_560

    await runner("explore", "t")
    await runner("cruncher", "t")
    await runner("web-researcher", "t")
    await seen["dispatch_web_subagent:tool"]._agent_runner("search-verifier", "t")

    assert seen["dispatch_explore_subagent"] == 66_560
    assert seen["dispatch_cruncher_subagent"] == 66_560
    assert seen["dispatch_web_subagent"] == 66_560
    assert seen["dispatch_search_verifier_subagent"] == 66_560


@pytest.mark.asyncio
async def test_a_refit_during_a_child_leaves_that_child(monkeypatch):
    root = types.SimpleNamespace(max_context_tokens=4_096)
    held: dict = {}

    async def _fake(task, **kwargs):
        ctx = kwargs["context_manager"]
        root.max_context_tokens = 66_560
        held["ctx"] = ctx
        return "ok"
    monkeypatch.setattr(subagent, "dispatch_explore_subagent", _fake)
    runner = _runner(lambda: root.max_context_tokens)

    await runner("explore", "t")

    assert held["ctx"].max_context_tokens == 4_096
    await runner("explore", "t")
    assert held["ctx"].max_context_tokens == 66_560


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [None, lambda: None])
async def test_no_window_leaves_the_child_default(monkeypatch, window):
    from localharness.agent.context import ContextManager
    seen: dict = {}
    _record(monkeypatch, "dispatch_explore_subagent", seen)
    await _runner(window)("explore", "t")
    assert seen["dispatch_explore_subagent"] == ContextManager().max_context_tokens


class _Counter:
    """The system prompt costs 4,370 tokens; the schemas (a JSON list) cost nothing."""

    def estimate_messages(self, messages):
        return 0 if messages[0]["content"].startswith("[") else 4_370


async def _agent_tool(window, bus, monkeypatch, ran):
    from localharness.agent.loop import AgentLoop
    from localharness.agent.permissions import PermissionEvaluator
    from localharness.tools.builtin import register_builtin_tools
    from localharness.tools.builtin.agent_tool import AgentTool

    async def _turn(self, task, *a, **k):
        ran.append(self._config.name)
        return "done"
    monkeypatch.setattr(AgentLoop, "run_turn", _turn)
    reg = ToolRegistry()
    await register_builtin_tools(reg)
    runner = subagent.make_explore_agent_runner(
        llm=object(), bus=bus, base_registry=reg, permission_evaluator=PermissionEvaluator(),
        get_parent_session_id=lambda: "sid", token_counter=_Counter(), window=window,
    )
    return AgentTool(agent_runner=runner)


@pytest.mark.asyncio
async def test_a_child_below_its_floor_is_not_delegated(bus, monkeypatch):
    ran: list = []
    tool = await _agent_tool(lambda: 4_096, bus, monkeypatch, ran)
    res = await tool.run(agent_id="web-researcher", task="t")
    assert not res.success
    assert res.error == ("agent web-researcher: will not run: needs an 8,448-token window; yours is 4,096. "
                         "Fix: use a larger window the launch planner's fit rules allow.")
    assert ran == []


@pytest.mark.asyncio
async def test_a_child_at_its_floor_runs(bus, monkeypatch):
    ran: list = []
    tool = await _agent_tool(lambda: 8_448, bus, monkeypatch, ran)
    res = await tool.run(agent_id="web-researcher", task="t")
    assert res.success
    assert "web-researcher" in ran


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_id", ["explore", "search-verifier"])
async def test_every_builtin_is_checked_before_its_first_turn(bus, monkeypatch, agent_id):
    ran: list = []
    res = await (await _agent_tool(lambda: 4_096, bus, monkeypatch, ran)).run(agent_id=agent_id, task="t")
    assert res.error == (f"agent {agent_id}: will not run: needs an 8,448-token window; yours is 4,096. "
                         "Fix: use a larger window the launch planner's fit rules allow.")
    assert ran == []


@pytest.mark.asyncio
async def test_the_cruncher_is_checked_before_its_first_leaf(bus, monkeypatch):
    ran: list = []
    res = await (await _agent_tool(lambda: 4_096, bus, monkeypatch, ran)).run(agent_id="cruncher", task="t")
    assert res.error == ("agent cruncher: will not run: needs an 8,448-token window; yours is 4,096. "
                         "Fix: use a larger window the launch planner's fit rules allow.")
    assert ran == []


@pytest.mark.asyncio
async def test_a_config_child_is_checked(bus, monkeypatch):
    from localharness.config.models import AgentConfig
    ran: list = []
    tool = await _agent_tool(lambda: 4_096, bus, monkeypatch, ran)
    tool._agent_runner = subagent.make_explore_agent_runner(
        llm=object(), bus=bus, base_registry=ToolRegistry(), permission_evaluator=object(),
        get_parent_session_id=lambda: "sid", token_counter=_Counter(), window=lambda: 4_096,
        load_agent=lambda n: AgentConfig(name=n, role="r"),
    )
    res = await tool.run(agent_id="scribe", task="t")
    assert res.error == ("agent scribe: will not run: needs an 8,448-token window; yours is 4,096. "
                         "Fix: use a larger window the launch planner's fit rules allow.")


def _big_plugin_agent():
    from localharness.config.models import AgentConfig
    from localharness.plugins.convert import convert_agent
    converted = convert_agent("big", "---\nname: big\ntools: Read, Grep\n---\n" + "word " * 24_000, {})
    cfg = AgentConfig.model_validate(converted.config)
    cfg._from_plugin = "demo"
    return cfg


@pytest.mark.asyncio
async def test_converted_agent_refused_at_delegation_in_the_reports_words(bus, monkeypatch):
    import re
    from localharness.agent.context import TokenCounter
    from localharness.tools.builtin import register_builtin_tools
    ran: list = []
    tool = await _agent_tool(lambda: 24_576, bus, monkeypatch, ran)
    reg = ToolRegistry()
    await register_builtin_tools(reg)
    cfg = _big_plugin_agent()
    tool._agent_runner = subagent.make_explore_agent_runner(
        llm=object(), bus=bus, base_registry=reg, permission_evaluator=object(),
        get_parent_session_id=lambda: "sid", token_counter=TokenCounter(offline=True), window=lambda: 24_576,
        load_agent=lambda n: cfg,
    )
    res = await tool.run(agent_id="big", task="t")
    pattern = (re.escape(subagent.UNFIT_AGENT).replace(r"\{name\}", "big")
               .replace(r"\{needed\}", r"an? [\d,]+-token window").replace(r"\{window:,\}", "24,576"))
    assert re.fullmatch(pattern, res.error or ""), res.error
    assert ran == []


class _SkillStub:
    def info(self):
        from localharness.tools.builtin.skill_tool import skill_schema
        return skill_schema()

    async def run(self, **kwargs):
        raise AssertionError


@pytest.mark.asyncio
async def test_offline_floor_never_prices_below_delegation():
    from localharness.agent.context import TokenCounter
    from localharness.config.models import AgentConfig
    from localharness.tools.builtin import register_builtin_tools
    base = ToolRegistry()
    await register_builtin_tools(base)
    await base.register(_SkillStub(), scope="global")
    counted = dict(counter=TokenCounter(offline=True), llm=None, max_response_tokens=None)

    def delegated(cfg, registry):
        child = ToolRegistry.from_allowed(subagent._config_child_allowed(cfg), base_registry=registry, agent_id=cfg.name)
        return subagent.role_floor(cfg, subagent._schemas(cfg, child), **counted)

    cfg = _big_plugin_agent()
    assert subagent.offline_floor(cfg) == delegated(cfg, base)

    plain = AgentConfig(name="plain", role="r")
    assert "git_read" in subagent._config_child_allowed(plain)
    assert subagent.offline_floor(plain) >= delegated(plain, base)


@pytest.mark.asyncio
async def test_an_unknown_window_runs_the_child(bus, monkeypatch):
    ran: list = []
    res = await (await _agent_tool(lambda: None, bus, monkeypatch, ran)).run(agent_id="explore", task="t")
    assert res.success and ran == ["explore"]


@pytest.mark.asyncio
async def test_builtin_role_floors_cover_the_three_roles():
    from localharness.tools.builtin import register_builtin_tools
    reg = ToolRegistry()
    await register_builtin_tools(reg)
    floors = subagent.builtin_role_floors(reg, _Counter(), object(), None)
    assert set(floors) == {"explore", "web-researcher", "search-verifier"}
    assert set(floors.values()) == {8_448}


SRC = Path(__file__).resolve().parents[2] / "src" / "localharness"


def _runner_calls(source):
    return [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
            and getattr(n.func, "id", getattr(n.func, "attr", None)) == "make_explore_agent_runner"]


def int_window_calls(source: str, name: str) -> list[str]:
    """Runner calls whose window is not a lambda or the Name `window`, or that pass `max_context_tokens`."""
    bad = []
    for call in _runner_calls(source):
        kws = {k.arg: k.value for k in call.keywords}
        w = kws.get("window")
        if "max_context_tokens" in kws or (w is not None and not (
                isinstance(w, ast.Lambda) or (isinstance(w, ast.Name) and w.id == "window"))):
            bad.append(f"{name}:{call.lineno}")
    return bad


def test_no_runner_call_under_src_passes_an_int_window():
    sources = {p.relative_to(SRC).as_posix(): p.read_text(encoding="utf-8") for p in SRC.rglob("*.py")}
    assert [b for n, s in sources.items() for b in int_window_calls(s, n)] == []
    sites = {n for n, s in sources.items() if _runner_calls(s)}
    assert {"cli/start_cmd.py", "bench/runner.py", "agent/subagent.py"} <= sites


@pytest.mark.parametrize("call", [
    "make_explore_agent_runner(window=4096)",
    "make_explore_agent_runner(window=cfg.context.max_context_tokens)",
    "sub.make_explore_agent_runner(max_context_tokens=4096)",
])
def test_an_int_window_call_is_reported(call):
    assert int_window_calls(call, "m.py") == ["m.py:1"]


@pytest.mark.parametrize("call", [
    "make_explore_agent_runner(window=lambda: 1)",
    "make_explore_agent_runner(window=window)",
    "make_explore_agent_runner()",
])
def test_a_live_window_call_is_not_reported(call):
    assert int_window_calls(call, "m.py") == []


async def _server_agent_tool(bus, monkeypatch, window, recorded=None, names=("ctx__a",)):
    from localharness.agent.loop import AgentLoop
    from localharness.agent.permissions import PermissionEvaluator
    from localharness.orchestrator.cards import AgentCardRegistry
    from localharness.tools.builtin.agent_tool import AgentTool
    from localharness.tools.mcp import MCPToolWrapper, server_agent

    async def _turn(self, task, *a, **k):
        if recorded is not None:
            recorded.extend(sorted({s.name for s in self._tools.global_schemas()}))
        return "done"
    monkeypatch.setattr(AgentLoop, "run_turn", _turn)
    reg = ToolRegistry()
    for n in names:
        await reg.register(MCPToolWrapper(n.split("__")[1], "d", {"type": "object", "properties": {}}, None, "ctx"), scope="mcp")
    reg.own("mcp-ctx", "mcp/ctx")
    cfg = server_agent("ctx", list(names))
    cards = AgentCardRegistry(loader=None)
    cards.register_generated(cfg)
    runner = subagent.make_explore_agent_runner(
        llm=object(), bus=bus, base_registry=reg, permission_evaluator=PermissionEvaluator(),
        get_parent_session_id=lambda: "sid", token_counter=_Counter(), window=window, load_agent=cards.load)
    return AgentTool(agent_runner=runner), cfg, reg


@pytest.mark.asyncio
async def test_server_agent_narrowed_by_the_model_runs(bus, monkeypatch):
    recorded: list = []
    tool, _, _ = await _server_agent_tool(bus, monkeypatch, lambda: 16_384, recorded, ("ctx__a", "ctx__b"))
    res = await tool.run(agent_id="mcp-ctx", task="t", tools=["ctx__a"])
    assert res.success, res.error
    assert recorded == ["ctx__a"]


@pytest.mark.asyncio
async def test_server_agent_refused_at_delegation_when_window_shrinks(bus, monkeypatch):
    tool, cfg, reg = await _server_agent_tool(bus, monkeypatch, lambda: 4_096)
    ctx = types.SimpleNamespace(max_context_tokens=16_384, max_response_tokens=None, _token_counter=_Counter())
    assert subagent.fit_window(cfg, reg, ctx, object()) is None
    res = await tool.run(agent_id="mcp-ctx", task="t")
    assert res.error == ("ctx: its agent needs an 8,448-token window and this session serves 4,096; "
                         "use a larger window the launch planner's fit rules allow.")
