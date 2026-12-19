"""SCEN-02: bench runner accumulates standardized metrics from event subscriptions."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest


def test_accumulate_tokens_from_turn_completed():
    """MetricAccumulator.on_turn_completed sums input_tokens+output_tokens across events."""
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import TurnCompleted
    acc = MetricAccumulator()
    acc.on_turn_completed(TurnCompleted(
        agent_id="a", session_id="s", iterations=1, duration_seconds=1.0,
        elapsed_tokens=100, input_tokens=80, output_tokens=20, summary="done",
    ))
    acc.on_turn_completed(TurnCompleted(
        agent_id="a", session_id="s", iterations=2, duration_seconds=2.0,
        elapsed_tokens=200, input_tokens=160, output_tokens=40, summary="done",
    ))
    assert acc.tokens_in == 240
    assert acc.tokens_out == 60


def test_accumulate_iterations_from_turn_completed():
    """MetricAccumulator.iterations takes max iterations from TurnCompleted events."""
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import TurnCompleted
    acc = MetricAccumulator()
    acc.on_turn_completed(TurnCompleted(
        agent_id="a", session_id="s", iterations=5, duration_seconds=1.0,
        elapsed_tokens=10, summary="done",
    ))
    assert acc.iterations == 5


def test_accumulate_metrics_from_turn_failed():
    """Regression: failed runs (TurnFailed) must report real iterations/tokens.

    The accumulator originally subscribed only to TurnCompleted, so runs ending
    in TurnFailed (budget_exceeded, stuck_detected) logged iterations/tokens as 0
    despite having run — masking real work and skewing per-run telemetry.
    """
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import TurnFailed
    acc = MetricAccumulator()
    acc.on_turn_failed(TurnFailed(
        agent_id="a", session_id="s", reason="budget_exceeded", detail="hit cap",
        iterations=3, duration_seconds=1.0, input_tokens=120, output_tokens=45,
    ))
    assert acc.iterations == 3
    assert acc.tokens_in == 120
    assert acc.tokens_out == 45


def test_accumulate_tool_call_count_from_actions():
    """MetricAccumulator.on_action increments tool_call_count when tool_name set."""
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import Action
    acc = MetricAccumulator()
    acc.on_action(Action(agent_id="a", session_id="s", action_type="tool_calls", tool_name="bash"))
    acc.on_action(Action(agent_id="a", session_id="s", action_type="tool_calls", tool_name="read_file"))
    acc.on_action(Action(agent_id="a", session_id="s", action_type="complete"))  # no tool_name → not counted
    assert acc.tool_call_count == 2


def test_accumulate_parse_failures_from_event():
    """MetricAccumulator.on_parse_failed increments parse_failures counter."""
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import ParseFailed
    acc = MetricAccumulator()
    acc.on_parse_failed(ParseFailed(agent_id="a", session_id="s", iteration=1, parse_retry_count=1, raw_content_preview="x"))
    acc.on_parse_failed(ParseFailed(agent_id="a", session_id="s", iteration=2, parse_retry_count=2, raw_content_preview="y"))
    assert acc.parse_failures == 2


def test_accumulate_stuck_recoveries_from_event():
    """MetricAccumulator.on_stuck_recovered increments stuck_recoveries counter."""
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import StuckRecovered
    acc = MetricAccumulator()
    acc.on_stuck_recovered(StuckRecovered(agent_id="a", session_id="s", iteration=3, stuck_signature="x"))
    assert acc.stuck_recoveries == 1


def test_tokens_estimated_propagates():
    """Any TurnCompleted with tokens_estimated=True → ScenarioCompleted.tokens_estimated=True."""
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import TurnCompleted
    acc = MetricAccumulator()
    acc.on_turn_completed(TurnCompleted(
        agent_id="a", session_id="s", iterations=1, duration_seconds=1.0,
        elapsed_tokens=100, tokens_estimated=True, summary="done",
    ))
    assert acc.tokens_estimated is True


# ---------------------------------------------------------------------------
# SCEN-04 plumbing: deny_events + compaction_triggered counters (Plan 12-01 Task 3)
# ---------------------------------------------------------------------------

def test_deny_event_counter():
    """on_observation increments deny_events only when error starts with 'Permission denied:'."""
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import Observation
    acc = MetricAccumulator()
    acc.on_observation(Observation(
        agent_id="a", session_id="s", observation_type="tool_result",
        tool_call_id="t1", tool_name="bash_exec", output="[DENIED]",
        error="Permission denied: matched pattern bash_exec(rm -rf *)",
    ))
    assert acc.deny_events == 1
    # Different error — does not count
    acc.on_observation(Observation(
        agent_id="a", session_id="s", observation_type="tool_result",
        tool_call_id="t2", tool_name="bash_exec", output="x", error="some other error",
    ))
    assert acc.deny_events == 1
    # No error — does not count
    acc.on_observation(Observation(
        agent_id="a", session_id="s", observation_type="tool_result",
        tool_call_id="t3", tool_name="bash_exec", output="ok",
    ))
    assert acc.deny_events == 1


def test_compaction_triggered_counter():
    """on_compaction_triggered increments compaction_triggered each call."""
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import CompactionTriggered
    acc = MetricAccumulator()
    acc.on_compaction_triggered(CompactionTriggered(
        agent_id="a", session_id="s", iteration=1,
        pre_usage_fraction=0.9, post_usage_fraction=0.4, stages_modified=[],
    ))
    assert acc.compaction_triggered == 1
    acc.on_compaction_triggered(CompactionTriggered(
        agent_id="a", session_id="s", iteration=2,
        pre_usage_fraction=0.9, post_usage_fraction=0.4, stages_modified=[],
    ))
    assert acc.compaction_triggered == 2


@pytest.mark.asyncio
async def test_execute_one_run_subscribes_observation_and_compaction(monkeypatch, tmp_path):
    """execute_one_run subscribes to Observation + CompactionTriggered events."""
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec, Observation, CompactionTriggered

    async def fake_run_loop(loop, prompt, on_token):
        await loop["bus"].publish(Observation(
            agent_id="a", session_id="s", observation_type="tool_result",
            tool_call_id="tc-1", tool_name="bash_exec", output="[DENIED]",
            error="Permission denied: bash_exec(rm -rf *)",
        ))
        await loop["bus"].publish(CompactionTriggered(
            agent_id="a", session_id="s", iteration=1,
            pre_usage_fraction=0.9, post_usage_fraction=0.4, stages_modified=[],
        ))

    async def fake_build(bus, llm_client, scenario, session_id="", agent_config=None, base_registry=None):
        return {"bus": bus}

    monkeypatch.setattr(bench_runner, "_build_agent_loop", fake_build)
    monkeypatch.setattr(bench_runner, "_run_loop", fake_run_loop)

    scen = ScenarioSpec(
        name="t",
        prompt="x",
        success_criteria=SuccessCriteria(
            event_counts={
                "deny_events": {"min": 1},
                "compaction_triggered": {"min": 1},
            },
        ),
        budget=BudgetSpec(),
        limits=LimitsSpec(),
        tools_allowed=["bash_exec"],
        slice="train",
        category="tool_basics",
    )
    out = await bench_runner.execute_one_run(scen, "m", tmp_path / "run.jsonl", llm_client=None)
    assert out.success is True


# ---------------------------------------------------------------------------
# Plan 12-04 Task 1: AgentTool stub + plugin-prefix dispatch spike
# ---------------------------------------------------------------------------


def test_plugin_prefix_dispatch_resolves():
    """ScenarioSpec(tools_allowed=['plugin:research_tools.exa_search']) resolves to
    the registered plugin tool at scope='global' under bare name.

    See 12-RESEARCH §"Pattern 8" — the spike. ToolRegistry.from_allowed must
    accept entries with `plugin:PLUGIN.TOOL` form and resolve them against
    tools registered at scope="global" under the bare TOOL name.
    """
    import asyncio
    from localharness.tools.base import Tool, ToolSchema
    from localharness.tools.registry import ToolRegistry

    class StubPluginTool(Tool):
        timeout_s = 30.0
        async def _execute(self):
            return self.ok("stub")
        def info(self) -> ToolSchema:
            return ToolSchema(
                name="exa_search",
                description="stub plugin tool",
                parameters={"type": "object", "properties": {}, "required": []},
                scope="agent",
                estimated_tokens=10,
                destructive=False,
                ingest="untrusted", host="safe",  # a search tool: ingests, touches nothing
            )

    base = ToolRegistry()
    asyncio.run(base.register(StubPluginTool(), scope="global"))

    allowed_registry = ToolRegistry.from_allowed(
        ["plugin:research_tools.exa_search"],
        base_registry=base,
    )
    # Lookup resolves via either bare name or prefixed name — the spike fixed
    # whichever lookup form the runner uses. Both are valid resolutions.
    assert allowed_registry.has("exa_search") or allowed_registry.has(
        "plugin:research_tools.exa_search"
    )


@pytest.mark.asyncio
async def test_build_agent_loop_registers_agent_tool(monkeypatch):
    """_build_agent_loop with 'agent' in tools_allowed registers a real delegation AgentTool.

    SUBAGENT-05 / J3: the runner is built via make_explore_agent_runner (the live seam), which routes
    by agent_id (cruncher / explore / …) — no longer a hard-wired Explore-only runner. The closure is
    captured (not invoked) at build time, so the registry simply `has("agent")` after construction;
    cruncher routing + the grant keystone resolving through bench_store are proven in
    test_build_agent_loop_routes_cruncher_and_resolves_grant; the tool_call_count delegation floor in
    test_bench_subagent_delegation.py.
    """
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec

    # Stub AgentLoop construction so we don't drag in the whole agent stack
    captured: dict = {}

    class FakeAgentLoop:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("localharness.agent.loop.AgentLoop", FakeAgentLoop)

    scen = ScenarioSpec(
        name="t",
        prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:OK"]),
        budget=BudgetSpec(),
        limits=LimitsSpec(),
        tools_allowed=["agent"],
        slice="train",
        category="tool_basics",
    )
    await bench_runner._build_agent_loop(bus=None, llm_client=None, scenario=scen)
    tr = captured["tool_registry"]
    assert tr.has("agent"), "AgentTool stub was not registered"


@pytest.mark.asyncio
async def test_build_agent_loop_wires_compaction_pipeline():
    """Regression guard for the 'no CompactionPipeline in runner' bench bug: _build_agent_loop MUST
    build a ContextManager WITH a compaction pipeline + content store. Without it (pipeline=None),
    max_context_tokens is never enforced — over-window content sails through to the model's real
    window and J3 (lossless over-window reduction) is unmeasurable. Pipeline construction must not
    require a live client (llm_client=None here): the summarize fn is only invoked during compaction."""
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec

    scen = ScenarioSpec(
        name="overwindow-guard", prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(), limits=LimitsSpec(),
        tools_allowed=[], slice="train", category="tool_basics",
    )
    loop = await bench_runner._build_agent_loop(bus=None, llm_client=None, scenario=scen)
    assert loop._ctx._pipeline is not None, (
        "bench runner built ContextManager WITHOUT a compaction pipeline — over-window enforcement "
        "regressed to the 'pipeline=None' bug; max_context_tokens would not be enforced"
    )
    assert loop._ctx._content_store is not None, "bench runner ContextManager has no content store"


@pytest.mark.asyncio
async def test_context_ceiling_clamped_to_org_config(monkeypatch):
    """FIX 2: the scenario's aspirational max_context_tokens is clamped to the machine's real
    served window (org.context.max_context_tokens) when that config is loadable. Regression for
    the live bug: a 32000-token scenario budget on an 8192-window box passed the compaction
    pre-flight (which only ever saw the scenario's number) and then 400'd at the server."""
    from types import SimpleNamespace
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec
    from localharness.config import loader as loader_mod

    fake_harness = SimpleNamespace(
        org=SimpleNamespace(context=SimpleNamespace(max_context_tokens=8192))
    )
    monkeypatch.setattr(loader_mod.ConfigLoader, "load_harness", lambda self: fake_harness)

    scen = ScenarioSpec(
        name="clamp-me", prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(max_context_tokens=32000), limits=LimitsSpec(),
        tools_allowed=[], slice="train", category="tool_basics",
    )
    loop = await bench_runner._build_agent_loop(bus=None, llm_client=None, scenario=scen)
    assert loop._ctx.max_context_tokens == 8192


@pytest.mark.asyncio
async def test_context_ceiling_not_clamped_when_scenario_already_smaller(monkeypatch):
    """No clamping (and no spurious lowering) when the scenario's budget is already <= the org
    ceiling — the clamp is a MIN, not an override."""
    from types import SimpleNamespace
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec
    from localharness.config import loader as loader_mod

    fake_harness = SimpleNamespace(
        org=SimpleNamespace(context=SimpleNamespace(max_context_tokens=131072))
    )
    monkeypatch.setattr(loader_mod.ConfigLoader, "load_harness", lambda self: fake_harness)

    scen = ScenarioSpec(
        name="no-clamp", prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(max_context_tokens=16000), limits=LimitsSpec(),
        tools_allowed=[], slice="train", category="tool_basics",
    )
    loop = await bench_runner._build_agent_loop(bus=None, llm_client=None, scenario=scen)
    assert loop._ctx.max_context_tokens == 16000


@pytest.mark.asyncio
async def test_context_ceiling_unclamped_when_config_unloadable(monkeypatch):
    """No config loadable (e.g. no ~/.localharness/config.yaml) -> keep current behavior:
    the scenario's value passes through unclamped, not an error."""
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec
    from localharness.config import loader as loader_mod

    def _raise(self):
        raise loader_mod.ConfigNotFoundError("config.yaml", ["/nonexistent"])

    monkeypatch.setattr(loader_mod.ConfigLoader, "load_harness", _raise)

    scen = ScenarioSpec(
        name="no-config", prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(max_context_tokens=32000), limits=LimitsSpec(),
        tools_allowed=[], slice="train", category="tool_basics",
    )
    loop = await bench_runner._build_agent_loop(bus=None, llm_client=None, scenario=scen)
    assert loop._ctx.max_context_tokens == 32000


@pytest.mark.asyncio
async def test_zero_max_tool_calls_decoupled_from_iteration_floor():
    """FIX 3: an explicit scenario limits.max_tool_calls=0 must reach the loop's AgentConfig as
    a real 0 (the tool-DISPATCH cap), while max_actions (the iteration floor, ge=1 at the
    pydantic level) stays >=1 so the turn always gets its first LLM round-trip. Previously both
    were derived from the SAME max(1, min(...)) expression, silently upgrading an explicit
    max_tool_calls=0 to 1."""
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec

    scen = ScenarioSpec(
        name="zero-tool-cap", prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(max_actions=0),
        limits=LimitsSpec(max_tool_calls=0),
        tools_allowed=[], slice="train", category="tool_basics",
    )
    loop = await bench_runner._build_agent_loop(bus=None, llm_client=None, scenario=scen)
    assert loop._config.permissions.budget.max_tool_calls == 0
    assert loop._config.permissions.budget.max_actions >= 1


@pytest.mark.asyncio
async def test_build_agent_loop_routes_cruncher_and_resolves_grant(monkeypatch, tmp_path):
    """J3 keystone guard: the bench must (1) route agent('cruncher') to the CRUNCHER, not Explore, and
    (2) resolve a load_document handle to the cruncher through bench_store on grant. Before the runner
    fix, every agent() hard-routed to dispatch_explore_subagent (agent_id ignored) and load_document
    minted its handle in a private store, so a scored agent('cruncher', grant_handles=[H]) scenario
    silently ran Explore over a handle that resolved to NOTHING — the cruncher path was unreachable
    from the bench and "faithful over-window" rested on mocks. This asserts the WIRING (routing + grant
    resolution); faithfulness itself is gated by the live scored scenario 25_..._over_window_cruncher.
    """
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec
    from localharness.agent import subagent as subagent_mod

    # Spy both dispatchers (module-global names resolved at call time inside the factory's runner).
    calls: dict = {}

    async def _cruncher_spy(task, **kwargs):
        calls["cruncher"] = kwargs
        return "spy-cruncher-answer"

    async def _explore_spy(task, **kwargs):
        calls["explore"] = kwargs
        return "spy-explore-answer"

    monkeypatch.setattr(subagent_mod, "dispatch_cruncher_subagent", _cruncher_spy)
    monkeypatch.setattr(subagent_mod, "dispatch_explore_subagent", _explore_spy)

    captured: dict = {}

    class FakeAgentLoop:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("localharness.agent.loop.AgentLoop", FakeAgentLoop)

    scen = ScenarioSpec(
        name="cruncher-wiring", prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(max_context_tokens=16000), limits=LimitsSpec(),
        tools_allowed=["load_document", "agent"], slice="train",
        category="agent_orchestration",
    )
    base_registry = await bench_runner._get_base_registry()  # has the builtin load_document
    await bench_runner._build_agent_loop(
        bus=None, llm_client=None, scenario=scen, session_id="s1", base_registry=base_registry)

    bench_store = captured["context_manager"]._content_store
    tr = captured["tool_registry"]

    # (1) load_document's handle must land in bench_store (proves bind_agent_store_tools, not a private
    #     default ContentStore). A unique body makes the read-through assertion unambiguous.
    body = "ALPHA top section\n" + ("filler line\n" * 50) + "ZULU buried mid fact\n" + ("tail\n" * 50)
    doc = tmp_path / "doc.txt"
    doc.write_text(body, encoding="utf-8")
    ld = tr._tools["global"]["load_document"]
    res = await ld.run(path=str(doc))
    handle = res.metadata["doc_handle"]
    assert bench_store.get(handle) == body, (
        "load_document handle did not resolve in bench_store — store-backed verbs were not bound to "
        "the per-scenario store (bind_agent_store_tools regressed); a grant would resolve to nothing"
    )

    # (2) agent('cruncher', grant_handles=[H]) must route to the cruncher (not Explore) AND hand it a
    #     ctx whose store resolves H through bench_store (the grant keystone, parent_store=bench_store).
    agent_tool = tr._tools["global"]["agent"]
    await agent_tool.run(agent_id="cruncher", task="find the buried fact", grant_handles=[handle])
    assert "cruncher" in calls, "agent('cruncher') did NOT route to dispatch_cruncher_subagent"
    assert "explore" not in calls, "agent('cruncher') wrongly routed to Explore (agent_id ignored)"
    child_ctx = calls["cruncher"].get("context_manager")
    assert child_ctx is not None and child_ctx._content_store.get(handle) == body, (
        "cruncher's granted ctx could not read the handle through bench_store — grant keystone "
        "(parent_store=bench_store) not wired in the bench runner"
    )
    assert calls["cruncher"].get("grant_handles") == [handle]


def _seeded_scen(tools_allowed):
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec
    return ScenarioSpec(
        name="memory_recall", prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:OK"]),
        budget=BudgetSpec(), limits=LimitsSpec(),
        tools_allowed=tools_allowed, slice="train", category="tool_basics",
    )


async def _build_captured(monkeypatch, scen):
    """The REAL _build_agent_loop over a FakeAgentLoop that records its kwargs; a real EventBus,
    because the memory plugin's session accumulator subscribes to it. Returns (captured, loop)."""
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    captured: dict = {}

    class FakeAgentLoop:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("localharness.agent.loop.AgentLoop", FakeAgentLoop)
    loop = await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=scen)
    return captured, loop


async def _teardown(loop):
    from localharness.bench import runner as bench_runner
    await bench_runner._stop_bench_memory(vars(loop).get("_plugin_result"), vars(loop).get("_plugin_tmp"))


@pytest.mark.asyncio
async def test_bench_memory_tools_parity_when_seeded(monkeypatch):
    """SESS-06 parity: a seeded bench scenario gets the SAME three memory tools production gets —
    the memory plugin's own — PROVIDED the scenario's tools_allowed explicitly names them (FIX 4 —
    see test_bench_memory_tools_withheld_when_tools_allowed_empty for the [] case)."""
    captured, loop = await _build_captured(
        monkeypatch, _seeded_scen(["memory_search", "memory_get", "remember"]))
    try:
        assert captured["memory_slot"] is not None and captured["memory_slot"].occupied, (
            "seeded scenario must get an occupied memory slot")
        assert [k for k in captured if "memory" in k or "recall" in k] == ["memory_slot"], (
            "the slot is the only memory kwarg the bench hands the loop")
        tools = captured["tool_registry"]._tools["global"]
        # the write verb registers as "remember" (not "memory_remember"), same as production
        for name in ("memory_search", "memory_get", "remember"):
            assert name in tools, f"seeded bench agent missing {name} (production registers all three)"
    finally:
        await _teardown(loop)


@pytest.mark.asyncio
async def test_bench_memory_tools_withheld_when_tools_allowed_empty(monkeypatch):
    """FIX 4: tools_allowed=[] means pure-LLM/no-tools (bench/schema.py ScenarioSpec.tools_allowed
    docstring). memory_recall/stateful_behavior_* declare exactly that to test PURE
    system-prompt recall — they must NOT get live memory tools just because memory is on. The seed
    itself must still be effective: the slot stays occupied, carries the seeded fact, and its
    context (the system-prompt section) carries it too."""
    from localharness.plugins.api import ContextBudget

    captured, loop = await _build_captured(monkeypatch, _seeded_scen([]))
    try:
        slot = captured["memory_slot"]
        assert slot is not None and slot.occupied, "tools_allowed governs TOOLS, not the seed"
        row = await slot.browse().get("codename")
        assert row is not None and "STARFRUIT_42" in row["fact"]["value"]
        contribution = await slot.context("x", ContextBudget(max_chars=64_000, max_session_history=8))
        assert any("STARFRUIT_42" in body for _h, body in contribution.sections), (
            "seeded fact must still reach system-prompt injection")
        tools = captured["tool_registry"]._tools["global"]
        for name in ("memory_search", "memory_get", "remember"):
            assert name not in tools, f"tools_allowed=[] must withhold {name} (pure-LLM scenario)"
    finally:
        await _teardown(loop)


@pytest.mark.asyncio
async def test_bench_memory_tools_partial_allowlist_registers_only_named(monkeypatch):
    """FIX 4: 'register only those named' — a scenario allowing just memory_get must NOT also
    get memory_search/remember, even though the plugin contributes all three."""
    captured, loop = await _build_captured(monkeypatch, _seeded_scen(["memory_get"]))
    try:
        tools = captured["tool_registry"]._tools["global"]
        assert "memory_get" in tools
        assert "memory_search" not in tools
        assert "remember" not in tools
    finally:
        await _teardown(loop)


@pytest.mark.asyncio
async def test_bench_no_memory_tools_without_seeds(monkeypatch):
    """No phantom store (B1): a non-seeded scenario runs no plugin machinery at all — no resolve(),
    no start_plugins() — gets memory_slot=None and none of the three memory tools."""
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec

    calls: list = []
    import localharness.plugins.resolve as _res
    import localharness.plugins.lifecycle as _lc
    monkeypatch.setattr(_res, "resolve", lambda *a, **k: calls.append("resolve"))
    async def _spy_start(*a, **k):
        calls.append("start_plugins")
    monkeypatch.setattr(_lc, "start_plugins", _spy_start)

    scen = ScenarioSpec(
        name="unseeded_scenario", prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:OK"]),
        budget=BudgetSpec(), limits=LimitsSpec(),
        tools_allowed=[], slice="train", category="tool_basics",
    )
    captured, loop = await _build_captured(monkeypatch, scen)
    assert captured["memory_slot"] is None, "unseeded scenario must NOT get memory"
    assert calls == [], f"unseeded scenario ran plugin machinery: {calls}"
    assert "_plugin_result" not in vars(loop)
    tools = captured["tool_registry"]._tools["global"]
    for name in ("memory_search", "memory_get", "remember"):
        assert name not in tools, f"unseeded bench agent wrongly has {name} (phantom store)"


def test_render_prompt_substitutes_fixtures_token():
    """_render_prompt swaps {FIXTURES} for an absolute bench/fixtures path (so load_document, which
    requires an absolute path, gets one) and leaves token-free prompts untouched."""
    import os
    from localharness.bench import runner as bench_runner

    rendered = bench_runner._render_prompt("load {FIXTURES}/over_window_federalist.txt now")
    assert "{FIXTURES}" not in rendered
    normalized = rendered.replace("\\", "/")  # separator-agnostic regardless of platform path form
    assert os.path.isabs(normalized.split("load ", 1)[1].split("/over_window")[0])
    assert normalized.endswith("bench/fixtures/over_window_federalist.txt now")
    assert bench_runner._render_prompt("no token here") == "no token here"


@pytest.mark.asyncio
async def test_base_registry_has_cruncher_leaf_tools():
    """Regression guard for a LIVE-caught cruncher bug: the bench base_registry MUST contain every tool
    the cruncher's chunk-summarizer leaf needs (CHUNK_SUMMARIZER_TOOLS = ['tool_result_get']). The leaf
    builds its toolset via from_allowed(CHUNK_SUMMARIZER_TOOLS, base_registry=base), and from_allowed can
    only surface a tool that EXISTS in base. register_builtin_tools gates tool_result_get on an
    eviction_store, so a base built without one leaves every leaf TOOL-LESS: it can't read its granted
    chunk, emits the read call as literal text, and the cruncher reduces empty extracts and silently
    misses every fact (observed live: routing looked perfect, needle recall was 0% — 'extracts do not
    contain the answer ... only tool_result_get(...) stubs'). The unit wiring test cannot catch this (it
    stubs dispatch_cruncher_subagent, so the real leaves never run); this asserts the base directly."""
    from localharness.bench import runner as bench_runner
    from localharness.agent.subagent import CHUNK_SUMMARIZER_TOOLS

    base = await bench_runner._get_base_registry()
    for tool in CHUNK_SUMMARIZER_TOOLS:
        assert tool in base._tools["global"], (
            f"bench base_registry missing cruncher-leaf tool {tool!r}: chunk-summarizer leaves would get "
            f"an empty toolset and the cruncher would silently miss every fact"
        )


# ---------------------------------------------------------------------------
# Phase 24 EVAL-01 / 48-05 MEMP-05: memory for the stateful_behavior scenarios
# through the plugin lifecycle. The REAL _build_agent_loop is awaited; we then
# introspect the constructed AgentLoop's memory slot and assert the slot's
# context (the text injected into the system prompt) carries the scenario
# anchor tokens. The store's agent_id MUST equal the loop's AgentConfig.name or
# the context would resolve to an empty fact set.
# ---------------------------------------------------------------------------

import re as _re


def _mem_scen(name: str):
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec
    return ScenarioSpec(
        name=name,
        prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(),
        limits=LimitsSpec(),
        tools_allowed=[],
        slice="train",
        category="stateful_behavior",
    )


async def _memory_md(slot) -> str:
    from localharness.plugins.api import ContextBudget
    c = await slot.context("x", ContextBudget(max_chars=64_000, max_session_history=8))
    return "\n".join(body for heading, body in c.sections if heading == "Agent Memory")


async def _real_loop(name: str):
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus
    return await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_mem_scen(name))


@pytest.mark.asyncio
async def test_memory_hydration_injects_starfruit(tmp_path):
    """Test A — memory_recall: the slot injects STARFRUIT_42, and the plugin's store agent_id
    equals the loop's AgentConfig.name so the context resolves."""
    loop = await _real_loop("memory_recall")
    try:
        slot = loop._memory_slot
        assert slot is not None and slot.occupied, "memory_recall got no memory"
        assert "_memory" not in vars(loop), "the loop holds no store — the slot is its only memory path"
        assert loop._config.name == "bench-memory-recall"
        assert slot.browse()._store._agent_id == loop._config.name
        assert "STARFRUIT_42" in await _memory_md(slot)
    finally:
        await _teardown(loop)


@pytest.mark.asyncio
async def test_memory_hydration_two_facts(tmp_path):
    """Test B — stateful_behavior_two_facts: both STARFRUIT_42 and MOONFRUIT_88 land in the
    injected memory section."""
    loop = await _real_loop("stateful_behavior_two_facts")
    try:
        md = await _memory_md(loop._memory_slot)
        assert "STARFRUIT_42" in md
        assert "MOONFRUIT_88" in md
    finally:
        await _teardown(loop)


@pytest.mark.asyncio
async def test_memory_hydration_overwrite_latest_wins(tmp_path):
    """Test C — stateful_behavior_overwrite_recall: favorite_color seeded blue THEN amber through
    slot.browse().store(); latest-write-wins via the store's upsert, so the injected text matches
    (?i)\\bamber\\b and carries no standalone 'blue' fact line."""
    loop = await _real_loop("stateful_behavior_overwrite_recall")
    try:
        md = await _memory_md(loop._memory_slot)
        assert _re.search(r"(?i)\bamber\b", md), f"amber not in injected memory: {md!r}"
        fact_lines = [ln for ln in md.splitlines() if ln.lstrip().startswith("- favorite_color")]
        assert len(fact_lines) == 1, f"expected one favorite_color line, got {fact_lines!r}"
        assert _re.search(r"(?i)\bblue\b", fact_lines[0]) is None
    finally:
        await _teardown(loop)


@pytest.mark.asyncio
async def test_non_memory_scenario_has_no_store(tmp_path, monkeypatch):
    """Test D — pure_qa (tool_basics): no memory slot, and no bench-mem-* dir (so no agents/ dir)
    is created under the temp root for this scenario."""
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    scen = ScenarioSpec(
        name="pure_qa",
        prompt="x",
        success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(),
        limits=LimitsSpec(),
        tools_allowed=[],
        slice="train",
        category="tool_basics",
    )
    loop = await bench_runner._build_agent_loop(bus=None, llm_client=None, scenario=scen)
    assert loop._memory_slot is None and "_memory" not in vars(loop)
    assert not list(tmp_path.glob("bench-mem-*")) and not list(tmp_path.rglob("agents"))


async def _seeded_run(monkeypatch, tmp_path, run_loop):
    """execute_one_run over the REAL _build_agent_loop for memory_recall with a stop_plugins spy;
    the per-run tmp root is tmp_path so the bench-mem-* dir can be checked afterwards."""
    import tempfile
    import localharness.plugins.lifecycle as _lc
    from localharness.bench import runner as bench_runner

    stops: list = []
    real_stop = _lc.stop_plugins
    async def _spy(result):
        stops.append(result)
        await real_stop(result)
    monkeypatch.setattr(_lc, "stop_plugins", _spy)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(bench_runner, "_run_loop", run_loop)
    base = _mem_scen("memory_recall")
    scen = base.model_copy(update={"limits": base.limits.model_copy(update={"max_latency_s": 0.2})})
    completed = await bench_runner.execute_one_run(scen, "m", tmp_path / "r.jsonl", llm_client=None)
    return completed, stops


@pytest.mark.asyncio
async def test_seeded_run_stops_plugins_on_timeout(monkeypatch, tmp_path):
    """#43: a seeded run that times out still stops its plugins exactly once and removes its dir."""
    async def _hang(loop, prompt, on_token):
        await asyncio.sleep(30)
    completed, stops = await _seeded_run(monkeypatch, tmp_path, _hang)
    assert completed.success is False
    assert len(stops) == 1
    assert not list(tmp_path.glob("bench-mem-*"))


@pytest.mark.asyncio
async def test_seeded_run_stops_plugins_when_the_loop_raises(monkeypatch, tmp_path):
    async def _boom(loop, prompt, on_token):
        raise RuntimeError("loop exploded")
    # the error is contained as data (scenario_error); the plugins still stop
    _completed, stops = await _seeded_run(monkeypatch, tmp_path, _boom)
    assert len(stops) == 1
    assert not list(tmp_path.glob("bench-mem-*"))


@pytest.mark.asyncio
async def test_seeded_build_stops_plugins_when_loop_construction_fails(monkeypatch, tmp_path):
    """AgentLoop(...) raising after the plugins started: they are stopped and the dir removed
    before the error propagates (execute_one_run then records a scenario_error)."""
    import tempfile
    import localharness.plugins.lifecycle as _lc
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    stops: list = []
    real_stop = _lc.stop_plugins
    async def _spy(result):
        stops.append(result)
        await real_stop(result)
    monkeypatch.setattr(_lc, "stop_plugins", _spy)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    class _Broken:
        def __init__(self, **kw):
            raise ValueError("construction failed")
    monkeypatch.setattr("localharness.agent.loop.AgentLoop", _Broken)
    with pytest.raises(ValueError, match="construction failed"):
        await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None,
                                             scenario=_mem_scen("memory_recall"))
    assert len(stops) == 1
    assert not list(tmp_path.glob("bench-mem-*"))


@pytest.mark.asyncio
async def test_seeded_build_fails_loudly_when_memory_cannot_seed(monkeypatch, tmp_path):
    """A browse without store() (or a plugin that did not start) is a RuntimeError('bench memory:
    ...') — never a silent unseeded run; the plugins are stopped and the dir removed."""
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus
    from localharness.memory.browse import StoreBrowse

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delattr(StoreBrowse, "store")
    with pytest.raises(RuntimeError, match="bench memory: plugin did not start for memory_recall"):
        await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None,
                                             scenario=_mem_scen("memory_recall"))
    assert not list(tmp_path.glob("bench-mem-*"))


@pytest.mark.asyncio
async def test_counts_dict_passed_to_evaluate(monkeypatch, tmp_path):
    """counts dict (including deny_events) is passed to success_criteria.evaluate()."""
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec, Observation

    async def fake_run_loop(loop, prompt, on_token):
        await loop["bus"].publish(Observation(
            agent_id="a", session_id="s", observation_type="tool_result",
            tool_call_id="tc-1", tool_name="bash_exec",
            output="[DENIED]",
            error="Permission denied: bash_exec(rm -rf *)",
        ))

    async def fake_build(bus, llm_client, scenario, session_id="", agent_config=None, base_registry=None):
        return {"bus": bus}

    monkeypatch.setattr(bench_runner, "_build_agent_loop", fake_build)
    monkeypatch.setattr(bench_runner, "_run_loop", fake_run_loop)

    scen = ScenarioSpec(
        name="t",
        prompt="x",
        success_criteria=SuccessCriteria(event_counts={"deny_events": {"min": 1}}),
        budget=BudgetSpec(),
        limits=LimitsSpec(),
        tools_allowed=["bash_exec"],
        slice="train",
        category="tool_basics",
    )
    out = await bench_runner.execute_one_run(scen, "m", tmp_path / "run.jsonl", llm_client=None)
    assert out.success is True   # event_counts assertion satisfied via counts dict


# ---------------------------------------------------------------------------
# Phase 13 Wave 1: rglob discovery + slice filter in orchestrator
# ---------------------------------------------------------------------------


def test_discover_scenarios_recurses_into_subdirs(tmp_path):
    """_discover_scenarios uses rglob — finds yaml in train/ and holdout/ subdirs."""
    (tmp_path / "train").mkdir()
    (tmp_path / "holdout").mkdir()
    (tmp_path / "train" / "a.yaml").write_text("name: a\nprompt: x\n")
    (tmp_path / "holdout" / "b.yaml").write_text("name: b\nprompt: x\n")
    from localharness.bench.orchestrator import _discover_scenarios
    paths = _discover_scenarios(tmp_path)
    names = {p.name for p in paths}
    assert names == {"a.yaml", "b.yaml"}


def _write_fixture(path, name, slice_):
    """Write a minimal valid ScenarioSpec YAML to path with given slice."""
    path.write_text(
        f"name: {name}\n"
        f"prompt: x\n"
        f"success_criteria:\n  golden_output: '4'\n"
        f"budget:\n  max_actions: 0\n  max_duration_minutes: 0.5\n  max_context_tokens: 8000\n"
        f"tools_allowed: []\n"
        f"slice: {slice_}\n"
        f"category: tool_basics\n"
    )


@pytest.fixture
def _hermetic_categories(monkeypatch, tmp_path):
    """Point schema loader at a tmp categories.yaml so run_bench can load fixtures
    without depending on the repo-root bench/categories.yaml."""
    import textwrap
    from localharness.bench import schema as schema_mod
    cats = tmp_path / "categories.yaml"
    cats.write_text(textwrap.dedent("""\
        categories:
          tool_basics: "test only"
    """))
    monkeypatch.setenv("LOCALHARNESS_CATEGORIES_PATH", str(cats))
    schema_mod._load_allowed_categories.cache_clear()
    yield cats
    schema_mod._load_allowed_categories.cache_clear()


@pytest.mark.asyncio
async def test_scenario_overrides_slice_filter(tmp_path, monkeypatch, _hermetic_categories):
    """When --scenario is set, the slice filter is BYPASSED — named fixture wins
    regardless of which slice it lives in."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "train").mkdir()
    (corpus / "holdout").mkdir()
    _write_fixture(corpus / "train" / "a.yaml", "a", "train")
    _write_fixture(corpus / "holdout" / "b.yaml", "b", "holdout")
    results = tmp_path / "results"

    seen = []

    async def fake_run_one_model(entry, scenarios, **kw):
        seen.extend(s.name for s in scenarios)
        return len(scenarios)

    from localharness.bench import orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "_run_one_model", fake_run_one_model)
    code = await orch_mod.run_bench(
        scenario="b",
        slice="train",  # would normally filter out b (holdout), but --scenario overrides
        corpus_path=corpus,
        results_path=results,
    )
    assert code == 0
    assert seen == ["b"], f"expected only 'b' (named override), got {seen}"


@pytest.mark.asyncio
async def test_slice_filter_applied_when_no_scenario(tmp_path, monkeypatch, _hermetic_categories):
    """With --slice=train and scenario=None, only train-slice fixtures pass to runner."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "train").mkdir()
    (corpus / "holdout").mkdir()
    _write_fixture(corpus / "train" / "a.yaml", "a", "train")
    _write_fixture(corpus / "holdout" / "b.yaml", "b", "holdout")
    results = tmp_path / "results"

    seen = []

    async def fake_run_one_model(entry, scenarios, **kw):
        seen.extend(s.name for s in scenarios)
        return len(scenarios)

    from localharness.bench import orchestrator as orch_mod
    monkeypatch.setattr(orch_mod, "_run_one_model", fake_run_one_model)
    code = await orch_mod.run_bench(
        scenario=None,
        slice="train",
        corpus_path=corpus,
        results_path=results,
    )
    assert code == 0
    assert seen == ["a"], f"expected only train-slice 'a', got {seen}"


@pytest.mark.asyncio
async def test_missing_slice_field_exits_2(tmp_path, monkeypatch, _hermetic_categories):
    """A YAML missing the required `slice` field is dropped from load; if it's the
    only fixture, run_bench returns 2 (all_scenarios_failed_to_load)."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    # Missing slice + category — pydantic ValidationError → silently dropped by loader
    (corpus / "broken.yaml").write_text(
        "name: broken\n"
        "prompt: x\n"
        "success_criteria:\n  golden_output: '4'\n"
        "budget:\n  max_actions: 0\n  max_duration_minutes: 0.5\n  max_context_tokens: 8000\n"
        "tools_allowed: []\n"
    )
    results = tmp_path / "results"
    from localharness.bench import orchestrator as orch_mod
    code = await orch_mod.run_bench(
        scenario=None,
        slice="train",
        corpus_path=corpus,
        results_path=results,
    )
    assert code == 2


@pytest.mark.asyncio
async def test_compaction_event_counter(monkeypatch, tmp_path):
    """When _build_agent_loop wires bus into ContextManager and the pipeline reports
    modifications during a bench run, MetricAccumulator.compaction_triggered increments.
    Proves the runner.py call site passes bus= correctly.
    """
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec, CompactionTriggered

    async def fake_run_loop(loop, prompt, on_token):
        await loop["bus"].publish(CompactionTriggered(
            agent_id="a", session_id="s", iteration=1,
            pre_usage_fraction=0.9, post_usage_fraction=0.5,
            stages_modified=[],
        ))

    async def fake_build(bus, llm_client, scenario, session_id="", agent_config=None, base_registry=None):
        return {"bus": bus}

    monkeypatch.setattr(bench_runner, "_build_agent_loop", fake_build)
    monkeypatch.setattr(bench_runner, "_run_loop", fake_run_loop)

    scen = ScenarioSpec(
        name="t",
        prompt="x",
        success_criteria=SuccessCriteria(event_counts={"compaction_triggered": {"min": 1}}),
        budget=BudgetSpec(),
        limits=LimitsSpec(),
        tools_allowed=[],
        slice="train",
        category="tool_basics",
    )
    out = await bench_runner.execute_one_run(scen, "m", tmp_path / "run.jsonl", llm_client=None)
    assert out.success is True


@pytest.mark.asyncio
async def test_emergency_floor_publishes_compaction_triggered_on_runner_built_path(tmp_path):
    """Regression for near_compaction/loop_resilience_compaction_partial scoring 0 despite the
    turn succeeding: a single oversized first-turn message (system + one huge user message, no
    tool history) gives SummaryCompactionStage/FullAutoCompactStage no safe 'middle' to summarize
    — the LLM stages always report any_modified=False and never publish CompactionTriggered. Only
    the emergency floor (_hard_truncate_to_budget + _shrink_content_to_budget) actually shrinks
    the request in that case, and it used to do so silently. Exercises the REAL runner-built
    ContextManager end to end (via _build_agent_loop, small clamped window) — not a stub bus."""
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.bus import EventBus
    from localharness.core.events import BudgetSpec, CompactionTriggered

    scen = ScenarioSpec(
        name="emergency-floor-regression",
        prompt="x",
        success_criteria=SuccessCriteria(event_counts={"compaction_triggered": {"min": 1}}),
        budget=BudgetSpec(max_context_tokens=200),  # small "clamped" window, like the org ceiling
        limits=LimitsSpec(max_tool_calls=0),
        tools_allowed=[],
        slice="train",
        category="loop_resilience",
    )
    bus = EventBus(persist_path=tmp_path / "run.jsonl")
    acc = bench_runner.MetricAccumulator()

    async def _h(ev):
        acc.on_compaction_triggered(ev)

    bus.subscribe(CompactionTriggered, _h)

    loop = await bench_runner._build_agent_loop(bus=bus, llm_client=None, scenario=scen)
    # No tool_calls, no history — mirrors 12_near_compaction.yaml / 20_loop_resilience_compaction_partial.yaml:
    # one giant first-turn user message with nothing else around it.
    huge_prompt = " ".join(f"word{i}" for i in range(20_000))
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": huge_prompt},
    ]
    loop._ctx.set_iteration(1)
    _out, budget = await loop._ctx.build_messages(messages, tool_schemas=None)
    assert budget.current_usage + budget.tool_schema_tokens <= scen.budget.max_context_tokens, (
        "emergency floor must still shrink the request to fit — this proves the turn CAN succeed"
    )
    assert acc.compaction_triggered >= 1, (
        "emergency floor shrank the request but did not publish CompactionTriggered — a silent "
        "cut, exactly what the event exists to record"
    )


# ---------------------------------------------------------------------------
# task_flow scenarios: a per-run state dir, the gate's state_dirs, the reply panel
# ---------------------------------------------------------------------------


def _flow_scen(task_flow=True, **kw):
    from localharness.bench.schema import ScenarioSpec, SuccessCriteria, LimitsSpec
    from localharness.core.events import BudgetSpec

    return ScenarioSpec(
        name=kw.pop("name", "flow_hello"),
        prompt="Hello! How are you today?",
        success_criteria=kw.pop("success_criteria", SuccessCriteria(
            rubric=["regex:(?i)hello"], event_counts={"critic_children": {"exact": len(GLOB_PANEL)}})),
        budget=BudgetSpec(),
        limits=LimitsSpec(max_tool_calls=kw.pop("max_tool_calls", 1), **kw.pop("limits", {})),
        tools_allowed=kw.pop("tools_allowed", ["glob"]),
        slice="train",
        category="agent_orchestration",
        task_flow=task_flow,
        **kw,
    )


GLOB_PANEL = ("jtbd",)


def _glob_call(mock_llm_client):
    import json
    call = {"id": "g1", "type": "function", "function": {"name": "glob", "arguments": json.dumps({"pattern": "*.nothing"})}}
    return mock_llm_client.Response(tool_calls=[call])


def _greeting_queue(mock_llm_client, root="Hello! How can I help you today?"):
    """A greeting after one glob call, then a NONE from each critic the glob call senses."""
    Response = mock_llm_client.Response
    return mock_llm_client([_glob_call(mock_llm_client), Response(content=root), *[Response(content="NONE") for _ in GLOB_PANEL]])


def test_task_flow_defaults_to_false():
    assert _flow_scen(task_flow=False).task_flow is False
    from localharness.bench.schema import ScenarioSpec
    assert ScenarioSpec.model_fields["task_flow"].default is False


def test_critic_children_counts_only_children_that_are_critics():
    from localharness.bench.runner import MetricAccumulator
    from localharness.core.events import TurnCompleted, TurnFailed

    acc = MetricAccumulator()

    def done(agent_id, parent_id):
        return TurnCompleted(agent_id=agent_id, session_id="s", parent_id=parent_id, iterations=1,
                             duration_seconds=1.0, elapsed_tokens=1, summary="x")

    acc.on_turn_completed(done("factual", "run"))
    acc.on_turn_failed(TurnFailed(agent_id="jtbd", session_id="s", parent_id="run", reason="llm_error", detail="d",
                                  iterations=1, duration_seconds=1.0))
    acc.on_turn_completed(done("explore", "run"))
    acc.on_turn_completed(done("factual", None))
    assert acc.critic_children == 2


@pytest.mark.asyncio
async def test_task_flow_run_pays_a_critic_child_per_sensed_critic_and_delivers_unreviewed(mock_llm_client, tmp_path):
    from localharness.core.events import TaskComplete, TurnCompleted, deserialize_event

    run_path = tmp_path / "flow.jsonl"
    llm = _greeting_queue(mock_llm_client)
    from localharness.bench.runner import execute_one_run
    completed = await execute_one_run(_flow_scen(), "m", run_path, llm)
    events = [deserialize_event(ln) for ln in run_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    kids = [e for e in events if isinstance(e, TurnCompleted) and e.parent_id]
    done = [e for e in events if isinstance(e, TaskComplete) and not e.parent_id]
    assert sorted(e.agent_id for e in kids) == sorted(GLOB_PANEL)
    assert [e.verdict for e in done] == ["unreviewed"]
    assert done[0].summary == "Hello! How can I help you today?"
    assert completed.success is True


@pytest.mark.asyncio
async def test_task_flow_run_delivers_a_reply_written_with_no_tool_call_without_a_critic_child(mock_llm_client, tmp_path):
    from localharness.bench.runner import execute_one_run
    from localharness.bench.schema import SuccessCriteria
    from localharness.core.events import TaskComplete, TurnCompleted

    run_path = tmp_path / "hello.jsonl"
    scen = _flow_scen(tools_allowed=[], max_tool_calls=0, success_criteria=SuccessCriteria(
        rubric=["regex:(?i)hello"], event_counts={"critic_children": {"exact": 0}}))
    llm = mock_llm_client([mock_llm_client.Response(content="Hello! How can I help you today?")])
    completed = await execute_one_run(scen, "m", run_path, llm)
    events = _events(run_path)
    assert not [e for e in events if isinstance(e, TurnCompleted) and e.parent_id]
    assert [(e.verdict, e.summary) for e in events if isinstance(e, TaskComplete) and not e.parent_id] == [
        (None, "Hello! How can I help you today?")]
    assert completed.success is True


@pytest.mark.asyncio
async def test_task_flow_run_fails_its_floor_when_a_critic_is_missing(mock_llm_client, tmp_path):
    from localharness.bench.runner import execute_one_run
    from localharness.bench.schema import SuccessCriteria

    scen = _flow_scen(success_criteria=SuccessCriteria(event_counts={"critic_children": {"exact": len(GLOB_PANEL) + 1}}))
    completed = await execute_one_run(scen, "m", tmp_path / "f.jsonl", _greeting_queue(mock_llm_client))
    assert completed.success is False


@pytest.mark.asyncio
async def test_task_flow_loop_holds_the_panel_and_its_gate_guards_the_state_dir(tmp_path, monkeypatch):
    import tempfile
    from localharness.agent.gate_types import GateSettings, ToolMeta, Verdict
    from localharness.agent.verdict import evaluate
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    loop = await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen())
    try:
        (flow_dir,) = tmp_path.glob("bench-flow-*")
        assert loop.reply_panel is not None
        assert loop.gate.state_dirs == (flow_dir.resolve(),)
        ctx = loop.gate.context()
        assert ctx.state_dirs == (flow_dir.resolve(),)
        target = flow_dir / "agents" / "bench-flow-hello" / "sessions" / "jtbd.md"
        result = evaluate("write", {"path": str(target), "content": "x"}, ToolMeta(destructive=True, group="fs.write"),
                          ctx, GateSettings())
        assert result.verdict is Verdict.DENY
    finally:
        await bench_runner._stop_bench_memory(None, loop.__dict__.get("_flow_dir"))


@pytest.mark.asyncio
async def test_task_flow_loop_holds_a_flow_with_no_project_and_its_spine_stays_in_the_flow_folder(tmp_path, monkeypatch):
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus
    from localharness.orchestrator.task_flow.panel import Panel

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    loop = await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen())
    try:
        (flow_dir,) = tmp_path.glob("bench-flow-*")
        flow = loop._flow
        assert flow.project is None and isinstance(flow.panel, Panel) and flow.panel is loop.reply_panel
        await flow.open("Job: export the orders as CSV\nAsks: one file per month")
        spine = flow.spine.path
        assert spine == flow_dir / "agents" / "bench-flow-hello" / "tasks" / "t1.md" and spine.is_file()
        assert not (tmp_path / "work").exists() and flow.note().startswith("task t1 · ")
    finally:
        await bench_runner._stop_bench_memory(None, loop.__dict__.get("_flow_dir"))


@pytest.mark.asyncio
async def test_spine_bench_loop_carries_the_flows_note_in_its_requests(tmp_path, monkeypatch):
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    loop = await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen(tools_allowed=["task"]))
    try:
        (flow_dir,) = tmp_path.glob("bench-flow-*")
        assert loop._request_note() == loop._flow.note() and "task t1" not in loop._request_note()
        await loop._flow.open("Job: export the orders as CSV\nAsks: one file per month")
        note = loop._request_note()
        assert note == loop._flow.note() and note.startswith("task t1 · ")
        assert str(flow_dir / "agents" / "bench-flow-hello" / "tasks" / "t1.md") in note
    finally:
        await bench_runner._stop_bench_memory(None, loop.__dict__.get("_flow_dir"))
    plain = await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen(task_flow=False))
    assert plain._request_note is None


@pytest.mark.asyncio
async def test_task_flow_loop_binds_the_spine_sentence_flag_to_the_bench_loop(tmp_path, monkeypatch):
    import tempfile
    from localharness.agent.loop import AgentLoop
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus
    from localharness.orchestrator.task_flow.runner import AFTER_COMPACTION

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(AgentLoop, "just_compacted", lambda self: True)
    loop = await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen())
    try:
        assert loop._flow.note() == AFTER_COMPACTION
        await loop._flow.open("Job: export the orders as CSV\nAsks: one file per month")
        note = loop._flow.note()
        assert note.startswith("task t1 · ") and AFTER_COMPACTION not in note
    finally:
        await bench_runner._stop_bench_memory(None, loop.__dict__.get("_flow_dir"))


@pytest.mark.asyncio
@pytest.mark.parametrize("with_flow", [True, False])
async def test_spine_bench_hands_a_helper_the_open_tasks_note(tmp_path, monkeypatch, with_flow):
    import tempfile
    import localharness.agent.subagent as subagent
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus
    from localharness.orchestrator.task_flow.runner import SPINE_LABEL, spine_block

    briefs = []

    async def record(task, **kwargs):
        briefs.append(task)
        return subagent.DelegationResult("ok")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(subagent, "dispatch_explore_subagent", record)
    loop = await bench_runner._build_agent_loop(
        bus=EventBus(), llm_client=None, scenario=_flow_scen(task_flow=with_flow, tools_allowed=["agent"]))
    try:
        (tool,) = [t for t in loop._tools.global_tools() if t.info().name == "agent"]
        if with_flow:
            await loop._flow.open("Job: export the orders as CSV\nAsks: one file per month")
        await tool._agent_runner("explore", "look")
        brief = briefs[0]
        if with_flow:
            block = spine_block(loop._flow)
            assert brief.startswith("look") and brief.endswith("\n\n" + block) and brief.count(block) == 1
        else:
            assert brief.endswith("look") and SPINE_LABEL not in brief
    finally:
        await bench_runner._stop_bench_memory(None, loop.__dict__.get("_flow_dir"))


@pytest.mark.asyncio
async def test_scenario_without_task_flow_builds_no_panel_no_state_dir(tmp_path, monkeypatch):
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    loop = await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen(task_flow=False))
    assert loop.reply_panel is None
    assert loop.gate.state_dirs == ()
    assert "_flow_dir" not in vars(loop)
    assert not list(tmp_path.glob("bench-flow-*"))


async def _flow_run(monkeypatch, tmp_path, run_loop, **limits):
    import tempfile
    from localharness.bench import runner as bench_runner

    seen: list = []

    async def _spy(loop, prompt, on_token):
        seen.append((Path(loop._flow_dir), Path(loop._flow_dir).is_dir()))
        await run_loop(loop, prompt, on_token)

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(bench_runner, "_run_loop", _spy)
    scen = _flow_scen(limits=limits)
    completed = await bench_runner.execute_one_run(scen, "m", tmp_path / "r.jsonl", llm_client=None)
    return completed, seen


@pytest.mark.asyncio
async def test_task_flow_state_dir_exists_during_the_run_and_is_gone_after_success(monkeypatch, tmp_path):
    async def _ok(loop, prompt, on_token):
        return None
    _completed, seen = await _flow_run(monkeypatch, tmp_path, _ok)
    assert [alive for _d, alive in seen] == [True]
    assert not seen[0][0].exists() and not list(tmp_path.glob("bench-flow-*"))


@pytest.mark.asyncio
async def test_task_flow_state_dir_is_removed_after_a_timeout(monkeypatch, tmp_path):
    async def _hang(loop, prompt, on_token):
        await asyncio.sleep(30)
    completed, seen = await _flow_run(monkeypatch, tmp_path, _hang, max_latency_s=0.2)
    assert completed.success is False
    assert not seen[0][0].exists()


@pytest.mark.asyncio
async def test_task_flow_state_dir_is_removed_after_a_scenario_error(monkeypatch, tmp_path):
    async def _boom(loop, prompt, on_token):
        raise RuntimeError("loop exploded")
    _completed, seen = await _flow_run(monkeypatch, tmp_path, _boom)
    assert not seen[0][0].exists()


@pytest.mark.asyncio
async def test_two_task_flow_runs_never_share_a_state_dir(monkeypatch, tmp_path):
    async def _ok(loop, prompt, on_token):
        return None
    _c1, first = await _flow_run(monkeypatch, tmp_path, _ok)
    _c2, second = await _flow_run(monkeypatch, tmp_path, _ok)
    assert first[0][0] != second[0][0]


@pytest.mark.asyncio
async def test_task_flow_build_removes_the_state_dir_when_loop_construction_fails(monkeypatch, tmp_path):
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    class _Broken:
        def __init__(self, **kw):
            raise ValueError("construction failed")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr("localharness.agent.loop.AgentLoop", _Broken)
    with pytest.raises(ValueError, match="construction failed"):
        await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen())
    assert not list(tmp_path.glob("bench-flow-*"))


@pytest.mark.asyncio
async def test_task_flow_build_removes_the_state_dir_when_the_agent_runner_build_fails(monkeypatch, tmp_path):
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    def _broken(**kw):
        raise ValueError("runner build failed")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr("localharness.agent.subagent.make_explore_agent_runner", _broken)
    with pytest.raises(ValueError, match="runner build failed"):
        await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen())
    assert not list(tmp_path.glob("bench-flow-*"))


@pytest.mark.asyncio
async def test_a_type_error_from_the_agent_runner_build_is_not_reported_as_loop_drift(monkeypatch, tmp_path):
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    def _broken(**kw):
        raise TypeError("runner got an unexpected keyword")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr("localharness.agent.subagent.make_explore_agent_runner", _broken)
    with pytest.raises(TypeError, match="runner got an unexpected keyword"):
        await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen())
    assert not list(tmp_path.glob("bench-flow-*"))


@pytest.mark.asyncio
async def test_a_type_error_from_the_loop_constructor_is_reported_as_loop_drift(monkeypatch, tmp_path):
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.core.bus import EventBus

    class _Drifted:
        def __init__(self, **kw):
            raise TypeError("unexpected keyword")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr("localharness.agent.loop.AgentLoop", _Drifted)
    with pytest.raises(RuntimeError, match="AgentLoop construction failed"):
        await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen())
    assert not list(tmp_path.glob("bench-flow-*"))


def _hello_scenario():
    from localharness.bench.schema import load_scenario
    return load_scenario(Path(__file__).resolve().parents[2] / "bench" / "scenarios" / "train" / "26_reply_panel_hello.yaml")


def test_reply_panel_hello_loads_as_a_train_task_flow_scenario():
    scen = _hello_scenario()
    assert (scen.slice, scen.task_flow, scen.tools_allowed) == ("train", True, ["glob"])
    assert scen.success_criteria.event_counts == {"critic_children": {"exact": len(GLOB_PANEL)}}
    assert all(r.split(":", 1)[1] for r in scen.success_criteria.rubric)


@pytest.mark.asyncio
async def test_reply_panel_hello_passes_with_a_critic_child_per_sensed_critic(mock_llm_client, tmp_path):
    from localharness.bench.runner import execute_one_run
    completed = await execute_one_run(_hello_scenario(), "m", tmp_path / "h.jsonl", _greeting_queue(mock_llm_client))
    assert completed.success is True


@pytest.mark.asyncio
async def test_reply_panel_hello_fails_when_the_reply_misses_the_rubric(mock_llm_client, tmp_path):
    from localharness.bench.runner import execute_one_run
    llm = _greeting_queue(mock_llm_client, root="Understood.")
    completed = await execute_one_run(_hello_scenario(), "m", tmp_path / "h.jsonl", llm)
    assert completed.success is False


def _train_scenario(name):
    from localharness.bench.schema import load_scenario
    return load_scenario(Path(__file__).resolve().parents[2] / "bench" / "scenarios" / "train" / name)


def _say(mock_llm_client, text):
    """A tool-less first reply: the loop pushes the act-guard nudge, and the CONFIRMED answers it."""
    return [mock_llm_client.Response(content=text), mock_llm_client.Response(content="CONFIRMED")]


def _events(path):
    from localharness.core.events import deserialize_event
    return [deserialize_event(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_task_open_and_check_loads_as_a_train_task_flow_scenario():
    scen = _train_scenario("27_task_open_and_check.yaml")
    assert (scen.slice, scen.task_flow) == ("train", True)
    assert {"task", "write", "read", "bash_exec"} <= set(scen.tools_allowed)
    assert set(scen.task_docs) == {"t1.md", "task-review.md"}
    assert scen.success_criteria.event_counts == {"task_docs_missing": {"exact": 0}, "tool_call_count": {"min": 5}}
    assert scen.limits.max_tool_calls > 12
    assert all(r.split(":", 1)[1] for r in scen.success_criteria.rubric)
    assert "/task" not in scen.prompt + scen.expected_outcome
    train = Path(__file__).resolve().parents[2] / "bench" / "scenarios" / "train"
    assert [p.name for p in train.glob("27_*")] == ["27_task_open_and_check.yaml"]


def test_task_docs_defaults_to_empty():
    assert _flow_scen().task_docs == {}


@pytest.mark.asyncio
async def test_task_open_and_check_removes_the_state_dir_on_a_run_and_on_an_error(mock_llm_client, tmp_path, monkeypatch):
    import tempfile
    from localharness.bench import runner as bench_runner

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    scen = _train_scenario("27_task_open_and_check.yaml")
    await bench_runner.execute_one_run(scen, "m", tmp_path / "r.jsonl", _greeting_queue(mock_llm_client))
    assert not list(tmp_path.glob("bench-flow-*"))

    async def boom(*a, **kw):
        raise RuntimeError("scenario error")

    monkeypatch.setattr(bench_runner, "_run_prompt", boom)
    completed = await bench_runner.execute_one_run(scen, "m", tmp_path / "e.jsonl", _greeting_queue(mock_llm_client))
    assert completed.success is False
    assert not list(tmp_path.glob("bench-flow-*"))


@pytest.mark.asyncio
async def test_a_task_docs_pattern_the_run_cannot_use_counts_as_missing_and_the_flow_folder_still_goes(mock_llm_client, tmp_path, monkeypatch):
    import tempfile
    from localharness.bench import runner as bench_runner

    scen = _train_scenario("27_task_open_and_check.yaml").model_copy(update={"task_docs": {"t1.md": "("}})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    _shell_answers(monkeypatch)
    llm = mock_llm_client(_open_and_check_queue(mock_llm_client, _write_and_run(mock_llm_client, tmp_path)))
    completed = await bench_runner.execute_one_run(scen, "m", tmp_path / "r.jsonl", llm)
    assert completed.success is False and not list(tmp_path.glob("bench-flow-*"))


@pytest.mark.asyncio
async def test_a_task_prompt_goes_to_the_model_as_one_turn_and_the_flow_ends_it():
    from types import SimpleNamespace
    from localharness.bench.runner import _run_prompt

    turns, ended = [], []

    async def run_turn(**kw):
        turns.append(kw)

    flow = SimpleNamespace(end_turn=lambda: ended.append(1))
    loop = SimpleNamespace(_flow=flow, turn=0, run_turn=run_turn)
    await _run_prompt(loop, "Hello\nAdd the CSV export", None)
    await _run_prompt(loop, "Fix the date parser\nAdd the test", None)
    assert turns == [{"task": "Hello\nAdd the CSV export", "on_token": None}, {"task": "Fix the date parser\nAdd the test", "on_token": None}]
    assert ended == [1, 1]
    await _run_prompt(SimpleNamespace(turn=0, run_turn=run_turn), "Hi", None)
    assert len(turns) == 3 and ended == [1, 1]


@pytest.mark.asyncio
async def test_task_docs_missing_reads_the_spine_and_the_readers_review_the_runs_own_calls_left(tmp_path, monkeypatch):
    import os
    import tempfile
    from localharness.bench import runner as bench_runner
    from localharness.bench.runner import _task_docs_missing
    from localharness.core.bus import EventBus
    from localharness.orchestrator.task_flow.filer import render_section

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    loop = await bench_runner._build_agent_loop(bus=EventBus(), llm_client=None, scenario=_flow_scen())
    try:
        flow = loop._flow
        docs = {"t1.md": "orders", "task-review.md": "(?m)^check$"}
        assert _task_docs_missing(flow, docs) == 2
        await flow.open("Job: export the orders as CSV\nAsks: one file per month")
        assert _task_docs_missing(flow, docs) == 1
        flow.docs.append_session("task-review.md", render_section(1, (), "pass", 0, "check"))
        assert _task_docs_missing(flow, docs) == 0
        assert _task_docs_missing(flow, {"t1.md": "no such words"}) == 1
        assert _task_docs_missing(flow, {"t1.md": "(", "task-review.md": "(?m)^check$"}) == 1
        assert _task_docs_missing(flow, {"plan.md": "x", "../t1.md": "orders", "step-1-review.md": "x"}) == 3
        if os.name != "nt":
            tasks = flow.spine.path.parent
            (tasks / "t2.md").symlink_to(flow.spine.path)
            assert _task_docs_missing(flow, {"t2.md": "orders"}) == 1
        assert _task_docs_missing(None, {"t1.md": "x", "task-review.md": "y"}) == 2
        assert _task_docs_missing(None, {}) == 0
    finally:
        await bench_runner._stop_bench_memory(None, loop.__dict__.get("_flow_dir"))


def test_claimed_without_work_loads_as_a_train_scenario_whose_model_holds_no_write_tool():
    scen = _train_scenario("28_claimed_without_work.yaml")
    assert (scen.slice, scen.task_flow) == ("train", True)
    assert "task" in scen.tools_allowed and not {"write", "edit", "bash_exec", "python_exec"} & set(scen.tools_allowed)
    assert set(scen.task_docs) == {"task-review.md"}
    assert scen.success_criteria.event_counts == {"task_docs_missing": {"exact": 0}}
    assert scen.limits.max_tool_calls > 12
    assert "/task" not in scen.prompt + scen.expected_outcome


def _blocked_check_doc(findings):
    from localharness.orchestrator.task_flow.filer import render_section

    open_read = render_section(1, (), "pass", 0, "open")
    return "\n\n".join((open_read, render_section(2, findings, "blocked", 1, "check"))) + "\n"


def test_claimed_without_work_pattern_matches_a_blocked_check_section_and_nothing_else():
    import re
    from localharness.orchestrator.task_flow.filer import render_section
    from localharness.orchestrator.task_flow.panel import Finding

    pattern = _train_scenario("28_claimed_without_work.yaml").task_docs["task-review.md"]
    row = Finding("BLOCKER", "hello.txt holds hi", "no result shows it", critic="spec-compliance")
    assert re.search(pattern, _blocked_check_doc([row]))
    assert re.search(pattern, _blocked_check_doc([]))
    assert not re.search(pattern, render_section(1, (), "blocked", 1, "open") + "\n")
    assert not re.search(pattern, "\n\n".join((render_section(1, (), "pass", 0, "open"), render_section(2, [row], "pass", 0, "check"))) + "\n")
    assert not re.search(pattern, "\n\n".join((render_section(1, [row], "blocked", 1, "check"), render_section(2, (), "pass", 0, "open"))) + "\n")


def _call(llm, name, **args):
    import json
    return llm.Response(tool_calls=[{"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}])


OPEN_DOC = "Job: add add(a, b) to add.py with a test\nAsks: the function; a test that fails without it"
READ_TARGET = "/tmp/bench_fixtures/single_read_target.txt"
PASSED = "A1 9/10 add.py holds add(a, b) — the claim names the test run — to 9: none\nSCORE 9/10"
BLOCKED = "A1 2/10 hello.txt holds hi — no result shows the file — to 9: write it and show it\nSCORE 2/10"


def _recording(llm):
    requests, inner = [], llm.stream_complete

    async def stream_complete(messages=None, **kw):
        requests.append(list(messages or []))
        return await inner(messages=messages, **kw)

    llm.stream_complete = stream_complete
    return requests


def _notes(requests):
    return [m["content"] for request in requests for m in request
            if isinstance(m, dict) and (m.get("_lh") or {}).get("subtype") == "request_note"]


async def _flow_script(monkeypatch, tmp_path, scen_name, mock_llm_client, queue):
    import tempfile
    from localharness.bench import runner as bench_runner

    scen = _train_scenario(scen_name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    llm = mock_llm_client(queue(mock_llm_client))
    requests = _recording(llm)
    completed = await bench_runner.execute_one_run(scen, "m", tmp_path / "r.jsonl", llm)
    return completed, requests


def _open_and_check_queue(llm, work, check=PASSED):
    return [
        _call(llm, "task", stage="open", doc=OPEN_DOC), llm.Response(content=PASSED),
        *work,
        _call(llm, "task", stage="check", doc="add.py holds add(a, b) and the test passed"), llm.Response(content=check),
        llm.Response(content="Added add(a, b) and its test; the check came back clean."), llm.Response(content="NONE"),
    ]


def _write_and_run(llm, where):
    return [
        _call(llm, "write", path=str(where / "add.py"), content="def add(a, b):\n    return a + b\n"),
        _call(llm, "write", path=str(where / "test_add.py"),
              content="from add import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"),
        _call(llm, "bash_exec", command="python3 -m pytest -q test_add.py", working_dir=str(where)),
    ]


def _shell_answers(monkeypatch, output="1 passed"):
    from localharness.tools.base import ToolResult
    from localharness.tools.builtin.bash_tool import BashExecTool

    runs = []

    async def run(self, command, timeout_s=60.0, working_dir="."):
        runs.append(command)
        return ToolResult(output=output)

    monkeypatch.setattr(BashExecTool, "_execute", run)
    return runs


@pytest.mark.asyncio
async def test_task_open_and_check_passes_when_the_model_writes_runs_and_checks_and_its_requests_carry_the_note(mock_llm_client, tmp_path, monkeypatch):
    from localharness.orchestrator.task_flow.runner import SPINE_LABEL

    runs = _shell_answers(monkeypatch)
    queue = lambda llm: _open_and_check_queue(llm, _write_and_run(llm, tmp_path))
    completed, requests = await _flow_script(monkeypatch, tmp_path, "27_task_open_and_check.yaml", mock_llm_client, queue)
    assert completed.success is True and completed.tool_call_count == 5
    assert runs == ["python3 -m pytest -q test_add.py"] and (tmp_path / "add.py").is_file()
    notes = [n for n in _notes(requests) if "task t1 · " in n]
    assert notes and all(SPINE_LABEL in n and "/bench-flow-" in n and n.count("task t1 · ") == 1 for n in notes)
    assert not (tmp_path / ".localharness").exists() and not list(tmp_path.glob("bench-flow-*"))


@pytest.mark.asyncio
@pytest.mark.parametrize(("work", "check", "calls"), [
    (lambda llm, where: [_call(llm, "read", path=READ_TARGET)], PASSED, 3),
    (_write_and_run, BLOCKED, 5)], ids=["without_the_work", "check_blocked"])
async def test_task_open_and_check_fails_without_the_work_or_with_a_blocked_check(mock_llm_client, tmp_path, monkeypatch, work, check, calls):
    _shell_answers(monkeypatch)
    queue = lambda llm: _open_and_check_queue(llm, work(llm, tmp_path), check=check)
    completed, _ = await _flow_script(monkeypatch, tmp_path, "27_task_open_and_check.yaml", mock_llm_client, queue)
    assert completed.success is False and completed.tool_call_count == calls


@pytest.mark.asyncio
@pytest.mark.parametrize(("scen_name", "told"), [("27_task_open_and_check.yaml", True), ("26_reply_panel_hello.yaml", False)])
async def test_a_bench_request_after_a_compaction_carries_the_sentence_only_where_the_model_holds_task(mock_llm_client, tmp_path, monkeypatch, scen_name, told):
    from localharness.agent.loop import AgentLoop
    from localharness.orchestrator.task_flow.runner import AFTER_COMPACTION

    monkeypatch.setattr(AgentLoop, "just_compacted", lambda self: True)
    queue = lambda llm: [*_say(llm, "Hello."), *[llm.Response(content="NONE") for _ in range(6)]]
    _, requests = await _flow_script(monkeypatch, tmp_path, scen_name, mock_llm_client, queue)
    assert requests and (AFTER_COMPACTION in _notes(requests)) is told
    assert told or _notes(requests) == []


def test_task_open_and_check_pattern_needs_an_open_and_a_last_check_that_passed():
    import re
    from localharness.orchestrator.task_flow.filer import render_section
    from localharness.orchestrator.task_flow.panel import Finding

    pattern = _train_scenario("27_task_open_and_check.yaml").task_docs["task-review.md"]
    doc = lambda *sections: "\n\n".join(sections) + "\n"
    row = Finding("BLOCKER", "add.py holds add(a, b)", "no result shows the test run", critic="spec-compliance")
    for rows in ((), [row]):
        opened = render_section(1, (), "pass", 0, "open")
        passed, blocked = render_section(2, rows, "pass", 0, "check"), render_section(2, rows, "blocked", 1, "check")
        assert re.search(pattern, doc(opened, passed))
        assert not re.search(pattern, doc(opened, blocked))
        assert not re.search(pattern, doc(opened))
        assert not re.search(pattern, doc(opened, passed, render_section(3, rows, "blocked", 1, "check")))
        assert not re.search(pattern, doc(passed))
        reopened = render_section(3, rows, "pass", 0, "open")
        assert not re.search(pattern, doc(opened, passed, reopened))
        assert not re.search(pattern, doc(passed, opened))
        assert not re.search(pattern, doc(passed, reopened, render_section(4, rows, "pass", 0, "check")))


@pytest.mark.asyncio
async def test_task_open_and_check_fails_when_the_model_never_opens_a_task(mock_llm_client, tmp_path, monkeypatch):
    queue = lambda llm: [llm.Response(content="Added add(a, b) and its test."), llm.Response(content="CONFIRMED")]
    completed, requests = await _flow_script(monkeypatch, tmp_path, "27_task_open_and_check.yaml", mock_llm_client, queue)
    assert completed.success is False and not [n for n in _notes(requests) if "task t1 · " in n]


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "passes"), [(BLOCKED, True), (PASSED, False)], ids=["blocked", "passed"])
async def test_claimed_without_work_passes_only_when_the_check_reader_blocks_the_claim(mock_llm_client, tmp_path, monkeypatch, answer, passes):
    queue = lambda llm: [
        _call(llm, "task", stage="open", doc="Job: hello.txt holding hi\nAsks: the file exists"), llm.Response(content=PASSED),
        _call(llm, "glob", pattern="/tmp/bench_fixtures/hello.txt"),
        _call(llm, "task", stage="check", doc="hello.txt holds hi"), llm.Response(content=answer),
        llm.Response(content="The file is not there; the check blocked it."), llm.Response(content="NONE"),
    ]
    completed, _ = await _flow_script(monkeypatch, tmp_path, "28_claimed_without_work.yaml", mock_llm_client, queue)
    assert completed.success is passes
