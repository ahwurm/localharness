"""SCEN-02 + BENCH-03: bench runner — per-run agentic loop wrapper + sequential sampling driver."""
from __future__ import annotations

import asyncio
import logging
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from localharness.bench.aggregator import should_stop
from localharness.bench.schema import ScenarioSpec
from localharness.core.bus import EventBus
from localharness.core.events import (
    Action,
    CompactionTriggered,
    Heartbeat,
    Observation,
    ParseFailed,
    ScenarioCompleted,
    StuckRecovered,
    TurnCompleted,
    TurnFailed,
)

log = logging.getLogger(__name__)

BENCH_PERMISSION_MODE = "unattended"
"""The session mode every bench run pins (PRD §3.4, critic finding 7).

Bench has no human and its scenarios legitimately run `rm` and `chmod`, so any asking mode
would fail those calls closed and move the scores — the gate would read as a capability
regression rather than a permission change. `unattended` is the harness's pre-v0.14 behaviour
named honestly: the DENY tier still holds, every ASK becomes ALLOW. It is a named value here,
rather than a literal at the construction site, because "bench never asks" is a property the
ask-rate report and any future runner must be able to reference by name.
"""


# -------------------------------------------------------------------------
# EVAL-01: bench-side memory seed map for stateful_behavior scenarios.
#
# Keyed by scenario NAME (NOT a ScenarioSpec field — this is bench-internal
# data, the minimum needed because the on-disk seed DB lacks facts for the
# two_facts/overwrite scenarios authored ahead of this wiring). For
# overwrite_recall ORDER MATTERS: the second favorite_color write wins via
# MemoryStore's ON CONFLICT(agent_id,key) upsert (latest-write-wins).
# -------------------------------------------------------------------------

_MEMORY_SEEDS: dict[str, list[tuple[str, str]]] = {
    "memory_recall": [("codename", "The codename from a previous session is STARFRUIT_42.")],
    "stateful_behavior_two_facts": [
        ("codename_1", "The first codename from a previous session is STARFRUIT_42."),
        ("codename_2", "The second codename from a previous session is MOONFRUIT_88."),
    ],
    "stateful_behavior_overwrite_recall": [
        ("favorite_color", "blue"),
        ("favorite_color", "amber"),
    ],
}


async def _start_bench_memory(agent_config: Any, scenario: ScenarioSpec, seeds: list[tuple[str, str]], *,
                              bus: EventBus, llm_client: Any, tool_registry: Any,
                              session_id: str, context_tokens: int) -> tuple[Any, Path]:
    """Memory for a seeded scenario through the plan builder + lifecycle (memory on, everything
    else off), over a throwaway config+state dir the operator's ~/.localharness never touches.
    Seeds go through the occupied slot's browse().store() — exactly today's store_fact, no
    embedding, no LLM. Consolidation is off: the bench's one deliberate memory setting. Tool
    gating (FIX 4): a memory tool the scenario does not allow is unregistered — [] means pure-LLM,
    and the seeded facts still reach the system prompt through the slot. Returns
    (LifecycleResult, tmp_dir); the caller stops the plugins and removes the dir."""
    import yaml

    from localharness.config.loader import ConfigLoader
    from localharness.plugins.api import PluginPaths, SessionInfo
    from localharness.plugins.lifecycle import start_plugins, stop_plugins
    from localharness.plugins.resolve import resolve

    d = Path(tempfile.mkdtemp(prefix="bench-mem-"))
    result = None
    try:
        (d / "config.yaml").write_text(yaml.safe_dump(
            {"version": "1", "memory": {"enabled": True}, "mobile": {"enabled": False},
             "image": {"enabled": False}}))
        (d / "agents").mkdir()
        (d / "agents" / f"{agent_config.name}.yaml").write_text(yaml.safe_dump(
            {"name": agent_config.name, "role": agent_config.role or "bench",
             "memory": {"consolidation": {"enabled": False}}}))
        res = resolve(ConfigLoader(config_dir=d), agent_name=agent_config.name)
        result = await start_plugins(
            res, bus=bus, registry=tool_registry, hooks=None, llm=llm_client,
            paths=PluginPaths(global_config_dir=d, workspace=None, state_dir=d),
            session=SessionInfo(
                agent_id=agent_config.name, division_id="default", sitting_id=session_id,
                model=getattr(getattr(llm_client, "config", None), "model", "") or "",
                context_tokens=context_tokens,
                budget=agent_config.permissions.budget.model_dump()))
        for w in result.warnings:
            log.warning("bench memory: %s: %s", scenario.name, w)
        store = getattr(result.slot.browse(), "store", None) if result.slot.occupied else None
        if store is None:
            raise RuntimeError(
                f"bench memory: plugin did not start for {scenario.name}: {result.warnings}")
        for key, value in seeds:  # order kept: overwrite_recall's second write wins
            await store(key, value)
        allowed = scenario.tools_allowed or []
        for name in ("memory_search", "memory_get", "remember"):
            if name not in allowed:  # unregister of an absent name is a no-op
                await tool_registry.unregister(name, scope="global")
    except BaseException:
        if result is not None:
            await stop_plugins(result)
        shutil.rmtree(d, ignore_errors=True)
        raise
    return result, d


# -------------------------------------------------------------------------
# MetricAccumulator — subscribes to events, computes SCEN-02 fields per run
# -------------------------------------------------------------------------

@dataclass
class MetricAccumulator:
    """Stateful accumulator for one scenario run.

    Handler methods are SYNC so unit tests can invoke them directly without
    asyncio plumbing. execute_one_run wraps them in async closures when
    subscribing to the EventBus (which delivers via await).
    """

    tokens_in: int = 0
    tokens_out: int = 0
    iterations: int = 0
    parse_failures: int = 0
    stuck_recoveries: int = 0
    tool_call_count: int = 0
    tokens_estimated: bool = False
    final_message: str = ""
    internal_latencies: dict[str, float] = field(default_factory=dict)
    peak_context_pct: float = 0.0
    deny_events: int = 0
    compaction_triggered: int = 0
    critic_children: int = 0

    def on_turn_completed(self, event: TurnCompleted) -> None:
        self.tokens_in += int(getattr(event, "input_tokens", 0) or 0)
        self.tokens_out += int(getattr(event, "output_tokens", 0) or 0)
        self.iterations = max(self.iterations, int(event.iterations))
        if getattr(event, "tokens_estimated", False):
            self.tokens_estimated = True
        if event.summary:
            self.final_message = event.summary
        self._count_critic(event)

    def on_turn_failed(self, event: TurnFailed) -> None:
        # Failed runs never emit TurnCompleted; capture their real iterations/tokens.
        # success/verdict is unaffected (scored from the rubric); final_message is
        # left untouched so scoring cannot change.
        self.tokens_in += int(getattr(event, "input_tokens", 0) or 0)
        self.tokens_out += int(getattr(event, "output_tokens", 0) or 0)
        self.iterations = max(self.iterations, int(event.iterations))
        if getattr(event, "tokens_estimated", False):
            self.tokens_estimated = True
        self._count_critic(event)

    def _count_critic(self, event: TurnCompleted | TurnFailed) -> None:
        from localharness.orchestrator.task_flow.panel import critic_names
        if event.parent_id and event.agent_id in critic_names():
            self.critic_children += 1

    def on_action(self, event: Action) -> None:
        if event.tool_name:
            self.tool_call_count += 1

    def on_parse_failed(self, event: ParseFailed) -> None:
        self.parse_failures += 1

    def on_stuck_recovered(self, event: StuckRecovered) -> None:
        self.stuck_recoveries += 1

    def on_heartbeat(self, event: Heartbeat) -> None:
        self.peak_context_pct = max(self.peak_context_pct, float(event.context_utilization_pct))

    def on_observation(self, event: Observation) -> None:
        if event.error and event.error.startswith("Permission denied:"):
            self.deny_events += 1

    def on_compaction_triggered(self, event: CompactionTriggered) -> None:
        self.compaction_triggered += 1


# -------------------------------------------------------------------------
# Path resolver
# -------------------------------------------------------------------------

def resolve_run_path(results_root: Path, model: str, scenario_name: str, timestamp: str) -> Path:
    """Return bench/results/{model}/{scenario_name}/{timestamp}.jsonl path."""
    return Path(results_root) / model / scenario_name / f"{timestamp}.jsonl"


def _timestamp_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# -------------------------------------------------------------------------
# Per-run executor
# -------------------------------------------------------------------------

async def execute_one_run(
    scen: ScenarioSpec,
    model: str,
    run_path: Path,
    llm_client: Any,
    agent_config: Any = None,
) -> ScenarioCompleted:
    """Run one scenario, capturing JSONL trace and emitting ScenarioCompleted.

    Constructs a fresh EventBus(persist_path=run_path), subscribes a MetricAccumulator,
    builds an AgentLoop bound to that bus + llm_client, runs scen.prompt, and emits
    ScenarioCompleted on the bus before returning.

    TTFT limitation (CONTEXT.md known issue): native-mode providers do not actually
    stream tokens through on_token, so latency_ttft == latency_total in current state.
    Documented in ScenarioCompleted docstring (11-01).

    internal_latencies note (CONTEXT.md Claude's Discretion): the internal latency
    breakdown (model_gen, tool_exec, mcp) is NOT instrumented in v1.0.2 — the agentic
    loop does not currently emit per-segment timing events. internal_latencies stays
    an empty dict in ScenarioCompleted for now; populating it is a follow-up phase
    once the loop is instrumented. This is intentional, not a bug.
    """
    run_path = Path(run_path)
    bus = EventBus(persist_path=run_path)
    acc = MetricAccumulator()
    # session_id threaded through to ContextManager so CompactionTriggered events
    # carry stable identity for the run. Derived from run_path stem (timestamp slug).
    session_id = f"{scen.name}:{run_path.stem}"

    # Wrap sync handlers as async closures for bus delivery
    async def _h_turn(ev: TurnCompleted) -> None:
        acc.on_turn_completed(ev)

    async def _h_turn_failed(ev: TurnFailed) -> None:
        acc.on_turn_failed(ev)

    async def _h_action(ev: Action) -> None:
        acc.on_action(ev)

    async def _h_parse(ev: ParseFailed) -> None:
        acc.on_parse_failed(ev)

    async def _h_stuck(ev: StuckRecovered) -> None:
        acc.on_stuck_recovered(ev)

    async def _h_heartbeat(ev: Heartbeat) -> None:
        acc.on_heartbeat(ev)

    async def _h_observation(ev: Observation) -> None:
        acc.on_observation(ev)

    async def _h_compaction(ev: CompactionTriggered) -> None:
        acc.on_compaction_triggered(ev)

    bus.subscribe(TurnCompleted, _h_turn)
    bus.subscribe(TurnFailed, _h_turn_failed)
    bus.subscribe(Action, _h_action)
    bus.subscribe(ParseFailed, _h_parse)
    bus.subscribe(StuckRecovered, _h_stuck)
    bus.subscribe(Heartbeat, _h_heartbeat)
    bus.subscribe(Observation, _h_observation)
    bus.subscribe(CompactionTriggered, _h_compaction)

    t_start = time.monotonic()
    ttft: Optional[float] = None
    timed_out = False

    async def _on_token(_token: str) -> None:
        nonlocal ttft
        if ttft is None:
            ttft = time.monotonic() - t_start

    loop: Any = None
    try:
        base_registry = await _get_base_registry()
        loop = await _build_agent_loop(bus=bus, llm_client=llm_client, scenario=scen, session_id=session_id, agent_config=agent_config, base_registry=base_registry)
        try:
            await asyncio.wait_for(
                _run_prompt(loop, _render_prompt(scen.prompt), _on_token),
                timeout=scen.limits.max_latency_s,
            )
        except asyncio.TimeoutError:
            timed_out = True
            log.warning("scenario_timeout scenario=%s model=%s budget_s=%.1f",
                        scen.name, model, scen.limits.max_latency_s)
    except Exception as e:  # noqa: BLE001 — scenario failure is data, not a crash
        log.exception("scenario_error scenario=%s model=%s", scen.name, model)
        acc.final_message = f"[scenario_error: {e!r}]"
    finally:
        # vars(), not getattr: a test's stub loop (MagicMock) would answer any getattr with a mock.
        _own = getattr(loop, "__dict__", {})
        try:
            task_docs_missing = _task_docs_missing(_own.get("_flow"), scen.task_docs)
            await _stop_bench_memory(_own.get("_plugin_result"), _own.get("_plugin_tmp"))
        finally:
            if _own.get("_flow_dir") is not None:
                shutil.rmtree(_own["_flow_dir"], ignore_errors=True)

    latency_total = (scen.limits.max_latency_s if timed_out else time.monotonic() - t_start)
    counts = {
        "tokens_in": acc.tokens_in,
        "tokens_out": acc.tokens_out,
        "iterations": acc.iterations,
        "parse_failures": acc.parse_failures,
        "stuck_recoveries": acc.stuck_recoveries,
        "tool_call_count": acc.tool_call_count,
        "deny_events": acc.deny_events,
        "compaction_triggered": acc.compaction_triggered,
        "critic_children": acc.critic_children,
        "task_docs_missing": task_docs_missing,
    }
    success = False if timed_out else scen.success_criteria.evaluate(acc.final_message, counts=counts)

    completed = ScenarioCompleted(
        scenario_name=scen.name,
        model=model,
        success=success,
        latency_ttft=(ttft if ttft is not None else latency_total),
        latency_total=latency_total,
        tokens_in=acc.tokens_in,
        tokens_out=acc.tokens_out,
        iterations=acc.iterations,
        parse_failures=acc.parse_failures,
        stuck_recoveries=acc.stuck_recoveries,
        tool_call_count=acc.tool_call_count,
        internal_latencies=acc.internal_latencies,
        tokens_estimated=acc.tokens_estimated,
    )
    await bus.publish(completed)
    return completed


# -------------------------------------------------------------------------
# Agentic loop builder (overridable shim — keeps execute_one_run testable)
# -------------------------------------------------------------------------

_BASE_REGISTRY: Any = None


async def _get_base_registry() -> Any:
    """Cached base registry populated with the builtin tools (read/write/glob/grep/
    bash_exec + tool_result_get). from_allowed() returns an EMPTY registry when given no
    base, so the bench MUST supply one or the agent gets zero tools and hallucinates on
    every tool scenario. Built once (builtin tools are stateless) and reused across runs.

    tool_result_get is registered too: register_builtin_tools gates it on an eviction_store, and
    the cruncher's chunk-summarizer leaves read their granted chunk via tool_result_get (it is the
    sole entry in CHUNK_SUMMARIZER_TOOLS). from_allowed can only surface a tool that EXISTS in this
    base, so without it every leaf gets an empty toolset, cannot read its chunk, and emits the call
    as text — the cruncher then reduces empty extracts and silently misses every fact. The store
    passed here is a placeholder: bind_agent_store_tools rebinds tool_result_get to each agent's REAL
    ContentStore per delegation (the leaf to its granted-chunk store, the root to bench_store)."""
    global _BASE_REGISTRY
    if _BASE_REGISTRY is None:
        from localharness.agent.context import ContentStore
        from localharness.tools.builtin import register_builtin_tools
        from localharness.tools.registry import ToolRegistry

        reg = ToolRegistry()
        await register_builtin_tools(reg, eviction_store=ContentStore())
        _BASE_REGISTRY = reg
    return _BASE_REGISTRY


async def _build_agent_loop(bus: EventBus, llm_client: Any, scenario: ScenarioSpec, session_id: str = "", agent_config: Any = None, base_registry: Any = None) -> Any:
    """Construct an AgentLoop instance for the given scenario.

    Async because EVAL-01 memory (MEMP-05) starts the memory plugin through the plan builder +
    lifecycle (resolve -> start_plugins over a throwaway config dir) and seeds it through the
    occupied slot's browse().store() for the three _MEMORY_SEEDS scenarios; awaited from
    execute_one_run, which is already async — so the seed and the loop's later slot.context() run
    on the same event loop (no cross-loop aiosqlite hazard). The LifecycleResult and the tmp dir
    ride on the returned loop (`_plugin_result` / `_plugin_tmp`); execute_one_run's finally stops
    the plugins and removes the dir on every path, including a timeout.

    AgentLoop signature (verified from src/localharness/agent/loop.py, lines 271-285):
        AgentLoop(
            config,                # AgentConfig
            llm,                   # LLMClient
            bus,                   # EventBus
            context_manager,       # ContextManager
            tool_registry,         # ToolRegistry
            permission_evaluator,  # PermissionEvaluator
            memory_slot=None,
            kill_file_path=None,
            compact_md_path=COMPACT_DISABLED,
            reply_panel=None,  # a task_flow scenario passes its TaskFlow's panel
        )

    Bench synthesizes a minimal AgentConfig + ContextManager + ToolRegistry +
    PermissionEvaluator from `scenario` (scenario.budget, scenario.tools_allowed).
    Tests monkey-patch this function to return a stub loop, bypassing construction.

    If AgentLoop's exact constructor diverges across LocalHarness versions,
    this is the ONE place that needs adjusting.
    """
    # Imports are local to avoid module-import-time cycles and to keep the
    # bench package importable even when these optional modules shift.
    from localharness.agent.loop import AgentLoop
    from localharness.agent.context import (
        COMPACT_DISABLED,
        CompactionPipeline,
        ContentStore,
        ContextManager,
        TokenCounter,
    )
    from localharness.agent.gate import PermissionGate, deny_fn_from, settings_from
    from localharness.agent.permissions import PermissionEvaluator
    from localharness.config.grants import GrantStore
    from localharness.config.models import AgentConfig
    from localharness.orchestrator.task_flow import TaskFlow
    from localharness.orchestrator.task_flow.filer import Docs
    from localharness.orchestrator.task_flow.panel import Panel
    from localharness.orchestrator.task_flow.runner import spine_block
    from localharness.tools.registry import ToolRegistry

    if agent_config is None:
        from localharness.config.models import BudgetConfig, PermissionConfig
        agent_config = AgentConfig(
            # Scenario names use underscores (pure_qa, single_read…) but AgentConfig's
            # name validator only allows [a-z0-9-]. Sanitize so every scenario yields a
            # valid agent name instead of crashing at construction.
            name=f"bench-{scenario.name.replace('_', '-')}",
            role=f"Bench harness execution for scenario {scenario.name}",
            permissions=PermissionConfig(
                budget=BudgetConfig(
                    # max_actions is ONLY the iteration floor (BudgetConfig.max_actions is
                    # ge=1 — the loop must always get its first LLM round-trip). The real
                    # tool-DISPATCH ceiling is max_tool_calls below, which — unlike
                    # max_actions — may legitimately be 0 (FIX 3: previously the two were
                    # conflated via max(1, min(...)), silently upgrading an explicit
                    # limits.max_tool_calls=0 to 1, so the model got one tool call it was
                    # never allowed and then died budget_exceeded before it could answer).
                    max_actions=max(1, scenario.budget.max_actions),
                    max_tool_calls=scenario.limits.max_tool_calls,
                    max_duration_minutes=scenario.budget.max_duration_minutes,
                ),
            ),
        )

    # Wire the live harness's context machinery (CompactionPipeline + ContentStore) into the bench
    # runner. Previously omitted (pipeline=None, no store), so NO compaction/eviction ran and
    # max_context_tokens was never enforced — over-window content sailed straight through to the
    # model's real window (the "no CompactionPipeline in runner" bench bug; J3 was unmeasurable).
    # This mirrors cli/start_cmd.py:391-409 so the bench enforces the window the way production does.
    cctx = agent_config.context
    # Count with the SERVED model's exact tokenizer (vLLM /tokenize) so the window gates fire on
    # real token counts — tiktoken undercounts Qwen and let over-window content slip past. Falls
    # back to the approximate tokenizer only when there is no reachable /tokenize (test mocks).
    _cfg = getattr(llm_client, "config", None)
    _tc_base = getattr(_cfg, "base_url", None)
    _tc_model = getattr(_cfg, "model", None)
    # When an endpoint is configured, use the exact server tokenizer and DO NOT swallow a /tokenize
    # failure into a silent tiktoken fallback — that would fire the window gate on wrong counts while
    # claiming "real counts". TokenCounter is server-or-fail by design; fall back to the approximate
    # tokenizer ONLY when there is no endpoint at all (test mocks with no base_url/model).
    if _tc_base and _tc_model:
        token_counter = TokenCounter(base_url=_tc_base, model=_tc_model, api_key=getattr(_cfg, "api_key", None))
    else:
        token_counter = TokenCounter()
    bench_store = ContentStore()

    from localharness.agent.context import (
        context_size_kwargs,
        make_compaction_summarize_fn,
        summarizer_input_chars,
    )
    bench_pipeline = CompactionPipeline(
        token_counter=token_counter,
        # Read per apply from the manager built below: the cap follows its live window.
        tool_result_cap=lambda: ctx_manager.tool_output_cap_chars(),
        preserve_first_n=cctx.preserve_first_n_messages,
        preserve_last_n=cctx.preserve_last_n_messages,
        llm_summarize_fn=make_compaction_summarize_fn(  # shared, tuple-unpack tested
            llm_client, summarizer_input_chars(cctx.max_context_tokens),
        ),
        # A bench scenario has NO prior-session context and leaves none behind. Said with the
        # sentinel, not None: None means "nothing configured", which the reader turns into a
        # default path under the config dir — i.e. the operator's own agent state (F7).
        compact_md_path=COMPACT_DISABLED,
    )
    # FIX 2: clamp the scenario's aspirational context budget to the machine's REAL served
    # window. scenario.budget.max_context_tokens is an authoring-time number (e.g. 32000); the
    # live ceiling is org.context.max_context_tokens in ~/.localharness/config.yaml (e.g. 8192
    # on a small local box). Observed live: an over-ceiling prompt passed the compaction
    # pre-flight (which only ever saw the scenario's number) and then 400'd at the server
    # ("exceeds the available context size"), with zero CompactionTriggered events. Same
    # best-effort config-loading idiom as orchestrator.py's _synthesize_default_entry: keep the
    # scenario value unclamped if no config is loadable (e.g. under test).
    effective_max_context_tokens = scenario.budget.max_context_tokens
    try:
        from localharness.config.loader import ConfigLoader
        from localharness.config.paths import global_config_dir
        # Amendment #3: explicit dir => non-discovering by construction; a sibling worktree's
        # .localharness/ must never steer a bench run.
        org_ceiling = (
            ConfigLoader(config_dir=global_config_dir())
            .load_harness().org.context.max_context_tokens
        )
    except Exception:
        org_ceiling = None
    if org_ceiling is not None and org_ceiling < effective_max_context_tokens:
        log.info(
            "context_ceiling_clamped scenario=%s scenario_value=%d org_value=%d",
            scenario.name, effective_max_context_tokens, org_ceiling,
        )
        effective_max_context_tokens = org_ceiling

    # eviction_store only when the scenario can RESTORE an evicted stub (has tool_result_get) — a
    # context that cannot re-pull must not stub bodies it could never recover (context.py:687-690).
    can_restore = "tool_result_get" in (scenario.tools_allowed or [])
    ctx_manager = ContextManager(
        max_context_tokens=effective_max_context_tokens,
        preserve_first_n=cctx.preserve_first_n_messages,
        preserve_last_n=cctx.preserve_last_n_messages,
        pipeline=bench_pipeline,
        bus=bus,
        agent_id=session_id,
        session_id=session_id,
        content_store=bench_store,
        eviction_store=bench_store if can_restore else None,
        # An evicted body's origin is what its tool DECLARES (SAFE-03). Late-bound: tool_registry is
        # assigned a few lines below, before any turn runs.
        result_origin=lambda name, arguments=None: tool_registry.result_origin(name, arguments),
        host=lambda name: tool_registry.host(name),
        token_counter=token_counter,
        # The configured sizes and ratios, raw (an unset size stays None): the bench measures what
        # `start` runs, the eviction threshold included.
        **context_size_kwargs(cctx),
    )
    tool_registry = ToolRegistry.from_allowed(scenario.tools_allowed, base_registry=base_registry if base_registry is not None else ToolRegistry())
    # The cap source goes on THIS scenario's registry, never on the shared base registry: the base
    # outlives the run and would carry one scenario's manager (and window) into the next.
    tool_registry.set_result_size_cap(ctx_manager.result_cap_chars)

    # J3: bind the store-backed verbs (load_document / chunk / tool_result_get / web verbs) onto this
    # per-scenario registry so they hit bench_store — the SAME store the cruncher reads THROUGH on a
    # grant. Without this, load_document would mint its handle in its own private default ContentStore
    # and a cross-agent grant_handles=[H] would resolve to nothing (the cruncher path is then silently
    # unreachable from the bench). rebind_global only touches tools already present, never adds a held-
    # back capability. Mirrors cli/start_cmd.py:317-329.
    from localharness.tools.builtin import bind_agent_store_tools
    bind_agent_store_tools(tool_registry, bench_store)

    # PermissionEvaluator is stateless; constructor takes no args. (Plan 12-04
    # Rule 3 fix — the prior `from_config(agent_config)` referenced a method
    # that does not exist on PermissionEvaluator and would have crashed at
    # runtime. The evaluator reads deny_patterns from the config object passed
    # to `evaluate(...)` at call time, not at construction.)
    # Defined before the `agent` block below so the real subagent runner can capture it.
    perm_evaluator = PermissionEvaluator()

    # v0.14 permission spine: bench pins `unattended` (PRD §3.4, critic finding 7). There is
    # nobody to ask here, and bench scenarios legitimately run `rm` and `chmod` — under any
    # asking mode every such call would fail closed and the scores would move, which would make
    # the gate look like a capability regression instead of a permission change. `unattended`
    # is today's pre-gate behaviour named honestly: the DENY tier still holds, every ASK
    # becomes ALLOW, and `asker=None` guarantees no bench run can ever block on a human.
    flow_dir = Path(tempfile.mkdtemp(prefix="bench-flow-")) if scenario.task_flow else None
    plugin_result = plugin_tmp = None
    loop = None
    try:
        bench_gate = PermissionGate(
            boundary=Path.cwd(),
            workspace=Path.cwd(),
            grants=GrantStore(),
            mode=BENCH_PERMISSION_MODE,
            asker=None,
            channel_name="bench",
            has_review_surface=False,
            # AgentLoop hands its own agent's deny tier in on every check; this is the fallback for
            # anything else that consults the gate, so the DENY tier can never be skipped.
            deny=deny_fn_from(perm_evaluator, getattr(agent_config, "permissions", None)),
            settings=settings_from(getattr(agent_config, "permissions", None)),
            bus=bus,
            state_dirs=(flow_dir,) if flow_dir is not None else (),
        )

        # SUBAGENT-05 / J3: register the REAL delegation runner when 'agent' is in tools_allowed, built via
        # the SAME module-level seam the live start path uses (make_explore_agent_runner) so the bench
        # exercises PRODUCTION routing — crucially including the cruncher. The factory routes by agent_id:
        # 'cruncher' -> dispatch_cruncher_subagent (faithful over-window reduce), 'explore' -> Explore, etc.
        # The child runs a real AgentLoop on the SAME bus, so its Actions are counted (real delegation =>
        # tool_call_count >= 2). parent_store=bench_store is the grant keystone: when the model delegates
        # with grant_handles=[H], the child reads ONLY H through bench_store (where load_document retained
        # it). PRIOR BUG: the bench hard-routed EVERY agent() to Explore (agent_id ignored), so a scored
        # agent('cruncher') scenario silently ran Explore and the cruncher was UNREACHABLE from the bench —
        # every "faithful over-window" claim rested on mocked unit tests with no scored regression signal.
        _agent_runner = None
        if "agent" in scenario.tools_allowed or scenario.task_flow:
            from localharness.agent.subagent import make_explore_agent_runner
            from localharness.config.paths import global_config_dir
            from localharness.tools.builtin.agent_tool import AgentTool, BUILTIN_AGENT_NAMES

            # No load_agent is wired here, so only the built-ins resolve.
            _bench_agents = list(BUILTIN_AGENT_NAMES)
            _agent_runner = make_explore_agent_runner(
                llm=llm_client,
                gate=bench_gate,
                bus=bus,
                base_registry=base_registry,
                permission_evaluator=perm_evaluator,
                # session_id is fixed for a bench run (no per-turn re-keying), so a constant getter matches
                # the live path's late-read lambda without a not-yet-built loop reference.
                get_parent_session_id=lambda: session_id,
                # Children inherit the bench's exact /tokenize counter + the scenario's declared window
                # (FIX 2: already clamped to the org ceiling above) so the cruncher's chunk sizing
                # (_cruncher_chunk_chars) tracks the REAL served window, not an aspirational one.
                token_counter=token_counter,
                window=lambda: effective_max_context_tokens,
                spine=lambda: spine_block(flow) if flow is not None else "",
                depth=0,
                available_agents=_bench_agents,
                parent_store=bench_store,
                # cruncher exec policy (default off): the faithful reduce never needs host exec.
                cruncher_config=agent_config.cruncher,
                # Amendment #3: bench resolves the GLOBAL dir explicitly — a sibling worktree's
                # .localharness/ must never steer a bench run.
                config_dir=global_config_dir(),
                state_dir=flow_dir,
            )
            if "agent" in scenario.tools_allowed:
                tool_registry._tools["global"]["agent"] = AgentTool(
                    agent_runner=_agent_runner, available_agents=_bench_agents, result_origin=tool_registry.result_origin)
                tool_registry._schemas["agent"] = tool_registry._tools["global"]["agent"].info()

        # EVAL-01 / MEMP-05 (B1): memory ONLY for the seeded scenarios, keyed by scenario.name, built
        # through the plan builder + plugin lifecycle under the loop's own agent_id (agent_config.name)
        # so the slot's context resolves the seeded facts. Every other scenario: no plugin machinery,
        # no memory, no agents/ dir.
        seeds = _MEMORY_SEEDS.get(scenario.name)
        if seeds is not None:
            plugin_result, plugin_tmp = await _start_bench_memory(
                agent_config, scenario, seeds, bus=bus, llm_client=llm_client,
                tool_registry=tool_registry, session_id=session_id,
                context_tokens=effective_max_context_tokens)

        flow = None
        if flow_dir is not None:
            emit = lambda unit, state, commands, tail: log.info("bench flow %s: %s", unit, state)  # noqa: E731
            docs = Docs(flow_dir, False, agent_config.name, flow_dir / "scratch")
            flow = TaskFlow(
                panel=Panel.build(_agent_runner.run_config_child, agent_config.task_flow, emit=emit, docs=docs)[0],
                emit=emit, docs=docs, turn_evidence=lambda: loop.turn_evidence(), messages=lambda: loop.messages(),
                just_compacted=lambda: loop.just_compacted())
        holds_task = flow is not None and "task" in scenario.tools_allowed
        if holds_task:
            from localharness.tools.builtin.task_tool import TaskTool
            tool_registry._tools["global"]["task"] = TaskTool(flow)
            tool_registry._schemas["task"] = tool_registry._tools["global"]["task"].info()
        try:
            loop = AgentLoop(
                config=agent_config,
                llm=llm_client,
                bus=bus,
                context_manager=ctx_manager,
                tool_registry=tool_registry,
                permission_evaluator=perm_evaluator,
                gate=bench_gate,
                memory_slot=plugin_result.slot if plugin_result is not None else None,
                kill_file_path=None,
                compact_md_path=COMPACT_DISABLED,  # no prior-session context; see the pipeline above
                # Without this the loop's per-turn session setter would overwrite the manager's
                # stable run id with a fresh per-turn uuid.
                session_id=session_id,
                reply_panel=None if flow is None else flow.panel,
                request_note=flow.note if holds_task else None,
            )
        except TypeError as e:
            raise RuntimeError(
                f"AgentLoop construction failed in bench runner. "
                f"The current AgentLoop signature in src/localharness/agent/loop.py has changed — "
                f"update _build_agent_loop to match. Required positional args: "
                f"(config, llm, bus, context_manager, tool_registry, permission_evaluator). "
                f"Original error: {e!r}"
            ) from e
    except BaseException:
        await _stop_bench_memory(plugin_result, plugin_tmp)
        if flow_dir is not None:
            shutil.rmtree(flow_dir, ignore_errors=True)
        raise
    if plugin_result is not None:  # execute_one_run's finally stops these (#43: no hung aiosqlite)
        loop._plugin_result, loop._plugin_tmp = plugin_result, plugin_tmp
    if flow_dir is not None:
        loop._flow_dir, loop._flow = flow_dir, flow
    return loop


async def _stop_bench_memory(result: Any, tmp: Any) -> None:
    """Stop the bench's plugins and remove its throwaway dir; both no-ops when unset."""
    if result is not None:
        from localharness.plugins.lifecycle import stop_plugins
        await stop_plugins(result)
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)


def _render_prompt(prompt: str) -> str:
    """Substitute scenario-prompt placeholders. `{FIXTURES}` -> absolute path of bench/fixtures, so a
    scenario can hand load_document a real absolute path to a committed over-window fixture (the tool
    requires an absolute path). bench/ is resolved relative to the repo-root cwd — the same assumption
    the categories loader already makes (schema.py). as_posix() form: this text is model-visible, and
    tools accept forward slashes on Windows too, so the path stays separator-stable cross-platform.
    No-op when the token is absent."""
    if "{FIXTURES}" in prompt:
        return prompt.replace("{FIXTURES}", Path("bench/fixtures").resolve().as_posix())
    return prompt


async def _run_loop(loop: Any, prompt: str, on_token: Callable) -> None:
    """Invoke the agentic loop on the given prompt. Wraps the per-loop entry method.

    The loop's public entry method is `run_turn(task, on_token=...)` in current
    LocalHarness. If it diverges, update this shim only.
    """
    if hasattr(loop, "run_turn"):
        await loop.run_turn(task=prompt, on_token=on_token)
    elif callable(loop):
        await loop(prompt)
    else:
        raise RuntimeError(f"AgentLoop {loop!r} exposes no run_turn() entry point.")


async def _run_prompt(loop: Any, prompt: str, on_token: Callable) -> None:
    """Every prompt goes to the model as one request turn; a task-flow scenario's flow then ends that turn."""
    from localharness.orchestrator.task_flow.verbs import turn_end

    await _run_loop(loop, prompt, on_token)
    if (flow := getattr(loop, "__dict__", {}).get("_flow")) is not None:
        turn_end(flow)


def _task_docs_missing(flow: Any, docs: dict[str, str]) -> int:
    """How many named docs the run's own task calls did not leave in the flow folder, or left without a match."""
    from localharness.orchestrator.task_flow.filer import SESSION_DOCS, _SPINE, Refused, Spine, _harness_tasks

    def text(name: str) -> str | None:
        try:
            if name in SESSION_DOCS:
                return flow.docs.read_session(name)
            if match := _SPINE.fullmatch(name):
                spine = Spine.carried(flow.docs, None, int(match[1]), _harness_tasks(flow.docs) / name, None, None)
                got = spine and spine.read()
                return got and got[0]
        except (Refused, OSError):
            return None
        return None

    def found(name: str, pattern: str) -> bool:
        try:
            return bool((got := text(name)) and re.search(pattern, got))
        except re.error:
            return False

    if flow is None:
        return len(docs)
    return sum(not found(name, pattern) for name, pattern in docs.items())


# -------------------------------------------------------------------------
# Sequential sampling driver
# -------------------------------------------------------------------------

async def accumulate_runs(
    scen: ScenarioSpec,
    model: str,
    results_root: Path,
    llm_client_factory: Callable[[ScenarioSpec], Any],
    timestamp_fn: Callable[[], str] = _timestamp_now,
    min_runs_override: Optional[int] = None,
    max_runs_override: Optional[int] = None,
    agent_config: Any = None,
) -> tuple[list[ScenarioCompleted], str]:
    """Run scen repeatedly until should_stop says converged or max_runs hit.

    Returns (samples, stop_reason). stop_reason is the second element of should_stop's
    last return — caller can derive `stable` (converged or max_runs_hit-with-converged
    substring → True; max_runs_hit-without-converged → False).
    """
    samples: list[ScenarioCompleted] = []
    min_r = min_runs_override if min_runs_override is not None else scen.min_runs
    max_r = max_runs_override if max_runs_override is not None else scen.max_runs

    while True:
        timestamp = timestamp_fn()
        run_path = resolve_run_path(results_root, model, scen.name, timestamp)
        client = llm_client_factory(scen)
        result = await execute_one_run(scen, model, run_path, client, agent_config=agent_config)
        samples.append(result)
        stop, reason = should_stop(samples, scen.tolerance, min_r, max_r)
        if stop:
            return (samples, reason)


# -------------------------------------------------------------------------
# Re-export the top-level orchestrator entrypoint.
#
# `run_bench` is implemented in localharness.bench.orchestrator so the
# orchestration layer is decoupled from the per-run execution primitives in
# this module. We re-bind it here because the CLI (and its unit tests) drive
# bench execution via `localharness.bench.runner.run_bench` — keeping the
# import path stable lets monkeypatch.setattr work as expected.
# -------------------------------------------------------------------------

def __getattr__(name: str):  # PEP 562 — lazy attribute lookup
    if name == "run_bench":
        from localharness.bench.orchestrator import run_bench as _run_bench
        return _run_bench
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
