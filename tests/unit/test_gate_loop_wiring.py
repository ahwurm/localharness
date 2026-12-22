"""The gate is REACHABLE: every tool call of every agent goes through it (PRD §3.1).

A green test on `PermissionGate` in isolation proves nothing about the harness — the failure
this phase exists to remove is a gate nothing calls. So these tests drive the real `AgentLoop`
with the suite's fake LLM client and assert on what the MODEL saw: a denied observation it can
re-plan against, an approval that reaches the tool, and a grant that makes the second call
silent.
"""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from localharness.agent.context import BUDGET_NOTE_PREFIX, ContextManager
from localharness.agent.gate import DENIED_OBSERVATION_PREFIX, GATE_ERROR_REASON, PermissionGate
from localharness.agent.gate_types import DEFAULT_MODE, REVIEW_NO_CARD_REASON, Decision, PermissionRequest
from localharness.agent.loop import AgentLoop, Session
from localharness.agent.permissions import PermissionEvaluator
from localharness.config.grants import GrantStore
from localharness.config.models import AgentConfig, ToolConfig
from localharness.core.events import Action, Escalation, Observation, PermissionAsked, PermissionResolved, PermissionStaged, TurnFailed
from localharness.core.masking import Masker
from localharness.tools import Tool, ToolRegistry, ToolResult, ToolSchema
from tests.conftest import FakeLLMResponse, FakeToolCall, MockLLMClient
from tests.unit.test_registry import _mcp_tool


class _Shell(Tool):
    """Stands in for `bash_exec`: same name, same parameter, so the verdict classifies it the
    way it classifies the real one. Records every command it was actually asked to run."""

    timeout_s: float = 11.0

    def __init__(self) -> None:
        super().__init__()
        self.ran: list[str] = []

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="bash_exec",
            description="Run a shell command.",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            group="shell",
            ingest="none", host="dangerous", gate_family="shell",  # what the real bash_exec declares
        )

    async def _execute(self, **kwargs: Any) -> ToolResult:
        self.ran.append(kwargs.get("command", ""))
        return self.ok("ran")


async def _registry(tool: Tool) -> ToolRegistry:
    registry = ToolRegistry()
    await registry.register(tool, scope="global")
    return registry


def _gate(tmp_path: Path, workspace: Path, **kw) -> PermissionGate:
    """The gate every test in this file wires into the loop, started in GUARDED.

    ``mode`` is pinned rather than left to :data:`DEFAULT_MODE`: v0.14.1 moved the default to
    ``auto`` (owner ruling 2026-09-11), which asks about almost nothing and remembers nothing.
    These tests are about the GUARDED ask path being reachable from a real ``AgentLoop`` — that
    a question reaches a human, that the answer reaches the tool, that a grant makes the second
    call silent — so the mode that asks is the one they have to run in.
    """
    return kw.pop("cls", PermissionGate)(
        boundary=kw.pop("boundary", workspace),
        workspace=workspace,
        grants=kw.pop("grants", GrantStore(tmp_path / "grants.yaml")),
        channel_name="test",
        mode=kw.pop("mode", "guarded"),
        **kw,
    )


def _loop(bus, registry, gate=None, **kw) -> AgentLoop:
    return AgentLoop(
        config=AgentConfig(name="test-agent", role="Test agent."),
        llm=kw.pop("llm"),
        bus=bus,
        context_manager=ContextManager(),
        tool_registry=registry,
        permission_evaluator=PermissionEvaluator(),
        gate=gate,
    )


def _plan(*commands: str) -> list[FakeLLMResponse]:
    """One tool call per turn step, then a final answer."""
    return [
        FakeLLMResponse(
            content=None,
            tool_calls=[FakeToolCall(id=f"tc-{i}", name="bash_exec", arguments={"command": c})],
        )
        for i, c in enumerate(commands)
    ] + [FakeLLMResponse(content="Done.")]


# --------------------------------------------------------------- ask reaches the loop

@pytest.mark.asyncio
async def test_ask_is_awaited_then_remembered_and_the_tool_runs(bus, tmp_path):
    """The end-to-end shape of the spine: ask once, run, never ask again."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    asked: list[PermissionRequest] = []

    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind="allow_always")

    tool = _Shell()
    gate = _gate(tmp_path, workspace, asker=asker, bus=bus)
    registry = await _registry(tool)

    await _loop(bus, registry, gate, llm=MockLLMClient(_plan("cargo build"))).run_turn("t")
    assert len(asked) == 1 and tool.ran == ["cargo build"]

    await _loop(bus, registry, gate, llm=MockLLMClient(_plan("cargo build"))).run_turn("t")
    assert len(asked) == 1, "the grant was written but the second call still asked"
    assert tool.ran == ["cargo build", "cargo build"]

    assert [e.decision for e in bus.history(event_types=[PermissionResolved])] == ["allow_always"]
    assert len(bus.history(event_types=[PermissionAsked])) == 1


@pytest.mark.asyncio
async def test_the_asker_sees_the_tool_timeout(bus, tmp_path):
    """PRD §3.5: the wait derives from the tool's own timeout, so the loop must supply it."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    seen: list[float | None] = []

    class _Recording(PermissionGate):
        def _timeout_s(self, tool_timeout_s):
            seen.append(tool_timeout_s)
            return super()._timeout_s(tool_timeout_s)

    async def asker(request: PermissionRequest) -> Decision:
        return Decision(kind="allow_once")

    gate = _Recording(
        boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "g.yaml"),
        asker=asker, channel_name="test", bus=bus, mode="guarded",
    )
    await _loop(
        bus, await _registry(_Shell()), gate, llm=MockLLMClient(_plan("cargo build"))
    ).run_turn("t")
    assert seen == [11.0]


# ------------------------------------------------------------------- fail closed

@pytest.mark.asyncio
async def test_no_asker_denies_and_the_model_is_told_why(bus, tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    tool = _Shell()
    gate = _gate(tmp_path, workspace, asker=None, bus=bus)
    loop = _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_plan("cargo build")))
    await loop.run_turn("t")

    assert tool.ran == [], "a call nobody approved reached the tool"
    observations = [
        e for e in bus.history() if getattr(e, "observation_type", None) == "tool_result"
    ]
    assert observations and "cannot ask" in (observations[0].error or "")


@pytest.mark.asyncio
async def test_read_only_mode_text_reaches_the_model(bus, tmp_path):
    """PRD §3.4: a soft deny the model can re-plan against, not an error code."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    tool = _Shell()
    gate = _gate(tmp_path, workspace, mode="read-only", asker=None, bus=bus)
    await _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_plan("cargo build"))).run_turn("t")

    assert tool.ran == []
    observations = [
        e for e in bus.history() if getattr(e, "observation_type", None) == "tool_result"
    ]
    assert observations and "not permitted in read-only mode" in (observations[0].error or "")


@pytest.mark.asyncio
async def test_a_loop_built_without_a_gate_still_has_one(bus, tmp_path, monkeypatch):
    """CONTRACTS A4: nothing runs ungated because a call site forgot."""
    monkeypatch.chdir(tmp_path)
    loop = _loop(bus, await _registry(_Shell()), None, llm=MockLLMClient(_plan("x")))
    assert loop.gate is not None
    assert loop.gate.asker is None, "a default gate must never be able to approve anything"
    assert loop.gate.mode == DEFAULT_MODE, "the fallback gate invented a mode of its own"


# --------------------------------------------------------------------- subagents

@pytest.mark.asyncio
async def test_subagent_dispatch_shares_the_parent_gate(bus, tmp_path):
    """PRD §3.4: "subagents inherit the parent session's channel and mode" — one object, so a
    /mode switch and a fresh grant reach a running child."""
    import inspect

    from localharness.agent import subagent

    workspace = tmp_path / "project"
    workspace.mkdir()
    gate = _gate(tmp_path, workspace, asker=None, bus=bus)

    captured: dict[str, Any] = {}

    # The dispatchers import AgentLoop lazily inside the function body, so patch the class in
    # its home module and record what the child was built with.
    import localharness.agent.loop as loop_module

    class _Capture(loop_module.AgentLoop):
        def __init__(self, *a, **kw):
            captured["gate"] = kw.get("gate")
            super().__init__(*a, **kw)

        async def run_turn(self, task, **kw):
            return "child done"

    monkey = pytest.MonkeyPatch()
    monkey.setattr(loop_module, "AgentLoop", _Capture)
    try:
        await subagent.dispatch_explore_subagent(
            "look",
            llm=MockLLMClient([FakeLLMResponse(content="done")]),
            bus=bus,
            base_registry=ToolRegistry(),
            parent_session_id="s",
            permission_evaluator=PermissionEvaluator(),
            gate=gate,
        )
    finally:
        monkey.undo()
    assert captured["gate"] is gate
    assert inspect.signature(subagent.dispatch_explore_subagent).parameters["gate"]


# ------------------------------------------------- one call, one prompt (defect D1)

@pytest.mark.asyncio
async def test_a_two_class_command_asks_once_and_runs_in_the_same_call(bus, tmp_path):
    """Verification A defect D1, at the level the human feels it.

    `mkdir -p <outside>/y && touch <outside>/y/f` raises four asks (two first-exposure commands,
    two directories outside the boundary). PRD §7 wants ONE question, the tool running in that
    same iteration, and the identical call never asking again.
    """
    workspace = tmp_path / "project"
    workspace.mkdir()
    outside = (tmp_path / "outside").resolve()
    command = f"mkdir -p {outside}/y ; touch {outside}/y/f"
    asked: list[PermissionRequest] = []

    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind="allow_always")

    tool = _Shell()
    grants = GrantStore(tmp_path / "grants.yaml")
    gate = _gate(tmp_path, workspace, asker=asker, grants=grants, bus=bus)
    registry = await _registry(tool)

    await _loop(bus, registry, gate, llm=MockLLMClient(_plan(command))).run_turn("t")
    assert len(asked) == 1, f"one call must raise one question, got {[r.display for r in asked]}"
    assert tool.ran == [command], "the approved call must run in the same iteration"
    assert len(asked[0].grant_keys) >= 3
    assert {k for klass, k in asked[0].grant_keys if klass == "shell-unfamiliar"} == {"mkdir", "touch"}
    for klass, key in asked[0].grant_keys:
        assert grants.lookup(workspace, klass, key) is not None, f"no grant written for {klass} {key}"

    await _loop(bus, registry, gate, llm=MockLLMClient(_plan(command))).run_turn("t")
    assert len(asked) == 1, "the grants were written but the identical call asked again"
    assert tool.ran == [command, command]


# ------------------------------------ an unreadable tool schema asks, never allows (R4)

class _Reader(Tool):
    """A read-tier tool by its own schema — so if the schema is readable, it is ALLOWed."""

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="peek",
            description="Read something.",
            parameters={"type": "object", "properties": {}, "required": []},
            group="fs.read",
            gate_family="allow", ingest="none", host="safe",
        )

    async def _execute(self, **kwargs: Any) -> ToolResult:
        return self.ok("peeked")


def _call_peek() -> list[FakeLLMResponse]:
    return [
        FakeLLMResponse(content=None, tool_calls=[FakeToolCall(id="tc-0", name="peek", arguments={})]),
        FakeLLMResponse(content="Done."),
    ]


@pytest.mark.asyncio
async def test_a_readable_schema_keeps_a_read_tier_tool_silent(bus, tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    asked: list[PermissionRequest] = []

    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind="allow_once")

    gate = _gate(tmp_path, workspace, asker=asker, bus=bus)
    await _loop(bus, await _registry(_Reader()), gate, llm=MockLLMClient(_call_peek())).run_turn("t")
    assert asked == []


@pytest.mark.asyncio
async def test_a_registry_whose_lookup_raises_makes_the_call_ask(bus, tmp_path, caplog):
    """R4: `_tool_facts` swallowed the exception and returned a NEUTRAL `ToolMeta`, which landed
    the call in the ALLOW tier — the one place a tool nobody can describe must not go.

    Same tool as the test above, same schema; only the lookup is broken, and the verdict flips
    from silent to asking.
    """
    import logging

    workspace = tmp_path / "project"
    workspace.mkdir()
    registry = await _registry(_Reader())

    def _boom(*args, **kwargs):
        raise RuntimeError("registry is confused")

    registry.lookup_tool = _boom  # type: ignore[method-assign]

    asked: list[PermissionRequest] = []

    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind="allow_once")

    gate = _gate(tmp_path, workspace, asker=asker, bus=bus)
    with caplog.at_level(logging.WARNING):
        await _loop(bus, registry, gate, llm=MockLLMClient(_call_peek())).run_turn("t")

    assert len(asked) == 1, "an unreadable schema must reach a human, not the allow tier"
    assert (asked[0].klass, asked[0].key) == ("tool-unfamiliar", "peek")
    assert any("could not read the schema" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_gate_that_raises_produces_a_denied_observation(bus, tmp_path):
    """The gate is injected, so the loop cannot assume it never raises.

    A permission bug must cost one tool call, not the whole turn — so the call site denies with
    the same sentence the model can re-plan against.
    """
    workspace = tmp_path / "project"
    workspace.mkdir()

    class _Exploding(PermissionGate):
        async def check(self, *args, **kwargs):
            raise RuntimeError("boom")

    tool = _Shell()
    gate = _Exploding(
        boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "g.yaml"),
        asker=None, channel_name="test", bus=bus,
    )
    summary = await _loop(
        bus, await _registry(tool), gate, llm=MockLLMClient(_plan("cargo build"))
    ).run_turn("t")

    assert tool.ran == [], "a call the gate could not decide reached the tool"
    observations = [
        e for e in bus.history() if getattr(e, "observation_type", None) == "tool_result"
    ]
    assert observations and GATE_ERROR_REASON in (observations[0].error or "")
    assert summary is not None, "the turn survived the permission bug"


@pytest.mark.asyncio
async def test_the_loop_hands_the_gate_the_tool_calls_own_id(bus, tmp_path):
    """`request.call_id` is only useful if the real loop supplies it (the ACP adapter pairs its
    dialog with a `tool_call` the client already knows — `_plan` numbers them `tc-0`, `tc-1`)."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    asked: list[PermissionRequest] = []

    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind="allow_once")

    gate = _gate(tmp_path, workspace, asker=asker, bus=bus)
    await _loop(
        bus, await _registry(_Shell()), gate, llm=MockLLMClient(_plan("cargo build"))
    ).run_turn("t")

    assert [r.call_id for r in asked] == ["tc-0"]
    assert [r.agent_id for r in asked] == ["test-agent"]


# ------------------------------------------------------- a denied call is not an action

@pytest.mark.asyncio
async def test_a_denied_call_does_not_count_as_an_action_taken(bus, tmp_path):
    """`actions_taken` used to increment BEFORE the gate, so a call nobody approved spent the
    task's action budget and showed up in the "completed N tool calls" line."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    tool = _Shell()
    gate = _gate(tmp_path, workspace, asker=None, bus=bus)  # cannot ask → every ASK denies
    loop = _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_plan("cargo build")))
    session = Session(agent_id="test-agent", session_id="s", messages=[])

    await loop._execute_loop(session, "t", None)
    assert tool.ran == []
    assert session.actions_taken == 0


@pytest.mark.asyncio
async def test_an_allowed_call_still_counts(bus, tmp_path):
    """The other half: the counter has to keep counting the calls that did run."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    tool = _Shell()

    async def asker(request: PermissionRequest) -> Decision:
        return Decision(kind="allow_once")

    gate = _gate(tmp_path, workspace, asker=asker, bus=bus)
    loop = _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_plan("cargo build")))
    session = Session(agent_id="test-agent", session_id="s", messages=[])

    await loop._execute_loop(session, "t", None)
    assert tool.ran == ["cargo build"]
    assert session.actions_taken == 1


@pytest.mark.asyncio
async def test_step_excludes_denied_calls_from_tool_calls_executed(bus, tmp_path):
    """`step()` counted the denied branch as executed, so a step whose every call was refused
    reported the same number as one where every call ran."""
    workspace = tmp_path / "project"
    workspace.mkdir()
    tool = _Shell()
    gate = _gate(tmp_path, workspace, asker=None, bus=bus)
    loop = _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_plan("cargo build")))
    session = Session(agent_id="test-agent", session_id="s", messages=[])
    session.push({"role": "user", "content": "t"})

    result = await loop.step(session)
    assert result.action == "tool_calls"
    assert result.tool_calls_executed == 0
    assert session.actions_taken == 0
    assert tool.ran == []


# ------------------------------------------- a call the agent cannot make is refused before the gate

class _Counting(PermissionGate):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.checked: list[str] = []

    async def check(self, tool_name, *a, **kw):
        self.checked.append(tool_name)
        return await super().check(tool_name, *a, **kw)


class _CountingRegistry(ToolRegistry):
    def __init__(self):
        super().__init__()
        self.dispatched: list[str] = []

    async def dispatch(self, name, *a, **kw):
        self.dispatched.append(name)
        return await super().dispatch(name, *a, **kw)


class _Named(Tool):
    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name

    def info(self) -> ToolSchema:
        return ToolSchema(
            name=self._name, description="Read something.",
            parameters={"type": "object", "properties": {}, "required": []},
            group="fs.read", gate_family="allow", ingest="none", host="safe",
        )

    async def _execute(self, **kwargs: Any) -> ToolResult:
        return self.ok("named")


_SITES = ["turn", "step"]


async def _both(cls=_CountingRegistry):
    registry, shell = cls(), _Shell()
    await registry.register(shell, scope="global")
    await registry.register(_Reader(), scope="global")
    return registry, shell


def _asker(asked: list, kind: str):
    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind=kind)

    return asker


def _call(name: str, **arguments) -> list[FakeLLMResponse]:
    return _calls((name, arguments))


def _calls(*pairs: tuple[str, dict]) -> list[FakeLLMResponse]:
    return [
        FakeLLMResponse(content=None, tool_calls=[
            FakeToolCall(id=f"tc-{i}", name=name, arguments=arguments) for i, (name, arguments) in enumerate(pairs)
        ]),
        FakeLLMResponse(content="Done."),
    ]


async def _rig(
    bus, tmp_path, calls, *, tools=None, extra=None, mode="guarded", answer="allow_once", cls=_CountingRegistry,
    wrap=None, name="brief",
):
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    registry, shell = await _both(cls)
    if extra:
        tool, kw = extra()
        await registry.register(tool, **kw)
        if kw["scope"] == "mcp":
            registry.own("mcp-ctx", "mcp/ctx")
    if wrap:
        registry = wrap(registry)
    asked: list[PermissionRequest] = []
    grants = GrantStore(tmp_path / "grants.yaml")
    gate = _gate(
        tmp_path, workspace, cls=_Counting, mode=mode, grants=grants, bus=bus,
        asker=_asker(asked, answer) if answer else None,
    )
    loop = AgentLoop(
        config=AgentConfig(name=name, role="Test agent.", tools=tools or ToolConfig()),
        llm=MockLLMClient(calls), bus=bus, context_manager=ContextManager(), tool_registry=registry,
        permission_evaluator=PermissionEvaluator(), gate=gate,
    )
    marks: list[str] = []
    loop._mark_instruction_calls = lambda tool_call: marks.append(tool_call.name)
    return SimpleNamespace(
        loop=loop, gate=gate, registry=registry, shell=shell, asked=asked, marks=marks, grants=grants,
        workspace=workspace,
    )


async def _drive(site, loop):
    session = Session(agent_id=loop._config.name, session_id="s", messages=[])
    if site == "turn":
        await loop._execute_loop(session, "t", None)
    else:
        session.push({"role": "user", "content": "t"})
        session.step_result = await loop.step(session)
    return session


def _told(session) -> list[str]:
    return [m["content"] for m in session.messages if m.get("role") == "tool"]


def _model_text(session) -> list[str]:
    return [t.split(BUDGET_NOTE_PREFIX)[0] for t in _told(session)]


def _executed(site, session, count: int) -> None:
    if site == "step":
        assert session.step_result.action == "tool_calls" and session.step_result.tool_calls_executed == count


def _is_refused_before_the_gate(rig, session, site):
    assert rig.gate.checked == [] and rig.asked == []
    assert rig.registry.dispatched == [] and rig.marks == []
    assert session.actions_taken == 0 and rig.shell.ran == []
    _executed(site, session, 0)


def _not_permitted(name: str) -> str:
    return f"[tool error] Tool '{name}' exists but is not permitted for agent 'brief'"


_ROOT_CASES = {
    "not_listed": (ToolConfig(inherit=[], add=["peek"]), "bash_exec", None),
    "denied": (ToolConfig(deny=["bash_exec"]), "bash_exec", None),
    "another_agents_tool": (
        ToolConfig(), "rival_only", lambda: (_Named("rival_only"), {"scope": "agent", "agent_id": "rival"})),
    "another_divisions_tool": (
        ToolConfig(), "elsewhere_only",
        lambda: (_Named("elsewhere_only"), {"scope": "division", "division_id": "elsewhere"})),
    "another_servers_mcp_tool": (ToolConfig(), "ctx__a", lambda: (_mcp_tool(), {"scope": "mcp"})),
}
_NOT_LISTED = _ROOT_CASES["not_listed"][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
@pytest.mark.parametrize("case", _ROOT_CASES)
async def test_a_root_that_does_not_hold_the_tool_is_refused_with_todays_line_and_the_gate_is_not_asked(
    bus, tmp_path, site, case,
):
    cfg, name, extra = _ROOT_CASES[case]
    rig = await _rig(bus, tmp_path, _call(name, command="cargo build"), tools=cfg, extra=extra, answer="allow_always")
    session = await _drive(site, rig.loop)

    _is_refused_before_the_gate(rig, session, site)
    (text,) = _model_text(session)
    if case == "another_servers_mcp_tool":
        refused = await ToolRegistry.dispatch(rig.registry, name, {}, "brief", "", cfg)
        assert text.startswith("[tool error] Unknown tool 'ctx__a'.") and text == f"[tool error] {refused.error}"
    else:
        assert text == _not_permitted(name)


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_a_name_nothing_answers_to_is_refused_with_the_unknown_line_and_the_gate_is_not_asked(
    bus, tmp_path, site,
):
    rig = await _rig(bus, tmp_path, _call("Bash", command="cargo build"), answer="allow_always")
    session = await _drive(site, rig.loop)

    _is_refused_before_the_gate(rig, session, site)
    assert _model_text(session) == ["[tool error] Unknown tool 'Bash'. Did you mean: bash_exec?"]


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_a_childs_registry_refuses_a_tool_outside_its_list_before_the_gate(bus, tmp_path, site):
    calls = _calls(("bash_exec", {"command": "cargo build"}), ("peek", {}))
    rig = await _rig(
        bus, tmp_path, calls, tools=ToolConfig(add=["peek"]),
        wrap=lambda base: type(base).from_allowed(["peek"], base_registry=base),
    )
    session = await _drive(site, rig.loop)

    assert rig.gate.checked == ["peek"] and rig.asked == []
    assert rig.registry.dispatched == ["peek"] and rig.marks == ["peek"] and rig.shell.ran == []
    assert session.actions_taken == 1
    _executed(site, session, 1)
    assert _model_text(session) == ["[tool error] Unknown tool 'bash_exec'. Callable tools: peek.", "peeked"]


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
@pytest.mark.parametrize("mode", ["guarded", "auto", "trusted", "read-only", "unattended"])
async def test_a_refused_call_asks_nobody_stores_nothing_and_stages_nothing_in_every_mode(
    bus, tmp_path, site, mode,
):
    rig = await _rig(
        bus, tmp_path, _call("bash_exec", command="cargo build"), tools=_NOT_LISTED, mode=mode, answer="allow_always",
    )
    session = await _drive(site, rig.loop)

    _is_refused_before_the_gate(rig, session, site)
    assert bus.history(event_types=[PermissionAsked, PermissionStaged, PermissionResolved]) == []
    assert not (tmp_path / "grants.yaml").exists()
    assert _model_text(session) == [_not_permitted("bash_exec")]


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
@pytest.mark.parametrize("mode", ["guarded", "unattended"])
async def test_a_call_the_agent_holds_is_asked_counted_and_run_as_before(bus, tmp_path, site, mode):
    rig = await _rig(
        bus, tmp_path, _call("bash_exec", command="cargo build"), mode=mode,
        answer="allow_always" if mode == "guarded" else None,
    )
    session = await _drive(site, rig.loop)

    assert rig.gate.checked == ["bash_exec"]
    if mode == "guarded":
        assert len(rig.asked) == 1
        for klass, key in rig.asked[0].grant_keys:
            assert rig.grants.lookup(rig.workspace, klass, key) is not None
    else:
        assert rig.asked == []
    assert rig.registry.dispatched == ["bash_exec"] and rig.marks == ["bash_exec"]
    assert rig.shell.ran == ["cargo build"] and session.actions_taken == 1
    _executed(site, session, 1)
    assert _model_text(session) == ["ran"]


class _RefusalRaises(_CountingRegistry):
    def refusal(self, *args):
        raise RuntimeError("boom")


class _NoRefusal(_CountingRegistry):
    refusal = None


class _RefusalIsAString(_CountingRegistry):
    def refusal(self, *args):
        return "refused"


class _RefusalSaysSuccess(_CountingRegistry):
    def refusal(self, *args):
        return ToolResult(output="ok")


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
@pytest.mark.parametrize("cls", [_RefusalRaises, _NoRefusal, _RefusalIsAString, _RefusalSaysSuccess])
async def test_a_registry_that_cannot_say_still_ends_in_a_refusal_through_the_gate(bus, tmp_path, site, cls):
    rig = await _rig(bus, tmp_path, _call("bash_exec", command="cargo build"), tools=_NOT_LISTED, cls=cls)
    session = await _drive(site, rig.loop)

    assert rig.gate.checked == ["bash_exec"] and len(rig.asked) == 1
    assert rig.registry.dispatched == ["bash_exec"] and rig.marks == ["bash_exec"]
    assert session.actions_taken == 1 and rig.shell.ran == []
    _executed(site, session, 1)
    assert _model_text(session) == [_not_permitted("bash_exec") if site == "turn" else ""]


@pytest.mark.asyncio
async def test_the_person_sees_a_refused_call_and_its_error_on_the_bus(bus, tmp_path):
    rig = await _rig(bus, tmp_path, _call("bash_exec", command="cargo build"), tools=_NOT_LISTED)
    await _drive("turn", rig.loop)

    (action,) = [e for e in bus.history(event_types=[Action]) if e.action_type == "tool_call"]
    assert (action.tool_name, action.tool_call_id) == ("bash_exec", "tc-0")
    (seen,) = [e for e in bus.history(event_types=[Observation]) if e.observation_type == "tool_result"]
    assert seen.output == seen.error == _not_permitted("bash_exec")
    assert bus.history(event_types=[PermissionAsked]) == []


@pytest.mark.asyncio
async def test_the_same_refused_call_repeated_trips_the_stuck_rule(bus, tmp_path):
    again = [
        FakeLLMResponse(content=None, tool_calls=[FakeToolCall(id="tc-1", name="bash_exec", arguments={"command": "x"})])
    ] * 10
    rig = await _rig(bus, tmp_path, again, tools=_NOT_LISTED)
    await rig.loop.run_turn("task")

    assert rig.loop.last_terminated_reason == "stuck"
    assert [e.reason for e in bus.history(event_types=[Escalation])] == ["stuck_detected"]
    assert [e.reason for e in bus.history(event_types=[TurnFailed])] == ["stuck_detected"]
    assert rig.gate.checked == [] and rig.registry.dispatched == []


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_the_refused_text_is_masked_as_a_denials_is(bus, tmp_path, site):
    secret = "cfg-secret-value"
    rig = await _rig(bus, tmp_path, _call(secret))
    masker = Masker()
    masker.add_config([secret])
    rig.registry.set_masker(masker)
    session = await _drive(site, rig.loop)

    assert all(secret not in t for t in _told(session))
    assert _model_text(session)[0].startswith("[tool error] Unknown tool '")
    for seen in bus.history(event_types=[Observation]):
        assert secret not in (seen.output or "") and secret not in (seen.error or "")


# ----------------------------------------------- the first refusal of a tool by an agent is logged once

_ADD_HINT = "; add it to tools.add in the agent's file to allow it"


def _refusals(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "localharness.agent.loop" and "was refused tool" in r.getMessage()]


async def _another(rig, bus, name, calls):
    return AgentLoop(
        config=AgentConfig(name=name, role="Test agent.", tools=_NOT_LISTED),
        llm=MockLLMClient(calls), bus=bus, context_manager=ContextManager(), tool_registry=rig.registry,
        permission_evaluator=PermissionEvaluator(), gate=rig.gate,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_the_first_refusal_of_a_tool_by_an_agent_is_logged_once_at_warning(bus, tmp_path, caplog, site):
    caplog.set_level(logging.WARNING, logger="localharness.agent.loop")
    calls = _calls(("bash_exec", {"command": "one"}), ("bash_exec", {"command": "two"}), ("nothing_here", {}), ("peek", {}))
    rig = await _rig(bus, tmp_path, calls, tools=_NOT_LISTED)
    await _drive(site, rig.loop)

    first, second = _refusals(caplog)
    assert {r.levelno for r in (first, second)} == {logging.WARNING}
    assert "'brief'" in first.getMessage() and "'bash_exec'" in first.getMessage()
    assert first.getMessage().endswith(_ADD_HINT)
    assert "'brief'" in second.getMessage() and "'nothing_here'" in second.getMessage()
    assert "add it to tools.add" not in second.getMessage()
    assert not any("peek" in r.getMessage() for r in _refusals(caplog))
    assert rig.gate.checked == ["peek"]


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_the_logged_name_is_cut_to_64_characters_and_the_arguments_are_never_logged(bus, tmp_path, caplog, site):
    caplog.set_level(logging.DEBUG, logger="localharness.agent.loop")
    rig = await _rig(bus, tmp_path, _call("n" * 200, command="argument-value-never-logged"))
    await _drive(site, rig.loop)

    (record,) = _refusals(caplog)
    assert repr("n" * 64) in record.getMessage() and "n" * 65 not in record.getMessage()
    assert all("argument-value-never-logged" not in f"{r.getMessage()} {r.args}" for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_two_agents_refused_the_same_tool_are_each_logged_once(bus, tmp_path, caplog, site):
    caplog.set_level(logging.WARNING, logger="localharness.agent.loop")
    twice = _calls(("bash_exec", {"command": "one"}), ("bash_exec", {"command": "two"}))
    rig = await _rig(bus, tmp_path, twice, tools=_NOT_LISTED)
    other = await _another(rig, bus, "other", twice)
    await _drive(site, rig.loop)
    await _drive(site, other)

    first, second = _refusals(caplog)
    assert "'brief'" in first.getMessage() and "'other'" in second.getMessage()


@pytest.mark.asyncio
async def test_a_helper_refused_the_same_tool_in_two_runs_of_one_session_is_logged_once(bus, tmp_path, caplog):
    from localharness.agent.subagent import dispatch_config_subagent

    caplog.set_level(logging.WARNING, logger="localharness.agent.loop")
    registry, shell = await _both()
    workspace = tmp_path / "project"
    workspace.mkdir()

    async def run(gate):
        await dispatch_config_subagent(
            "look", agent_config=AgentConfig(name="helper", role="Test helper.", tools=ToolConfig(add=["peek"])),
            llm=MockLLMClient(_call("bash_exec", command="cargo build")), bus=bus, base_registry=registry,
            parent_session_id="parent", permission_evaluator=PermissionEvaluator(), gate=gate,
        )

    gate = _gate(tmp_path, workspace, cls=_Counting, bus=bus, asker=None)
    await run(gate)
    await run(gate)
    (record,) = _refusals(caplog)
    assert "'helper'" in record.getMessage() and "'bash_exec'" in record.getMessage()
    assert gate.checked == [] and shell.ran == []

    await run(_gate(tmp_path, workspace, cls=_Counting, bus=bus, asker=None))
    assert len(_refusals(caplog)) == 2


class _LogMemoryFails:
    def __contains__(self, key):
        raise RuntimeError("boom")


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_a_failure_while_logging_leaves_the_refusal_standing(bus, tmp_path, caplog, site):
    caplog.set_level(logging.WARNING, logger="localharness.agent.loop")
    rig = await _rig(bus, tmp_path, _call("bash_exec", command="cargo build"), tools=_NOT_LISTED)
    rig.gate.refused_logged = _LogMemoryFails()
    session = await _drive(site, rig.loop)

    assert _refusals(caplog) == []
    _is_refused_before_the_gate(rig, session, site)
    assert _model_text(session) == [_not_permitted("bash_exec")]


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
async def test_a_registry_that_raises_is_warned_about_once_per_tool(bus, tmp_path, caplog, site):
    caplog.set_level(logging.WARNING, logger="localharness.agent.loop")
    calls = _calls(("bash_exec", {"command": "one"}), ("bash_exec", {"command": "two"}))
    rig = await _rig(bus, tmp_path, calls, tools=_NOT_LISTED, cls=_RefusalRaises)
    await _drive(site, rig.loop)

    (record,) = [r for r in caplog.records if "against the registry" in r.getMessage()]
    assert "'bash_exec'" in record.getMessage()


_HOSTILE_NAMES = ["a\nWARNING forged record\x1b[31m\x00", "x\r\ny"]


@pytest.mark.asyncio
@pytest.mark.parametrize("site", _SITES)
@pytest.mark.parametrize("name", _HOSTILE_NAMES)
async def test_a_name_with_a_newline_or_control_character_is_refused_and_logged_as_one_record(
    bus, tmp_path, caplog, site, name,
):
    caplog.set_level(logging.WARNING)
    rig = await _rig(bus, tmp_path, _call(name))
    session = await _drive(site, rig.loop)

    _is_refused_before_the_gate(rig, session, site)
    (record,) = _refusals(caplog)
    assert "\n" not in record.getMessage() and "\r" not in record.getMessage() and "\x1b" not in record.getMessage()
    assert repr(name) in record.getMessage()
    assert len(_model_text(session)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [None, 7, ["bash_exec"], {"n": 1}, b"bash_exec"])
async def test_a_name_that_is_not_a_string_ends_refused_without_raising_in_step(bus, tmp_path, name):
    rig = await _rig(bus, tmp_path, _call(name))
    session = await _drive("step", rig.loop)

    assert rig.shell.ran == [] and rig.asked == [] and rig.registry.dispatched == [] and session.actions_taken == 0
    _executed("step", session, 0)
    (text,) = _model_text(session)
    assert text.startswith(("[tool error]", DENIED_OBSERVATION_PREFIX))


# ------------------------------------------------------------ a tool that declares `review`

class _Review(Tool):
    """A stand-in for a tool whose every call waits for the owner: its card line comes from `review_card`."""

    def __init__(self, line: Any = "move [3] to Done") -> None:
        super().__init__()
        self.line, self.ran, self.unshown = line, [], ""

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="move_mail", description="Move one mail.",
            parameters={"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
            group="other", ingest="none", host="safe", gate_family="review", destructive=True,
        )

    def review_card(self, params: dict) -> str | None:
        if isinstance(self.line, Exception):
            raise self.line
        return self.line

    def review_hint(self) -> str:
        return "Turn the review off."

    def review_unshown(self, params: dict) -> str:
        if isinstance(self.unshown, Exception):
            raise self.unshown
        return self.unshown

    async def _execute(self, **kwargs: Any) -> ToolResult:
        self.ran.append(kwargs["n"])
        return self.ok("moved")


def _review_plan(*numbers: int) -> list[FakeLLMResponse]:
    return [FakeLLMResponse(content=None, tool_calls=[FakeToolCall(id=f"tc-{n}", name="move_mail", arguments={"n": n})])
            for n in numbers] + [FakeLLMResponse(content="Done.")]


def _denials(bus) -> list[str]:
    return [e.error or "" for e in bus.history() if getattr(e, "observation_type", None) == "tool_result"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["guarded", "auto", "trusted", "unattended"])
async def test_a_review_call_waits_for_the_asker_in_each_mode_and_one_approval_runs_one_call(bus, tmp_path, mode):
    workspace = tmp_path / "project"
    workspace.mkdir()
    asked: list[PermissionRequest] = []
    answers = iter(["allow_once", "reject_once"])

    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind=next(answers))

    tool = _Review()
    gate = _gate(tmp_path, workspace, mode=mode, asker=asker, bus=bus)
    gate._owner_answers = lambda: True
    await _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_review_plan(3, 4))).run_turn("t")

    assert tool.ran == [3], "an approval ran a call it was not given for, or the denied call ran"
    assert len(asked) == 2 and "move [3] to Done No answer within 30 minutes" in asked[0].card.call_line and not gate.pending
    assert "The owner did not approve this call: move [3] to Done." in _denials(bus)[1]


@pytest.mark.asyncio
async def test_a_review_call_with_no_asker_is_refused_with_the_tools_hint(bus, tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    tool = _Review()
    gate = _gate(tmp_path, workspace, mode="unattended", asker=None, bus=bus)
    await _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_review_plan(3))).run_turn("t")
    assert tool.ran == []
    assert _denials(bus)[0].endswith("This call needs the owner's approval and this session cannot ask. Turn the review off.")


@pytest.mark.asyncio
@pytest.mark.parametrize("line", [None, "", 7, RuntimeError("boom")])
async def test_a_card_line_that_is_missing_or_raises_refuses_the_call_without_a_card(bus, tmp_path, line):
    workspace = tmp_path / "project"
    workspace.mkdir()
    asked: list[PermissionRequest] = []

    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind="allow_once")

    tool = _Review(line)
    gate = _gate(tmp_path, workspace, mode="auto", asker=asker, bus=bus)
    await _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_review_plan(3))).run_turn("t")
    assert tool.ran == [] and asked == []
    assert "could not be shown to the owner" in _denials(bus)[0]


@pytest.mark.asyncio
async def test_a_call_with_no_card_gets_the_tools_own_reason_after_the_standard_one_in_the_refusal_and_in_the_observation(bus, tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    asked: list[PermissionRequest] = []

    async def asker(request: PermissionRequest) -> Decision:
        asked.append(request)
        return Decision(kind="allow_once")

    tool = _Review(None)
    tool.unshown = "No more moves are made in this run."
    gate = _gate(tmp_path, workspace, mode="auto", asker=asker, bus=bus)
    await _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_review_plan(3))).run_turn("t")
    assert tool.ran == [] and asked == []
    (denial,) = _denials(bus)
    assert REVIEW_NO_CARD_REASON in denial and denial.endswith(f"{REVIEW_NO_CARD_REASON} No more moves are made in this run.")
    (seen,) = [e for e in bus.history(event_types=[Observation]) if e.observation_type == "tool_result"]
    assert seen.tool_name == "move_mail" and seen.output == "[DENIED]" and "No more moves are made in this run." in seen.error


@pytest.mark.asyncio
async def test_a_reason_that_raises_gives_the_standard_reason_alone(bus, tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()
    tool = _Review("move [3] to Done")
    tool.unshown = RuntimeError("boom")
    gate = _gate(tmp_path, workspace, mode="auto", asker=None, bus=bus)
    await _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_review_plan(3))).run_turn("t")
    (denial,) = _denials(bus)
    assert tool.ran == [] and denial.endswith(REVIEW_NO_CARD_REASON)


@pytest.mark.asyncio
async def test_the_loop_gives_a_gate_that_takes_no_review_arguments_none_for_other_tools(bus, tmp_path):
    workspace = tmp_path / "project"
    workspace.mkdir()

    class _Old(PermissionGate):
        async def check(self, tool_name, tool_params, tool_meta, *, agent_id, session_id, call_id=None,
                        tool_timeout_s=None, deny=None, purpose=None):
            return await super().check(tool_name, tool_params, tool_meta, agent_id=agent_id, session_id=session_id,
                                       call_id=call_id, tool_timeout_s=tool_timeout_s, deny=deny, purpose=purpose)

    async def asker(request: PermissionRequest) -> Decision:
        return Decision(kind="allow_once")

    tool = _Shell()
    gate = _gate(tmp_path, workspace, cls=_Old, asker=asker, bus=bus)
    await _loop(bus, await _registry(tool), gate, llm=MockLLMClient(_plan("cargo build"))).run_turn("t")
    assert tool.ran == ["cargo build"]
