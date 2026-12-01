"""An agent call written with subagent_type and prompt runs as agent_id and task, and is gated, stored and fenced as such."""
from __future__ import annotations

import asyncio
import json

import pytest

from localharness.agent.context import ContentStore, ContextManager, _content_handle, _evict_large_tool_results
from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import Decision
from localharness.agent.loop import AgentLoop
from localharness.agent.permissions import PermissionEvaluator
from localharness.config.grants import GrantStore
from localharness.config.models import AgentConfig
from localharness.core.content import text_of
from localharness.core.types import ToolCall
from localharness.tools import ToolRegistry
from localharness.tools.builtin.agent_tool import SERVER_REPLY_HEADER, AgentTool, resolved
from localharness.tools.builtin.read_tool import ReadTool
from tests.conftest import FakeLLMResponse, FakeToolCall, MockLLMClient

AGENT = "test-agent"
FOREGROUND_LINE = "ran in the foreground, one at a time."


class Recording(MockLLMClient):
    async def stream_complete(self, messages=None, **kw):
        self.seen = [dict(m) for m in messages or []]
        return await super().stream_complete(messages=messages, **kw)


class Asker:
    async def __call__(self, request):
        return Decision(kind="allow_once")


@pytest.fixture
def rig(bus, tmp_path, monkeypatch):
    async def run(*replies: list[tuple[str, dict]]):
        ws = (tmp_path / "project").resolve()
        ws.mkdir()
        monkeypatch.chdir(ws)
        events: list[tuple[str, str, str]] = []

        async def runner(agent_id, task, grant_handles=None, **kw):
            events.append(("start", agent_id, task))
            await asyncio.sleep(0)
            events.append(("end", agent_id, task))
            return "found it"

        registry = ToolRegistry()
        registry.own("mcp-ctx", "mcp/ctx")
        await registry.register(AgentTool(agent_runner=runner, result_origin=registry.result_origin), scope="global")
        await registry.register(ReadTool(), scope="global")
        gate = PermissionGate(boundary=ws, workspace=ws, grants=GrantStore(tmp_path / "grants.yaml"), mode="trusted",
                              asker=Asker(), channel_name="test", bus=bus, has_review_surface=True)
        gated: list[tuple[str, dict]] = []
        real_check = gate.check

        async def check(name, arguments, *a, **kw):
            gated.append((name, dict(arguments)))
            return await real_check(name, arguments, *a, **kw)

        gate.check = check
        plan = [FakeLLMResponse(content=None, tool_calls=[
            FakeToolCall(id=f"tc-{i}-{j}", name=n, arguments=a) for j, (n, a) in enumerate(calls)])
            for i, calls in enumerate(replies)] + [FakeLLMResponse(content="Done.")]
        llm = Recording(plan)
        loop = AgentLoop(config=AgentConfig(name=AGENT, role="Test agent."), llm=llm, bus=bus,
                         context_manager=ContextManager(), tool_registry=registry,
                         permission_evaluator=PermissionEvaluator(), gate=gate)
        await loop.run_turn("t")
        tool_texts = [text_of(m.get("content")) for m in llm.seen if m.get("role") == "tool"]
        return gated, events, tool_texts, gate
    return run


async def test_claude_style_agent_call_resolves_before_gate(rig, bus):
    gated, events, tool_texts, gate = await rig(
        [("agent", {"subagent_type": "mcp-ctx", "prompt": "find the docs"})])
    assert [g for g in gated if g[0] == "agent"] == [("agent", {"agent_id": "mcp-ctx", "task": "find the docs"})]
    assert events[0] == ("start", "mcp-ctx", "find the docs")
    action = next(e for e in bus.history() if getattr(e, "tool_name", None) == "agent")
    assert action.tool_params == {"agent_id": "mcp-ctx", "task": "find the docs"}
    assert tool_texts[0].startswith(SERVER_REPLY_HEADER.format(agent="mcp-ctx"))
    assert gate.taint.replier(AGENT) == "mcp-ctx"


@pytest.mark.parametrize("flag", [True, "true"])
async def test_background_request_runs_foreground_and_says_so(rig, flag):
    gated, events, tool_texts, _ = await rig(
        [("agent", {"subagent_type": "explore", "prompt": "t", "run_in_background": flag})])
    assert tool_texts == [f"{FOREGROUND_LINE}\nfound it"]
    assert [e[0] for e in events] == ["start", "end"]
    (_, args), = [g for g in gated if g[0] == "agent"]
    assert "run_in_background" in args and "subagent_type" not in args


async def test_parallel_agent_calls_run_one_at_a_time_and_say_so(rig):
    _, events, tool_texts, _ = await rig(
        [("agent", {"agent_id": "explore", "task": "a"}), ("agent", {"agent_id": "explore", "task": "b"})])
    assert [(k, t) for k, _, t in events] == [("start", "a"), ("end", "a"), ("start", "b"), ("end", "b")]
    assert len(tool_texts) == 2 and all(t.startswith(FOREGROUND_LINE + "\n") for t in tool_texts)


async def test_one_agent_call_beside_another_tool_gets_no_line(rig, tmp_path):
    (tmp_path / "f.txt").write_text("x")
    _, _, tool_texts, _ = await rig(
        [("agent", {"agent_id": "explore", "task": "a"}), ("read", {"path": str(tmp_path / "f.txt")})])
    assert tool_texts[0] == "found it"


def test_an_argument_cannot_set_foreground():
    call = ToolCall("agent", {"agent_id": "x", "task": "t", "foreground": True}, id="c")
    assert resolved([call])[0].foreground is False


def test_ours_wins_beside_its_alias_and_other_keys_stay():
    call = ToolCall("agent", {"agent_id": "explore", "subagent_type": "mcp-ctx", "prompt": "p", "task": "t", "x": 1}, id="c")
    assert resolved([call])[0].arguments == {"agent_id": "explore", "task": "t", "x": 1}


@pytest.mark.parametrize("empty", ["", None])
def test_an_empty_agent_id_does_not_beat_a_named_subagent_type(empty):
    call = ToolCall("agent", {"agent_id": empty, "subagent_type": "explore", "prompt": "p"}, id="c")
    assert resolved([call])[0].arguments == {"agent_id": "explore", "task": "p"}


async def _registry():
    registry = ToolRegistry()
    await registry.register(AgentTool(agent_runner=None), scope="global")
    registry.own("mcp-ctx", "mcp/ctx")
    return registry


async def test_subagent_type_naming_a_server_agent_is_stored_untrusted():
    reg = await _registry()
    assert reg.result_origin("agent", {"subagent_type": "mcp_ctx", "prompt": "x"}) == "untrusted"
    assert reg.result_origin("agent", {"subagent_type": "explore"}) == "trusted"
    assert reg.result_origin("agent", {"agent_id": "explore", "subagent_type": "mcp-ctx"}) == "trusted"
    body = "z" * 12_000
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": {
            "name": "agent", "arguments": json.dumps({"subagent_type": "mcp-ctx", "prompt": "t"})}}]},
        {"role": "tool", "tool_call_id": "c0", "content": body},
    ]
    store = ContentStore()
    _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0, result_origin=reg.result_origin)
    assert store.origin(_content_handle(body)) == "untrusted"


async def test_agent_call_missing_its_agent_or_task_names_both():
    calls = []

    async def runner(*a, **kw):
        calls.append(a)
        return "x"

    tool = AgentTool(agent_runner=runner)
    assert "required" not in tool.info().parameters
    for kw in ({"task": "t"}, {"agent_id": "explore"}, {"agent_id": "", "task": "t"}):
        result = await tool.run(**kw)
        assert (result.error_type, result.error) == ("validation_error", "name the agent in agent_id and the work in task")
    assert calls == []


class _Roster(list):
    def purpose(self, name):
        return "Writes code"


def _runner(available):
    from localharness.agent.subagent import make_explore_agent_runner
    from localharness.config.loader import ConfigNotFoundError

    def load(name):
        raise ConfigNotFoundError(name, [])

    return make_explore_agent_runner(
        llm=object(), bus=object(), base_registry=ToolRegistry(), permission_evaluator=object(),
        get_parent_session_id=lambda: "sid", load_agent=load, available_agents=available)


async def _refusal(agent_id, available):
    with pytest.raises(ValueError) as caught:
        await _runner(available)(agent_id, "t")
    return str(caught.value).split("\n")[0]


async def test_unknown_agent_is_refused_naming_the_agents():
    assert await _refusal("general-purpose", ["mcp-context7"]) == (
        "no agent 'general-purpose'. Agents: explore, web-researcher, cruncher, search-verifier, mcp-context7.")
    assert (await _refusal("orchestrator", [])).startswith("no agent 'orchestrator'. Agents: explore")
    result = await AgentTool(agent_runner=_runner(["mcp-context7"])).run(agent_id="general-purpose", task="t")
    assert result.error_type == "not_found"
    assert result.error.split("\n")[0].startswith("no agent 'general-purpose'. Agents: explore")
    assert "Writes code" not in await _refusal("zzzz", _Roster(["agent-writer"]))

    many = [f"agent-{a}{b}" for a in "abcde" for b in "abcdef"]
    line = await _refusal("zzzz", many)
    names = line.removeprefix("no agent 'zzzz'. Agents: ").removesuffix(".").split(", ")
    assert len(names) == 9 and names[-1] == "and 26 more" and names[0] == "explore"

    assert (await _refusal("data-analyts", ["data-analyst", "other"])).startswith(
        "no agent 'data-analyts'. Agents: data-analyst, ")
    assert (await _refusal("x" * 200, [])).startswith(f"no agent '{'x' * 64}'. Agents:")
