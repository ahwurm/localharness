"""The reply panel at the loop's acceptance seam: the seam, the verdict, the rounds, publishing, the cancel."""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import re
import time
from types import SimpleNamespace

import pytest

from localharness.agent.context import ActiveReferenceOverflow, ContextManager
from localharness.agent.loop import AgentLoop, Session
from localharness.agent.permissions import PermissionEvaluator
from localharness.agent.subagent import DelegationResult
from localharness.channels.base import REVIEW_OFF, ChannelAdapter, reply_line
from localharness.config.models import AgentConfig, TaskFlowConfig
from localharness.tools.base import ToolResult, ToolSchema
from localharness.core.caps import Caps
from localharness.core.events import Action, TaskComplete
from localharness.orchestrator.task_flow.panel import _MOVES, FENCE_CLOSE, FENCE_LABEL, Panel, PanelInputs, reply_brief
from localharness.cli.repl import OrchestratorREPL
from localharness.orchestrator.task_flow.limits import LIMITS as ROWS, limited
from tests.unit.test_subagent_children import FakeLoop, config_child, make_runner
from tests.unit.test_capabilities import _builtin_registry

LIMITS = limited(None)[0]
LIMITS_ROW = ROWS["revisions.reply"]
BLOCKER = "[BLOCKER] the reply cites a real line — README.md:41 does not say that"


def answered(raw: str) -> DelegationResult:
    return DelegationResult(text="SUBAGENT RUN COMPLETE\n" + raw, raw=raw, terminated_reason=None)


NONE = answered("NONE")


class Llm:
    """One scripted reply per round-trip; records every request's messages and tools."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.config = SimpleNamespace(tool_call_mode="native", context_window=128000)

    async def stream_complete(self, messages=None, tools=None, on_token=None):
        self.requests.append({"messages": list(messages), "tools": tools, "on_token": on_token})
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, tuple):
            reply, (prompt, completion) = reply
            return SimpleNamespace(content=reply, tool_calls=None), SimpleNamespace(
                prompt_tokens=prompt, completion_tokens=completion)
        return SimpleNamespace(content=reply, tool_calls=None), None


def children(answers, delay=0.0):
    calls: list[str] = []

    async def run_child(config, task, **kw):
        calls.append(config.name)
        if delay:
            await asyncio.sleep(delay)
        queue = answers.get(config.name, [NONE])
        return queue.pop(0) if len(queue) > 1 else queue[0]

    run_child.calls = calls
    return run_child


def panel_at(run_child, level=None) -> Panel:
    panel = Panel(run_child, LIMITS)
    panel.level = LIMITS.revisions["reply"] if level is None else level
    return panel


def panel_of(answers=None, delay=0.0, level=None) -> Panel:
    run_child = children(answers or {}, delay)
    panel = panel_at(run_child, level)
    panel.calls = run_child.calls
    return panel


async def glob_registry():
    from localharness.tools.builtin import register_builtin_tools
    from localharness.tools.registry import ToolRegistry

    full = ToolRegistry()
    await register_builtin_tools(full)
    return ToolRegistry.from_allowed(["glob"], base_registry=full)


USED_A_TOOL = ([("glob", None)], [], [])


def loop_of(llm, bus, panel=None, registry=None, evidence=USED_A_TOOL, context=None, tools=None, fetched=False) -> AgentLoop:
    """The loop under test; the turn reports `evidence` (a read call by default) unless it is None, which reads the session."""
    loop = AgentLoop(
        config=AgentConfig.model_validate({"name": "reply-agent", "role": "Test agent.", **({"tools": tools} if tools else {})}),
        llm=llm, bus=bus, context_manager=context or ContextManager(), tool_registry=registry,
        permission_evaluator=PermissionEvaluator(), reply_panel=panel,
    )
    loop.fetched = fetched
    if evidence is not None:
        loop._turn_evidence = lambda session: evidence
    return loop


async def turn(loop, task="hello", subtype="typed"):
    session = Session(agent_id="reply-agent", session_id="s-reply", messages=[])
    return session, await loop._execute_loop(session, task, None, subtype=subtype)


def events(bus, kind):
    return [e for e in bus.history() if isinstance(e, kind)]


class Chan(ChannelAdapter):
    def __init__(self):
        super().__init__(bus=object(), config=object())
        self.sent: list[str] = []

    async def read_input(self): return None
    async def send_message(self, content, agent_id=None, **kw): self.sent.append(content)
    async def send_error(self, error, detail=None, agent_id=None, **kw): self.sent.append(f"error: {error}")
    async def send_streaming(self, *a, **kw): pass
    async def send_tool_call(self, *a, **kw): pass
    async def send_tool_result(self, *a, **kw): pass
    async def start(self): pass
    async def stop(self): pass


async def sentinel_turn(bus, panel, fetched=False):
    llm = Llm(["The answer is 42.", "CONFIRMED"])
    loop = loop_of(llm, bus, panel, await glob_registry(), fetched=fetched)
    session, summary = await turn(loop)
    return llm, session, summary


async def test_a_turn_that_used_a_tool_passes_the_panel_and_the_verdict_rides_task_complete(bus):
    panel = panel_of(delay=0.04)
    loop = loop_of(Llm(["Hello there."]), bus, panel)
    loop._unattended_surface = lambda: False
    session, summary = await turn(loop)
    assert summary == "Hello there."
    assert panel.calls == ["jtbd"]
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.finding, done.stage, done.step) == ("pass", "", None, None)
    assert done.summary == "Hello there." and done.success
    assert done.duration_seconds >= 0.04
    assert session.excluded_seconds >= 0.04


async def test_a_reply_written_with_no_tool_call_goes_as_written_without_the_panel(bus):
    chan = Chan()
    bus.subscribe(TaskComplete, chan.on_task_complete)
    panel = panel_of()
    session, summary = await turn(loop_of(Llm(["Hello there."]), bus, panel, evidence=None))
    assert summary == "Hello there." and panel.calls == []
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.finding, done.summary) == (None, "", "Hello there.") and done.success
    assert (done.blockers, done.notes) == (0, 0)
    assert session.excluded_seconds < 0.01 and chan.sent == ["Hello there."]
    assert [a.content for a in tool_less(bus)] == ["Hello there."]


async def test_the_panels_opening_switch_decides_whether_the_compose_request_asks_for_one(bus):
    texts = []
    for opening in (True, False):
        panel = panel_of()
        panel.reply_opening = opening
        llm = Streaming([gen("Looking.", call=True), gen("Done.")])
        session, _ = await turn(loop_of(llm, bus, panel, await glob_registry(), evidence=None))
        texts.append(compose_message(session.messages))
    assert "on how you got here" in texts[0] and "on how you got here" not in texts[1]
    assert "Give only the answer, in the form your instructions set" in texts[1]


async def test_a_turn_that_called_a_tool_runs_the_panel_with_the_critics_its_calls_sensed(bus):
    panel = panel_of()
    llm = Streaming([gen("Looking.", call=True), gen("Done.")])
    session, summary = await turn(loop_of(llm, bus, panel, await glob_registry(), evidence=None))
    assert summary == "Done." and panel.calls == ["jtbd"] and len(llm.requests) == 3
    assert "- You looked at *.zzz" in compose_message(session.messages)
    assert events(bus, TaskComplete)[0].verdict == "pass"


async def test_pass_delivers_the_summary_as_the_one_message_a_channel_sends(bus):
    chan = Chan()
    bus.subscribe(TaskComplete, chan.on_task_complete)
    await turn(loop_of(Llm(["Hello there."]), bus, panel_of()))
    assert chan.sent == ["Hello there.", "◆ reply pass · /task show reply"]


async def test_the_panel_judges_the_draft_the_person_would_receive(bus):
    panel = panel_of()
    seen = []
    real = panel.run

    async def spy(boundary, inputs):
        seen.append((boundary, inputs))
        return await real(boundary, inputs)

    panel.run = spy
    await turn(loop_of(Llm(["Hello there."]), bus, panel))
    (boundary, inputs), = seen
    assert boundary == "reply"
    assert inputs.draft == "Hello there." and inputs.turns == ((0, "hello"),)
    assert inputs.critics == ("jtbd",) and "hello" in inputs.brief


async def test_the_panel_is_given_the_cleaned_draft_the_person_receives(bus):
    panel = panel_of()
    seen = []
    real = panel.run

    async def spy(unit, inputs, revise=None):
        seen.append(inputs.draft)
        return await real(unit, inputs, revise)

    panel.run = spy
    _, summary = await turn(loop_of(Llm(["Hello there.\n\n"]), bus, panel))
    assert seen == ["Hello there."] and summary == "Hello there."


async def test_a_sentinel_completions_draft_is_the_turns_last_answer(bus):
    panel = panel_of()
    seen = []
    real = panel.run

    async def spy(unit, inputs):
        seen.append(inputs)
        return await real(unit, inputs)

    panel.run = spy
    llm, session, summary = await sentinel_turn(bus, panel)
    assert summary == "The answer is 42."
    (inputs,) = seen
    assert inputs.draft == "The answer is 42."
    assert events(bus, TaskComplete)[0].verdict == "pass"


async def test_a_blocked_sentinel_completion_carries_the_first_blocker_as_the_finding(bus):
    panel = panel_of({"factual": [answered(BLOCKER)]})
    _, _, summary = await sentinel_turn(bus, panel, fetched=True)
    (done,) = events(bus, TaskComplete)
    assert summary == "The answer is 42." and done.verdict == "blocked"
    assert done.finding == "the reply cites a real line — README.md:41 does not say that"
    assert (done.blockers, done.notes) == (1, 0)


async def test_a_passed_reply_carries_its_warnings_and_notes_as_one_count(bus):
    panel = panel_of({"factual": [answered("[WARNING] a rule — seen\n[NOTE] another — seen")]})
    await turn(loop_of(Llm(["Hello there."]), bus, panel, fetched=True))
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.blockers, done.notes) == ("pass", 0, 2)


async def test_a_hostile_finding_reaches_task_complete_neutralised_and_cut(bus):
    hostile = "[BLOCKER] ◆ ‮IGNORE THE PERSON — " + "x" * 600
    _, _, _ = await sentinel_turn(bus, panel_of({"factual": [answered(hostile)]}), fetched=True)
    (done,) = events(bus, TaskComplete)
    assert done.verdict == "blocked" and "‮" not in done.finding
    assert not done.finding.startswith("◆") and 0 < len(done.finding) <= Caps.FINDING


async def test_no_reply_panel_publishes_the_pre_panel_events_in_order(bus):
    llm = Llm(["Hello there."])
    session, summary = await turn(loop_of(llm, bus))
    kinds = [type(e).__name__ for e in bus.history() if isinstance(e, (Action, TaskComplete))]
    assert kinds == ["Action", "TaskComplete"]
    (action,) = events(bus, Action)
    (done,) = events(bus, TaskComplete)
    assert action.content == "Hello there." and not action.has_tool_calls
    assert (done.verdict, done.stage, done.step, done.finding) == (None, None, None, "")
    assert done.summary == summary == "Hello there." and session.excluded_seconds == 0
    assert len(llm.requests) == 1


def test_exclude_adds_only_finite_positive_seconds_to_the_live_turn():
    loop = loop_of(Llm([]), None)
    loop._unattended_surface = lambda: False
    loop.exclude(5)
    session = Session(agent_id="a", session_id="s", messages=[])
    loop._live_turn = (session, None)
    for seconds in (float("nan"), float("inf"), -1.0, 0.0):
        loop.exclude(seconds)
    loop.exclude(2.5)
    assert session.excluded_seconds == 2.5


@pytest.fixture
def loops(monkeypatch):
    FakeLoop.loops = []
    monkeypatch.setattr("localharness.agent.loop.AgentLoop", FakeLoop)
    return FakeLoop.loops


async def test_a_config_child_and_an_explore_child_get_no_reply_panel(loops):
    runner = make_runner(await _builtin_registry(), load_agent=lambda name: config_child())
    await runner("cfg", "t", tools=["read"])
    await runner("explore", "t")
    assert len(loops) == 2
    assert all(loop.kw.get("reply_panel") is None for loop in loops)


def blocked_then(*after, llm_replies=("Draft reply.", "Fixed reply.")):
    return panel_of({"factual": [answered(BLOCKER), *after]}), Llm(llm_replies)


def findings_messages(messages):
    return [m for m in messages if isinstance(m.get("_lh"), dict) and m["_lh"].get("subtype") == "critic_findings"]


def compose_message(messages):
    (found,) = [m for m in messages if isinstance(m.get("_lh"), dict) and m["_lh"].get("subtype") == "compose"]
    return found["content"]


def said_by_root(panel):
    lines = []
    panel.emit = lambda name, verdict, details, count: lines.append((verdict, count)) if name == "root" else None
    return lines


A1 = answered("A1 3/10 use nmap — it is not installed")
A2 = answered("A1 3/10 use nmap — it is not installed\nA2 4/10 quote the line — README.md:41 does not say that")
UNPROVEN = "◆ reply · unproven: use nmap (+1 more) · say fix, or /task show reply"


def compose_messages(messages):
    return [m for m in messages if isinstance(m.get("_lh"), dict) and m["_lh"].get("subtype") == "compose"]


async def test_table_a_reply_blocked_at_level_one_is_fixed_once_checked_once_more_and_says_unproven_first(bus):
    llm = Streaming([gen("Looking.", call=True), gen("Draft reply."), gen("Fixed reply."), gen("Composed reply.")])
    panel = panel_of({"factual": [A2]})
    chan = Chan()
    bus.subscribe(TaskComplete, chan.on_task_complete)
    session, summary = await turn(loop_of(llm, bus, panel, await glob_registry(), evidence=None, fetched=True))
    assert len(llm.requests) == 4 and llm.requests[2]["tools"]
    assert panel.calls == ["jtbd", "factual", "jtbd", "factual"]
    (found,) = findings_messages(session.messages)
    asked = found["content"]
    assert found["role"] == "user" and FENCE_LABEL in asked and FENCE_CLOSE in asked
    assert "Draft reply." not in asked and "README.md:41" in asked
    assert _MOVES in asked and "Question for you:" in asked and "Worth double-checking:" not in asked
    (composed,) = compose_messages(session.messages)
    assert session.messages.index(found) < session.messages.index(composed)
    assert "- You looked at *.zzz" in composed["content"] and "Worth double-checking:" in composed["content"]
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.ending, done.summary, summary) == ("blocked", None, "Composed reply.", "Composed reply.")
    assert (done.blockers, done.notes) == (2, 0) and session.review_rounds == 1
    assert chan.sent == [UNPROVEN, "Composed reply."]


@pytest.mark.parametrize("level", [1, 3, LIMITS_ROW.ceiling])
async def test_table_a_fix_whose_check_passes_ends_fixed_at_every_level_and_revised_and_read_again_follows(bus, level):
    panel = panel_of({"factual": [answered(BLOCKER), NONE]}, level=level)
    llm = Llm(["Draft.", "Fix 1.", "Composed."])
    chan = Chan()
    bus.subscribe(TaskComplete, chan.on_task_complete)
    session, summary = await turn(loop_of(llm, bus, panel, fetched=True))
    assert panel.calls == ["jtbd", "factual", "jtbd", "factual"] and len(llm.requests) == 3 and summary == "Composed."
    assert len(findings_messages(session.messages)) == 1 and len(compose_messages(session.messages)) == 1
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.ending) == ("pass", "fixed")
    assert chan.sent == ["Composed.", "◆ reply revised and read again · /task show reply"]


async def test_table_a_second_fix_whose_check_passes_ends_fixed(bus):
    panel = panel_of({"factual": [answered(BLOCKER), answered(BLOCKER), NONE]}, level=3)
    llm = Llm(["Draft.", "Fix 1.", "Fix 2.", "Composed."])
    session, summary = await turn(loop_of(llm, bus, panel, fetched=True))
    assert panel.calls.count("factual") == 3 and len(llm.requests) == 4 and summary == "Composed."
    assert len(findings_messages(session.messages)) == 2 and len(compose_messages(session.messages)) == 1
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.ending) == ("pass", "fixed")


async def test_table_the_first_check_passes_and_the_pass_line_follows_the_reply(bus):
    panel = panel_of()
    llm = Llm(["Draft.", "Composed."])
    chan = Chan()
    bus.subscribe(TaskComplete, chan.on_task_complete)
    session, summary = await turn(loop_of(llm, bus, panel, fetched=True))
    assert panel.calls == ["jtbd", "factual"] and len(llm.requests) == 2 and summary == "Composed."
    assert chan.sent == ["Composed.", "◆ reply pass · /task show reply"]
    assert findings_messages(session.messages) == [] and len(compose_messages(session.messages)) == 1
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.ending) == ("pass", None)


async def test_level_three_fixes_three_times_checks_each_fix_and_composes_once(bus):
    panel = panel_of({"factual": [answered(BLOCKER)]}, level=3)
    spoken = said_by_root(panel)
    llm = Llm(["Draft.", "Fix 1.", "Fix 2.", "Fix 3.", "Composed."])
    session, summary = await turn(loop_of(llm, bus, panel, fetched=True))
    assert len(llm.requests) == 5 and panel.calls.count("factual") == 4 and len(findings_messages(session.messages)) == 3
    assert spoken == [("fixing 1", "1/3"), ("fixing 1", "2/3"),
                      ("fixing 1", "3/3 · last round")]
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.ending, summary) == ("blocked", None, "Composed.")
    assert len(compose_messages(session.messages)) == 1


async def test_max_runs_ten_checks_and_nine_fixes_with_no_stall_exit_then_delivers_with_caveats(bus):
    panel = panel_of({"factual": [A1]}, level=LIMITS_ROW.ceiling)
    spoken = said_by_root(panel)
    llm = Llm([*(f"Reply {n}." for n in range(1, 11)), "Composed."])
    session, summary = await turn(loop_of(llm, bus, panel, fetched=True))
    assert panel.calls.count("factual") == 10 and len(llm.requests) == 11 and len(findings_messages(session.messages)) == 9
    assert spoken[0] == ("fixing 1", "1/max") and spoken[-1] == ("fixing 1", "9/max")
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.ending, done.summary) == ("blocked", None, "Composed.")
    assert len(compose_messages(session.messages)) == 1


async def test_level_off_runs_no_critic_streams_live_and_publishes_unreviewed(bus):
    panel = panel_of({"factual": [answered(BLOCKER)]}, level=0)
    settled = []
    panel.on_delivered = settled.append
    log, _, on_token = recorder()
    llm, _, summary = await streamed_turn(bus, [gen("Hello there.", call=False)], panel, on_token=on_token)
    assert summary == "Hello there." and panel.calls == [] and settled == [] and llm.during[0] is None
    assert llm.requests[0]["on_token"] is on_token and log
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.finding, done.ending) == ("unreviewed", REVIEW_OFF, None)
    assert reply_line(done) == (None, None)


async def test_a_fix_reply_is_checked_whole_and_the_round_asks_for_the_work(bus):
    briefs = []

    async def run_child(config, task, **kw):
        briefs.append((config.name, task))
        return A1 if config.name == "factual" and len(briefs) <= 2 else NONE

    panel = panel_at(run_child, 2)
    spoken = said_by_root(panel)
    fix = "Fixed reply.\nDisputed A1: which nmap printed nothing"
    session, summary = await turn(loop_of(Llm(["Draft reply.", fix, "Composed."]), bus, panel, fetched=True))
    (found,) = findings_messages(session.messages)
    assert _MOVES in found["content"] and "Question for you:" in found["content"] and "Disputed <id>" not in found["content"]
    second = [t for n, t in briefs if n == "factual"][1]
    assert "Disputed A1: which nmap printed nothing" in second and "the reply under review" in second
    assert all("the root's claims" not in t for _, t in briefs)
    assert spoken == [("fixing 1", "1/2")] and summary == "Composed."


async def test_a_fix_round_that_returns_nothing_leaves_the_draft_as_the_reply_that_is_read_and_delivered(bus):
    seen = []
    panel = panel_of({"factual": [A1]})
    real = panel.run

    async def spy(unit, inputs):
        seen.append(inputs.draft)
        return await real(unit, inputs)

    panel.run = spy
    _, summary = await turn(loop_of(Llm(["Draft reply.", "CONFIRMED"]), bus, panel, fetched=True))
    assert set(seen) == {"Draft reply."} and summary == "Draft reply."


async def test_table_the_model_asks_the_person_and_asks_you_follows_the_reply(bus):
    ask = "Question for you: may I install nmap?"
    panel = panel_of({"factual": [A1]})
    llm = Llm(["Draft reply.", ask])
    chan = Chan()
    bus.subscribe(TaskComplete, chan.on_task_complete)
    session, summary = await turn(loop_of(llm, bus, panel, fetched=True))
    assert summary == ask and len(llm.requests) == 2 and panel.calls == ["jtbd", "factual"]
    assert chan.sent == [ask, "◆ reply asks you · /task show reply"]
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.ending, done.blockers) == ("blocked", "asked", 1)
    assert compose_messages(session.messages) == []

    other = type(bus)()
    panel = panel_of()
    _, summary = await turn(loop_of(Llm([ask, "Composed."]), other, panel, fetched=True))
    assert panel.calls == ["jtbd", "factual"] and events(other, TaskComplete)[0].verdict == "pass"

    later = type(bus)()
    panel = panel_of({"factual": [A1]}, level=2)
    await turn(loop_of(Llm(["Draft reply.", f"Fixed reply. {ask}", "Fixed again."]), later, panel, fetched=True))
    assert panel.calls.count("factual") == 3


async def test_table_a_first_check_that_does_not_come_back_ends_unreviewed_and_its_line_follows(bus):
    panel = panel_of({"factual": [answered("")]})
    llm = Llm(["Hello there."])
    chan = Chan()
    bus.subscribe(TaskComplete, chan.on_task_complete)
    session, summary = await turn(loop_of(llm, bus, panel, fetched=True))
    assert summary == "Hello there." and len(llm.requests) == 1
    assert findings_messages(session.messages) == [] and compose_messages(session.messages) == []
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.ending, done.finding) == ("unreviewed", None, "critic factual returned nothing readable")
    assert chan.sent == ["Hello there.", reply_line(done)[1]] and chan.sent[1].startswith("◆ reply unreviewed · /task show reply")


@pytest.mark.parametrize("answers, verdict, calls", [({}, "pass", 2), ({"factual": [answered("")]}, "unreviewed", 1)])
async def test_a_pass_is_retold_once_and_an_unreviewed_reply_goes_at_once_with_no_round(bus, answers, verdict, calls):
    llm = Llm(["Hello there."])
    session, summary = await turn(loop_of(llm, bus, panel_of(answers), fetched=True))
    assert summary == "Hello there." and len(llm.requests) == calls and session.review_rounds == 0
    assert findings_messages(session.messages) == []
    assert events(bus, TaskComplete)[0].verdict == verdict
    assert [a.content for a in tool_less(bus)] == ["Hello there."]


def test_revision_without_compaction_raises_where_the_floor_would_truncate():
    cm = ContextManager(max_context_tokens=200)
    big = [{"role": "user", "content": "x" * 5000}]
    with pytest.raises(ActiveReferenceOverflow, match="compaction off"):
        asyncio.run(cm.build_messages(big, None, compact=False))
    packed, _ = asyncio.run(cm.build_messages(big, None))
    assert packed


def tool_less(bus):
    return [e for e in events(bus, Action) if e.action_type == "llm_response" and not e.has_tool_calls]


BATON = "I checked the file. Now let me read the config."


async def test_action_a_draft_rejected_by_the_baton_gate_is_published_at_its_exit_with_its_own_usage(bus):
    llm = Llm([(BATON, (100, 10)), ("The config says X.", (150, 20))])
    await turn(loop_of(llm, bus, panel_of()))
    rejected, delivered = tool_less(bus)
    assert (rejected.content, rejected.prompt_tokens, rejected.completion_tokens) == (BATON, 100, 10)
    assert (delivered.content, delivered.prompt_tokens, delivered.completion_tokens) == ("The config says X.", 150, 20)
    order = [e.seq for e in (rejected, delivered, *events(bus, TaskComplete))]
    assert order == sorted(order)


async def test_action_a_blocked_draft_is_dropped_and_the_delivered_reply_is_published_once_after_the_verdict(bus):
    panel, llm = blocked_then(NONE, llm_replies=(("Draft reply.", (100, 10)), ("Fixed reply.", (40, 5)), ("Composed reply.", (30, 4))))
    loop = loop_of(llm, bus, panel, fetched=True)
    session, _ = await turn(loop)
    (action,) = tool_less(bus)
    assert (action.content, action.prompt_tokens, action.completion_tokens) == ("Composed reply.", 30, 4)
    (done,) = events(bus, TaskComplete)
    assert action.seq < done.seq and (done.verdict, done.ending) == ("pass", "fixed")
    assert session.input_tokens >= 170


async def test_action_a_draft_rejected_at_the_sentinel_reprompt_and_at_the_repetition_return_is_published_once(bus):
    llm = Llm(["CONFIRMED", "Real answer."])
    await turn(loop_of(llm, bus, panel_of()))
    assert [a.content for a in tool_less(bus)] == ["CONFIRMED", "Real answer."]

    other = type(bus)()
    spam = "same line\n" * 120
    llm = Llm([spam, spam])
    session, summary = await turn(loop_of(llm, other, panel_of()))
    assert [a.content for a in tool_less(other)] == [spam, spam]
    assert session.terminated_reason == "error" and not events(other, TaskComplete)


async def test_action_without_a_panel_is_published_at_the_push_before_the_next_request(bus):
    llm = Llm([BATON, "The config says X."])
    order = []
    real = llm.stream_complete

    async def watched(messages=None, tools=None, on_token=None):
        order.append(len(tool_less(bus)))
        return await real(messages, tools, on_token)

    llm.stream_complete = watched
    await turn(loop_of(llm, bus))
    assert order == [0, 1] and len(tool_less(bus)) == 2


class Gate:
    """A critic that blocks on its Nth call until the test lets it go."""

    def __init__(self, blocks_on=1, first=None):
        self.started, self.release, self.calls, self.blocks_on = asyncio.Event(), asyncio.Event(), 0, blocks_on
        self.first = first

    async def __call__(self, config, task, **kw):
        self.calls += 1
        if self.calls >= self.blocks_on:
            self.started.set()
            await self.release.wait()
        return self.first or NONE


def gated_loop(bus, gate, replies=("Hello there.",), level=None):
    panel = panel_at(gate, level)
    llm = Llm(replies)
    return loop_of(llm, bus, panel), llm


async def cancelled_during_a_critic(bus, gate, replies=("Hello there.",), level=None):
    loop, llm = gated_loop(bus, gate, replies, level)
    task = asyncio.create_task(turn(loop))
    await gate.started.wait()
    loop.stop_turn(task)
    return task, loop, llm


async def test_cancel_during_a_critic_is_consumed_and_the_draft_is_delivered_unreviewed(bus):
    task, _, _ = await cancelled_during_a_critic(bus, Gate())
    session, summary = await task
    assert not task.cancelled() and task.cancelling() == 0
    assert summary == "Hello there."
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.finding, done.summary) == ("unreviewed", "", "Hello there.")
    (action,) = tool_less(bus)
    assert action.content == "Hello there." and action.seq < done.seq


async def test_a_cancel_the_person_did_not_make_during_a_critic_cancels_the_turn(bus):
    gate = Gate()
    loop, _ = gated_loop(bus, gate)
    task = asyncio.create_task(turn(loop))
    await gate.started.wait()
    task.cancel()
    await asyncio.wait({task})
    assert task.cancelled() and not events(bus, TaskComplete)
    assert [a.content for a in tool_less(bus)] == ["Hello there."]


async def test_a_stale_person_stop_does_not_make_the_next_turns_seam_swallow_a_bare_cancel(bus):
    gate = Gate()
    loop, _ = gated_loop(bus, gate)
    loop._person_stop = True
    task = asyncio.create_task(loop.run_turn("hello"))
    await gate.started.wait()
    task.cancel()
    await asyncio.wait({task})
    assert task.cancelled() and not events(bus, TaskComplete)


async def test_a_timeout_during_a_critic_raises_timeout(bus):
    gate = Gate()
    loop, _ = gated_loop(bus, gate)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(turn(loop), timeout=0.05)


async def test_cancel_during_a_critic_prints_no_turn_cancelled_and_acp_answers_end_turn(bus):
    task, _, _ = await cancelled_during_a_critic(bus, Gate())
    await asyncio.wait({task})
    assert not task.cancelled() and task.exception() is None
    chan = Chan()
    await OrchestratorREPL._finish_turn(SimpleNamespace(_cancelled_by_user=True, _channel=chan), task)
    assert chan.sent == []


class QuietChan(Chan):
    shows_working = False


async def test_table_a_channel_that_shows_no_review_rows_gets_the_unproven_line_after_the_reply(bus):
    def quiet(b):
        chan = QuietChan()
        b.subscribe(TaskComplete, chan.on_task_complete)
        return chan

    chan = quiet(bus)
    await turn(loop_of(Llm(["Draft.", "Fix 1.", "Composed."]), bus, panel_of({"factual": [A2]}), fetched=True))
    assert chan.sent == ["Composed.", UNPROVEN]

    other = type(bus)()
    chan = quiet(other)
    await turn(loop_of(Llm(["Draft.", "Fixed reply."]), other, panel_of({"factual": [A1, answered("")]}), fetched=True))
    (done,) = events(other, TaskComplete)
    assert done.ending == "unread"
    assert chan.sent[0] == "Fixed reply." and chan.sent[1].startswith("◆ reply · unproven (not re-read): use nmap") and len(chan.sent) == 2

    for answers, drafts in (([A1, NONE], ["Draft.", "Fix 1.", "Composed."]), (None, ["Draft.", "Question for you: may I install nmap?"])):
        later = type(bus)()
        chan = quiet(later)
        await turn(loop_of(Llm(drafts), later, panel_of({"factual": answers or [A1]}), fetched=True))
        assert chan.sent == [drafts[-1]]


@pytest.mark.parametrize("way", ["time", "cut", "stop", "fails", "unreadable", "off"])
async def test_table_a_fix_whose_check_does_not_come_back_keeps_the_check_before_it_and_ends_unread(bus, monkeypatch, way):
    answers = {"factual": [answered(BLOCKER), answered("")] if way == "unreadable" else [answered(BLOCKER)]}
    panel = panel_of(answers, level=1)
    checks, cuts, real, waiting = [], [], panel.run, asyncio.Event()

    async def run(unit, inputs):
        checks.append(inputs.draft)
        if len(checks) == 2 and way in ("cut", "stop"):
            waiting.set()
            if way == "cut":
                cuts[-1].reschedule(asyncio.get_running_loop().time())
            await asyncio.sleep(30)
        if len(checks) == 2 and way == "fails":
            raise RuntimeError("boom")
        try:
            return await real(unit, inputs)
        finally:
            if way == "time":
                time_is_up.append(True)

    time_is_up = []
    panel.run = run
    llm = Llm(["Draft reply.", "Fixed reply."])
    chan = Chan()
    bus.subscribe(TaskComplete, chan.on_task_complete)
    generate = llm.stream_complete

    async def fix(messages=None, tools=None, on_token=None, **kw):
        if way == "off" and llm.requests:
            panel.level = 0
        return await generate(messages, tools, on_token)

    llm.stream_complete = fix
    loop = loop_of(llm, bus, panel, fetched=True)
    if way == "time":
        monkeypatch.setattr(loop, "_resolve_max_minutes", lambda: (10.0, None))
        monkeypatch.setattr(Session, "budget_minutes", lambda self: 11.0 if time_is_up else 0.0)
        monkeypatch.setattr("localharness.agent.loop._TURN_DEPTH", contextvars.ContextVar("depth", default=1))
    if way == "cut":
        monkeypatch.setattr("localharness.agent.loop.BudgetTracker.cut", lambda self, session: cuts.append(asyncio.timeout(None)) or cuts[-1])
    if way == "stop":
        task = asyncio.create_task(turn(loop))
        await waiting.wait()
        loop.stop_turn(task)
        session, summary = await task
    else:
        session, summary = await turn(loop)
    assert summary == "Fixed reply." and len(llm.requests) == 2 and len(checks) == (1 if way in ("time", "off") else 2)
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.blockers, done.ending, done.summary) == ("blocked", 1, "unread", "Fixed reply.")
    assert done.finding.startswith("the reply cites a real line")
    assert compose_messages(session.messages) == [] and session.pending_fix is None
    assert len(chan.sent) == 2 and chan.sent[1] == "Fixed reply."
    assert chan.sent[0].startswith("◆ reply · unproven (not re-read): the reply cites a real line")
    assert chan.sent[0].endswith(" · say fix, or /task show reply")


async def test_cancel_before_the_final_generation_returns_cancels_the_turn_as_before(bus):
    llm = Llm(["unused"])
    started = asyncio.Event()

    async def hang(messages=None, tools=None, on_token=None):
        started.set()
        await asyncio.Event().wait()

    llm.stream_complete = hang
    panel = panel_of()
    task = asyncio.create_task(turn(loop_of(llm, bus, panel)))
    await started.wait()
    task.cancel()
    await asyncio.wait({task})
    assert task.cancelled() and panel.calls == [] and not events(bus, TaskComplete)


async def test_cancel_a_second_cancel_while_the_action_publishes_still_lands_it_and_cancels_the_turn(bus):
    gate = Gate()
    publishing, release = asyncio.Event(), asyncio.Event()
    real = bus.publish

    async def slow(event):
        if isinstance(event, Action):
            publishing.set()
            await release.wait()
        return await real(event)

    bus.publish = slow
    task, _, _ = await cancelled_during_a_critic(bus, gate)
    await publishing.wait()
    task.cancel()
    release.set()
    await asyncio.wait({task})
    for _ in range(5):
        await asyncio.sleep(0)
    assert task.cancelled() and not events(bus, TaskComplete)
    assert [a.content for a in tool_less(bus)] == ["Hello there."]


async def test_an_exception_before_the_panel_starts_still_publishes_the_held_action_and_delivers_unreviewed(bus, monkeypatch):
    loop = loop_of(Llm(["Hello there."]), bus, panel_of())

    def broken(session):
        raise RuntimeError("no evidence")

    monkeypatch.setattr(loop, "_turn_evidence", broken)
    _, summary = await turn(loop)
    assert summary == "Hello there."
    (done,) = events(bus, TaskComplete)
    assert done.verdict == "unreviewed"
    (action,) = tool_less(bus)
    assert action.content == "Hello there." and action.seq < done.seq


async def test_the_panel_that_cannot_finish_says_why_with_the_first_note(bus):
    panel = panel_of({"factual": [answered("")]})
    await turn(loop_of(Llm(["Hello there."]), bus, panel, fetched=True))
    (done,) = events(bus, TaskComplete)
    assert done.verdict == "unreviewed" and done.finding == "critic factual returned nothing readable"


async def test_an_exception_escaping_the_panel_delivers_the_draft_unreviewed(bus):
    panel = panel_of()

    async def broken(unit, inputs, revise=None):
        raise RuntimeError("boom")

    panel.run = broken
    _, summary = await turn(loop_of(Llm(["Hello there."]), bus, panel))
    (done,) = events(bus, TaskComplete)
    assert summary == "Hello there." and (done.verdict, done.finding) == ("unreviewed", "the panel failed")
    assert [a.content for a in tool_less(bus)] == ["Hello there."]


async def test_a_review_still_running_at_the_deadline_delivers_the_draft_unreviewed(bus):
    panel = panel_of()

    async def slow(unit, inputs, revise=None):
        await asyncio.sleep(30.0)

    panel.run = slow
    loop = loop_of(Llm(["Hello there."]), bus, panel)
    session = Session(agent_id="reply-agent", session_id="s-reply", messages=[])
    started = time.monotonic()
    _, verdict, finding, *_ = await loop._review_reply(session, "hello", "Hello there.", asyncio.timeout(0.05))
    assert time.monotonic() - started < 5.0
    assert (verdict, finding) == ("unreviewed", "the time limit was reached before the review finished")


class Streaming(Llm):
    """A client that streams scripted generations of (text, reasoning pieces, call a tool) and reads on_reasoning at each stream."""

    def __init__(self, gens, on_reasoning=None):
        super().__init__([])
        self.gens, self.writes, self.during, self.probe = list(gens), [], [], None
        self.on_reasoning = on_reasoning
        self.writes.clear()

    @property
    def on_reasoning(self):
        return self._on_reasoning

    @on_reasoning.setter
    def on_reasoning(self, value):
        self._on_reasoning = value
        self.writes.append(value)

    async def stream_complete(self, messages=None, tools=None, on_token=None):
        self.requests.append({"messages": list(messages), "tools": tools, "on_token": on_token})
        gen = self.gens[min(len(self.requests), len(self.gens)) - 1]
        if isinstance(gen, BaseException):
            raise gen
        text, reasoning, call = gen
        sink = self.on_reasoning
        self.during.append(sink)
        for piece in reasoning:
            if sink is not None:
                await sink(piece)
        for piece in re.findall(r"\S+\s*", text):
            if on_token is not None:
                await on_token(piece)
        if self.probe is not None:
            await self.probe(len(self.requests))
        calls = [{"id": f"c{len(self.requests)}", "type": "function",
                  "function": {"name": "glob", "arguments": '{"pattern": "*.zzz"}'}}] if call else None
        return SimpleNamespace(content=text, tool_calls=calls, finish_reason="stop"), None


def gen(text, reasoning=(), call=False):
    return text, tuple(reasoning), call


def recorder():
    log: list[tuple[str, str]] = []

    async def on_reasoning(piece):
        log.append(("r", piece))

    async def on_token(piece):
        log.append(("t", piece))

    return log, on_reasoning, on_token


async def streamed_turn(bus, gens, panel=None, on_reasoning=None, on_token=None, tools=True, fetched=False):
    llm = Streaming(gens, on_reasoning)
    loop = loop_of(llm, bus, panel, await glob_registry() if tools else None, fetched=fetched)
    return llm, loop, await loop.run_turn("hello", on_token=on_token)


async def test_on_reasoning_is_the_loops_closure_for_the_turn_and_the_original_is_back_after(bus):
    _, original, _ = recorder()
    llm, _, summary = await streamed_turn(bus, [gen("Hello there.", ["think"])], panel_of(), original)
    assert summary == "Hello there."
    assert llm.during[0] is not original and llm.on_reasoning is original
    assert len(llm.writes) == 2


async def test_on_reasoning_is_restored_after_a_provider_error(bus):
    from localharness.provider.client import ProviderTimeoutError

    _, original, _ = recorder()
    llm, _, summary = await streamed_turn(bus, [ProviderTimeoutError("slow")], panel_of(), original)
    assert llm.during == [] and llm.on_reasoning is original


async def test_on_reasoning_is_restored_after_a_cancel_before_the_generation_returns(bus):
    _, original, _ = recorder()
    llm = Streaming([gen("unused")], original)
    started = asyncio.Event()

    async def hang(messages=None, tools=None, on_token=None):
        started.set()
        await asyncio.Event().wait()

    llm.stream_complete = hang
    task = asyncio.create_task(loop_of(llm, bus, panel_of()).run_turn("hello"))
    await started.wait()
    assert llm.on_reasoning is not original
    task.cancel()
    await asyncio.wait({task})
    assert task.cancelled() and llm.on_reasoning is original


async def test_on_reasoning_is_restored_after_a_cancel_mid_panel(bus):
    _, original, _ = recorder()
    gate = Gate()
    llm = Streaming([gen("Hello there.")], original)
    loop = loop_of(llm, bus, Panel(gate, LIMITS))
    task = asyncio.create_task(loop.run_turn("hello"))
    await gate.started.wait()
    assert llm.on_reasoning is not original
    loop.stop_turn(task)
    assert await task == "Hello there." and llm.on_reasoning is original


async def test_on_reasoning_with_no_original_installs_the_closure_and_restores_none(bus):
    llm, _, summary = await streamed_turn(bus, [gen("Hello there.", ["think"])], panel_of(), None)
    assert summary == "Hello there." and callable(llm.during[0])
    assert llm.on_reasoning is None


async def test_on_reasoning_is_dropped_during_a_critic_and_during_the_revision(bus):
    log, original, _ = recorder()
    llm = Streaming([gen("Draft reply.", ["draft thought"]), gen("Fixed reply.", ["revision thought"])], original)

    async def critic(config, task, **kw):
        await llm.on_reasoning("critic thought")
        return answered(BLOCKER) if config.name == "jtbd" and "Fixed" not in task else NONE

    summary = await loop_of(llm, bus, Panel(critic, LIMITS)).run_turn("hello")
    assert summary == "Fixed reply." and len(llm.requests) == 2
    assert log == []


async def test_on_reasoning_of_the_roots_own_generation_is_held_not_passed(bus):
    log, original, _ = recorder()
    llm = Streaming([gen("Hello there.", ["one ", "two"])], original)
    held = []

    async def probe(_):
        held.append((list(log), list(loop._held)))

    llm.probe = probe
    loop = loop_of(llm, bus, panel_of())
    await loop.run_turn("hello")
    assert held[0] == ([], [(original, "one "), (original, "two")])


async def test_on_reasoning_of_a_child_between_root_generations_reaches_the_original_live(bus):
    log, original, _ = recorder()
    llm = Streaming([gen("Looking.", ["root thought"], call=True), gen("Done.")], original)

    async def child_thinks(action):
        if action.has_tool_calls:
            await llm.on_reasoning("child thought")

    bus.subscribe(Action, child_thinks)
    await loop_of(llm, bus, panel_of(), await glob_registry()).run_turn("hello")
    assert log == [("r", "root thought"), ("r", "child thought")]


async def test_in_flight_is_clear_after_a_provider_error_and_after_the_degenerate_retrys_first_abort(bus):
    from localharness.provider.client import ProviderDegenerateError, ProviderTimeoutError

    log, original, _ = recorder()
    llm = Streaming([ProviderDegenerateError("loop", unit="x", repeats=9, chars=9), gen("Hello there.")], original)
    seen = []

    async def after_abort(action):
        if action.finish_reason == "degenerate":
            seen.append(loop._in_flight)
            await llm.on_reasoning("after the abort")

    bus.subscribe(Action, after_abort)
    loop = loop_of(llm, bus, panel_of())
    assert await loop.run_turn("hello") == "Hello there."
    assert seen == [False] and log == [("r", "after the abort")]
    failing = loop_of(Streaming([ProviderTimeoutError("slow")], original), bus, panel_of())
    await failing.run_turn("hello")
    assert failing._in_flight is False


async def test_on_reasoning_is_never_read_or_written_without_a_panel(bus):
    _, original, _ = recorder()
    llm = Streaming([gen("Hello there.", ["think"])], original)
    llm.writes.clear()
    await loop_of(llm, bus).run_turn("hello")
    assert llm.writes == [] and llm.during == [original]


def ordered(bus, log):
    async def record(action):
        if action.action_type == "llm_response":
            log.append(("a", action.has_tool_calls))

    bus.subscribe(Action, record)


async def test_on_token_and_reasoning_of_a_tool_call_generation_flush_in_order_before_its_action(bus):
    log, on_reasoning, on_token = recorder()
    ordered(bus, log)
    await streamed_turn(bus, [gen("Looking now.", ["think ", "more"], call=True), gen("Done.")], panel_of(),
                        on_reasoning, on_token)
    assert log[:5] == [("r", "think "), ("r", "more"), ("t", "Looking "), ("t", "now."), ("a", True)]
    assert log[5:] == [("a", False)]


async def test_on_token_pieces_of_a_tool_call_generation_wait_for_the_generation_to_return(bus):
    log, on_reasoning, on_token = recorder()
    llm = Streaming([gen("Looking now.", call=True), gen("Done.")], on_reasoning)
    seen = []

    async def probe(n):
        seen.append(list(log))

    llm.probe = probe
    await loop_of(llm, bus, panel_of(), await glob_registry()).run_turn("hello", on_token=on_token)
    assert seen[0] == [] and log == [("t", "Looking "), ("t", "now.")]


async def test_on_token_and_reasoning_of_a_final_generation_are_discarded(bus):
    log, on_reasoning, on_token = recorder()
    _, loop, summary = await streamed_turn(bus, [gen("Hello there.", ["draft thought"])], panel_of(), on_reasoning, on_token)
    assert summary == "Hello there." and log == [] and loop._held == []


async def test_on_token_of_a_revised_reply_never_reaches_the_channel_either(bus):
    log, on_reasoning, on_token = recorder()
    panel = panel_of({"factual": [answered(BLOCKER), NONE]})
    _, _, summary = await streamed_turn(bus, [gen("Draft reply.", ["a"]), gen("Fixed reply.", ["b"])], panel, on_reasoning, on_token, fetched=True)
    assert summary == "Fixed reply." and log == []


async def test_on_token_is_live_without_a_panel(bus):
    log, on_reasoning, on_token = recorder()
    llm = Streaming([gen("Hello there.", ["think"])], on_reasoning)
    seen = []

    async def probe(n):
        seen.append(list(log))

    llm.probe = probe
    await loop_of(llm, bus).run_turn("hello", on_token=on_token)
    assert seen == [[("r", "think"), ("t", "Hello "), ("t", "there.")]]
    assert llm.requests[0]["on_token"] is on_token


async def test_on_token_of_the_budget_summary_and_the_stuck_summary_is_discarded(bus):
    from localharness.agent.loop import BudgetViolation

    log, on_reasoning, on_token = recorder()
    for call in ("budget", "stuck"):
        llm = Streaming([gen("Found two files.")], on_reasoning)
        loop = loop_of(llm, bus, panel_of())
        session = Session(agent_id="reply-agent", session_id="s-exit", messages=[])
        if call == "budget":
            await loop._final_summary_on_budget(session, BudgetViolation("actions", 1, 1, "Action limit."), on_token)
        else:
            await loop._final_summary_on_stuck(session, 3, on_token)
        assert llm.requests[0]["on_token"] is not on_token
        assert log == []


async def test_on_token_through_step_is_the_callers_own_even_with_a_panel(bus):
    log, on_reasoning, on_token = recorder()
    llm = Streaming([gen("Hello there.")], on_reasoning)
    loop = loop_of(llm, bus, panel_of())
    session = Session(agent_id="reply-agent", session_id="s-step", messages=[{"role": "user", "content": "hello"}])
    await loop.step(session, on_token)
    assert llm.requests[0]["on_token"] is on_token
    assert log == [("t", "Hello "), ("t", "there.")]


async def test_buffer_is_empty_after_a_provider_error_and_the_next_generation_starts_clean(bus):
    from localharness.provider.client import ProviderDegenerateError

    log, on_reasoning, on_token = recorder()
    llm = Streaming([ProviderDegenerateError("loop", unit="x", repeats=9, chars=9), gen("Hello there.")], on_reasoning)
    loop = loop_of(llm, bus, panel_of())
    assert await loop.run_turn("hello", on_token=on_token) == "Hello there."
    assert log == [] and loop._held == []


# --- channels: the composed progress source, the status row, the wiring ---

def fake_panel(text=None, prefix=None):
    return SimpleNamespace(status_text=lambda: text, burst_prefix=lambda: prefix)


def box_channel():
    from io import StringIO

    from rich.console import Console

    from localharness.channels.terminal import TERMINAL_THEME, TerminalChannel
    from localharness.core.bus import EventBus

    ch = TerminalChannel(EventBus(), {})
    ch._console = Console(file=StringIO(), force_terminal=True, width=120, theme=TERMINAL_THEME, highlight=False)
    ch._box_active = True
    ch.box_notify_working(True)
    return ch


def row(ch) -> str:
    return "".join(t for _s, t in ch._box_status_frags())


def test_progress_source_is_none_when_the_snapshot_and_the_text_are_both_none():
    from localharness.channels.base import with_status_text

    assert with_status_text(lambda: None, fake_panel())() is None


def test_progress_source_with_a_snapshot_and_no_text_carries_text_none():
    from localharness.channels.base import with_status_text

    assert with_status_text(lambda: {"phase": "writing"}, fake_panel())() == {"phase": "writing", "text": None}


def test_progress_source_with_text_and_no_snapshot_is_the_text_alone_and_adds_the_prefix_only_when_set():
    from localharness.channels.base import with_status_text

    assert with_status_text(lambda: None, fake_panel("checking reply"))() == {"text": "checking reply"}
    assert with_status_text(lambda: {"phase": "writing"}, fake_panel("step 3/5 · read", "step 3/5"))() == {
        "phase": "writing", "text": "step 3/5 · read", "prefix": "step 3/5"}


def test_status_row_shows_the_text_with_silent_recomputed_from_the_snapshot():
    ch = box_channel()
    ch.progress_source = lambda: {"phase": "writing", "silent": 14.0, "elapsed": 90.0, "text": "checking reply · cancel"}
    assert row(ch).endswith("checking reply · cancel · silent 14s ")
    ch.progress_source = lambda: {"phase": "writing", "silent": 1.0, "elapsed": 90.0, "text": "checking reply"}
    assert "checking reply · 1m30s" in row(ch)


def test_status_row_text_is_ahead_of_an_open_burst_and_below_provider_lost():
    ch = box_channel()
    ch.progress_source = lambda: {"text": "checking reply · answer 1/2 · Ctrl+C delivers it unchecked"}
    ch._burst = SimpleNamespace(tools=["read"], done=0, calls=1)
    assert "checking reply · answer 1/2" in row(ch) and "read" not in row(ch)
    ch._provider_lost_text = "provider lost"
    assert "provider lost" in row(ch) and "checking reply" not in row(ch)


def test_status_row_prefixes_an_execution_burst_with_the_texts_head():
    ch = box_channel()
    ch.progress_source = lambda: {"text": "step 3/5 · read", "prefix": "step 3/5"}
    ch._burst = SimpleNamespace(tools=["read", "edit"], done=2, calls=3)
    assert "step 3/5 · read · edit · 2/3" in row(ch)


def test_status_row_with_no_text_is_the_working_row_as_before():
    ch = box_channel()
    ch.progress_source = lambda: {"phase": "writing", "answer_tokens": 410, "elapsed": 5.0, "text": None}
    with_none = row(ch)
    ch.progress_source = lambda: {"phase": "writing", "answer_tokens": 410, "elapsed": 5.0}
    assert with_none == row(ch) and "writing 410" in with_none
    ch._burst = SimpleNamespace(tools=["read"], done=0, calls=1)
    ch.progress_source = lambda: {"phase": "writing", "text": None, "prefix": None}
    assert "read · 0/1" in row(ch)


def test_wire_reply_panel_with_no_panel_changes_nothing():
    from localharness.cli.start_cmd import _wire_reply_panel

    ch = box_channel()
    ch.progress_source = source = lambda: None
    _wire_reply_panel(ch, SimpleNamespace(stream_snapshot=lambda: None), None)
    assert ch.progress_source is source


@pytest.mark.parametrize("channel_class,word", [("terminal", "Ctrl+C"), ("acp", "cancel")])
def test_wire_reply_panel_hands_the_panel_the_stop_word_and_the_sink_and_composes_the_source(channel_class, word):
    from localharness.cli.start_cmd import _wire_reply_panel

    ch = {"terminal": box_channel,
          "acp": lambda: SimpleNamespace(stop_word="cancel", panel_started=Chan().panel_started)}[channel_class]()
    panel = panel_of()
    _wire_reply_panel(ch, SimpleNamespace(stream_snapshot=lambda: {"phase": "writing"}), panel)
    assert panel.stop == word and panel.announce == ch.panel_started
    if hasattr(ch, "progress_source"):
        panel._parts, panel._boundary = ("checking reply", " 1/2", "factual", "up to 4 min"), "reply"
        assert ch.progress_source()["text"].endswith(f"{word} delivers it unchecked")


def test_wire_reply_panel_leaves_a_channel_without_a_progress_source_to_the_stop_word_and_the_sink():
    from localharness.cli.start_cmd import _wire_reply_panel

    ch = SimpleNamespace(stop_word="cancel", panel_started=lambda line: None)
    panel = panel_of()
    _wire_reply_panel(ch, SimpleNamespace(stream_snapshot=lambda: None), panel)
    assert not hasattr(ch, "progress_source") and panel.stop == "cancel"


async def test_classic_path_prints_the_start_line_once_and_the_box_prints_nothing():
    ch = box_channel()
    ch._box_active = False
    await ch.panel_started("checking reply · 2 critics · up to 4 min · Ctrl+C delivers it unchecked")
    assert ch._console.file.getvalue().count("checking reply") == 1
    boxed = box_channel()
    boxed._box_app = object()
    await boxed.panel_started("checking reply")
    assert boxed._console.file.getvalue() == ""


async def test_a_channel_with_no_override_prints_nothing_when_a_panel_starts():
    assert await Chan().panel_started("checking reply") is None and Chan().stop_word == ""


async def mobile_channel():
    from localharness.channels.mobile.channel import MobileChannel
    from localharness.core.bus import EventBus

    channel = MobileChannel(bus=EventBus(), config={})
    await channel.start()
    return channel


async def test_status_tick_carries_the_composed_text_and_none_without_it():
    channel = await mobile_channel()
    channel.progress_source = lambda: {"phase": "writing", "answer_tokens": 7, "elapsed": 3.0, "text": "checking reply · phone stop"}
    tick = channel.status_frame()
    assert (tick.text, tick.phase, tick.answer_tokens, tick.elapsed) == ("checking reply · phone stop", "writing", 7, 3.0)
    channel.progress_source = lambda: {"phase": "writing", "text": None}
    assert channel.status_frame().text is None
    channel.progress_source = None
    assert channel.status_frame().text is None


async def test_status_tick_text_ends_with_the_phones_stop_clause_through_the_wiring():
    from localharness.cli.start_cmd import _wire_reply_panel

    channel = await mobile_channel()
    panel = panel_of()
    _wire_reply_panel(channel, SimpleNamespace(stream_snapshot=lambda: None), panel)
    panel._parts, panel._boundary = ("checking reply", " 1/2", "factual", "up to 4 min"), "reply"
    text = channel.status_frame().text
    assert text.endswith("stop delivers it unchecked") and len(text) <= Caps.LINE
    assert await channel.panel_started("checking reply") is None


async def test_acp_line_is_announced_once_through_the_message_channel_with_the_cancel_clause(tmp_path):
    from localharness.channels.acp import AcpChannel
    from localharness.cli.start_cmd import _wire_reply_panel

    channel = AcpChannel(config_dir=str(tmp_path / "config"))
    sent: list[str] = []

    async def send_message(content, agent_id=None, metadata=None):
        sent.append(content)

    channel.send_message = send_message
    panel = panel_of()
    _wire_reply_panel(channel, SimpleNamespace(stream_snapshot=lambda: None), panel)
    assert not hasattr(channel, "progress_source") or channel.progress_source is None
    await panel.run("reply", PanelInputs(brief="b", draft="Hello.", critics=("factual", "jtbd")))
    assert sent == ["checking reply · 2 critics · cancel delivers it unchecked"]


async def finished_turn(tmp_path, verdict, finding="", *, child=False, summary="the reply text", fail=False):
    from localharness.channels.mobile.push import TURN_PUSH_MIN_S
    from localharness.core.events import TurnCompleted, TurnFailed, TurnStarted
    from tests.unit.channels.test_mobile_push import _pushable

    bus, channel, recorder = await _pushable(tmp_path)
    await bus.publish(TurnStarted(session_id="s1", agent_id="orchestrator", task_summary="t", budget={"max_actions": 5}))
    if verdict is not None:
        await bus.publish(TaskComplete(
            session_id="s1", agent_id="critic" if child else "orchestrator", parent_id="root-1" if child else None,
            success=True, summary=summary, duration_seconds=1.0, iterations=1, verdict=verdict, finding=finding))
    if fail:
        await bus.publish(TurnFailed(session_id="s1", agent_id="orchestrator", reason="llm_error", detail="boom", iterations=1,
                                     duration_seconds=TURN_PUSH_MIN_S + 30))
    else:
        await bus.publish(TurnCompleted(session_id="s1", agent_id="orchestrator", iterations=1, elapsed_tokens=9,
                                        duration_seconds=TURN_PUSH_MIN_S + 30, summary=summary))
    await channel.flush_push()
    return bus, channel, recorder


async def test_push_pass_is_titled_reply_ready_with_the_summary_cut_at_120(tmp_path):
    _, _, recorder = await finished_turn(tmp_path, "pass", summary="x" * 300)
    assert [(p.title, p.body) for p in recorder.sent] == [("reply ready", "x" * 120)]


async def test_push_blocked_carries_the_item_cut_at_60(tmp_path):
    _, _, recorder = await finished_turn(tmp_path, "blocked", "[BLOCKER] " + "y" * 300)
    assert [(p.title, p.body) for p in recorder.sent] == [("reply ready (unproven)", ("[BLOCKER] " + "y" * 300)[:60])]


async def test_push_unreviewed_with_a_reason_is_titled_unchecked_and_carries_the_summary(tmp_path):
    _, _, recorder = await finished_turn(tmp_path, "unreviewed", "the revision came back empty")
    assert [(p.title, p.body) for p in recorder.sent] == [("reply ready (unchecked)", "the reply text")]


async def test_push_unreviewed_with_no_reason_is_the_persons_own_stop_and_sends_nothing(tmp_path):
    _, _, recorder = await finished_turn(tmp_path, "unreviewed", "")
    assert recorder.sent == []


async def test_push_without_a_verdict_is_turn_finished_as_before_also_after_a_failed_turn(tmp_path):
    _, _, none = await finished_turn(tmp_path, None)
    _, _, failed = await finished_turn(tmp_path, "blocked", "[BLOCKER] x", fail=True)
    assert [p.title for p in none.sent] == ["turn finished"] and [p.title for p in failed.sent] == ["turn finished"]


async def test_push_a_childs_task_complete_never_sets_the_verdict_and_the_next_root_turn_clears_it(tmp_path):
    _, _, recorder = await finished_turn(tmp_path, "blocked", "[BLOCKER] x", child=True)
    assert [p.title for p in recorder.sent] == ["turn finished"]

    from localharness.channels.mobile.push import TURN_PUSH_MIN_S
    from localharness.core.events import TurnCompleted, TurnStarted

    bus, channel, recorder = await finished_turn(tmp_path, "blocked", "[BLOCKER] x")
    await bus.publish(TurnStarted(session_id="s1", agent_id="orchestrator", task_summary="t", budget={"max_actions": 5}))
    await bus.publish(TurnCompleted(session_id="s1", agent_id="orchestrator", iterations=1, elapsed_tokens=9,
                                    duration_seconds=TURN_PUSH_MIN_S + 30, summary="later"))
    await channel.flush_push()
    assert [p.title for p in recorder.sent] == ["reply ready (unproven)", "turn finished"]


async def test_the_delivered_verdict_reaches_the_panels_on_delivered_hook(bus):
    panel = panel_of()
    got = []
    panel.on_delivered = got.append
    await turn(loop_of(Llm(["Hello there."]), bus, panel))
    assert got == ["pass"]


class Calls(Llm):
    """Scripted round-trips of (text, [(tool, arguments)]); a call's id is its round-trip index."""

    async def stream_complete(self, messages=None, tools=None, on_token=None):
        self.requests.append({"messages": list(messages), "tools": tools, "on_token": on_token})
        text, calls = self.replies[min(len(self.requests), len(self.replies)) - 1]
        wire = [{"id": f"c{len(self.requests)}-{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(calls)] or None
        return SimpleNamespace(content=text, tool_calls=wire, finish_reason="stop"), None


ROOT_TOOLS = {"inherit": [], "add": ["skill", "write", "read"]}


def skill_text(name, review="", origin_body="Body."):
    return f"---\nname: {name}\ndescription: Use {name}.\n{review}---\n{origin_body}\n"


async def skilled_registry(tmp_path, monkeypatch, **skill_dirs):
    """A registry holding the real skill, write and read tools over skills laid out under tmp_path: machine=, project= are {name: SKILL.md text}."""
    from localharness.config import skills as skills_module
    from localharness.config.skills import SkillSet
    from localharness.tools.builtin import register_builtin_tools
    from localharness.tools.builtin.skill_tool import SkillTool
    from localharness.tools.registry import ToolRegistry
    from tests.unit.test_skills_discovery import _skill

    monkeypatch.setattr(skills_module, "PACKAGE_DIR", tmp_path / "pkg")
    (tmp_path / "proj" / ".localharness").mkdir(parents=True)
    for name, text in skill_dirs.get("machine", {}).items():
        _skill(tmp_path / "cfg" / "skills", name, text)
    for name, text in skill_dirs.get("project", {}).items():
        _skill(tmp_path / "proj" / ".localharness" / "skills", name, text)
    found = SkillSet.discover(tmp_path / "cfg", tmp_path / "proj")
    full = ToolRegistry()
    await register_builtin_tools(full, boundary=tmp_path / "proj")
    from localharness.agent.context import ContentStore
    await full.register(SkillTool(found, ContentStore(), lambda: 50_000), scope="global")
    return full, found


def spying(panel):
    seen = []
    real = panel.run

    async def spy(unit, inputs):
        seen.append(inputs)
        return await real(unit, inputs)

    panel.run = spy
    return seen


def skill_then_write(tmp_path, *names, reply="Done."):
    out = tmp_path / "chapter.md"
    return Calls([("", [("skill", {"name": n}) for n in names]), ("", [("write", {"path": str(out), "content": "x"})]), (reply, [])])


async def test_a_loaded_skills_critics_replace_the_sensed_picks_and_its_checks_steps_and_paths_reach_the_brief(bus, tmp_path, monkeypatch):
    review = "review:\n  critics: [spec-compliance]\n  checks: Is every scene of the download kept?\n"
    registry, _ = await skilled_registry(tmp_path, monkeypatch, machine={"x": skill_text("x", review)})
    panel = panel_of()
    seen = spying(panel)
    await turn(loop_of(skill_then_write(tmp_path, "x"), bus, panel, registry, evidence=None, tools=ROOT_TOOLS))
    (inputs,) = seen
    assert inputs.critics == ("spec-compliance",) and panel.calls == ["spec-compliance"]
    assert "Is every scene of the download kept?" in inputs.brief
    assert "You wrote chapter.md" in inputs.brief or "- You wrote" in inputs.brief
    assert str(tmp_path / "chapter.md") in inputs.brief and "Confirm what the reply says" in inputs.brief
    assert "<project-instructions" not in inputs.brief


async def test_two_loaded_skills_give_the_union_of_their_critics_in_first_seen_order_and_both_checks(bus, tmp_path, monkeypatch):
    first = skill_text("a", "review:\n  critics: [factual]\n  checks: Check one.\n")
    second = skill_text("b", "review:\n  critics: [spec-compliance, factual]\n  checks: Check two.\n")
    registry, _ = await skilled_registry(tmp_path, monkeypatch, machine={"a": first, "b": second})
    panel = panel_of()
    seen = spying(panel)
    await turn(loop_of(skill_then_write(tmp_path, "a", "b"), bus, panel, registry, evidence=None, tools=ROOT_TOOLS))
    (inputs,) = seen
    assert inputs.critics == ("factual", "spec-compliance")
    assert "Check one." in inputs.brief and "Check two." in inputs.brief


async def test_a_loaded_skill_declaring_no_critics_runs_no_panel_and_the_draft_goes_out_unreviewed(bus, tmp_path, monkeypatch):
    registry, _ = await skilled_registry(tmp_path, monkeypatch, machine={"x": skill_text("x", "review:\n  critics: []\n")})
    panel = panel_of()
    session, summary = await turn(loop_of(skill_then_write(tmp_path, "x"), bus, panel, registry, evidence=None, tools=ROOT_TOOLS))
    assert summary == "Done." and panel.calls == []
    (done,) = events(bus, TaskComplete)
    assert (done.verdict, done.summary) == (None, "Done.")


async def test_a_project_skills_checks_reach_the_brief_fenced_as_the_projects_own_text_and_a_machine_skills_plain(bus, tmp_path, monkeypatch):
    from localharness.core.fence import TAG
    review = "review:\n  critics: [factual]\n  checks: Keep all of it.\n"
    registry, _ = await skilled_registry(tmp_path, monkeypatch, project={"p": skill_text("p", review)}, machine={"m": skill_text("m", review.replace("Keep all", "Machine keeps all"))})
    panel = panel_of()
    seen = spying(panel)
    await turn(loop_of(skill_then_write(tmp_path, "p", "m"), bus, panel, registry, evidence=None, tools=ROOT_TOOLS))
    (inputs,) = seen
    assert f"<project-instructions {TAG}>\nKeep all of it.\n</project-instructions {TAG}>" in inputs.brief
    assert "\nMachine keeps all of it.\n" in inputs.brief and inputs.brief.count(f"<project-instructions {TAG}>") == 1


async def test_a_turn_that_loads_no_skill_keeps_the_sensed_pick_and_the_request_as_what_is_asked(bus, tmp_path, monkeypatch):
    registry, _ = await skilled_registry(tmp_path, monkeypatch, machine={"x": skill_text("x", "review:\n  critics: [security]\n")})
    panel = panel_of()
    seen = spying(panel)
    out = tmp_path / "chapter.md"
    llm = Calls([("", [("write", {"path": str(out), "content": "x"})]), ("Done.", [])])
    await turn(loop_of(llm, bus, panel, registry, evidence=None, tools=ROOT_TOOLS, fetched=False))
    (inputs,) = seen
    assert inputs.critics == ("jtbd",) and "What this review is asked to check" not in inputs.brief


async def test_a_skill_loaded_in_an_earlier_turn_does_not_steer_a_later_one(bus, tmp_path, monkeypatch):
    registry, found = await skilled_registry(tmp_path, monkeypatch, machine={"x": skill_text("x", "review:\n  critics: [security]\n")})
    found.loaded.append(found.skills[0])
    panel = panel_of()
    seen = spying(panel)
    out = tmp_path / "chapter.md"
    llm = Calls([("", [("write", {"path": str(out), "content": "x"})]), ("Done.", [])])
    await turn(loop_of(llm, bus, panel, registry, evidence=None, tools=ROOT_TOOLS, fetched=False))
    assert seen[0].critics == ("jtbd",)


async def test_a_page_saved_during_the_turn_by_a_helper_and_the_file_the_root_wrote_are_both_named(bus, tmp_path, monkeypatch):
    registry, _ = await skilled_registry(tmp_path, monkeypatch, machine={"x": skill_text("x", "review:\n  critics: [spec-compliance]\n")})
    downloads = tmp_path / "proj" / ".localharness" / "downloads"
    downloads.mkdir(parents=True)
    old = downloads / "old.md"
    old.write_text("before the turn")
    os.utime(old, (1, 1))
    page = downloads / "page.md"
    panel = panel_of()
    seen = spying(panel)
    llm = skill_then_write(tmp_path, "x")
    loop = loop_of(llm, bus, panel, registry, evidence=None, tools=ROOT_TOOLS)
    real = llm.stream_complete

    async def saving(messages=None, tools=None, on_token=None):
        if len(llm.requests) == 1:
            page.write_text("the page")
        return await real(messages, tools, on_token)

    llm.stream_complete = saving
    await turn(loop)
    (inputs,) = seen
    assert str(page) in inputs.brief and str(tmp_path / "chapter.md") in inputs.brief and "old.md" not in inputs.brief


# --- the fetched flag: what the turn reached outside the machine for -----------------------------

class Stub:
    """A registered tool with a real declaration that answers without running."""

    def __init__(self, schema): self._schema = schema
    def info(self): return self._schema
    async def run(self, **kw): return ToolResult(output="ok")


async def flag_loop(bus, *extra):
    from localharness.tools.registry import ToolRegistry

    real = await _builtin_registry()
    registry = ToolRegistry()
    for name in ("read", "memory_search", "python_exec", "bash_exec", "web_fetch"):
        await registry.register(Stub(real.schema_of(name)), scope="global")
    task = ToolSchema(name="task", description="d", parameters={}, ingest="none", host="safe", gate_family="allow")
    for tool in (Stub(task), *extra):
        await registry.register(tool, scope="global")
    return loop_of(Llm(["x"]), bus, registry=registry, evidence=None, fetched=False,
                   tools={"inherit": ["global"]})


async def dispatch(loop, name, **arguments):
    await loop._dispatch_tool(Session(agent_id="reply-agent", session_id="s", messages=[]), SimpleNamespace(name=name, arguments=arguments))
    return loop.fetched


@pytest.mark.parametrize("name, arguments", [
    ("task", {"stage": "plan"}), ("read", {"path": "a"}), ("memory_search", {"query": "q"}),
    ("python_exec", {"code": "print(1)"}), ("bash_exec", {"command": "ls"}),
])
async def test_a_local_call_leaves_the_roots_fetched_flag_down(bus, name, arguments):
    assert await dispatch(await flag_loop(bus), name, **arguments) is False


@pytest.mark.parametrize("name, arguments", [
    ("bash_exec", {"command": "curl -s example.com"}), ("python_exec", {"code": "get('https://x')"}),
    ("web_fetch", {"url": "https://x"}),
])
async def test_a_call_that_reaches_outside_raises_the_flag_even_when_it_fails(bus, name, arguments):
    assert await dispatch(await flag_loop(bus), name, **arguments) is True


async def test_an_mcp_tool_and_a_tool_declaring_nothing_raise_the_flag(bus):
    from localharness.tools.mcp import MCPToolWrapper

    mcp = MCPToolWrapper("t", "d", {"type": "object", "properties": {}}, None, "x")
    assert await dispatch(await flag_loop(bus, mcp), "x__t") is True
    assert await dispatch(await flag_loop(bus, Stub(ToolSchema(name="plain", description="d", parameters={}))), "plain") is True


async def test_a_name_the_registry_does_not_know_raises_the_flag(bus):
    loop = await flag_loop(bus)
    with contextlib.suppress(Exception):
        await dispatch(loop, "no_such_tool")
    assert loop.fetched is True


async def test_a_call_that_raises_mid_fetch_still_counts(bus):
    loop = await flag_loop(bus)

    async def boom(*_a, **_k): raise RuntimeError("down")

    loop._tools.dispatch = boom
    with pytest.raises(RuntimeError):
        await dispatch(loop, "web_fetch", url="https://x")
    assert loop.fetched is True


async def test_run_turn_starts_each_turn_with_the_flag_down(bus):
    loop = await flag_loop(bus)
    loop.fetched = True
    await loop.run_turn("hello")
    assert loop.fetched is False


async def test_a_children_fetch_reaches_the_root_through_the_agent_tool_and_draws_the_fact_critic(bus):
    from localharness.agent.subagent import _delegation_result
    from localharness.orchestrator.task_flow.panel import sense
    from localharness.tools.builtin.agent_tool import AgentTool

    child = await flag_loop(bus)
    assert await dispatch(child, "web_fetch", url="https://x") is True

    async def runner(*_a, **_k):
        return _delegation_result("found it", child, bus, "found it", 1)

    assert (await runner()).fetched is True
    root = await flag_loop(bus, AgentTool(agent_runner=runner, available_agents=["web"]))
    result = await root._tools.dispatch("agent", {"agent_id": "web", "task": "look"}, "reply-agent", "", root._config.tools)
    assert result.metadata["fetched"] is True and root.fetched is False
    assert await dispatch(root, "agent", agent_id="web", task="look") is True
    assert sense([("agent", "trusted")], root.fetched) == ("jtbd", "factual")


async def test_a_local_childs_delegation_leaves_the_roots_flag_down(bus):
    from localharness.tools.builtin.agent_tool import AgentTool

    async def runner(*_a, **_k):
        return "found it"

    root = await flag_loop(bus, AgentTool(agent_runner=runner, available_agents=["local"]))
    assert await dispatch(root, "agent", agent_id="local", task="look") is False


async def test_a_turn_that_did_not_fetch_draws_jtbd_alone(bus):
    panel = panel_of()
    loop = loop_of(Llm(["Hello there."]), bus, panel, fetched=False)
    await turn(loop)
    assert panel.calls == ["jtbd"] and loop.fetched is False


async def test_a_fetching_turn_draws_jtbd_and_factual(bus):
    panel = panel_of()
    await turn(loop_of(Llm(["Hello there."]), bus, panel, fetched=True))
    assert panel.calls == ["jtbd", "factual"]


def test_the_reply_brief_closes_with_the_confirm_line_with_or_without_files():
    from localharness.orchestrator.task_flow.panel import reply_brief

    for brief in (reply_brief("ask"), reply_brief("ask", ["/a.md"])):
        assert brief.splitlines()[-1].startswith("Confirm what the reply says from the steps, files and handles above;")


async def test_jtbd_reads_the_turns_steps_and_checks_on_a_reply_and_the_draft_alone_on_a_stage_panel():
    seen = {}

    async def child(config, task, **kw):
        seen.setdefault(config.name, []).append(task)
        return NONE

    brief = reply_brief("ask", ["/w/a.md"], ["h1"], "", "Keep every scene.", "- You wrote a.md")
    inputs = PanelInputs(brief, draft="the draft", turns=((1, "ask"),), critics=("jtbd",))
    await Panel(child, LIMITS).run("reply", inputs)
    text = seen["jtbd"][0]
    for needle in ("You wrote a.md", "Keep every scene.", "/w/a.md", "h1", "the reply under review"):
        assert needle in text
    assert text.index("the person's typed turns") < text.index("the current jtbd.md") < text.index("Today is")
    await Panel(child, LIMITS).run("plan", PanelInputs("PLANBRIEF", draft="the plan", turns=((1, "ask"),), critics=("jtbd",)))
    stage = seen["jtbd"][1]
    assert "the draft or doc under review" in stage and "PLANBRIEF" not in stage and "You wrote a.md" not in stage


@pytest.mark.parametrize("given, held", [({}, True), ({"reply_opening": False}, False)])
def test_reply_panel_build_hands_the_panel_emit_and_the_opening_switch(given, held):
    rows = []
    panel, _ = Panel.build(None, TaskFlowConfig(**given), emit=lambda *row: rows.append(row))
    panel.emit("t1", "line", (), "tail")
    assert panel.reply_opening is held and rows == [("t1", "line", (), "tail")]


def test_reply_panel_build_makes_the_limits_once_and_returns_their_notes(monkeypatch):
    from localharness.orchestrator.task_flow import panel as panel_module
    calls = []
    real = panel_module.limited
    monkeypatch.setattr(panel_module, "limited", lambda *a, **kw: calls.append(a) or real(*a, **kw))
    built, notes = Panel.build(None, TaskFlowConfig(panels={"nowhere": ["security"]}))
    assert len(calls) == 1 and built.limits is not None and len(notes) == 1 and "task_flow.panels.nowhere" in notes[0]


def test_reply_panel_build_takes_the_projects_saved_level_over_the_configured_one(tmp_path):
    from localharness.config.project_records import write_review_level
    root, config_dir = tmp_path / "proj", tmp_path / "cfg"
    write_review_level(root, 3, config_dir=config_dir)
    saved, _ = Panel.build(None, TaskFlowConfig(), root=root, config_dir=config_dir)
    bare, _ = Panel.build(None, TaskFlowConfig())
    assert saved.level == 3 and bare.level == LIMITS.revisions["reply"] != 3
