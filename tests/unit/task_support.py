"""Shared helpers for the task-flow tests."""
from __future__ import annotations

from types import SimpleNamespace

from localharness.agent.subagent import DelegationResult
from localharness.config.models import AgentConfig, TaskFlowConfig
from localharness.core.types import human_message
from localharness.orchestrator.task_flow import TaskFlow, verbs
from localharness.orchestrator.task_flow.filer import Docs, digest
from localharness.orchestrator.task_flow.panel import Panel
from localharness.orchestrator.task_flow.record import file_doc, set_verdict


TYPED = [human_message("fix login", "typed", 1)]


ROOT_TOOLS = ["read", "write", "edit", "bash_exec", "tool_result_get", "agent", "task", "skill"]


PLAN_TWO = "\n\n".join(
    f"## Step {n}: change {n}\nfiles: src/x{n}.py\ndepends_on: {'none' if n == 1 else n - 1}\ndone: x{n} changed" for n in (1, 2))


class Script:
    """A scripted run_config_child keyed by config.name that records every call."""

    def __init__(self, **answers):
        self.answers, self.calls = answers, []

    async def __call__(self, config, task, **kw):
        self.calls.append(SimpleNamespace(
            name=config.name, config=config, task=task, budget=kw.get("budget"), note=kw.get("request_note"),
            path=kw.get("compact_md_path"), pipeline=kw.get("pipeline"), handles=kw.get("grant_handles")))
        answer = self.answers.get(config.name, "NONE")
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if callable(answer):
            answer = await answer(config, task)
        return answer if isinstance(answer, DelegationResult) else DelegationResult(
            text="SUBAGENT RUN COMPLETE\n" + answer, raw=answer)

    def named(self, name):
        return [c for c in self.calls if c.name == name]


def make_flow(tmp_path, answers=None, cap=None, bus=None, messages=TYPED):
    root = tmp_path / "proj" / ".localharness"
    root.mkdir(parents=True)
    script, rows, excluded = Script(**(answers or {})), [], []
    config = AgentConfig(name="root", role="r", task_flow=TaskFlowConfig(flow_cap_minutes=cap))
    emit, docs = (lambda *row: rows.append(row)), Docs(root, True, "a", tmp_path / "scratch")
    flow = TaskFlow(panel=Panel.build(script, config.task_flow, emit=emit, docs=docs)[0], run_config_child=script, emit=emit,
                    exclude=excluded.append, docs=docs, config=config, root_tools=ROOT_TOOLS, messages=lambda: messages, bus=bus)
    return flow, script, rows, excluded


BLOCKER_LINE = "[BLOCKER] the step did the step — src/x1.py was never touched — example fix: touch it"


class Bus:
    def __init__(self):
        self.subs = []

    def subscribe(self, kind, handler):
        self.subs.append((kind, handler))
        return len(self.subs) - 1

    def unsubscribe(self, handle):
        self.subs[handle] = (None, None)

    def publish(self, event):
        for kind, handler in self.subs:
            if kind and isinstance(event, kind):
                handler(event)

    @property
    def live(self):
        return [s for s in self.subs if s[0]]


async def planned(tmp_path, answers=None, **kw):
    flow, script, rows, excluded = make_flow(tmp_path, answers, **kw)
    flow.open("fix login", 1)
    await flow.run("new", "Objective: fix login · turn 1")
    await flow.run("plan", PLAN_TWO)
    return flow, script, rows, excluded


BOX = ("/task stop (after this unit)", "Ctrl+C (now)")


DECISIONS = ("decisions.md", None)


PLAN_ROW = ("plan.md", None)


def command(flow, args, turn=2, levers=BOX):
    return verbs.task_command(flow, args, turn=turn, running=False, levers=levers)


def staged(tmp_path, decisions=None, plan=None, messages=TYPED, stage=None, filed=3, blockers=2):
    flow, *_ = make_flow(tmp_path, messages=messages)
    flow.open("fix login", 1)
    for boundary, key, verdict in (("new", DECISIONS, decisions), ("plan", PLAN_ROW, plan)):
        if verdict:
            file_doc(flow.record, boundary, key, digest(key[0]))
            set_verdict(flow.record, key, verdict)
            flow.record.filed_turn[boundary] = filed
            flow.record.counts[boundary].blockers, flow.record.counts[boundary].used = blockers, 3
            flow.record.counts[boundary].previous = blockers + 1
    flow.record.stage = stage or ("plan" if plan else "new")
    return flow


class FlowChannel:
    channel_id = "terminal"

    def __init__(self, levers=BOX):
        self.notices, self.sent, self.echoed, self._levers = [], [], [], levers

    def levers(self):
        return self._levers

    async def send_notice(self, line):
        self.notices.append(line)

    async def send_message(self, text, agent_id=None, metadata=None):
        self.sent.append(text)

    def box_set_queued(self, n):
        pass

    async def box_echo_prompt(self, text, annotation=""):
        self.echoed.append((text, annotation))

    def box_flash_decision(self, text):
        pass


class FlowAgent:
    turn = 1
    current_session_id = "s1"
    _config = type("Config", (), {"name": "root", "context": type("Context", (), {"max_image_tokens": 100})()})()

    def __init__(self, body):
        self.body, self.calls, self.nudges = body, [], []

    async def run_turn(self, task, on_token=None, subtype="request", **kw):
        self.calls.append((task, subtype))
        await self.body(task)

    def stop_turn(self, task):
        task.cancel()

    def clear(self):
        self.cleared = True

    def push_user_nudge(self, text, subtype="request"):
        self.nudges.append(text)


def flow_repl(flow, body=None, levers=BOX):
    from unittest.mock import AsyncMock

    from localharness.cli.repl import OrchestratorREPL
    from localharness.orchestrator.cards import AgentCardRegistry
    from localharness.orchestrator.router import AgentCreationFlow

    async def idle(task):
        pass

    channel, agent = FlowChannel(levers), FlowAgent(body or idle)
    repl = OrchestratorREPL(orchestrator=AgentCreationFlow(AgentCardRegistry()), agent_loop=agent, channel=channel,
                            bus=AsyncMock(), task_flow=flow)
    return repl, channel, agent


async def planned_flow(tmp_path):
    flow, script, *_ = await planned(tmp_path)
    flow.end_turn()
    return flow


def answered(raw: str, reason: str | None = None) -> DelegationResult:
    return DelegationResult(text="SUBAGENT RUN COMPLETE\n" + raw, raw=raw, terminated_reason=reason)


NONE = answered("NONE")


def sequenced(answers):
    calls = []

    async def child(config, task, **kw):
        calls.append((config.name, kw["budget"][1]))
        queue = answers.get(config.name, [NONE])
        return queue.pop(0) if len(queue) > 1 else queue[0]

    child.calls = calls
    return child
