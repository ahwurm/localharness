"""Shared helpers for the task-flow tests."""
from __future__ import annotations

import os
from types import SimpleNamespace

from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import ToolMeta
from localharness.agent.subagent import DelegationResult
from localharness.config.grants import GrantStore
from localharness.config.models import TaskFlowConfig
from localharness.core.types import human_message
from localharness.orchestrator.task_flow import TaskFlow, verbs
from localharness.orchestrator.task_flow.filer import Docs
from localharness.orchestrator.task_flow.panel import Panel


TYPED = [human_message("fix login", "typed", 1)]


JOB = "Job: export the orders as CSV\nAsks: one file per month"


WRITE_META = ToolMeta(destructive=True, group="fs.write")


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


def make_flow(tmp_path, answers=None, messages=TYPED, project=True, would_write=lambda path, text: True, evidence=None,
              config=None, state=None):
    """`(flow, script, rows)`; `state` keeps the harness's own folder apart from the project's, as a private run's is."""
    root = tmp_path / "proj" / ".localharness"
    root.mkdir(parents=True, exist_ok=True)
    if state is not None:
        state.mkdir(parents=True, exist_ok=True)
    script, rows = Script(**(answers or {})), []
    emit, docs = (lambda *row: rows.append(row)), Docs(state or root, True, "a", tmp_path / "scratch")
    flow = TaskFlow(panel=Panel.build(script, config or TaskFlowConfig(), emit=emit, docs=docs)[0], emit=emit, docs=docs,
                    project=root if project else None, would_write=would_write, turn_evidence=lambda: evidence,
                    messages=lambda: messages)
    return flow, script, rows


async def opened(tmp_path, doc=JOB, **kw):
    """A flow with t1 open."""
    flow = make_flow(tmp_path, **kw)[0]
    await flow.open(doc)
    return flow


def gate_of(project, tmp_path, **kw) -> PermissionGate:
    kw = {"boundary": project, "mode": "guarded", "has_review_surface": True, **kw}
    return PermissionGate(workspace=project, grants=GrantStore(tmp_path / "grants.yaml"), **kw)


def would(gate):
    return lambda path, text: gate.would_allow(path, text, WRITE_META, agent_id="root")


def home_project(tmp_path, monkeypatch):
    """A project under a home of its own, with the machine's config folder pointed there."""
    home = (tmp_path / "home").resolve()
    (home / ".localharness").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_DIR", str(home / ".localharness"))
    project = (home / "proj").resolve()
    (project / ".localharness").mkdir(parents=True)
    return project


def link(at, target) -> None:
    """A symlink, or on Windows without the privilege a junction, which the walk must refuse too."""
    try:
        at.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(str(target), str(at))


BOX = ("Ctrl+C (now)", "Ctrl+C (now)")


def command(flow, args, levers=BOX):
    return verbs.task_command(flow, args, levers=levers)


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
