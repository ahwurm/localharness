"""The spine of a task: where it is kept, how it is made, rewritten and read, and the gate's question that decides it."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from localharness.agent.context import ContextManager
from localharness.agent.gate import PermissionGate
from localharness.agent.loop import AgentLoop
from localharness.agent.permissions import PermissionEvaluator
from localharness.config.grants import GrantStore
from localharness.config.models import AgentConfig
from localharness.core.bus import EventBus
from localharness.orchestrator.task_flow.filer import Docs, Spine
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.registry import ToolRegistry

JOB = "Job: export the orders as CSV\nAsks: one file per month"


@pytest.fixture
def ws(tmp_path, monkeypatch):
    home = (tmp_path / "home").resolve()
    (home / ".localharness").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_DIR", str(home / ".localharness"))
    project = (home / "proj").resolve()
    (project / ".localharness").mkdir(parents=True)
    return project


def gate_of(project, tmp_path, **kw) -> PermissionGate:
    kw = {"boundary": project, "mode": "guarded", "has_review_surface": True, **kw}
    return PermissionGate(workspace=project, grants=GrantStore(tmp_path / "grants.yaml"), **kw)


async def loop_of(gate) -> AgentLoop:
    full = ToolRegistry()
    await register_builtin_tools(full)
    return AgentLoop(
        config=AgentConfig.model_validate({"name": "root", "role": "Test agent."}), llm=SimpleNamespace(), bus=EventBus(),
        context_manager=ContextManager(), tool_registry=ToolRegistry.from_allowed(["write"], base_registry=full),
        permission_evaluator=PermissionEvaluator(), gate=gate)


async def test_spine_tracer_the_loop_asks_the_gate_and_the_walk_makes_and_reads_back_the_project_spine(ws, tmp_path):
    folder = ws / ".localharness"
    loop = await loop_of(gate_of(ws, tmp_path))
    spine = Spine.make(Docs(folder, True, "root", None), folder, loop.would_write, JOB, 1000.0)
    assert spine.path == folder / "tasks" / "t1.md"
    assert (folder / "tasks" / ".gitignore").read_text() == "*\n"
    assert spine.ignored is True
    assert spine.read() == (JOB, len(JOB.encode()))
    header, text = spine.shown(900.0, 1000.0)
    assert header.startswith("task t1 · ") and "written 0 min ago" in header and text == JOB
