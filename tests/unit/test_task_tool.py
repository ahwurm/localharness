"""The `task` tool over a TaskFlow: its declaration, its three calls, what each writes, tells and reads."""
import asyncio
import dataclasses
import json
import os
from types import SimpleNamespace

import pytest

from localharness.agent.subagent import _config_child_allowed
from localharness.config.models import AgentConfig, TaskFlowConfig, ToolConfig
from localharness.core.run_folder import SCRATCH_SENTENCE
from localharness.orchestrator.task_flow import CHECK_TAKES, CLEAN_READ, NO_TASK, NOTHING_NEW, READER_GONE, REVIEW_OFF_READ
from localharness.orchestrator.task_flow.panel import PanelInputs
from localharness.orchestrator.task_flow.runner import NO_SCRATCH, scratch_line
from localharness.tools.builtin.task_tool import TaskTool, description
from localharness.tools.capabilities import is_exec, is_host_dangerous
from localharness.core.events import TaskComplete
from tests.unit.task_support import BOX, JOB, answered, gate_of, home_project, link, make_flow, would
from tests.unit.test_reply_panel import Chan, Llm, loop_of, turn

CLAIM = "the export writes one file per month"
FINDING = "[WARNING] the export was never run — only the writer was read"
ADVICE = "[WARNING] the second ask has no check — nothing would fail if the file were empty"
CUT = answered("", "budget_exhausted")


async def boom(config, task):
    raise RuntimeError("the model is gone")


def seen(*handles):
    return [("bash_exec", None, h) for h in handles], ["orders.csv"], list(handles)


def project_of(tmp_path):
    return tmp_path / "proj" / ".localharness"


def told(rows):
    return [r[0] for r in rows if r[1:] == ("", (), "")]


async def run(flow, stage, doc=None, tool=None):
    return (await (tool or TaskTool(flow))._execute(stage=stage, **({} if doc is None else {"doc": doc}))).output


def refused(result, text):
    assert result.success is False and result.error_type == "validation_error" and result.output == ""
    assert text in result.error, result.error


def test_task_tool_info_declares_host_dangerous_and_only_stage_and_doc(tmp_path):
    info = TaskTool(make_flow(tmp_path)[0]).info()
    assert (info.name, info.group, info.gate_family, info.ingest, info.host, info.result_origin) == (
        "task", "task", "allow", "none", "dangerous", "untrusted")
    assert set(info.parameters["properties"]) == {"stage", "doc"}
    assert info.parameters["properties"]["stage"]["enum"] == ["open", "check", "close"]
    assert info.parameters["required"] == ["stage"]


def test_task_tool_the_floor_reads_task_as_host_dangerous_and_not_an_exec_surface(tmp_path):
    info = TaskTool(make_flow(tmp_path)[0]).info()
    assert is_host_dangerous(info) is True and is_exec(info) is False


def test_task_tool_description_is_the_contract_sentence_then_the_four_calls(tmp_path):
    text = TaskTool(make_flow(tmp_path)[0]).info().description
    assert text.splitlines()[:6] == [
        "For a job of more than a few steps, open a task. Its spine is the note you and your helpers work from when "
        "your context is cleared. Spines of earlier tasks stay in .localharness/tasks/.",
        'task(stage="open", doc=…): Before a long job. The spine\'s first cut: the job in one line, what was asked and '
        "what will show each ask, what you cannot check here, what the person can try first. A reader looks for how it "
        "fails. Advice only.",
        'task(stage="open"): Reads the open task\'s spine back.',
        'task(stage="check", doc=…): When a piece works. What works and the result that shows it. A reader checks it '
        "against the spine and the turn's real results.",
        'task(stage="close"): The job is over, or has changed. The file stays.',
        "A doc is at most 4000 bytes."]
    assert text.splitlines()[6] == f"Scratch is the folder your note names. {SCRATCH_SENTENCE}" and len(text.splitlines()) == 7
    assert TaskTool(make_flow(tmp_path / "again")[0]).info().description == text


async def test_task_tool_open_writes_the_project_spine_with_its_gitignore_tells_the_person_and_returns_advice(tmp_path):
    flow, script, rows = make_flow(tmp_path, answers={"big-picture": FINDING})
    out = await run(flow, "open", JOB)
    tasks = project_of(tmp_path) / "tasks"
    assert (tasks / "t1.md").read_text() == JOB and (tasks / ".gitignore").read_text() == "*\n"
    assert told(rows) == ["t1 · opened by the agent · Job: export the orders as CSV · /task",
                          f"t1 · note at {tasks / 't1.md'} · git ignores it"]
    head, _, advice = out.partition("\n")
    assert head == f"t1 opened · {tasks / 't1.md'}"
    assert "big-picture: [WARNING] the export was never run — only the writer was read" in advice
    assert [c.name for c in script.calls] == ["big-picture"] and flow.spine.n == 1


@pytest.mark.parametrize("doc", ["# Orders export", "depends_on: Step 1\n## Step 1: export", "x", "a" * 4000, "é" * 2000],
                         ids=["a-heading", "depends-on", "one-letter", "4000-ascii", "2000-accented"])
async def test_task_tool_no_doc_under_the_cap_is_refused_for_its_shape(tmp_path, doc):
    flow = make_flow(tmp_path)[0]
    assert (await run(flow, "open", doc)).startswith("t1 opened · ")
    assert flow.spine.path.read_text() == doc


async def test_task_tool_a_doc_one_byte_over_the_cap_is_refused_naming_it_and_nothing_is_made(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    assert await run(flow, "open", "a" * 4001) == "a doc is at most 4000 bytes; this one is 4001"
    assert flow.spine is None and rows == [] and script.calls == [] and not (project_of(tmp_path) / "tasks").exists()
    assert (await run(flow, "open", "é" * 2001)).endswith("this one is 4002")


@pytest.mark.parametrize("kw", [{"project": False}, {"would_write": lambda path, text: False}], ids=["no_project", "gate_says_no"])
async def test_task_tool_open_writes_nothing_under_the_project_where_the_gate_says_no_or_there_is_no_project(tmp_path, kw):
    state = tmp_path / "state"
    flow, script, rows = make_flow(tmp_path, state=state, **kw)
    out = await run(flow, "open", JOB)
    assert out.startswith(f"t1 opened · {state / 'agents' / 'a' / 'tasks' / 't1.md'}")
    assert (state / "agents" / "a" / "tasks" / "t1.md").read_text() == JOB
    assert not (project_of(tmp_path) / "tasks").exists() and list(project_of(tmp_path).iterdir()) == []
    assert told(rows) == ["t1 · opened by the agent · Job: export the orders as CSV · /task"] and flow.pointed is False


@pytest.mark.parametrize("component", [".localharness", "tasks"])
async def test_task_tool_a_link_at_the_projects_folder_or_at_tasks_is_the_walks_refusal_and_no_task_opens(tmp_path, component):
    state, folder, outside = tmp_path / "state", project_of(tmp_path), tmp_path / "outside"
    flow, script, rows = make_flow(tmp_path, state=state)
    outside.mkdir()
    if component == "tasks":
        link(folder / "tasks", outside)
    else:
        folder.rmdir()
        link(folder, outside)
    out = await run(flow, "open", JOB)
    assert "a link or not a folder; the filer does not follow it" in out and "\n" not in out
    assert flow.spine is None and flow.pointed is False and rows == [] and script.calls == []
    assert list(outside.iterdir()) == [] and not (state / "agents").exists() and not (tmp_path / "scratch" / "t1").exists()
    assert await run(flow, "open") == NO_TASK


async def test_task_tool_a_no_from_the_gate_with_a_link_at_tasks_keeps_the_spine_in_the_harness_folder(tmp_path):
    state, outside = tmp_path / "state", tmp_path / "outside"
    flow, script, rows = make_flow(tmp_path, would_write=lambda path, text: False, state=state)
    outside.mkdir()
    link(project_of(tmp_path) / "tasks", outside)
    assert (await run(flow, "open", JOB)).startswith(f"t1 opened · {state / 'agents' / 'a' / 'tasks' / 't1.md'}")
    assert list(outside.iterdir()) == []


async def test_task_tool_a_harness_folder_that_is_a_link_is_the_walks_refusal_too(tmp_path):
    state, outside = tmp_path / "state", tmp_path / "outside"
    flow, script, rows = make_flow(tmp_path, project=False, state=state)
    outside.mkdir()
    (state / "agents" / "a").mkdir(parents=True)
    link(state / "agents" / "a" / "tasks", outside)
    out = await run(flow, "open", JOB)
    assert "a link or not a folder; the filer does not follow it" in out
    assert flow.spine is None and rows == [] and script.calls == [] and list(outside.iterdir()) == []


async def test_task_tool_a_rewrite_through_a_folder_that_became_a_link_returns_the_walks_sentence_and_the_task_stays_open(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    await run(flow, "open", JOB)
    spine, reads, tasks, moved = flow.spine, len(script.calls), project_of(tmp_path) / "tasks", tmp_path / "moved"
    tasks.rename(moved)
    link(tasks, moved)
    rows.clear()
    out = await run(flow, "open", "Job: something else")
    assert "a link or not a folder; the filer does not follow it" in out
    assert flow.spine is spine and len(script.calls) == reads and rows == []
    assert (moved / "t1.md").read_text() == JOB
    assert "not readable" in await run(flow, "open")


def lines_told(rows, marker):
    return [line for line in told(rows) if marker in line]


async def test_task_tool_the_path_line_is_told_once_a_session_and_git_ignores_it_only_when_this_make_wrote_the_gitignore(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    await run(flow, "open", JOB)
    path = project_of(tmp_path) / "tasks" / "t1.md"
    assert lines_told(rows, "note at") == [f"t1 · note at {path} · git ignores it"] and flow.pointed is True
    assert await run(flow, "close") == f"t1 closed; its note stays at {path}"
    await run(flow, "open", "Job: a second job")
    assert flow.spine.n == 2 and len(lines_told(rows, "note at")) == 1 and len(lines_told(rows, "opened by the agent")) == 2


@pytest.mark.parametrize("gitignore", [True, False], ids=["gitignore_already_there", "folder_the_person_made"])
async def test_task_tool_the_path_line_leaves_out_git_ignores_it_for_a_folder_this_make_did_not_write(tmp_path, gitignore):
    flow, script, rows = make_flow(tmp_path)
    tasks = project_of(tmp_path) / "tasks"
    tasks.mkdir()
    if gitignore:
        (tasks / ".gitignore").write_text("*\n!keep\n")
    await run(flow, "open", JOB)
    assert lines_told(rows, "note at") == [f"t1 · note at {tasks / 't1.md'}"]
    assert ((tasks / ".gitignore").read_text() if gitignore else None) == ("*\n!keep\n" if gitignore else None)
    assert (tasks / ".gitignore").exists() is gitignore


async def test_task_tool_the_path_line_waits_for_the_first_spine_that_lands_in_the_project(tmp_path):
    state = tmp_path / "state"
    flow, script, rows = make_flow(tmp_path, would_write=lambda path, text: False, state=state)
    await run(flow, "open", JOB)
    assert lines_told(rows, "note at") == [] and flow.pointed is False
    await run(flow, "close")
    flow.would_write = lambda path, text: True
    await run(flow, "open", "Job: a second job")
    assert lines_told(rows, "note at") == [f"t1 · note at {project_of(tmp_path) / 'tasks' / 't1.md'} · git ignores it"]
    assert flow.pointed is True


async def test_task_tool_the_path_line_is_marked_told_even_where_nothing_is_sent(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    flow.panel.reply_rows = False
    await run(flow, "open", JOB)
    assert rows == [] and flow.pointed is True and flow.spine.in_project


def test_task_tool_no_model_facing_text_names_a_task_folder_the_model_may_not_write(tmp_path):
    flow = make_flow(tmp_path)[0]
    bare = dataclasses.replace(flow.docs, scratch_root=None)
    for text in (description(flow), description(SimpleNamespace(docs=bare)), NO_SCRATCH):
        assert "not yours to write" not in text and "task folder" not in text
    assert description(SimpleNamespace(docs=bare)).splitlines()[-1] == NO_SCRATCH


async def test_task_tool_the_scratch_line_names_the_scratch_and_no_task_folder(tmp_path):
    flow = make_flow(tmp_path)[0]
    await run(flow, "open", JOB)
    line = scratch_line(flow)
    assert str(flow.docs.scratch(1)) in line and SCRATCH_SENTENCE in line
    assert "not yours to write" not in line and "task folder" not in line


async def test_task_tool_a_session_that_turns_read_only_refuses_the_next_rewrite_and_leaves_the_note(tmp_path, monkeypatch):
    project = home_project(tmp_path, monkeypatch)
    gate = gate_of(project, tmp_path)
    flow, script, rows = make_flow(tmp_path / "home", would_write=would(gate), state=tmp_path / "state")
    await run(flow, "open", JOB)
    path = flow.spine.path
    assert path == project / ".localharness" / "tasks" / "t1.md"
    gate.mode = "read-only"
    rows.clear()
    assert await run(flow, "open", "Job: something else") == f"the gate would not let this write to {path} through, so the note is as it was"
    assert path.read_text() == JOB and flow.spine.written == JOB and len(script.calls) == 1 and rows == []
    assert JOB in flow.note()


async def test_task_tool_open_with_a_task_open_writes_the_same_file_again(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    await run(flow, "open", JOB)
    path = flow.spine.path
    out = await run(flow, "open", "Job: the revised export")
    assert out.startswith(f"t1 written · {path}\n") and path.read_text() == "Job: the revised export"
    assert sorted(p.name for p in path.parent.iterdir()) == [".gitignore", "t1.md"] and flow.spine.n == 1
    assert len(lines_told(rows, "opened by the agent")) == 1 and len(script.named("big-picture")) == 2


async def test_task_tool_open_bare_reads_the_spine_back_and_with_no_task_says_how_to_open_one(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    assert await run(flow, "open") == NO_TASK == 'no task is open; task(stage="open", doc=…) opens one'
    await run(flow, "open", JOB)
    reads = len(script.calls)
    out = await run(flow, "open")
    assert out.startswith(f"task t1 · {flow.spine.path}") and JOB in out and len(script.calls) == reads


async def test_task_tool_check_needs_an_open_task_and_says_how_to_open_one(tmp_path):
    flow, script, rows = make_flow(tmp_path, evidence=seen("h1"))
    assert await run(flow, "check", CLAIM) == NO_TASK
    assert script.calls == [] and rows == [] and flow.spine is None


async def test_task_tool_check_with_no_doc_says_what_it_takes_and_a_doc_over_the_cap_is_refused(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    await run(flow, "open", JOB)
    reads = len(script.calls)
    assert await run(flow, "check") == CHECK_TAKES == "check takes doc: what works and the result that shows it"
    assert await run(flow, "check", "  \n") == CHECK_TAKES
    assert await run(flow, "check", "a" * 4001) == "a doc is at most 4000 bytes; this one is 4001"
    assert len(script.calls) == reads


async def test_task_tool_check_runs_spec_compliance_on_the_claim_with_the_turns_handles(tmp_path):
    flow, script, rows = make_flow(tmp_path, answers={"spec-compliance": FINDING}, evidence=seen("h1"))
    await run(flow, "open", JOB)
    flow.turn_evidence = lambda: seen("h1", "h2")
    out = await run(flow, "check", CLAIM)
    (call,) = script.named("spec-compliance")
    assert call.handles == ["h1", "h2"] and CLAIM in call.task and "orders.csv" in call.task and "fix login" in call.task
    assert "spec-compliance: [WARNING] the export was never run — only the writer was read" in out
    assert flow.spine.path.read_text() == JOB and len(script.named("big-picture")) == 1


async def test_task_tool_a_second_open_or_check_with_no_new_result_runs_no_reader(tmp_path):
    flow, script, rows = make_flow(tmp_path, evidence=seen("h1"))
    await run(flow, "open", JOB)
    assert flow.mark == frozenset({"h1"})
    assert NOTHING_NEW == "nothing new since the last read"
    assert await run(flow, "check", CLAIM) == NOTHING_NEW
    out = await run(flow, "open", "Job: the revised export")
    assert out == f"t1 written · {flow.spine.path}\nnothing new since the last read"
    assert flow.spine.path.read_text() == "Job: the revised export" and len(script.calls) == 1


@pytest.mark.parametrize("evidence", [([], [], []), None], ids=["a_turn_with_no_results", "no_content_store"])
async def test_task_tool_a_turn_with_no_results_is_a_bound_and_no_store_is_not(tmp_path, evidence):
    flow, script, rows = make_flow(tmp_path, evidence=evidence)
    await run(flow, "open", JOB)
    second = await run(flow, "check", CLAIM)
    assert (second == NOTHING_NEW) is (evidence is not None) and len(script.calls) == (1 if evidence else 2)


async def test_task_tool_a_new_result_runs_the_reader_again_and_a_reply_review_does_not_move_the_mark(tmp_path):
    flow, script, rows = make_flow(tmp_path, evidence=seen("h1"))
    await run(flow, "open", JOB)
    flow.turn_evidence = lambda: seen("h1", "h2")
    assert await run(flow, "check", CLAIM) == CLEAN_READ == "the reader found nothing to note"
    assert len(script.named("spec-compliance")) == 1 and flow.mark == frozenset({"h1", "h2"})
    await flow.panel.run("reply", PanelInputs("fix login", draft="done", turns=((1, "fix login"),), handles=("h9",)))
    assert len(script.named("jtbd")) == 1 and flow.mark == frozenset({"h1", "h2"})
    flow.turn_evidence = lambda: seen("h1", "h2", "h9")
    assert await run(flow, "check", CLAIM) == CLEAN_READ and len(script.named("spec-compliance")) == 2


@pytest.mark.parametrize("how", ["raises", "cut", "stopped"])
async def test_task_tool_a_reader_that_raises_is_cut_or_is_stopped_leaves_the_mark_and_the_next_call_reads_again(
        tmp_path, monkeypatch, how):
    answers = {"raises": {"spec-compliance": boom}, "cut": {"spec-compliance": CUT}}.get(how, {})
    flow, script, rows = make_flow(tmp_path, answers=answers, evidence=seen("h1"))
    await run(flow, "open", JOB)
    flow.turn_evidence = lambda: seen("h1", "h2")
    before = flow.mark
    assert before == frozenset({"h1"})
    if how == "stopped":
        real, stops = flow.panel.run, []

        async def stop_once(boundary, inputs):
            if not stops:
                stops.append(boundary)
                raise asyncio.CancelledError
            return await real(boundary, inputs)

        monkeypatch.setattr(flow.panel, "run", stop_once)
        with pytest.raises(asyncio.CancelledError):
            await flow.check(CLAIM)
    else:
        first = await flow.check(CLAIM)
        assert first == READER_GONE == "no reader finished; nothing was read" and CLEAN_READ not in first
    assert flow.mark == before
    launched = len(script.named("spec-compliance"))
    assert launched == (0 if how == "stopped" else 1 if how == "raises" else 2)
    assert (await flow.check(CLAIM)) != NOTHING_NEW and len(script.named("spec-compliance")) > launched


async def test_task_tool_a_reader_that_finishes_moves_the_mark_and_the_same_call_then_reads_nothing_new(tmp_path):
    flow, script, rows = make_flow(tmp_path, evidence=seen("h1"))
    await run(flow, "open", JOB)
    flow.turn_evidence = lambda: seen("h1", "h2")
    assert await flow.check(CLAIM) == CLEAN_READ and flow.mark == frozenset({"h1", "h2"})
    assert await flow.check(CLAIM) == NOTHING_NEW and len(script.named("spec-compliance")) == 1


async def test_task_tool_a_panel_where_one_reader_filed_and_another_was_cut_returns_what_was_found_and_leaves_the_mark(tmp_path):
    flow, script, rows = make_flow(tmp_path, answers={"spec-compliance": FINDING, "security": CUT},
                                   evidence=seen("h1"), config=TaskFlowConfig(panels={"check": ["security"]}))
    await run(flow, "open", JOB)
    flow.turn_evidence = lambda: seen("h1", "h2")
    out = await flow.check(CLAIM)
    assert out != READER_GONE and CLEAN_READ not in out
    assert "spec-compliance: [WARNING] the export was never run — only the writer was read" in out
    assert "security: [NOTE] critic security returned nothing readable" in out
    assert flow.mark == frozenset({"h1"}) and await flow.check(CLAIM) != NOTHING_NEW


async def test_task_tool_with_no_content_store_every_call_reads(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    outs = [await run(flow, "open", JOB), await run(flow, "check", CLAIM), await run(flow, "check", CLAIM)]
    assert len(script.calls) == 3 and flow.mark is None and not any(NOTHING_NEW in o for o in outs)
    for call in script.calls:
        assert call.handles is None
        assert "the result handles granted to you" not in call.task and "the files this turn read" not in call.task


async def test_task_tool_with_the_review_off_no_reader_runs_and_open_says_so(tmp_path):
    flow, script, rows = make_flow(tmp_path, evidence=seen("h1"))
    flow.panel.level = 0
    out = await run(flow, "open", JOB)
    assert out == f"t1 opened · {flow.spine.path}\nthe review is off; no reader read it" and REVIEW_OFF_READ in out
    assert await run(flow, "check", CLAIM) == REVIEW_OFF_READ
    assert script.calls == [] and flow.spine.path.read_text() == JOB and flow.mark is None
    assert not any(r[1].endswith("panel running") for r in rows)


async def test_task_tool_close_removes_the_scratch_keeps_the_file_and_tells_the_person(tmp_path):
    flow, script, rows = make_flow(tmp_path)
    await run(flow, "open", JOB)
    path, scratch = flow.spine.path, flow.docs.scratch(1)
    (scratch / "orders.csv").write_text("a,b\n")
    rows.clear()
    assert await run(flow, "close") == f"t1 closed; its note stays at {path}"
    assert path.read_text() == JOB and not scratch.exists() and flow.spine is None and flow.note() == ""
    assert told(rows) == [f"t1 · closed by the agent · note kept at {path}"]


async def test_task_tool_close_with_no_task_says_so_and_takes_no_doc(tmp_path):
    flow = make_flow(tmp_path)[0]
    assert await run(flow, "close") == "no task is open"
    await run(flow, "open", JOB)
    refused(await TaskTool(flow)._execute(stage="close", doc="done"), "close takes no doc")
    assert flow.spine is not None


async def test_task_tool_the_model_may_open_in_a_turn_nobody_typed(tmp_path):
    flow, script, rows = make_flow(tmp_path, messages=[{"role": "user", "content": "tick", "_lh": {"origin": "harness"}}])
    assert (await run(flow, "open", JOB)).startswith("t1 opened · ")
    assert await run(flow, "close")
    assert (await run(flow, "open", "Job: a second job")).startswith("t2 opened · ")
    assert len(lines_told(rows, "opened by the agent")) == 2 and script.calls[0].task.count("fix login") == 0


def test_task_tool_the_timeout_is_the_larger_panel_of_open_and_check_with_a_minute_for_the_panel_to_return(tmp_path):
    assert TaskTool(make_flow(tmp_path)[0]).timeout_s == 10 * 60.0 + 60
    config = TaskFlowConfig(panels={"check": ["security"]})
    assert TaskTool(make_flow(tmp_path / "two", config=config)[0]).timeout_s == 20 * 60.0 + 60


async def test_task_tool_a_running_reader_shows_the_running_row(tmp_path):
    from localharness.orchestrator.task_flow.verbs import progress

    flow, script, rows = make_flow(tmp_path, evidence=seen("h1"))
    await run(flow, "open", JOB)
    flow.turn_evidence = lambda: seen("h1", "h2")
    await run(flow, "check", CLAIM)
    running = [r for r in rows if r[1].endswith("panel running")]
    assert running == [("t1", "open panel running", ("<cancel>",), "up to 10 min"),
                       ("t1", "check panel running", ("<cancel>",), "up to 10 min")]
    assert progress(flow, *running[0], BOX) == "◆ t1 open panel running · Ctrl+C (now) · typing waits · up to 10 min"


async def test_task_tool_a_channel_that_shows_no_working_rows_gets_no_task_line_and_no_running_row(tmp_path):
    flow, script, rows = make_flow(tmp_path, answers={"big-picture": FINDING, "spec-compliance": FINDING}, evidence=seen("h1"))
    flow.panel.reply_rows = False
    opened_out = await run(flow, "open", JOB)
    flow.turn_evidence = lambda: seen("h1", "h2")
    checked = await run(flow, "check", CLAIM)
    await flow.panel.run("reply", PanelInputs("fix login", draft="done", turns=((1, "fix login"),), handles=("h1",)))
    await run(flow, "close")
    assert rows == []
    assert "big-picture: [WARNING]" in opened_out and "spec-compliance: [WARNING]" in checked


@pytest.mark.parametrize("stage", ["review", "step", "reply", "plan", "new", "done", "", None, 3])
async def test_task_tool_unknown_stage_is_refused_naming_the_three(tmp_path, stage):
    flow, script, rows = make_flow(tmp_path)
    refused(await TaskTool(flow)._execute(stage=stage, doc="x"), "open, check, close")
    assert flow.spine is None and script.calls == []


@pytest.mark.parametrize("extra", [{"action": "close"}, {"question": "where?"}, {"action": 1, "step": 2}])
async def test_task_tool_unknown_argument_is_refused(tmp_path, extra):
    flow, script, rows = make_flow(tmp_path)
    refused(await TaskTool(flow)._execute(stage="open", doc=JOB, **extra),
            f"{', '.join(sorted(extra))} not valid for task; the arguments are stage, doc")
    assert flow.spine is None and script.calls == []


@pytest.mark.parametrize("doc", [7, ["x"]])
async def test_task_tool_a_doc_that_is_not_text_is_refused(tmp_path, doc):
    flow = make_flow(tmp_path)[0]
    refused(await TaskTool(flow)._execute(stage="open", doc=doc), "doc must be text")
    assert flow.spine is None


async def test_task_tool_a_blank_doc_on_open_reads_back_and_makes_nothing(tmp_path):
    flow = make_flow(tmp_path)[0]
    assert await run(flow, "open", "  \n") == NO_TASK and flow.spine is None


def test_config_child_allowed_still_strips_task_and_holds_skill(tmp_path):
    cfg = AgentConfig(name="c", role="r", tools=ToolConfig(add=["task", "read"]))
    assert _config_child_allowed(cfg) == ["read", "skill"]


class CallingLlm(Llm):
    """A scripted client: each reply is the text it says, or a `(tool, arguments)` call."""

    async def stream_complete(self, messages=None, tools=None, on_token=None):
        self.requests.append({"messages": list(messages), "tools": tools, "on_token": on_token})
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        calls = None if isinstance(reply, str) else [{
            "id": f"c{len(self.requests)}", "type": "function", "function": {"name": reply[0], "arguments": json.dumps(reply[1])}}]
        return SimpleNamespace(content=reply if isinstance(reply, str) else "", tool_calls=calls, finish_reason="stop"), None


NOT_INSTALLED = "A1 3/10 use nmap — it is not installed"
UNPROVEN = "◆ reply · unproven: use nmap · say fix, or /task show reply"


class QuietChan(Chan):
    shows_working = False


async def a_turn_that_opens_checks_and_replies(bus, tmp_path, channel, replies, answers):
    from localharness.cli.start_cmd import _task_sink, _wire_reply_panel
    from localharness.tools.builtin import register_builtin_tools
    from localharness.tools.registry import ToolRegistry

    flow, script, _ = make_flow(tmp_path, answers=answers)
    handles = iter(range(1, 100))
    flow.turn_evidence = lambda: seen(*(f"h{next(handles)}" for _ in range(2)))
    flow.emit = flow.panel.emit = _task_sink(channel, flow)
    _wire_reply_panel(channel, CallingLlm([]), flow.panel)
    bus.subscribe(TaskComplete, channel.on_task_complete)
    full = ToolRegistry()
    await register_builtin_tools(full)
    await full.register(TaskTool(flow), scope="global")
    loop = loop_of(CallingLlm(replies), bus, flow.panel, ToolRegistry.from_allowed(["glob", "task"], base_registry=full),
                   fetched=True)
    await turn(loop)
    await asyncio.sleep(0)
    return flow, script, loop


def doing(*, check=CLAIM):
    return [("task", {"stage": "open", "doc": JOB}), ("task", {"stage": "check", "doc": check})]


async def test_task_tool_a_quiet_channel_turn_that_opens_checks_and_replies_sends_the_reply_and_at_most_the_unproven_line(bus, tmp_path):
    chan = QuietChan()
    flow, script, loop = await a_turn_that_opens_checks_and_replies(
        bus, tmp_path / "blocked", chan, [*doing(), "Draft.", "Fix 1.", "Composed."], {"factual": NOT_INSTALLED})
    assert [c.name for c in script.calls[:2]] == ["big-picture", "spec-compliance"] and "factual" in {c.name for c in script.calls}
    assert flow.spine is not None and flow.spine.path.is_file()
    assert chan.sent == ["Composed.", UNPROVEN]

    chan = QuietChan()
    await a_turn_that_opens_checks_and_replies(bus.__class__(), tmp_path / "passed", chan, [*doing(), "Hello."], {})
    assert chan.sent == ["Hello."]


async def test_task_tool_the_same_turn_on_a_channel_that_shows_working_rows_is_sent_every_line(bus, tmp_path):
    chan = Chan()
    await a_turn_that_opens_checks_and_replies(bus, tmp_path, chan, [*doing(), "Hello."], {})
    told_lines = [line for line in chan.sent if line.startswith("◆ t1")]
    assert any("opened by the agent" in line for line in told_lines) and any("note at" in line for line in told_lines)
    assert any("open panel running" in line for line in told_lines)
    assert "◆ big-picture pass" in chan.sent and "◆ spec-compliance pass" in chan.sent
    assert chan.sent[-2:] == ["Hello.", "◆ reply pass · /task show reply"]


RETIRED = {
    "STAGES", "BOUNDARY", "BOUNDARIES", "TOOL_STAGES", "Unit", "Stage", "Record", "StepLog", "FlowCap", "parse_plan", "run_unit",
    "build_executor_config", "explorer_config", "executor_note", "open_for_model", "_exclude", "cancel_row", "settle_close",
    "jtbd_stood", "rerecord", "new_task", "open_task", "file_doc", "_explore", "_file", "_task_verb", "next_unit",
}


def test_the_stage_pipeline_stays_gone_from_the_flow_the_tool_the_bench_and_the_start():
    import ast
    import importlib
    import pathlib

    import localharness

    root = pathlib.Path(localharness.__file__).parent
    files = [*(root / "orchestrator" / "task_flow").glob("*.py"), root / "tools" / "builtin" / "task_tool.py",
             root / "bench" / "runner.py", root / "cli" / "start_cmd.py"]
    back = {(f.name, name) for f in files for node in ast.walk(ast.parse(f.read_text()))
            for name in ([node.name] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                         else [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]) if name in RETIRED}
    assert back == set()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("localharness.orchestrator.task_flow.record")


def test_the_flows_turn_ends_through_turn_end_at_every_site():
    import ast
    import pathlib

    import localharness

    root = pathlib.Path(localharness.__file__).parent
    direct = {str(f.relative_to(root)) for f in root.rglob("*.py") for node in ast.walk(ast.parse(f.read_text()))
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "end_turn"}
    assert direct == {"orchestrator/task_flow/verbs.py"}


def test_the_flow_keeps_only_the_open_close_check_and_note_calls():
    from localharness.orchestrator.task_flow import TaskFlow

    public = {n for n in vars(TaskFlow) if not n.startswith("_")}
    assert {"open", "check", "close", "note", "end", "end_turn"} <= public
    assert public <= {"open", "check", "close", "note", "end", "end_turn", "drop_scratch"}


def test_the_flow_reaches_the_critic_harness_only_through_the_panels_run_and_its_settings():
    import ast
    import inspect

    import localharness.orchestrator.task_flow as flow_module

    used = {n.attr for n in ast.walk(ast.parse(inspect.getsource(flow_module)))
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) and n.value.attr == "panel"}
    assert used == {"run", "level", "limits", "reply_rows"}


@pytest.mark.skipif(os.name == "nt", reason="a folder name with a line break")
async def test_task_tool_the_opened_written_refused_and_closed_results_carry_the_path_on_one_sanitised_line(tmp_path):
    flow = make_flow(tmp_path / "a\x1b[31mb\nc")[0]
    for out in (await flow.open(JOB), await flow.open("Job: second cut")):
        assert "\x1b" not in out and out.splitlines()[1:] == [CLEAN_READ]
    flow.would_write = lambda path, text: False
    for out in (await flow.open("Job: third cut"), flow.close()):
        assert "\x1b" not in out and len(out.splitlines()) == 1


async def test_task_tool_a_sink_that_raises_on_the_running_row_leaves_open_and_check_their_results(tmp_path):
    flow, script, rows = make_flow(tmp_path, evidence=seen("h1"))
    flow.emit = lambda *row: (_ for _ in ()).throw(RuntimeError("the screen is gone"))
    assert (await flow.open(JOB)).splitlines() == [f"t1 opened · {flow.spine.path}", CLEAN_READ]
    flow.turn_evidence = lambda: seen("h1", "h2")
    assert await flow.check(CLAIM) == CLEAN_READ
