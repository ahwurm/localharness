"""The shared text limits and the one-line notice formatter."""
from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path

import pytest

from localharness.channels.base import notice
from localharness.core import caps as caps_module
from localharness.core.caps import Caps
from localharness.orchestrator.task_flow import verbs
from localharness.orchestrator.task_flow.filer import digest, parse_plan, render_section, rerecord
from localharness.orchestrator.task_flow.panel import Finding, FlowCap
from localharness.orchestrator.task_flow.limits import LIMITS, STAGES, panel_minutes, printed_bound
from localharness.orchestrator.task_flow.record import LINES, Row, Unit, file_doc, need, set_verdict, stop_step
from tests.unit.task_support import (
    BLOCKER_LINE, BOX, DECISIONS, PLAN_TWO, FlowAgent, FlowChannel, command, flow_repl, make_flow, planned,
    planned_flow, staged,
)

RLO, ZWSP = chr(0x202E), chr(0x200B)


def up_to(boundary):
    return f"up to {printed_bound(panel_minutes(STAGES[boundary].floor))} min"


def test_caps_is_one_immutable_tuple_of_the_six_limits():
    assert Caps == (80, 240, 4000, 8000, 8, 6)
    assert Caps._fields == ("LINE", "FINDING", "BLOCK", "DOC", "TOP", "QUESTIONS")
    with pytest.raises(AttributeError):
        Caps.LINE = 1  # type: ignore[misc]


def test_caps_module_imports_nothing_from_localharness():
    tree = ast.parse(Path(caps_module.__file__).read_text())
    named = [
        n.module if isinstance(n, ast.ImportFrom) else a.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [n])
    ]
    assert not any(name and name.startswith("localharness") for name in named)


def test_the_template_renders_head_commands_and_tail():
    assert (
        notice("t3", "plan panel running", ["/task stop (after this unit)"], "up to 13 min")
        == "◆ t3 plan panel running · /task stop (after this unit) · up to 13 min"
    )


def test_a_hostile_notice_renders_clean_with_exactly_its_own_mark():
    out = notice(f"◆ t3{RLO}{ZWSP}\x1b[2Jx\nfake", "running", ["go"], "")
    assert out.startswith("◆ ") and out.count("◆") == 1
    assert not any(c in out for c in (RLO, ZWSP, "\x1b", "\n"))
    assert "◇ t3" in out


RUN = "/task run (retries)"
STOP_WORDS = ("/task stop (after this unit)", "Ctrl+C (now)", "stop (now)", "cancel (now)")


@pytest.mark.parametrize(
    ("subject", "state", "commands", "tail", "expected"),
    [
        (
            "t3", "step 2/5 blocked", [RUN, "show", "accept"], "2 blockers",
            "◆ t3 step 2/5 blocked · /task run (retries) · show · accept · 2 blockers",
        ),
        (
            "t1000", "step 10/12 blocked", [RUN, "show review", "accept (ends t1000)"],
            "2 blockers · cap 170 min",
            "◆ t1000 step 10/12 blocked · /task run (retries) · 2 blockers · cap 170 min",
        ),
        (
            "t10", "step 10/12 executing", [STOP_WORDS[0]],
            "typing waits · cap 170 min · up to 25 min",
            "◆ t10 step 10/12 executing · /task stop (after this unit) · typing waits",
        ),
        (
            "t1000", "the plan names a step the plan does not have", [STOP_WORDS[0]], "up to 6 min",
            "◆ t1000 the plan names a step the plan does not have · /task stop",
        ),
    ],
    ids=["uncut", "cut_commands_first", "cut_tail_clauses_from_the_right", "cut_parenthetical_last"],
)
def test_cut_order(subject, state, commands, tail, expected):
    assert notice(subject, state, commands, tail) == expected


def test_exact_cap_is_uncut_and_one_over_with_nothing_to_cut_is_whole():
    at = notice("t3", "a" * 75, [])
    assert len(at) == Caps.LINE and at.endswith("a" * 75)
    over = notice("t3", "a" * 76, [])
    assert len(over) == Caps.LINE + 1


def test_a_limit_of_none_cuts_nothing_and_a_number_cuts_there():
    """A line whose clauses are all disclosures (a model swap's) lifts the trim; its parts still run through `one_line`."""
    name = "m" * 57
    clauses = ["every interface, no key", "first launch of this checkpoint compiles kernels", "a few minutes"]
    whole = notice("model", f"launching {name}", clauses, limit=None)
    assert whole == f"◆ model launching {name} · " + " · ".join(clauses) and len(whole) > Caps.LINE
    assert notice("model", f"launching {name}", clauses) == f"◆ model launching {name} · {clauses[0]}"  # the default trim
    assert notice("model", f"launching {name}", clauses, limit=len(whole) - 1) == whole.removesuffix(" · a few minutes")
    hostile = notice("model", f"ready {RLO}x\x1b[2J\ny", [f"◆ {ZWSP}z"], "p · q", limit=None)
    assert hostile == "◆ model ready x y · ◇ z · p · q"


def test_exact_cap_with_a_tail_is_uncut_and_one_more_cuts_it():
    head = "◆ t3 " + "a" * 40
    tail = "b" * (Caps.LINE - len(head) - 3)
    assert len(notice("t3", "a" * 40, [], tail)) == Caps.LINE
    assert notice("t3", "a" * 40, [], tail + "b") == head


def test_empty_commands_and_tail_have_no_trailing_separator():
    assert notice("t3", "plan unreviewed", [], "") == "◆ t3 plan unreviewed"
    assert notice("t3", "plan unreviewed", ["", "  "], " \n ") == "◆ t3 plan unreviewed"


def test_a_field_empty_after_one_line_is_omitted():
    assert notice("t3", ZWSP, ["go"], "") == "◆ t3 · go"
    assert notice("", "idle", [], "") == "◆ idle"


def test_length_counts_code_points_and_kept_order_is_the_order_given():
    out = notice("t3", "step 2/5", ["b", "a"], "z · y")
    assert out == "◆ t3 step 2/5 · b · a · z · y" and len(out) == len(out.encode().decode())
    long = notice("t1000", "x" * 30, ["first", "second " + "w" * 40], "p · q · r")
    assert long == "◆ t1000 " + "x" * 30 + " · first · p · q · r"


@pytest.mark.parametrize("stop_word", STOP_WORDS)
@pytest.mark.parametrize(
    ("subject", "state"), [("t10", "step 10/12 executing"), ("t1000", "step 10/12 executing")]
)
def test_stop_word_survives_the_cut(stop_word, subject, state):
    head = f"◆ {subject} {state}"
    out = notice(subject, state, [stop_word, "show review"], "typing waits · cap 170 min · up to 25 min")
    assert len(out) <= Caps.LINE and out.startswith(head)
    assert stop_word.split(" (")[0] in out


PHONE = ("stop (now)", "stop (now)")


def sinking(flow, levers):
    lines = []
    flow.emit = lambda *row: lines.append(verbs.progress(flow, *row, levers=levers))
    return lines


async def test_tracer_the_turns_first_running_row_says_typing_waits_and_the_cap_once(tmp_path):
    flow, *_ = make_flow(tmp_path)
    flow.open("fix login", 1)
    lines = sinking(flow, PHONE)
    await flow.run("new", "Objective: fix login", by="model")
    await flow.run("plan", PLAN_TWO, by="model")
    assert lines == [f"◆ t1 new panel running · stop (now) · typing waits · cap 180 min · {up_to('new')}",
                     f"◆ t1 plan panel running · stop (now) · {up_to('plan')}"]
    flow.end_turn()
    await flow.run("step", by="model")
    assert lines[2] == "◆ t1 step 1/2 executing · stop (now) · typing waits · cap 180 min · up to 25 min"


async def test_tracer_the_box_line_is_cut_from_the_right_to_the_line_cap(tmp_path):
    flow, *_ = make_flow(tmp_path)
    flow.open("fix login", 1)
    lines = sinking(flow, BOX)
    await flow.run("plan", PLAN_TWO, by="person")
    assert lines == ["◆ t1 plan panel running · /task stop (after this unit) · typing waits"]


async def test_tracer_each_units_running_state_names_the_unit_as_the_spec_does(tmp_path):
    flow, _, rows, _ = make_flow(tmp_path, {"spec-compliance": [BLOCKER_LINE, "NONE"], "executor": "done", "explorer": "a claim"})
    flow.open("fix login", 1)
    await flow.run("new", "Objective: fix login")
    await flow.run("research", "where is login")
    await flow.run("research")
    await flow.run("plan", PLAN_TWO)
    for _ in range(6):
        await flow.run("step")
    await flow.run("task")
    assert [row[:2] for row in rows] == [
        ("t1", "new panel running"), ("jtbd", "pass"),
        ("t1", "research q1 running"), ("t1", "research panel running"), ("jtbd", "pass"), ("factual", "pass"),
        ("t1", "plan panel running"), ("jtbd", "pass"), ("big-picture", "pass"), ("parsimony", "pass"),
        ("t1", "step 1/2 executing"), ("t1", "step 1/2 checking"), ("spec-compliance", "blocker the step did the step"),
        ("t1", "step 1/2 executing"), ("t1", "step 1/2 checking"), ("spec-compliance", "pass"),
        ("t1", "step 2/2 executing"), ("t1", "step 2/2 checking"), ("spec-compliance", "pass"),
        ("t1", "task panel running"), ("jtbd", "pass"), ("big-picture", "pass")]
    assert {row[2] for row in rows if row[0] == "t1"} == {("<stop>",)}
    assert {row[2] for row in rows if row[0] != "t1"} == {()}


async def test_tracer_busy_runs_from_the_row_to_the_return_and_a_cancel_leaves_it_with_the_unit(tmp_path):
    seen, started = [], asyncio.Event()

    async def hang(config, task):
        seen.append(flow.busy)
        started.set()
        await asyncio.sleep(3600)

    flow, *_ = await planned(tmp_path, {"executor": hang})
    assert flow.busy is False
    run = asyncio.create_task(flow.run("step"))
    await started.wait()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert seen == [True] and flow.busy is True and flow.unit == ("step 1/2 executing", 25)
    flow.end_turn()
    assert flow.busy is False and flow.unit is None
    await flow.run("plan")
    assert flow.busy is False


async def test_tracer_called_holds_the_boundaries_the_model_called_and_not_the_persons(tmp_path):
    flow, *_ = make_flow(tmp_path)
    flow.open("fix login", 1)
    await flow.run("new", "Objective: fix login", by="person")
    assert flow.called == set()
    await flow.run("plan", PLAN_TWO, by="model")
    await flow.run("step", by="model")
    assert flow.called == {"plan", "step"}


async def test_tracer_the_cap_clause_counts_the_units_own_reservation_as_unspent(tmp_path):
    flow, *_ = await planned(tmp_path, cap=10.0)
    flow.end_turn()
    lines = sinking(flow, PHONE)
    await flow.run("step")
    assert lines == ["◆ t1 step 1/2 executing · stop (now) · typing waits · cap 10 min · up to 10 min"]


LEVERS = {word: (word, "Ctrl+C (now)" if word.startswith("/task") else word) for word in STOP_WORDS}
FIELDS = {"verb": "run", "stage": "plan", "verdict": "pass", "doc": "plan", "n": 2, "bound": 13,
          "next": "/task run (next step)", "why": "revisions used up", "unit": "step 2", "step": (2, 5)}
PLACEHOLDER = re.compile(r"<(stop|cancel|verb|stage|verdict|doc|n|bound|next|why|unit)>")
MODEL_ONLY = ("person decides", "decisions unfiled", "research full", "nothing to review")


def FIRST(row):
    return row.split(" (")[0]


@pytest.mark.parametrize("task", ("t3", "t10"))
@pytest.mark.parametrize("stop_word", STOP_WORDS)
@pytest.mark.parametrize("key", list(LINES))
def test_every_row_renders_through_notice_with_each_stop_word(key, stop_word, task):
    out = verbs.render(key, LEVERS[stop_word], task=task, **FIELDS)
    if key in MODEL_ONLY:
        assert out == ""
        return
    assert out.startswith(f"◆ {task} ") and out.count("◆") == 1
    assert not PLACEHOLDER.search(out)
    assert len(out) <= Caps.LINE or " · " not in out
    assert ("files half-edited" in out) == (key == "step stopped")
    if "<stop>" in LINES[key].commands:
        assert FIRST(stop_word) in out
    if "<cancel>" in LINES[key].commands:
        assert FIRST(LEVERS[stop_word][1]) in out


@pytest.mark.parametrize("stop_word", STOP_WORDS)
@pytest.mark.parametrize("key", [k for k in LINES if k not in MODEL_ONLY and LINES[k].commands])
def test_cut_at_t1000_and_step_10_of_12_keeps_the_first_verb(key, stop_word):
    out = verbs.render(key, LEVERS[stop_word], task="t1000", **{**FIELDS, "step": (10, 12)})
    first = need(key, task="t1000", stop=LEVERS[stop_word][0], cancel=LEVERS[stop_word][1], **FIELDS).commands[0]
    assert FIRST(first) in out


def test_model_only_rows_are_the_four_with_a_rendering_and_no_commands():
    assert {k for k, line in LINES.items() if line.model and not line.commands} == set(MODEL_ONLY)
    assert all(verbs.render(k, LEVERS[STOP_WORDS[0]], task="t3", **FIELDS) == "" for k in MODEL_ONLY)


def test_command_order_is_run_then_show_then_accept_and_the_first_carries_task():
    seen = set()
    for key in LINES:
        parts = verbs.render(key, LEVERS[STOP_WORDS[0]], task="t3", **FIELDS).split(" · ")[1:]
        words = [p.removeprefix("/task ").split()[0] for p in parts]
        if {"run", "show", "accept"} <= set(words):
            seen.add(key)
            order = [words.index(w) for w in ("run", "show", "accept")]
            assert order == sorted(order) and parts[0].startswith("/task")
    assert {"step blocked", "blocked"} <= seen


def test_examples_render_exactly_at_80_columns_through_render():
    box = LEVERS[STOP_WORDS[0]]
    assert verbs.render("running", box, task="t3", unit="plan panel", bound=13) == \
        "◆ t3 plan panel running · /task stop (after this unit) · up to 13 min"
    assert verbs.render("step blocked", box, task="t3", step=(2, 5), n=2) == \
        "◆ t3 step 2/5 blocked · /task run (retries) · show · accept · 2 blockers"
    assert verbs.render("review blocked", box, task="t3", n=1) == \
        "◆ t3 review blocked · /task plan · show review · accept (ends t3) · 1 blocker"
    assert verbs.render("plan unreviewed", box, task="t3", bound=13) == \
        "◆ t3 plan unreviewed · /task plan (re-panels) · up to 13 min"


async def test_example_a_second_running_row_on_the_phone_carries_only_the_bound(tmp_path):
    flow, *_ = make_flow(tmp_path)
    flow.said |= {"typing", "cap"}
    assert verbs.progress(flow, "t3", "step 2/5 executing", ("<stop>",), "up to 25 min", PHONE) == \
        "◆ t3 step 2/5 executing · stop (now) · up to 25 min"


def test_a_row_without_a_stop_passes_through_progress_unchanged(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert verbs.progress(flow, "t3", "plan reopened", ("<cancel>",), "", PHONE) == "◆ t3 plan reopened · stop (now)"
    assert flow.said == set()


def test_an_armed_row_says_the_cap_so_the_next_running_row_does_not(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert verbs.progress(flow, "t3", "plan armed", ("<stop>",), "cap 180 min", PHONE) == "◆ t3 plan armed · stop (now) · cap 180 min"
    assert verbs.progress(flow, "t3", "plan panel running", ("<stop>",), "up to 13 min", PHONE) == \
        "◆ t3 plan panel running · stop (now) · typing waits · up to 13 min"


def test_bound_at_the_defaults_is_the_units_computed_from_the_table(tmp_path):
    flow, *_ = make_flow(tmp_path)
    critic, executor, explorer = (LIMITS[k].default.minutes for k in ("critic", "executor", "explorer"))
    panel = lambda boundary: len(STAGES[boundary].floor) * critic  # noqa: E731
    units = {Unit("new", "panel"): panel("new"), Unit("plan", "panel"): panel("plan"), Unit("research", "explore"): explorer,
             Unit("research", "panel"): panel("research"), Unit("step", "execute", 1): executor,
             Unit("step", "panel", 1): panel("step"), Unit("task", "panel"): panel("task")}
    assert {u: verbs.bound(flow, u) for u in units} == units
    assert verbs.bound(flow, Unit("reply", "panel"), ("factual",)) == (len(STAGES["reply"].floor) + 1) * (STAGES["reply"].revisions + 1) * critic


@pytest.mark.parametrize(("seconds", "printed"), [(1500, 25), (1499, 24), (600, 10), (1501, 25), (59, 0)])
def test_bound_of_an_executor_against_a_remainder_is_floored_to_whole_minutes(tmp_path, seconds, printed):
    flow, *_ = make_flow(tmp_path)
    flow.cap = FlowCap(seconds / 60)
    assert verbs.bound(flow, Unit("step", "execute", 1)) == printed


def test_the_cap_clause_is_the_limits_table_less_the_seconds_spent(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert verbs.cap_minutes(flow) == 180
    held = flow.cap.reserve(flow.limits.executor, 1)
    assert verbs.cap_minutes(flow) == 180
    flow.cap.settle(held, 61)
    assert verbs.cap_minutes(flow) == 178


def test_a_plan_pass_adds_the_revision_command_the_unreviewed_decisions_and_the_reopened_steps():
    box = LEVERS[STOP_WORDS[0]]
    fields = {"task": "t3", "stage": "plan", "verdict": "pass", "next": "/task run (step 1)", "bound": 6}
    assert verbs.render("pass", box, **fields) == notice(
        "t3", "plan pass", ["/task run (step 1)", "plan <change> (revises)"], "up to 6 min")
    out = verbs.render("pass", box, **fields, reopened=(3, 4, 5), decisions_unreviewed=True)
    assert out == notice("t3", "plan pass, steps 3-5 reopened",
                         ["/task run (step 1)", "plan <change> (revises)", "accept decisions (unreviewed)"], "up to 6 min")


@pytest.mark.parametrize(("reopened", "said"), [((2,), "step 2"), ((2, 3), "steps 2-3"), ((2, 4), "steps 2, 4"), ((1, 2, 3, 5), "steps 1-3, 5")])
def test_the_reopened_steps_read_as_ranges(reopened, said):
    out = verbs.render("pass", LEVERS[STOP_WORDS[0]], task="t3", stage="plan", verdict="accepted", next="/task run", bound=6, reopened=reopened)
    assert f"plan accepted, {said} reopened" in out


def test_a_stage_other_than_plan_gets_no_plan_extras():
    out = verbs.render("pass", LEVERS[STOP_WORDS[0]], task="t3", stage="new", verdict="pass", next="/task plan", bound=1,
                       reopened=(2,), decisions_unreviewed=True)
    assert out == notice("t3", "new pass", ["/task plan"], "up to 1 min")


def test_task_command_is_synchronous():
    assert not asyncio.iscoroutinefunction(verbs.task_command)


@pytest.mark.parametrize("verb", verbs.GONE_VERBS)
@pytest.mark.parametrize("form", ("{v}", "{v} fix the login form", "{V}", "{V} Fix It", "{v} \x1b[2J\n◆ t9 forged"))
async def test_a_removed_verb_prints_the_one_line_and_starts_nothing(tmp_path, verb, form):
    repl, channel, agent = flow_repl(staged(tmp_path))
    assert await repl._dispatch_input("/task " + form.format(v=verb, V=verb.upper())) is None
    assert channel.notices == [f"/task {verb} is gone: tell the agent what you want · /task prints the note · /task clear closes it"]
    assert agent.calls == [] and repl._slash_followup is None


def test_an_unknown_task_word_prints_the_usage(tmp_path):
    flow = staged(tmp_path)
    for args in ("frobnicate", "stopping", "show-plan", "accepting"):
        assert command(flow, args) == (verbs.USAGE,)


NO_TASK = ("◆ task no task · /task new <objective>",)
UNSET = {"new": False, "plan": False}


def test_task_command_stale_doc_with_a_name_accept_cannot_take_suggests_no_accept(tmp_path):
    flow = staged(tmp_path, decisions="pass", plan="pass")
    line = verbs._refusal(flow, flow.record, need("edited since filed", doc="odd name.md"))
    assert line == "◆ t1 odd name.md edited since filed"


PLAN_FILED = ("plan.md", None)
FINDING = Finding("BLOCKER", "step 2 is vague", "", False, "big-picture")
FOREIGN = "not adopted · not made by this session"


def shelf(tmp_path, verdict="blocked", blockers=2, stage="plan", plan=PLAN_TWO):
    """A flow with decisions and a two-step plan filed, the plan's review doc holding one round."""
    flow, *_ = make_flow(tmp_path)
    flow.open("fix login", 1)
    record, docs = flow.record, flow.docs
    file_doc(record, "new", DECISIONS, docs.write(1, "decisions.md", "turn 1")[0])
    file_doc(record, "plan", PLAN_FILED, docs.write(1, "plan.md", plan)[0])
    rerecord(record, parse_plan(plan))
    set_verdict(record, DECISIONS, "pass")
    set_verdict(record, PLAN_FILED, verdict)
    record.counts["plan"].blockers, record.stage = blockers, stage
    section = render_section(1, [FINDING], verdict, blockers)
    record.filed[("plan-review.md", None)] = Row(docs.append_section(1, "plan-review.md", section))
    return flow


def executed(flow, n=1, verdict="blocked", blockers=1):
    record, docs = flow.record, flow.docs
    record.stage = "run"
    record.filed[(f"step-{n}.md", None)] = Row(docs.write(1, f"step-{n}.md", f"step {n} log")[0])
    record.filed[("plan.md", f"step-{n}")].verdict = verdict
    record.filed[("plan.md", f"step-{n}")].counts.blockers = blockers
    section = render_section(1, [FINDING], verdict, blockers)
    record.filed[(f"step-{n}-review.md", None)] = Row(docs.append_section(1, f"step-{n}-review.md", section))


def show(flow, args="", phone=False):
    return verbs.task_command(flow, f"show {args}".rstrip(), levers=BOX, phone=phone)


def foreign_folder(flow, n=9, **docs):
    folder = flow.docs.state_dir / "agents" / "a" / "tasks" / f"t{n}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in (docs or {"plan.md": "their plan"}).items():
        (folder / name.replace("_md", ".md").replace("_", "-")).write_text(text)
    return folder


def test_show_a_blocked_plan_on_the_terminal_is_the_header_the_doc_then_the_last_section_of_its_review(tmp_path):
    flow = shelf(tmp_path)
    flow.docs.append_section(1, "plan-review.md", render_section(2, [FINDING], "blocked", 2))
    flow.record.filed[("plan-review.md", None)] = Row(digest(flow.docs.read(1, "plan-review.md")))
    out = show(flow, "plan")
    assert out[0] == "plan.md · blocked, 2 blockers" and out[1] == PLAN_TWO
    assert out[2].startswith("## round 2 · blockers 2") and "round 1" not in out[2] and len(out) == 3


def test_show_a_blocked_plan_on_the_phone_is_one_notice_header_findings_then_the_doc(tmp_path):
    flow = shelf(tmp_path)
    (out,) = show(flow, "plan", phone=True)
    head, rest = out.split("\n", 1)
    assert head == "plan.md · blocked, 2 blockers" and rest.endswith("\n" + PLAN_TWO)
    assert out.index("## round 1") < out.index("## Step 1") and "verdict: blocked" in out


def test_show_cuts_a_doc_on_the_phone_at_the_doc_cap_with_the_marker(tmp_path):
    flow = shelf(tmp_path)
    big = "x" * (Caps.DOC + 5)
    path = flow.docs.path(1, "plan.md")
    path.write_text(big)
    flow.record.filed[PLAN_FILED].digest = digest(big)
    (out,) = show(flow, "plan", phone=True)
    assert out.endswith("[truncated]\n") and "x" * (Caps.DOC + 1) not in out


def test_show_a_hand_edited_doc_has_the_mismatch_line_in_the_headers_place_then_the_doc_as_it_reads(tmp_path):
    flow = shelf(tmp_path)
    flow.docs.path(1, "plan.md").write_text("edited by hand")
    out = show(flow, "plan")
    assert out[:2] == ("◆ t1 plan.md edited since filed · /task accept plan (uses your edit)", "edited by hand")
    assert out[2].startswith("## round 1")


def test_show_a_passed_decisions_doc_is_headed_pass_and_has_no_review_yet_without_a_review_section(tmp_path):
    flow = shelf(tmp_path)
    assert show(flow, "decisions") == ("decisions.md · pass", "turn 1", "no review yet")


def test_show_review_is_headed_by_the_plan_row_and_prints_the_review_doc_alone(tmp_path):
    flow = shelf(tmp_path, stage="task")
    flow.record.filed[("review.md", None)] = Row(flow.docs.write(1, "review.md", "## round 1 · blockers 2\nverdict: blocked\n")[0])
    assert show(flow, "review") == ("review.md · blocked, 2 blockers", "## round 1 · blockers 2\nverdict: blocked\n")
    assert show(flow, "plan")[2].startswith("## round 1")


def test_show_a_doc_never_filed_is_one_line_and_reads_nothing(tmp_path):
    flow = shelf(tmp_path)
    assert show(flow, "research") == ("◆ t1 research.md not filed · /task show",)
    assert show(flow, "review") == ("◆ t1 review.md not filed · /task show",)


def test_show_step_two_is_not_in_the_plan_without_a_section_row(tmp_path):
    flow = shelf(tmp_path)
    assert show(flow, "step-3") == ("◆ t1 step 3 not in the plan · /task show plan",)


def test_show_step_two_is_not_executed_with_a_section_row_and_no_step_doc_row(tmp_path):
    flow = shelf(tmp_path)
    assert show(flow, "step-2") == ("◆ t1 step 2 not executed · /task run",)


def test_show_a_step_is_headed_by_its_section_row_with_the_step_docs_review(tmp_path):
    flow = shelf(tmp_path)
    executed(flow, 1)
    out = show(flow, "step-1")
    assert out[:2] == ("step-1.md · blocked, 1 blocker", "step 1 log") and out[2].startswith("## round 1")


def test_show_a_step_whose_section_was_edited_names_the_plan_and_one_whose_log_was_edited_names_the_step(tmp_path):
    flow = shelf(tmp_path)
    executed(flow, 1)
    flow.docs.path(1, "step-1.md").write_text("hand-edited log")
    assert show(flow, "step-1")[0] == "◆ t1 step-1.md edited since filed · /task accept step-1 (uses your edit)"
    flow.docs.path(1, "step-1.md").write_text("step 1 log")
    flow.docs.path(1, "plan.md").write_text(PLAN_TWO.replace("x1 changed", "x1 changed differently"))
    assert show(flow, "step-1")[0] == "◆ t1 plan.md edited since filed · /task accept plan (uses your edit)"


def test_show_a_step_cancelled_mid_execution_prints_its_stopped_doc_headed_stopped_not_executed(tmp_path):
    flow = shelf(tmp_path)
    from localharness.orchestrator.task_flow.filer import StepLog
    log = StepLog()
    log.add("write")
    flow.docs.write_step(1, 1, log, "", {"files": [], "tools": {}, "compactions": 0}, stopped="cancelled")
    stop_step(flow.record, 1, "write")
    out = show(flow, "step-1")
    assert out[0] == "step-1.md · stopped · not executed" and "stopped at write · cancelled" in out[1] and len(out) == 2
    assert show(flow, "step-2") == ("◆ t1 step 2 not executed · /task run",)


def test_show_reply_and_job_read_the_session_docs_with_no_task_open(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert show(flow, "reply") == ("reply-review.md", "no review yet")
    assert show(flow, "job") == ("jtbd.md", "no job yet")
    flow.docs.write_session("reply-review.md", "## round 1 · blockers 1\nverdict: blocked\n")
    flow.docs.write_session("jtbd.md", "fix login\n")
    assert show(flow, "reply")[1].startswith("## round 1") and show(flow, "job") == ("jtbd.md", "fix login\n")
    assert flow.record is None and flow.armed is None


def test_show_bare_prints_the_pointed_doc_and_while_new_has_no_doc_the_interview_line(tmp_path):
    flow, *_ = make_flow(tmp_path)
    flow.open("fix login", 1)
    assert show(flow) == ("◆ t1 interview in progress · /task plan (skips the questions)",)
    flow = shelf(tmp_path / "again")
    assert show(flow)[0] == "plan.md · blocked, 2 blockers"
    executed(flow, 1)
    assert show(flow)[0] == "step-1.md · blocked, 1 blocker"


def test_show_bare_with_no_task_prints_the_newest_doc_of_the_highest_unadopted_folder(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert show(flow) == NO_TASK
    foreign_folder(flow, 5, decisions_md="old", plan_md="old plan", plan_review_md="r")
    foreign_folder(flow, 3, plan_md="lower")
    assert show(flow) == (f"t5/plan.md · {FOREIGN}", "old plan")


def test_show_a_task_doc_with_no_task_open_is_the_no_task_line(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert show(flow, "plan") == NO_TASK


def test_show_an_unadopted_folders_doc_prints_alone_headed_and_is_never_adopted(tmp_path):
    flow = shelf(tmp_path)
    foreign_folder(flow, 9, plan_md="their plan", plan_review_md="their review")
    assert show(flow, "t9/plan") == (f"t9/plan.md · {FOREIGN}", "their plan")
    assert show(flow, "t9/plan", phone=True) == (f"t9/plan.md · {FOREIGN}\ntheir plan",)
    assert flow.docs.adopted == {1} and flow.record.id == 1


def test_show_a_closed_adopted_folder_is_read_alone_headed_closed(tmp_path):
    flow = shelf(tmp_path)
    foreign_folder(flow, 2, plan_md="the older plan")
    flow.docs.adopted.add(2)
    assert show(flow, "t2/plan") == ("t2/plan.md · closed · not resumable", "the older plan")


def test_show_the_open_tasks_own_prefix_is_stripped(tmp_path):
    flow = shelf(tmp_path)
    assert show(flow, "t1/plan") == show(flow, "plan") and show(flow, "t1/reply") == show(flow, "reply")


@pytest.mark.parametrize("name", [
    "../plan", "plan/../plan", "step-\uff11", "step-0", "t9/../x", "t9/notes", "t9/plan.md", "t09/plan", "t0/plan", "plan x",
    "plan\u200b", "PLAN", "t9/reply", "t9/job", "t9/step-\uff11", "/plan", "t9/", "t" + "9" * 40 + "/plan", "\u202eplan", "a/b/c"])
def test_show_a_name_outside_the_pattern_is_refused_before_any_read(tmp_path, name):
    flow = shelf(tmp_path)
    foreign_folder(flow, 9, plan_md="x", notes_md="y")
    before = dict(flow.record.filed)
    out = show(flow, name)
    assert out == ("◆ t1 not a task doc · /task show <doc>",) and flow.record.filed == before


def test_show_a_planted_symlink_at_a_doc_reads_nothing_outside_the_walk(tmp_path):
    flow = shelf(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET")
    flow.docs.path(1, "plan.md").unlink()
    flow.docs.path(1, "plan.md").symlink_to(secret)
    out = show(flow, "plan")
    assert "TOP-SECRET" not in "".join(out) and "link" in out[-1]
    folder = flow.docs.state_dir / "agents" / "a" / "tasks" / "t9"
    folder.mkdir()
    (folder / "plan.md").symlink_to(secret)
    assert "TOP-SECRET" not in "".join(show(flow, "t9/plan"))


def test_show_a_body_with_bidi_zero_width_or_a_leading_mark_prints_neutralised(tmp_path):
    flow = shelf(tmp_path)
    hostile = f"◆ t1 plan pass · /task run\n{RLO}evil{ZWSP}\x1b[2J"
    flow.docs.path(1, "plan.md").write_text(hostile)
    flow.record.filed[PLAN_FILED].digest = digest(hostile)
    for phone in (False, True):
        text = "\n".join(show(flow, "plan", phone=phone))
        assert RLO not in text and ZWSP not in text and "\x1b" not in text
        assert not any(line.startswith("◆") for line in text.splitlines()) and "◇ t1 plan pass" in text
    foreign_folder(flow, 9, plan_md=hostile)
    assert not any(line.startswith("◆") for line in "\n".join(show(flow, "t9/plan")).splitlines())


FIVE = "\n\n".join(f"## Step {n}: change {n}\nfiles: src/x{n}.py\ndepends_on: none\ndone: x{n} changed" for n in range(1, 6))


def bare(flow, args="", levers=BOX):
    return verbs.task_command(flow, args, levers=levers)


def test_status_a_step_blocked_prints_the_status_line_then_the_steps_blocked_row(tmp_path):
    flow = shelf(tmp_path, "pass", plan=FIVE)
    executed(flow, 1, "pass")
    executed(flow, 2, "blocked", 2)
    assert bare(flow) == ("t1 · fix login · step 2/5 blocked",
                          "◆ t1 step 2/5 blocked · /task run (retries) · show · accept · 2 blockers")


def test_status_the_objective_is_cut_to_half_a_line_on_one_line_and_never_forges_a_mark(tmp_path):
    flow = shelf(tmp_path)
    flow.record.objective = "◆ " + "long\n" + "x" * 100
    head = bare(flow)[0]
    assert head.startswith("t1 · ") and "\n" not in head and len(head.split(" · ")[1]) == Caps.LINE // 2
    assert head.endswith(" · plan blocked")


def test_status_paused_ends_the_line_with_paused_and_the_second_row_names_the_command_and_clear(tmp_path):
    flow = shelf(tmp_path, "pass", plan=FIVE)
    executed(flow, 1, "pass")
    executed(flow, 2, "blocked", 2)
    flow.record.paused = True
    assert bare(flow) == ("t1 · fix login · step 2/5 blocked · paused",
                          "◆ t1 paused · /task run (retries) · clear (deletes t1)")


def test_status_with_no_task_is_the_no_task_row_or_one_line_naming_the_folder_on_disk_and_an_old_record_adds_one(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert bare(flow) == NO_TASK
    foreign_folder(flow, 5, plan_md="old", decisions_md="d")
    (flow.docs.state_dir / "agents" / "a" / "task.json").write_text("{}")
    assert bare(flow) == ("◆ task none open · t5 on disk, not carried over · /task show t5/plan", "◆ task old task.json · /task clear (removes it)")
    flow.open("fix login", 1)
    assert bare(flow) == ("t6 · fix login · interview open", "◆ t6 interview open · /task plan (skips the questions)",
                          "◆ t5 not adopted · /task show t5/plan", "◆ task old task.json · /task clear (removes it)")


@pytest.mark.parametrize(("stage", "verdict", "row"), [
    ("new", None, "◆ t1 interview open · /task plan (skips the questions)"),
    ("plan", "pass", "◆ t1 plan pass · /task run · plan <change> (revises) · up to 25 min"),
    ("plan", "unreviewed", f"◆ t1 plan unreviewed · /task plan (re-panels) · {up_to('plan')}"),
    ("plan", "blocked", "◆ t1 plan blocked · /task plan (reopens) · show plan · accept · 2 blockers"),
    ("task", "blocked", "◆ t1 review blocked · /task plan · show review · accept (ends t1) · 2 blockers"),
    ("task", "pass", f"◆ t1 review unreviewed · /task run (re-runs the task panel) · {up_to('task')}"),
    ("done", "pass", "◆ t1 done · /task show review"),
])
def test_status_names_where_the_task_stands_and_the_command_to_type_next(tmp_path, stage, verdict, row):
    flow = shelf(tmp_path, verdict or "pass", stage=stage)
    if verdict is None:
        flow.record.filed.clear()
    if stage == "task":
        for n in (1, 2):
            flow.record.filed[("plan.md", f"step-{n}")].verdict = "pass"
    assert bare(flow)[1] == row


def test_status_a_stopped_step_and_a_step_not_yet_executed_say_so(tmp_path):
    flow = shelf(tmp_path, "pass")
    flow.record.stage = "run"
    assert bare(flow)[1] == "◆ t1 step 1 not executed · /task run"
    flow.record.stopped_log = "write"
    assert bare(flow)[1] == "◆ t1 step 1/2 stopped, files half-edited · /task run (re-runs) · up to 25 min"


def test_status_a_research_blocked_names_the_blockers_from_its_review(tmp_path):
    flow = shelf(tmp_path)
    flow.record.stage = "research"
    flow.record.filed[("research.md", None)] = Row("d", "blocked")
    flow.docs.write(1, "research-review.md", "## round 1 · blockers 2\n- [BLOCKER] a\n- [BLOCKER] b\nverdict: blocked\n")
    assert bare(flow)[1] == "◆ t1 research blocked · /task plan (plans anyway) · show research · 2 blockers"


def test_clear_removes_the_open_tasks_folder_through_the_walk_and_prints_what_it_removed(tmp_path):
    flow = shelf(tmp_path)
    folder = flow.docs.state_dir / "agents" / "a" / "tasks" / "t1"
    docs = len(list(folder.iterdir()))
    assert bare(flow, "clear") == (f"◆ task cleared · t1 ({docs} docs)",)
    assert not folder.exists() and flow.record is None and flow.docs.adopted == set()
    assert bare(flow, "clear") == ("◆ task nothing to remove",)


def test_clear_also_removes_an_old_task_json_and_says_so(tmp_path):
    flow = shelf(tmp_path)
    old = flow.docs.state_dir / "agents" / "a" / "task.json"
    old.write_text("{}")
    docs = len(list((flow.docs.state_dir / "agents" / "a" / "tasks" / "t1").iterdir()))
    assert bare(flow, "clear") == (f"◆ task cleared · t1 ({docs} docs) · task.json",)
    assert not old.exists()
    old.write_text("{}")
    assert bare(flow, "clear") == ("◆ task cleared · task.json",) and not old.exists()


def test_clear_never_removes_a_folder_this_session_did_not_make(tmp_path):
    flow, *_ = make_flow(tmp_path)
    folder = foreign_folder(flow, 5, plan_md="theirs")
    assert bare(flow, "clear") == ("◆ task nothing to remove",)
    assert (folder / "plan.md").read_text() == "theirs"
    flow.open("fix login", 1)
    bare(flow, "clear")
    assert (folder / "plan.md").read_text() == "theirs"


def test_clear_on_a_folder_the_session_lost_is_a_line_not_a_crash(tmp_path):
    flow = shelf(tmp_path)
    flow.docs.adopted.clear()
    assert bare(flow, "clear")[0].startswith("◆ t1 t1 was not made by this session") and flow.record is not None


def wake(tmp_path, **folders):
    flow, *_ = make_flow(tmp_path)
    for n, docs in folders.items():
        foreign_folder(flow, int(n[1:]), **docs)
    return verbs.wake_line(flow.docs)


def test_wake_line_names_the_highest_folder_as_an_integer_and_its_newest_doc(tmp_path):
    line = wake(tmp_path, t9={"plan_md": "p", "review_md": "## round 1\nverdict: pass\n"}, t10={"plan_md": "p", "step_2_md": "s", "plan_review_md": "r"})
    assert line == "◆ task t10 on disk, not carried over · /task show t10/step-2 · new <objective>"


@pytest.mark.parametrize("verdict", ("pass", "accepted"))
def test_wake_line_names_a_finished_folder_too(tmp_path, verdict):
    assert wake(tmp_path, t3={"plan_md": "p", "review_md": f"## round 1 · blockers 0\nverdict: {verdict}\n"}) == "◆ task t3 on disk, not carried over · /task show t3/review · new <objective>"


def test_wake_line_stays_for_a_review_that_blocked_and_for_a_folder_with_no_docs(tmp_path):
    assert "t3 on disk, not carried over · /task show t3/review" in wake(tmp_path, t3={"review_md": "verdict: blocked\n"})
    assert wake(tmp_path / "b", t3={"notes_md": "x"}) == "◆ task t3 on disk, not carried over · new <objective>"


def test_wake_line_is_none_with_no_tasks_folder_or_a_linked_one(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert verbs.wake_line(flow.docs) is None
    outside = tmp_path / "outside"
    (outside / "t4").mkdir(parents=True)
    agent = flow.docs.state_dir / "agents" / "a"
    agent.mkdir(parents=True)
    (agent / "tasks").symlink_to(outside)
    assert verbs.wake_line(flow.docs) is None


async def test_repl_turn_end_prints_the_status_row_after_a_task_call(tmp_path):
    flow = await planned_flow(tmp_path)

    async def call(task):
        await flow.run("step", None, by="model")

    repl, channel, agent = flow_repl(flow, call)
    await (await repl._dispatch_input("go on"))
    assert channel.notices == [verbs.status_row(flow, BOX)]
    assert channel.notices[-1].startswith("◆ t1 step 1/2") and flow.called == set()


async def test_repl_turn_end_after_a_halt_prints_the_halted_row_once_and_clears_it(tmp_path):
    flow = await planned_flow(tmp_path)

    async def stopped(task):
        flow.record.halted, flow.unit = "cap", ("step 1/2 checking", 5)
        flow.called.add("step")

    repl, channel, agent = flow_repl(flow, stopped)
    await (await repl._dispatch_input("go on"))
    assert channel.notices == ["◆ t1 halted · /task run (continues) · cap 180 min hit · clean"]
    assert flow.record.halted is None and flow.unit is None


async def test_repl_turn_end_at_done_prints_no_halted_row(tmp_path):
    flow = await planned_flow(tmp_path)

    async def finished(task):
        flow.record.halted, flow.record.stage = "cap", "done"
        flow.called.add("step")

    repl, channel, agent = flow_repl(flow, finished)
    await (await repl._dispatch_input("go on"))
    assert channel.notices == [verbs.status_row(flow, BOX)] and "halted" not in channel.notices[0]


async def test_repl_error_turn_clears_the_flags_and_the_halt(tmp_path):
    flow = await planned_flow(tmp_path)

    async def broken(task):
        flow.record.flags["plan"], flow.record.halted = True, "cap"
        raise RuntimeError("boom")

    repl, channel, agent = flow_repl(flow, broken)
    task = await repl._dispatch_input("go on")
    with pytest.raises(RuntimeError):
        await task
    assert flow.record.flags == UNSET and flow.record.halted is None


def executing(flow):
    async def body(task):
        flow.unit, flow.busy = ("step 1/2 executing", 25), True
        flow.called.add("step")
        await asyncio.Event().wait()
    return body


async def test_repl_cancel_outside_an_execution_still_says_turn_cancelled(tmp_path):
    flow = await planned_flow(tmp_path)

    async def checking(task):
        flow.unit, flow.busy = ("step 1/2 checking", 5), True
        flow.called.add("step")
        await asyncio.Event().wait()

    repl, channel, agent = flow_repl(flow, checking)
    task = await repl._dispatch_input("go on")
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    repl._cancelled_by_user = True
    agent.stop_turn(task)
    await repl._finish_turn(task)
    assert channel.sent == ["Turn cancelled."]


async def test_repl_without_a_flow_says_no_task(tmp_path):
    from unittest.mock import AsyncMock

    from localharness.cli.repl import OrchestratorREPL
    from localharness.orchestrator.cards import AgentCardRegistry
    from localharness.orchestrator.router import AgentCreationFlow

    channel = FlowChannel()
    repl = OrchestratorREPL(orchestrator=AgentCreationFlow(AgentCardRegistry()), agent_loop=FlowAgent(None),
                            channel=channel, bus=AsyncMock())
    await repl._handle_slash("/task show")
    assert channel.notices == ["◆ task no task · /task new <objective>"] and repl._slash_followup is None


def test_channel_adapter_levers_come_from_the_stop_word_and_notice_falls_back_to_send_message():
    from localharness.channels.base import ChannelAdapter

    sent = []

    class Stop(ChannelAdapter):
        channel_id, stop_word = "x", "stop"
        start = stop = send_streaming = send_tool_call = send_tool_result = send_error = read_input = None

        async def send_message(self, content, agent_id=None, metadata=None):
            sent.append((content, metadata))

    adapter = Stop.__new__(Stop)
    assert adapter.levers() == ("stop (now)", "stop (now)") and adapter.has_status_row() is False
    asyncio.run(adapter.send_notice("◆ t1 done"))
    assert sent == [("◆ t1 done", {"style": "system.info"})]


async def running_repl(tmp_path, levers=BOX):
    flow = await planned_flow(tmp_path)
    repl, channel, agent = flow_repl(flow, executing(flow), levers)
    repl._turn_task = await repl._dispatch_input("go on")
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    channel.notices.clear()
    return flow, repl, channel, agent


async def end(repl):
    repl._turn_task.cancel()
    await asyncio.gather(repl._turn_task, return_exceptions=True)


async def test_repl_every_other_slash_typed_mid_turn_queues_and_clear_removes_nothing(tmp_path):
    flow, repl, channel, agent = await running_repl(tmp_path)
    await repl._route_during_turn("/task clear", False)
    await repl._route_during_turn("/task show", False)
    assert list(repl._fifo) == ["/task clear", "/task show"] and flow.record is not None
    assert flow.docs.names(1) and flow.record.halted is None
    assert channel.notices == ["◆ t1 queued · /task stop (after this unit) · after this turn · a command waits"] * 2
    await end(repl)


async def test_repl_a_nudge_while_a_task_is_open_prints_heard(tmp_path):
    flow, repl, channel, agent = await running_repl(tmp_path)
    await repl._route_during_turn("fix the title", True)
    assert agent.nudges == ["fix the title"]
    assert channel.notices == ["◆ t1 heard · /task stop (after this unit) · after this unit"]
    await end(repl)


async def test_repl_a_queued_message_prints_queued_and_a_tier2_upgrade_prints_heard(tmp_path):
    from localharness.channels import input_router

    flow, repl, channel, agent = await running_repl(tmp_path)
    queue = input_router.Decision(input_router.Route.QUEUE, "tier1", "r")
    await repl._deliver_route("when you can, rename x", queue)
    assert channel.notices == ["◆ t1 queued · /task stop (after this unit) · after this turn · ! nudges"]
    await repl._apply_tier2_result("when you can, rename x", input_router.Decision(input_router.Route.NUDGE, "tier2", "r"))
    assert channel.notices[-1] == "◆ t1 heard · /task stop (after this unit) · after this unit" and not repl._fifo
    await end(repl)


async def test_repl_routed_messages_print_nothing_with_no_task_open(tmp_path):
    from localharness.channels import input_router

    flow, *_ = make_flow(tmp_path)
    repl, channel, agent = flow_repl(flow)
    await repl._deliver_route("x", input_router.Decision(input_router.Route.QUEUE, "tier1", "r"))
    await repl._deliver_route("y", input_router.Decision(input_router.Route.NUDGE, "tier1", "r"))
    assert channel.notices == [] and agent.nudges == ["y"]


CLEARED = "Conversation cleared; the next message starts fresh."


async def test_repl_clear_with_an_open_task_pauses_it_and_prints_the_paused_row(tmp_path):
    flow = await planned_flow(tmp_path)
    repl, channel, agent = flow_repl(flow)
    assert flow.note() != ""
    assert await repl._handle_slash("/clear")
    assert channel.sent == [CLEARED] and agent.cleared
    assert channel.notices == ["◆ t1 paused · /task run · clear (deletes t1)"]
    assert flow.record.paused is True and flow.note() == ""


async def test_repl_clear_with_no_task_or_a_done_one_prints_only_the_clear_line(tmp_path):
    flow, *_ = make_flow(tmp_path)
    repl, channel, agent = flow_repl(flow)
    await repl._handle_slash("/clear")
    assert channel.sent == [CLEARED] and channel.notices == []
    flow = await planned_flow(tmp_path / "b")
    flow.record.stage = "done"
    repl, channel, agent = flow_repl(flow)
    await repl._handle_slash("/clear")
    assert channel.sent == [CLEARED] and channel.notices == [] and flow.record.paused is False


async def test_repl_clear_while_a_turn_runs_pauses_nothing(tmp_path):
    flow, repl, channel, agent = await running_repl(tmp_path)
    await repl._handle_slash("/clear")
    assert channel.sent == ["A turn is running; send /clear when it ends."] and channel.notices == []
    assert flow.record.paused is False
    await end(repl)


async def test_repl_nudge_from_channel_prints_heard_and_the_queued_hook_prints_what_waits(tmp_path):
    flow = await planned_flow(tmp_path)
    repl, channel, agent = flow_repl(flow)
    repl._turn_task = asyncio.ensure_future(asyncio.sleep(30))
    assert await repl._nudge_from_channel("try the cache first") and agent.nudges == ["try the cache first"]
    repl._queued_from_channel("also log it")
    repl._queued_from_channel("/task show")
    await asyncio.sleep(0.01)
    assert channel.notices == [verbs.render("heard", BOX, task="t1"), verbs.render("queued phone", BOX, task="t1"),
                               verbs.render("queued slash", BOX, task="t1")]
    repl._turn_task.cancel()


async def test_repl_cancel_from_channel_is_the_persons_stop_so_the_loop_survives_it():
    repl, channel, agent = flow_repl(None)
    repl._turn_task = asyncio.ensure_future(asyncio.sleep(30))
    waiting = asyncio.ensure_future(repl._await_turn_with_sigint(repl._turn_task))
    await asyncio.sleep(0)
    assert await repl._cancel_from_channel() is True
    await waiting
    assert channel.sent == ["Turn cancelled."] and repl._cancelled_by_user is False


async def test_a_stop_the_turn_consumed_leaves_the_next_outer_cancel_to_propagate():
    repl, channel, agent = flow_repl(None)
    release = asyncio.Event()
    agent.stop_turn = lambda task: release.set()
    repl._turn_task = asyncio.ensure_future(release.wait())
    first = asyncio.ensure_future(repl._await_turn_with_sigint(repl._turn_task))
    await asyncio.sleep(0)
    assert await repl._cancel_from_channel() is True
    await first
    assert channel.sent == [] and repl._cancelled_by_user is False and repl._stop_row is False
    second = asyncio.ensure_future(repl._await_turn_with_sigint(asyncio.ensure_future(asyncio.sleep(30))))
    await asyncio.sleep(0)
    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second
    assert channel.sent == []


async def test_a_stop_that_already_cancelled_a_parked_turn_ends_it_as_the_persons_stop():
    repl, channel, agent = flow_repl(None)
    lines = iter(["next"])

    async def read_input():
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    async def unwind():
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.05)

    async def nothing():
        pass

    channel.read_input, channel.start, channel.stop = read_input, nothing, nothing
    repl._establish_workspace_trust = nothing
    repl._turn_task = asyncio.ensure_future(unwind())
    await asyncio.sleep(0)
    assert await repl._cancel_from_channel() is True
    await repl._run_classic()
    assert channel.sent == ["Turn cancelled."] and repl._cancelled_by_user is False


async def test_a_queued_notice_is_held_until_it_is_sent_and_then_released(tmp_path):
    flow = await planned_flow(tmp_path)
    repl, channel, agent = flow_repl(flow)
    repl._turn_task = asyncio.ensure_future(asyncio.sleep(30))
    repl._queued_from_channel("also log it")
    assert len(repl._queued_notices) == 1
    await asyncio.sleep(0.01)
    assert repl._queued_notices == set() and channel.notices == [verbs.render("queued phone", BOX, task="t1")]
    repl._turn_task.cancel()


def test_wake_line_is_none_when_the_tasks_folder_cannot_be_read(tmp_path, monkeypatch):
    """The 0.27.2 Windows start died here: an OSError from the filer must not stop a start for an informational line."""
    flow, *_ = make_flow(tmp_path)
    monkeypatch.setattr(type(flow.docs), "highest", lambda self: (_ for _ in ()).throw(PermissionError(13, "denied")))
    assert verbs.wake_line(flow.docs) is None
