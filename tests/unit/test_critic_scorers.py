"""Critics as scorers: the score line, the stall rule, the round index, and provenance."""
from __future__ import annotations

import inspect
import json

import pytest

from localharness.agent.subagent import DelegationResult, provenance_note
from localharness.orchestrator.task_flow.filer import Docs
from localharness.orchestrator.task_flow import panel as panel_module
from localharness.orchestrator.task_flow.panel import (Finding, Panel, PanelInputs, PanelRun, load_critic, parse,
                                                       revision_request, FENCE_CLOSE)
from localharness.orchestrator.task_flow.limits import LIMITS, limited, panel_critics, pass_line
from localharness.config.models import TaskFlowConfig

MAX = LIMITS["revisions.reply"].ceiling


def test_score_lines_parse_into_items_with_a_fix_and_block_under_the_line():
    raw = ("A1 4/10 the three chapters — ch3 absent from the draft — to 9: present chapter 3\n"
           "B1 8/10 txt output — promised, not yet made — to 9: write the file\n"
           "C1 ?/10 author identity — no web tool — to 9: none\n"
           "SCORE 4/10")
    parsed = parse("jtbd", raw, None, 7)
    assert parsed.readable and not parsed.clean and parsed.score == 4
    first = parsed.findings[0]
    assert (first.tag, first.score, first.fix) == ("BLOCKER", 4, "present chapter 3")
    assert first.rule.startswith("A1 4/10") and first.evidence == "ch3 absent from the draft"
    tags = {f.rule.split()[0]: (f.tag, f.score, f.fix) for f in parsed.findings}
    assert tags["B1"] == ("NOTE", 8, "write the file") and tags["C1"] == ("NOTE", None, "")


def test_all_items_at_the_line_or_more_is_a_clean_pass():
    parsed = parse("factual", "A1 9/10 claim — matches pg-1 — to 9: none\nSCORE 9/10", None, 7)
    assert parsed.clean and parsed.score == 9 and all(f.tag == "NOTE" for f in parsed.findings)


def test_old_shaped_lines_still_parse():
    parsed = parse("factual", "[BLOCKER] cited line must say it — a.py:3 says otherwise", None, 7)
    assert parsed.findings[0].tag == "BLOCKER" and parsed.findings[0].score is None


def test_every_critic_carries_the_shared_contract_and_the_reply_floor_is_jtbd():
    assert "SCORE <lowest item score>/10" in load_critic("jtbd").role
    assert load_critic("factual", ("web_search", "browser_open")).tools.add[-2:] == ["web_search", "browser_open"]
    assert panel_critics("reply", limited()[0]) == ("jtbd",)


def test_revision_sends_the_card_and_only_the_items_under_the_line():
    low = Finding("BLOCKER", "A1 4/10 ask", "seen", False, "jtbd", 4, "do it")
    ok = Finding("NOTE", "B1 9/10 other", "fine", False, "jtbd", 9, "")
    text = revision_request((low, ok), "round 1 · jtbd 4/10")
    assert "round 1 · jtbd 4/10" in text and "to 9: do it" in text and "B1 9/10" not in text
    assert FENCE_CLOSE in text and "do the work and show the result" in text


def _run(score: int) -> PanelRun:
    f = Finding("BLOCKER", "A1 x", "e", False, "jtbd", score, "")
    return PanelRun(1, (f,), "blocked", True)


def test_rounds_are_indexed_with_the_card_the_diff_and_the_latest_draft(tmp_path):
    docs = Docs(tmp_path, True, "root")
    panel = Panel(None, limited(TaskFlowConfig())[0], docs=docs)
    panel.round = 1
    panel._rounds("one\ntwo\n", _run(3), "blocked")
    assert "jtbd 3/10" in panel.card
    panel.round = 2
    panel._rounds("one\nthree\n", _run(5), "blocked")
    assert "+1 -1 lines" in panel.card
    panel.round = 3
    panel._rounds("one\nthree\n", _run(5), "blocked")
    assert "vs round 2: +0 -0 lines" in panel.card
    index = docs.read_session("reply-review.md")
    assert index.count("## round") == 3 and (tmp_path / "agents/root/sessions/reply-draft.md").read_text() == "one\nthree\n"


def test_provenance_flags_text_that_no_source_holds_and_passes_copied_text():
    source = " ".join(f"word{i}" for i in range(200))
    assert provenance_note(source[:900], [source]) == ""
    invented = " ".join(f"other{i}" for i in range(130))
    note = provenance_note(invented, [source])
    assert note.startswith("2 of 2 stretches") and "other0 other1" in note


def test_a_blocker_line_on_screen_carries_its_fix():
    rows = []
    panel = Panel(None, limited(TaskFlowConfig())[0])
    panel.emit = lambda *row: rows.append(row)
    panel._say("jtbd", parse("jtbd", "A1 4/10 ask — seen — to 9: do it\nSCORE 4/10", None, 7))
    assert rows[0][1] == "blocker A1 4/10 ask" and rows[0][3] == "seen — to 9: do it"


def test_a_primary_or_security_item_under_the_line_blocks_and_any_other_under_it_warns():
    line = pass_line(1)
    raw = "A1 6/10 ask — seen\nA2 4/10 count — seen\nB1 3/10 side — seen\nC1 ?/10 quick — no clock\nSCORE 3/10"
    tags = {f.rule.split()[0]: f.tag for f in parse("jtbd", raw, None, line).findings}
    assert tags == {"A1": "BLOCKER", "A2": "BLOCKER", "B1": "WARNING", "C1": "NOTE"}
    assert parse("security", "C1 3/10 token in log — a.py:3\nSCORE 3/10", None, line).findings[0].tag == "BLOCKER"
    assert parse("security", "B1 6/10 token in log — a.py:3\nSCORE 6/10", None, line).findings[0].tag == "BLOCKER"
    warned = parse("jtbd", "B1 3/10 side — seen\nSCORE 3/10", None, line)
    assert not warned.clean and Panel._settle(Panel(None, limited(TaskFlowConfig())[0]), [warned], True).verdict == "pass"


@pytest.mark.parametrize("level, line, score, tag", [
    (1, 7, 7, "NOTE"), (2, 7, 7, "NOTE"), (3, 7, 7, "NOTE"), (MAX, 8, 7, "BLOCKER"), (MAX, 8, 8, "NOTE")])
def test_a_primary_item_at_seven_is_a_note_below_max_and_a_blocker_at_max(level, line, score, tag):
    assert pass_line(level) == line
    assert parse("jtbd", f"A1 {score}/10 parser — seen\nSCORE {score}/10", None, pass_line(level)).findings[0].tag == tag


@pytest.mark.parametrize("level, tag", [(1, "NOTE"), (3, "NOTE"), (MAX, "BLOCKER")])
def test_a_security_item_at_seven_is_a_note_below_max_and_a_blocker_at_max(level, tag):
    assert parse("security", "B1 7/10 token in log — a.py:3\nSCORE 7/10", None, pass_line(level)).findings[0].tag == tag


def test_a_secondary_item_at_seven_is_a_warning_at_max():
    assert parse("jtbd", "B1 7/10 csv export — seen\nSCORE 7/10", None, pass_line(MAX)).findings[0].tag == "WARNING"


@pytest.mark.parametrize("critic", ["factual", "jtbd"])
@pytest.mark.parametrize("score, level, verdict", [(6, 1, "blocked"), (7, 1, "pass"), (7, 3, "pass"), (7, MAX, "blocked"), (8, MAX, "pass")])
async def test_the_dial_sets_the_line_the_panel_tags_a_critics_answer_by(critic, score, level, verdict):
    raw = f"A1 {score}/10 login form — seen\nSCORE {score}/10"

    async def run_child(config, task, **kw):
        return DelegationResult(text="SUBAGENT RUN COMPLETE\n" + raw, raw=raw, terminated_reason=None)

    panel = Panel(run_child, limited()[0])
    panel.level = level
    inputs = PanelInputs(brief="b", draft="d", turns=((1, "ask"),), critics=(critic,))
    assert (await panel.run("reply", inputs)).verdict == verdict


def test_a_revision_carries_warnings_with_the_blockers():
    block = Finding("BLOCKER", "A1 2/10 ask", "seen", False, "jtbd", 2, "do it")
    warn = Finding("WARNING", "B1 6/10 side", "seen", False, "jtbd", 6, "tidy")
    text = revision_request((block, warn))
    assert "A1 2/10" in text and "B1 6/10" in text and "never mention the review" in text


def test_the_path_retells_the_turn_from_its_own_calls_additions_and_rounds():
    from localharness.orchestrator.task_flow.panel import trail

    def call(i, name, **args):
        return {"role": "assistant", "tool_calls": [{"id": i, "function": {"name": name, "arguments": json.dumps(args)}}]}

    messages = [call("1", "bash_exec", command="ip addr show"),
                call("2", "bash_exec", command="nmap -sn 192.0.2.0/24"),
                {"role": "tool", "tool_call_id": "2", "content": "[tool error] exit code 127: nmap: command not found"},
                call("3", "bash_exec", command="for i in {1..10}; do ping -c 1 192.0.2.$i; done"),
                call("4", "bash_exec", command="ping -c 1 10.0.0.1"),
                {"role": "user", "content": "only the wifi", "_lh": {"origin": "human", "subtype": "steering"}},
                call("5", "agent", task="list wifi clients"), call("6", "write", path="scratchpad/plan.md")]
    assert trail("count the devices", messages, [3, 3], "pass").splitlines() == [
        "- The person asked: count the devices", "- You ran ip and ping (nmap failed)", "- They added only the wifi",
        "- You asked a helper to list wifi clients", "- You wrote plan.md",
        "- Three reviewers checked your answer; you revised it once, and it passed."]


def test_the_path_names_a_task_call_by_its_stage():
    from localharness.orchestrator.task_flow.panel import trail

    def call(i, **args):
        return {"role": "assistant", "tool_calls": [{"id": i, "function": {"name": "task", "arguments": json.dumps(args)}}]}

    messages = [call("1", stage="open", doc="Job: export the orders"), call("2", stage="check", doc="the export runs"),
                call("3", stage="check", doc="the totals match"), call("4", stage="close"),
                call("5", stage="open")]
    assert trail("export the orders", messages, [], None).splitlines() == [
        "- The person asked: export the orders", "- You opened a task", "- You checked a piece of the task",
        "- You closed the task", "- You opened a task"]
    failed = [*messages[:1], {"role": "tool", "tool_call_id": "1", "content": "[tool error] no"}]
    assert trail("x", failed, [], None).splitlines()[1] == "- You tried a task; it failed"
    assert "for task" not in trail("x", messages, [], None)


def test_the_compose_request_carries_the_job_the_path_and_the_open_points_in_plain_words():
    from localharness.orchestrator.task_flow.panel import compose_request
    block = Finding("BLOCKER", "A1 2/10 the count", "the list has 7, the reply says 6", False, "jtbd", 2, "count")
    note = Finding("NOTE", "C1 9/10 tone", "fine", False, "jtbd", 9, "")
    text = compose_request("- You ran ip", (block, note), "Count the devices on the wifi")
    assert text.startswith("The review is done.") and "no scores, reviewer names, item ids" in text
    formed = compose_request("- You ran ip", (block,), "job", request="in three sentences, what is this?")
    assert "only the answer, in exactly that form" in formed and "- You ran ip" not in formed and "Worth" not in formed
    assert "only the answer" not in compose_request("- You ran ip", (block,), request="what is this project?")
    assert "Count the devices on the wifi" in text and "- You ran ip" in text
    assert "- the list has 7, the reply says 6" in text and "tone" not in text and "2/10" not in text
    assert "points still open" not in compose_request("", (note,))


def test_the_line_is_a_required_argument_and_the_old_constants_are_gone():
    for fn in (parse, panel_module.run_critic):
        assert inspect.signature(fn).parameters["passing"].default is inspect.Parameter.empty
    assert not hasattr(panel_module, "PASS_SCORE") and not hasattr(panel_module, "BLOCK_SCORE")
