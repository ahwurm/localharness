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
from localharness.orchestrator.task_flow.record import LINES
from tests.unit.task_support import BOX, FlowAgent, FlowChannel, command, flow_repl, make_flow, planned_flow, staged

RLO, ZWSP = chr(0x202E), chr(0x200B)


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


def show(flow, args="", phone=False):
    return verbs.task_command(flow, f"show {args}".rstrip(), levers=BOX, phone=phone)


def test_show_reply_and_job_read_the_session_docs_with_no_task_open(tmp_path):
    flow, *_ = make_flow(tmp_path)
    assert show(flow, "reply") == ("reply-review.md", "no review yet")
    assert show(flow, "job") == ("jtbd.md", "no job yet")
    flow.docs.write_session("reply-review.md", "## round 1 · blockers 1\nverdict: blocked\n")
    flow.docs.write_session("jtbd.md", "fix login\n")
    assert show(flow, "reply")[1].startswith("## round 1") and show(flow, "job") == ("jtbd.md", "fix login\n")
    assert flow.record is None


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
    assert channel.notices == ["◆ t1 queued · Ctrl+C (now) · after this turn · a command waits"] * 2
    await end(repl)


async def test_repl_a_nudge_while_a_task_is_open_prints_heard(tmp_path):
    flow, repl, channel, agent = await running_repl(tmp_path)
    await repl._route_during_turn("fix the title", True)
    assert agent.nudges == ["fix the title"]
    assert channel.notices == ["◆ t1 heard · Ctrl+C (now) · after this unit"]
    await end(repl)


async def test_repl_a_queued_message_prints_queued_and_a_tier2_upgrade_prints_heard(tmp_path):
    from localharness.channels import input_router

    flow, repl, channel, agent = await running_repl(tmp_path)
    queue = input_router.Decision(input_router.Route.QUEUE, "tier1", "r")
    await repl._deliver_route("when you can, rename x", queue)
    assert channel.notices == ["◆ t1 queued · Ctrl+C (now) · after this turn · ! nudges"]
    await repl._apply_tier2_result("when you can, rename x", input_router.Decision(input_router.Route.NUDGE, "tier2", "r"))
    assert channel.notices[-1] == "◆ t1 heard · Ctrl+C (now) · after this unit" and not repl._fifo
    await end(repl)


async def test_repl_routed_messages_print_nothing_with_no_task_open(tmp_path):
    from localharness.channels import input_router

    flow, *_ = make_flow(tmp_path)
    repl, channel, agent = flow_repl(flow)
    await repl._deliver_route("x", input_router.Decision(input_router.Route.QUEUE, "tier1", "r"))
    await repl._deliver_route("y", input_router.Decision(input_router.Route.NUDGE, "tier1", "r"))
    assert channel.notices == [] and agent.nudges == ["y"]


CLEARED = "Conversation cleared; the next message starts fresh."


async def test_repl_clear_leaves_an_open_task_open_and_its_note_in_the_next_request(tmp_path):
    flow = await planned_flow(tmp_path)
    repl, channel, agent = flow_repl(flow)
    record, note = flow.record, flow.note()
    assert note != ""
    assert await repl._handle_slash("/clear")
    assert channel.sent == [CLEARED] and agent.cleared and channel.notices == []
    assert flow.record is record and flow.note() == note
    flow, repl, channel, agent = await running_repl(tmp_path / "b")
    record, note = flow.record, flow.note()
    await repl._handle_slash("/clear")
    assert channel.sent == ["A turn is running; send /clear when it ends."] and channel.notices == []
    assert flow.record is record and flow.note() == note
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
    assert channel.sent == [] and repl._cancelled_by_user is False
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


