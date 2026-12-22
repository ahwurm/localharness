"""Discord's rendering of an ASK, and the `/mode` command on both channels (PRD §3.4, §3.5).

The Discord half uses the shared fake `discord` module (`tests.dispatch_support`, installed into
`sys.modules` before the adapter's `connect()` runs its own `import discord`), so the real
adapter code executes unmodified against a fake gateway — the reaction listener under test is
the one the production `start()` registers, not a stand-in.
"""
from __future__ import annotations

import asyncio
import types

import pytest

from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import PermissionRequest
from localharness.dispatch.channel import (
    EXPAND,
    HOW_TO_ANSWER,
    PENDING_RESOLVED_LINES,
    PERMISSION_REACTIONS,
    PERMISSION_REACTIONS_UNGRANTABLE,
    DispatchChannel,
)
from tests.dispatch_support import (
    build_dispatch_discord,
    discord_events,
    install_fake_discord,
    isolate_discord_env,
    read_turn,
)
from localharness.agent.gate_types import ToolMeta
from localharness.cli.repl import (
    MODE_EFFECTS,
    MODE_SETTABLE_NAMES,
    NOTHING_PENDING,
)
from localharness.cli.slash_commands import SLASH_COMMANDS
from localharness.config.grants import GrantStore
from localharness.core.bus import EventBus


def _request(grantable: bool = True) -> PermissionRequest:
    return PermissionRequest(
        tool_name="bash_exec",
        tool_params={"command": "cargo publish"},
        klass="shell-unfamiliar" if grantable else "shell-destructive",
        key="cargo publish" if grantable else None,
        grantable=grantable,
        reason="not seen in this workspace before",
        display="bash_exec: cargo publish  (shell-unfamiliar — not seen before)",
    )


class _SentMessage:
    """A posted message, with the two ways the adapter can annotate it afterwards.

    `can_edit=False` stands in for a channel where the edit fails (a permissions change), which
    is the case the reply fallback exists for.
    """

    def __init__(self, message_id: int, content: str = "", *, can_edit: bool = True) -> None:
        self.id = message_id
        self.content = content
        self.reactions: list[str] = []
        self.replies: list[str] = []
        self.can_edit = can_edit

    async def add_reaction(self, emoji: str) -> None:
        self.reactions.append(emoji)

    async def edit(self, content: str, **_: object) -> None:
        if not self.can_edit:
            raise RuntimeError("cannot edit this message")
        self.content = content

    async def reply(self, content: str, **_: object) -> None:
        self.replies.append(content)


class _Channel:
    def __init__(self, *, can_edit: bool = True) -> None:
        self.sent: list[str] = []
        self.messages: list[_SentMessage] = []
        self._can_edit = can_edit

    async def send(self, content: str, **_: object) -> _SentMessage:
        self.sent.append(content)
        msg = _SentMessage(1000 + len(self.messages), content, can_edit=self._can_edit)
        self.messages.append(msg)
        return msg


class _InboundMessage:
    def __init__(self, *, can_edit: bool = True) -> None:
        self.channel = _Channel(can_edit=can_edit)
        self.conversation = self.channel  # what DispatchChannel sends to


def _discord_channel(*, can_edit: bool = True) -> DispatchChannel:
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=(), ack="✅")
    ch._ready.set()  # ask_permission only checks the channel started
    ch._current_msg = _InboundMessage(can_edit=can_edit)
    return ch


def _react(ch: DispatchChannel, message_id: int, emoji: str) -> None:
    ch._reaction_waiters[message_id].put_nowait(emoji)


# ------------------------------------------------------------------ the reactions

@pytest.mark.asyncio
@pytest.mark.parametrize("emoji,kind", [(e, k) for e, k in PERMISSION_REACTIONS.items() if k != EXPAND])
async def test_each_reaction_maps_to_its_decision(emoji, kind):
    ch = _discord_channel()
    task = asyncio.ensure_future(ch.ask_permission(_request()))
    await asyncio.sleep(0)
    sent = ch._current_msg.channel.messages[0]
    assert sent.reactions == [e for e, k in PERMISSION_REACTIONS.items() if k != EXPAND]
    _react(ch, sent.id, emoji)
    if kind == "allow_always":  # the permanent answer takes a second tap, on the confirm message
        for _ in range(3):
            await asyncio.sleep(0)
        assert not task.done()
        _react(ch, ch._current_msg.channel.messages[1].id, "✅")
    assert (await asyncio.wait_for(task, timeout=5.0)).kind == kind


@pytest.mark.asyncio
async def test_the_question_text_carries_the_request():
    ch = _discord_channel()
    task = asyncio.ensure_future(ch.ask_permission(_request()))
    await asyncio.sleep(0)
    posted = ch._current_msg.channel.sent[0]
    assert "Permission needed" in posted and "cargo publish" in posted
    _react(ch, ch._current_msg.channel.messages[0].id, "❌")
    await asyncio.wait_for(task, timeout=5.0)


def _carded(grantable: bool = True) -> PermissionRequest:
    from dataclasses import replace
    from pathlib import Path

    from localharness.agent.card import build

    request = _request(grantable)
    return replace(request, card=build(request, "ship the crate", parked=False, stat="", workspace=Path("/w")))


@pytest.mark.asyncio
async def test_a_question_with_a_card_is_the_brief_card_and_offers_a_magnifier():
    ch = _discord_channel()
    task = asyncio.ensure_future(ch.ask_permission(_carded()))
    await asyncio.sleep(0)
    sent = ch._current_msg.channel.messages[0]
    lines = sent.content.splitlines()
    assert lines[:2] == ["🛑 **Permission needed**", "Agent says: `ship the crate`"]
    assert lines[3] == "`bash_exec  cargo publish`" and lines[4:] == [HOW_TO_ANSWER, "♾️ always in this workspace"]
    assert sent.reactions == ["✅", "♾️", "❌", "🔎"]
    _react(ch, sent.id, "❌")
    await asyncio.wait_for(task, timeout=5.0)


@pytest.mark.asyncio
async def test_a_magnifier_on_a_question_sends_the_whole_call_and_answers_nothing():
    ch = _discord_channel()
    seen = []

    async def full_card(request):
        seen.append(request)
        return "All of this call\nthe whole thing"

    ch._full_card = full_card
    request = _carded(grantable=False)
    task = asyncio.ensure_future(ch.ask_permission(request))
    await asyncio.sleep(0)
    messages = ch._current_msg.channel.messages
    assert messages[0].content.splitlines()[-1] == "This one asks every time; it cannot be remembered."
    _react(ch, messages[0].id, "🔎")
    for _ in range(4):
        await asyncio.sleep(0)
    assert seen == [request] and not task.done()
    assert messages[1].content == "```\nAll of this call\nthe whole thing\n```"
    assert messages[1].id not in ch._reaction_waiters
    _react(ch, messages[0].id, "✅")
    assert (await asyncio.wait_for(task, timeout=5.0)).kind == "allow_once"


@pytest.mark.asyncio
async def test_an_ungrantable_request_offers_only_two_reactions():
    ch = _discord_channel()
    task = asyncio.ensure_future(ch.ask_permission(_request(grantable=False)))
    await asyncio.sleep(0)
    sent = ch._current_msg.channel.messages[0]
    assert sent.reactions == [e for e, k in PERMISSION_REACTIONS_UNGRANTABLE.items() if k != EXPAND]
    assert "♾️" not in sent.reactions
    _react(ch, sent.id, "✅")
    assert (await asyncio.wait_for(task, timeout=5.0)).kind == "allow_once"


@pytest.mark.asyncio
async def test_an_unrelated_reaction_is_not_an_answer():
    ch = _discord_channel()
    task = asyncio.ensure_future(ch.ask_permission(_request()))
    await asyncio.sleep(0)
    sent = ch._current_msg.channel.messages[0]
    _react(ch, sent.id, "🎉")
    await asyncio.sleep(0)
    assert not task.done(), "a bystander's emoji answered the question"
    _react(ch, sent.id, "✅")
    assert (await asyncio.wait_for(task, timeout=5.0)).kind == "allow_once"


@pytest.mark.asyncio
async def test_the_gate_times_the_wait_out_and_denies(tmp_path):
    """PRD §3.5: the deadline lives in the gate, and a timeout is a `reject_once`.

    ``mode`` is pinned to ``guarded`` because this test is about the ask machinery: v0.14.1
    moved the default to ``auto`` (owner ruling 2026-09-11), which allows an unfamiliar
    ``cargo publish`` silently and so would never open a question to time out.
    """
    from localharness.agent.gate_types import GateSettings, ToolMeta

    ch = _discord_channel()
    workspace = tmp_path / "project"
    workspace.mkdir()
    gate = PermissionGate(
        boundary=workspace,
        workspace=workspace,
        grants=GrantStore(tmp_path / "grants.yaml"),
        asker=ch.ask_permission,
        channel_name="discord",
        mode="guarded",
        settings=GateSettings(ask_timeout_s=0.05),
    )
    outcome = await gate.check(
        "bash_exec", {"command": "cargo publish"}, ToolMeta(group="shell"),
        agent_id="a", session_id="s",
    )
    assert not outcome.allowed and "no answer" in outcome.reason
    assert ch._reaction_waiters == {}, "the waiter leaked after the timeout"


async def _expire(ch: DispatchChannel, seconds: float = 0.05) -> None:
    """Put the question through the gate's own deadline — the only thing that expires it."""
    task = asyncio.ensure_future(ch.ask_permission(_request()))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(task, seconds)


@pytest.mark.asyncio
async def test_an_expired_question_says_so_on_the_message():
    """D7: the 🛑 message used to stand unchanged forever after the gate had already denied the
    call. Three reactions, no answer, no sign it had stopped mattering — and a tap on ✅ an hour
    later was a silent no-op, because the waiter it would have reached was gone."""
    from localharness.dispatch.channel import PERMISSION_TIMEOUT_LINE

    ch = _discord_channel()
    await _expire(ch)

    posted = ch._current_msg.channel.messages[0]
    assert "Permission needed" in posted.content, "the question itself must survive the edit"
    assert PERMISSION_TIMEOUT_LINE.split("{")[0] in posted.content
    assert "denied" in posted.content
    assert ch._reaction_waiters == {}


@pytest.mark.asyncio
async def test_an_answered_question_is_never_annotated():
    from localharness.dispatch.channel import PERMISSION_TIMEOUT_LINE

    ch = _discord_channel()
    task = asyncio.ensure_future(ch.ask_permission(_request()))
    await asyncio.sleep(0)
    posted = ch._current_msg.channel.messages[0]
    _react(ch, posted.id, "✅")
    assert (await asyncio.wait_for(task, timeout=5.0)).kind == "allow_once"
    assert PERMISSION_TIMEOUT_LINE.split("{")[0] not in posted.content
    assert posted.replies == []


@pytest.mark.asyncio
async def test_a_channel_that_refuses_the_edit_gets_a_reply_instead():
    """Saying it in the wrong shape beats not saying it: the verdict has to be visible."""
    ch = _discord_channel(can_edit=False)
    await _expire(ch)

    posted = ch._current_msg.channel.messages[0]
    assert len(posted.replies) == 1
    assert "denied" in posted.replies[0]


@pytest.mark.asyncio
async def test_a_broken_gateway_costs_the_note_and_nothing_else():
    """The annotation runs while the gate is already cancelling this coroutine, so it must never
    become the reason a turn hangs or raises something other than the cancel it was handed."""
    ch = _discord_channel()

    async def _never(*_a, **_kw):
        await asyncio.sleep(3600)

    ch._current_msg.channel._can_edit = True
    task = asyncio.ensure_future(ch.ask_permission(_request()))
    await asyncio.sleep(0)
    posted = ch._current_msg.channel.messages[0]
    posted.edit = _never  # type: ignore[method-assign]
    posted.reply = _never  # type: ignore[method-assign]

    from localharness.dispatch import channel as discord_module

    # The wait is bounded by a named constant; shortened here so the test does not sit for it.
    original = discord_module.PERMISSION_TIMEOUT_POST_TIMEOUT_S
    discord_module.PERMISSION_TIMEOUT_POST_TIMEOUT_S = 0.05
    try:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(task, 0.05)
    finally:
        discord_module.PERMISSION_TIMEOUT_POST_TIMEOUT_S = original
    assert ch._reaction_waiters == {}, "the waiter leaked when the annotation hung"


@pytest.mark.asyncio
async def test_with_nowhere_to_post_it_fails_closed():
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=(), ack="✅")
    assert (await ch.ask_permission(_request())).kind == "reject_once"


def test_discord_declares_it_can_ask_and_has_no_review_surface():
    assert DispatchChannel.can_ask is True
    assert DispatchChannel.has_review_surface is False


@pytest.mark.asyncio
async def test_only_allowlisted_reactions_reach_the_waiter(monkeypatch):
    """The reaction listener the production `start()` registers, driven for real."""
    install_fake_discord(monkeypatch)
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=(), ack="✅")
    await ch.start()
    try:
        waiter: asyncio.Queue = asyncio.Queue()
        ch._reaction_waiters[7] = waiter
        handler = discord_events(ch)["on_raw_reaction_add"]

        await handler(types.SimpleNamespace(user_id=99, message_id=7, emoji="✅"))
        assert waiter.empty(), "a reaction from outside the allowlist was accepted"

        await handler(types.SimpleNamespace(user_id=42, message_id=7, emoji="✅"))
        assert waiter.get_nowait() == "✅"
    finally:
        await ch.stop()


# --------------------------------------------------------------------- /mode

class _RecordingChannel:
    channel_id = "terminal"

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_message(self, text, agent_id=None, metadata=None) -> None:
        self.sent.append(text)


def _repl(channel, gate, *, bus=None):
    from localharness.cli.repl import OrchestratorREPL

    return OrchestratorREPL(
        orchestrator=types.SimpleNamespace(active_workflow=None),
        agent_loop=None,
        channel=channel,
        bus=bus or EventBus(),
        gate=gate,
    )


def _gate(tmp_path) -> PermissionGate:
    """The gate the `/mode` tests below drive, started in GUARDED.

    ``mode`` is pinned rather than left to :data:`DEFAULT_MODE`: v0.14.1 moved the default to
    ``auto`` (owner ruling 2026-09-11), and these tests read the mode back to prove a command
    either did or did NOT change it — which needs a known, named starting point that is not
    whatever the default happens to be that release.
    """
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    return PermissionGate(
        boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "g.yaml"),
        channel_name="terminal", mode="guarded",
    )


@pytest.mark.asyncio
async def test_slash_mode_switches_and_reports(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)

    assert await repl._handle_slash("/mode read-only") is True
    assert gate.mode == "read-only"
    assert "read-only" in channel.sent[-1]

    assert await repl._handle_slash("/mode") is True
    assert "Permission mode: read-only" in channel.sent[-1]
    # the bare command lists everything settable, loosest first — `auto` included, which is the
    # mode a person switching BACK from read-only wants and could not name before v0.14.1
    assert MODE_SETTABLE_NAMES in channel.sent[-1]
    assert "auto" in MODE_SETTABLE_NAMES and "unattended" in MODE_SETTABLE_NAMES


@pytest.mark.asyncio
async def test_slash_mode_accepts_auto_the_new_default(tmp_path):
    """`auto` is a real mode as of v0.14.1 and has to be reachable by name: a session that got
    tightened mid-task has to be able to get back."""
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)

    assert await repl._handle_slash("/mode auto") is True
    assert gate.mode == "auto"
    assert MODE_EFFECTS["auto"] in channel.sent[-1]


@pytest.mark.asyncio
async def test_slash_mode_sets_unattended_and_says_what_it_means(tmp_path):
    """`/mode unattended` goes through, and the REPL reports the mode it just entered.

    It was refused until v0.14.1, on the reasoning that a chat message must never switch off
    asking. The owner met that rule from inside his own terminal — "I can't swap my active
    localharness session to unattended without exiting" (2026-09-11) — and the person typing
    `/mode` there is the person the gate protects. What must not change is that the human is
    TOLD what they just turned off, so the reported line carries this mode's own effect text.
    """
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)

    await repl._handle_slash("/mode read-only")
    await repl._handle_slash("/mode unattended")
    assert gate.mode == "unattended"
    assert MODE_EFFECTS["unattended"] in channel.sent[-1]
    assert "unattended" in channel.sent[-1]


@pytest.mark.asyncio
async def test_slash_mode_rejects_an_unknown_name(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    await _repl(channel, gate)._handle_slash("/mode yolo")
    assert gate.mode == "guarded", "an unknown name changed the mode"
    # Loosest-first, from the strictness table: the list a person is offered after a typo.
    assert f"unknown mode 'yolo'; choose one of: {MODE_SETTABLE_NAMES}" in channel.sent[-1]


@pytest.mark.asyncio
async def test_discord_uses_the_bare_word(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    channel.channel_id = "discord"
    channel.bare_mode_command = True  # 49-02: the channel class's attribute, not its name, decides
    repl = _repl(channel, gate)

    assert await repl._dispatch_input("mode trusted") is None
    assert gate.mode == "trusted"


@pytest.mark.asyncio
async def test_the_terminal_keeps_the_bare_word_as_a_message(tmp_path):
    """"mode" is an ordinary English word; the terminal has /mode for the command."""
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    started: list[str] = []

    async def _turn(task, on_token=None, **kw):
        started.append(task)
        return "done"

    repl._agent = types.SimpleNamespace(
        _config=types.SimpleNamespace(name="a"), current_session_id="s", run_turn=_turn
    )
    repl._detect_creation_intent = lambda _text: False  # type: ignore[method-assign]

    turn = await repl._dispatch_input("mode trusted")
    if turn is not None:
        await turn
    assert started == ["mode trusted"], "the line did not reach the model as a message"
    assert gate.mode == "guarded", "a plain sentence changed the permission mode"


# ------------------------------------------- the human sees the denial (defect D7)

@pytest.mark.asyncio
async def test_discord_posts_one_line_when_a_call_is_denied():
    """Defect D7: Discord's send_tool_result is deliberately silent, so without this the person
    is never told why the agent stopped short."""
    from localharness.core.events import Observation

    ch = _discord_channel()
    await ch.on_observation(Observation(
        agent_id="a", session_id="s", observation_type="tool_result", tool_call_id="tc-1",
        tool_name="bash_exec", output="[DENIED]",
        error="Permission denied: you answered 'never here' for this: bash_exec(*cargo publish*)",
    ))
    sent = ch._current_msg.channel.sent
    assert len(sent) == 1
    assert "permission denied" in sent[0]
    assert "never here" in sent[0]


# ----------------------------------------------------- /pending, /approve, /deny

class _RecordingAgent:
    """Stands in for the AgentLoop: the only thing `/approve` asks of it is the nudge seam."""

    def __init__(self) -> None:
        self.nudges: list[str] = []

    def push_user_nudge(self, text: str) -> None:
        self.nudges.append(text)


async def _stage_one(gate: PermissionGate, command: str = "rm -rf ~/old-notes"):
    """Park one call the way a real turn does: through `check` in the default mode."""
    gate.set_mode("auto")
    gate.asker = _noop_asker
    return await gate.check(
        "bash_exec", {"command": command}, ToolMeta(group="shell"),
        agent_id="main", session_id="s",
    )


async def _noop_asker(request):
    raise AssertionError("the asker was called; `auto` must stage, never ask")


@pytest.mark.asyncio
async def test_slash_pending_lists_what_is_waiting(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)

    assert await repl._handle_slash("/pending") is True
    assert channel.sent[-1] == NOTHING_PENDING

    await _stage_one(gate)
    assert await repl._handle_slash("/pending") is True
    assert "#1" in channel.sent[-1] and "rm -rf" in channel.sent[-1]


@pytest.mark.asyncio
async def test_slash_approve_answers_the_gate_and_nudges_a_running_turn(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    agent = _RecordingAgent()
    repl = _repl(channel, gate)
    repl._agent = agent
    repl._turn_task = asyncio.ensure_future(asyncio.sleep(5))
    try:
        await _stage_one(gate)

        assert await repl._handle_slash("/approve 1") is True
        assert gate.pending == {}
        assert "approved" in channel.sent[-1] and "#1" in channel.sent[-1]
        # The approval reaches the MODEL as words at the next step boundary — never as a second
        # path into tool dispatch.
        assert len(agent.nudges) == 1
        assert "approved pending #1" in agent.nudges[0]
        assert repl._slash_followup is None, "a running turn must not also start a new one"
    finally:
        repl._turn_task.cancel()


@pytest.mark.asyncio
async def test_slash_approve_on_an_idle_session_leaves_a_turn_to_start(tmp_path):
    """With no turn in flight there is nothing to nudge, so the approval becomes an ordinary
    user turn — started by `_dispatch_input`, which owns "a line became a turn"."""
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    await _stage_one(gate)

    assert await repl._handle_slash("/approve") is True
    assert repl._slash_followup is not None
    assert "approved pending #1" in repl._slash_followup[0]


@pytest.mark.asyncio
async def test_slash_deny_drops_it_and_never_starts_a_turn(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    await _stage_one(gate)

    assert await repl._handle_slash("/deny 1") is True
    assert gate.pending == {}
    assert "denied" in channel.sent[-1]
    # Nothing for an idle session to do about a refusal: there is no call to run.
    assert repl._slash_followup is None


@pytest.mark.asyncio
async def test_slash_approve_reports_an_unknown_number(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    assert await repl._handle_slash("/approve 9") is True
    assert "No pending call #9" in channel.sent[-1]
    assert repl._slash_followup is None


@pytest.mark.asyncio
async def test_slash_approve_rejects_a_non_number(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    assert await repl._handle_slash("/approve latest") is True
    assert "/approve takes a pending number" in channel.sent[-1]


def test_the_three_commands_are_in_the_one_table():
    """/help and the completion menu both read SLASH_COMMANDS: a command missing there is a
    command nobody discovers."""
    names = [name for name, _ in SLASH_COMMANDS]
    assert {"/pending", "/approve", "/deny"} <= set(names)


# ------------------------------------- ctrl+y / ctrl+g and the staged/resolved bus wiring

class _BoxChannel(_RecordingChannel):
    """`_RecordingChannel` plus the three box seams the staging surface touches."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list] = []       # every box_set_pending push, in order
        self.staged: list = []           # PermissionStaged events handed to the channel
        self.working: list[bool] = []

    def box_set_pending(self, items) -> None:
        self.rows.append(list(items))

    def box_notify_working(self, working: bool) -> None:
        self.working.append(working)

    async def on_permission_staged(self, event) -> None:
        self.staged.append(event)


def _turn_agent(started: list[str]) -> types.SimpleNamespace:
    """An AgentLoop stand-in that records the turns an idle-session approval starts."""

    async def _run_turn(task, on_token=None, **kw):
        started.append(task)
        return "done"

    return types.SimpleNamespace(
        _config=types.SimpleNamespace(name="a"), current_session_id="s",
        run_turn=_run_turn, push_user_nudge=lambda text: started.append(f"nudge:{text}"),
    )


@pytest.mark.asyncio
async def test_hotkey_approves_the_oldest_and_nudges_a_running_turn(tmp_path):
    """ctrl+y goes through the CONTROL queue, so it lands while the turn is still running —
    a `/approve` typed there would be queued and replayed only after it."""
    channel, gate = _BoxChannel(), _gate(tmp_path)
    agent = _RecordingAgent()
    repl = _repl(channel, gate)
    repl._agent = agent
    repl._turn_task = asyncio.ensure_future(asyncio.sleep(5))
    try:
        await _stage_one(gate)

        assert await repl._handle_box_event("approve_pending", None) is True
        assert gate.pending == {}
        assert len(agent.nudges) == 1 and "approved pending #1" in agent.nudges[0]
        assert repl._slash_followup is None, "a running turn must not also start a new one"
    finally:
        repl._turn_task.cancel()


@pytest.mark.asyncio
async def test_hotkey_approve_on_an_idle_session_starts_the_turn_itself(tmp_path):
    """`_dispatch_input` is not on this path, so the hotkey owns starting the follow-up turn."""
    channel, gate = _BoxChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    started: list[str] = []
    repl._agent = _turn_agent(started)
    repl._box_ctrl_q = asyncio.Queue()
    await _stage_one(gate)

    assert await repl._handle_box_event("approve_pending", None) is True
    assert repl._turn_task is not None
    await repl._turn_task
    assert started and "approved pending #1" in started[0]
    assert repl._slash_followup is None, "the follow-up was consumed, not left for the next line"


@pytest.mark.asyncio
async def test_hotkey_deny_drops_it_and_starts_nothing(tmp_path):
    channel, gate = _BoxChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    repl._agent = _RecordingAgent()
    await _stage_one(gate)

    assert await repl._handle_box_event("deny_pending", None) is True
    assert gate.pending == {}
    assert "denied" in channel.sent[-1]
    assert repl._turn_task is None and repl._slash_followup is None


@pytest.mark.asyncio
async def test_staging_draws_the_row_and_answering_empties_it(tmp_path):
    """End to end over the real bus: the gate publishes, the REPL's subscription redraws the row.

    The REPL owns the ROW and nothing else — the transcript line is the channel's own
    PermissionStaged subscription, so a channel that already says it never says it twice
    because the REPL is hosting it.
    """
    channel, gate = _BoxChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    gate.bus = repl._bus
    repl._subscribe_pending()
    try:
        outcome = await _stage_one(gate)
        assert channel.rows[-1] == [outcome.pending], "the row reads the gate's queue, oldest first"
        assert channel.staged == [], "the REPL does not relay the notice for the channel"

        await gate.approve()
        assert channel.rows[-1] == [], "the row shows what is LEFT, not the event's one call"
    finally:
        repl._unsubscribe_pending()


@pytest.mark.asyncio
async def test_a_channel_resolver_takes_the_hotkey_path_for_a_named_id(tmp_path):
    """A Discord reaction names the notice's id; the REPL installs itself as that channel's
    `_pending_resolver` and answers through the same path ctrl+y takes."""
    channel, gate = _BoxChannel(), _gate(tmp_path)
    channel._pending_resolver = None  # the shape DispatchChannel ships with
    agent = _RecordingAgent()
    repl = _repl(channel, gate)
    repl._agent = agent
    repl._subscribe_pending()
    assert channel._pending_resolver is not None
    repl._turn_task = asyncio.ensure_future(asyncio.sleep(5))
    try:
        await _stage_one(gate)
        await channel._pending_resolver("approve", 1)
        assert gate.pending == {}
        assert len(agent.nudges) == 1 and "approved pending #1" in agent.nudges[0]
    finally:
        repl._turn_task.cancel()
        repl._unsubscribe_pending()


@pytest.mark.asyncio
async def test_a_reaction_that_approves_a_parked_call_in_an_idle_discord_session_runs_the_turn_and_closes_the_notice(
    tmp_path, monkeypatch
):
    isolate_discord_env(monkeypatch, tmp_path)
    fake = install_fake_discord(monkeypatch)
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=("7",), ack="✅")
    gate = _gate(tmp_path)
    gate.bus = ch.bus
    repl = _repl(ch, gate, bus=ch.bus)
    started: list[str] = []
    repl._agent = _turn_agent(started)
    repl._subscribe_pending()
    await ch.start()
    try:
        await fake.deliver(fake.message(42, 7, "tidy the old notes"))
        await read_turn(ch)
        await _stage_one(gate)
        notice = ch._pending_notices[1]
        await fake.react(notice.message.id, 42, "✅")
        await asyncio.wait({notice.task}, timeout=2.0)
        assert notice.task.done() and notice.task.exception() is None
        await asyncio.wait_for(repl._turn_task, 2.0)
        assert len(started) == 1 and "approved pending #1" in started[0]
        closing = PENDING_RESOLVED_LINES["approve"].format(id=1)
        assert any(
            op == "edit" and target == f"m{notice.message.id}" and payload.endswith(closing)
            for op, target, payload in fake.log
        )
        assert ch._pending_notices == {}
    finally:
        repl._unsubscribe_pending()
        await ch.stop()


@pytest.mark.asyncio
async def test_classic_loop_marks_its_turn_as_running(tmp_path):
    """A Discord session runs the classic loop, which never went through `_start_turn_task`,
    so `_turn_running()` read False mid-turn and a reaction's approval could start a second
    concurrent turn (critic, 2026-09-12)."""
    channel, gate = _BoxChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    seen: list[bool] = []
    lines = iter(["hello"])

    async def read_input():
        try:
            return next(lines)
        except StopIteration:
            raise EOFError

    async def turn():
        await asyncio.sleep(0)
        seen.append(repl._turn_running())

    async def dispatch(_text):
        return asyncio.ensure_future(turn())

    channel.read_input = read_input
    channel.start = channel.stop = _noop
    repl._establish_workspace_trust = _noop
    repl._dispatch_input = dispatch
    await repl._run_classic()
    assert seen == [True]


async def _noop(*_a, **_k):
    return None


# -------------------------------------------------- /pending N: all of one call, answering none

async def _stage_as(gate: PermissionGate, agent_id: str, command: str, purpose: str | None):
    return await gate.check("bash_exec", {"command": command}, ToolMeta(group="shell"),
                            agent_id=agent_id, session_id="s", purpose=purpose)


@pytest.mark.asyncio
async def test_slash_pending_lists_two_lines_per_call_and_names_the_subagent(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    gate.set_mode("auto")
    gate.asker = _noop_asker
    await _stage_as(gate, "main", "rm -rf ~/old-notes", "clear the old notes")
    await _stage_as(gate, "helper", "rm -rf ~/older " + "z" * 100, None)
    await repl._handle_slash("/pending")
    header, first, says_first, second, says_second = channel.sent[-1].splitlines()
    assert header == "2 waiting on you. /approve N, /deny N; /pending N shows all:"
    assert first.startswith("  #1  0s  bash_exec  rm -rf ~/old-notes") and says_first == "      says: clear the old notes"
    assert second.startswith("  #2  0s  [helper] bash_exec  rm -rf ~/older zzz") and second.endswith("…")
    assert len(second.split("  ", 3)[3]) <= 60 and says_second == "      says: (gave no reason)"


@pytest.mark.asyncio
async def test_slash_pending_n_prints_the_whole_card_and_changes_nothing(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    await _stage_one(gate)
    before = dict(gate.pending)
    assert await repl._handle_slash("/pending 1") is True
    text = channel.sent[-1]
    assert text.startswith("All of #1\n") and "Yes means: this exact call, once" in text and "rm -rf ~/old-notes" in text
    assert dict(gate.pending) == before and gate._approved_once == {}


@pytest.mark.asyncio
async def test_slash_pending_n_typed_mid_turn_prints_at_once_and_queues_nothing(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    repl._box_ctrl_q = asyncio.Queue()
    repl._turn_task = asyncio.ensure_future(asyncio.sleep(5))
    try:
        await _stage_one(gate)
        before = dict(gate.pending)
        await repl._route_during_turn("/pending 1", False)
        assert channel.sent[-1].startswith("All of #1\n")
        assert repl._box_ctrl_q.empty() and dict(gate.pending) == before
        await repl._route_during_turn("/pending 9", False)
        assert channel.sent[-1] == "No pending call #9. /pending lists what is waiting."
    finally:
        repl._turn_task.cancel()


@pytest.mark.asyncio
async def test_slash_pending_with_something_that_is_not_a_number_says_so(tmp_path):
    channel, gate = _RecordingChannel(), _gate(tmp_path)
    repl = _repl(channel, gate)
    await _stage_one(gate)
    await repl._handle_slash("/pending ²")
    assert channel.sent[-1].startswith("/pending takes a pending number")
    await repl._handle_slash("/pending now")
    assert channel.sent[-1].startswith("/pending takes a pending number")
    assert len(gate.pending) == 1


@pytest.mark.asyncio
async def test_the_repl_gives_a_channel_the_gates_full_card(tmp_path):
    channel, gate = _BoxChannel(), _gate(tmp_path)
    channel._full_card = None  # the shape a card-showing channel ships with
    repl = _repl(channel, gate)
    repl._subscribe_pending()
    try:
        await _stage_one(gate)
        assert (await channel._full_card(1)).startswith("All of #1\n")
        assert await channel._full_card(9) == "no such call"
    finally:
        repl._unsubscribe_pending()


# ----------------------------------------------------------- the owner's card (owner-review)

REVIEW_LINE = "reader asks to move mail [3] to Done. text from the mail: `ann: hello`"
OWNER, OTHER, BOT = 42, 43, 999


def _review_meta():
    return ToolMeta(gate_family="review", destructive=True)


async def _owner_session(monkeypatch, tmp_path, mode="auto", *, owner=str(OWNER), **gate_kw):
    from tests.dispatch_support import BOT_USER_ID  # noqa: F401  (the bot's id, 999)

    fake = install_fake_discord(monkeypatch)
    ch = build_dispatch_discord(EventBus(), allow=(str(OWNER), str(OTHER), str(BOT)), channels=(), ack="✅", owner=owner)
    await ch.start()
    conversation = fake.channel(5)
    ch._current_msg = types.SimpleNamespace(conversation=conversation)
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    gate = PermissionGate(boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "g.yaml"),
                          mode=mode, bus=EventBus(), **gate_kw)
    gate.attach_channel(ch)
    return fake, ch, gate


def _call(gate, session="s"):
    return asyncio.ensure_future(gate.check(
        "move_mail", {"n": 3}, _review_meta(), agent_id="a", session_id=session,
        review_line=REVIEW_LINE, review_hint="hint", purpose="tidy up"))


def _card_id(fake) -> int:
    return int(fake.last_sent.id)


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["guarded", "auto", "trusted", "unattended"])
async def test_the_owners_tick_runs_that_one_call_in_each_mode(monkeypatch, tmp_path, mode):
    fake, ch, gate = await _owner_session(monkeypatch, tmp_path, mode)
    try:
        first = _call(gate)
        await _settle()
        assert not first.done(), "the call did not wait for the owner"
        card = fake.last_sent
        assert REVIEW_LINE in card.content and "tidy up" in card.content
        assert "you asked to approve each call of this kind" in card.content
        await fake.react(_card_id(fake), OWNER, "✅")
        assert (await asyncio.wait_for(first, 5)).allowed

        second = _call(gate)
        await _settle()
        assert not second.done(), "one approval ran a second call"
        await fake.react(_card_id(fake), OWNER, "❌")
        outcome = await asyncio.wait_for(second, 5)
        assert not outcome.allowed and outcome.reason.startswith("The owner did not approve this call")
    finally:
        await ch.stop()


@pytest.mark.asyncio
async def test_another_users_answer_and_the_bots_own_reaction_resolve_nothing(monkeypatch, tmp_path):
    fake, ch, gate = await _owner_session(monkeypatch, tmp_path, owner=str(BOT))
    try:
        call = _call(gate)
        await _settle()
        await fake.react(_card_id(fake), BOT, "✅")  # the bot's own echo: dropped by the adapter
        await fake.react(_card_id(fake), OTHER, "✅")
        await fake.react(_card_id(fake), OTHER, "❌")
        await _settle()
        assert not call.done(), "an answer that is not the owner's resolved the card"
        call.cancel()
    finally:
        await ch.stop()


@pytest.mark.asyncio
async def test_an_allowlisted_user_who_is_not_the_owner_cannot_approve_but_can_still_answer_other_cards(monkeypatch, tmp_path):
    fake, ch, gate = await _owner_session(monkeypatch, tmp_path)
    try:
        call = _call(gate)
        await _settle()
        await fake.react(_card_id(fake), OTHER, "✅")
        await _settle()
        assert not call.done()
        await fake.react(_card_id(fake), OWNER, "✅")
        assert (await asyncio.wait_for(call, 5)).allowed

        ordinary = asyncio.ensure_future(ch.ask_permission(_request()))
        await _settle()
        await fake.react(_card_id(fake), OTHER, "✅")
        assert (await asyncio.wait_for(ordinary, 5)).kind == "allow_once"
    finally:
        await ch.stop()


@pytest.mark.asyncio
async def test_the_card_expires_says_so_and_a_late_tick_does_nothing(monkeypatch, tmp_path):
    from localharness.agent.gate_types import GateSettings

    fake, ch, gate = await _owner_session(monkeypatch, tmp_path, settings=GateSettings(ask_timeout_s=0.05))
    try:
        card_id = None
        call = _call(gate)
        await _settle()
        card_id = _card_id(fake)
        outcome = await asyncio.wait_for(call, 5)
        assert outcome.reason.startswith("The owner did not answer within 1 minutes")
        edits = [text for op, target, text in fake.log if op == "edit" and target == f"m{card_id}"]
        assert edits and "expired" in edits[-1] and "An answer now does nothing" in edits[-1]
        assert ch._reaction_waiters == {} and ch._owner_only == set()
        await fake.react(card_id, OWNER, "✅")  # late: nothing is waiting, nothing raises
        assert (await _call(gate)).reason == "No more calls of this kind are asked of the owner in this run."
    finally:
        await ch.stop()


@pytest.mark.asyncio
async def test_a_card_that_cannot_be_sent_is_a_refusal_and_asks_no_one(monkeypatch, tmp_path):
    fake, ch, gate = await _owner_session(monkeypatch, tmp_path, "unattended")
    try:
        async def failing(*_a, **_k):
            raise RuntimeError("no")

        ch._adapter.send = failing  # type: ignore[method-assign]
        outcome = await asyncio.wait_for(_call(gate), 5)
        assert outcome.reason.startswith("The owner could not be sent the card for this call")
        assert ch._reaction_waiters == {}
    finally:
        await ch.stop()


@pytest.mark.asyncio
async def test_a_channel_with_no_owner_refuses_with_the_no_asker_line(monkeypatch, tmp_path):
    fake, ch, gate = await _owner_session(monkeypatch, tmp_path, owner="")
    try:
        before = len(fake.log)
        outcome = await asyncio.wait_for(_call(gate), 5)
        assert outcome.reason == "This call needs the owner's approval and this session cannot ask. hint"
        assert len(fake.log) == before, "a card was posted though nobody may answer it"
    finally:
        await ch.stop()


@pytest.mark.asyncio
async def test_a_scheduled_run_sends_the_card_to_the_owner_and_waits(monkeypatch, tmp_path):
    fake, ch, gate = await _owner_session(monkeypatch, tmp_path, "unattended")
    try:
        ch._current_msg = None
        ch.background = True
        call = _call(gate)
        await _settle()
        assert fake.last_sent.channel.id == fake.dm_channel(OWNER).id
        assert not call.done()
        await fake.react(_card_id(fake), OWNER, "✅")
        assert (await asyncio.wait_for(call, 5)).allowed
    finally:
        await ch.stop()


@pytest.mark.asyncio
async def test_the_card_goes_out_with_no_mention_allowed(monkeypatch, tmp_path):
    fake, ch, gate = await _owner_session(monkeypatch, tmp_path)
    try:
        call = _call(gate)
        await _settle()
        mentions = fake.client.allowed_mentions.kwargs
        assert not any(mentions[k] for k in ("everyone", "users", "roles"))
        call.cancel()
    finally:
        await ch.stop()


@pytest.mark.asyncio
async def test_the_calls_line_stands_in_the_card_unwrapped_so_its_own_code_span_holds(monkeypatch, tmp_path):
    fake, ch, gate = await _owner_session(monkeypatch, tmp_path)
    try:
        call = _call(gate)
        await _settle()
        assert f"move_mail  {REVIEW_LINE}" in fake.last_sent.content
        assert f"`move_mail  {REVIEW_LINE}`" not in fake.last_sent.content
        call.cancel()
    finally:
        await ch.stop()
