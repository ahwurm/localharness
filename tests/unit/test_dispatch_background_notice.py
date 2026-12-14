"""A held call's brief card and its owner notice on the dispatch channel, and 🔎 for all of it."""
from __future__ import annotations

import asyncio
import types
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest
from structlog.testing import capture_logs

from localharness.agent.card import build
from localharness.agent.gate import DENIED_OBSERVATION_PREFIX, PermissionGate
from localharness.agent.gate_types import (
    CALL_NOT_SHOWN_REASON,
    NOT_SHOWN_LINE,
    PENDING_OBSERVATION,
    PendingCall,
    PermissionRequest,
    ToolMeta,
)
from localharness.channels.base import ChannelAdapter
from localharness.channels.terminal import TerminalChannel
from localharness.config.grants import GrantStore
from localharness.core.bus import EventBus
from localharness.core.events import Observation
from localharness.dispatch.adapters.discord import plain_links
from localharness.dispatch.channel import (
    HOW_TO_ANSWER,
    OWNER_MESSAGES,
    PENDING_RESOLVED_LINES,
)
from tests.dispatch_support import build_dispatch_discord, install_fake_discord, isolate_discord_env, read_turn


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


async def _channel(fake, *, owner="42", state_dir=None):
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=["7"], ack="", owner=owner, state_dir=state_dir)
    await ch.start()
    return ch


async def _turn(fake, ch, text="hello"):
    await fake.deliver(fake.message(42, 7, text))
    await read_turn(ch)


def _pending(command="curl [docs](https://example.com/a)", purpose="read the docs", pending_id=1):
    request = PermissionRequest(tool_name="bash_exec", tool_params={"command": command}, klass="shell-destructive",
                                key=None, grantable=False, reason="r", display=f"bash_exec: {command}")
    card = build(request, purpose, parked=True, stat="", workspace=Path("/w"), pending_id=pending_id)
    return PendingCall(id=pending_id, request=replace(request, card=card), rendering=card.call_line, agent_label="",
                       session_id="s", created_at=0.0)


def _sends(fake, target):
    return [r for r in fake.log if r[0] == "send" and r[1] == target]


class _Resolver:
    def __init__(self):
        self.calls = []

    async def __call__(self, action, pending_id):
        self.calls.append((action, pending_id))


async def test_a_parked_notice_is_the_brief_card_and_how_to_answer(fake):
    ch = await _channel(fake)
    resolver = ch._pending_resolver = _Resolver()
    try:
        await _turn(fake, ch)
        pending = _pending()
        await ch.send_pending_notice(pending, 2)
        notice = ch._pending_body(pending, 2)
        assert _sends(fake, "c7")[-1] == ("send", "c7", plain_links(notice))
        assert notice.splitlines()[0] == "⏸ **needs you**  #1  (2 pending)"
        assert notice.splitlines()[1] == "Agent says: `read the docs`" and notice.splitlines()[-1] == HOW_TO_ANSWER
        assert NOT_SHOWN_LINE not in notice
        message_id = fake.last_sent.id
        assert [r[2] for r in fake.log if r[0] == "react" and r[1] == f"m{message_id}"][-3:] == ["✅", "❌", "🔎"]
        await fake.react(message_id, 42, "✅")
        for _ in range(6):
            await asyncio.sleep(0)
        assert resolver.calls == [("approve", 1)]
        assert ("edit", f"m{message_id}", plain_links(notice + "\n" + PENDING_RESOLVED_LINES["approve"].format(id=1))) in fake.log
    finally:
        await ch.stop()


async def test_the_parked_call_without_a_card_keeps_the_call_line(fake):
    ch = await _channel(fake)
    try:
        await _turn(fake, ch)
        pending = _pending()
        pending = replace(pending, request=replace(pending.request, card=None), rendering="bash_exec: ls")
        await ch.send_pending_notice(pending, 1)
        assert "`bash_exec: ls`" in _sends(fake, "c7")[-1][2]
    finally:
        await ch.stop()


def test_a_channel_that_cannot_say_has_no_room():
    assert TerminalChannel(EventBus(), {}).can_notify() is False
    assert ChannelAdapter.can_notify(object()) is False


async def test_can_notify_is_false_when_the_owner_budget_is_spent(fake):
    ch = await _channel(fake)
    ch.background = True
    try:
        await _turn(fake, ch)
        ch.turn_ended()
        await ch.turn_started("schedule")
        assert ch.can_notify()
        for _ in range(OWNER_MESSAGES):
            await ch.send_message("y")
        assert len(_sends(fake, "c10042")) == OWNER_MESSAGES
        before = len(fake.log)
        assert not ch.can_notify()
        assert len(fake.log) == before
        await ch.turn_started("schedule")
        assert ch.can_notify()
    finally:
        await ch.stop()


async def test_can_notify_is_false_when_the_notice_has_no_destination(fake):
    ch = await _channel(fake, owner="")
    ch.background = True
    try:
        await ch.turn_started("schedule")
        assert not ch.can_notify()
        await _turn(fake, ch)
        assert ch.can_notify()
    finally:
        await ch.stop()


async def test_can_notify_is_false_while_the_owner_lookup_backs_off(fake):
    ch = await _channel(fake)
    ch.background = True
    try:
        await _turn(fake, ch)
        ch.turn_ended()
        await ch.turn_started("schedule")
        fake.fail_owner_lookup = True
        await ch.send_message("y")
        fake.fail_owner_lookup = False
        assert not ch.can_notify()
        ch._lookup_retry_at = 0.0
        assert ch.can_notify()
    finally:
        await ch.stop()


def _refusal(*, staged):
    return Observation(agent_id="a", session_id="s", observation_type="tool_result", tool_name="bash_exec",
                       output="[DENIED]", error=f"{DENIED_OBSERVATION_PREFIX}needs a human (pending #1)",
                       staged=staged)


async def test_staged_call_sends_no_denial_line_in_a_background_session(fake):
    ch = await _channel(fake)
    ch.background = True
    try:
        await _turn(fake, ch)
        before = len(fake.log)
        await ch.on_observation(_refusal(staged=True))
        assert fake.log[before:] == []
        await ch.on_observation(_refusal(staged=False))
        (line,) = [r for r in fake.log[before:] if r[0] == "send" and r[1] == "c7" and "permission denied" in r[2]]
        assert line[2].startswith("❌ permission denied — bash_exec:")
    finally:
        await ch.stop()


async def test_staged_call_keeps_its_denial_line_in_an_ordinary_session(fake):
    ch = await _channel(fake)
    try:
        await _turn(fake, ch)
        await ch.on_observation(_refusal(staged=True))
        assert any(r[0] == "send" and r[1] == "c7" and r[2].startswith("❌ permission denied — bash_exec:")
                   for r in fake.log)
    finally:
        await ch.stop()


SHELL = ToolMeta(group="shell")
DELETE = {"command": "rm -rf ~/old-notes", "timeout_s": 30}


async def _held(fake, tmp_path, *, owner="42", mode="auto", state_dir=None):
    ch = await _channel(fake, owner=owner, state_dir=state_dir)
    ch.background = True
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    gate = PermissionGate(boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "grants.yaml"),
                          mode=mode)
    gate.attach_channel(ch)
    gate.bus = ch.bus
    ch._full_card = gate.full_card
    return ch, gate


async def _call(gate, params, purpose=None):
    return await gate.check("bash_exec", params, SHELL, agent_id="main", session_id="s", purpose=purpose)


async def _settle():
    await asyncio.sleep(0.1)


async def test_a_background_notice_is_the_brief_card_and_names_what_the_call_hides(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _turn(fake, ch)
        out = await _call(gate, DELETE, purpose="clear the old notes")
        pending = out.pending
        assert pending is not None and out.allowed is False
        sent = _sends(fake, "c7")[-1][2]
        assert sent == plain_links(ch._pending_body(pending, 1))
        assert "Agent says: `clear the old notes`" in sent and NOT_SHOWN_LINE in sent
        assert sent.endswith(HOW_TO_ANSWER) and "working_dir" not in sent
    finally:
        await ch.stop()


async def test_a_magnifier_sends_every_parameter_and_leaves_the_call_pending(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _turn(fake, ch)
        pending = (await _call(gate, DELETE)).pending
        message_id = fake.last_sent.id
        before = len(fake.log)
        await fake.react(message_id, 42, "🔎")
        await _settle()
        (card,) = [r for r in fake.log[before:] if r[0] == "send" and r[1] == "c7"]
        assert card[2].startswith("```\nAll of #1\n") and card[2].endswith("\n```")
        for line in ("command:\n  rm -rf ~/old-notes", "timeout_s:\n  30", f"working_dir (default):\n  {gate.workspace}"):
            assert line in card[2]
        assert gate.pending == {1: pending} and 1 in ch._pending_notices
        before = len(fake.log)
        await fake.react(fake.last_sent.id, 42, "✅")
        await _settle()
        assert [r for r in fake.log[before:] if r[0] == "edit"] == []
    finally:
        await ch.stop()


async def test_the_staged_log_carries_the_short_form_not_the_whole_call(fake, tmp_path, caplog):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _turn(fake, ch)
        with caplog.at_level("INFO"):
            out = await _call(gate, DELETE)
        assert out.pending is not None
        assert out.pending.request.display in caplog.text
        assert "working_dir (default)" not in caplog.text
    finally:
        await ch.stop()


async def _spent(fake, ch):
    await _turn(fake, ch)
    ch.turn_ended()
    await ch.turn_started("schedule")
    for _ in range(OWNER_MESSAGES):
        await ch.send_message("x")
    assert len(_sends(fake, "c10042")) == OWNER_MESSAGES


async def test_spent_owner_budget_rejects_the_held_call(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _spent(fake, ch)
        before = len(fake.log)
        out = await _call(gate, {"command": "rm -rf ~/old-notes"})
        assert out.allowed is False and out.pending is None and out.reason == CALL_NOT_SHOWN_REASON
        assert gate.pending == {} and gate._pending_seq == 0
        assert len(fake.log) == before
    finally:
        await ch.stop()


def _skipped(reason=CALL_NOT_SHOWN_REASON):
    return Observation(agent_id="a", session_id="s", observation_type="tool_result", tool_name="bash_exec",
                       output="[DENIED]", error=DENIED_OBSERVATION_PREFIX + reason, staged=False)


async def _scheduled(fake, ch):
    await _turn(fake, ch)
    ch.turn_ended()
    await ch.turn_started("schedule")


async def test_a_call_no_notice_can_reach_the_owner_about_is_refused_and_the_owner_told(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path, owner="")
    try:
        await ch.turn_started("schedule")
        before = len(fake.log)
        out = await _call(gate, {"command": "rm -rf ~/old-notes"})
        assert out.reason == CALL_NOT_SHOWN_REASON and gate.pending == {}
        assert len(fake.log) == before
        await _turn(fake, ch)
        before = len(fake.log)
        await ch.on_observation(_skipped(out.reason))
        assert fake.log[before:] == [
            ("send", "c7", "a call was skipped because the owner cannot be sent a notice about it now (bash_exec).")]
    finally:
        await ch.stop()


@pytest.mark.parametrize("command", ["rm -rf ~/" + "a" * 2500, "rm -rf ~/x && echo ```y```"], ids=["long", "fence"])
async def test_a_long_call_or_one_with_a_code_fence_is_parked_and_sent_as_a_file(fake, tmp_path, command):
    ch, gate = await _held(fake, tmp_path, state_dir=tmp_path / "state")
    try:
        await _scheduled(fake, ch)
        out = await _call(gate, {"command": command})
        assert out.pending is not None
        notice = _sends(fake, "c10042")[-1]
        assert len(notice[2]) <= ch._adapter.message_limit
        before = len(fake.log)
        await fake.react(fake.last_sent.id, 42, "🔎")
        await _settle()
        files = [r for r in fake.log[before:] if r[0] == "file"]
        assert files == [("file", "c10042", "call-1.txt")]
        assert command in fake.files[-1].text and fake.files[-1].text.startswith("All of #1\n")
        assert not any((tmp_path / "state").rglob("*.txt")), "the file is removed once sent"
        assert gate.pending == {1: out.pending}
    finally:
        await ch.stop()


async def test_the_card_file_is_not_written_through_a_link_planted_at_its_name(fake, tmp_path):
    victim = tmp_path / "victim"
    victim.write_text("keep\n")
    planted = tmp_path / "state" / "artifacts" / "approval-card" / "call-1.txt"
    planted.parent.mkdir(parents=True)
    planted.symlink_to(victim)
    ch, gate = await _held(fake, tmp_path, state_dir=tmp_path / "state")
    try:
        await _scheduled(fake, ch)
        out = await _call(gate, {"command": "rm -rf ~/" + "a" * 2500})
        assert out.pending is not None
        before = len(fake.log)
        await fake.react(fake.last_sent.id, 42, "🔎")
        await _settle()
        assert [r for r in fake.log[before:] if r[0] == "file"] == [("file", "c10042", "call-1.txt")]
        assert fake.files[-1].text.startswith("All of #1\n")
        assert victim.read_text() == "keep\n"
    finally:
        await ch.stop()


async def test_the_whole_card_goes_out_as_plain_messages_when_there_is_no_state_dir(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _scheduled(fake, ch)
        out = await _call(gate, {"command": "rm -rf ~/" + "a" * 2500})
        before = len(fake.log)
        await fake.react(fake.last_sent.id, 42, "🔎")
        await _settle()
        assert len([r for r in fake.log[before:] if r[0] == "send"]) >= 2 and out.pending is not None
    finally:
        await ch.stop()


async def test_skipped_line_may_fall_to_the_cap(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _spent(fake, ch)
        out = await _call(gate, {"command": "rm -rf ~/old-notes"})
        before = len(fake.log)
        with capture_logs() as logs:
            await ch.on_observation(_skipped(out.reason))
        assert fake.log[before:] == [("send", "c10042", f"cut at {OWNER_MESSAGES} characters; ask for the rest.")]
        assert [e["event"] for e in logs] == ["discord_owner_cap_dropped"]
    finally:
        await ch.stop()


def _due():
    try:
        return datetime(2026, 12, 3, 9, 0, tzinfo=ZoneInfo("Europe/Berlin"))
    except ZoneInfoNotFoundError:
        pytest.skip("Europe/Berlin is not in the system zone database")


PREFIX = "from the scheduled run of 2026-12-03 09:00 Europe/Berlin: "


async def _held_in_a_scheduled_run(fake, tmp_path, **kw):
    ch, gate = await _held(fake, tmp_path, **kw)
    await _turn(fake, ch)
    ch.turn_ended()
    await ch.turn_started("schedule", due=_due())
    return ch, gate


async def test_scheduled_call_is_parked_and_owner_told_in_auto(fake, tmp_path):
    ch, gate = await _held_in_a_scheduled_run(fake, tmp_path)
    try:
        out = await _call(gate, DELETE)
        assert out.pending is not None and out.allowed is False
        (sent,) = _sends(fake, "c10042")
        assert sent[2] == plain_links(ch._pending_body(out.pending, 1))
        assert sent[2].startswith(PREFIX + "\n⏸ **needs you**  #1  (1 pending)\n")
        assert _sends(fake, "c7") == []
    finally:
        await ch.stop()


async def test_model_is_told_to_work_around_a_pending_call(fake, tmp_path):
    ch, gate = await _held_in_a_scheduled_run(fake, tmp_path)
    try:
        out = await _call(gate, DELETE, purpose="clear the old notes")
        assert out.reason == PENDING_OBSERVATION.format(id=1, rendering=out.pending.rendering)
        assert "Continue the task without this step, work around it" in out.reason
        assert "clear the old notes" not in out.reason
    finally:
        await ch.stop()


async def test_scheduled_question_rejected_in_guarded(fake, tmp_path):
    ch, gate = await _held_in_a_scheduled_run(fake, tmp_path, mode="guarded")
    try:
        out = await _call(gate, DELETE)
        assert out.allowed is False and out.pending is None
        assert _sends(fake, "c10042") == [] and _sends(fake, "c7") == []
        await ch.on_observation(Observation(
            agent_id="a", session_id="s", observation_type="tool_result", tool_name="bash_exec", output="[DENIED]",
            error=f"{DENIED_OBSERVATION_PREFIX}{out.reason}", staged=False))
        (line,) = [r[2] for r in _sends(fake, "c10042")]
        assert line.startswith("❌ permission denied — bash_exec:")
    finally:
        await ch.stop()


async def test_a_blocking_ask_is_the_brief_card_with_its_answers_and_a_magnifier(fake, tmp_path):
    ch = await _channel(fake)
    workspace = tmp_path / "project"
    workspace.mkdir()
    gate = PermissionGate(boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "g.yaml"), mode="guarded")
    gate.attach_channel(ch, operator=True)
    ch._full_card = gate.full_card
    try:
        await _turn(fake, ch)
        task = asyncio.ensure_future(gate.check(
            "bash_exec", {"command": "cargo publish"}, SHELL, agent_id="main", session_id="s", purpose="ship the crate"))
        await _settle()
        message_id = fake.last_sent.id
        body = _sends(fake, "c7")[-1][2]
        lines = body.splitlines()
        assert lines[0] == "🛑 **Permission needed**" and lines[1] == "Agent says: `ship the crate`"
        assert lines[3] == "`bash_exec  cargo publish`" and lines[4] == HOW_TO_ANSWER
        assert lines[5] == "♾️ always in this workspace"
        assert [r[2] for r in fake.log if r[0] == "react" and r[1] == f"m{message_id}"] == ["✅", "♾️", "❌", "🔎"]
        before = len(fake.log)
        await fake.react(message_id, 42, "🔎")
        await _settle()
        assert not task.done()
        (card,) = [r for r in fake.log[before:] if r[0] == "send"]
        assert card[2].startswith("```\nAll of this call\n")
        await fake.react(message_id, 42, "✅")
        assert (await asyncio.wait_for(task, 2)).allowed
    finally:
        await ch.stop()


async def test_an_ungrantable_blocking_ask_says_it_asks_every_time(fake, tmp_path):
    ch = await _channel(fake)
    workspace = tmp_path / "project"
    workspace.mkdir()
    gate = PermissionGate(boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "g.yaml"), mode="guarded")
    gate.attach_channel(ch, operator=True)
    try:
        await _turn(fake, ch)
        task = asyncio.ensure_future(gate.check(
            "bash_exec", {"command": "rm -rf build"}, SHELL, agent_id="main", session_id="s"))
        await _settle()
        assert _sends(fake, "c7")[-1][2].splitlines()[-1] == "This one asks every time; it cannot be remembered."
        assert [r[2] for r in fake.log if r[0] == "react" and r[1] == f"m{fake.last_sent.id}"] == ["✅", "❌", "🔎"]
        task.cancel()
    finally:
        await ch.stop()


async def test_pending_n_typed_on_discord_sends_the_whole_card_the_way_the_magnifier_does(fake, tmp_path):
    from localharness.cli.repl import OrchestratorREPL

    ch, gate = await _held(fake, tmp_path)
    try:
        await _turn(fake, ch)
        await _call(gate, DELETE)
        repl = OrchestratorREPL(orchestrator=types.SimpleNamespace(active_workflow=None), agent_loop=None,
                                channel=ch, bus=ch.bus, gate=gate)
        before = len(fake.log)
        await repl._handle_pending_cmd("1")
        (card,) = [r for r in fake.log[before:] if r[0] == "send"]
        assert card[2].startswith("```\nAll of #1\n") and 1 in gate.pending
    finally:
        await ch.stop()
