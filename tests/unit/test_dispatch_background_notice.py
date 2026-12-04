"""A held call's whole-call notice on the dispatch channel."""
from __future__ import annotations

import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest
from structlog.testing import capture_logs

from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import CALL_NOT_SHOWN_REASON, PENDING_OBSERVATION, PendingCall, PermissionRequest, ToolMeta
from localharness.channels.base import PERMISSION_DENIED_LINE, ChannelAdapter
from localharness.channels.terminal import TerminalChannel
from localharness.agent.gate import DENIED_OBSERVATION_PREFIX
from localharness.config.grants import GrantStore
from localharness.core.bus import EventBus
from localharness.core.events import Observation
from localharness.dispatch.adapters.discord import plain_links
from localharness.dispatch.channel import (
    OWNER_MESSAGES,
    PENDING_NO_RESOLVER_LINE,
    PENDING_RESOLVED_LINES,
    background_notice,
    pending_notice_body,
)
from tests.dispatch_support import (
    build_dispatch_discord, install_fake_discord, isolate_discord_env, read_turn)

TEXT = ("held: it deletes files outside the project\n```\nbash_exec\ncurl [docs](https://example.com/a)\n```\n"
        "nothing is left out")


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


async def _channel(fake, *, owner="42"):
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=["7"], ack="", owner=owner)
    await ch.start()
    return ch


async def _turn(fake, ch, text="hello"):
    await fake.deliver(fake.message(42, 7, text))
    await read_turn(ch)


def _pending(rendering, *, whole, pending_id=1):
    return PendingCall(
        id=pending_id,
        request=PermissionRequest(tool_name="bash_exec", tool_params={}, klass="shell-destructive", key=None,
                                  grantable=False, reason="r", display=rendering),
        rendering=rendering, agent_label="", session_id="s", created_at=0.0, whole=whole)


def _sends(fake, target):
    return [r for r in fake.log if r[0] == "send" and r[1] == target]


class _Resolver:
    def __init__(self):
        self.calls = []

    async def __call__(self, action, pending_id):
        self.calls.append((action, pending_id))


async def test_background_notice_is_sent_as_built(fake):
    ch = await _channel(fake)
    resolver = ch._pending_resolver = _Resolver()
    try:
        await _turn(fake, ch)
        await ch.send_pending_notice(_pending(TEXT, whole=True), 1)
        notice = background_notice(1, 1, TEXT)
        assert _sends(fake, "c7")[-1] == ("send", "c7", notice)
        assert "[docs](https://example.com/a)" in notice
        assert fake.suppressed[-1] == ("send", True)
        message_id = fake.last_sent.id
        assert [r[2] for r in fake.log if r[0] == "react" and r[1] == f"m{message_id}"][-2:] == ["✅", "❌"]
        await fake.react(message_id, 42, "✅")
        for _ in range(6):
            await asyncio.sleep(0)
        assert resolver.calls == [("approve", 1)]
        assert ("edit", f"m{message_id}", notice + "\n" + PENDING_RESOLVED_LINES["approve"].format(id=1)) in fake.log
        assert fake.suppressed[-1] == ("edit", True)
    finally:
        await ch.stop()


async def test_notice_fits_is_exact_at_the_limit(fake):
    ch = await _channel(fake)
    try:
        await _turn(fake, ch)
        longest = max(len(line.format(id=1)) for line in (*PENDING_RESOLVED_LINES.values(), PENDING_NO_RESOLVER_LINE))
        n = ch._adapter.message_limit - len(background_notice(1, 1, "")) - 1 - longest
        assert ch.notice_fits(1, 1, "x" * n)
        assert not ch.notice_fits(1, 1, "x" * (n + 1))
        assert not ch.notice_fits(10, 1, "x" * n)
        assert not ch.notice_fits(1, 10, "x" * n)
        before = len(fake.log)
        ch.notice_fits(1, 1, "x")
        assert len(fake.log) == before
    finally:
        await ch.stop()


async def test_an_ordinary_pending_call_keeps_the_short_notice(fake):
    ch = await _channel(fake)
    try:
        await _turn(fake, ch)
        pending = _pending("bash_exec: curl [docs](https://example.com/a)", whole=False)
        await ch.send_pending_notice(pending, 1)
        sent = _sends(fake, "c7")[-1][2]
        assert sent == plain_links(pending_notice_body(pending, 1, ch._adapter.message_limit))
        assert "docs (<https://example.com/a>)" in sent
    finally:
        await ch.stop()


def test_a_channel_that_cannot_say_has_no_room():
    assert TerminalChannel(EventBus(), {}).notice_fits(1, 1, "x") is False
    assert ChannelAdapter.notice_fits(object(), 1, 1, "x") is False


async def test_notice_fits_is_false_when_the_owner_budget_is_spent(fake):
    ch = await _channel(fake)
    ch.background = True
    try:
        await _turn(fake, ch)
        ch.turn_ended()
        await ch.turn_started("schedule")
        assert ch.notice_fits(1, 1, "x")
        for _ in range(OWNER_MESSAGES):
            await ch.send_message("y")
        assert len(_sends(fake, "c10042")) == OWNER_MESSAGES
        before = len(fake.log)
        assert not ch.notice_fits(1, 1, "x")
        assert len(fake.log) == before
        await ch.turn_started("schedule")
        assert ch.notice_fits(1, 1, "x")
    finally:
        await ch.stop()


async def test_notice_fits_is_false_when_the_notice_has_no_destination(fake):
    ch = await _channel(fake, owner="")
    ch.background = True
    try:
        await ch.turn_started("schedule")
        assert not ch.notice_fits(1, 1, "x")
        await _turn(fake, ch)
        assert ch.notice_fits(1, 1, "x")
    finally:
        await ch.stop()


async def test_notice_fits_is_false_while_the_owner_lookup_backs_off(fake):
    ch = await _channel(fake)
    ch.background = True
    try:
        await _turn(fake, ch)
        ch.turn_ended()
        await ch.turn_started("schedule")
        fake.fail_owner_lookup = True
        await ch.send_message("y")
        fake.fail_owner_lookup = False
        assert not ch.notice_fits(1, 1, "x")
        ch._lookup_retry_at = 0.0
        assert ch.notice_fits(1, 1, "x")
    finally:
        await ch.stop()


async def test_a_verbatim_message_reaches_the_owner_unchanged_and_whole(fake):
    ch = await _channel(fake)
    try:
        await _turn(fake, ch)
        await ch.send_message(TEXT, metadata={"verbatim": True})
        assert _sends(fake, "c7")[-1] == ("send", "c7", TEXT)
        await ch.send_message(TEXT)
        assert _sends(fake, "c7")[-1][2] == plain_links(TEXT) != TEXT
    finally:
        await ch.stop()


class _Sink:
    def __init__(self):
        self.sent = []

    async def send_message(self, content, agent_id=None, metadata=None):
        self.sent.append((content, metadata))


async def test_pending_list_and_answer_echo_send_a_whole_call_verbatim():
    import types

    from localharness.cli.repl import OrchestratorREPL

    whole, short = _pending(TEXT, whole=True, pending_id=1), _pending("ls", whole=False, pending_id=2)

    async def approve(n):
        return whole

    gate = types.SimpleNamespace(pending={1: whole, 2: short}, approve=approve)
    sink = _Sink()
    repl = OrchestratorREPL(orchestrator=types.SimpleNamespace(active_workflow=None), agent_loop=None,
                            channel=sink, bus=EventBus(), gate=gate)
    await repl._handle_pending_cmd()
    verbatim = [text for text, meta in sink.sent if (meta or {}).get("verbatim")]
    assert len(verbatim) == 1 and TEXT in verbatim[0] and "ls" not in verbatim[0]
    assert any("ls" in text for text, meta in sink.sent if not (meta or {}).get("verbatim"))
    sink.sent.clear()
    await repl._handle_pending_answer("1", approve=True)
    assert sink.sent[0][1].get("verbatim") is True and TEXT in sink.sent[0][0]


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


async def _held(fake, tmp_path, *, owner="42", mode="auto"):
    ch = await _channel(fake, owner=owner)
    ch.background = True
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    gate = PermissionGate(boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "grants.yaml"),
                          mode=mode)
    gate.attach_channel(ch)
    gate.bus = ch.bus
    return ch, gate


async def _call(gate, params):
    return await gate.check("bash_exec", params, SHELL, agent_id="main", session_id="s")


async def test_notice_shows_every_parameter(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _turn(fake, ch)
        out = await _call(gate, DELETE)
        pending = out.pending
        assert pending is not None and pending.whole is True
        assert ("send", "c7", background_notice(1, 1, pending.rendering)) in fake.log
        for line in ("command:\n  rm -rf ~/old-notes", "timeout_s:\n  30",
                     f"working_dir (default):\n  {gate.workspace}"):
            assert line in pending.rendering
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


async def test_long_call_is_rejected_and_owner_told(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _scheduled(fake, ch)
        before = len(fake.log)
        out = await _call(gate, {"command": "rm -rf ~/" + "a" * 2500})
        assert out.reason == CALL_NOT_SHOWN_REASON and gate.pending == {}
        assert len(fake.log) == before
        await ch.on_observation(_skipped(out.reason))
        assert fake.log[before:] == [
            ("send", "c10042", "a call was skipped because it cannot be shown whole in one notice (bash_exec).")]
    finally:
        await ch.stop()


async def test_file_write_content_counts_toward_the_fit(fake, tmp_path):
    ch, gate = await _held(fake, tmp_path)
    try:
        await _turn(fake, ch)

        async def write(content):
            request = PermissionRequest(tool_name="write", tool_params={"path": "/tmp/out.txt", "content": content},
                                        klass="edit-outside", key=None, grantable=False, reason="r", display="d")
            return await gate._stage(request, agent_id="main", session_id="s", call_id=None, identity=content[:3] + str(len(content)))

        short = await write("a" * 100)
        assert short.pending is not None and short.pending.whole
        assert "a" * 100 in _sends(fake, "c7")[-1][2]
        assert (await write("a" * 1950)).reason == CALL_NOT_SHOWN_REASON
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
        assert out.pending is not None and out.pending.whole is True and out.allowed is False
        assert _sends(fake, "c10042") == [("send", "c10042", background_notice(1, 1, out.pending.rendering, prefix=PREFIX))]
        assert _sends(fake, "c7") == []
    finally:
        await ch.stop()


async def test_model_is_told_to_work_around_a_pending_call(fake, tmp_path):
    ch, gate = await _held_in_a_scheduled_run(fake, tmp_path)
    try:
        out = await _call(gate, DELETE)
        assert out.reason == PENDING_OBSERVATION.format(id=1, rendering=out.pending.rendering)
        assert "Continue the task without this step, work around it" in out.reason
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
        assert _sends(fake, "c7") == []
    finally:
        await ch.stop()


async def test_the_scheduled_prefix_counts_toward_the_fit(fake):
    ch = await _channel(fake)
    ch.background = True
    try:
        await _turn(fake, ch)
        longest = max(len(line.format(id=1)) for line in (*PENDING_RESOLVED_LINES.values(), PENDING_NO_RESOLVER_LINE))
        room = ch._adapter.message_limit - 1 - longest
        ch.turn_ended()
        await ch.turn_started("schedule", due=_due())
        n = room - len(background_notice(1, 1, "", prefix=PREFIX))
        assert ch.notice_fits(1, 1, "x" * n) and not ch.notice_fits(1, 1, "x" * (n + 1))
        ch.turn_ended()
        await ch.turn_started("parked")
        n = room - len(background_notice(1, 1, ""))
        assert ch.notice_fits(1, 1, "x" * n) and not ch.notice_fits(1, 1, "x" * (n + 1))
    finally:
        await ch.stop()
