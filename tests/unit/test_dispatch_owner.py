"""Who the Discord bot may message first, and how a send with no message to answer reaches them."""
from __future__ import annotations

import asyncio
import inspect
import types
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest
import yaml
from pydantic import ValidationError
from structlog.testing import capture_logs

from localharness.config.loader import ConfigLoader
from localharness.core.artifacts import artifact_root, write_artifact
from localharness.core.bus import EventBus
from localharness.core.events import Observation
from localharness.dispatch.channel import PENDING_RESOLVED_LINES, PERMISSION_REACTIONS, InboundMessage, _chunk
from localharness.dispatch.config import DiscordSettings, DispatchConfig
from localharness.dispatch.plugin import OWNER_LESS_LINE, DispatchPlugin
from localharness.plugins.api import PluginContext, PluginPaths
from localharness.plugins.resolve import resolve
from localharness.tools.registry import ToolRegistry
from tests.dispatch_support import (
    build_dispatch_discord, install_fake_discord, isolate_discord_env, read_turn)
from tests.unit.test_channel_permission_asks import _gate, _repl, _request, _stage_one
from tests.unit.test_dispatch_attachments import _upload
from tests.unit.test_image_content import png_bytes
from tests.unit.test_instructions_channels import FakeChatAdapter

_MINIMAL = {
    "version": "1",
    "provider": {"provider_type": "vllm", "base_url": "http://localhost:8000/v1",
                 "default_model": "global-model"},
}


def _layers(tmp_path, discord: dict, workspace: dict | None = None):
    g, ws = tmp_path / "global", tmp_path / "proj" / ".localharness"
    ws.mkdir(parents=True)
    g.mkdir()
    (g / "config.yaml").write_text(
        yaml.dump({**_MINIMAL, "dispatch": {"enabled": True, "discord": {"token": "t", **discord}}}),
        encoding="utf-8")
    if workspace is not None:
        (ws / "config.yaml").write_text(yaml.dump({"dispatch": {"discord": workspace}}), encoding="utf-8")
    return resolve(ConfigLoader(config_dir=g, local_config_dir=ws), extra_installed=lambda extra: True)


@pytest.mark.parametrize("allow, owner, resolved", [
    (["42"], "", "42"),
    (["42", "43"], "43", "43"),
    (["42", "43"], "", ""),
    ([], "", ""),
])
def test_owner_is_single_allow_entry(allow, owner, resolved):
    assert DiscordSettings(allow=allow, owner=owner).resolved_owner() == resolved


@pytest.mark.parametrize("raw", [43, "43", [43]])
def test_owner_is_one_id(raw):
    assert DiscordSettings(allow=["42", "43"], owner=raw).owner == "43"


@pytest.mark.parametrize("raw", [True, "abc", "42,43", [42, 43]])
def test_owner_refuses_anything_but_one_id(raw):
    with pytest.raises(ValidationError):
        DiscordSettings(allow=["42", "43"], owner=raw)


def test_owner_key_must_be_allowed(tmp_path):
    with pytest.raises(ValidationError) as e:
        DiscordSettings(allow=["42"], owner="43")
    assert e.value.errors()[0]["loc"] == ("owner",)
    assert "owner must be one of dispatch.discord.allow" in e.value.errors()[0]["msg"]

    entry = _layers(tmp_path, {"allow": ["42"], "owner": "43"}).plan.entry("dispatch")
    assert entry.state == "failed" and entry.reason.startswith("invalid settings — dispatch.discord.owner: ")


def test_workspace_layer_cannot_set_the_owner(tmp_path):
    r = _layers(tmp_path, {"allow": ["42"]}, workspace={"owner": "43"})
    assert any("ignoring dispatch.discord.owner in " in w for w in r.warnings)
    assert r.settings["dispatch"].config.discord.resolved_owner() == "42"
    assert isinstance(r.settings["dispatch"].config, DispatchConfig)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


def _ctx(tmp_path, **discord) -> PluginContext:
    paths = PluginPaths(global_config_dir=tmp_path / "global", workspace=None, state_dir=tmp_path / "state")
    return PluginContext(bus=EventBus(), tools=ToolRegistry(), hooks=None,
                         config=DispatchConfig(discord=discord), agent_config=None, paths=paths, llm=None)


def test_no_owner_with_several_allowed(tmp_path, fake):
    assert OWNER_LESS_LINE == ("discord: several accounts are allowed and none is the owner, so nothing is "
                               "sent first: localharness plugins enable dispatch --set discord.owner=<id>")
    rows = DispatchPlugin().doctor(_ctx(tmp_path, token="t", allow=["42", "43"]))
    assert [(r.status, r.detail) for r in rows][1:] == [("warn", OWNER_LESS_LINE)] and rows[0].status == "pass"
    for discord in ({"allow": ["42", "43"], "owner": "43"}, {"allow": ["42"]}):
        assert [r.status for r in DispatchPlugin().doctor(_ctx(tmp_path, token="t", **discord))] == ["pass"]
    assert [r.status for r in DispatchPlugin().doctor(_ctx(tmp_path))] == ["skip"]


@pytest.mark.parametrize("discord, owner", [
    ({"allow": ["42"]}, "42"),
    ({"allow": ["42", "43"], "owner": "43"}, "43"),
    ({"allow": ["42", "43"]}, ""),
])
async def test_make_channel_carries_the_owner(tmp_path, fake, discord, owner):
    p = DispatchPlugin()
    await p.start(_ctx(tmp_path, token="t", **discord))
    assert p.make_channel("discord", EventBus())._owner == owner


async def test_owner_conversation_is_opened_once(fake):
    ch = build_dispatch_discord(EventBus(), allow=["42"], channels=(), ack="", owner="42")
    await ch.start()
    try:
        first = await ch._adapter.owner_conversation("42")
        assert await ch._adapter.owner_conversation("42") is first
        assert first is fake.dm_channel(42) and first.id == 10042
        assert fake.owner_lookups == [42]
        await ch._adapter.send(first, "hello")
        assert ("send", "c10042", "hello") in fake.log
    finally:
        await ch.stop()


def test_the_installed_library_opens_a_direct_message_the_way_the_adapter_does():
    discord = pytest.importorskip("discord")
    from inspect import iscoroutinefunction

    assert iscoroutinefunction(discord.Client.fetch_user)
    assert iscoroutinefunction(discord.User.create_dm)
    assert issubclass(discord.Forbidden, discord.HTTPException)
    assert issubclass(discord.HTTPException, discord.DiscordException) and issubclass(discord.DiscordException, Exception)


def test_base_channel_brackets_do_nothing():
    from localharness.channels.acp import AcpChannel
    from localharness.channels.base import ChannelAdapter
    from localharness.channels.mobile.channel import MobileChannel
    from localharness.channels.terminal import TerminalChannel
    from localharness.dispatch.channel import DispatchChannel

    assert inspect.iscoroutinefunction(ChannelAdapter.turn_started)
    assert not inspect.iscoroutinefunction(ChannelAdapter.turn_ended)
    assert asyncio.run(ChannelAdapter.turn_started(None, "message")) is None
    assert ChannelAdapter.turn_ended(None) is None
    for cls in (TerminalChannel, MobileChannel, AcpChannel, DispatchChannel):
        assert callable(cls.turn_started) and callable(cls.turn_ended)


async def _channel(fake, *, owner="42", allow=("42",), **state):
    ch = build_dispatch_discord(EventBus(), allow=allow, channels=["7"], ack="", owner=owner, **state)
    await ch.start()
    return ch


async def _answered_turn(fake, ch, text="hello"):
    await fake.deliver(fake.message(42, 7, text))
    await read_turn(ch)


def _posts(fake, target):
    return [r for r in fake.log if r[0] == "send" and r[1] == target]


async def test_send_without_target_goes_to_owner(fake):
    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        await ch.send_message("in the turn")
        ch.turn_ended()
        await ch.send_message("[docs](https://example.com/a)\n" + "\n".join(["z" * 1480] * 3))
        sent = _posts(fake, "c10042")
        assert len(sent) == 3 and all(len(r[2]) <= 2000 for r in sent), sent
        assert "(<https://example.com/a>)" in sent[0][2]
        assert _posts(fake, "c7") == [("send", "c7", "in the turn")]
    finally:
        await ch.stop()


@pytest.mark.parametrize("owner, plain", [("", False), ("42", True)])
async def test_send_without_owner_drops_as_before(fake, owner, plain):
    if plain:
        adapter = FakeChatAdapter()
        from localharness.dispatch.channel import DispatchChannel

        ch = DispatchChannel(EventBus(), {"adapter": adapter, "allow": ["42"], "owner": owner})
        await ch.start()
        posted = lambda: adapter.sent  # noqa: E731
        event = "fakechat_send_no_target"
    else:
        ch = await _channel(fake, owner=owner)
        posted = lambda: fake.log  # noqa: E731
        event = "discord_send_no_target"
    try:
        await ch.turn_started("message")
        ch.turn_ended()
        before = list(posted())
        with capture_logs() as logs:
            await ch.send_message("late")
        assert posted() == before
        assert [e["event"] for e in logs] == [event]
        assert not fake.owner_lookups
    finally:
        await ch.stop()


async def test_send_before_any_turn_is_dropped_in_an_ordinary_session(fake):
    ch = await _channel(fake)
    try:
        with capture_logs() as logs:
            await ch.send_message("at start")
        assert _posts(fake, "c10042") == [] and fake.owner_lookups == []
        assert [e["event"] for e in logs] == ["discord_send_no_target"]
    finally:
        await ch.stop()


async def test_background_session_sends_to_owner_before_any_turn(fake):
    ch = await _channel(fake)
    ch.background = True
    try:
        await ch.send_message("at start")
        assert _posts(fake, "c10042") == [("send", "c10042", "at start")]
    finally:
        await ch.stop()


async def test_scheduled_turn_sends_to_owner(fake):
    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        await ch.send_message("from the schedule")
        await fake.deliver(fake.message(42, 7, "a message read meanwhile"))
        await ch.read_input()
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        await ch.send_message("again")
        assert _posts(fake, "c10042") == [("send", "c10042", "from the schedule"), ("send", "c10042", "again")]
        assert _posts(fake, "c7") == []
    finally:
        await ch.stop()


async def test_artifact_after_turn_goes_to_owner(fake, tmp_path):
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    roots = {"image": artifact_root(tmp_path / "state", "image")}
    ref = write_artifact(roots["image"], "image", png, "image/png")
    event = Observation(agent_id="a", session_id="s", observation_type="tool_result",
                        tool_name="generate_image", output="ok", artifact=ref)
    ch = await _channel(fake, artifact_roots=roots)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        await ch.on_observation(event)
        assert [r for r in fake.log if r[0] == "file"] == [("file", "c10042", f"{ref.id}.png")]
        assert ch._owner_sent == 1
    finally:
        await ch.stop()
    fake.log.clear()
    ch = await _channel(fake, owner="", artifact_roots=roots)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        await ch.on_observation(event)
        assert [r for r in fake.log if r[0] in ("send", "file")] == []
    finally:
        await ch.stop()


async def test_target_dropped_when_turn_fails_or_is_cancelled(fake):
    from localharness.cli.repl import OrchestratorREPL

    ch = await _channel(fake)
    repl = OrchestratorREPL(orchestrator=types.SimpleNamespace(active_workflow=None), agent_loop=None,
                            channel=ch, bus=ch.bus)
    repl._agent = types.SimpleNamespace(stop_turn=lambda task: task.cancel())
    running = asyncio.Event()
    lines, reads = iter(["one", "two"]), []
    real_read = ch.read_input

    async def noop(*_a, **_k):
        return None

    async def read_input(prompt=""):
        if reads:
            await ch.send_notice(f"late {len(reads)}")
        reads.append(1)
        try:
            text = next(lines)
        except StopIteration:
            raise EOFError from None
        await fake.deliver(fake.message(42, 7, text))
        return await real_read(prompt)

    async def fails():
        await ch.send_error("boom")

    async def hangs():
        await ch.send_message("working")
        running.set()
        await asyncio.sleep(60)

    async def cancel():
        await running.wait()
        await repl._cancel_from_channel()

    async def dispatch(text):
        if text == "two":
            asyncio.ensure_future(cancel())
        return asyncio.ensure_future(fails() if text == "one" else hangs())

    ch.read_input = read_input
    repl._establish_workspace_trust = noop
    repl._dispatch_input = dispatch
    stop, ch.stop = ch.stop, noop
    try:
        await asyncio.wait_for(repl._run_classic(), 10)
        assert [r[2] for r in _posts(fake, "c7")] == ["❌ boom", "working", "Turn cancelled."]
        assert [r[2] for r in _posts(fake, "c10042")] == ["late 1", "late 2"]
    finally:
        await stop()


async def test_message_arriving_mid_turn_does_not_redirect(fake):
    ch = build_dispatch_discord(EventBus(), allow=["42"], channels=["7", "8"], ack="✅", owner="42")
    await ch.start()
    try:
        m1, m2 = fake.message(42, 7, "first"), fake.message(42, 8, "second")
        await fake.deliver(m1)
        assert await read_turn(ch) == "first"
        await fake.deliver(m2)
        assert await ch.read_input() == "second"
        await ch.send_message("still the first")
        assert _posts(fake, "c7") == [("send", "c7", "still the first")] and _posts(fake, "c8") == []
        assert ("react", f"m{m2.id}", "✅") not in fake.log
        ch.turn_ended()
        await ch.turn_started("message")
        assert ("react", f"m{m2.id}", "✅") in fake.log
        await ch.send_message("the second")
        assert _posts(fake, "c8") == [("send", "c8", "the second")]
    finally:
        await ch.stop()


async def test_images_stay_with_their_message(fake):
    ch = await _channel(fake, allow=("42",))
    try:
        await fake.deliver(fake.message(42, 7, "one", attachments=[_upload("a.png", png_bytes(40, 40))]))
        await read_turn(ch)
        assert [p["_lh"]["name"] for p in ch.take_images()] == ["a.png"]
        ch.turn_ended()
        await fake.deliver(fake.message(42, 7, "two", attachments=[_upload("b.png", png_bytes(41, 41))]))
        await ch.read_input()
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        assert ch.take_images() == []
        ch.turn_ended()
        await ch.turn_started("message")
        assert [p["_lh"]["name"] for p in ch.take_images()] == ["b.png"]
    finally:
        await ch.stop()


async def test_two_messages_during_a_scheduled_turn_are_answered_in_order(fake):
    ch = build_dispatch_discord(EventBus(), allow=["42"], channels=["7", "8"], ack="", owner="42")
    await ch.start()
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        await fake.deliver(fake.message(42, 7, "first"))
        await fake.deliver(fake.message(42, 8, "second"))
        assert await ch.read_input() == "first"
        await ch.send_message("scheduled")
        ch.turn_ended()
        await ch.turn_started("message")
        await ch.send_message("answer one")
        ch.turn_ended()
        assert await read_turn(ch) == "second"
        await ch.send_message("answer two")
        sends = [r for r in fake.log if r[0] == "send"]
        assert sends == [("send", "c10042", "scheduled"), ("send", "c7", "answer one"),
                         ("send", "c8", "answer two")]
    finally:
        await ch.stop()


async def test_first_contact_waits_for_a_message_turn_and_never_goes_to_the_owner(fake):
    ch = await _channel(fake)
    calls = []
    try:
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        await ch.notice_on_first_contact("T", lambda: calls.append(1))
        await fake.deliver(fake.message(42, 7, "hello"))
        await ch.read_input()
        assert [r for r in fake.log if r[0] == "send"] == [] and calls == []
        ch.turn_ended()
        await ch.turn_started("message")
        assert [r for r in fake.log if r[0] == "send"] == [("send", "c7", "T")] and calls == [1]
        assert fake.owner_lookups == []
    finally:
        await ch.stop()


@asynccontextmanager
async def _parked_session(fake, tmp_path, *, owner="42"):
    """A real loop over a real channel on the fake gateway, whose follow-up turn waits for `release`."""
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=("7", "8"), ack="", owner=owner)
    gate = _gate(tmp_path)
    gate.bus = ch.bus
    repl = _repl(ch, gate, bus=ch.bus)
    turn = types.SimpleNamespace(texts=[], nudges=[], begun=asyncio.Event(), release=asyncio.Event())

    async def run_turn(task, on_token=None, **kw):
        turn.texts.append(task)
        turn.begun.set()
        await turn.release.wait()
        await ch.send_message("followed up")
        return "done"

    repl._agent = types.SimpleNamespace(
        _config=types.SimpleNamespace(name="a"), current_session_id="s", run_turn=run_turn,
        push_user_nudge=turn.nudges.append)
    repl._subscribe_pending()
    await ch.start()
    try:
        yield ch, repl, gate, turn
    finally:
        turn.release.set()
        repl._unsubscribe_pending()
        await ch.stop()


async def _tap(fake, notice, emoji):
    await fake.react(notice.message.id, 42, emoji)
    await asyncio.wait({notice.task}, timeout=2.0)


async def test_parked_turn_answers_its_question(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        await fake.deliver(fake.message(42, 7, "tidy the old notes"))
        await read_turn(ch)
        await _stage_one(gate)
        notice = ch._pending_notices[1]
        assert _posts(fake, "c7")[-1][2] == notice.body
        ch.turn_ended()
        await fake.react(notice.message.id, 42, "✅")
        await asyncio.wait_for(turn.begun.wait(), 2.0)
        assert _posts(fake, "c7")[-1][2].startswith("Pending #1 approved")
        await fake.deliver(fake.message(42, 8, "and another thing"))
        assert await ch.read_input() == "and another thing"
        turn.release.set()
        await asyncio.wait_for(repl._turn_task, 2.0)
        await asyncio.sleep(0)
        assert ("send", "c7", "followed up") in fake.log
        assert _posts(fake, "c8") == [] and _posts(fake, "c10042") == []
        await asyncio.wait({notice.task}, timeout=2.0)
        assert notice.task.done() and notice.task.exception() is None
        assert any(op == "edit" and target == f"m{notice.message.id}" and payload.endswith(PENDING_RESOLVED_LINES["approve"].format(id=1))
                   for op, target, payload in fake.log)
        assert repl._bracket is None and ch._parked is None


async def test_late_parked_end_does_not_close_the_next_bracket(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        parked = await repl._open_bracket("parked")
        await fake.deliver(fake.message(42, 7, "m1"))
        await ch.read_input()
        message = await repl._open_bracket("message")
        repl._close_bracket(parked)
        assert repl._bracket is message and ch._current_msg.text == "m1"
        await ch.send_message("still answering")
        assert _posts(fake, "c7") == [("send", "c7", "still answering")]
        repl._close_bracket(message)
        assert repl._bracket is None and ch._current_msg is None


async def test_parked_deny_on_idle_closes_at_once(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        await fake.deliver(fake.message(42, 7, "tidy the old notes"))
        await read_turn(ch)
        await _stage_one(gate)
        notice = ch._pending_notices[1]
        ch.turn_ended()
        await _tap(fake, notice, "❌")
        assert _posts(fake, "c7")[-1][2].startswith("Pending #1 denied")
        assert repl._turn_task is None and turn.texts == []
        assert any(op == "edit" and target == f"m{notice.message.id}"
                   and payload.endswith(PENDING_RESOLVED_LINES["deny"].format(id=1))
                   for op, target, payload in fake.log)
        assert repl._bracket is None and ch._parked is None


async def test_answer_while_a_turn_runs_opens_no_bracket(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        await fake.deliver(fake.message(42, 7, "tidy the old notes"))
        await ch.read_input()
        message = await repl._open_bracket("message")
        repl._turn_task = asyncio.ensure_future(asyncio.sleep(5))
        try:
            await _stage_one(gate)
            await _tap(fake, ch._pending_notices[1], "✅")
            assert len(turn.nudges) == 1 and "approved pending #1" in turn.nudges[0]
            assert repl._bracket is message and ch._current_msg.text == "tidy the old notes"
            assert _posts(fake, "c7")[-1][2].startswith("Pending #1 approved")
        finally:
            repl._turn_task.cancel()


async def test_answer_while_a_message_turn_is_starting_leaves_it_alone(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        await fake.deliver(fake.message(42, 7, "tidy the old notes"))
        await ch.read_input()
        message = await repl._open_bracket("message")
        await _stage_one(gate)
        await _tap(fake, ch._pending_notices[1], "✅")
        assert len(turn.nudges) == 1 and turn.texts == [] and repl._turn_task is None
        assert repl._bracket is message and ch._current_msg.text == "tidy the old notes"
        assert _posts(fake, "c7")[-1][2].startswith("Pending #1 approved")


async def test_a_message_waits_for_a_parked_answer_in_flight(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        parked = await repl._open_bracket("parked")
        await fake.deliver(fake.message(42, 7, "hello"))
        seen = []

        async def noop(*_a, **_k):
            return None

        async def dispatch(text):
            seen.append((text, repl._bracket is parked))
            raise EOFError

        repl._establish_workspace_trust, repl._dispatch_input, ch.stop = noop, dispatch, noop
        running = asyncio.ensure_future(repl._run_classic())
        await asyncio.sleep(0.2)
        assert seen == [] and repl._bracket is parked
        repl._close_bracket(parked)
        await asyncio.wait_for(running, 2.0)
        assert seen == [("hello", False)]


async def test_a_failed_turn_start_leaves_no_bracket_open(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        started = ch.turn_started

        async def failing(origin, due=None):
            raise RuntimeError("cannot start")

        ch.turn_started = failing
        with pytest.raises(RuntimeError):
            await repl._answer_pending("", approve=True)
        ch.turn_started = started
        assert repl._bracket is None
        await fake.deliver(fake.message(42, 7, "hello"))
        seen = []

        async def noop(*_a, **_k):
            return None

        async def dispatch(text):
            seen.append(text)
            raise EOFError

        repl._establish_workspace_trust, repl._dispatch_input, ch.stop = noop, dispatch, noop
        running = asyncio.ensure_future(repl._run_classic())
        try:
            await asyncio.wait_for(asyncio.shield(running), 1.0)
        finally:
            running.cancel()
        assert seen == ["hello"]


async def test_parked_notice_without_target_goes_to_owner(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        await fake.deliver(fake.message(42, 7, "tidy the old notes"))
        await read_turn(ch)
        ch.turn_ended()
        await _stage_one(gate)
        notice = ch._pending_notices[1]
        assert notice.conversation is fake.dm_channel(42)
        assert [r[1] for r in _posts(fake, "c10042")] == ["c10042"] and _posts(fake, "c7") == []
        assert [r[2] for r in fake.log if r[0] == "react" and r[1] == f"m{notice.message.id}"] == ["✅", "❌", "🔎"]
        await fake.react(notice.message.id, 42, "✅")
        await asyncio.wait_for(turn.begun.wait(), 2.0)
        assert _posts(fake, "c10042")[-1][2].startswith("Pending #1 approved")
        turn.release.set()
        await asyncio.wait_for(repl._turn_task, 2.0)
        assert _posts(fake, "c10042")[-1] == ("send", "c10042", "followed up")
        assert _posts(fake, "c7") == []


async def test_question_without_target_is_rejected(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        await fake.deliver(fake.message(42, 7, "hello"))
        await read_turn(ch)
        ch.turn_ended()
        before = list(fake.log)
        with capture_logs() as logs:
            decision = await ch.ask_permission(_request())
        assert decision.kind == "reject_once" and fake.log == before
        assert [e["event"] for e in logs] == ["discord_permission_no_target"]
        assert fake.owner_lookups == []


async def test_scheduled_question_is_not_posted(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        decision = await ch.ask_permission(_request())
        assert decision.kind == "reject_once"
        assert [r for r in fake.log if r[0] == "send"] == [] and fake.owner_lookups == []


async def test_parked_turn_asks_in_its_question_conversation(fake, tmp_path):
    async with _parked_session(fake, tmp_path) as (ch, repl, gate, turn):
        ch._kept = fake.channel(7)
        await ch.turn_started("parked")
        asking = asyncio.ensure_future(ch.ask_permission(_request()))
        for _ in range(200):
            if [r for r in fake.log if r[0] == "react"]:
                break
            await asyncio.sleep(0)
        assert len(_posts(fake, "c7")) == 1 and _posts(fake, "c10042") == []
        await fake.react(fake.last_sent.id, 42, "✅")
        assert (await asyncio.wait_for(asking, 2.0)).kind == PERMISSION_REACTIONS["✅"]


def _unprompted(fake):
    return [r for r in fake.log if r[1] == "c10042" and not (r[0] == "send" and r[2] == "")]


def _cut(n):
    return ("send", "c10042", f"cut at {n} characters; ask for the rest.")


def _artifact_event(tmp_path):
    roots = {"image": artifact_root(tmp_path / "state", "image")}
    ref = write_artifact(roots["image"], "image",
                         b"\x89PNG\r\n\x1a\n" + b"\x00" * 32, "image/png")
    return Observation(agent_id="a", session_id="s", observation_type="tool_result",
                       tool_name="generate_image", output="ok", artifact=ref), roots


async def test_unprompted_output_is_capped(fake, tmp_path):
    event, roots = _artifact_event(tmp_path)
    notice = types.SimpleNamespace(id=1, rendering="bash_exec: rm x", request=types.SimpleNamespace(card=None, tool_name="bash_exec"))
    ch = await _channel(fake, artifact_roots=roots)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        await ch.turn_started("schedule")
        with capture_logs() as logs:
            await ch.send_message("z" * 9000)
            assert _unprompted(fake) == [("send", "c10042", "z" * 2000)] * 4 + [_cut(8000)]
            await ch.send_message("more")
            await ch.send_pending_notice(notice, 1)
            await ch.on_observation(event)
            assert _unprompted(fake) == [("send", "c10042", "z" * 2000)] * 4 + [_cut(8000)]
            assert ch._pending_notices == {}
            ch.turn_ended()
            await ch.send_message("after the turn")
        assert [e["event"] for e in logs].count("discord_owner_cap_dropped") == 5
        assert len(_unprompted(fake)) == 5
        await ch.turn_started("schedule")
        await ch.send_message("fresh")
        assert _unprompted(fake)[-1] == ("send", "c10042", "fresh")
    finally:
        await ch.stop()

    fake.log.clear()
    ch = await _channel(fake, artifact_roots=roots)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        await ch.turn_started("schedule")
        await ch.on_observation(event)
        await ch.send_pending_notice(notice, 1)
        await ch.send_message("a" * 2500)
        body = ch._pending_notices[1].body
        assert len(_unprompted(fake)) == 4 and not [r for r in _unprompted(fake) if "cut at" in r[2]]
        await ch.send_message("x")
        assert _unprompted(fake)[4:] == [_cut(len(body) + 2500)]
    finally:
        await ch.stop()

    fake.log.clear()
    ch = await _channel(fake)
    ch.background = True
    try:
        for _ in range(5):
            await ch.send_message("x")
        assert _unprompted(fake) == [("send", "c10042", "x")] * 4 + [_cut(4)]
    finally:
        await ch.stop()


async def _never_ends(*_):
    await asyncio.sleep(60)


async def _refused(*_):
    raise RuntimeError("413 payload too large")


@pytest.mark.parametrize("send_file, why", [
    (None, "it is not there"), (_refused, "the upload of 40 B failed"), (_never_ends, "the upload of 40 B failed")])
async def test_an_undelivered_artifact_is_one_counted_line_to_the_owner(fake, tmp_path, monkeypatch, send_file, why):
    monkeypatch.setattr("localharness.dispatch.channel.ARTIFACT_DEADLINE_S", 1.0)
    event, roots = _artifact_event(tmp_path)
    ch = await _channel(fake, artifact_roots=roots if send_file else {})
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        if send_file:
            ch._adapter.send_file = send_file
        await asyncio.wait_for(ch.on_observation(event), 5)
        line = f"artifact {event.artifact.id} could not be delivered: {why}"
        assert _unprompted(fake) == [("send", "c10042", line)]
        assert (ch._owner_sent, ch._owner_chars) == (1, len(line))
    finally:
        await ch.stop()


async def test_a_hung_sentence_to_the_owner_is_warned_and_spends_nothing(fake, tmp_path, monkeypatch):
    monkeypatch.setattr("localharness.dispatch.channel.ARTIFACT_DEADLINE_S", 0.5)
    event, _ = _artifact_event(tmp_path)
    ch = await _channel(fake, artifact_roots={})
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        ch._adapter.send = _never_ends
        with capture_logs() as logs:
            await asyncio.wait_for(ch.on_observation(event), 5)
        assert "discord_artifact_undelivered" in [e["event"] for e in logs]
        assert (ch._owner_sent, ch._owner_chars) == (0, 0)
    finally:
        await ch.stop()


async def test_a_failed_upload_to_the_owner_logs_the_upload_only(fake, tmp_path):
    event, roots = _artifact_event(tmp_path)
    ch = await _channel(fake, artifact_roots=roots)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        ch._adapter.send_file = _refused
        with capture_logs() as logs:
            await ch.on_observation(event)
        assert [e["event"] for e in logs] == ["discord_send_file_failed"]
        assert ch._owner_sent == 1  # the sentence; the failed upload is refunded
    finally:
        await ch.stop()


async def test_a_slow_owner_lookup_and_a_slow_upload_share_one_deadline(fake, tmp_path, monkeypatch):
    monkeypatch.setattr("localharness.dispatch.channel.ARTIFACT_DEADLINE_S", 1.2)
    event, roots = _artifact_event(tmp_path)
    ch = await _channel(fake, artifact_roots=roots)
    lookup = ch._adapter.owner_conversation

    async def slow_lookup(owner):
        await asyncio.sleep(0.6)
        return await lookup(owner)

    ch._adapter.owner_conversation, ch._adapter.send_file = slow_lookup, _never_ends
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        await asyncio.wait_for(ch.on_observation(event), 1.7)
        assert [r[2] for r in _unprompted(fake)] == [
            f"artifact {event.artifact.id} could not be delivered: the upload of 40 B failed"]
    finally:
        await ch.stop()


async def test_an_artifact_over_the_cap_is_the_cut_line_and_then_nothing(fake, tmp_path):
    event, roots = _artifact_event(tmp_path)
    ch = await _channel(fake, artifact_roots=roots)
    ch.background = True
    try:
        for _ in range(4):
            await ch.send_message("x")
        with capture_logs() as logs:
            await ch.on_observation(event)
            assert _unprompted(fake) == [("send", "c10042", "x")] * 4 + [_cut(4)]
            await ch.on_observation(event)
        assert len(_unprompted(fake)) == 5 and fake.files == []
        assert [e["event"] for e in logs] == ["discord_owner_cap_dropped"] * 2
    finally:
        await ch.stop()


async def test_concurrent_unprompted_sends_stay_under_the_cap(fake):
    ch = await _channel(fake)
    ch.background = True
    send = ch._adapter.send

    async def slow(conversation, text):
        await asyncio.sleep(0.01)
        return await send(conversation, text)

    ch._adapter.send = slow
    try:
        await asyncio.gather(*(ch.send_message("x") for _ in range(8)))
        assert _unprompted(fake) == [("send", "c10042", "x")] * 4 + [_cut(4)]
    finally:
        await ch.stop()


async def test_message_turn_replies_are_not_capped(fake):
    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        await ch.send_message("z" * 9000)
        assert len(_posts(fake, "c7")) == 5 and not [r for r in fake.log if "cut at" in r[2]]
        ch.turn_ended()
        ch._kept = fake.dm_channel(42)
        await ch.turn_started("parked")
        await ch.send_message("z" * 9000)
        assert len(_posts(fake, "c10042")) == 5 and not [r for r in fake.log if "cut at" in r[2]]
    finally:
        await ch.stop()


_UNREACHABLE = ("discord: cannot message the owner. Share a server with the bot and allow direct messages "
                "from its members.")


def _warnings(logs):
    return [e for e in logs if e["log_level"] == "warning" and e["event"] == _UNREACHABLE]


async def test_refused_direct_message_warns_once(fake):
    ch = await _channel(fake)
    notice = types.SimpleNamespace(id=1, rendering="bash_exec: rm x", request=types.SimpleNamespace(card=None, tool_name="bash_exec"))
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        fake.refuse_dms = True
        await ch.turn_started("schedule")
        with capture_logs() as logs:
            await ch.send_message("one")
            await ch.send_message("z" * 5000)
            await ch.send_pending_notice(notice, 1)
            assert _posts(fake, "c10042") == [] and ch._pending_notices == {}
            assert len(_warnings(logs)) == 1
            fake.refuse_dms = False
            await ch.send_message("three")
        assert _posts(fake, "c10042") == [("send", "c10042", "three")] and len(_warnings(logs)) == 1
        for _ in range(3):
            await ch.send_message("x")
        await ch.send_message("y")
        assert _unprompted(fake)[4:] == [_cut(len("three") + 3)]
    finally:
        await ch.stop()


async def test_a_different_failure_is_logged_with_its_own_cause(fake):
    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        fake.refuse_dms = True
        await ch.turn_started("schedule")
        send = ch._adapter.send

        async def too_large(conversation, text):
            raise ValueError("upload too large")

        with capture_logs() as logs:
            await ch.send_message("one")
            await ch.send_message("two")
            ch._adapter.send = too_large
            await ch.send_message("three")
            await ch.send_message("four")
        causes = [e["error"] for e in _warnings(logs)]
        assert len(causes) == 2 and "RuntimeError" in causes[0] and "upload too large" in causes[1]
    finally:
        ch._adapter.send = send
        await ch.stop()


async def test_owner_lookup_failure_warns_once_and_retries(fake, monkeypatch):
    import localharness.dispatch.channel as channel

    monkeypatch.setattr(channel, "OWNER_LOOKUP_BACKOFF_S", 0)
    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        fake.fail_owner_lookup = True
        with capture_logs() as logs:
            await ch.send_message("one")
            await ch.send_message("two")
        assert _posts(fake, "c10042") == [] and len(_warnings(logs)) == 1 and fake.owner_lookups == []
        fake.fail_owner_lookup = False
        await ch.send_message("three")
        assert _posts(fake, "c10042") == [("send", "c10042", "three")] and fake.owner_lookups == [42]
    finally:
        await ch.stop()


async def test_owner_lookup_is_bounded(fake, monkeypatch):
    import localharness.dispatch.channel as channel

    monkeypatch.setattr(channel, "OWNER_LOOKUP_TIMEOUT_S", 0.05)
    ch = await _channel(fake)

    async def never(owner_id):
        await asyncio.Event().wait()

    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        ch._adapter.owner_conversation = never
        with capture_logs() as logs:
            await asyncio.wait_for(ch.send_message("late"), 1.0)
        assert _posts(fake, "c10042") == [] and len(_warnings(logs)) == 1
    finally:
        await ch.stop()


async def test_a_failed_owner_lookup_is_not_repeated_on_every_send(fake, monkeypatch):
    import localharness.dispatch.channel as channel

    monkeypatch.setattr(channel, "OWNER_LOOKUP_TIMEOUT_S", 0.05)
    clock = [100.0]
    monkeypatch.setattr(channel, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    ch = await _channel(fake)
    calls = []

    async def never(owner_id):
        calls.append(owner_id)
        await asyncio.Event().wait()

    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        ch._adapter.owner_conversation = never
        for _ in range(3):
            await ch.send_message("late")
        assert calls == ["42"]
        clock[0] += channel.OWNER_LOOKUP_BACKOFF_S
        await ch.send_message("late")
        assert calls == ["42", "42"]
    finally:
        await ch.stop()


async def test_denial_line_is_sanitized(fake):
    from localharness.agent.gate import DENIED_OBSERVATION_PREFIX

    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        event = Observation(agent_id="a", session_id="s", observation_type="tool_result", tool_name="bash\x1b[2J",
                            error=DENIED_OBSERVATION_PREFIX + "rm -rf /tmp/x\x1b[2J‮")
        await ch.on_observation(event)
        (line,) = _posts(fake, "c7")
        assert "rm -rf /tmp/x" in line[2] and "bash" in line[2]
        assert "\x1b" not in line[2] and "‮" not in line[2]
    finally:
        await ch.stop()


def _completed(parent_id=None, **kw):
    from localharness.core.events import TaskComplete

    return TaskComplete(agent_id="default", session_id="s", parent_id=parent_id, **{
        "success": True, "summary": "the reply", "duration_seconds": 1.0, "iterations": 1, **kw})


async def test_a_scheduled_reply_that_passes_review_spends_one_of_the_owners_four_messages(fake):
    ch = await _channel(fake)
    ch.background = True
    try:
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        await ch.on_task_complete(_completed(verdict="pass", notes=2))
        assert _unprompted(fake) == [("send", "c10042", "the reply")]
        for _ in range(3):
            await ch.send_message("more")
        assert _unprompted(fake) == [("send", "c10042", "the reply")] + [("send", "c10042", "more")] * 3
        ch.turn_ended()
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        await ch.on_task_complete(_completed(verdict="blocked", blockers=1, finding="x"))
        assert [r[2] for r in _unprompted(fake)[-2:]] == ["the reply", "◆ reply · unproven: x · say fix, or /task show reply"]
    finally:
        await ch.stop()


async def _settle():
    for _ in range(3):
        await asyncio.sleep(0)


async def test_typing_starts_after_the_ack_on_an_answered_turn_and_ends_with_the_turn(fake):
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=["7"], ack="✅", owner="42")
    await ch.start()
    try:
        await fake.deliver(fake.message(42, 7, "hello"))
        await read_turn(ch)
        await _settle()
        assert [r[0] for r in fake.log if r[0] in ("react", "send")] == ["react"]
        assert fake.typing_log == [("c7", "start")]
        ch.turn_ended()
        await _settle()
        assert fake.typing_log == [("c7", "start"), ("c7", "stop")]
        ch.turn_ended()
    finally:
        await ch.stop()


async def test_typing_never_starts_on_a_scheduled_turn(fake):
    ch = await _channel(fake)
    try:
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        await _settle()
        assert fake.typing_log == [] and ch._typing is None
    finally:
        await ch.stop()


async def test_stop_ends_typing_and_a_failed_typing_call_is_swallowed(fake):
    ch = await _channel(fake)
    await _answered_turn(fake, ch)
    await _settle()
    assert fake.typing_log == [("c7", "start")]
    await ch.stop()
    await _settle()
    assert fake.typing_log[-1] == ("c7", "stop") and ch._typing is None

    ch = await _channel(fake)
    ch._adapter.typing = lambda conversation: (_ for _ in ()).throw(RuntimeError("403"))
    try:
        await _answered_turn(fake, ch)
        await _settle()
        assert ch._typing.done() and ch._typing.exception() is None
        ch.turn_ended()
    finally:
        await ch.stop()


async def test_typing_is_off_while_a_permission_card_waits_and_back_after(fake):
    from tests.unit.test_channel_permission_asks import _request

    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        await _settle()
        task = asyncio.ensure_future(ch.ask_permission(_request()))
        await _settle()
        assert fake.typing_log == [("c7", "start"), ("c7", "stop")] and ch._typing is None
        card = ch._reaction_waiters
        card[next(iter(card))].put_nowait("✅")
        assert (await asyncio.wait_for(task, 5.0)).kind == "allow_once"
        await _settle()
        assert fake.typing_log[-1] == ("c7", "start") and ch._typing is not None
        ch.turn_ended()
        await _settle()
        assert fake.typing_log[-1] == ("c7", "stop")
    finally:
        await ch.stop()


async def test_a_card_that_ends_after_the_turn_does_not_bring_typing_back(fake):
    from tests.unit.test_channel_permission_asks import _request

    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        await _settle()
        task = asyncio.ensure_future(ch.ask_permission(_request()))
        await _settle()
        ch.turn_ended()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await _settle()
        assert ch._typing is None and fake.typing_log == [("c7", "start"), ("c7", "stop")]
    finally:
        await ch.stop()


async def test_an_adapter_without_typing_starts_nothing():
    from localharness.dispatch.channel import DispatchChannel

    adapter = FakeChatAdapter()
    ch = DispatchChannel(EventBus(), {"adapter": adapter, "allow": ["42"], "owner": "42"})
    await ch.start()
    try:
        await adapter.on_message(InboundMessage(
            author_id="42", conversation_id="7", text="hi", is_bot=False, handle="h", conversation="c7"))
        await ch.read_input()
        await ch.turn_started("message")
        assert ch._typing is None and ch.prompt_note == ""
        ch.turn_ended()
    finally:
        await ch.stop()


def test_the_discord_adapter_carries_its_rendering_note_and_the_channel_hands_it_on(fake):
    from localharness.dispatch.adapters.discord import DiscordAdapter

    note = DiscordAdapter.render_note
    assert "Discord" in note and "2000 characters" in note and "Do not use tables" in note
    ch = build_dispatch_discord(EventBus(), allow=("42",), channels=["7"], ack="")
    assert ch.prompt_note == note


async def test_typing_stops_when_the_roots_reply_is_sent_and_a_childs_completion_leaves_it(fake):
    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        await _settle()
        await ch.on_task_complete(_completed("parent-sess", verdict="pass"))
        await _settle()
        assert fake.typing_log == [("c7", "start")] and ch._typing is not None
        await ch.on_task_complete(_completed(verdict="pass"))
        await _settle()
        assert fake.typing_log == [("c7", "start"), ("c7", "stop")] and ch._typing is None
        assert _posts(fake, "c7")[-1][2] == "the reply"
        ch.turn_ended()
    finally:
        await ch.stop()


async def test_a_pending_ask_that_unwinds_after_stop_starts_no_typing(fake):
    from tests.unit.test_channel_permission_asks import _request

    ch = await _channel(fake)
    await _answered_turn(fake, ch)
    await _settle()
    task = asyncio.ensure_future(ch.ask_permission(_request()))
    await _settle()
    await ch.stop()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await _settle()
    assert ch._typing is None and fake.typing_log == [("c7", "start"), ("c7", "stop")]


async def test_a_childs_failure_in_a_scheduled_turn_spends_none_of_the_owners_messages(fake):
    from localharness.core.events import TurnFailed

    ch = await _channel(fake)
    ch.background = True
    try:
        await ch.turn_started("schedule", due=datetime.now(timezone.utc))
        await ch.on_turn_failed(TurnFailed(agent_id="web-researcher", session_id="s", parent_id="p",
                                           reason="budget_exceeded", detail="", iterations=2, duration_seconds=1.0))
        assert _unprompted(fake) == [] and ch._owner_sent == 0
        for _ in range(4):
            await ch.send_message("x")
        assert _unprompted(fake) == [("send", "c10042", "x")] * 4
    finally:
        await ch.stop()


async def test_the_down_line_reaches_the_owners_conversation_only(fake):
    from localharness.cli.schedule import DOWN_LINE

    ch = await _channel(fake)
    ch.background = True
    try:
        await ch.send_to_owner(DOWN_LINE)
        assert [r for r in fake.log if r[0] == "send"] == [("send", "c10042", DOWN_LINE)]
    finally:
        await ch.stop()


async def test_the_down_line_is_not_sent_when_no_owner_is_resolved(fake):
    from localharness.cli.schedule import DOWN_LINE

    ch = await _channel(fake, owner="")
    ch.background = True
    try:
        await ch.send_to_owner(DOWN_LINE)
        assert [r for r in fake.log if r[0] == "send"] == []
    finally:
        await ch.stop()


async def test_a_full_owner_budget_drops_the_down_line_after_one_cut_line(fake):
    from localharness.cli.schedule import DOWN_LINE
    from localharness.dispatch.channel import OWNER_CUT_LINE, OWNER_MESSAGES

    ch = await _channel(fake)
    ch.background = True
    ch._owner_sent = OWNER_MESSAGES
    try:
        await ch.send_to_owner(DOWN_LINE)
        sent = [r[2] for r in fake.log if r[0] == "send"]
        assert sent == [OWNER_CUT_LINE.format(n=0)] and DOWN_LINE not in sent
    finally:
        await ch.stop()


def _chunk_before(text, limit):
    chunks = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return chunks


def _code(n, width=60):
    return "\n".join(f"{i:04d} " + "c" * (width - 5) for i in range(n))


def _sound(pieces, text, limit=2000, kept="`\n"):
    assert pieces and all(0 < len(p) <= limit for p in pieces)
    strip = str.maketrans("", "", kept)
    assert "".join(pieces).translate(strip) == text.translate(strip)


@pytest.mark.parametrize("info, opening", [("python", "```python"), ("c++", "```c++"), ("py!", "```"), ("", "```"), ("py thon", "```py")])
def test_a_cut_inside_a_fence_closes_it_and_opens_it_again_with_its_language(info, opening):
    text = f"intro\n```{info}\n{_code(80)}\n```\nafter"
    pieces = _chunk(text, 2000)
    assert len(pieces) == 3 and all(len(p) <= 2000 for p in pieces)
    assert pieces[0].endswith("\n```") and pieces[1].startswith(opening + "\n") and pieces[-1].endswith("\n```\nafter")
    opened = f"intro\n```{info}\n"
    assert pieces[0].startswith(opened)
    inner = [pieces[0][len(opened):-4], pieces[1][len(opening) + 1:-4], pieces[2][len(opening) + 1:]]
    assert "".join(inner).replace("\n", "") == text[len(opened):].replace("\n", "")


def test_a_four_backtick_fence_over_four_pieces_reopens_with_four_backticks():
    text = "````\n" + _code(150) + "\n````"
    pieces = _chunk(text, 2000)
    assert len(pieces) == 5 and all(len(p) <= 2000 for p in pieces)
    assert all(p.endswith("\n````") for p in pieces[:-1]) and all(p.startswith("````\n") for p in pieces[1:])
    assert "".join(p.removeprefix("````\n").removesuffix("\n````") for p in pieces).replace("\n", "") == _code(150).replace("\n", "")


@pytest.mark.parametrize("text", [
    "plain words " * 400,
    "line of prose\n" * 400,
    "a" * 4500,
    "~~~python\n" + _code(80) + "\n~~~",
    "```\nshort\n```\n" + "prose line\n" * 300 + "```sh\nls\n```",
])
def test_a_reply_with_no_cut_in_a_backtick_fence_is_cut_as_before(text):
    assert _chunk(text, 2000) == _chunk_before(text, 2000)


def test_blank_lines_inside_a_fence_survive_a_cut():
    text = "```\n" + "a" * 1994 + "\n\n\n" + "b" * 3000 + "\n```"
    pieces = _chunk(text, 2000)
    assert all(0 < len(p) <= 2000 for p in pieces)
    assert any("a\n\n\nb" in p for p in pieces)


def test_an_unclosed_fence_ends_where_the_reply_ends():
    text = "```py\n" + _code(80)
    pieces = _chunk(text, 2000)
    assert pieces[0].endswith("\n```") and pieces[1].startswith("```py\n")
    assert pieces[-1].startswith("```py\n") and pieces[-1].endswith(text[-60:]) and not pieces[-1].endswith("```")


def test_a_cut_before_an_opening_line_adds_nothing():
    text = "x" * 1100 + "\n```py\n" + "z" * 3000
    assert _chunk(text, 2000)[0] == "x" * 1100


def test_a_closing_line_across_the_window_edge_stays_whole_in_the_next_piece():
    text = "```\n" + "a" * 1985 + "\n`````" + " " * 20 + "\ntail " * 50
    pieces = _chunk(text, 2000)
    assert all(0 < len(p) <= 2000 for p in pieces)
    assert pieces[1].startswith("```\n`````" + " " * 20 + "\n")


def test_a_closing_line_at_the_window_edge_is_not_cut_off_alone():
    text = "```\n" + "a" * 1995 + "\n```"
    pieces = _chunk(text, 2000)
    assert all(0 < len(p) <= 2000 for p in pieces) and pieces[-1] != "```\n```"


def test_a_first_window_that_ends_inside_a_fence_opened_late_leaves_room_to_close():
    text = "p" * 89 + "\n```python\n" + ("b" * 99 + "\n") * 40 + "```"
    assert max(map(len, _chunk(text, 2000))) <= 2000


def test_a_fence_line_over_a_quarter_of_the_limit_is_cut_as_before():
    text = "a" * 100 + "\n" + "`" * 600 + "\n" + ("c" * 80 + "\n") * 60
    assert _chunk(text, 2000) == _chunk_before(text, 2000)


@pytest.mark.parametrize("text", [
    "```\n" + "x" * 3000,
    "```\n" * 750,
    "```" + " " * 3000 + "\nabc\n```" + " " * 3000,
    "```py\n" + "\n" * 2500 + "x = 1\n```",
    "```\n" + " \n" * 1200 + "y\n```",
])
def test_a_reply_made_to_stall_the_cut_still_ends(text):
    pieces = _chunk(text, 2000)
    _sound(pieces, text)
    assert len(pieces) <= len(text) // (2000 - 8) + 2


async def test_a_fenced_reply_to_the_owner_arrives_in_the_cut_pieces_one_message_each(fake):
    text = "```python\n" + _code(80) + "\n```"
    ch = await _channel(fake)
    try:
        await _answered_turn(fake, ch)
        ch.turn_ended()
        await ch.send_message(text)
        sent = [r[2] for r in _posts(fake, "c10042")]
        assert sent == _chunk(text, 2000) and len(sent) == 3
    finally:
        await ch.stop()


@pytest.mark.parametrize("text", ["```py\n" + "\n" * 2500 + "x = 1\n```", "```\n" + " \n" * 1200 + "y\n```"])
def test_no_piece_is_a_fence_holding_only_blank_lines(text):
    pieces = _chunk(text, 2000)
    assert all(0 < len(p) <= 2000 for p in pieces)
    for piece in pieces:
        lines = piece.split("\n")
        assert not (lines[0].startswith("```") and lines[-1] == "```" and not "".join(lines[1:-1]).strip())


def test_two_fences_with_a_cut_between_them_add_nothing():
    text = "```py\nfirst\n```\n" + "prose line here\n" * 140 + "```sh\nsecond\n```"
    pieces = _chunk(text, 2000)
    assert len(pieces) == 2 and pieces == _chunk_before(text, 2000)
    assert pieces[0].endswith("prose line here") and pieces[1].startswith("prose line here") and pieces[1].endswith("```")


def test_a_cut_before_the_fences_own_closing_line_takes_that_line_and_leaves_no_empty_fence():
    text = "```\n" + "a" * 32 + "\n```\nzz"
    assert _chunk(text, 40) == ["```\n" + "a" * 32 + "\n```", "zz"]


QUIET = "nothing"
LATE = "Scheduled for 2026-12-03 09:00, ran 2026-12-03 09:20 (UTC)."


async def _quiet_run(fake, *events, quiet=QUIET, late=None):
    """The posts to the owner and the run's outcome after `events` (a text or a TaskComplete) reach a quiet scheduled turn."""
    fake.log.clear()
    ch = await _channel(fake)
    try:
        await ch.turn_started("schedule", due=datetime.now(timezone.utc), quiet=quiet, late=late)
        for e in events:
            await ch.on_task_complete(_completed(summary=e) if isinstance(e, str) else e)
        return [r[2] for r in _unprompted(fake)], ch.turn_ended(), ch._owner_sent
    finally:
        await ch.stop()


@pytest.mark.parametrize("reply", [
    "nothing", "Nothing", " NOTHING \n", '"nothing"', "'nothing'", "`nothing`", "nothing.", "nothing!", "nothing…",
    '"Nothing."', "nothing…!"])
async def test_a_reply_that_is_the_quiet_word_sends_nothing_and_spends_none_of_the_four(fake, reply):
    assert await _quiet_run(fake, reply) == ([], True, 0)


@pytest.mark.parametrize("reply", [
    "nothing to report", "nothing\nelse", "nothing\n\nnothing", "nоthing", "no\u200bthing", "", "nothing.\nsee above"])
async def test_a_reply_that_is_not_only_the_quiet_word_is_sent(fake, reply):
    posts, stayed, _ = await _quiet_run(fake, reply)
    assert posts == ([reply] if reply else []) and stayed is False


async def test_a_child_completion_and_a_turn_without_quiet_are_unchanged(fake):
    posts, stayed, _ = await _quiet_run(fake, _completed(parent_id="p", summary=QUIET))
    assert posts == [] and stayed is False
    assert await _quiet_run(fake, QUIET, quiet=None) == ([QUIET], None, 1)


@pytest.mark.parametrize("kw", [
    dict(verdict="blocked", blockers=1, finding="x"), dict(ending="unread", verdict="pass"), dict(ending="fixed", verdict="pass"),
    dict(ending="asked", verdict="pass"), dict(verdict="unreviewed", finding="the panel did not answer"),
    dict(success=False), dict(stage="t1", step=1)])
async def test_a_matching_reply_is_sent_when_it_is_not_proven_a_failure_or_a_step(fake, kw):
    posts, stayed, _ = await _quiet_run(fake, _completed(summary=QUIET, **kw))
    assert QUIET in posts and stayed is False


@pytest.mark.parametrize("kw", [dict(), dict(verdict="pass"), dict(verdict="unreviewed", finding="review is off")])
async def test_a_matching_reply_that_review_did_not_object_to_stays_quiet(fake, kw):
    assert await _quiet_run(fake, _completed(summary=QUIET, **kw)) == ([], True, 0)


async def test_the_last_root_reply_decides_whether_the_run_stayed_quiet(fake):
    step = _completed(summary=QUIET, stage="t1", step=1)
    posts, stayed, _ = await _quiet_run(fake, QUIET, "found a new item")
    assert posts == ["found a new item"] and stayed is False
    assert (await _quiet_run(fake, "found a new item", QUIET))[1:] == (True, 1)
    assert (await _quiet_run(fake, step))[1] is False


async def test_a_quiet_turn_that_ends_with_no_reply_was_not_quiet(fake):
    assert await _quiet_run(fake) == ([], False, 0)


async def test_what_stays_loud_in_a_quiet_run(fake):
    from localharness.core.events import TurnFailed
    from localharness.dispatch.channel import SCHEDULED_PREFIX

    def failed(reason, detail=""):
        return TurnFailed(agent_id="a", session_id="s", reason=reason, detail=detail, iterations=2, duration_seconds=1.0)

    notice = types.SimpleNamespace(id=1, rendering="bash_exec: rm x", request=types.SimpleNamespace(card=None, tool_name="bash_exec"))
    due = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    loud = {
        "question": (lambda ch: ch.send_pending_notice(notice, 1), SCHEDULED_PREFIX.format(due="2026-12-03 09:00", zone=timezone.utc)),
        "refusal": (lambda ch: ch.send_permission_denied("bash_exec", "not shown", None), "bash_exec"),
        "error": (lambda ch: ch.send_error("the server broke"), "the server broke"),
        "stuck": (lambda ch: ch.on_turn_failed(failed("stuck_detected", "stuck wrap-up")), "stuck wrap-up"),
        "budget": (lambda ch: ch.on_turn_failed(failed("budget_exceeded", "partial answer")), "budget_exceeded"),
    }
    ch = await _channel(fake)
    try:
        for send, expected in loud.values():
            fake.log.clear()
            await ch.turn_started("schedule", due=due, quiet=QUIET)
            await send(ch)
            assert any(expected in r[2] for r in _unprompted(fake)), expected
            assert ch.turn_ended() is False
    finally:
        await ch.stop()


async def test_the_late_line_heads_the_first_reply_that_is_sent_and_a_quiet_run_sends_none(fake):
    assert await _quiet_run(fake, "found a new item", late=LATE) == ([f"{LATE}\n\nfound a new item"], False, 1)
    assert await _quiet_run(fake, QUIET, late=LATE) == ([], True, 0)
    posts, _, sent = await _quiet_run(fake, "first", "second", late=LATE)
    assert posts == [f"{LATE}\n\nfirst", "second"] and sent == 2


async def test_a_question_and_an_error_in_a_late_quiet_run_carry_no_late_line(fake):
    notice = types.SimpleNamespace(id=1, rendering="bash_exec: rm x", request=types.SimpleNamespace(card=None, tool_name="bash_exec"))
    ch = await _channel(fake)
    try:
        await ch.turn_started("schedule", due=datetime.now(timezone.utc), quiet=QUIET, late=LATE)
        await ch.send_pending_notice(notice, 1)
        await ch.send_error("the server broke")
        assert not any(LATE in r[2] for r in _unprompted(fake)) and len(_unprompted(fake)) == 2
    finally:
        await ch.stop()


@pytest.mark.parametrize("verdict", [None, "pass", "unreviewed", "blocked"])
@pytest.mark.parametrize("ending", [None, "fixed", "asked", "unread"])
@pytest.mark.parametrize("finding", ["", "review is off", "a text"])
def test_a_reply_is_proven_when_the_plain_notice_has_no_line_and_no_revision_or_question_happened(verdict, ending, finding):
    from localharness.channels.base import proven, reply_line

    event = _completed(verdict=verdict, ending=ending, finding=finding, blockers=1)
    silent = reply_line(event, rows=False) == (None, None)
    assert proven(event) == (silent and ending is None)
