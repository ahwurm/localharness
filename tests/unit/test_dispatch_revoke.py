"""An account taken out of the machine's Discord settings stops driving the session that is already running."""
from __future__ import annotations

import asyncio
import errno
import itertools
import os
import threading
import types
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from structlog.testing import capture_logs

from localharness.config.overlay import atomic_write_overlay
from localharness.core.bus import EventBus
from localharness.dispatch.config import DiscordSettings
from localharness.dispatch.plugin import DispatchPlugin
from localharness.plugins.api import PluginContext, PluginPaths
from localharness.tools.registry import ToolRegistry
from tests.dispatch_support import install_fake_discord, isolate_discord_env, read_turn
from tests.unit.test_channel_permission_asks import _request
from tests.unit.test_dispatch_background_notice import _pending
from tests.unit.test_dispatch_owner import _layers
from tests.unit.test_schedule_loop import DUE, TASK, Keeper, at_the_due_time, posts, session, settle, wait  # noqa: F401 — autouse fixture

_REPO = Path(__file__).resolve().parents[2]
_TICKS = itertools.count(10**18, 10**9)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


def _stamp(path) -> None:
    """A modification time no earlier save of any file shares, so no test depends on the clock's grain."""
    tick = next(_TICKS)
    os.utime(path, ns=(tick, tick))


def _save(machine, **discord) -> None:
    """`dispatch.discord` as `components set` writes it into the machine's overrides.yaml."""
    atomic_write_overlay(machine / "overrides.yaml", {"dispatch": {"discord": discord}})
    _stamp(machine / "overrides.yaml")


async def _turn(ch) -> str:
    """The next message the session takes as a turn; a message wrongly dropped fails the test instead of hanging it."""
    return await asyncio.wait_for(read_turn(ch), 1)


async def _channel(tmp_path, workspace=None, **discord):
    """The Discord channel `start --channel discord` builds from the machine's files, on the fake gateway, not yet started."""
    resolution = _layers(tmp_path, {"allow": ["42", "43"], **discord}, workspace)
    machine = tmp_path / "global"
    atomic_write_overlay(machine / "overrides.yaml", {"dispatch": {"enabled": True}})
    _stamp(machine / "overrides.yaml")
    plugin = DispatchPlugin()
    await plugin.start(PluginContext(
        bus=EventBus(), tools=ToolRegistry(), hooks=None, config=resolution.settings["dispatch"].config,
        agent_config=None, paths=PluginPaths(global_config_dir=machine, workspace=None, state_dir=tmp_path / "state"),
        llm=None))
    return plugin.make_channel("discord", EventBus()), machine


async def _session(tmp_path, workspace=None, **discord):
    channel, machine = await _channel(tmp_path, workspace, **discord)
    await channel.start()
    return channel, machine


async def test_an_account_removed_from_allow_is_not_heard_at_its_next_message(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        await fake.deliver(fake.message(43, 7, "while listed"))
        assert await _turn(ch) == "while listed"
        _save(machine, allow=["42"])
        await fake.deliver(fake.message(43, 7, "once removed"))
        await fake.deliver(fake.message(42, 7, "still listed"))
        assert await _turn(ch) == "still listed"
    finally:
        await ch.stop()


async def test_an_account_removed_from_config_yaml_by_hand_is_not_heard_at_its_next_message(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        config = yaml.safe_load((machine / "config.yaml").read_text(encoding="utf-8"))
        config["dispatch"]["discord"]["allow"] = ["42"]
        (machine / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        _stamp(machine / "config.yaml")
        await fake.deliver(fake.message(43, 7, "once removed"))
        await fake.deliver(fake.message(42, 7, "still listed"))
        assert await _turn(ch) == "still listed"
    finally:
        await ch.stop()


async def test_a_message_still_in_the_queue_when_its_account_is_removed_is_not_taken(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        await fake.deliver(fake.message(43, 7, "not yet taken"))
        _save(machine, allow=["42"])
        await fake.deliver(fake.message(42, 7, "next"))
        assert await _turn(ch) == "next"
    finally:
        await ch.stop()


async def test_a_removed_account_cannot_answer_a_question_by_reaction(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        await fake.deliver(fake.message(42, 7, "go"))
        await _turn(ch)
        ask = asyncio.ensure_future(ch.ask_permission(_request()))
        await settle()
        question = fake.last_sent.id
        _save(machine, allow=["42"])
        await fake.react(question, 43, "✅")
        await settle()
        assert not ask.done()
        await fake.react(question, 42, "❌")
        assert (await asyncio.wait_for(ask, 1)).kind == "reject_once"
    finally:
        await ch.stop()


async def test_a_parked_call_notice_sent_to_a_removed_owner_cannot_be_answered_there(fake, tmp_path):
    ch, machine = await _session(tmp_path, owner="43")
    ch.background = True
    answers = []

    async def resolver(action, pending_id):
        answers.append((action, pending_id))

    ch._pending_resolver = resolver
    try:
        await ch.send_pending_notice(_pending(1), 1)
        notice = fake.last_sent.id
        _save(machine, allow=["42"], owner="42")
        await fake.react(notice, 43, "✅")
        await settle()
        assert answers == []
    finally:
        await ch.stop()


async def test_a_removed_owner_is_sent_nothing_more(fake, tmp_path):
    ch, machine = await _session(tmp_path, owner="43")
    ch.background = True
    try:
        await ch.send_to_owner("first")
        assert ("send", "c10043", "first") in fake.log
        _save(machine, allow=["42"], owner="42")
        await ch.send_to_owner("second")
        assert ("send", "c10042", "second") in fake.log
        assert ("send", "c10043", "second") not in fake.log
    finally:
        await ch.stop()


async def test_an_owner_changed_to_another_allowed_account_is_the_one_sent_the_next_line(fake, tmp_path):
    ch, machine = await _session(tmp_path, owner="43")
    ch.background = True
    try:
        _save(machine, owner="42")
        await ch.send_to_owner("moved")
        assert ("send", "c10042", "moved") in fake.log
        assert ("send", "c10043", "moved") not in fake.log
    finally:
        await ch.stop()


async def test_a_channel_dropped_from_channels_is_no_longer_listened_in(fake, tmp_path):
    ch, machine = await _session(tmp_path, channels=["7", "8"])
    try:
        _save(machine, channels=["7"])
        await fake.deliver(fake.message(42, 8, "dropped channel"))
        await fake.deliver(fake.message(42, 7, "kept channel"))
        assert await _turn(ch) == "kept channel"
    finally:
        await ch.stop()


async def test_nothing_added_to_the_settings_is_heard_before_the_next_start(fake, tmp_path):
    ch, machine = await _session(tmp_path, channels=["7"])
    ch.background = True
    try:
        _save(machine, allow=["42", "43", "44"], owner="44", channels=["7", "9"])
        await fake.deliver(fake.message(44, 7, "added account"))
        await fake.deliver(fake.message(42, 9, "added channel"))
        await fake.deliver(fake.message(43, 7, "listed"))
        assert await _turn(ch) == "listed"
        await ch.send_to_owner("to nobody")
        assert not any(row[2] == "to nobody" for row in fake.log)
    finally:
        await ch.stop()


async def test_settings_that_cannot_be_read_admit_nobody_and_say_so_once(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        (machine / "overrides.yaml").write_text("dispatch: [unclosed\n", encoding="utf-8")
        _stamp(machine / "overrides.yaml")
        with capture_logs() as logs:
            for text in ("one", "two", "three"):
                await fake.deliver(fake.message(42, 7, text))
        said = [entry for entry in logs if "dispatch.discord settings" in entry["event"]]
        assert [entry["log_level"] for entry in said] == ["warning"]
        assert "answers nobody" in said[0]["event"] and "localharness doctor" in said[0]["event"]
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ch.read_input(), 0.05)
        _save(machine, allow=["42"])
        await fake.deliver(fake.message(42, 7, "readable again"))
        assert await _turn(ch) == "readable again"
    finally:
        await ch.stop()


async def test_settings_that_do_not_validate_admit_nobody(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        _save(machine, allow=["42"], owner="43")
        await fake.deliver(fake.message(42, 7, "owner is not allowed"))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ch.read_input(), 0.05)
    finally:
        await ch.stop()


async def test_the_settings_are_read_again_only_when_a_file_changed(fake, tmp_path, monkeypatch):
    ch, machine = await _session(tmp_path)
    parses = []
    real = yaml.safe_load
    monkeypatch.setattr(yaml, "safe_load", lambda *args, **kwargs: parses.append(1) or real(*args, **kwargs))
    try:
        await fake.deliver(fake.message(42, 7, "first"))
        read = len(parses)
        for text in ("a", "b", "c"):
            await fake.deliver(fake.message(42, 7, text))
        assert len(parses) == read
        _save(machine, allow=["42"])
        await fake.deliver(fake.message(42, 7, "after the save"))
        assert len(parses) > read
    finally:
        await ch.stop()


async def test_a_project_file_never_widens_what_a_running_session_admits(fake, tmp_path):
    project = tmp_path / "proj" / ".localharness" / "config.yaml"
    ch, _ = await _session(tmp_path, workspace={"allow": ["42", "43", "99"], "channels": ["9"]})
    try:
        project.write_text(yaml.safe_dump({"dispatch": {"discord": {"allow": ["99"]}}}), encoding="utf-8")
        _stamp(project)
        await fake.deliver(fake.message(99, 7, "the project's account"))
        await fake.deliver(fake.message(42, 7, "the machine's account"))
        assert await _turn(ch) == "the machine's account"
    finally:
        await ch.stop()


async def test_a_turn_already_running_still_answers_the_account_removed_during_it(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        await fake.deliver(fake.message(43, 7, "a long job"))
        await _turn(ch)
        _save(machine, allow=["42"])
        await ch.send_message("done")
        assert ("send", "c7", "done") in fake.log
    finally:
        await ch.stop()


@asynccontextmanager
async def _loop(fake, tmp_path, window):
    """The real session loop on the Discord channel, held inside `window` (a scheduled run, or a turn a reaction started) until `release()`."""
    ch, machine = await _channel(tmp_path)
    outside = asyncio.Event()
    async with session(fake, Keeper([DUE]) if window == "run" else None, held=[TASK], channel=ch) as s:
        s.modes = []
        s.repl._gate = types.SimpleNamespace(mode="guarded", pending={}, set_mode=lambda name, **_: s.modes.append(name))
        s.start()
        if window == "outside":
            s.repl._turn_task = asyncio.ensure_future(outside.wait())
        while not s.reads:
            await asyncio.sleep(0)
        release = outside.set
        if window == "run":
            await wait(s.begun[TASK].wait())
            release = s.release[TASK].set
        try:
            yield s, machine, release
        finally:
            release()


@pytest.mark.parametrize("window", ["run", "outside"], ids=["a scheduled run", "a turn a reaction started"])
@pytest.mark.parametrize("line", ["do the thing", "/pending", "mode unattended"], ids=["message", "slash command", "mode line"])
async def test_a_line_held_for_an_account_removed_meanwhile_does_nothing_and_the_next_listed_line_runs(
        fake, tmp_path, window, line):
    async with _loop(fake, tmp_path, window) as (s, machine, release):
        await fake.deliver(fake.message(43, 7, line))
        await settle()
        _save(machine, allow=["42"])
        release()
        next_line = fake.message(42, 7, "next")
        await fake.deliver(next_line)
        await wait(s.done["next"].wait())
        assert s.dispatched == ["next"] and s.modes == []
        assert [r for r in fake.log if r[0] == "react"] == [("react", f"m{next_line.id}", "✅")]
        assert posts(fake, "c7") == ["answered next"]
        await s.say("bye")
        await wait(s.task)


async def test_an_account_taken_out_and_put_back_is_heard_again_without_a_restart(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        _save(machine, allow=["42"])
        await fake.deliver(fake.message(43, 7, "taken out"))
        _save(machine, allow=["42", "43"])
        await fake.deliver(fake.message(43, 7, "put back"))
        assert await _turn(ch) == "put back"
    finally:
        await ch.stop()


async def test_an_emptied_channels_keeps_the_channels_the_session_started_with(fake, tmp_path):
    ch, machine = await _session(tmp_path, channels=["7"])
    try:
        _save(machine, channels=[])
        await fake.deliver(fake.message(42, 9, "any channel"))
        await fake.deliver(fake.message(42, 7, "the channel it started with"))
        assert await _turn(ch) == "the channel it started with"
    finally:
        await ch.stop()


async def test_a_first_channel_added_to_an_empty_channels_narrows_at_once(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        _save(machine, channels=["7"])
        await fake.deliver(fake.message(42, 8, "another channel"))
        await fake.deliver(fake.message(42, 7, "the listed channel"))
        assert await _turn(ch) == "the listed channel"
    finally:
        await ch.stop()


async def test_a_second_account_added_with_no_owner_set_leaves_the_start_owner_its_cards(fake, tmp_path):
    ch, machine = await _session(tmp_path, allow=["42"])
    ch.background = True
    try:
        _save(machine, allow=["42", "44"])
        await ch.send_pending_notice(_pending(1), 1)
        assert [r[1] for r in fake.log if r[0] == "send"] == ["c10042"]
    finally:
        await ch.stop()


async def test_an_owner_taken_out_of_allow_leaves_nobody_to_send_to(fake, tmp_path):
    ch, machine = await _session(tmp_path, owner="43")
    ch.background = True
    try:
        _save(machine, allow=["42", "44"])
        await ch.send_to_owner("a card")
        assert not any(row[2] == "a card" for row in fake.log)
    finally:
        await ch.stop()


async def test_an_owner_named_in_the_settings_who_was_not_allowed_at_start_leaves_the_start_owner_its_cards(fake, tmp_path):
    ch, machine = await _session(tmp_path, allow=["42"])
    ch.background = True
    try:
        _save(machine, allow=["42", "44"], owner="44")
        assert ch.can_notify()
        await ch.send_pending_notice(_pending(1), 1)
        assert [r[1] for r in fake.log if r[0] == "send"] == ["c10042"]
    finally:
        await ch.stop()


async def test_the_start_owner_taken_out_of_allow_is_sent_nothing_whoever_the_settings_name_as_owner(fake, tmp_path):
    ch, machine = await _session(tmp_path, allow=["42"])
    ch.background = True
    try:
        _save(machine, allow=["44"], owner="44")
        assert not ch.can_notify()
        await ch.send_to_owner("a card")
        assert not any(row[2] == "a card" for row in fake.log)
    finally:
        await ch.stop()


async def test_the_owner_is_read_once_for_one_send(fake, tmp_path):
    ch, _ = await _session(tmp_path, owner="42")
    ch.background = True
    answers = iter([({"42"}, set(), "42")])
    ch._live = lambda: next(answers, (set(), set(), ""))
    try:
        await ch.send_to_owner("one read")
        assert ("send", "c10042", "one read") in fake.log
    finally:
        await ch.stop()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
async def test_a_pipe_at_a_settings_file_does_not_block_and_admits_nobody(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    pipe = machine / "overrides.yaml"
    pipe.unlink()
    os.mkfifo(pipe)
    out: list = []
    worker = threading.Thread(target=lambda: out.append(ch._admits("42", "7")), daemon=True)
    worker.start()
    worker.join(5)
    blocked = worker.is_alive()
    if blocked:
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        worker.join(5)
    await ch.stop()
    assert not blocked, "a pipe blocked the read"
    assert out == [False]


async def test_a_settings_file_over_the_cap_admits_nobody(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        with (machine / "overrides.yaml").open("a", encoding="utf-8") as f:
            f.write("# " + "x" * (2 << 20) + "\n")
        _stamp(machine / "overrides.yaml")
        await fake.deliver(fake.message(42, 7, "too big"))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(ch.read_input(), 0.05)
    finally:
        await ch.stop()


async def test_a_settings_file_that_is_a_link_is_read_as_it_is_at_start(fake, tmp_path):
    ch, machine = await _session(tmp_path)
    try:
        elsewhere = tmp_path / "dotfiles-config.yaml"
        (machine / "config.yaml").replace(elsewhere)
        (machine / "config.yaml").symlink_to(elsewhere)
        await fake.deliver(fake.message(42, 7, "through a link"))
        assert await _turn(ch) == "through a link"
    finally:
        await ch.stop()


async def test_a_read_that_fails_at_the_moment_is_tried_again_at_the_next_message_and_said_once(fake, tmp_path, monkeypatch):
    ch, _ = await _session(tmp_path)
    real, faults = yaml.safe_load, iter([OSError(errno.EIO, "Input/output error")] * 2)

    def flaky(*args, **kwargs):
        if (fault := next(faults, None)) is not None:
            raise fault
        return real(*args, **kwargs)

    monkeypatch.setattr(yaml, "safe_load", flaky)
    try:
        with capture_logs() as logs:
            assert [ch._admits("42", "7") for _ in range(3)] == [False, False, True]
        assert len([e for e in logs if "dispatch.discord settings" in e["event"]]) == 1
    finally:
        await ch.stop()


async def test_two_sessions_with_settings_that_cannot_be_read_say_so_once_each(fake, tmp_path):
    first, one = await _channel(tmp_path / "one")
    second, two = await _channel(tmp_path / "two")
    for machine in (one, two):
        (machine / "overrides.yaml").write_text("dispatch: [unclosed\n", encoding="utf-8")
        _stamp(machine / "overrides.yaml")
    with capture_logs() as logs:
        for _ in range(3):
            assert not first._admits("42", "7") and not second._admits("42", "7")
    said = [e["event"] for e in logs if "dispatch.discord settings" in e["event"]]
    assert len(said) == 2 and str(one) in said[0] and str(two) in said[1]


def test_the_security_notes_and_the_docs_say_what_a_running_session_keeps():
    security = (_REPO / "SECURITY.md").read_text(encoding="utf-8")
    docs = " ".join((_REPO / "docs" / "plugins" / "dispatch.md").read_text(encoding="utf-8").split())
    assert "admits an account or channel only while the lists it started with and `config.yaml` and `overrides.yaml`" in security
    assert "**Named gap:** a turn already running finishes and answers its account" in security
    assert "`python_exec` is in the harness's own process) can put a removed id back" in security
    assert "admits an account or channel only while the lists it started with and the machine's `config.yaml`" in docs
    assert "An id you take out and put back before the next start is heard again at once" in docs
    assert "**A turn already running when its account is removed finishes**" in docs
    assert "`plugins disable dispatch` stops nothing that is running" in docs
    assert "`localharness start --channel discord --autostart off` stops the background session" in docs


def test_the_refusal_of_an_owner_who_is_not_allowed_says_how_to_take_the_owner_off():
    with pytest.raises(ValidationError) as refused:
        DiscordSettings(allow=["42"], owner="43")
    assert "first set dispatch.discord.owner to an account that stays on it, or clear it when none stays" in refused.value.errors()[0]["msg"]
