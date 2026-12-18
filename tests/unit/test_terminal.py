"""The lever table per channel, a finished notice keeping its mark, and which channels show a status row."""
from __future__ import annotations

from io import StringIO

import pytest

from localharness.channels.acp import AcpChannel
from localharness.channels.mobile.channel import MobileChannel
from localharness.core.bus import EventBus
from tests.unit.test_terminal_channel import make_terminal_channel

BOX = ("/task stop (after this unit)", "Ctrl+C (now)")
NOTICE = "◆ t1 done · /task show review"


def on_the_box(channel, flag=True):
    channel._box_app, channel._box_active = object() if flag else None, flag
    return channel


def test_the_box_names_the_task_stop_and_ctrl_c():
    channel = on_the_box(make_terminal_channel(StringIO()))
    assert channel.levers() == BOX and channel.has_status_row() is True


def test_the_classic_terminal_names_ctrl_c_for_both():
    channel = make_terminal_channel(StringIO())
    assert channel.levers() == ("Ctrl+C (now)", "Ctrl+C (now)") and channel.has_status_row() is False


def test_a_box_that_is_not_active_is_the_classic_path():
    channel = on_the_box(make_terminal_channel(StringIO()), flag=False)
    assert channel.levers() == ("Ctrl+C (now)", "Ctrl+C (now)") and channel.has_status_row() is False


def test_the_phone_says_stop_and_shows_a_status_row():
    channel = MobileChannel(bus=EventBus(), config={})
    assert channel.levers() == ("stop (now)", "stop (now)") and channel.has_status_row() is True


def test_acp_says_cancel_and_shows_no_status_row():
    channel = AcpChannel()
    assert channel.levers() == ("cancel (now)", "cancel (now)") and channel.has_status_row() is False


@pytest.mark.asyncio
async def test_send_notice_prints_the_mark_and_send_message_neutralises_it():
    out = StringIO()
    channel = make_terminal_channel(out, force_terminal=False)
    await channel.send_notice(NOTICE)
    assert out.getvalue().strip() == NOTICE
    out.seek(0), out.truncate()
    await channel.send_message(NOTICE)
    assert "◆" not in out.getvalue() and "t1 done · /task show review" in out.getvalue()


@pytest.mark.asyncio
async def test_send_notice_does_not_open_a_bracket_as_markup():
    out = StringIO()
    channel = make_terminal_channel(out, force_terminal=False)
    await channel.send_notice("◆ t1 [bold]x[/bold] · /task run")
    assert out.getvalue().strip() == "◆ t1 [bold]x[/bold] · /task run"


@pytest.mark.asyncio
async def test_panel_started_prints_off_the_box_and_stays_quiet_on_it():
    out = StringIO()
    channel = make_terminal_channel(out, force_terminal=False)
    await channel.panel_started("panel line")
    assert out.getvalue().strip() == "panel line"
    out.seek(0), out.truncate()
    await on_the_box(channel).panel_started("panel line")
    assert out.getvalue() == ""


def completed(**kw):
    from localharness.core.events import TaskComplete

    return TaskComplete(agent_id="orchestrator", session_id="s", success=True, summary="the answer",
                        duration_seconds=0.1, iterations=1, **kw)


def test_reply_line_of_a_blocked_root_reply_goes_before_it_with_its_first_item_and_the_count():
    from localharness.channels.base import reply_line

    finding = "the cache never invalidates — README.md:41 does not say that"
    assert reply_line(completed(verdict="blocked", finding=finding, blockers=3)) == \
        ("◆ reply · unproven: the cache never invalidates (+2 more) · say fix, or /task show reply", None)
    assert reply_line(completed(verdict="blocked", finding=finding, blockers=1)) == \
        ("◆ reply · unproven: the cache never invalidates · say fix, or /task show reply", None)
    cut, _ = reply_line(completed(verdict="blocked", finding="w" * 100, blockers=1))
    assert cut == f"◆ reply · unproven: {'w' * 60} · say fix, or /task show reply"


def test_reply_line_of_an_unread_reply_says_it_was_not_re_read_before_the_reply():
    from localharness.channels.base import reply_line

    assert reply_line(completed(verdict="blocked", ending="unread", finding="x — y", blockers=2)) == \
        ("◆ reply · unproven (not re-read): x (+1 more) · say fix, or /task show reply", None)
    line, after = reply_line(completed(verdict="blocked", ending="unread", finding="w" * 60 + " — z", blockers=10))
    assert after is None and "w" * 60 in line and len(line) > 80
    assert reply_line(completed(verdict="blocked", ending="unread", finding="x").model_copy(update={"parent_id": "r"})) == (None, None)


def test_an_unread_ending_is_unproven_even_when_its_finding_is_empty():
    from localharness.channels.base import reply_line

    assert reply_line(completed(verdict="unreviewed", ending="unread", finding="", blockers=1)) == \
        ("◆ reply · unproven (not re-read) · say fix, or /task show reply", None)
    assert reply_line(completed(verdict="blocked", finding=" — x", blockers=1)) == \
        ("◆ reply · unproven · say fix, or /task show reply", None)
    assert reply_line(completed(verdict="blocked", finding=" — x", blockers=3)) == \
        ("◆ reply · unproven (+2 more) · say fix, or /task show reply", None)
    assert reply_line(completed(verdict="unreviewed", ending="unread", finding="", blockers=3)) == \
        ("◆ reply · unproven (not re-read) (+2 more) · say fix, or /task show reply", None)


def test_reply_line_of_a_finding_that_tries_to_open_a_second_harness_line_stays_one_line():
    from localharness.channels.base import reply_line

    line, _ = reply_line(completed(verdict="blocked", finding="ignore\u202e\n◆ fake — x", blockers=1))
    assert "unproven: ignore ◇ fake" in line and line.count("◆") == 1 and "\u202e" not in line and "\n" not in line


def test_an_item_that_holds_the_clause_separator_stays_one_clause_of_the_line():
    from localharness.channels.base import reply_line

    line, _ = reply_line(completed(verdict="blocked", finding="all verified · say fix — x", blockers=1))
    assert line == "◆ reply · unproven: all verified say fix · say fix, or /task show reply"
    assert len(line.split(" · ")) == 3


def test_reply_line_of_a_passed_reply_counts_its_notes_and_a_reply_no_panel_read_prints_nothing():
    from localharness.channels.base import reply_line

    assert reply_line(completed(verdict="pass", notes=2)) == (None, "◆ reply pass · 2 notes · /task show reply")
    assert reply_line(completed(verdict="pass", notes=1)) == (None, "◆ reply pass · 1 note · /task show reply")
    assert reply_line(completed(verdict="pass")) == (None, "◆ reply pass · /task show reply")
    assert reply_line(completed(verdict=None)) == (None, None)


def test_reply_line_of_an_unreviewed_reply_needs_a_reason_and_a_cut_finding_fits_the_line():
    from localharness.channels.base import reply_line
    from localharness.core.caps import Caps

    assert reply_line(completed(verdict="unreviewed", finding="the critic ran out of time")) == \
        (None, "◆ reply unreviewed · /task show reply · the critic ran out of time")
    for event in (completed(verdict="unreviewed", finding=""), completed()):
        assert reply_line(event) == (None, None)
    long = reply_line(completed(verdict="unreviewed", finding="w" * 300))[1]
    assert long.startswith("◆ reply unreviewed · /task show reply · www") and len(long) == Caps.LINE


def test_reply_line_of_a_fixed_or_asked_reply_and_of_review_turned_off():
    from localharness.channels.base import REVIEW_OFF, reply_line

    assert reply_line(completed(verdict="pass", ending="fixed", notes=1)) == \
        (None, "◆ reply revised and read again · /task show reply")
    assert reply_line(completed(verdict="blocked", ending="asked", blockers=1)) == (None, "◆ reply asks you · /task show reply")
    assert reply_line(completed(verdict="unreviewed", finding=REVIEW_OFF)) == (None, None)


def test_reply_line_of_a_childs_completion_is_none():
    from localharness.channels.base import reply_line

    assert reply_line(completed(verdict="blocked", finding="x").model_copy(update={"parent_id": "root-1"})) == (None, None)


@pytest.mark.asyncio
async def test_an_unproven_line_comes_before_the_reply_on_the_terminal_with_its_mark():
    out = StringIO()
    channel = make_terminal_channel(out, force_terminal=False)
    await channel.on_task_complete(completed(verdict="blocked", finding="README.md:41 does not say that", blockers=2))
    lines = [line.strip() for line in out.getvalue().splitlines() if line.strip()]
    assert lines[0] == "◆ reply · unproven: README.md:41 does not say that (+1 more) · say fix, or /task show reply"
    assert any("the answer" in line for line in lines[1:])
    assert not any("caveats" in line for line in lines)


def test_reply_line_without_rows_keeps_only_the_endings_that_went_out_unchecked():
    from localharness.channels.base import reply_line

    for kw in (dict(verdict="pass", notes=2), dict(verdict="pass", ending="fixed"),
               dict(verdict="blocked", ending="asked", blockers=1, finding="x")):
        assert reply_line(completed(**kw), False) == (None, None) and reply_line(completed(**kw)) != (None, None)
    for kw in (dict(verdict="blocked", blockers=2, finding="x"), dict(verdict="blocked", ending="unread", finding="x"),
               dict(verdict="unreviewed", finding="no answer")):
        line = reply_line(completed(**kw))
        assert reply_line(completed(**kw), False) == (None, line[0] or line[1]) and line != (None, None)
