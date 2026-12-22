"""Opening one row a reader was shown: the numbers, the tool, the visit's step and its click, and what they write."""
from __future__ import annotations

import ast
import asyncio
import dataclasses
import re
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.agent.gate_types import ToolMeta, Verdict
from localharness.agent.verdict import evaluate
from localharness.core.bus import EventBus
from localharness.core.events import SignInRead
from localharness.core.filelock import LockHeld
from localharness.tools.builtin import browser_expand, browser_plugin, browser_signin
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_expand import (
    CLICKED, MOVED, MOVED_LATER, NOT_ALLOWED, NOT_SHOWN, SHUT, TOO_MANY, ExpandEmailTool, Numbers, Opening, Turn)
from localharness.tools.builtin.browser_pages import (
    BUSY, INSIDE, NO_CLICKS, NO_ENTRY, NO_LEAVE, NO_MORE, NO_NEXT, NO_ROWS, NO_WHERE, NOT_READ, TURN_LINES, entry, turn_line)
from localharness.tools.builtin.browser_plugin import Control, SiteEntry
from localharness.tools.builtin.browser_rows import Row, row_key
from localharness.tools.builtin.browser_signin import AccountReadTool, Outcome
from localharness.tools.builtin.browser_tool import Rendered
from localharness.tools.builtin.web_tool import UNTRUSTED_BANNER
from localharness.tools.registry import _build_validator_model
from tests.unit.test_browser_signin import (  # noqa: F401  (cfg and world are fixtures)
    SIGNED_OUT, URL, FakeError, FakePage, FakeRequest, FakeRoute, cfg, make_grant, saved, world)
from tests.unit.test_browser_withhold import CODE, Judge, listing
from tests.unit.test_gate_own_cli import MODES, SETTINGS, make_ctx

AGENT = "calendar-reader"
OTHER = "https://calendar.example/calendar/a/0/month"
SECOND = "https://calendar.example/calendar/a/0/week"
NUMBER = re.compile(r"\[(\d{4})\] Sender \d\nSubject (\d+)")
SRC = Path(browser_expand.__file__).parent


def expanding(**fields) -> bg.Grant:
    return dataclasses.replace(make_grant(), expand=True, **fields)


def pairs(rows: tuple[str, ...], opens=True) -> tuple[Row, ...]:
    return tuple(Row(r, opens) for r in rows)


def numbered(output: str) -> dict[int, int]:
    """The number each shown subject got."""
    return {int(subject): int(n) for n, subject in NUMBER.findall(output)}


# --- the tools of a reader ----------------------------------------------------------------------

@pytest.fixture
def desk(monkeypatch, cfg):  # noqa: F811
    """A reader with the permission, its two tools over one table, and a stand-in for the visit that records its calls."""
    folder = saved(cfg, expanding())
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path))
    text, rows = listing(12)
    d = SimpleNamespace(folder=folder, sent=[], calls=[], text=text, rows=pairs(rows), script=None, judge=Judge(), numbers=Numbers({}),
                        opened=Outcome("ok", "the opened mail", rows=(Row("a line of the mail", False),)))

    async def publish(event):
        d.sent.append(event)

    async def fake(grant, url, profile, sandbox=True, deadline=float("inf"), step=None):
        with pytest.raises(LockHeld):
            bg.lock(folder)
        d.calls.append((url, step))
        if step is None:
            return Outcome("ok", d.text, rows=d.rows)
        step.click_asked()
        if d.script:
            await d.script(step)
        return d.opened

    monkeypatch.setattr(browser_signin, "read_through", fake)
    make = lambda cls, table=d.numbers: cls(cfg, "google", AGENT, publish, True, d.judge, table)  # noqa: E731
    d.read, d.expand, d.make = make(AccountReadTool), make(ExpandEmailTool), make
    d.set = lambda **fields: bg.write_grants(folder, (dataclasses.replace(bg.read_grant(folder, AGENT), **fields),), replace=True)
    d.last = lambda: bg.read_last(folder, AGENT)
    return d


async def shown(d, url=URL) -> dict[int, int]:
    got = await d.read.run(url=url, max_chars=20000)
    assert got.success
    return numbered(got.output)


# --- the first gate: which tools, what they declare, what the gate does ---------------------------

async def start(cfg, monkeypatch):  # noqa: F811
    ctx = SimpleNamespace(config=SimpleNamespace(sandbox=False, site_entries=SITES), bus=EventBus(), paths=SimpleNamespace(global_config_dir=cfg),
                          tools=SimpleNamespace(sole_tools=lambda name: ()), idle_llm=Judge())
    monkeypatch.setattr(browser_signin, "audit_bus", lambda config_dir: EventBus())
    await browser_plugin.BrowserPlugin().start(ctx)
    return ctx.tools.sole_tools


async def test_a_reader_without_expand_holds_account_read_alone_and_one_with_it_holds_two_over_a_new_table_each_call(cfg, monkeypatch):  # noqa: F811
    folder = saved(cfg)
    sole = await start(cfg, monkeypatch)
    assert [t.info().name for t in sole(AGENT)] == ["account_read"]
    assert "expand_email" not in sole(AGENT)[0].info().description
    bg.write_grants(folder, (expanding(),), replace=True)
    first, second = sole(AGENT), sole(AGENT)
    assert [t.info().name for t in first] == ["account_read", "expand_email"] and first[0]._numbers is first[1]._numbers
    assert first[0]._numbers is not second[0]._numbers and first[0]._numbers.sites is SITES
    assert first[0].info().description.endswith(" A row you can open with expand_email begins with its number, as [n].")


async def test_a_reader_without_expand_gets_results_byte_for_byte_as_before_whatever_table_its_tool_has(desk):
    desk.set(expand=False, withhold="codes")
    plain = [await desk.make(AccountReadTool, None).run(url=URL, max_chars=20000)]
    plain.append(await desk.read.run(url=URL, max_chars=20000))
    assert plain[0] == plain[1] and not NUMBER.search(plain[0].output) and "[one item withheld]" not in plain[0].output
    assert desk.make(AccountReadTool, None).info() == desk.read.info() and desk.numbers.of == {} and desk.numbers.live == set()
    desk.set(expand=True, withhold="")
    assert (await desk.make(AccountReadTool, None).run(url=URL, max_chars=20000)).output == plain[0].output


def test_expand_email_declares_a_writing_untrusted_web_tool_that_names_no_element_place_key_or_address(desk):
    info = desk.expand.info()
    assert (info.name, info.group, info.ingest, info.host, info.result_origin, info.gate_family, info.destructive) == (
        "expand_email", "web", "untrusted", "safe", "untrusted", "allow", True)
    assert tuple(info.parameters["properties"]) == ("n", "max_chars", "start_index") and info.parameters["required"] == ["n"]
    assert info.parameters["properties"]["n"]["type"] == "integer" and info.parameters["properties"]["max_chars"]["default"] == 20000
    assert desk.expand.timeout_s == 150 and desk.read.timeout_s == 60
    assert info.description.startswith("Open one mail from a list you read with account_read in this run and return its text (slow). "
                                       "Give the number shown as [n] in front of its row. The harness clicks that one row and nothing "
                                       "else, and the mail may then be marked read. You can call it 5 times in a run. "
                                       "Say in your reply which mails you opened.")


@pytest.mark.parametrize("mode", MODES)
def test_the_gate_refuses_expand_email_in_read_only_mode_and_asks_in_none(tmp_path, desk, mode):
    meta = desk.expand.info()
    asked = evaluate("expand_email", {"n": 1234}, ToolMeta(destructive=meta.destructive, group=meta.group, gate_family=meta.gate_family),
                     make_ctx(tmp_path, mode=mode), SETTINGS)
    assert asked.verdict is (Verdict.DENY if mode == "read-only" else Verdict.ALLOW)
    read = desk.read.info()
    assert evaluate("account_read", {"url": URL}, ToolMeta(destructive=read.destructive, group=read.group, gate_family=read.gate_family),
                    make_ctx(tmp_path, mode=mode), SETTINGS).verdict is Verdict.ALLOW


# --- a read by a reader with expand ---------------------------------------------------------------

async def test_each_row_that_opens_begins_with_a_number_from_1000_to_9999_and_nothing_else_has_one(desk):
    desk.rows = (*desk.rows[:2], Row(desk.rows[2].text, False), *desk.rows[3:])
    got = (await desk.read.run(url=URL, max_chars=20000)).output
    nums = numbered(got)
    assert sorted(nums) == [0, 1, *range(3, 12)] and all(1000 <= n <= 9999 for n in nums.values()) and len(set(nums.values())) == 11
    assert len(re.findall(r"\[\d{4}\]", got)) == 11 and "Inbox\nCompose\n\n[" in got and "\nSender 2\nSubject 2\n" in got
    assert re.search(r"\[\d{4}\] (Inbox|Compose|Footer|Subject|\d)", got) is None


async def test_a_row_whose_key_another_row_has_gets_no_number(desk):
    desk.rows = (*desk.rows[:3], desk.rows[3], desk.rows[3], *desk.rows[5:])
    nums = await shown(desk)
    assert 3 not in nums and {0, 1, 2, 5, 6} <= set(nums)


async def test_the_same_row_has_the_same_number_in_the_next_window_and_in_a_second_read(desk):
    first = await desk.read.run(url=URL, max_chars=500)
    second = await desk.read.run(url=URL, max_chars=500, start_index=first.metadata["next_start_index"])
    whole = await shown(desk)
    windows = numbered(first.output) | numbered(second.output)
    assert len(windows) >= 2 and all(whole[subject] == n for subject, n in windows.items())
    assert await shown(desk) == whole


async def test_two_rows_never_share_a_number_on_one_page_or_on_two(desk):
    one = await shown(desk)
    two = await shown(desk, URL + "/2")
    assert len({*one.values(), *two.values()}) == len(one) + len(two) == 24
    assert {url for url, *_ in desk.numbers.of} == {URL, URL + "/2"}


async def test_with_no_line_to_withhold_no_model_call_is_made_and_a_line_asks_the_model_once_a_window(desk):
    await shown(desk)
    assert desk.judge.prompts == []
    desk.set(withhold="sign-in codes")
    await shown(desk)
    assert len(desk.judge.prompts) == 1 and not NUMBER.search(desk.judge.prompts[0])


async def test_a_row_numbered_in_one_read_and_withheld_in_the_next_is_refused_and_works_again_when_shown_in_a_third(desk):
    desk.set(withhold="sign-in codes")
    n = (await shown(desk))[3]
    assert n in desk.numbers.live
    desk.judge.marks = ("Subject 3",)
    got = (await desk.read.run(url=URL, max_chars=20000)).output
    assert "[one item withheld]" in got and 3 not in numbered(got) and n not in desk.numbers.live
    refused = await desk.expand.run(n=n)
    assert refused.error == NOT_SHOWN.format(n=n) and [url for url, step in desk.calls if step] == []
    desk.judge.marks = ()
    assert (await shown(desk))[3] == n and n in desk.numbers.live
    assert (await desk.expand.run(n=n)).success and desk.calls[-1][0] == URL and desk.calls[-1][1].key == row_key(desk.rows[3].text)


async def test_a_page_that_could_not_be_checked_or_a_start_past_the_end_changes_nothing_in_the_table(desk):
    desk.set(withhold="sign-in codes")
    desk.judge.error = RuntimeError("down")
    got = await desk.read.run(url=URL)
    assert got.error == browser_signin.UNCHECKED and desk.numbers.of == {} and desk.numbers.live == set()
    desk.judge.error = None
    assert (await desk.read.run(url=URL, start_index=10 ** 6)).error.startswith("start_index 1000000 is past the end")
    assert desk.numbers.of == {} and desk.numbers.live == set()


async def test_a_page_with_no_rows_or_a_table_with_every_number_given_shows_its_text_as_it_is(desk):
    rows = desk.rows
    desk.rows = ()
    assert (await desk.read.run(url=URL, max_chars=20000)).output == f"{UNTRUSTED_BANNER}{desk.text}\n\n[chars 0-{len(desk.text)} of {len(desk.text)}]"
    desk.rows, desk.numbers.row = rows, dict.fromkeys(range(1000, 10000), ("x", 1, "y"))
    assert (await desk.read.run(url=URL, max_chars=20000)).output == f"{UNTRUSTED_BANNER}{desk.text}\n\n[chars 0-{len(desk.text)} of {len(desk.text)}]"


# --- the numbers and the count ----------------------------------------------------------------------

async def test_a_number_that_was_not_shown_and_one_from_another_table_are_refused_with_the_line_one_event_and_no_visit(desk):
    other = desk.make(ExpandEmailTool, Numbers({}))
    n = (await shown(desk))[2]
    desk.sent.clear()
    before = desk.last()
    for tool, number in ((desk.expand, 1000 + (n + 1) % 9000), (other, n)):
        got = await tool.run(n=number)
        assert (got.success, got.output, got.error) == (False, "", NOT_SHOWN.format(n=number))
    assert [(e.outcome, e.clicked) for e in desk.sent] == [("refused-url", False)] * 2 and [s for _, s in desk.calls if s] == []
    assert desk.last() == before


async def test_true_and_seven_point_zero_and_the_text_seven_given_directly_are_refused_and_through_the_registry_they_are_numbers(desk):
    n = (await shown(desk))[1]
    desk.sent.clear()
    for odd in (True, 7.0, "7", float(n), str(n), None, "7" * 30):
        desk.numbers.calls = 0
        got = await desk.expand.run(n=odd)
        assert got.error == NOT_SHOWN.format(n=str(odd)[:20]) and len(got.error) < 250
    assert len(desk.sent) == 7 and {e.outcome for e in desk.sent} == {"refused-url"} and [s for _, s in desk.calls if s] == []
    check = _build_validator_model("expand_email", desk.expand.info().parameters)
    assert [check(n=v).n for v in (str(n), float(n), 1)] == [n, n, 1] and all(type(check(n=v).n) is int for v in (str(n), float(n), True))
    desk.numbers.calls = 0
    assert (await desk.expand.run(**check(n=str(n)).model_dump(exclude_none=True))).success


async def test_the_sixth_call_in_a_run_is_refused_whatever_it_asks_and_publishes_nothing_and_the_five_before_count_however_they_ended(desk):
    n = (await shown(desk))[4]
    desk.sent.clear()
    await desk.expand.run(n=1)
    desk.opened = Outcome("failed", why="moved")
    await desk.expand.run(n=n)
    desk.opened = Outcome("ok", "the opened mail")
    await desk.expand.run(n=n)
    await desk.expand.run(n=n, start_index=3)
    await desk.expand.run(n=True)
    heard, visits = list(desk.sent), len(desk.calls)
    assert len(heard) == 5 and desk.numbers.calls == 5
    for ask in ({"n": n}, {"n": 1}, {"n": n, "start_index": 10 ** 6}, {"n": "x"}):
        got = await desk.expand.run(**ask)
        assert (got.success, got.error) == (False, TOO_MANY)
    assert desk.sent == heard and len(desk.calls) == visits and desk.numbers.calls == 9
    assert (await desk.read.run(url=URL)).success


async def test_a_grant_that_is_gone_has_no_expand_or_no_longer_covers_the_address_is_refused_before_the_number_is_looked_at(desk):
    n = (await shown(desk))[0]
    desk.sent.clear()
    line = NOT_ALLOWED.format(name="google")
    desk.set(expand=False)
    assert (await desk.expand.run(n=n)).error == line and (await desk.expand.run(n="no")).error == line
    desk.set(expand=True, sites=("calendar.example/other",))
    assert (await desk.expand.run(n=n)).error == line
    (desk.folder / "grant.json").unlink()
    assert (await desk.expand.run(n="no")).error == line
    assert [(e.outcome, e.host) for e in desk.sent] == [("refused-url", "calendar.example")] * 3 + [("refused-url", "")]
    assert [s for _, s in desk.calls if s] == []


# --- what the reader gets from a visit --------------------------------------------------------------

async def test_the_opened_page_comes_back_under_the_banner_judged_by_the_line_with_no_numbers_and_a_tail_that_names_this_tool(desk):
    n = (await shown(desk))[6]
    desk.sent.clear()
    desk.set(withhold="sign-in codes")
    desk.judge.marks = (CODE,)
    desk.opened = Outcome("ok", f"Dear you\nyour code is {CODE}\n" + "x" * 800,
                          rows=(Row("Sender 1\nSubject 1", True), Row(f"your code is {CODE}", True)))
    got = await desk.expand.run(n=n, max_chars=500)
    assert got.success and got.output.startswith(UNTRUSTED_BANNER + "Dear you\n[one item withheld]\n") and CODE not in got.output
    assert not NUMBER.search(got.output) and re.search(r"\[\d{4}\]", got.output) is None
    assert got.output.endswith(f"| expand_email n={n} start_index={got.metadata['next_start_index']} for the next window (one more call)]")
    assert (got.metadata["url"], got.metadata["n"], got.truncated) == (URL, n, True)
    assert [(e.outcome, e.clicked) for e in desk.sent] == [("ok", True)] and desk.last()["decided"]["judged"] == [1, 2]
    assert "expand_email" not in (await desk.read.run(url=URL, max_chars=500)).output.split("[chars")[-1]


async def test_the_lines_the_reader_gets_for_each_way_a_visit_ends(desk):
    n = (await shown(desk))[7]
    cases = [
        (Outcome("failed", why="moved"), False, MOVED),
        (Outcome("failed", why="shut"), False, SHUT),
        (Outcome("failed", why="shut"), True, CLICKED),
        (Outcome("failed"), True, CLICKED),
        (Outcome("lapsed", place=SIGNED_OUT), True, CLICKED),
        (Outcome("lapsed", place=SIGNED_OUT), False, browser_signin.LAPSED.format(name="google")),
        (Outcome("failed", status=503), False, "The page answered HTTP 503."),
        (Outcome("failed", place="calendar.example/elsewhere"), False, "expand_email left the listed pages and returned nothing."),
        (Outcome("failed"), False, "expand_email could not load the page. Do not retry in this turn."),
        (Outcome("in-use"), False, browser_signin.IN_USE.format(name="google")),
    ]
    for outcome, click, line in cases:
        async def script(step, click=click):
            step.opened = click

        desk.script, desk.opened, desk.numbers.calls = script, outcome, 0
        desk.sent.clear()
        got = await desk.expand.run(n=n)
        assert (got.success, got.output, got.error) == (False, "", line), (outcome, click)
        assert [(e.outcome, e.clicked) for e in desk.sent] == [(outcome.kind, click)]
    desk.script, desk.opened, desk.numbers.calls = None, Outcome("ok", "the opened mail", rows=()), 0
    desk.set(withhold="sign-in codes")
    desk.judge.error = RuntimeError("down")
    got = await desk.expand.run(n=n)
    assert got.error == "expand_email could not check this page before you saw it, so none of it is shown. Do not retry in this turn."
    assert desk.sent[-1].clicked and desk.sent[-1].outcome == "ok"


async def test_a_reader_gets_a_sign_in_that_is_in_use_and_a_browser_that_may_not_be_used_as_a_read_does(desk, monkeypatch):
    n = (await shown(desk))[8]
    desk.sent.clear()
    with bg.lock(desk.folder):
        assert (await desk.expand.run(n=n)).error == browser_signin.IN_USE.format(name="google")
    assert [(e.outcome, e.clicked) for e in desk.sent] == [("in-use", False)] and desk.last()["attempt"]["outcome"] == "in-use"
    monkeypatch.setattr(bg, "trusted_browser", lambda *a: (_ for _ in ()).throw(bg.BrowserRefused("not a browser")))
    assert (await desk.expand.run(n=n)).error == "not a browser" and desk.sent[-1].outcome == "failed"


async def test_a_visit_that_runs_out_of_time_after_the_click_says_clicked_and_one_that_runs_out_before_it_does_not(desk, monkeypatch):
    n = (await shown(desk))[9]
    monkeypatch.setattr(ExpandEmailTool, "timeout_s", 2.1)

    async def stuck_after(step):
        step.click_asked()
        await asyncio.sleep(30)

    async def stuck_before(step):
        step.opened = False
        await asyncio.sleep(30)

    for script, click, line in ((stuck_before, False, "expand_email could not load the page. Do not retry in this turn."),
                                (stuck_after, True, CLICKED)):
        desk.script, desk.sent = script, []
        got = await desk.expand.run(n=n)
        assert got.error == line and [(e.outcome, e.clicked) for e in desk.sent] == [("failed", click)]
        assert desk.last()["attempt"]["outcome"] == "failed"


async def test_a_call_cancelled_after_the_click_still_publishes_its_event_also_when_cancelled_a_second_time_while_it_does(desk):
    n = (await shown(desk))[10]
    desk.sent.clear()
    gate, begun = asyncio.Event(), asyncio.Event()

    async def hang(step):
        step.click_asked()
        begun.set()
        await asyncio.sleep(30)

    async def slow_publish(event):
        await gate.wait()
        desk.sent.append(event)

    desk.script, desk.expand._publish = hang, slow_publish
    task = asyncio.create_task(desk.expand.run(n=n))
    await begun.wait()
    task.cancel()
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()
    for _ in range(5):
        await asyncio.sleep(0)
    assert not task.done() and desk.sent == []
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [(e.outcome, e.clicked) for e in desk.sent] == [("failed", True)] and desk.last()["attempt"]["outcome"] == "failed"
    assert desk.expand._tasks == set()


async def test_a_visit_that_breaks_in_any_other_way_after_the_click_still_publishes_its_event(desk):
    n = (await shown(desk))[10]
    desk.sent.clear()

    async def breaks(step):
        step.click_asked()
        raise RuntimeError("not a browser error")

    desk.script = breaks
    got = await desk.expand.run(n=n)
    assert not got.success and [(e.outcome, e.clicked) for e in desk.sent] == [("failed", True)]
    assert desk.last()["attempt"]["outcome"] == "failed"


async def test_a_call_cancelled_before_the_click_publishes_nothing_and_leaves_no_last_result(desk):
    n = (await shown(desk))[11]
    desk.sent.clear()
    begun = asyncio.Event()

    async def hang(step):
        step.opened = False
        begun.set()
        await asyncio.sleep(30)

    desk.script = hang
    task = asyncio.create_task(desk.expand.run(n=n))
    await begun.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert desk.sent == []


async def test_the_last_result_is_not_written_when_the_step_ended_before_the_click_and_is_failed_when_the_click_came_to_nothing(desk):
    n = (await shown(desk))[0]
    before = desk.last()
    for outcome in (Outcome("failed", why="moved"), Outcome("failed", why="shut")):
        async def not_yet(step):
            step.opened = False

        desk.opened, desk.script, desk.numbers.calls = outcome, not_yet, 0
        await desk.expand.run(n=n)
        assert desk.last() == before
    desk.opened, desk.script, desk.numbers.calls = Outcome("failed", why="shut"), None, 0
    await desk.expand.run(n=n)
    got = desk.last()
    assert set(got) == set(before) == {"attempt", "decided", "refused"} and got["attempt"]["outcome"] == "failed"
    assert got["decided"] == before["decided"] and set(got["attempt"]) == {"outcome", "at"}


async def test_a_grant_that_changed_while_the_call_waited_for_the_lock_is_not_visited(desk, monkeypatch):
    n = (await shown(desk))[0]
    real = bg.lock

    def swapped(folder):
        held = real(folder)
        desk.set(sites=("calendar.example/calendar", "static.example/x"))
        return held

    monkeypatch.setattr(bg, "lock", swapped)
    got = await desk.expand.run(n=n)
    assert got.error == browser_signin.GONE.format(name="google") and [s for _, s in desk.calls if s] == []


# --- the visit with a step -----------------------------------------------------------------------------

ROW = "Sender A\nSubject A\n9:00 AM"
ROWS = (Row(ROW, True), Row("Sender B\nSubject B\n10:00 AM", True))


class Link:
    def __init__(self, stage):
        self.stage, self.page = stage, None

    async def scroll_into_view_if_needed(self, timeout=None):
        s = self.stage
        s.scrolls.append(timeout)
        s.log.append("scroll")
        if s.in_scroll and (f := s.in_scroll):
            s.in_scroll = None
            await f(self.page)
        if s.scroll_error:
            raise FakeError("not scrollable")

    async def click(self, timeout=None):
        s = self.stage
        s.clicks.append(timeout)
        s.log.append("click")
        s.opened = True
        await s.click(self.page)

    async def evaluate(self, script, other):
        return other is self

    async def query_selector(self, selector):
        s = self.stage
        s.log.append("row")
        if isinstance(s.row, BaseException):
            raise s.row
        return None if s.row is None else Around(s.row, s)

    async def get_attribute(self, name):
        s = self.stage
        s.log.append(name)
        if isinstance(s.attribute, BaseException):
            raise s.attribute
        return {"role": s.role, "href": s.href}[name]


class Around:
    def __init__(self, text, stage):
        self.text, self.stage = text, stage

    async def query_selector_all(self, selector):
        return [object()] * self.stage.links_in_row

    async def inner_text(self):
        return self.text


class Stage:
    """What the fake browser does: a clock the waits advance, the rows at each look, the links, and what a click does."""

    def __init__(self, browser, monkeypatch):
        self.clock, self.log, self.due, self.clicks, self.scrolls, self.asked = 0.0, [], [], [], [], []
        self.looks, self.links, self.sizes, self.reads, self.sized = [ROWS], [Link(self)], [3, 5], 0, 0
        self.row, self.role, self.href, self.attribute, self.links_in_row = ROW, "link", None, None, 1
        self.click, self.in_scroll, self.in_rows, self.before_mark, self.scroll_error, self.opened = nothing, None, None, None, False, False
        browser.stage = self
        monkeypatch.setattr(browser_expand, "_now", lambda: self.clock)
        monkeypatch.setattr(browser_expand, "page_rows", self.rows)
        monkeypatch.setattr(browser_signin, "page_rows", self.rows)
        monkeypatch.setattr(browser_expand, "page_link", self.link)
        monkeypatch.setattr(browser_signin, "read_page", self.read_page)
        monkeypatch.setattr(browser_signin, "rest_pointer", self.rest_pointer)
        monkeypatch.setattr(FakePage, "evaluate", lambda page, script, *a: page.world.stage.length(), raising=False)
        monkeypatch.setattr(FakePage, "wait_for_timeout", lambda page, ms: page.world.stage.wait(ms), raising=False)

    async def tick(self, seconds):
        self.clock += seconds
        for item in [d for d in self.due if d[0] <= self.clock]:
            self.due.remove(item)
            await item[1](item[2])

    def after(self, seconds, effect, page):
        self.due.append((self.clock + seconds, effect, page))

    async def wait(self, ms):
        self.log.append("wait")
        await self.tick(ms / 1000)

    async def length(self):
        self.sized += 1
        return self.sizes[min(self.sized - 1, len(self.sizes) - 1)]

    async def read_page(self, api, page, status, deadline=float("inf")):
        self.reads += 1
        self.log.append("read")
        if self.reads == 1 and self.before_mark:
            await self.before_mark(page)
        await self.tick(0.5)
        return Rendered(page.url, status, "the opened mail" if self.opened else "the list", False, False)

    async def rest_pointer(self, page):
        self.log.append("rest")

    async def rows(self, page):
        self.log.append("rows")
        if self.in_rows:
            effect, self.in_rows = self.in_rows, None
            await effect(page)
        return self.looks.pop(0) if len(self.looks) > 1 else self.looks[0]

    async def link(self, page, index, text):
        self.log.append("link")
        self.asked.append((index, text))
        got = self.links.pop(0) if len(self.links) > 1 else self.links[0]
        if got:
            got.page = page
        return got


async def nothing(page):
    pass


async def fragment(page):
    page.url = URL + "#opened"


async def ask(page):
    await page.navigate(SECOND)


async def post(page):
    request = FakeRequest(URL, page)
    request.method = "POST"
    page.handlers["request"](request)
    await page.context.handler(FakeRoute(request))


async def window(page):
    other = await page.context.new_page()
    await page.context.on_page(other)


async def leave(page):
    page.url = "https://calendar.example/elsewhere"


async def broken(page):
    raise FakeError("net::ERR_ABORTED")


def also(*effects):
    async def both(page):
        for effect in effects:
            await effect(page)

    return both


@pytest.fixture
def stage(world, monkeypatch):  # noqa: F811
    return Stage(world, monkeypatch)


async def visit(step=None):
    return await browser_signin.read_through(expanding(), URL, Path("/p"), True, float("inf"), step)


async def test_the_page_is_read_first_and_dropped_then_the_link_is_clicked_once_and_the_opened_text_comes_back(stage):
    step = Opening(row_key(ROW))
    stage.click, stage.sizes = fragment, [3, 5, 5]
    got = await visit(step)
    assert got == Outcome("ok", "the opened mail", rows=ROWS) and step.clicked
    assert stage.log == ["read", "rest", "rows", *["link", "scroll", "row", "role", "href"] * 2, "click", "wait", "wait", "read", "rest", "rows"]
    assert stage.scrolls == [5000] * 2 and stage.clicks == [5000] and stage.asked == [(0, ROW)] * 2 and stage.sized == 3
    assert "the list" not in got.text


async def test_a_visit_without_a_step_is_what_it_is_today(stage):
    got = await browser_signin.read_through(make_grant(), URL, Path("/p"))
    assert got == Outcome("ok", "the list") and stage.log == ["read"] and stage.clicks == []


@pytest.mark.parametrize("looks", [
    (Row(ROW, True), Row(ROW, True)), (Row("Sender B\nSubject B", True),), (), (Row("  Sender A  \n\nSubject A\n9:00   AM", True), Row(ROW, True)),
])
async def test_a_key_that_stands_twice_or_not_at_all_is_moved_and_nothing_is_clicked(stage, looks):
    stage.looks, step = [looks], Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why, got.text) == ("failed", "moved", "") and stage.clicks == [] and not step.clicked


async def test_a_row_that_no_longer_opens_is_shut_and_nothing_is_clicked(stage):
    stage.looks, step = [(Row(ROW, False),)], Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why) == ("failed", "shut") and stage.clicks == [] and not step.clicked


@pytest.mark.parametrize("links, scrolls", [
    ([None], []),
    ([Link(None), None], [5000]),
    ([Link(None), Link(None)], [5000, 5000]),
])
async def test_a_row_whose_text_changes_between_the_two_looks_or_whose_link_is_another_element_is_moved_with_no_click(stage, links, scrolls):
    stage.links, step = links, Opening(row_key(ROW))
    for link in links:
        if link:
            link.stage = stage
    got = await visit(step)
    assert (got.why, got.text) == ("moved", "") and stage.scrolls == scrolls and stage.clicks == [] and not step.clicked


@pytest.mark.parametrize("effect", [window, ask, post, leave])
@pytest.mark.parametrize("where", ["in_rows", "in_scroll"])
async def test_a_page_that_tries_something_between_the_steps_start_and_the_click_is_not_clicked(stage, effect, where):
    setattr(stage, where, effect)
    step = Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why, got.text) == ("failed", "shut", "") and not step.clicked and stage.scrolls == [5000, 5000]
    assert stage.clicks == []


async def test_an_error_of_the_browser_in_a_step_before_the_click_is_shut(stage):
    stage.scroll_error, step = True, Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why, got.text) == ("failed", "shut", "") and not step.clicked and stage.scrolls == [5000] and stage.clicks == []


async def test_an_address_that_does_not_change_is_shut_after_ten_seconds_of_looking(stage):
    step = Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why, got.text) == ("failed", "shut", "") and step.clicked
    assert stage.clock == pytest.approx(0.5 + 10.25 + 0.0, abs=0.6) and stage.log.count("wait") >= 40


@pytest.mark.parametrize("effect", [ask, post, window, leave])
@pytest.mark.parametrize("moved", [False, True])
async def test_a_click_that_asks_for_a_document_posts_a_form_opens_a_window_or_leaves_returns_nothing_also_when_the_address_changed(
        stage, effect, moved):
    stage.click, step = also(fragment, effect) if moved else effect, Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why, got.text, got.rows) == ("failed", "shut", "", ()) and step.clicked


@pytest.mark.parametrize("effect", [ask, post, window, leave])
@pytest.mark.parametrize("sizes", [[1, 2, 3, 4, 4], [1, 5]], ids=["while the text holds still", "while it is read"])
async def test_a_page_that_does_it_a_second_after_its_address_changed_returns_nothing(stage, effect, sizes):
    async def later(page):
        page.url = URL + "#opened"
        stage.after(1.0, effect, page)

    stage.click, stage.sizes, step = later, sizes, Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.text) == ("failed", "") and step.clicked and stage.log.count("read") == 2


async def test_a_form_the_page_posted_before_the_click_does_not_stop_it_but_a_second_one_does(stage):
    stage.before_mark, stage.click = post, fragment
    assert (await visit(Opening(row_key(ROW)))).kind == "ok"
    stage.opened, stage.click = False, also(fragment, post)
    got = await visit(Opening(row_key(ROW)))
    assert (got.kind, got.text) == ("failed", "")


async def test_a_click_that_raises_returns_nothing_with_the_click_noted(stage):
    stage.click, step = broken, Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why, got.text) == ("failed", "shut", "") and step.clicked


# --- the tool over the real visit ---------------------------------------------------------------------

async def test_the_tool_over_a_visit_whose_click_asks_for_another_document_says_the_mail_may_have_been_opened(stage, monkeypatch, cfg):  # noqa: F811
    folder = saved(cfg, expanding())
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path))
    sent, table = [], Numbers({})

    async def publish(event):
        sent.append(event)

    tools = [cls(cfg, "google", AGENT, publish, True, Judge(), table) for cls in (AccountReadTool, ExpandEmailTool)]
    text, rows = listing(3)
    stage.looks, stage.row = [pairs(rows)], rows[1]
    monkeypatch.setattr(browser_expand, "_now", time.monotonic)

    async def listed(api, page, status, deadline=float("inf")):
        return Rendered(page.url, status, text if not stage.opened else "the opened mail", False, False)

    monkeypatch.setattr(browser_signin, "read_page", listed)
    nums = numbered((await tools[0].run(url=URL)).output)
    stage.click = ask
    got = await tools[1].run(n=nums[1])
    assert got.error == CLICKED and [(e.outcome, e.clicked) for e in sent] == [("ok", False), ("failed", True)]
    assert bg.read_last(folder, AGENT)["attempt"]["outcome"] == "failed"
    stage.opened, stage.clicks, stage.click, stage.sized = False, [], fragment, 0
    got = await tools[1].run(n=nums[1])
    assert got.success and got.output.startswith(UNTRUSTED_BANNER + "the opened mail") and sent[-1].clicked and sent[-1].outcome == "ok"


async def test_a_row_read_in_the_browsers_own_world_that_has_another_text_or_none_is_moved_and_nothing_is_clicked(stage):
    for read in ("Sender B\nSubject B\n10:00 AM", None, "", FakeError("detached")):
        stage.row, stage.clicks, stage.scrolls, step = read, [], [], Opening(row_key(ROW))
        got = await visit(step)
        assert (got.kind, got.why, got.text) == ("failed", "moved", "") and stage.scrolls == [5000] and stage.clicks == [] and not step.clicked


@pytest.mark.parametrize("fault", ["two links", "an href", "another role", "a time-out", "an error"])
async def test_an_element_that_is_not_its_rows_one_link_is_moved_and_not_clicked(stage, fault):
    if fault == "two links":
        stage.links_in_row = 2
    elif fault == "an href":
        stage.href = "/mail/x"
    elif fault == "another role":
        stage.role = "button"
    elif fault == "a time-out":
        stage.attribute = TimeoutError()
    else:
        stage.attribute = FakeError("detached")
    step = Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why, got.text) == ("failed", "moved", "") and stage.scrolls == [5000] and stage.clicks == [] and not step.clicked


async def test_an_address_that_changes_while_the_texts_length_never_differs_from_before_the_click_is_shut_with_the_click_noted(stage):
    stage.click, stage.sizes, step = fragment, [4], Opening(row_key(ROW))
    got = await visit(step)
    assert (got.kind, got.why, got.text, got.rows) == ("failed", "shut", "", ()) and step.clicked and stage.clock >= browser_expand.STILL_S
    assert browser_expand._says(step, 1, None, "", Outcome("failed", why="shut")) == CLICKED


async def test_a_text_whose_length_differs_and_holds_still_goes_on_at_once_and_one_that_never_holds_still_goes_on_after_the_limit(stage):
    stage.click, stage.sizes, step = fragment, [3, 5, 5], Opening(row_key(ROW))
    assert (await visit(step)).kind == "ok" and stage.clock < browser_expand.STILL_S
    stage.clock, stage.sized, stage.sizes, step = 0.0, 0, [3, *range(4, 400)], Opening(row_key(ROW))
    got = await visit(step)
    assert got.kind == "ok" and step.clicked and stage.clock >= browser_expand.STILL_S


async def test_a_call_cancelled_while_the_judge_runs_after_a_click_still_publishes_failed_with_clicked_and_the_cancellation_goes_on(desk):
    n = (await shown(desk))[3]
    desk.sent.clear()
    desk.set(withhold="sign-in codes")
    desk.judge.wait = 30
    task = asyncio.create_task(desk.expand.run(n=n))
    while not desk.judge.prompts:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [(e.outcome, e.clicked) for e in desk.sent] == [("failed", True)] and desk.last()["attempt"]["outcome"] == "failed"


async def test_an_unexpected_error_in_the_judge_path_after_a_click_publishes_failed_with_clicked_and_goes_on(desk, monkeypatch):
    n = (await shown(desk))[3]
    desk.sent.clear()
    desk.set(withhold="sign-in codes")
    monkeypatch.setattr(browser_signin, "withhold", lambda *a: (_ for _ in ()).throw(RuntimeError("judge")))
    with pytest.raises(RuntimeError):
        await desk.expand._execute(n=n)
    assert [(e.outcome, e.clicked) for e in desk.sent] == [("failed", True)] and desk.last()["attempt"]["outcome"] == "failed"


async def test_a_last_result_that_cannot_be_written_after_a_click_still_publishes_the_event_and_a_warning_names_the_errors_class(
        desk, monkeypatch, caplog):
    n = (await shown(desk))[3]
    desk.sent.clear()
    monkeypatch.setattr(bg, "record", lambda *a: (_ for _ in ()).throw(OSError("/secret/path")))
    with caplog.at_level("WARNING"):
        got = await desk.expand.run(n=n)
    assert got.success and [(e.outcome, e.clicked) for e in desk.sent] == [("ok", True)]
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == [
        "expand_email google: the record of a click was not written (OSError)"]


async def test_a_call_that_ends_after_a_click_and_is_cancelled_while_its_record_is_published_still_publishes_it_then_the_cancellation_goes_on(desk):
    n = (await shown(desk))[3]
    desk.sent.clear()
    gate, began = asyncio.Event(), asyncio.Event()

    async def slow_publish(event):
        began.set()
        await gate.wait()
        desk.sent.append(event)

    desk.expand._publish = slow_publish
    task = asyncio.create_task(desk.expand.run(n=n))
    await began.wait()
    task.cancel()
    for _ in range(5):
        await asyncio.sleep(0)
    assert not task.done() and desk.sent == []
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [(e.outcome, e.clicked) for e in desk.sent] == [("ok", True)] and desk.last()["attempt"]["outcome"] == "ok"


async def test_a_reader_with_no_line_has_no_judged_in_its_last_result_and_a_reader_with_a_line_has_it(desk):
    n = (await shown(desk))[3]
    assert "judged" not in desk.last()["decided"]
    assert (await desk.expand.run(n=n)).success and "judged" not in desk.last()["decided"]
    desk.set(withhold="sign-in codes")
    await shown(desk)
    assert desk.last()["decided"]["judged"] == [0, 15]
    desk.numbers.calls = 0
    assert (await desk.expand.run(n=n)).success and desk.last()["decided"]["judged"] == [0, 1]


@pytest.mark.parametrize("withhold, expand, installed", [("", False, False), ("codes", False, True), ("", True, True), ("codes", True, True)])
async def test_the_row_script_goes_on_the_context_only_for_a_grant_that_withholds_or_expands(withhold, expand, installed):
    scripts = []

    class Context:
        def on(self, *a):
            pass

        async def add_init_script(self, script):
            scripts.append(script)

        async def route(self, *a):
            pass

    page = SimpleNamespace(on=lambda *a: None, url=URL)
    grant = dataclasses.replace(make_grant(), withhold=withhold, expand=expand)
    await browser_signin.wire_page(SimpleNamespace(Error=FakeError), Context(), page, grant)
    assert (browser_signin.ROWS_INIT in scripts) is installed


def test_the_questions_last_line_the_tools_description_and_the_too_many_line_all_carry_the_count_of_calls(desk):
    from localharness.cli import browser_cmd

    assert browser_cmd.EXPANDS.splitlines()[-1].lstrip().startswith(f"at most {bg.EXPAND_CALLS} times")
    assert f"call it {bg.EXPAND_CALLS} times in a run" in desk.expand.info().description
    assert f"called {bg.EXPAND_CALLS} times in this run" in TOO_MANY


# --- the pages of a list: the click that turns one --------------------------------------------------------

LIST = "https://calendar.example/calendar/a/0/day"
OLDER = Control(role="button", name="Show earlier items")
SITES = {"calendar.example": SiteEntry(lists=["/calendar/a/0/day"], older=OLDER)}
SITE = entry(SITES, "calendar.example")
API = SimpleNamespace(Error=FakeError)


def named(*names: str) -> tuple[Row, ...]:
    return tuple(Row(f"{n}\nsubject {n}", True) for n in names)


def keys(*names: str) -> frozenset[str]:
    return frozenset(row_key(r.text) for r in named(*names))


@pytest.fixture
def book(desk, monkeypatch):
    """A reader whose table holds an entry for its host, over a visit that shows what `book.visit` is told to."""
    desk.numbers = Numbers(SITES)
    desk.read, desk.expand = desk.make(AccountReadTool, desk.numbers), desk.make(ExpandEmailTool, desk.numbers)
    desk.deadlines = []

    async def show(*names: str) -> dict[int, int]:
        desk.text, desk.rows = "\n".join(r.text for r in named(*names)), named(*names)
        return await shown(desk, LIST)

    async def plain(step):
        if isinstance(step, Opening):
            step.click_asked()
            return desk.opened
        return Outcome("ok", desk.text, rows=desk.rows)

    async def fake(grant, url, profile, sandbox=True, deadline=float("inf"), step=None):
        with pytest.raises(LockHeld):
            bg.lock(desk.folder)
        desk.calls.append((url, step))
        desk.deadlines.append(deadline)
        return await desk.visit(step)

    monkeypatch.setattr(browser_signin, "read_through", fake)
    desk.show, desk.visit = show, plain
    desk.line = lambda why: TURN_LINES[why].format(name=OLDER.name, host="calendar.example")
    return desk


def event_rows(d) -> list[tuple[str, bool]]:
    return [(e.outcome, e.clicked) for e in d.sent]


async def next_page(d, *names: str):
    """Asks for the next page, whose visit clicks and shows `names`."""
    async def clicking(step):
        step.clicked = step.worked = True
        return Outcome("ok", "\n".join(r.text for r in named(*names)), rows=named(*names))

    d.visit = clicking
    return await d.read.run(url=LIST, next_page=True, max_chars=20000)


@pytest.mark.parametrize("table", [{}, SITES])
async def test_the_schema_offers_next_page_only_to_a_reader_with_a_table_and_an_entry_for_a_granted_host(desk, table):
    desk.read = desk.make(AccountReadTool, Numbers(table))
    info, plain = desk.read.info(), desk.make(AccountReadTool, None).info()
    if not table:
        assert info.parameters == plain.parameters and info.description == plain.description + browser_signin.NUMBERED
        return
    assert tuple(info.parameters["properties"]) == ("url", "max_chars", "start_index", "next_page")
    assert info.parameters["properties"]["next_page"] == {"type": "boolean", "description": browser_signin.NEXT_PAGE, "default": False}
    assert info.parameters["required"] == ["url"]
    cannot = plain.description.replace("it cannot click, type or leave those pages", "you cannot click, type or leave those pages yourself")
    assert info.description == cannot + browser_signin.PAGING.format(n=5, at=LIST) + browser_signin.NUMBERED
    assert info.description.endswith("the call returns a line that says the list may end or why the harness cannot tell." + browser_signin.NUMBERED)
    desk.set(expand=False)
    assert desk.read.info() == desk.make(AccountReadTool, None).info()


async def test_a_reader_whose_host_has_no_entry_that_sends_next_page_anyway_is_told_so_with_one_event_and_nothing_counted(desk):
    await shown(desk)
    got = await desk.read.run(url=URL, next_page=True)
    assert (got.success, got.error) == (False, NO_ENTRY.format(host="calendar.example")) and [u for u, _ in desk.calls] == [URL]
    assert desk.numbers.turns == desk.numbers.clicks == 0 and event_rows(desk)[-1] == ("refused-url", False) and len(desk.sent) == 2


async def test_a_reader_with_no_table_that_sends_next_page_is_told_it_may_not(desk):
    got = await desk.make(AccountReadTool, None).run(url=URL, next_page=True)
    assert got.error == NO_LEAVE.format(name="google") and event_rows(desk) == [("refused-url", False)] and desk.calls == []


async def test_the_refusals_come_in_order_not_listed_then_not_read_then_the_five_then_the_fifty_and_only_the_first_two_are_recorded(book):
    other = LIST.replace("/day", "/week")
    assert (await book.read.run(url=other, next_page=True)).error == NO_WHERE.format(at=LIST)
    got = await book.read.run(url=LIST, next_page=True)
    assert (got.error, got.error_type) == (NOT_READ, "validation_error") and book.calls == []
    assert event_rows(book) == [("refused-url", False)] * 2
    await book.show("a", "b")
    book.numbers.turns = 5
    assert (await book.read.run(url=LIST, next_page=True)).error == NO_MORE.format(n=5)
    book.numbers.turns, book.numbers.clicks = 0, 50
    assert (await book.read.run(url=LIST, next_page=True)).error == NO_CLICKS.format(n=50)
    assert book.numbers.turns == 0 and book.numbers.clicks == 50 and len(book.calls) == 1 and len(book.sent) == 3


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, "", [], 2])
async def test_next_page_that_is_not_a_boolean_is_a_validation_error_and_counts_nothing(book, value):
    await book.show("a")
    got = await book.read.run(url=LIST, next_page=value)
    assert (got.success, got.error_type) == (False, "validation_error") and book.numbers.turns == book.numbers.clicks == 0 and len(book.calls) == 1


async def test_next_page_clicks_once_for_the_second_page_and_gives_its_rows_numbers_and_each_page_back_costs_one_more_click(book):
    await book.show("a", "b")
    got = await next_page(book, "c", "d")
    assert got.success and "page 2, chars" in got.output and set(numbered_names(got.output)) == {"c", "d"}
    _, step = book.calls[-1]
    assert isinstance(step, Turn) and step.count == 1 and step.site == SITE and book.calls[-1][0] == LIST
    assert (book.numbers.turns, book.numbers.clicks, book.numbers.on(LIST)) == (1, 1, 2) and event_rows(book)[-1] == ("ok", True)
    got = await next_page(book, "e", "f")
    assert got.success and book.calls[-1][1].count == 2 and (book.numbers.turns, book.numbers.clicks, book.numbers.on(LIST)) == (2, 3, 3)
    assert book.deadlines[-1] == book.calls[-1][1].until < float("inf")


def numbered_names(output: str) -> list[str]:
    return re.findall(r"\[\d{4}\] (\w+)\nsubject", output)


async def test_a_page_whose_rows_are_ones_already_read_or_none_that_open_is_refused_after_its_clicks_were_made(book):
    await book.show("a", "b")
    assert (await next_page(book, "a", "b")).error == NO_NEXT
    assert (await next_page(book)).error == NO_ROWS
    assert (book.numbers.turns, book.numbers.clicks, book.numbers.on(LIST)) == (2, 2, 1)


async def test_the_sixth_next_page_is_refused_and_five_of_them_cost_fifteen_clicks(book):
    await book.show("a")
    for n in range(5):
        assert (await next_page(book, f"p{n}")).success
    assert (book.numbers.turns, book.numbers.clicks) == (5, 15)
    got = await next_page(book, "z")
    assert got.error == NO_MORE.format(n=5) and len(book.calls) == 6 and len(book.sent) == 6


async def test_a_window_of_page_k_reserves_its_clicks_and_is_refused_when_they_do_not_fit_and_the_run_holds_fifty(book):
    await book.show("a")
    await next_page(book, "b")
    await next_page(book, "c")
    before = (book.numbers.turns, book.numbers.clicks)
    async def turning(step):
        step.clicked = True
        return Outcome("ok", "\n".join(r.text for r in named("c")) + "\n" + "x" * 900, rows=named("c"))

    book.visit = turning
    got = await book.read.run(url=LIST, start_index=5, max_chars=500)
    assert got.success and (book.numbers.turns, book.numbers.clicks) == (before[0], before[1] + 2) and book.calls[-1][1].count == 2
    book.numbers.clicks = 49
    got = await book.read.run(url=LIST, start_index=5, max_chars=500)
    assert got.error == NO_CLICKS.format(n=50) and book.numbers.clicks == 49 and len(book.calls) == 4


@pytest.mark.parametrize("why", sorted(TURN_LINES))
async def test_each_reason_a_turn_fails_for_gives_the_reader_its_own_line_and_names_the_button_and_the_site(book, why):
    await book.show("a")

    async def failing(step):
        step.clicked = False
        return Outcome("failed", why=why)

    book.visit = failing
    got = await book.read.run(url=LIST, next_page=True)
    assert got.error == TURN_LINES[why].format(name="Show earlier items", host="calendar.example") and "{" not in got.error
    assert (book.numbers.turns, book.numbers.clicks) == ((0, 0) if why == "slow" else (1, 0))


async def test_a_control_whose_name_holds_braces_is_told_as_it_is_written(book):
    await book.show("a")
    book.numbers.sites = {"calendar.example": SiteEntry(lists=["/calendar/a/0/day"], older=Control(role="button", name="{host} {0}"))}
    book.visit = lambda step: asyncio.sleep(0, Outcome("failed", why="unknown"))
    assert '"{host} {0}"' in (await book.read.run(url=LIST, next_page=True)).error


async def test_a_call_gives_back_what_it_did_not_use_a_slow_one_keeps_its_clicks_and_one_that_clicked_keeps_everything(book, monkeypatch):
    await book.show("a")
    count = lambda: (book.numbers.turns, book.numbers.clicks)  # noqa: E731

    async def outcome(clicked, why):
        async def visit(step):
            step.clicked = clicked
            return Outcome("failed", why=why)

        book.visit = visit
        await book.read.run(url=LIST, next_page=True)

    await outcome(False, "not-one")
    assert count() == (1, 0)
    book.numbers.turns = 0
    await outcome(True, "slow")
    assert count() == (0, 1)
    await outcome(True, "stopped")
    assert count() == (1, 2)
    book.numbers.turns = book.numbers.clicks = 0
    with bg.lock(book.folder):
        await book.read.run(url=LIST, next_page=True)
    assert count() == (0, 0)
    monkeypatch.setattr(bg, "trusted_browser", lambda *a: (_ for _ in ()).throw(bg.BrowserRefused("not a browser")))
    await book.read.run(url=LIST, next_page=True)
    assert count() == (0, 0)


@pytest.mark.parametrize("exit", ["no grant folder", "grant changed", "refused in the visit", "timeout", "timeout after a click", "cancelled", "cancelled after a click"])
async def test_every_exit_gives_back_what_it_reserved_and_did_not_use_and_a_timeout_is_told_as_slow(book, monkeypatch, exit):
    await book.show("a")
    clicked = exit.endswith("a click")

    async def visit(step):
        step.clicked = clicked
        if exit.startswith("timeout"):
            await asyncio.sleep(5)
        if exit.startswith("cancelled"):
            raise asyncio.CancelledError
        if exit == "refused in the visit":
            raise bg.BrowserRefused("not a browser")

    real = bg.lock
    if exit == "no grant folder":
        monkeypatch.setattr(bg, "lock", lambda folder: (_ for _ in ()).throw(FileNotFoundError()))
    if exit == "grant changed":
        monkeypatch.setattr(bg, "lock", lambda folder: (real(folder), book.set(withhold="other"))[0])
    book.visit, book.read.timeout_s = visit, 2.5
    run = book.read.run(url=LIST, next_page=True)
    if exit.startswith("cancelled"):
        with pytest.raises(asyncio.CancelledError):
            await run
    else:
        got = await run
        assert (got.error == book.line("slow")) if exit.startswith("timeout") else got.error
    assert (book.numbers.turns, book.numbers.clicks) == (0, 1 if clicked else 0)


async def test_a_plain_read_that_times_out_on_a_host_not_yet_seen_is_the_ordinary_not_loaded_line_with_no_turn_line(book):
    await book.show("a")
    book.numbers.usable.clear()

    async def sleeping(step):
        assert step.count == 0
        await asyncio.sleep(5)

    book.visit, book.read.timeout_s = sleeping, 2.5
    got = await book.read.run(url=LIST)
    assert got.error == browser_signin.NOT_LOADED.replace("account_read", "account_read") and (book.numbers.turns, book.numbers.clicks) == (0, 0)


async def test_a_read_from_page_one_looks_once_for_the_control_and_only_a_usable_one_makes_the_host_usable(book):
    async def sees(found):
        async def visit(step):
            step.worked = found
            return Outcome("ok", book.text, rows=book.rows)

        book.visit = visit

    book.text, book.rows = "a\nsubject a", named("a")
    await sees(False)
    assert (await book.read.run(url=LIST)).success
    step = book.calls[-1][1]
    assert (step.count, step.found, step.site) == (0, False, SITE) and book.numbers.usable == set()
    await sees(True)
    await book.read.run(url=LIST)
    assert book.numbers.usable == {"calendar.example"}
    await book.read.run(url=LIST)
    assert book.calls[-1][1] is None
    other = LIST.replace("/day", "/week")
    await book.read.run(url=other)
    assert book.calls[-1][1] is None
    assert book.numbers.step(LIST, 1).found is True and book.numbers.step(other, 1) is None and Numbers({}).step(LIST, 1) is None


async def test_a_visit_is_handed_the_step_s_own_deadline_also_when_the_turn_is_inside_an_opening(book, monkeypatch):
    await book.show("a")
    monkeypatch.setattr(browser_signin, "_now", lambda: 1000.0)
    n, key = next(iter(book.numbers.row)), None
    url, _, key = book.numbers.row[n]
    book.numbers.row[n] = (url, 3, key)
    got = await book.expand.run(n=n)
    step = book.calls[-1][1]
    assert got.success and isinstance(step.turn, Turn) and step.turn.count == 2 and step.turn.until == book.deadlines[-1] == 1000.0 + book.expand.timeout_s - 12
    assert (book.numbers.clicks, step.turn.found) == (2, False)


async def test_a_row_of_a_later_page_is_refused_when_its_list_has_no_entry_is_not_listed_or_its_clicks_do_not_fit(book):
    await book.show("a")
    n = next(iter(book.numbers.row))
    url, _, key = book.numbers.row[n]
    book.numbers.row[n] = (LIST.replace("/day", "/week"), 2, key)
    assert (await book.expand.run(n=n)).error == MOVED and len(book.calls) == 1
    book.numbers.row[n] = (url, 3, key)
    book.numbers.clicks = 49
    assert (await book.expand.run(n=n)).error == NO_CLICKS.format(n=50) and book.numbers.clicks == 49 and len(book.calls) == 1
    book.numbers.clicks = 0
    book.numbers.sites = {}
    assert (await book.expand.run(n=n)).error == MOVED and len(book.calls) == 1


async def test_a_row_of_a_later_page_returns_its_unused_clicks_and_tells_a_moved_list_from_a_click_that_was_made(book):
    await book.show("a")
    n = next(iter(book.numbers.row))
    url, _, key = book.numbers.row[n]
    book.numbers.row[n] = (url, 3, key)
    later = MOVED_LATER.format(page=3)
    for why, opened, turned_, line, held in [("moved", False, False, later, 0), ("last", False, False, later, 0), ("unknown", False, False, later, 0),
                                             ("shut", False, True, SHUT, 2), ("shut", True, True, CLICKED, 2),
                                             ("not-one", False, False, TURN_LINES["not-one"].format(name=OLDER.name, host="calendar.example"), 0)]:
        async def visit(step, why=why, opened=opened, turned_=turned_):
            step.turn.clicked, step.opened = turned_, opened
            return Outcome("failed", why=why)

        book.visit, book.numbers.calls, book.numbers.clicks = visit, 0, 0
        assert (await book.expand.run(n=n)).error == line, why
        assert book.numbers.clicks == held and book.numbers.calls == 1


# --- the click and the turn on a stub page ------------------------------------------------------------------

class Button:
    def __init__(self, shelf):
        self.shelf = shelf

    async def evaluate(self, script, other):
        return other is self

    async def query_selector(self, selector):
        assert selector == INSIDE
        return object() if self.shelf.inside else None

    async def click(self, timeout=None):
        self.shelf.clicks.append((timeout, self.shelf.step.clicked))
        if self.shelf.on_click:
            self.shelf.on_click(self.shelf)


class Spot:
    def __init__(self, button):
        self.button = button

    async def element_handle(self, timeout=None):
        return self.button


class Shelf:
    """A list over a stub page: each click moves to the next entry of `pages`, each of which is the reads the page gives while it settles."""

    def __init__(self, monkeypatch, *pages, finds=None):
        self.clock, self.pages, self.clicks, self.seen, self.on_click, self.step = 0.0, [list(p) for p in pages], [], [], None, None
        self.inside = self.busy = False
        self.matches = 1
        self.button = Button(self)
        self.finds = finds or [Spot(self.button)]
        self.page = SimpleNamespace(url=LIST, wait_for_timeout=self.wait, locator=self.locator, get_by_role=self.role)
        monkeypatch.setattr(browser_expand, "_now", lambda: self.clock)
        monkeypatch.setattr(browser_expand, "page_rows", self.rows)
        monkeypatch.setattr(browser_expand, "find", self.find)
        monkeypatch.setattr(browser_expand, "rest_pointer", self.rest)

    async def wait(self, ms):
        self.clock += ms / 1000

    def role(self, role, name, exact):
        async def visible():
            return True

        async def every():
            return [SimpleNamespace(is_visible=visible)] * self.matches

        return SimpleNamespace(all=every)

    def locator(self, selector):
        assert selector == BUSY
        return SimpleNamespace(count=lambda: asyncio.sleep(0, int(self.busy)))

    async def rest(self, page):
        pass

    async def rows(self, page):
        reads = self.pages[min(len(self.clicks), len(self.pages) - 1)]
        return reads.pop(0) if len(reads) > 1 else reads[0]

    async def find(self, page, site, found, polls=0):
        self.seen.append((found, polls))
        return self.finds.pop(0) if len(self.finds) > 1 else self.finds[0]

    async def run(self, count, found=False, until=float("inf"), clean=lambda: True, site=None):
        self.step = Turn(site or SITE, count, until, found)
        return await self.step(API, self.page, clean)


@pytest.fixture
def shelf(monkeypatch):
    return lambda *pages, **k: Shelf(monkeypatch, *pages, **k)


async def test_a_turn_clicks_once_for_each_page_with_clicked_set_before_the_click_and_ends_when_the_rows_are_a_page_of_their_own(shelf):
    s = shelf([named("a", "b")], [named("c", "d")], [named("e", "f")])
    assert await s.run(2) == "" and s.step.clicked and s.step.found and s.step.worked
    assert s.clicks == [(5000, True), (5000, True)] and len(s.seen) == 5 and {f for f, _ in s.seen[1:]} == {True}


async def test_the_looks_for_a_control_wait_for_the_time_a_turn_has_and_never_past_the_visits_deadline_and_a_sighting_looks_once(shelf):
    s = shelf([named("a")], [named("b")])
    await s.run(1)
    assert s.seen[0] == (False, int(browser_expand.TURN_S * 1000 / browser_expand.POLL_MS))
    s = shelf([named("a")], [named("b")])
    await s.run(1, until=2.0)
    assert s.seen[0][1] == 8
    s = shelf([named("a")])
    await s.run(0)
    assert s.seen == [(False, 0)]


async def test_a_turn_with_no_count_returns_nothing_whatever_it_found_and_marks_the_host_seen_only_for_a_usable_control(shelf):
    for got in ("last", "unknown", "not-one"):
        s = shelf([named("a")], finds=[got])
        assert await s.run(0) == "" and not s.step.found and not s.step.worked and not s.step.clicked and s.clicks == []
    s = shelf([named("a")])
    assert await s.run(0) == "" and s.step.found and s.step.worked and s.clicks == []


async def test_a_turn_for_a_host_seen_before_starts_found_so_a_control_gone_at_its_first_look_is_the_last_page_and_otherwise_it_is_not_known(shelf):
    s = shelf([named("a")], finds=["last"])
    assert await s.run(1, found=True) == "last" and s.seen == [(True, 32)]
    assert await shelf([named("a")], finds=["unknown"]).run(1) == "unknown"
    assert await shelf([named("a")], finds=["not-one"]).run(1) == "not-one"


async def test_a_control_that_is_another_element_at_the_second_look_is_not_clicked_and_nor_is_one_that_is_gone_or_a_page_that_is_not_clean(shelf):
    s = shelf([named("a")], [named("b")])
    s.finds = [Spot(Button(s)), Spot(Button(s)), Spot(Button(s))]
    assert await s.run(1) == "not-one" and s.clicks == [] and not s.step.clicked
    s = shelf([named("a")], [named("b")], finds=[Spot(Button(None)), "last"])
    assert await s.run(1) == "last" and s.clicks == []
    s = shelf([named("a")], [named("b")])
    assert await s.run(1, clean=lambda: False) == "stopped" and s.clicks == [] and not s.step.clicked


async def test_a_page_that_has_left_the_lists_address_before_a_click_is_stopped_and_so_is_one_that_leaves_while_the_proof_waits(shelf):
    s = shelf([named("a")], [named("b")], [named("c")])
    s.on_click = lambda shelf: setattr(shelf.page, "url", LIST + "#older")
    assert await s.run(2) == "stopped" and len(s.clicks) == 1
    s = shelf([named("a")], [named("b")])
    state = iter([True, True, False])
    assert await s.run(1, clean=lambda: next(state, False)) == "stopped" and len(s.clicks) == 1


async def test_the_proof_waits_for_two_equal_reads_that_are_not_the_page_before_and_is_slow_when_none_comes(shelf):
    s = shelf([named("a", "b")], [named("a", "b"), named("c"), named("c", "d"), named("c", "d")])
    assert await s.run(1) == "" and s.clock == 2.0
    s = shelf([named("a", "b")], [named("a", "b")])
    assert await s.run(1) == "slow" and s.clock == browser_expand.TURN_S + 0.0 and len(s.clicks) == 1
    s = shelf([named("a", "b")], [named("c")])
    assert await s.run(1, until=0.5) == "slow"
    s = shelf([named("a", "b")], [()])
    assert await s.run(1) == "slow"


async def test_a_page_that_shows_a_page_it_showed_before_is_not_a_page(shelf):
    s = shelf([named("a", "b")], [named("c", "d")], [named("a", "b")])
    assert await s.run(2) == "slow" and len(s.clicks) == 2


async def test_a_page_that_pushes_a_route_that_is_not_a_list_with_the_click_or_during_the_wait_is_stopped_and_so_is_one_that_does_it_before_the_second_click(shelf):
    for where in ("/x", "?x=1"):
        s = shelf([named("a")], [named("b")])
        s.on_click = lambda shelf, where=where: setattr(shelf.page, "url", LIST + where)
        assert await s.run(1) == "stopped" and s.clicks and not s.step.worked


async def test_a_second_control_that_drew_after_the_first_look_is_counted_before_the_click_and_nothing_is_clicked(shelf):
    s = shelf([named("a")], [named("b")])
    s.matches = 2
    assert await s.run(1) == "not-one" and s.clicks == [] and not s.step.clicked


@pytest.mark.parametrize("fault", ["inside", "busy"])
async def test_the_element_about_to_be_clicked_is_checked_again_just_before_the_click_and_not_clicked_when_it_is_inside_or_something_is_ticked(shelf, fault):
    s = shelf([named("a")], [named("b")])
    setattr(s, fault, True)
    assert await s.run(1) == "not-one" and s.clicks == [] and not s.step.clicked and not s.step.worked


async def test_a_turn_that_ended_slow_stopped_or_as_a_repeat_adds_nothing_to_what_was_seen_and_one_that_proved_its_page_does(shelf):
    for pages, want in [([[named("a")], [named("a")]], "slow"), ([[named("a")], [named("b")], [named("a")]], "slow")]:
        s = shelf(*pages)
        assert await s.run(len(pages) - 1) == want and not s.step.worked and s.step.found
    s = shelf([named("a")], [named("b")])
    assert await s.run(1) == "" and s.step.worked


async def test_an_error_of_the_browser_while_turning_is_slow_and_while_looking_once_is_nothing(shelf):
    s = shelf([named("a")], [named("b")])
    s.on_click = lambda shelf: (_ for _ in ()).throw(FakeError("detached"))
    assert await s.run(1) == "slow" and s.step.clicked
    s = shelf([named("a")])
    s.finds = [Spot(None)]

    async def broken(timeout=None):
        raise FakeError("detached")

    s.finds[0].element_handle = broken
    assert await s.run(0) == ""


# --- numbers ---------------------------------------------------------------------------------------------------

def test_the_clicks_of_a_run_are_reserved_up_to_fifty_and_a_reservation_that_did_not_click_goes_back():
    n = Numbers(SITES)
    assert n.reserve(49) and n.reserve(1) and not n.reserve(1) and n.clicks == 50 and n.reserve(0)
    n.turns = 3
    n.refund(4, 1)
    assert (n.turns, n.clicks) == (2, 46)
    n.refund(turns=1)
    assert (n.turns, n.clicks) == (1, 46)
    n.refund(clicks=6)
    assert (n.turns, n.clicks) == (1, 40)
    n.refund()
    assert (n.turns, n.clicks) == (1, 40)
    n.sight("calendar.example")
    assert n.usable == {"calendar.example"}


async def test_the_proof_that_rows_are_another_page_is_kept(book):
    await book.show("a", "b")
    assert book.numbers.proved(LIST, ()) == NO_ROWS
    assert book.numbers.proved(LIST, book.rows) == NO_NEXT
    assert book.numbers.proved(LIST, named("x", "y")) is None


def test_the_lines_for_a_page_that_is_not_one_say_it_may_end_and_ask_why_and_not_to_retry():
    assert all(line.endswith("Do not retry in this turn.") and "may end here" in line and "does not turn this list, and why you think so" in line for line in (NO_NEXT, NO_ROWS))
    assert "{n}" in NO_CLICKS and "50 times" in NO_CLICKS.format(n=50)
    assert turn_line("last", SITE, "h").count("probably") == 1 and turn_line("nothing", SITE, "h") is None
    assert 'named "Show earlier items"' in turn_line("unknown", SITE, "h") and "calendar.example" in turn_line("slow", SITE, "calendar.example")


# --- what the sign-in's modules may do ----------------------------------------------------------------

MODULES = tuple(sorted(f.stem for f in SRC.glob("browser_*.py") if f.stem != "browser_session"))
BANNED_CALLS = {"type", "fill", "hover", "dblclick", "tap", "dispatch_event", "check", "uncheck", "set_checked", "focus", "select_option", "drag_to",
                "set_input_files", "press_sequentially", "clear", "drag_and_drop", "select_text", "down", "up", "request"}
BANNED_SCRIPT = ("click(", "dispatchEvent", ".focus(", "prototype.click", ".submit", "KeyboardEvent")
KEYS = {"archive_key", "menu_key"}


def trees():
    return {name: ast.parse((SRC / f"{name}.py").read_text()) for name in MODULES}


def calls(tree, attr: str):
    return [(owner.name, n.lineno) for owner in ast.walk(tree) if isinstance(owner, ast.FunctionDef | ast.AsyncFunctionDef)
            for n in ast.walk(owner) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == attr]


def test_a_click_is_made_in_exactly_one_function_on_one_line_and_the_opening_the_turn_and_the_moving_go_through_it():
    found = [(name, *call) for name, tree in trees().items() for call in calls(tree, "click")]
    assert {(name, fn) for name, fn, _ in found} == {("browser_expand", "click_once")} and len({line for *_, line in found}) == 1
    for module, owner, through in (("browser_expand", "Opening", "click_once"), ("browser_expand", "Turn", "click_once"),
                                   ("browser_move", "Moving", "_ticked"), ("browser_move", "Checking", "_ticked"), ("browser_move", "PuttingBack", "_select")):
        cls = next(n for n in trees()[module].body if isinstance(n, ast.ClassDef) and n.name == owner)
        assert any(isinstance(n, ast.Name) and n.id == through for n in ast.walk(cls)), owner
    select = next(n for n in trees()["browser_move"].body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_select")
    ticked = next(n for n in trees()["browser_move"].body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_ticked")
    assert any(isinstance(n, ast.Name) and n.id == "_select" for n in ast.walk(ticked))
    assert any(isinstance(n, ast.Name) and n.id == "click_once" for n in ast.walk(select))
    tree = trees()["browser_expand"]
    once = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "click_once")
    assert [a.attr for a in ast.walk(once) if isinstance(a, ast.Attribute) and a.attr == "click"] == ["click"]
    look = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "_look")
    assert any(isinstance(n, ast.Attribute) and n.attr == "element_handle" for n in ast.walk(look))


def test_a_key_is_pressed_in_exactly_one_function_and_only_a_key_the_entry_names_for_the_move_or_enter_or_escape():
    found = [(name, fn) for name, tree in trees().items() for fn, _ in calls(tree, "press")]
    assert found == [("browser_move", "_key")]
    tree = trees()["browser_move"]
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_key"):
        arg = call.args[1]
        chain = isinstance(arg, ast.Attribute) and arg.attr in KEYS and isinstance(arg.value, ast.Attribute) and arg.value.attr == "move"
        assert chain or (isinstance(arg, ast.Name) and arg.id in {"CHOOSE", "CLOSE"}), ast.unparse(call)
    fixed = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id in {"CHOOSE", "CLOSE"}
             and isinstance(n.value, ast.Constant)}
    assert set(fixed.values()) <= {"Enter", "Escape"} and len(fixed) == len({t for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
                                                                           if isinstance(t, ast.Name) and t.id in {"CHOOSE", "CLOSE"}})
    assert [fn for t in trees().values() for fn, _ in calls(t, "insert_text")] == ["_menu"]
    menu = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "_menu")
    texts = [n for n in ast.walk(menu) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "insert_text"]
    assert [[a.id for a in n.args] for n in texts] == [["place"]]


def test_nothing_types_fills_hovers_taps_or_dispatches_an_event_and_the_pointer_only_moves_and_wheels_in_the_tool_and_only_the_move_module_has_a_keyboard():
    for name, tree in trees().items():
        attributes = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                      and not (isinstance(n.func.value, ast.Name) and n.func.value.id == "netguard")}
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        pointer = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "mouse"}
        assert not attributes & BANNED_CALLS, name
        assert ("keyboard" in names) is (name == "browser_move"), name
        assert pointer <= {"move", "wheel"} and (not pointer or name == "browser_tool"), name


def test_no_string_in_the_sign_in_path_clicks_dispatches_focuses_submits_or_makes_a_key_event():
    for name, tree in trees().items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any(w in node.value for w in BANNED_SCRIPT), (name, node.value[:40])


def test_no_module_imports_what_clicks_or_presses_into_the_visit():
    clicking = {f.stem for f in SRC.glob("*.py") if calls(ast.parse(f.read_text()), "click") or calls(ast.parse(f.read_text()), "press")}
    imported = {a.name.rsplit(".", 1)[-1] for n in ast.walk(trees()["browser_signin"]) if isinstance(n, ast.Import) for a in n.names}
    imported |= {(n.module or "").rsplit(".", 1)[-1] for n in ast.walk(trees()["browser_signin"]) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(trees()["browser_signin"]) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert {"browser_expand", "browser_move"} <= clicking and not clicking & imported


def test_the_event_says_whether_a_click_was_asked_for_and_a_read_never_does():
    assert SignInRead(sign_in="g", agent="a", host="h", outcome="ok").clicked is False
    assert SignInRead(sign_in="g", agent="a", host="h", outcome="failed", clicked=True).model_dump()["clicked"] is True
    assert partial(SignInRead, sign_in="g", agent="a", host="h", outcome="ok")(clicked=True).clicked is True


def test_the_docs_say_an_opened_mail_is_marked_read_and_security_says_what_the_click_is_and_the_docs_that_it_can_be_seen():
    repo = Path(__file__).parents[2]
    docs, security = (repo / "docs" / "plugins" / "browser.md").read_text(), (repo / "SECURITY.md").read_text()
    assert docs.count("marked read") >= 2 and "expand_email" in docs and "is then marked read" not in docs
    assert "The provider may then mark the mail read." in docs
    assert "clicks the one link of a row" in security
    assert all(w in docs for w in ("may be marked read", "which rows it opens is seen by the site"))


# --- a list's address that carries the fragment the site shows for it --------------------------------------------

FRAG_SITES = {"calendar.example": SiteEntry(lists=["/calendar/a/0/day#box"], older=OLDER)}
FRAG = entry(FRAG_SITES, "calendar.example")


async def test_a_turn_clicks_when_the_pages_address_is_the_entrys_with_its_fragment(shelf):
    s = shelf([named("a")], [named("b")])
    s.page.url = LIST + "#box"
    assert await s.run(1, site=FRAG) == "" and len(s.clicks) == 1


@pytest.mark.parametrize("url", [LIST, LIST + "#other", LIST + "#box/more", LIST + "/#boxes"])
async def test_a_turn_is_unlisted_before_its_first_click_after_its_wait_when_the_page_is_at_no_listed_address(shelf, url):
    s = shelf([named("a")], [named("b")])
    s.page.url = url
    assert await s.run(1, site=FRAG) == "unlisted" and s.clicks == [] and not s.step.clicked and s.clock >= browser_expand.TURN_S


async def test_the_wait_for_the_address_ends_at_the_visits_deadline(shelf):
    s = shelf([named("a")], [named("b")])
    assert await s.run(1, until=2.0, site=FRAG) == "unlisted" and 2.0 <= s.clock < 3.0


async def test_a_fragment_that_appears_within_the_wait_does_not_stop_the_turn(shelf):
    s = shelf([named("a")], [named("b")])

    async def late(ms):
        s.clock += ms / 1000
        if s.clock >= 1.0:
            s.page.url = LIST + "#box"

    s.page.wait_for_timeout = late
    assert await s.run(1, site=FRAG) == "" and len(s.clicks) == 1


async def test_a_site_that_changes_its_fragment_on_a_turn_is_stopped_at_its_first_turn_and_not_unlisted(shelf):
    s = shelf([named("a")], [named("b")], [named("c")])
    s.page.url = LIST + "#box"
    s.on_click = lambda shelf: setattr(shelf.page, "url", LIST + "#box/p2")
    assert await s.run(2, site=FRAG) == "stopped" and len(s.clicks) == 1


async def test_a_control_that_is_not_usable_is_told_before_the_address_is_compared(shelf):
    s = shelf([named("a")], finds=["last"])
    s.page.url = LIST + "#other"
    assert await s.run(1, site=FRAG) == "last" and s.clock == 0.0


def test_numbers_takes_the_plain_path_of_an_entry_that_has_a_fragment_and_tells_the_model_the_plain_addresses():
    n = Numbers(FRAG_SITES)
    assert isinstance(n.step(LIST, 1), Turn) and isinstance(n.step(LIST + "/", 1), Turn) and n.step(LIST + "#box", 1) is None
    n.keys, n.page = {LIST: {1: frozenset({"x"})}}, {LIST: 1}
    assert n.turn(LIST) == 2
    assert n.turn(LIST + "#box")[0] == NO_WHERE.format(at=LIST) and n.turn(LIST.replace("/day", "/week"))[0] == NO_WHERE.format(at=LIST)


def test_two_lists_of_one_entry_that_differ_only_by_fragment_are_one_list_for_the_model_and_share_the_page_number():
    n = Numbers({"calendar.example": SiteEntry(lists=["/calendar/a/0/day#a", "/calendar/a/0/day#b"], older=OLDER)})
    assert isinstance(n.step(LIST, 1), Turn) and n.on(LIST) == n.on(LIST + "/") == 1
    n.page[LIST] = 3
    assert n.on(LIST + "/") == 3


async def test_expand_email_for_a_row_of_page_two_of_an_entry_with_a_fragment_replays_the_click(book):
    book.numbers.sites = FRAG_SITES
    await book.show("a", "b")
    n = next(iter(book.numbers.row))
    url, _, key = book.numbers.row[n]
    book.numbers.row[n] = (url, 2, key)

    async def opening(step):
        step.turn.clicked = True
        return Outcome("failed", why="moved")

    book.visit = opening
    got = await book.expand.run(n=n)
    assert got.error == MOVED_LATER.format(page=2) and book.calls[-1][1].turn.count == 1 and book.calls[-1][1].turn.site == FRAG


async def test_the_tool_description_names_the_plain_address_of_an_entry_that_has_a_fragment(desk):
    info = desk.make(AccountReadTool, Numbers(FRAG_SITES)).info()
    assert browser_signin.PAGING.format(n=5, at=LIST) in info.description and "#box" not in info.description


def test_the_docs_say_an_address_carries_its_fragment_and_where_to_look_when_a_turn_stops_before_its_first_click():
    docs = (Path(__file__).parents[2] / "docs" / "plugins" / "browser.md").read_text()
    assert ("Each address is the list's path as the address bar shows it once the list has loaded, with its # fragment if it has one: letters, digits and "
            ". _ ~ - between slashes, at most 80 characters with the fragment, and up to four of them; never a ? part.") in docs
    assert ("If a page turn stops before its first click, compare the entry's list address with the address bar once the list has loaded: a # part the "
            "site adds must be in the entry.") in docs


def test_the_check_and_its_helpers_name_neither_the_choose_key_nor_the_archive_key_nor_the_typed_text_nor_the_record():
    tree = trees()["browser_move"]
    parts = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef | ast.AsyncFunctionDef | ast.FunctionDef) and n.name in {"Checking", "_open", "_ticked"}]
    assert {p.name for p in parts} == {"Checking", "_open", "_ticked"}
    for part in parts:
        names = {n.id for n in ast.walk(part) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(part) if isinstance(n, ast.Attribute)}
        assert not names & {"CHOOSE", "archive_key", "insert_text", "open_move", "close_move", "back_move", "edit_move"}, part.name
