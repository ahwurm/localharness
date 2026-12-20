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
    CLICKED, MOVED, MOVED_LATER, NOT_ALLOWED, NOT_SHOWN, SHUT, TOO_MANY, ExpandEmailTool, Numbers, Opening)
from localharness.tools.builtin.browser_pages import NO_LEAVE, NO_MORE, NO_NEXT, NO_PAGING, NO_ROWS, NO_WHERE, NOT_READ, SITES
from localharness.tools.builtin.browser_rows import Row, row_key
from localharness.tools.builtin.browser_signin import AccountReadTool, Outcome
from localharness.tools.builtin.browser_tool import Rendered
from localharness.tools.builtin.web_tool import UNTRUSTED_BANNER
from localharness.tools.registry import _build_validator_model
from tests.unit.test_browser_signin import (  # noqa: F401  (cfg and world are fixtures)
    SIGNED_OUT, URL, FakeError, FakePage, FakeRequest, FakeRoute, cfg, make_grant, saved, world)
from tests.unit.test_browser_pages import PAGED
from tests.unit.test_browser_withhold import CODE, Judge, listing, mail
from tests.unit.test_gate_own_cli import MODES, SETTINGS, make_ctx

AGENT = "calendar-reader"
OTHER = "https://calendar.google.com/calendar/u/0/r/month"
SECOND = "https://calendar.google.com/calendar/u/0/r/week"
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
    d = SimpleNamespace(folder=folder, sent=[], calls=[], text=text, rows=pairs(rows), script=None, judge=Judge(), numbers=Numbers(),
                        opened=Outcome("ok", "the opened mail", rows=(Row("a line of the mail", False),)))

    async def publish(event):
        d.sent.append(event)

    async def fake(grant, url, profile, sandbox=True, deadline=float("inf"), step=None):
        with pytest.raises(LockHeld):
            bg.lock(folder)
        d.calls.append((url, step))
        if step is None:
            return Outcome("ok", d.text, rows=d.rows)
        step.clicked = True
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
    ctx = SimpleNamespace(config=SimpleNamespace(sandbox=False), bus=EventBus(), paths=SimpleNamespace(global_config_dir=cfg),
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
    assert first[0]._numbers is not second[0]._numbers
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
    other = desk.make(ExpandEmailTool, Numbers())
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
    desk.set(expand=True, sites=("calendar.google.com/other",))
    assert (await desk.expand.run(n=n)).error == line
    (desk.folder / "grant.json").unlink()
    assert (await desk.expand.run(n="no")).error == line
    assert [(e.outcome, e.host) for e in desk.sent] == [("refused-url", "calendar.google.com")] * 3 + [("refused-url", "")]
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
        (Outcome("failed", place="calendar.google.com/elsewhere"), False, "expand_email left the listed pages and returned nothing."),
        (Outcome("failed"), False, "expand_email could not load the page. Do not retry in this turn."),
        (Outcome("in-use"), False, browser_signin.IN_USE.format(name="google")),
    ]
    for outcome, click, line in cases:
        async def script(step, click=click):
            step.clicked = click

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
        step.clicked = True
        await asyncio.sleep(30)

    async def stuck_before(step):
        step.clicked = False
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
        step.clicked = True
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
        step.clicked = True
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
        step.clicked = False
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
            step.clicked = False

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
        desk.set(sites=("calendar.google.com/calendar", "ssl.gstatic.com/x"))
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
    page.url = "https://calendar.google.com/elsewhere"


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
    assert stage.log == ["read", "rest", "rows", "link", "scroll", "link", "row", "role", "href", "click", "wait", "wait", "read", "rest", "rows"]
    assert stage.scrolls == [5000] and stage.clicks == [5000] and stage.asked == [(0, ROW)] * 2 and stage.sized == 3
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
    ([Link(None), Link(None)], [5000]),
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
    assert (got.kind, got.why, got.text) == ("failed", "shut", "") and not step.clicked and stage.scrolls == [5000]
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
    sent, table = [], Numbers()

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
    assert browser_expand._says(step, 1, Outcome("failed", why="shut")) == CLICKED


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


# --- the pages of a list --------------------------------------------------------------------------

LIST = "https://calendar.google.com/calendar/u/0/r/day"


BOOK = PAGED._replace(lists=re.compile(r"https://calendar\.google\.com/calendar/u/[0-9]+/r/day/?"), fragment="#p{n}",
                      at="https://calendar.google.com/calendar/u/<n>/r/day")


def page_text(first: int, count: int = 12) -> tuple[str, tuple[Row, ...]]:
    mails = [mail(n, "notes from the call") for n in range(first, first + count)]
    return "\n".join(["Inbox", *(line for m in mails for line in ["", *m]), "", "Footer"]), pairs(tuple("\n" + "\t\n".join(m) + "\n" for m in mails))


@pytest.fixture
def book(desk, monkeypatch):
    """A reader over a site that pages: page n holds twelve mails of its own, and every address loaded is kept."""
    monkeypatch.setitem(SITES, "calendar.google.com", BOOK)
    desk.loaded, desk.shelf, desk.moved, desk.fails = [], lambda n: page_text(100 * (n - 1)), False, None

    async def fake(grant, url, profile, sandbox=True, deadline=float("inf"), step=None):
        with pytest.raises(LockHeld):
            bg.lock(desk.folder)
        desk.loaded.append(url)
        if desk.fails:
            raise desk.fails
        text, rows = desk.shelf(int(url.partition("#p")[2] or 1))
        if step is None:
            return Outcome("ok", text, rows=rows)
        if desk.moved:
            return Outcome("failed", why="moved")
        step.clicked = True
        return desk.opened

    monkeypatch.setattr(browser_signin, "read_through", fake)
    return desk


def event_rows(d) -> list[tuple[str, bool]]:
    return [(e.outcome, e.clicked) for e in d.sent]


async def test_the_schema_has_next_page_for_a_reader_with_expand_on_a_host_with_an_entry_and_for_no_other(book):
    info = book.read.info()
    assert info.parameters["properties"]["next_page"] == {"type": "boolean", "default": False, "description": "true to read the page after the one "
                                                          "you last read at this address, from its top. start_index is ignored with it."}
    assert info.parameters["required"] == ["url"] and "next_page=true" in info.description
    assert info.description.endswith(" A row you can open with expand_email begins with its number, as [n].")
    assert f"at most {bg.PAGE_CALLS} times in a run" in info.description and BOOK.at in info.description
    plain = book.make(AccountReadTool, None).info()
    assert "next_page" not in plain.parameters["properties"] and "next_page" not in plain.description
    book.set(expand=False)
    assert "next_page" not in book.read.info().parameters["properties"] and "next_page" not in book.read.info().description


async def test_a_reader_whose_sites_have_no_entry_has_the_schema_it_had_and_is_told_no_further_page_if_it_asks_anyway(desk):
    assert tuple(desk.read.info().parameters["properties"]) == ("url", "max_chars", "start_index") and "next_page" not in desk.read.info().description
    await shown(desk)
    got = await desk.read.run(url=URL, next_page=True)
    assert (got.success, got.error) == (False, NO_PAGING) and [u for u, _ in desk.calls] == [URL]
    assert desk.numbers.turns == 0 and event_rows(desk)[-1] == ("refused-url", False)


async def test_next_page_reads_the_page_after_the_one_last_read_from_its_top_and_numbers_its_rows(book):
    one = await shown(book)
    two = await book.read.run(url=LIST, max_chars=20000, next_page=True)
    assert two.success and book.loaded == [LIST, LIST + "#p2"] and two.metadata["page"] == 2 and "#" not in two.metadata["url"]
    assert two.output.index("Subject 100") < two.output.index("Subject 111") and "[page 2, chars 0-" in two.output.splitlines()[-1]
    nums = numbered(two.output)
    assert sorted(nums) == list(range(100, 112)) and not set(nums.values()) & set(one.values()) and set(one.values()) <= book.numbers.live
    three = await book.read.run(url=LIST, max_chars=500, next_page=True, start_index=5000)
    assert three.success and book.loaded[-1] == LIST + "#p3" and three.metadata["start_index"] == 0 and "Subject 200" in three.output
    assert "[page 3, chars 0-" in three.output.splitlines()[-1] and three.output.splitlines()[-1].endswith("for the next window of page 3]")
    assert all("#" not in e.host for e in book.sent) and all("#" not in u for u, *_ in book.numbers.of) and all("#" not in a for a in book.numbers.keys)
    assert event_rows(book) == [("ok", False)] * 3


async def test_a_later_window_of_a_page_is_one_more_load_of_its_address_and_a_plain_read_goes_back_to_page_one(book):
    await shown(book)
    first = await book.read.run(url=LIST, max_chars=500, next_page=True)
    again = await book.read.run(url=LIST, max_chars=500, start_index=first.metadata["next_start_index"])
    assert book.loaded == [LIST, LIST + "#p2", LIST + "#p2"] and again.metadata["page"] == 2 and "[page 2, chars" in again.output.splitlines()[-1]
    assert book.numbers.turns == 1 and "Subject 10" in again.output
    await book.read.run(url=LIST, max_chars=20000, next_page=True)
    plain = await book.read.run(url=LIST, max_chars=20000)
    assert book.loaded[-1] == LIST and plain.metadata["page"] == 1 and "[page" not in plain.output and book.numbers.keys[LIST].keys() == {1}
    assert (await book.read.run(url=LIST, max_chars=20000, next_page=True)).metadata["page"] == 2


async def test_the_sixth_next_page_is_refused_with_the_number_of_the_constant_and_publishes_nothing(book):
    await shown(book)
    for n in range(2, 2 + bg.PAGE_CALLS):
        assert (await book.read.run(url=LIST, max_chars=20000, next_page=True)).metadata["page"] == n
    sent, loads = len(book.sent), len(book.loaded)
    got = await book.read.run(url=LIST, max_chars=20000, next_page=True)
    assert got.error == NO_MORE.format(n=5) and len(book.sent) == sent and len(book.loaded) == loads and book.numbers.turns == 5
    book.numbers.spare()
    assert book.numbers.turns == 4 and (await book.read.run(url=LIST, max_chars=20000, next_page=True)).success is True


async def test_the_line_of_a_refused_page_holds_the_constant_as_it_is_now(book, monkeypatch):
    monkeypatch.setattr(bg, "PAGE_CALLS", 2)
    await shown(book)
    for _ in range(2):
        assert (await book.read.run(url=LIST, max_chars=20000, next_page=True)).success
    assert (await book.read.run(url=LIST, max_chars=20000, next_page=True)).error == NO_MORE.format(n=2)


@pytest.mark.parametrize("tail", ["#inbox/p9", "?a=1", "/%23p9"])
async def test_a_page_turn_with_an_address_that_holds_a_fragment_or_query_is_refused_before_any_address_is_built(book, tail):
    await shown(book)
    got = await book.read.run(url=LIST + tail, next_page=True)
    assert got.error_type == "validation_error" and book.loaded == [LIST] and book.numbers.turns == 0


async def test_two_next_page_calls_at_once_with_four_counted_let_one_through_and_refuse_the_other(book):
    await shown(book)
    book.numbers.turns = 4
    a, b = await asyncio.gather(*(book.read.run(url=LIST, max_chars=20000, next_page=True) for _ in range(2)))
    assert sorted([a.success, b.success]) == [False, True] and NO_MORE.format(n=5) in (a.error, b.error)
    assert book.numbers.turns == 5


async def test_a_refusal_before_the_count_spends_none_of_the_five_and_each_has_its_event_but_the_grant_gone(book):
    unread = await book.read.run(url=LIST, next_page=True)
    assert (unread.error, unread.error_type) == (NOT_READ, "validation_error")
    await shown(book)
    elsewhere = await book.read.run(url=LIST.replace("/day", "/week"), next_page=True)
    assert elsewhere.error == NO_WHERE.format(at=BOOK.at) and book.numbers.turns == 0 and book.loaded == [LIST]
    unread_elsewhere = await book.read.run(url="https://calendar.google.com/other", next_page=True)
    assert unread_elsewhere.error == NOT_ALLOWED_URL(book)
    assert [r for r in event_rows(book)] == [("refused-url", False), ("ok", False), ("refused-url", False), ("refused-url", False)]
    book.set(expand=False)
    refused = await book.read.run(url=LIST, next_page=True)
    assert refused.error == NO_LEAVE.format(name="google") and event_rows(book)[-1] == ("refused-url", False)
    n, loads = len(book.sent), len(book.loaded)
    book.folder.joinpath("grant.json").unlink()
    gone = await book.read.run(url=LIST, next_page=True)
    assert gone.error == browser_signin.GONE.format(name="google") and len(book.sent) == n and len(book.loaded) == loads


def NOT_ALLOWED_URL(d) -> str:
    return browser_signin.NOT_PLAIN.format(sites=", ".join(bg.read_grant(d.folder, AGENT).sites))


async def test_a_reader_with_no_table_that_sends_next_page_is_told_it_may_not(book):
    got = await book.make(AccountReadTool, None).run(url=LIST, next_page=True)
    assert got.error == NO_LEAVE.format(name="google") and event_rows(book) == [("refused-url", False)] and book.loaded == []


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, "", [], 2])
async def test_next_page_that_is_not_a_boolean_is_a_validation_error_and_counts_nothing(book, value):
    await shown(book)
    got = await book.read.run(url=LIST, next_page=value)
    assert (got.success, got.error_type) == (False, "validation_error") and book.numbers.turns == 0 and book.loaded == [LIST]


async def test_a_list_read_at_one_spelling_is_paged_at_the_other_and_its_numbers_stay_on_the_address_given(book):
    for read, page in ((LIST + "/", LIST), (LIST, LIST + "/")):
        book.numbers.keys.clear(), book.numbers.page.clear()
        book.numbers.turns = 0
        await book.read.run(url=read, max_chars=20000)
        got = await book.read.run(url=page, max_chars=20000, next_page=True)
        assert got.success and book.loaded[-1] == page + "#p2" and got.metadata["page"] == 2
    assert {u for u, *_ in book.numbers.of} == {LIST, LIST + "/"}


async def test_page_one_shown_as_page_three_is_no_next_and_changes_nothing(book):
    await shown(book)
    await book.read.run(url=LIST, max_chars=20000, next_page=True)
    before = (dict(book.numbers.keys[LIST]), book.numbers.page[LIST], len(book.numbers.of))
    book.shelf = lambda n: page_text(0)
    got = await book.read.run(url=LIST, max_chars=20000, next_page=True)
    assert got.error == NO_NEXT and (dict(book.numbers.keys[LIST]), book.numbers.page[LIST], len(book.numbers.of)) == before
    assert book.numbers.turns == 2 and event_rows(book)[-1] == ("ok", False) and book.last()["decided"]["outcome"] == "ok"


async def test_a_site_that_ignores_the_fragment_is_no_next_a_page_with_one_shared_row_is_a_page_and_one_with_no_rows_is_no_rows(book):
    book.shelf = lambda n: page_text(0)
    await shown(book)
    assert (await book.read.run(url=LIST, next_page=True)).error == NO_NEXT
    book.shelf = lambda n: page_text(11, 12)
    assert (await book.read.run(url=LIST, next_page=True)).success
    book.shelf = lambda n: ("a page", ())
    assert (await book.read.run(url=LIST, next_page=True)).error == NO_ROWS
    assert book.numbers.page[LIST] == 2 and book.numbers.turns == 3


async def test_a_page_of_menu_rows_is_no_rows_though_it_shares_them_with_a_full_page(book):
    menu = pairs(("Inbox", "Sent", "Drafts"), opens=False)
    text, rows = page_text(0, 50)
    book.shelf = lambda n: (text, (*menu, *rows)) if n == 1 else ("menus", menu)
    await shown(book)
    assert (await book.read.run(url=LIST, next_page=True)).error == NO_ROWS


async def test_page_one_with_no_row_that_opens_is_skipped_by_the_proof(book):
    book.shelf = lambda n: ("menus", pairs(("Inbox",), opens=False)) if n == 1 else page_text(0)
    await shown(book)
    got = await book.read.run(url=LIST, max_chars=20000, next_page=True)
    assert got.success and numbered(got.output)


async def test_a_browser_refused_from_the_launch_inside_the_lock_is_given_back_and_the_same_page_is_read_next(book):
    await shown(book)
    book.fails = bg.BrowserRefused("no browser")
    got = await book.read.run(url=LIST, next_page=True)
    assert not got.success and book.numbers.turns == 0 and event_rows(book)[-1] == ("failed", False)
    book.fails = None
    assert (await book.read.run(url=LIST, next_page=True)).metadata["page"] == 2


async def test_a_browser_refused_before_the_lock_a_lock_held_a_sign_in_gone_and_a_grant_changed_give_the_call_back(book, monkeypatch):
    await shown(book)
    for fault in ("trusted_browser", "lock", "gone", "changed"):
        with monkeypatch.context() as m:
            if fault == "trusted_browser":
                m.setattr(bg, "trusted_browser", lambda *a: (_ for _ in ()).throw(bg.BrowserRefused("no")))
            elif fault == "lock":
                m.setattr(bg, "lock", lambda f: (_ for _ in ()).throw(LockHeld('1')))
            elif fault == "gone":
                m.setattr(bg, "lock", lambda f: (_ for _ in ()).throw(FileNotFoundError()))
            else:
                real, calls = bg.read_grant, []

                def once(*a):
                    calls.append(1)
                    got = real(*a)
                    return got if len(calls) != 2 else dataclasses.replace(got, withhold="x")

                m.setattr(bg, "read_grant", once)
            assert not (await book.read.run(url=LIST, next_page=True)).success
        assert book.numbers.turns == 0 and book.loaded == [LIST], fault


@pytest.mark.parametrize("out", [Outcome("failed"), Outcome("lapsed"), Outcome("in-use")])
async def test_a_visit_that_reached_the_browser_is_counted_whether_it_failed_lapsed_or_found_the_profile_in_use(book, monkeypatch, out):
    await shown(book)

    async def fake(*a, **k):
        return out

    monkeypatch.setattr(browser_signin, "read_through", fake)
    assert not (await book.read.run(url=LIST, next_page=True)).success and book.numbers.turns == 1


async def test_a_visit_that_timed_out_is_counted(book, monkeypatch):
    await shown(book)

    async def slow(*a, **k):
        raise TimeoutError

    monkeypatch.setattr(browser_signin, "read_through", slow)
    assert not (await book.read.run(url=LIST, next_page=True)).success and book.numbers.turns == 1


async def test_a_row_of_page_two_opens_by_loading_page_two_and_a_row_of_page_one_loads_no_fragment(book):
    one = await shown(book)
    await book.read.run(url=LIST, max_chars=20000, next_page=True)
    n2 = next(n for (u, p, k), n in book.numbers.of.items() if p == 2)
    got = await book.expand.run(n=n2)
    assert got.success and book.loaded[-1] == LIST + "#p2" and got.metadata["page"] == 2 and event_rows(book)[-1] == ("ok", True)
    assert (await book.expand.run(n=next(iter(one.values())))).success and book.loaded[-1] == LIST


async def test_the_same_mail_text_on_two_pages_has_two_numbers_and_each_opens_on_its_own_page(book):
    book.shelf = lambda n: page_text(0)
    await shown(book)
    book.shelf = lambda n: page_text(0)
    book.numbers.keys[LIST][1] = frozenset()
    await book.read.run(url=LIST, max_chars=20000, next_page=True)
    ones = {n for (u, p, k), n in book.numbers.of.items() if p == 1}
    twos = {n for (u, p, k), n in book.numbers.of.items() if p == 2}
    assert len(ones) == len(twos) == 12 and not ones & twos
    await book.expand.run(n=min(twos))
    await book.expand.run(n=min(ones))
    assert book.loaded[-2:] == [LIST + "#p2", LIST]


async def test_a_row_that_moved_on_page_one_says_read_again_and_one_on_a_later_page_says_which_page_and_nothing_is_clicked(book):
    one = await shown(book)
    await book.read.run(url=LIST, max_chars=20000, next_page=True)
    n2 = next(n for (u, p, k), n in book.numbers.of.items() if p == 2)
    book.moved = True
    assert (await book.expand.run(n=next(iter(one.values())))).error == MOVED
    got = await book.expand.run(n=n2)
    assert got.error == MOVED_LATER.format(page=2) and "page 2" in got.error and "read the list again" not in got.error.lower()
    assert event_rows(book)[-2:] == [("failed", False)] * 2


async def test_a_number_whose_address_has_no_page_is_moved_with_no_visit(book):
    await shown(book)
    n = next(iter(book.numbers.row))
    book.numbers.row[n] = (LIST.replace("/day", "/week"), 2, book.numbers.row[n][2])
    loads = len(book.loaded)
    assert (await book.expand.run(n=n)).error == MOVED and len(book.loaded) == loads


# --- what the sign-in's modules may do ----------------------------------------------------------------

MODULES = ("browser_signin", "browser_rows", "browser_withhold", "browser_expand", "browser_pages")
BANNED_CALLS = {"type", "press", "fill", "hover", "dblclick", "tap"}


def trees():
    return {name: ast.parse((SRC / f"{name}.py").read_text()) for name in MODULES}


def test_the_only_call_of_click_is_the_one_in_the_openings_one_function():
    found = []
    for name, tree in trees().items():
        for owner in ast.walk(tree):
            if isinstance(owner, ast.FunctionDef | ast.AsyncFunctionDef):
                found += [(name, owner.name, n.lineno) for n in ast.walk(owner) if isinstance(n, ast.Call)
                          and isinstance(n.func, ast.Attribute) and n.func.attr == "click"]
    assert sorted({(name, fn) for name, fn, _ in found}) == [("browser_expand", "__call__")]
    assert len({line for _, _, line in found}) == 1


def test_no_module_types_presses_fills_hovers_double_clicks_or_taps_and_none_uses_the_keyboard_or_the_mouse():
    for name, tree in trees().items():
        attributes = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not attributes & BANNED_CALLS and not names & {"keyboard", "mouse"}, name


def test_the_visit_does_not_import_the_module_that_clicks():
    for node in ast.walk(trees()["browser_signin"]):
        if isinstance(node, ast.Import):
            assert not any(a.name.endswith("browser_expand") for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert "browser_expand" not in (node.module or "") and all(a.name != "browser_expand" for a in node.names)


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
    assert all(w in docs for w in (", opens rows and pages", "Let mail-reader open rows and read further pages of a list on these pages? [y/N]",
                                   "A reader that you allow can open one row of a page it has read, and read further pages of a list, and get the text behind it.",
                                   "### Reading further pages of a list", MOVED_LATER.format(page=2), MOVED, "next_page=true"))
    assert "and with that `account_read` also loads a list's later pages by an address the harness builds, at most five times too" in security
    assert len(security.encode()) < 60_000
