"""A page's rows: the answer of its script, the key of a row, the link of a row, and where whole items start and end in the text."""
from __future__ import annotations

import asyncio
import json
import time

import pytest

from localharness.tools.builtin import browser_rows as br
from localharness.tools.builtin.browser_rows import (
    ITEMS_MAX, ROW_MAX, ROWS_MAX, MenuState, Row, State, box_by_ident, page_menu, box_text, ident_of, page_box, page_link, page_rows, page_state, placed, row_key, row_text, spans)
from localharness.tools.builtin.web_tool import FETCH_MAX_CHARS
from tests.unit.test_browser_withhold import NOT_BLANK, listing, mail


class Page:
    """A page that answers the script with `answer`, raises it when it is an exception, and never answers when it is `...`."""

    def __init__(self, answer, handle=None) -> None:
        self.answer, self.handle, self.asked = answer, handle, []

    async def _reply(self, arg):
        self.asked.append(arg)
        if isinstance(self.answer, BaseException):
            raise self.answer
        if self.answer is ...:
            await asyncio.Event().wait()
        return self.answer

    async def evaluate(self, expression, *arg):
        return await self._reply(arg)

    async def evaluate_handle(self, expression, *arg):
        await self._reply(arg)
        return self.handle


class Handle:
    def __init__(self, element) -> None:
        self.element = element

    def as_element(self):
        return None if isinstance(self.element, str) else self.element

    async def json_value(self):
        return self.element


def items(text, rows, end):
    return [(s.start, s.end) for s in placed(text, rows, end)]


def window(text, rows, start, size):
    return [(s.start, s.end) for s in spans(text, rows, start, size)]


def rows_json(*rows) -> str:
    return json.dumps([list(r) for r in rows])


def test_a_rows_key_ignores_white_space_inside_a_line_and_blank_lines_and_nothing_else():
    key = row_key("Sender 1\nSubject  one\n10:15 AM")
    assert row_key("  Sender 1 \n\n\tSubject one\n\n10:15\u00a0AM\n") == key
    assert row_key("Sender 1\nSubject two\n10:15 AM") != key and row_key("Sender 1\nSubject one") != key
    assert row_key("a b") != row_key("ab") and len(key) == 64
    assert row_key("\ud800 lone\nsurrogate") == row_key(" \ud800   lone \n\nsurrogate")


async def test_the_pages_rows_are_its_one_text_read_as_rows_in_order(monkeypatch):
    page = Page(rows_json(("first row", True), ("second row", False), ("third\nrow", True)))
    assert await page_rows(page) == (Row("first row", True), Row("second row", False), Row("third\nrow", True))
    assert await page_rows(Page("[]")) == ()


@pytest.mark.parametrize("answer", [
    ["a row", True],
    {"rows": []},
    None,
    "not json",
    "{}",
    '[["a row", true], ["b", 1]]',
    '[["a row", "yes"]]',
    '[["a row"]]',
    '[["a row", true, 1]]',
    '[[7, true]]',
    '["a row"]',
    rows_json(("x" * (ROW_MAX + 1), True)),
    rows_json(*[("r", True)] * (ROWS_MAX + 1)),
    RuntimeError("the page's script threw"),
])
async def test_an_answer_that_is_not_the_scripts_json_of_rows_is_no_rows_at_all(answer):
    assert await page_rows(Page(answer)) == ()


async def test_the_most_rows_and_the_longest_row_are_still_rows_and_a_page_that_never_answers_is_none(monkeypatch):
    assert len(await page_rows(Page(rows_json(*[("r", False)] * ROWS_MAX)))) == ROWS_MAX
    assert await page_rows(Page(rows_json(("x" * ROW_MAX, True)))) == (Row("x" * ROW_MAX, True),)
    real = asyncio.wait_for
    monkeypatch.setattr(br.asyncio, "wait_for", lambda waited, timeout: real(waited, 0.01))
    assert await page_rows(Page(...)) == ()
    assert await page_link(Page(...), 0, "row") is None


async def test_the_link_of_a_row_is_the_element_the_page_gives_for_the_index_and_text_it_was_asked():
    link = object()
    page = Page("", Handle(link))
    assert await page_link(page, 3, "the row") is link
    assert [json.loads(a) for (a,) in page.asked] == [[3, "the row"]]


async def test_page_rows_calls_the_page_with_no_argument_and_page_link_hands_it_one_string_that_is_the_json_of_index_and_text():
    page = Page("[]")
    await page_rows(page)
    assert page.asked == [()]
    for text in ("the row", 'say "hi"\\ and \n new line', "lone \ud800 surrogate", ""):
        page = Page("", Handle(None))
        await page_link(page, 7, text)
        [(sent,)] = page.asked
        assert type(sent) is str and json.loads(sent) == [7, text]


class Around:
    def __init__(self, text, inner=None, links=1) -> None:
        self.text, self.inner, self.links = text, inner, links

    async def query_selector_all(self, selector):
        if self.inner == "all":
            raise RuntimeError("detached")
        if self.inner == "all-stuck":
            await asyncio.Event().wait()
        return [object()] * self.links

    async def inner_text(self):
        if self.inner is ...:
            await asyncio.Event().wait()
        if isinstance(self.inner, BaseException):
            raise self.inner
        return self.text


class Element:
    def __init__(self, row, error=None, attrs=None, stuck=None) -> None:
        self.row, self.error, self.asked, self.attrs, self.stuck = row, error, [], {"role": "link", "href": None, **(attrs or {})}, stuck

    async def get_attribute(self, name):
        if self.stuck == name:
            await asyncio.Event().wait()
        if isinstance(self.attrs[name], BaseException):
            raise self.attrs[name]
        return self.attrs[name]

    async def query_selector(self, selector):
        self.asked.append(selector)
        if self.error is ...:
            await asyncio.Event().wait()
        if self.error:
            raise self.error
        return self.row


async def test_row_text_gives_the_rows_text_through_query_selector_and_inner_text():
    link = Element(Around("Sender A\nSubject A"))
    assert await row_text(link) == "Sender A\nSubject A"
    assert len(link.asked) == 1 and link.asked[0].startswith("xpath=ancestor-or-self::")


@pytest.mark.parametrize("link", [
    Element(None),
    Element(None, RuntimeError("detached")),
    Element(Around("x"), ...),
    Element(Around("x", RuntimeError("detached"))),
    Element(Around("x", ...)),
    Element(Around("x", "all")),
    Element(Around("x", "all-stuck")),
    Element(Around("x"), attrs={"role": RuntimeError("detached")}),
    Element(Around("x"), attrs={"href": RuntimeError("detached")}),
    Element(Around("x"), stuck="role"),
    Element(Around("x"), stuck="href"),
    Element(Around("x", links=2)),
    Element(Around("x", links=0)),
    Element(Around("x"), attrs={"href": "/mail/x"}),
    Element(Around("x"), attrs={"role": "button"}),
    Element(Around("x"), attrs={"role": None}),
])
async def test_row_text_is_none_when_there_is_no_row_or_its_one_link_is_not_this_element_or_a_call_fails_or_times_out(link, monkeypatch):
    real = asyncio.wait_for
    monkeypatch.setattr(br.asyncio, "wait_for", lambda waited, timeout: real(waited, 0.01))
    assert await row_text(link) is None


@pytest.mark.parametrize("page", [Page("", Handle(None)), Page(RuntimeError("the page's script threw"))])
async def test_a_row_with_no_link_or_a_page_that_raises_has_no_link(page):
    assert await page_link(page, 0, "row") is None


def test_a_row_the_page_marks_is_one_item_and_every_line_is_in_exactly_one():
    text, rows = listing()
    spans = items(text, rows, len(text))
    assert [text[a:b] for a, b in spans[:3]] == ["Inbox", "Compose", "\n".join(mail(0))] and len(spans) == 15
    assert [line for a, b in spans for line in text[a:b].split("\n") if line.strip()] == NOT_BLANK.findall(text)
    assert all(b <= c for (_, b), (c, _) in zip(spans, spans[1:]))


def test_each_item_says_which_row_of_the_page_it_is_or_that_it_is_a_line():
    text, rows = listing(6)
    wanted = (*rows[:2], "nowhere\non the page", *rows[2:5])
    got = placed(text, wanted, len(text))
    assert [(text[s.start:s.end], s.row) for s in got if s.row is not None] == [
        ("\n".join(mail(n)), i) for i, n in ((0, 0), (1, 1), (3, 2), (4, 3), (5, 4))]
    assert [s.row for s in got[:2]] == [None, None]


def test_two_rows_of_the_same_text_are_both_rows_and_the_rows_between_keep_theirs():
    text, rows = listing(6)
    text = text.replace("\n".join(mail(4)), "\n".join(mail(1)))
    spans = items(text, (*rows[:4], rows[1], rows[5]), len(text))
    assert [text[a:b] for a, b in spans if "\n" in text[a:b]] == ["\n".join(mail(n)) for n in (0, 1, 2, 3, 1, 5)]


def test_a_row_that_is_not_placed_costs_only_its_grouping():
    text, rows = listing(4)
    lines = [(m.start(), m.end()) for m in NOT_BLANK.finditer(text)]
    assert items(text, ("nowhere\non the page", " \n "), len(text)) == lines
    wide = "\n".join(["a" * 900, "b" * 900, "c" * 900])
    assert items(wide, (wide,), len(wide)) == [(m.start(), m.end()) for m in NOT_BLANK.finditer(wide)] and len(wide) > ROW_MAX
    early = "Sender 2\n" + text
    assert "\n".join(mail(2)) in [early[a:b] for a, b in items(early, rows, len(early))]
    copied = "\n".join(mail(2)) + "\n\n" + text
    grouped = [copied[a:b] for a, b in items(copied, rows, len(copied))]
    assert grouped[0] == "\n".join(mail(2)) and grouped.count("\n".join(mail(2))) == 1 and "Subject 2" in grouped


def test_a_window_is_whole_items_from_the_first_that_ends_after_its_start():
    text, rows = listing()
    spans = items(text, rows, len(text))
    row = spans[5]
    assert window(text, rows, text.index("\n", row[0]) + 3, 300)[0] == row
    assert window(text, rows, row[1], 300)[0] == spans[6]
    assert window(text, rows, row[0], 5) == [row]
    taken = window(text, rows, 0, 120)
    assert taken == spans[:len(taken)] and taken[-1][1] <= 120 < spans[len(taken)][1]
    seen, start = [], 0
    while taken := window(text, rows, start, 120):
        seen, start = seen + taken, taken[-1][1]
    assert seen == spans and start == len(text)
    assert len(window("\n".join("ab" for _ in range(600)), (), 0, FETCH_MAX_CHARS)) == ITEMS_MAX


def test_the_items_of_the_longest_page_are_found_in_seconds():
    rows = ("a\nb",) * ROWS_MAX
    # the first took 0.9-3.0 s on x86 Windows and Linux runners and 4.0-7.2 s on arm64 macOS and Linux: see BUGS.md
    for text, most in (("\n".join("x" * 39 for _ in range(100_000)), 15), (f"short\n{'z' * 4_000_000}\nshort", 1)):
        began = time.monotonic()
        items(text, rows, len(text))
        assert time.monotonic() - began < most


# --- tick boxes, focus and dialogs ----------------------------------------------------------------------

STATE = {"ticked": ["Sender A\nSubject A"], "all": 1, "typing": False, "dialog": False}


async def test_the_page_is_asked_for_a_box_with_one_json_text_and_for_its_state_with_nothing():
    box = object()
    page = Page("", Handle(box))
    assert await page_box(page, 4, 'the "row"') is box and [json.loads(a) for (a,) in page.asked] == [[4, 'the "row"']]
    page = Page(json.dumps(STATE))
    await page_state(page)
    assert page.asked == [()]


@pytest.mark.parametrize("word", ["none", "several", "link"])
async def test_a_box_that_is_a_word_is_that_word_and_any_other_text_is_none(word):
    assert await page_box(Page("", Handle(word)), 0, "x") == word
    assert await page_box(Page("", Handle("<script>")), 0, "x") == "none"
    assert await page_box(Page(RuntimeError("the page's script threw")), 0, "x") == "none"


async def test_the_state_is_read_as_what_the_page_said_when_it_has_exactly_that_shape():
    assert await page_state(Page(json.dumps(STATE))) == State(("Sender A\nSubject A",), 1, False, False)


@pytest.mark.parametrize("answer", [
    {**STATE, "all": True}, {**STATE, "all": "1"}, {**STATE, "all": 1.5}, {**STATE, "typing": 1}, {**STATE, "dialog": "no"},
    {**STATE, "ticked": "row"}, {**STATE, "ticked": [1]}, {**STATE, "extra": 1}, {"ticked": [], "all": 0, "typing": False}, [], "x", 3, None,
])
async def test_a_state_of_any_other_shape_is_nothing(answer):
    assert await page_state(Page(json.dumps(answer))) is None


@pytest.mark.parametrize("page", [Page("not json"), Page(RuntimeError("the page's script threw")), Page(...)])
async def test_a_page_that_raises_or_never_answers_has_no_state(page, monkeypatch):
    real = asyncio.wait_for
    monkeypatch.setattr(br.asyncio, "wait_for", lambda waited, timeout: real(waited, 0.01))
    assert await page_state(page) is None


class Row2(Around):
    def __init__(self, text, boxes=1, named=(), value="none", **kw) -> None:
        super().__init__(text, **kw)
        self.boxes, self.named, self.value, self.asked_values = boxes, named, value, []

    async def evaluate(self, expression, name):
        self.asked_values.append((expression, name))
        if isinstance(self.value, BaseException):
            raise self.value
        return self.value

    async def query_selector_all(self, selector):
        return [object()] * self.boxes if selector == "[role=checkbox]" else list(self.named)


class Named:
    def __init__(self, value) -> None:
        self.value = value

    async def get_attribute(self, name):
        return self.value


def boxed(row, **kw):
    return Element(row, attrs={"role": "checkbox", **kw.pop("attrs", {})}, **kw)


async def test_the_text_of_a_row_is_read_through_its_one_box_and_through_nothing_else():
    assert await box_text(boxed(Row2("Sender A\nSubject A"))) == "Sender A\nSubject A"


@pytest.mark.parametrize("box", [
    boxed(None), boxed(Row2("x", boxes=2)), boxed(Row2("x", boxes=0)), boxed(Row2("x"), attrs={"role": "button"}), boxed(Row2("x"), attrs={"role": None}),
    boxed(Row2("x", inner=RuntimeError("detached"))), boxed(Row2("x"), error=RuntimeError("detached")),
])
async def test_a_box_that_is_not_the_one_checkbox_of_a_row_or_whose_row_cannot_be_read_has_no_text(box):
    assert await box_text(box) is None


@pytest.mark.parametrize("value, want", [("18c2f0a1b3c4d5e6", "18c2f0a1b3c4d5e6"), ("18c2f0a1", "18c2f0a1"), ("a" * 40, "a" * 40), ("a" * 41, "shape"),
                                         ("a" * 7, "shape"), ("18C2F0A1B3", "shape"), ("18c2f0a1'b3", "shape"), ("18c2f0a1 b3", "shape"),
                                         ("18c2f0a1\nb3", "shape"), (None, "shape"), ("none", "none"), ("several", "several")])
async def test_the_id_of_a_row_is_the_value_its_elements_agree_on_and_kept_only_in_the_shape_of_an_id(value, want):
    row = Row2("x", value=value)
    assert await ident_of(boxed(row), "data-thread") == want
    assert row.asked_values == [("(row, name) => window.__lh_values(row, name)", "data-thread")]


async def test_a_row_that_is_not_the_boxs_only_one_or_whose_read_fails_or_whose_attribute_is_no_name_has_no_id():
    assert await ident_of(boxed(Row2("x", boxes=2, value="18c2f0a1b3")), "data-thread") == "none"
    assert await ident_of(boxed(Row2("x", value=RuntimeError("detached"))), "data-thread") == "none"
    row = Row2("x", value="18c2f0a1b3")
    assert await ident_of(boxed(row), "x'] [y") == "none" and row.asked_values == []
def test_the_scripts_two_new_functions_are_defined_as_the_first_two_are_and_read_nothing_through_a_method_of_the_page():
    for name in ("__lh_box", "__lh_state", "__lh_menu", "__lh_values", "__lh_holder"):
        assert f"fixed('{name}'" in br.ROWS_INIT
    for word in (".forEach", ".map(", ".filter(", ".join(", "document.activeElement", ".querySelector(", ".matches("):
        assert word not in br.ROWS_INIT.replace("Map.prototype.forEach", ""), word


MENU = {"field": True, "entries": ["Taxes", "Receipts"], "active": "Taxes"}


async def test_the_menu_is_asked_for_with_nothing_and_read_as_what_the_page_said_when_it_has_exactly_that_shape():
    page = Page(json.dumps(MENU))
    assert await page_menu(page) == MenuState(True, ("Taxes", "Receipts"), "Taxes") and page.asked == [()]
    assert await page_menu(Page(json.dumps({**MENU, "active": None}))) == MenuState(True, ("Taxes", "Receipts"), None)


@pytest.mark.parametrize("answer", [{**MENU, "field": 1}, {**MENU, "entries": "Taxes"}, {**MENU, "entries": [None]}, {**MENU, "active": 3},
                                    {**MENU, "extra": 1}, {"field": True, "entries": []}, [], "x", None])
async def test_a_menu_of_any_other_shape_is_nothing(answer):
    assert await page_menu(Page(json.dumps(answer))) is None


async def test_a_page_that_raises_has_no_menu():
    assert await page_menu(Page(RuntimeError("the page's script threw"))) is None


class Prop:
    def __init__(self, value) -> None:
        self.value = value

    async def json_value(self):
        return self.value

    def as_element(self):
        return self.value


class Pair:
    def __init__(self, count, row) -> None:
        self.props = {"0": Prop(count), "1": Prop(row)}

    async def get_properties(self):
        return self.props


class Whole:
    def __init__(self, count, row=None) -> None:
        self.count, self.row, self.asked = count, row, []

    async def evaluate_handle(self, expression):
        self.asked.append(json.loads(json.loads(expression[len("() => window.__lh_holder("):-1])))
        return Pair(self.count, self.row)


async def test_the_rows_that_hold_an_id_are_counted_by_the_kept_function_in_one_call_with_the_one_rows_tick_box():
    row = Row2("x")
    row.query_selector_all = lambda selector: asyncio.sleep(0, ["box"])
    page = Whole(1, row)
    assert await box_by_ident(page, "data-thread", "18c2f0a1b3") == (1, "box") and page.asked == [["data-thread", "18c2f0a1b3"]]
    for count in (0, 2):
        assert await box_by_ident(Whole(count, row), "data-thread", "18c2f0a1b3") == (count, None)
    assert await box_by_ident(Whole(1, Row2("x", boxes=2)), "data-thread", "18c2f0a1b3") == (1, None)
    assert await box_by_ident(Whole(1, None), "data-thread", "18c2f0a1b3") == (1, None)


@pytest.mark.parametrize("count", ["1", -1, 1.5, None, True])
async def test_a_count_that_is_not_a_whole_number_of_rows_is_no_row(count):
    assert await box_by_ident(Whole(count, Row2("x")), "data-thread", "18c2f0a1b3") == (0, None)


async def test_an_attribute_or_an_id_that_is_not_the_shape_of_one_is_never_sent_to_the_page():
    page = Whole(1, Row2("x"))
    assert await box_by_ident(page, "data-thread", "x'] , [data-thread='y") == (0, None) and await box_by_ident(page, "x'] [y", "18c2f0a1b3") == (0, None)
    assert page.asked == []
