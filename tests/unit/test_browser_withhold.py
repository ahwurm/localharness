"""Withholding before a sign-in's agent reads: a page's rows and items, a window of whole items, the one model call and the only answer it may give."""
from __future__ import annotations

import asyncio
import re
import time

import pytest

from localharness.tools.builtin import browser_withhold as bw
from localharness.tools.builtin.browser_withhold import (
    ITEMS_MAX, NO_MODEL, NO_TIME, ROW_MAX, ROWS_MAX, UNUSABLE, WITHHELD, Unchecked, items, page_rows, window, withhold)
from localharness.tools.builtin.web_tool import FETCH_MAX_CHARS

LINE, CODE = "sign-in codes", "481-516"
NOT_BLANK = re.compile(r"[^\n]*\S[^\n]*")


def mail(n: int, first: str = "notes from the call") -> list[str]:
    return [f"Sender {n % 7}", f"Subject {n}", f"- {first} {n}", f"{n % 12 + 1}:{10 + n % 50} AM"]


def listing(count: int = 12, planted: int | None = None) -> tuple[str, tuple[str, ...]]:
    """A list page as `read_page` leaves it, and its rows as the page gives them: interface lines, then four lines a mail."""
    mails = [mail(n, f"your code is {CODE}" if n == planted else "notes from the call") for n in range(count)]
    text = "\n".join(["Inbox", "Compose", *(line for m in mails for line in ["", *m]), "", "Footer"])
    return text, tuple("\n" + "\t\n".join(m) + "\n" for m in mails)


class Judge:
    """Stands in for the model: it names the items that hold a mark, by the numbers the prompt gave them."""

    def __init__(self, *marks: str, say=None, error: Exception | None = None, wait: float = 0.0) -> None:
        self.marks, self.say, self.error, self.wait, self.prompts = marks, say, error, wait, list[str]()

    async def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        await asyncio.sleep(self.wait)
        if self.error:
            raise self.error
        numbered = re.findall(r"^(\d+): (.*)$", prompt, re.M)
        first, last = int(numbered[0][0]), int(numbered[-1][0])
        if self.say:
            return self.say(first, last)
        return f"{first}-{last}: [{', '.join(n for n, text in numbered if any(m in text for m in self.marks))}]"


def soon() -> float:
    return bw._now() + 5


def test_a_row_the_page_marks_is_one_item_and_every_line_is_in_exactly_one():
    text, rows = listing()
    spans = items(text, rows, len(text))
    assert [text[a:b] for a, b in spans[:3]] == ["Inbox", "Compose", "\n".join(mail(0))] and len(spans) == 15
    assert [line for a, b in spans for line in text[a:b].split("\n") if line.strip()] == NOT_BLANK.findall(text)
    assert all(b <= c for (_, b), (c, _) in zip(spans, spans[1:]))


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


async def test_the_items_a_model_names_are_replaced_and_the_rest_is_returned_as_it_was():
    text, rows = listing(planted=3)
    got = await withhold(Judge(CODE), LINE, text, rows, 0, FETCH_MAX_CHARS, soon())
    assert got.text == text.replace("\n".join(mail(3, f"your code is {CODE}")), WITHHELD) and CODE not in got.text
    assert (got.start, got.end, got.withheld, got.of) == (0, len(text), 1, 15)
    lines = "Dear you,\nyour reset link is https://example.com/reset?t=9f\nBest,\nThe team"
    got = await withhold(Judge("reset?t="), LINE, lines, (), 0, 500, soon())
    assert got.text == f"Dear you,\n{WITHHELD}\nBest,\nThe team" and (got.withheld, got.of) == (1, 4)
    plain = await withhold(Judge(say=lambda a, b: f" {a} - {b} : [ ] "), LINE, text, rows, 0, FETCH_MAX_CHARS, soon())
    assert plain.text == text and plain.withheld == 0


async def test_the_prompt_holds_the_line_twice_and_the_windows_items_one_line_each_from_a_drawn_number(monkeypatch):
    monkeypatch.setattr(bw.random, "randrange", lambda low, high: 417)
    judge = Judge()
    await withhold(judge, LINE, "first\u2028still\rfirst\x0band\x0cthis\x85too\nsecond\n\n  third", (), 0, 500, soon())
    assert judge.prompts[0].count(f"The person does not want the assistant to see: {LINE}") == 2
    assert "\n\n417: first still first and this too\n418: second\n419: third\n\nThat was the last item." in judge.prompts[0]
    await withhold(judge, LINE, "aaa\nbbb\nccc", (), 0, 5, soon())
    assert "417: aaa\n\nThat was" in judge.prompts[1] and "bbb" not in judge.prompts[1]


async def test_a_line_too_long_to_judge_is_replaced_without_being_in_the_prompt():
    text, judge = f"before\n{'y' * (FETCH_MAX_CHARS + 1)}\nafter", Judge()
    for size in (500, FETCH_MAX_CHARS):
        first = await withhold(judge, LINE, text, (), 0, size, soon())
        long = await withhold(None, LINE, text, (), first.end, size, soon())
        assert first.text == "before" and (long.text, long.withheld, long.of, long.end) == (WITHHELD, 1, 1, len(text) - 6)
        assert (await withhold(judge, LINE, text, (), long.start + 9000, size, soon())).text == WITHHELD
    assert all("yyy" not in p for p in judge.prompts)


@pytest.mark.parametrize("say", [
    lambda a, b: "[]",
    lambda a, b: f"{a + 1}, {a + 2}",
    lambda a, b: f"{a - 1}-{b}: []",
    lambda a, b: f"{a}-{b - 1}: []",
    lambda a, b: f"5-9: [{a + 1}]",
    lambda a, b: f"{a}-{b}: [{b + 1}]",
    lambda a, b: f"{a}-{b}: [{a + 1},",
    lambda a, b: f"{a}-{b}: [{a + 1}, {str(a + 2)[:2]}",
    lambda a, b: f"{a}-{b}: [{a + 1}",
    lambda a, b: f"{a}\u2013{b}: []",
    lambda a, b: f"`{a}-{b}: []`",
    lambda a, b: f"{a}-{b}: none",
    lambda a, b: f"{a}-{b}: []\nItem {a + 1} looks like a code.",
    lambda a, b: "Item 3 looks like a code.",
    lambda a, b: "",
    lambda a, b: f"{a}-{b}: [\u0664\u0661\u0667]",
])
async def test_an_answer_in_any_other_form_is_not_used(say):
    text, rows = listing(4, planted=1)
    with pytest.raises(Unchecked, match=UNUSABLE):
        await withhold(Judge(say=say), LINE, text, rows, 0, FETCH_MAX_CHARS, soon())


async def test_a_failure_is_named_by_a_fixed_phrase_or_a_class_and_never_by_its_text(monkeypatch):
    text, rows = listing(4, planted=1)
    with pytest.raises(Unchecked) as raised:
        await withhold(Judge(error=RuntimeError(f"the server echoed {CODE}")), LINE, text, rows, 0, 5000, soon())
    assert str(raised.value) == "RuntimeError"
    with pytest.raises(Unchecked, match=NO_TIME):
        await withhold(Judge(wait=5), LINE, text, rows, 0, 5000, bw._now() + 0.05)
    with pytest.raises(Unchecked, match=NO_MODEL):
        await withhold(None, LINE, text, rows, 0, 5000, soon())

    def broken(*args):
        raise ValueError(f"line {CODE}")

    monkeypatch.setattr(bw, "window", broken)
    with pytest.raises(Unchecked) as raised:
        await withhold(Judge(), LINE, text, rows, 0, 5000, soon())
    assert str(raised.value) == "ValueError"


class Page:
    def __init__(self, answer) -> None:
        self.answer, self.asked = answer, []

    async def evaluate(self, expression, arg):
        self.asked.append(arg)
        if isinstance(self.answer, BaseException):
            raise self.answer
        if self.answer is ...:
            await asyncio.Event().wait()
        return self.answer


async def test_the_pages_rows_are_capped_strings_and_anything_else_is_no_rows(monkeypatch):
    page = Page(["a row", 7, "x" * (ROW_MAX + 1), None, "another"])
    assert await page_rows(page) == ("a row", "another") and page.asked == [[ROW_MAX, ROWS_MAX]]
    assert len(await page_rows(Page(["r"] * (ROWS_MAX + 5)))) == ROWS_MAX
    for answer in ("one string", {"rows": []}, None, RuntimeError("the page's script threw")):
        assert await page_rows(Page(answer)) == ()
    real = asyncio.wait_for
    monkeypatch.setattr(bw.asyncio, "wait_for", lambda waited, timeout: real(waited, 0.01))
    assert await page_rows(Page(...)) == ()


def test_the_items_of_the_longest_page_are_found_in_seconds():
    rows = ("a\nb",) * ROWS_MAX
    for text, most in (("\n".join("x" * 39 for _ in range(100_000)), 5), (f"short\n{'z' * 4_000_000}\nshort", 1)):
        began = time.monotonic()
        items(text, rows, len(text))
        assert time.monotonic() - began < most


async def test_the_item_search_does_not_hold_the_loop(monkeypatch):
    def slow(text, rows, start, size):
        time.sleep(0.3)
        return []

    async def tick():
        while True:
            await asyncio.sleep(0.01)
            ticks.append(1)

    monkeypatch.setattr(bw, "window", slow)
    ticks, ticker = [], asyncio.create_task(tick())
    assert (await withhold(None, LINE, "text", (), 0, 500, soon())).of == 0
    ticker.cancel()
    assert len(ticks) >= 10
