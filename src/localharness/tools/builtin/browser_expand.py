"""Opening one row of a page a reader read: the numbers it was shown, the step that clicks, and `expand_email`."""
from __future__ import annotations

import secrets
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from urllib.parse import urlsplit

from localharness.tools.base import ToolResult, ToolSchema
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_pages import NO_MORE, NO_PAGING, NO_ROWS, NO_NEXT, NO_WHERE, NOT_READ, SITES, page_address, turned
from localharness.tools.builtin.browser_proxy import NAV_TIMEOUT_S
from localharness.tools.builtin.browser_rows import Row, page_link, page_rows, row_key, row_text
from localharness.tools.builtin.browser_signin import WITHHOLDS, AccountReadTool, Outcome, plain_url
from localharness.tools.builtin.browser_tool import _LEN, _now
from localharness.tools.builtin.browser_withhold import Window
from localharness.tools.builtin.web_tool import FETCH_MAX_CHARS

VIEW_S, CLICK_S, OPEN_S, STILL_S, POLL_MS = 5, 5, 10, 5, 250
_SAME = "(a, b) => a === b"
NOT_ALLOWED = "Sign-in {name} does not let this agent open rows. Do not retry; tell the person."
NOT_SHOWN = ("expand_email takes a number that account_read showed as [n] in this run; {n} is not one, or its row is withheld "
             "now. Read the list again with account_read.")
TOO_MANY = (f"expand_email has been called {bg.EXPAND_CALLS} times in this run, the most it may. Do not call it again; say in your reply "
            "which mails you did not open.")
MOVED = ("That row was not found on the page. Read the list again with account_read once; if it is not found again, say so "
         "in your reply.")
CLICKED = ("expand_email clicked the row and got nothing back. The mail may have been opened and marked read. Do not retry "
           "in this turn.")
SHUT = "That row could not be opened. Do not retry in this turn."
MOVED_LATER = ("That row was not found on page {page}; the list has probably shifted. Do not retry in this turn; say in your "
               "reply which mail you could not open.")


def _at(url: str) -> str:
    return url.removesuffix("/")


class Numbers:
    """What one run of a reader was shown: a number for each row it could open, given once, which of them work now, which page each list is on and how many pages were turned."""

    def __init__(self) -> None:
        self.of: dict[tuple[str, int, str], int] = {}
        self.row: dict[int, tuple[str, int, str]] = {}
        self.live: set[int] = set()
        self.calls = 0
        self.page: dict[str, int] = {}
        self.keys: dict[str, dict[int, frozenset[str]]] = {}
        self.turns = 0

    def turn(self, url: str) -> int | tuple[str, str | None, bool]:
        """The page to read next at `url`, counted; else a refusal as (line, error type, whether to record it)."""
        if page_address(url, 2) is None:
            site = SITES.get(urlsplit(url).hostname or "")
            return (NO_WHERE.format(at=site.at) if site else NO_PAGING, None, True)
        if (at := _at(url)) not in self.keys:
            return NOT_READ, "validation_error", True
        if self.turns >= bg.PAGE_CALLS:
            return NO_MORE.format(n=bg.PAGE_CALLS), None, False
        self.turns += 1
        return self.page[at] + 1

    def spare(self) -> None:
        self.turns -= 1

    def on(self, url: str) -> int:
        return self.page.get(_at(url), 1)

    def proved(self, url: str, rows: Sequence[Row]) -> str | None:
        """The line that says why `rows` are not a page after those read at `url`, if they are not."""
        new = frozenset(row_key(r.text) for r in rows if r.opens)
        return NO_ROWS if not new else None if turned(self.keys[_at(url)].values(), new) else NO_NEXT

    def _number(self, pair: tuple[str, int, str]) -> int:
        if pair not in self.of:
            if len(self.row) >= 9000:
                return 0
            while (n := 1000 + secrets.randbelow(9000)) in self.row:
                pass
            self.of[pair], self.row[n] = n, pair
        return self.of[pair]

    def mark(self, url: str, page: int, rows: Sequence[Row], window: Window) -> str:
        """The window's text with `[n] ` in front of each row it shows that can be opened; a withheld row's number stops working."""
        keys = [row_key(r.text) for r in rows]
        held, opening = _at(url), frozenset(k for k, r in zip(keys, rows) if r.opens)
        self.page[held] = page
        self.keys[held] = {page: opening} if page == 1 and window.start == 0 else {**self.keys.get(held, {}), page: opening}
        once, text = Counter(keys), window.text
        for index, at in reversed(window.rows):
            pair = (url, page, keys[index])
            if at is None:
                self.live.discard(self.of.get(pair, 0))
            elif rows[index].opens and once[keys[index]] == 1 and (n := self._number(pair)):
                self.live.add(n)
                text = f"{text[:at]}[{n}] {text[at:]}"
        return text


@dataclass
class Opening:
    """The step of a visit that clicks the one link of the row with `key`; `clicked` once it asked the browser to."""

    key: str
    clicked: bool = False

    async def __call__(self, api, page, clean: Callable[[], bool]) -> str:
        try:
            size, rows = await page.evaluate(_LEN), await page_rows(page)
            at = [n for n, row in enumerate(rows) if row_key(row.text) == self.key]
            if len(at) != 1:
                return "moved"
            index, text = at[0], rows[at[0]].text
            if not rows[index].opens:
                return "shut"
            if (link := await page_link(page, index, text)) is None:
                return "moved"
            await link.scroll_into_view_if_needed(timeout=VIEW_S * 1000)
            again = await page_link(page, index, text)
            if again is None or await link.evaluate(_SAME, again) is not True or row_key(await row_text(link) or "") != self.key:
                return "moved"
            if not clean():
                return "shut"
            before, self.clicked = page.url, True
            await link.click(timeout=CLICK_S * 1000)
            until = _now() + OPEN_S
            while page.url == before and clean() and _now() < until:
                await page.wait_for_timeout(POLL_MS)
            if not clean() or page.url == before:
                return "shut"
            until, last = _now() + STILL_S, size
            while _now() < until:
                await page.wait_for_timeout(2 * POLL_MS)
                now = await page.evaluate(_LEN)
                if now == last != size:
                    break
                last = now
            return "" if last != size else "shut"
        except api.Error:
            return "shut"


def _says(step: Opening, page: int, out: Outcome) -> str | None:
    if out.kind != "ok" and step.clicked:
        return CLICKED
    return {"moved": MOVED_LATER.format(page=page) if page > 1 else MOVED, "shut": SHUT}.get(out.why)


class ExpandEmailTool(AccountReadTool):
    name = "expand_email"
    timeout_s = NAV_TIMEOUT_S + 120

    def info(self) -> ToolSchema:
        grant = bg.read_grant(self._folder, self._agent)
        pages = f" It reads: {', '.join(grant.sites)}." if grant else ""
        return ToolSchema(
            name=self.name, group="web", gate_family="allow", ingest="untrusted", host="safe", result_origin="untrusted",
            description=("Open one mail from a list you read with account_read in this run and return its text (slow). Give the "
                         "number shown as [n] in front of its row. The harness clicks that one row and nothing else, and the "
                         f"mail may then be marked read. You can call it {bg.EXPAND_CALLS} times in a run. Say in your reply which mails you "
                         f"opened.{pages}{WITHHOLDS if grant and grant.withhold else ''}"),
            parameters={"type": "object", "properties": {
                "n": {"type": "integer", "description": "The number shown as [n] in front of the row to open."},
                "max_chars": {"type": "integer", "description": f"Characters to return (default {FETCH_MAX_CHARS}, "
                              f"at most {FETCH_MAX_CHARS}).", "default": FETCH_MAX_CHARS, "minimum": 500, "maximum": FETCH_MAX_CHARS},
                "start_index": {"type": "integer", "description": "Character offset to start reading from (default 0).",
                                "default": 0, "minimum": 0}}, "required": ["n"]},
            destructive=True, estimated_tokens=FETCH_MAX_CHARS // 4)

    async def _execute(self, n: int, max_chars: int = FETCH_MAX_CHARS, start_index: int = 0) -> ToolResult:
        until, numbers = _now() + self.timeout_s, self._numbers
        numbers.calls += 1
        if numbers.calls > bg.EXPAND_CALLS:
            return self.err(TOO_MANY)
        start, size = max(0, int(start_index)), max(500, min(int(max_chars), FETCH_MAX_CHARS))
        grant, known = bg.read_grant(self._folder, self._agent), numbers.row.get(n) if type(n) is int else None
        host = urlsplit(known[0]).hostname or "" if known else bg.split_site(grant.sites[0])[0] if grant else ""
        if grant is None or not grant.expand or (known and not plain_url(grant.sites, known[0])):
            await self._record(host, "refused-url")
            return self.err(NOT_ALLOWED.format(name=self.sign_in))
        if known is None or n not in numbers.live:
            await self._record(host, "refused-url")
            return self.err(NOT_SHOWN.format(n=str(n)[:20]))
        url, page, key = known
        if page_address(url, page) is None:
            return self.err(MOVED)
        step = Opening(key)
        call = f"expand_email n={n} start_index={{}} for the next window (one more call)".format
        return await self._through(grant, url, start, size, until, call, step=step, says=partial(_says, step, page), page=page, n=n)
