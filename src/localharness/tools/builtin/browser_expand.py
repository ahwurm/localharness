"""Opening one row of a page a reader read: the numbers it was shown, the step that clicks, and `expand_email`."""
from __future__ import annotations

import secrets
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import urlsplit

from localharness.tools.base import ToolResult, ToolSchema
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_pages import (
    DAY_FULL, HALTED, MOVE_MANY, NO_CLICKS, NO_ENTRY, NO_MORE, NO_MOVE_HERE, NO_NEXT, NO_NUMBER, NO_PLACE, NO_ROWS, NO_WHERE, NOT_READ, POLL_MS, SPENT,
    Site, asked, bare, entry, find, listed, lists_plain, turn_line, turned, vetted)
from localharness.tools.builtin.browser_proxy import NAV_TIMEOUT_S
from localharness.tools.builtin.browser_rows import Row, page_link, page_rows, row_key, row_text
from localharness.tools.builtin.browser_signin import WITHHOLDS, AccountReadTool, Outcome, Reads, plain_url
from localharness.tools.builtin.browser_tool import _LEN, _now, rest_pointer
from localharness.tools.builtin.browser_withhold import Window
from localharness.tools.builtin.web_tool import FETCH_MAX_CHARS

if TYPE_CHECKING:
    from localharness.tools.builtin.browser_plugin import SiteEntry

VIEW_S, CLICK_S, OPEN_S, STILL_S, TURN_S = 5, 5, 10, 5, 8
_SAME = "(a, b) => a === b"
REASON = {"moved": "not-one", "shut": "stopped"}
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


class Asked(NamedTuple):
    address: str
    page: int
    key: str


class Refused(NamedTuple):
    line: str
    error_type: str | None
    record: bool


class Numbers:
    """What one run of a reader was shown: a number for each row it could open, given once, which of them work now, which page each list is on and how many pages were turned."""

    def __init__(self, sites: Mapping[str, SiteEntry]) -> None:
        self.sites = sites
        self.of: dict[tuple[str, int, str], int] = {}
        self.row: dict[int, tuple[str, int, str]] = {}
        self.live: set[int] = set()
        self.lines: dict[int, tuple[str, ...]] = {}
        self.calls = 0
        self.page: dict[str, int] = {}
        self.keys: dict[str, dict[int, frozenset[str]]] = {}
        self.turns = self.clicks = 0
        self.usable = set[str]()
        self._asked, self._spent, self._halt = 0, set[int](), None

    def turn(self, url: str) -> int | tuple[str, str | None, bool]:
        """The page to read next at `url`, counted and its clicks reserved; else a refusal as (line, error type, whether to record it)."""
        host = urlsplit(url).hostname or ""
        if (site := entry(self.sites, host)) is None:
            return NO_ENTRY.format(host=host), None, True
        if not asked(site, url):
            return NO_WHERE.format(at=" or ".join(sorted(lists_plain(site)))), None, True
        if (at := bare(url)) not in self.keys:
            return NOT_READ, "validation_error", True
        if self.turns >= bg.PAGE_CALLS:
            return NO_MORE.format(n=bg.PAGE_CALLS), None, False
        if not self.reserve(self.page[at]):
            return NO_CLICKS.format(n=bg.TURN_CLICKS), None, False
        self.turns += 1
        return self.page[at] + 1

    def fits(self, n: int) -> bool:
        return self.clicks + n <= bg.TURN_CLICKS

    def reserve(self, n: int) -> bool:
        """Sets aside `n` clicks of the run's `TURN_CLICKS`; false when they do not fit."""
        if not self.fits(n):
            return False
        self.clicks += n
        return True

    def refund(self, clicks: int = 0, turns: int = 0) -> None:
        self.clicks -= clicks
        self.turns -= turns

    def sight(self, host: str) -> None:
        """Notes that the control `host` names was seen to work in this run."""
        self.usable.add(host)

    def step(self, url: str, count: int) -> Turn | None:
        """The step that turns `count` pages at `url`, or looks once for the control when `count` is 0 and none was seen on this host; None when the host has no entry for `url`."""
        host = urlsplit(url).hostname or ""
        site = entry(self.sites, host)
        return Turn(site, count, float("inf"), host in self.usable) if site and asked(site, url) and (count or host not in self.usable) else None

    def refusal(self, n: object, to: object, places: Sequence[str], day: Sequence[str]) -> Refused | None:
        """Why a call to move number `n` to `to` would be refused, changing nothing; None when it would be made."""
        known = self.row.get(n) if type(n) is int else None
        host = urlsplit(known[0]).hostname or "" if known else ""
        site = entry(self.sites, host)
        try:
            ok = type(to) is str and to in places and bg.place_refused(to, site)
        except ValueError:
            ok = False
        if not ok:
            return Refused(NO_PLACE.format(to=str(to)[:40], places=", ".join(places)), None, True)
        if known is None or n not in self.live:
            return Refused(NO_NUMBER.format(n=str(n)[:20]), None, True)
        if n in self._spent:
            return Refused(SPENT.format(n=n), None, True)
        if not (site and site.move and asked(site, known[0])):
            return Refused(NO_MOVE_HERE.format(host=host), None, True)
        if self._halt is not None:
            return Refused(HALTED.format(m=self._halt), None, False)
        if len(day) >= bg.MOVES_DAY:
            return Refused(DAY_FULL.format(day=bg.MOVES_DAY), None, False)
        if self._asked + 1 > bg.MOVE_CALLS:
            return Refused(MOVE_MANY.format(calls=bg.MOVE_CALLS), None, False)
        return None if self.fits(2 * (known[1] - 1)) else Refused(NO_CLICKS.format(n=bg.TURN_CLICKS), None, False)

    def ask_move(self, n: object, to: object, places: Sequence[str], day: Sequence[str]) -> Asked | Refused:
        """The address, page and key of number `n` to move to `to`, counted as a call and its clicks reserved; else why not."""
        if (no := self.refusal(n, to, places, day)) is not None:
            return no
        known = self.row[n]
        self.reserve(2 * (known[1] - 1))
        self._asked += 1
        return Asked(*known)

    def after(self, n: int, why: str) -> None:
        """Spends `n` once its key was pressed; any key not proved ends the run's moves."""
        self._spent.add(n)
        if why != "done":
            self._halt = n

    def on(self, url: str) -> int:
        return self.page.get(bare(url), 1)

    def proved(self, url: str, rows: Sequence[Row]) -> str | None:
        """The line that says why `rows` are not a page after those read at `url`, if they are not."""
        new = frozenset(row_key(r.text) for r in rows if r.opens)
        return NO_ROWS if not new else None if turned(self.keys[bare(url)].values(), new) else NO_NEXT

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
        held, opening = bare(url), frozenset(k for k, r in zip(keys, rows) if r.opens)
        self.page[held] = page
        self.keys[held] = {page: opening} if page == 1 and window.start == 0 else {**self.keys.get(held, {}), page: opening}
        once, text = Counter(keys), window.text
        for index, at in reversed(window.rows):
            pair = (url, page, keys[index])
            if at is None:
                self.live.discard(self.of.get(pair, 0))
            elif rows[index].opens and once[keys[index]] == 1 and (n := self._number(pair)):
                self.live.add(n)
                self.lines[n] = tuple(w[:60] for w in [" ".join(x.split()) for x in rows[index].text.split("\n")] if w)[:2]
                text = f"{text[:at]}[{n}] {text[at:]}"
        return text


async def click_once(step, look: Callable[[], Awaitable[Any]], clean: Callable[[], bool],
                     vet: Callable[[Any], Awaitable[bool]] | None = None) -> str:
    """The one click in the code: `look` looks the element up twice, the two looks must be one element, `vet` must pass the second, and it is clicked only while the page is clean."""
    if isinstance(first := await look(), str):
        return first
    if isinstance(again := await look(), str):
        return again
    if await first.evaluate(_SAME, again) is not True:
        return "moved"
    if vet and not await vet(again):
        return "moved"
    if not clean():
        return "shut"
    step.click_asked()
    await again.click(timeout=CLICK_S * 1000)
    return ""


async def _keys(page) -> frozenset[str]:
    return frozenset(row_key(r.text) for r in await page_rows(page) if r.opens)


@dataclass
class Turn(Reads):
    """The step of a visit that clicks the list's control for older items `count` times, each time waiting for rows that are a page of their own; with no count it only looks for the control."""

    site: Site
    count: int
    until: float
    found: bool
    clicked: bool = False
    worked: bool = False

    def click_asked(self) -> None:
        self.clicked = True

    async def _look(self, page):
        await rest_pointer(page)
        polls = int(max(0.0, min(TURN_S, self.until - _now())) * 1000 / POLL_MS) if self.count else 0
        if isinstance(got := await find(page, self.site, self.found, polls), str):
            return got
        self.found = True
        return await got.element_handle(timeout=CLICK_S * 1000)

    async def _proof(self, page, clean: Callable[[], bool], shown: list[frozenset[str]]) -> str:
        until, last = min(_now() + TURN_S, self.until), None
        while _now() < until:
            await page.wait_for_timeout(2 * POLL_MS)
            if not clean():
                return "stopped"
            if (keys := await _keys(page)) == last and turned(shown, keys):
                shown.append(keys)
                return ""
            last = keys
        return "slow"

    async def __call__(self, api, page, clean: Callable[[], bool]) -> str:
        try:
            if not self.count:
                self.worked = not isinstance(await self._look(page), str)
                return ""
            if isinstance(why := await self._look(page), str):
                return REASON.get(why, why)
            until = min(_now() + TURN_S, self.until)
            while not listed(self.site, page.url):
                if _now() >= until:
                    return "unlisted"
                await page.wait_for_timeout(POLL_MS)
            shown, here = [await _keys(page)], lambda: clean() and listed(self.site, page.url)  # noqa: E731
            for _ in range(self.count):
                if why := await click_once(self, partial(self._look, page), here, partial(vetted, page, self.site)) or await self._proof(page, here, shown):
                    return REASON.get(why, why)
        except api.Error:
            return "slow" if self.count else ""
        self.worked = bool(self.count)
        return ""


@dataclass
class Opening(Reads):
    """The step of a visit that, after its `turn` if it has one, clicks the one link of the row with `key`; `opened` once it asked the browser to click that link."""

    key: str
    turn: Turn | None = None
    opened: bool = False

    @property
    def clicked(self) -> bool:
        return self.opened or bool(self.turn and self.turn.clicked)

    def click_asked(self) -> None:
        self.opened = True

    async def _link(self, page, index: int, text: str):
        if (link := await page_link(page, index, text)) is None:
            return "moved"
        await link.scroll_into_view_if_needed(timeout=VIEW_S * 1000)
        return link if row_key(await row_text(link) or "") == self.key else "moved"

    async def __call__(self, api, page, clean: Callable[[], bool]) -> str:
        try:
            if self.turn and (why := await self.turn(api, page, clean)):
                return why
            size, rows = await page.evaluate(_LEN), await page_rows(page)
            at = [n for n, row in enumerate(rows) if row_key(row.text) == self.key]
            if len(at) != 1:
                return "moved"
            if not rows[at[0]].opens:
                return "shut"
            before = page.url
            if why := await click_once(self, partial(self._link, page, at[0], rows[at[0]].text), clean):
                return why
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


def _says(step: Opening, page: int, site: Site | None, host: str, out: Outcome) -> str | None:
    if out.kind != "ok" and step.opened:
        return CLICKED
    if out.why in ("last", "unknown"):
        return MOVED_LATER.format(page=page)
    return {"moved": MOVED_LATER.format(page=page) if page > 1 else MOVED, "shut": SHUT}.get(out.why) or (
        turn_line(out.why, site, host) if site else None)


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
        site = entry(numbers.sites, host)
        if page > 1 and not (site and asked(site, url)):
            return self.err(MOVED)
        if not numbers.reserve(page - 1):
            return self.err(NO_CLICKS.format(n=bg.TURN_CLICKS))
        step = Opening(key, Turn(site, page - 1, until, host in numbers.usable) if page > 1 else None)
        call = f"expand_email n={n} start_index={{}} for the next window (one more call)".format
        return await self._through(grant, url, start, size, until, call, step=step, says=partial(_says, step, page, site, host), page=page,
                                   reserved=(page - 1, 0), turn=step.turn, n=n)
