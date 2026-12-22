"""Moving one mail by its number: the tick of one row, the site's own key, the proof by the order of the rows, and the lines that say how it ended."""
from __future__ import annotations

import asyncio
import contextlib
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import unquote_plus, urldefrag, urlsplit

from localharness.core.filelock import LockHeld
from localharness.tools.base import ToolResult, ToolSchema
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_expand import _SAME, VIEW_S, Refused, Turn, click_once
from localharness.tools.builtin.browser_pages import DAY_FULL, NO_MOVE, POLL_MS, RECORD_LOST, Site, asked, entry, listed, lists_plain, turn_line
from localharness.tools.builtin.browser_proxy import NAV_TIMEOUT_S
from localharness.tools.builtin.browser_rows import (
    box_by_ident, box_text, ident_of, page_box, page_menu, page_rows, page_state, row_key)
from localharness.tools.builtin.browser_signin import LAPSED, WITHHOLDS, AccountReadTool, Outcome, Reads, guarded_visit, plain_url
from localharness.tools.builtin.browser_tool import _now, rest_pointer
from localharness.tools.builtin.web_tool import FETCH_MAX_CHARS

CHOOSE, CLOSE = "Enter", "Escape"
STATE_S, MENU_S, MOVE_S, SETTLE_S, TAIL_S = 3, 3, 10, 3, 55
PUT_S = NAV_TIMEOUT_S + 60
CAUSES: dict[str, tuple[str, str]] = {
    "address": ("the page was not one of your entry's list addresses", "compare your entry's lists, with any # part the site adds once the list has loaded, against the address bar"),
    "state": ("the page was not clear: something was ticked, typed in or open as a dialog, or its state could not be read",
              "nothing in your entry is wrong; close or untick it and try again"),
    "box": ("no single tick box was found in the row, or its tick did not show",
            "read the row's tick box in the developer tools: it needs role checkbox and an aria-checked that a click sets"),
    "id": ('no one id was read from the row: no element has id_attr "{id_attr}", its elements carry different values, or the value does not fit',
           "compare id_attr with an attribute of the row in the developer tools"),
    "menu": ('the menu\'s field did not take focus after the key "{menu_key}"', "check menu_key, and that the site's keyboard shortcuts are on"),
    "entry": ("the menu showed no one highlighted entry named {place}", "a menu whose entries carry no mark for the highlighted one cannot be read by the harness yet, and the archive does not need the menu; otherwise check the label's name and your entry's back_entry and not_places"),
    "record": ("the record of moves could not be written", "check that moves.jsonl in the sign-in's folder can be read and written by you"),
    "view": ("the site did not show the view your entry names", "compare archive_view and label_view with the address bar of the place's view"),
}
ROW_NOT_FOUND = ("That row was not found on the page. Nothing was moved. Read the list again with account_read once; if it is not found "
                 "again, say so in your reply.")
ROW_SHUT = "That row could not be selected alone{menu}. Nothing was moved. Do not retry in this turn; tell the person."
MENU_SHUT = ", or the menu showed no one entry named {to}"
NOT_DONE = "Move {seq}: the put-back did not finish, so the mail may or may not be back in the list. Look in {place} and in the list."
PUT_BACK = "Put move {seq} back: the site was asked to move it back to the list and its row changed. Look in the list."
UNPROVED_BACK = ("Move {seq} was not proved to have moved. Its keys were sent and its row changed or left the view; nothing is recorded as "
                 "put back. Look in the list.")
WRITE_FAILED = ("Move {seq}: the keys were sent and a write the site made after them failed or did not finish, so the mail may or may not be "
                "back in the list. Nothing is recorded as put back. Look in {place} and in the list.")
UNCHANGED = ("Move {seq}: the keys were sent and its row in {place} did not change, so it is probably still there. Nothing is recorded as "
             "put back. Look in {place}.")
NOT_NOTED = "Move {seq} was put back, but the record of moves cannot be read, so it is not marked as put back there. Look in the list."
NO_VIEW = ("Move {seq} could not be put back: the site did not open {place}'s view from your entry's view address, so nothing was touched. "
           "The mail should still be in {place}.")
NOT_FOUND = ("Move {seq} was not found on the first page of {place}'s view. It may be older than that page, the label may be gone or renamed, "
             "or the mail may have been moved since. Nothing was touched.")
NO_WAY = ("Move {seq}: your config's entry has no view address for {place}, so there is no way to put a move back from here; nothing was done.")
COULD_NOT = "Move {seq} could not be put back: {why}. Nothing was moved."
CHANGED = "Sign-in {name} changed while you were reading; nothing was put back. Run the command again."
WHY = {"twice": "its row was found twice", "moved": "its row changed while it was being ticked", "menu": "the menu's field did not take focus",
       "entry": "the menu showed no one entry named {entry}", "selection": "the selection changed after the menu opened"}
ROW_LEFT = ("The row [{n}] left the list after the key for {to} was pressed, and the other rows stayed. It is recorded as move {seq}{back}; "
            "give that number in your reply. Read the list again to see whether the site kept it.")
CAN_PUT_BACK = ", so the person can put it back"
ROW_STILL = ("The key for [{n}] had no effect that was seen: its row is still in the list. The site's keyboard shortcuts may be off, the "
             "page may not have had focus, or the site may have refused it. Do not ask again; no more moves are made in this run. "
             "Recorded as move {seq}.")
ROW_OTHER = ("After the key for [{n}] a different row left the list, so a different mail may have left it. Do not ask again; no more "
             "moves are made in this run. Read the list again, tell the person which rows are gone and to look in {where} for them."
             " Recorded as move {seq}.")
ROW_UNPROVED = ("move_email pressed the key for [{n}] and could not see its row leave the list. It may or may not have moved{also}; do "
                "not ask again, and no more moves are made in this run. Read the list again and look in {where} and in "
                "the list for it. If nothing moved, the site's keyboard shortcuts may be off. Tell the person. Recorded as move {seq}.")


APPROVED = "The owner approved moving [{n}], but it was not made: "
CARD = "{agent} asks to move mail [{n}] to {to}. text from the mail: `{text}`"
REVIEW_HINT = ("Tell the person: run it where a channel can ask, or turn the review off for this tool "
               "(for a reader's moves: localharness browser move {sign_in} --no-review).")


def _plain(line: str) -> str:
    """The line's printable characters without backticks, cut at 60."""
    return "".join(c for c in line if c.isprintable() and c != "`")[:60]


def the_places(place: str) -> str:
    return "the archive and the bin" if place == "archive" else f"{place}, the archive and the bin"


ENDINGS = {"still": ROW_STILL, "other": ROW_OTHER}


def held(rows: list[str], after: list[str]) -> bool:
    """Whether `rows` are in `after` as one block in order, new rows only before it or after it, or with no more rows cut off the end than stand before it."""
    if not rows or rows[0] not in after:
        return False
    p = after.index(rows[0])
    return after[p:p + len(rows)] == rows or (rows[:len(after) - p] == after[p:] and len(rows) - (len(after) - p) <= p)


def _without(rows: list[str], key: str) -> list[str]:
    return [r for i, r in enumerate(rows) if i != rows.index(key)] if key in rows else rows


def verdict(before: list[str], after: list[str], key: str, failed: bool, clean: bool) -> str:
    """How a move ended, from the ordered row keys read right before the key and after it: done, still, other or unproved."""
    if not after or not clean:
        return "unproved"
    if held(before, after):
        return "still"
    if key in after:
        gone = list((Counter(before) - Counter(after)).elements())
        return "other" if len(gone) == 1 and held(_without(before, gone[0]), after) else "unproved"
    return "done" if held(_without(before, key), after) and not failed else "unproved"


def _watch(step, page) -> None:
    """Counts the page's writes to the sign-in's hosts from now on: which are unfinished, and whether one failed or answered 400 or more."""
    def started(request) -> None:
        if request.resource_type in ("xhr", "fetch") and request.method != "GET" and (urlsplit(request.url).hostname or "") in step.hosts:
            step.unfinished.add(request)

    def lost(request) -> None:
        step.failed |= request in step.unfinished
        step.unfinished.discard(request)

    def answered(response) -> None:
        step.failed |= response.request in step.unfinished and response.status >= 400

    page.on("request", started)
    page.on("requestfinished", lambda request: step.unfinished.discard(request))
    page.on("requestfailed", lost)
    page.on("response", answered)


async def _key(page, key: str) -> None:
    await page.keyboard.press(key)


async def _within(seconds: float, look: Callable[[], Awaitable[bool]], page) -> bool:
    until = _now() + seconds
    while not await look():
        if _now() >= until:
            return False
        await page.wait_for_timeout(POLL_MS)
    return True


async def _tick_cause(page, key: str, quiet: bool = True) -> str:
    """Empty when exactly the row with `key` is ticked, else the cause: `box` when nothing is, `state` otherwise."""
    got = await page_state(page)
    if got and got.all == 1 and [row_key(t) for t in got.ticked] == [key] and not (quiet and (got.typing or got.dialog)):
        return ""
    return "box" if got and not got.all and not got.ticked and not (got.typing or got.dialog) else "state"


async def _select(step, page, find, key: str, attr: str, ident: str, clean: Callable[[], bool]) -> str:
    """Ticks the row with `key` through the one click function; empty when it was clicked, else `moved` or the cause."""
    veto = ""

    async def look():
        if isinstance(box := await find(), str):
            return "moved"
        await box.scroll_into_view_if_needed(timeout=VIEW_S * 1000)
        if isinstance(again := await find(), str) or await box.evaluate(_SAME, again) is not True:
            return "moved"
        return again if row_key(await box_text(again) or "") == key else "moved"

    async def vet(handle) -> bool:
        nonlocal veto
        got = await page_state(page)
        veto = "state" if not got or got.all or got.typing or got.dialog else "id" if await ident_of(handle, attr) != ident else ""
        return not veto

    why = await click_once(step, look, clean, vet)
    await rest_pointer(page)
    return veto or ("address" if why == "shut" else why)


async def _fielded(page) -> bool:
    return bool((now := await page_menu(page)) and now.field)


async def _opened(page, before) -> str:
    """Empty once the menu's field took focus; `field` when entries appeared or changed without one, `menu` when they did not."""
    if await _within(MENU_S, partial(_fielded, page), page):
        return ""
    return "field" if (now := await page_menu(page)) and now.entries and (not before or now.entries != before.entries) else "menu"


async def _open(page, site: Site) -> str:
    """Presses the menu key and waits for the menu's field to take focus: see `_opened`."""
    before = await page_menu(page)
    await _key(page, site.move.menu_key)
    return await _opened(page, before)


async def _menu(page, site: Site, place: str, key: str, before_enter: Callable[[], Awaitable[str]]) -> str:
    """Presses `Enter` only while exactly one entry equals `place` and is highlighted; empty once pressed, else the cause."""
    async def close(cause: str) -> str:
        await _key(page, CLOSE)
        return cause

    async def chosen() -> bool:
        return bool((now := await page_menu(page)) and now.field and now.entries.count(place) == 1 and now.active == place)

    async def ready() -> str:
        return "" if await chosen() else "entry"

    if await _open(page, site):
        return await close("menu")
    await page.keyboard.insert_text(place)
    if not await _within(MENU_S, chosen, page):
        return await close("entry")
    for _ in range(2):
        if cause := await ready() or await _tick_cause(page, key, False):
            return await close(cause)
    if cause := await before_enter():
        return await close(cause)
    await _key(page, CHOOSE)
    return ""


def _listed(site: Site, page, clean: Callable[[], bool]) -> Callable[[], bool]:
    return lambda: clean() and listed(site, page.url)


async def _waited(here: Callable[[], bool], page) -> bool:
    async def now() -> bool:
        return here()

    return await _within(STATE_S, now, page)


async def _ticked(step, page, here: Callable[[], bool], rows, at: int) -> str:
    """Ticks row `at` of `rows` through the one click function: empty when exactly that row is ticked, else `moved` or the cause."""
    if (got := await page_state(page)) is None or got.typing or got.dialog or got.all:
        return "state"
    if not rows[at].opens:
        return "box"
    key, attr, find = row_key(rows[at].text), step.site.move.id_attr, partial(page_box, page, at, rows[at].text)
    if isinstance(box := await find(), str):
        return "box"
    if not bg.IDENT.fullmatch(ident := await ident_of(box, attr)):
        return "id"
    step.ident = ident
    if why := await _select(step, page, find, key, attr, ident, here):
        return why
    cause = "state"

    async def shown() -> bool:
        nonlocal cause
        cause = await _tick_cause(page, key)
        return not cause

    if not await _within(STATE_S, shown, page):
        return cause
    return "" if here() else "address"


@dataclass
class Moving(Reads):
    """The step of a visit that, after its `turn` if it has one, ticks the row with `key` and moves it to `place`."""

    key: str
    place: str = field()
    site: Site
    page: int
    folder: Path
    agent: str
    url: str
    hosts: frozenset[str]
    n: int
    turn: Turn | None = None
    ident: str = ""
    seq: int = 0
    why: str = ""
    before: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    unfinished: set = field(default_factory=set)
    failed: bool = False
    moves = True

    @property
    def clicked(self) -> bool:
        return self.ticked or bool(self.turn and self.turn.clicked)

    async def _keys(self, page) -> list[str]:
        return [row_key(r.text) for r in await page_rows(page)]

    async def _go(self, page, ident: str, key: str, word: str, here: Callable[[], bool]) -> str:
        """Writes the move's line and starts counting the page's writes; the cause `address` when the page is no longer the list, `record` when the line cannot be written."""
        if not here():
            return "address"
        try:
            self.seq = bg.open_move(self.folder, {"agent": self.agent, "place": self.place, "key": key, "word": word, "id": ident,
                                                  "list": self.url, "page": self.page})
        except OSError:
            return "record"
        self.pressed = self.place
        _watch(self, page)
        return ""

    async def _run(self, page, clean: Callable[[], bool], api) -> str:
        if self.turn and (why := await self.turn(api, page, clean)):
            if why == "unlisted":
                self._stop("address")
            return why
        if self.turn and self.turn.until - _now() < TAIL_S:
            return "slow"
        here = _listed(self.site, page, clean)
        if not (bg.list_ok(self.url) and await _waited(here, page)):
            return self._stop("address")
        if len(bg.moved_since(self.folder)) >= bg.MOVES_DAY:
            return "limit"
        rows = await page_rows(page)
        at = [i for i, row in enumerate(rows) if row_key(row.text) == self.key]
        if len(at) != 1:
            return "moved"
        if cause := await _ticked(self, page, here, rows, at[0]):
            return cause if cause == "moved" else self._stop(cause)
        ident = self.ident
        self.before = await self._keys(page)
        if self.before.count(self.key) != 1:
            return "moved"
        if cause := await _tick_cause(page, self.key):
            return self._stop(cause)
        move = self.site.move
        if self.place == "archive":
            if cause := await self._go(page, ident, move.archive_key, "", here):
                return self._stop(cause)
            await _key(page, self.site.move.archive_key)
        elif cause := await _menu(page, self.site, self.place, self.key, partial(self._go, page, ident, move.menu_key, self.place, here)):
            return self._stop(cause)
        least = _now() + SETTLE_S

        async def settled() -> bool:
            await rest_pointer(page)
            return _now() >= least and not self.unfinished and self.key not in await self._keys(page)

        await _within(MOVE_S, settled, page)
        self.failed = self.failed or bool(self.unfinished)
        await rest_pointer(page)
        self.after = await self._keys(page)
        return verdict(self.before, self.after, self.key, self.failed, clean())

    async def __call__(self, api, page, clean: Callable[[], bool]) -> str:
        try:
            return await self._run(page, clean, api)
        except api.Error:
            return "unproved" if self.pressed else self._stop(self.stopped or ("box" if self.ticked else "state"))

    def settle(self, out: Outcome) -> None:
        self.why = ("done" if out.kind == "ok" else out.why or "unproved") if self.pressed else out.why
        if self.seq:
            try:
                bg.close_move(self.folder, self.seq, {"done": "proved", "other": "other"}.get(self.why, "unproved"))
            except OSError:
                pass

    def finish(self, out: Outcome) -> ToolResult:
        back = CAN_PUT_BACK if view_url(self.site, {"list": self.url, "id": self.ident, "place": self.place}) else ""
        return ToolResult(output=ROW_LEFT.format(n=self.n, to=self.place, seq=self.seq, back=back), success=True)


@dataclass
class Checking(Reads):
    """The step of a visit that ticks the first mail below the list's first row, presses the entry's menu key and closes the menu; `seen` is what the key did."""

    site: Site
    ident: str = ""
    seen: str = ""
    opened: bool = False
    keyed: bool = False

    async def _run(self, page, clean: Callable[[], bool]) -> str:
        here, rows, at = _listed(self.site, page, clean), [], 0
        if not await _waited(here, page):
            return self._stop("address")

        async def second() -> bool:
            nonlocal rows, at
            rows = await page_rows(page)
            at = next((i for i, row in enumerate(rows) if i and row.opens), 0)
            return at > 0

        if not await _within(STATE_S, second, page):
            return "nomail"
        if cause := await _ticked(self, page, here, rows, at):
            return self._stop("box" if cause == "moved" else cause)
        self.opened = True
        before = await page_menu(page)
        await _key(page, self.site.move.menu_key)
        self.keyed = True
        self.seen = await _opened(page, before)
        await _key(page, CLOSE)
        return self.seen or "done"

    async def __call__(self, api, page, clean: Callable[[], bool]) -> str:
        try:
            return await self._run(page, clean)
        except api.Error:
            if self.opened:
                with contextlib.suppress(api.Error):
                    await _key(page, CLOSE)
            if self.keyed:
                return "closed"
            return self._stop(self.stopped or ("box" if self.ticked else "state"))


def _says(step: Moving, host: str, out: Outcome) -> str | None:
    if step.pressed:
        also = (", and another mail may also have left" if sum((Counter(step.before) - Counter(step.after)).values()) > 1 else "") if step.after else (
            ", and the page could not be read after the key, so it cannot tell which rows left")
        return ENDINGS.get(step.why, ROW_UNPROVED).format(n=step.n, seq=step.seq, where=the_places(step.place), also=also)
    if step.stopped == "record":
        return RECORD_LOST
    if out.why == "limit":
        return DAY_FULL.format(day=bg.MOVES_DAY)
    if out.why == "moved":
        return ROW_NOT_FOUND
    if out.why == "shut":
        return ROW_SHUT.format(menu="" if step.place == "archive" else MENU_SHUT.format(to=step.place))
    return "Nothing was moved. " + line if (line := turn_line(out.why, step.site, host)) else None


class MoveEmailTool(AccountReadTool):
    name = "move_email"
    timeout_s = NAV_TIMEOUT_S + 120

    def info(self) -> ToolSchema:
        grant = bg.read_grant(self._folder, self._agent)
        places = grant.places if grant else ()
        pages = f" It reads: {', '.join(grant.sites)}." if grant else ""
        return ToolSchema(
            name=self.name, group="web", gate_family="review" if grant is None or grant.review else "allow", ingest="untrusted", host="safe", result_origin="untrusted",
            description=(f"Move one conversation of a list you read with account_read in this run to one of the places the person allowed: "
                         f"{', '.join(places)} (slow). Give the number shown as [n] in front of its row and the place. The harness ticks "
                         "that one row and presses the site's own key; it creates nothing. A move it cannot prove is not repeated. You "
                         f"can call it {bg.MOVE_CALLS} times in a run. Say in your reply which mails you moved and where, each with the "
                         f"move number the answer gives.{pages}{WITHHOLDS if grant and grant.withhold else ''}"),
            parameters={"type": "object", "properties": {
                "n": {"type": "integer", "description": "The number shown as [n] in front of the row to move."},
                "to": {"type": "string", "description": "The place to move it to.", **({"enum": list(places)} if places else {})}},
                "required": ["n", "to"]},
            destructive=True, estimated_tokens=200)

    def review_card(self, params: dict) -> str | None:
        grant, numbers, n, to = bg.read_grant(self._folder, self._agent), self._numbers, params.get("n"), params.get("to")
        if not (grant and type(n) is int and n in numbers.row and n in numbers.live and numbers.lines.get(n) and type(to) is str and to in grant.places):
            return None
        try:
            bg.place_ok(to)
        except ValueError:
            return None
        text = ": ".join(w for w in map(_plain, numbers.lines[n]) if w)
        return CARD.format(agent=self._agent, n=n, to=to, text=text) if text else None

    def review_hint(self) -> str:
        return REVIEW_HINT.format(sign_in=self.sign_in)

    async def _execute(self, n: Any, to: Any) -> ToolResult:
        got = await self._move(n, to)
        grant = bg.read_grant(self._folder, self._agent)
        if got.success or (grant and not grant.review):
            return got
        return got.model_copy(update={"error": APPROVED.format(n=str(n)[:20]) + (got.error or "")})

    async def _move(self, n: Any, to: Any) -> ToolResult:
        until, numbers, grant = _now() + self.timeout_s, self._numbers, bg.read_grant(self._folder, self._agent)
        known = numbers.row.get(n) if type(n) is int else None
        host = urlsplit(known[0]).hostname or "" if known else bg.split_site(grant.sites[0])[0] if grant else ""
        if grant is None or not grant.places or (known and not plain_url(grant.sites, known[0])):
            await self._record(host, "refused-url")
            return self.err(NO_MOVE.format(name=self.sign_in))
        if bg.lost(self._folder):
            return self.err(RECORD_LOST)
        if isinstance(got := numbers.ask_move(n, to, grant.places, bg.moved_since(self._folder)), Refused):
            if got.record:
                await self._record(host, "refused-url")
            return self.err(got.line, error_type=got.error_type or "execution_error")
        site = entry(numbers.sites, host)
        step = Moving(got.key, to, site, got.page, self._folder, self._agent, got.address, grant.hosts, n,
                      Turn(site, got.page - 1, until, host in numbers.usable) if got.page > 1 else None)
        try:
            return await self._through(grant, got.address, 0, FETCH_MAX_CHARS, until, str, step=step, says=partial(_says, step, host), page=got.page,
                                       reserved=(got.page - 1, 0), turn=step.turn, n=n)
        finally:
            if step.pressed:
                numbers.after(n, step.why)


def view_url(site: Site, line: dict) -> str | None:
    """The list's address with the entry's fragment for the archive or the label; None when the line or the entry gives none."""
    try:
        if not (site.move and asked(site, line["list"]) and bg.IDENT.fullmatch(line["id"]) and bg.place_ok(line["place"])):
            return None
        place = line["place"]
        view = site.move.archive_view if place == "archive" else site.move.label_view and site.move.label_view.format(name=place.replace(" ", "+"))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return line["list"] + view if view else None


@dataclass
class PuttingBack(Reads):
    """The step of a visit that finds the row of conversation `ident` on the view `expect` and moves it back with the entry's menu word."""

    ident: str
    place: str = field()
    site: Site
    expect: str
    hosts: frozenset[str]
    changed: bool = False
    unfinished: set = field(default_factory=set)
    failed: bool = False

    async def _run(self, page, clean: Callable[[], bool]) -> str:
        move = self.site.move
        def viewing() -> bool:
            base, fragment = urldefrag(page.url)
            return clean() and asked(self.site, base) and unquote_plus(fragment) == unquote_plus(self.expect)

        if not viewing():
            self.stopped = "view"
            return "view"
        found, box = await box_by_ident(page, move.id_attr, self.ident)
        if found != 1:
            return "missing" if not found else "twice"
        if box is None or (text := await box_text(box)) is None:
            return self._stop("box")
        key = row_key(text)

        async def find():
            return now[1] if (now := await box_by_ident(page, move.id_attr, self.ident))[0] == 1 and now[1] else "moved"

        if (got := await page_state(page)) is None or got.typing or got.dialog or got.all:
            return self._stop("state")
        if why := await _select(self, page, find, key, move.id_attr, self.ident, viewing):
            return why if why == "moved" else self._stop(why)
        cause = "state"

        async def shown() -> bool:
            nonlocal cause
            cause = await _tick_cause(page, key)
            return not cause

        if not await _within(STATE_S, shown, page):
            return self._stop(cause)
        before = [row_key(r.text) for r in await page_rows(page)]

        async def sent() -> str:
            if not viewing():
                return "view"
            self.pressed = self.place
            _watch(self, page)
            return ""

        if cause := await _menu(page, self.site, move.back_entry, key, sent):
            return self._stop("selection" if cause in ("state", "box") else cause)

        async def changed() -> bool:
            await rest_pointer(page)
            count, now = await box_by_ident(page, move.id_attr, self.ident)
            after = [row_key(r.text) for r in await page_rows(page)]
            if not clean():
                return False
            if not count:
                return held(_without(before, key), after)
            at, text = before.index(key), None if now is None else await box_text(now)
            return text is not None and row_key(text) != key and len(after) == len(before) and after[:at] + after[at + 1:] == before[:at] + before[at + 1:]

        async def settled() -> bool:
            return not self.unfinished and await changed()

        await _within(MOVE_S, settled, page)
        self.failed = self.failed or bool(self.unfinished)
        self.changed = await changed()
        return "done"

    async def __call__(self, api, page, clean: Callable[[], bool]) -> str:
        try:
            return await self._run(page, clean)
        except api.Error:
            return "unproved" if self.pressed else self._stop(self.stopped or "state")


class Checked(NamedTuple):
    kind: str
    cause: str = ""


def check_address(grant: bg.Grant, site: Site) -> str | None:
    """The first of the entry's plain list addresses that the grant's pages cover."""
    return next((a for a in sorted(lists_plain(site)) if plain_url(grant.sites, a)), None)


def check_keys(config_dir: Path, folder: Path, grant: bg.Grant, site: Site, address: str, sandbox: bool = True) -> Checked:
    """Runs the check of the menu key under the sign-in's lock; BrowserRefused, LockHeld and FileNotFoundError as `bg.trusted_browser` and `bg.lock` raise them."""
    browser, held_lock, step = bg.trusted_browser(grant.browser, config_dir), bg.lock(folder), Checking(site)
    with held_lock:
        out = asyncio.run(guarded_visit(folder, grant, browser, address, sandbox, PUT_S, step, ("archive",)))
    if out is None:
        return Checked("changed")
    if out.kind == "in-use":
        raise LockHeld("")
    if out.kind == "lapsed":
        return Checked("lapsed")
    if out.kind == "ok":
        return Checked("done")
    if out.why in ("field", "menu", "nomail", "closed"):
        return Checked(out.why)
    return Checked("cause", step.stopped) if out.why == "shut" and step.stopped else Checked("failed")


def put_back(config_dir: Path, folder: Path, grant: bg.Grant, line: dict, site: Site | None, sandbox: bool = True) -> tuple[str, bool]:
    """Puts move `line` back under the sign-in's lock: what to tell the person, and whether it was put back."""
    seq, place = line["seq"], line["place"]
    if site is None or (url := view_url(site, line)) is None:
        return NO_WAY.format(seq=seq, place=place), False
    browser, held_lock = bg.trusted_browser(grant.browser, config_dir), bg.lock(folder)
    step = PuttingBack(line["id"], place, site, urldefrag(url)[1], grant.hosts)
    with held_lock:
        out = asyncio.run(guarded_visit(folder, grant, browser, url, sandbox, PUT_S, step, (place,)))
        if out is None:
            return CHANGED.format(name=grant.name), False
        if out.kind == "in-use":
            raise LockHeld("")
        if out.kind == "lapsed":
            return LAPSED.format(name=grant.name) + " Nothing was done.", False
        if out.kind == "ok":
            if step.failed:
                return WRITE_FAILED.format(seq=seq, place=place), False
            if not step.changed:
                return UNCHANGED.format(seq=seq, place=place), False
            if line.get("result") != "proved":
                return UNPROVED_BACK.format(seq=seq), False
            try:
                bg.back_move(folder, seq, site.move.menu_key, site.move.back_entry)
            except OSError:
                return NOT_NOTED.format(seq=seq), True
            return PUT_BACK.format(seq=seq), True
    if out.why == "view":
        return NO_VIEW.format(seq=seq, place=place), False
    if out.why == "missing":
        return NOT_FOUND.format(seq=seq, place=place), False
    if step.pressed or not (out.why in ("twice", "moved") or step.stopped):
        return NOT_DONE.format(seq=seq, place=place), False
    why = WHY.get(out.why if out.why in ("twice", "moved") else step.stopped, "its row could not be ticked alone")
    return COULD_NOT.format(seq=seq, why=why.format(entry=site.move.back_entry)), False
