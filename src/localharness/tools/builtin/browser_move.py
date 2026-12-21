"""Moving one mail by its number: the tick of one row, the site's own key, the proof by the order of the rows, and the lines that say how it ended."""
from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from localharness.tools.base import ToolResult, ToolSchema
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_expand import _SAME, VIEW_S, Refused, Turn, click_once
from localharness.tools.builtin.browser_pages import DAY_FULL, NO_MOVE, POLL_MS, RECORD_LOST, Site, entry, listed, turn_line
from localharness.tools.builtin.browser_proxy import NAV_TIMEOUT_S
from localharness.tools.builtin.browser_rows import box_text, ident_of, page_box, page_rows, page_state, row_key
from localharness.tools.builtin.browser_signin import WITHHOLDS, AccountReadTool, Outcome, Reads, plain_url
from localharness.tools.builtin.browser_tool import _now, rest_pointer
from localharness.tools.builtin.web_tool import FETCH_MAX_CHARS

STATE_S, MOVE_S, SETTLE_S, TAIL_S = 3, 10, 3, 55
CAUSES: dict[str, tuple[str, str]] = {
    "address": ("the page was not one of your entry's list addresses", "compare your entry's lists with the address bar"),
    "state": ("the page was not clear: something was ticked, typed in or open as a dialog, or its state could not be read",
              "nothing in your entry is wrong; close or untick it and try again"),
    "box": ("no single tick box was found in the row, or its tick did not show",
            "read the row's tick box in the developer tools: it needs role checkbox and an aria-checked that a click sets"),
    "id": ('no single id was read from the row (id_attr "{id_attr}" in your entry)',
           "compare id_attr with an attribute of the row in the developer tools"),
    "menu": ('the menu\'s field did not take focus after the key "{menu_key}"', "check menu_key, and that the site's keyboard shortcuts are on"),
    "entry": ("the menu showed no one highlighted entry named {place}", "check the label's name, and your entry's back_entry and not_places"),
    "record": ("the record of moves could not be written", "check that moves.jsonl in the sign-in's folder can be read and written by you"),
    "view": ("the site did not show the view your entry names", "compare archive_view and label_view with the address bar of the place's view"),
}
ROW_NOT_FOUND = ("That row was not found on the page. Nothing was moved. Read the list again with account_read once; if it is not found "
                 "again, say so in your reply.")
ROW_SHUT = "That row could not be selected alone. Nothing was moved. Do not retry in this turn; tell the person."
ROW_LEFT = ("The row [{n}] left the list after the key for {to} was pressed, and the other rows stayed. It is recorded as move {seq}, so "
            "the person can find it; give that number in your reply. Read the list again to see whether the site kept it.")
ROW_STILL = ("The key for [{n}] had no effect that was seen: its row is still in the list. The site's keyboard shortcuts may be off, the "
             "page may not have had focus, or the site may have refused it. Do not ask again; no more moves are made in this run. "
             "Recorded as move {seq}.")
ROW_OTHER = ("After the key for [{n}] a different row left the list, so a different mail may have left it. Do not ask again; no more "
             "moves are made in this run. Read the list again, tell the person which rows are gone and to look in the archive and the "
             "bin for them. Recorded as move {seq}.")
ROW_UNPROVED = ("move_email pressed the key for [{n}] and could not see its row leave the list. It may or may not have moved{also}; do "
                "not ask again, and no more moves are made in this run. Read the list again and look in the archive and the bin and in "
                "the list for it. If nothing moved, the site's keyboard shortcuts may be off. Tell the person. Recorded as move {seq}.")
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


async def _key(page, key: str) -> None:
    await page.keyboard.press(key)


async def _within(seconds: float, look: Callable[[], Awaitable[bool]], page) -> bool:
    until = _now() + seconds
    while not await look():
        if _now() >= until:
            return False
        await page.wait_for_timeout(POLL_MS)
    return True


@dataclass
class Moving(Reads):
    """The step of a visit that, after its `turn` if it has one, ticks the row with `key` and presses the site's archive key; `pressed` is the place once the move's line was written, `stopped` the cause of a stop before that."""

    key: str
    place: str
    site: Site
    page: int
    folder: Path
    agent: str
    url: str
    hosts: frozenset[str]
    n: int
    turn: Turn | None = None
    ticked: bool = False
    pressed: str = ""
    stopped: str = ""
    seq: int = 0
    why: str = ""
    before: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    unfinished: set = field(default_factory=set)
    failed: bool = False

    @property
    def clicked(self) -> bool:
        return self.ticked or bool(self.turn and self.turn.clicked)

    def click_asked(self) -> None:
        self.ticked = True

    def _stop(self, cause: str) -> str:
        self.stopped = cause
        return "shut"

    async def _keys(self, page) -> list[str]:
        return [row_key(r.text) for r in await page_rows(page)]

    async def _ticked(self, page) -> str:
        """Empty when exactly this row is ticked and nothing takes keys or shows a dialog; else `box` when nothing is ticked and `state` otherwise."""
        got = await page_state(page)
        if got and got.all == 1 and [row_key(t) for t in got.ticked] == [self.key] and not (got.typing or got.dialog):
            return ""
        return "box" if got and not got.all and not got.ticked and not (got.typing or got.dialog) else "state"

    async def _select(self, page, find, ident: str, clean: Callable[[], bool]) -> str:
        async def look():
            if isinstance(box := await find(), str):
                return "moved"
            await box.scroll_into_view_if_needed(timeout=VIEW_S * 1000)
            if isinstance(again := await find(), str) or await box.evaluate(_SAME, again) is not True:
                return "moved"
            return again if row_key(await box_text(again) or "") == self.key else "moved"

        async def vet(handle) -> bool:
            got = await page_state(page)
            return bool(got) and not (got.all or got.typing or got.dialog) and await ident_of(handle, self.site.move.id_attr) == ident

        why = await click_once(self, look, clean, vet)
        await rest_pointer(page)
        return why

    def _watch(self, page) -> None:
        def started(request) -> None:
            if request.resource_type in ("xhr", "fetch") and request.method != "GET" and (urlsplit(request.url).hostname or "") in self.hosts:
                self.unfinished.add(request)

        def lost(request) -> None:
            self.failed |= request in self.unfinished
            self.unfinished.discard(request)

        def answered(response) -> None:
            self.failed |= response.request in self.unfinished and response.status >= 400

        page.on("request", started)
        page.on("requestfinished", lambda request: self.unfinished.discard(request))
        page.on("requestfailed", lost)
        page.on("response", answered)

    async def _run(self, page, clean: Callable[[], bool], api) -> str:
        if self.turn and (why := await self.turn(api, page, clean)):
            return why
        if self.turn and self.turn.until - _now() < TAIL_S:
            return "slow"
        if not (clean() and listed(self.site, page.url)):
            return self._stop("address")
        if len(bg.moved_since(self.folder)) >= bg.MOVES_DAY:
            return "limit"
        if (got := await page_state(page)) is None or got.typing or got.dialog or got.all:
            return self._stop("state")
        rows = await page_rows(page)
        at = [i for i, row in enumerate(rows) if row_key(row.text) == self.key]
        if len(at) != 1:
            return "moved"
        if not rows[at[0]].opens:
            return self._stop("box")
        find = partial(page_box, page, at[0], rows[at[0]].text)
        if isinstance(box := await find(), str):
            return self._stop("box")
        if not bg.IDENT.fullmatch(ident := await ident_of(box, self.site.move.id_attr)):
            return self._stop("id")
        if why := await self._select(page, find, ident, clean):
            return why if why == "moved" else self._stop("address")
        cause = "state"

        async def shown() -> bool:
            nonlocal cause
            cause = await self._ticked(page)
            return not cause

        if not await _within(STATE_S, shown, page):
            return self._stop(cause)
        if not clean():
            return self._stop("address")
        if cause := await self._ticked(page):
            return self._stop(cause)
        self.before = await self._keys(page)
        if self.before.count(self.key) != 1:
            return "moved"
        if cause := await self._ticked(page):
            return self._stop(cause)
        try:
            self.seq = bg.open_move(self.folder, {"agent": self.agent, "place": self.place, "key": self.site.move.archive_key, "word": "",
                                                  "id": ident, "list": self.url, "page": self.page})
        except OSError:
            return self._stop("record")
        self.pressed = self.place
        self._watch(page)
        await _key(page, self.site.move.archive_key)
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
                bg.edit_move(self.folder, self.seq, result={"done": "proved", "other": "other"}.get(self.why, "unproved"))
            except OSError:
                pass

    def finish(self, out: Outcome) -> ToolResult:
        return ToolResult(output=ROW_LEFT.format(n=self.n, to=self.place, seq=self.seq), success=True)


def _says(step: Moving, host: str, out: Outcome) -> str | None:
    if step.pressed:
        return ENDINGS.get(step.why, ROW_UNPROVED).format(
            n=step.n, seq=step.seq, also=", and another mail may also have left" if sum((Counter(step.before) - Counter(step.after)).values()) > 1 else "")
    if step.stopped == "record":
        return RECORD_LOST
    if out.why == "limit":
        return DAY_FULL.format(day=bg.MOVES_DAY)
    if out.why == "moved":
        return ROW_NOT_FOUND
    if out.why == "shut":
        return ROW_SHUT
    return "Nothing was moved. " + line if (line := turn_line(out.why, step.site, host)) else None


class MoveEmailTool(AccountReadTool):
    name = "move_email"
    timeout_s = NAV_TIMEOUT_S + 120

    def info(self) -> ToolSchema:
        grant = bg.read_grant(self._folder, self._agent)
        places = grant.places if grant else ()
        pages = f" It reads: {', '.join(grant.sites)}." if grant else ""
        return ToolSchema(
            name=self.name, group="web", gate_family="allow", ingest="untrusted", host="safe", result_origin="untrusted",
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

    async def _execute(self, n: Any, to: Any) -> ToolResult:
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
