"""A site's entry as the machine's config gives it, which addresses are a list, and the proof that a page is another page."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from localharness.tools.builtin.browser_plugin import Control, Move, SiteEntry


class Site(NamedTuple):
    lists: tuple[str, ...]  # the full addresses of the site's lists, each without a closing slash
    older: Control          # the control that shows older items
    move: Move | None = None


POLL_MS = 250
NO_LEAVE = "Sign-in {name} does not let this agent read further pages. Do not retry; tell the person."
NO_ENTRY = ("There is no entry for {host} in the machine's config that this session has, so the harness does not know which control "
            "turns its pages. Entries are read when a session starts. This does not say the list ends. Do not retry; tell the person.")
NO_WHERE = "Paging works only at {at}. Read the list there with account_read, then ask for the next page."
NOT_READ = "Read this address with account_read first, then ask for the next page."
NO_MORE = ("account_read has read a further page {n} times in this run, the most it may. Do not use next_page again; say in "
           "your reply which page you stopped at.")
NO_CLICKS = ("The harness has clicked a list's control {n} times in this run, the most it may. Do not read further pages or open or move rows "
             "of a later page again; say in your reply where you stopped.")
NO_MOVE = "Sign-in {name} does not let this agent move mails. Do not retry; tell the person."
NO_PLACE = "{to} is not a place you may move to: {places}. Do not retry; tell the person."
NO_NUMBER = ("move_email takes a number that account_read showed as [n] in this run; {n} is not one, or its row is withheld now. "
             "Read the list again with account_read.")
SPENT = "[{n}] was already asked to move in this run. Do not ask again; say in your reply that it may or may not have moved."
NO_MOVE_HERE = ("The entry for {host} in the machine's config that this session has holds no way to move a mail on this page: it is "
                "missing, has no move part, or does not list this page. Do not retry; tell the person.")
HALTED = ("The key for [{m}] was not seen to move exactly that mail, so no more moves are made in this run. The site's keyboard shortcuts "
          "may be off, or another mail may have moved: read the list again, look in the archive and the bin for what is missing, and tell the person.")
DAY_FULL = ("move_email has moved {day} mails through this sign-in in the last 24 hours, the most it may. No more are moved now. Do not "
            "call it again; tell the person.")
MOVE_MANY = ("move_email has been called {calls} times in this run, the most it may. Do not call it again; say in your reply which mails "
             "you did not move. Tell the person they can ask again for the rest.")
RECORD_LOST = ("The record of moves, moves.jsonl in the sign-in's folder, cannot be read or written, so nothing was moved. Tell the person.")
NO_ROWS = ("That page showed no rows that can be opened, which can mean the list ends or that the page did not load. Say that the "
           "list may end here, that the page may not have loaded, or that the entry's control does not turn this list, and why you "
           "think so. Do not retry in this turn.")
NO_NEXT = ("That page showed rows you have already read, which can mean there is no further page or that the entry's control does not "
           "turn this list. Say that the list may end here or that the entry's control does not turn this list, and why you think so. "
           "Do not retry in this turn.")
TURN_LINES = {
    "last": ("The list's control for older items, which this entry named and which worked earlier in this run, is now switched off or "
             "not there, so this is probably the last page, or the list shifted. Say that the list may end here, and why you think so. "
             "Do not retry in this turn."),
    "unknown": ('The harness found no usable control named "{name}" on this list and has not seen it work in this run, so it cannot '
                "tell whether the list ends: the entry in the machine's config may not match this list, or the list has one page. "
                "This does not say the list ends. Do not retry; tell the person to check the entry."),
    "not-one": ("The list's control for older items was not clicked: it was not found exactly once outside a row, a form, a link and "
                "a dialog, or something on the page is ticked or being typed in. This does not say the list ends. Do not retry in "
                "this turn; tell the person, the entry or the page may need checking."),
    "slow": ("Turning the page ran out of time on {host} before a different page showed. The site may be slow, or its control may "
             "add rows instead of replacing them. This does not say the list ends. Do not retry in this turn; tell the person."),
    "unlisted": ("The page at {host} was not at a list address your entry names, so nothing was clicked. The entry may lack the # part the site shows. "
                 "Do not retry; tell the person to check the entry's list address against the address bar."),
    "stopped": ("The page at {host} left the list's address or the click made it try to open another document, so the harness "
                "stopped and returned nothing. Do not retry in this turn; tell the person."),
}
INSIDE = ("xpath=self::*[@form or @formaction or @href] | ancestor::*[self::tr or self::li or self::form or self::a or self::dialog or "
          "@role='row' or @role='listitem' or @role='form' or @role='dialog' or @role='alertdialog' or @role='link' or "
          "@role='menu' or @role='menubar' or @role='alert']")
BUSY = ("input[type=checkbox]:checked, [role=checkbox][aria-checked=true], [role=row][aria-selected=true], "
        "[role=option][aria-selected=true], input:focus, textarea:focus, select:focus, [contenteditable]:not([contenteditable=false]):focus")


def entry(sites: Mapping[str, SiteEntry], host: str) -> Site | None:
    return Site(tuple(bare(f"https://{host}{path}") for path in e.lists), e.older, e.move) if (e := sites.get(host)) else None


def bare(url: str) -> str:
    """The one normal form of a list's address: one closing slash gone from the end of its path, and its fragment as written."""
    path, hash_, fragment = url.partition("#")
    return path.removesuffix("/") + hash_ + fragment


def lists_plain(site: Site) -> set[str]:
    return {address.partition("#")[0] for address in site.lists}


def listed(site: Site, url: str) -> bool:
    """Whether the loaded page's address is exactly one of the entry's, fragment included."""
    return bare(url) in site.lists


def asked(site: Site, url: str) -> bool:
    """Whether the plain address the model gave is the path of one of the entry's lists."""
    return bare(url) in lists_plain(site)


def turned(earlier: Iterable[frozenset[str]], new: frozenset[str]) -> bool:
    """Whether `new` is a page of its own: not empty, and under half of any earlier page's rows are still there."""
    return bool(new) and all(len(k & new) * 2 < len(k) for k in earlier if k)


def turn_line(why: str, site: Site, host: str) -> str | None:
    return line.format(name=site.older.name, host=host) if (line := TURN_LINES.get(why)) else None


async def _shown(page, site: Site) -> list:
    spot = page.get_by_role(site.older.role, name=site.older.name, exact=True)
    return [m for m in await spot.all() if await m.is_visible()]


async def find(page, site: Site, found: bool, polls: int = 0):
    """The one usable control `site` names, as a locator, or why none is: `last`, `unknown` or `not-one`. Looks again `polls` times when there is none."""
    for left in range(polls, -1, -1):
        shown = await _shown(page, site)
        if len(shown) > 1:
            return "not-one"
        if shown and await shown[0].is_enabled():
            break
        if left:
            await page.wait_for_timeout(POLL_MS)
    else:
        return "last" if found else "unknown"
    return "not-one" if await shown[0].locator(INSIDE).count() or await page.locator(BUSY).count() else shown[0]


async def vetted(page, site: Site, handle) -> bool:
    """Whether `handle`, the element about to be clicked, is still the only match, outside every row, form, link, dialog and menu, with nothing on `page` ticked or typed in."""
    return (len(await _shown(page, site)) == 1 and await handle.query_selector(INSIDE) is None
            and not await page.locator(BUSY).count())
