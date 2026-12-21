"""A site's entry as the machine's config gives it, which addresses are a list, and the proof that a page is another page."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from localharness.tools.builtin.browser_plugin import Control, SiteEntry


class Site(NamedTuple):
    lists: tuple[str, ...]  # the full addresses of the site's lists, each without a closing slash
    older: Control          # the control that shows older items


NO_LEAVE = "Sign-in {name} does not let this agent read further pages. Do not retry; tell the person."
NO_ENTRY = ("There is no entry for {host} in the machine's config that this session has, so the harness does not know which control "
            "turns its pages. Entries are read when a session starts. This does not say the list ends. Do not retry; tell the person.")
NO_TURN = "This version cannot turn a list's page. Do not retry; tell the person."
NO_WHERE = "Paging works only at {at}. Read the list there with account_read, then ask for the next page."
NO_ROWS = ("That page showed no rows that can be opened, which can mean the list ends or that the page did not load; say you "
           "cannot tell which. Do not retry in this turn.")
NO_NEXT = ("That page showed rows you have already read, which usually means there is no further page. Say that in your reply. "
           "Do not retry in this turn.")


def entry(sites: Mapping[str, SiteEntry], host: str) -> Site | None:
    return (Site(tuple(f"https://{host}{path.removesuffix('/')}" for path in e.lists), e.older) if (e := sites.get(host)) else None)


def listed(site: Site, url: str) -> bool:
    return url.removesuffix("/") in site.lists


def turned(earlier: Iterable[frozenset[str]], new: frozenset[str]) -> bool:
    """Whether `new` is a page of its own: not empty, and under half of any earlier page's rows are still there."""
    return bool(new) and all(len(k & new) * 2 < len(k) for k in earlier if k)
