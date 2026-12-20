"""The address of a list's later pages, as a per-site constant, and the proof that a page is another page."""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple
from urllib.parse import urlsplit


class Site(NamedTuple):
    lists: re.Pattern  # the plain addresses whose view `fragment` names
    fragment: str      # the fragment of page n; its one hole is {n}
    at: str            # where paging works, told to the reader


SITES = {"mail.google.com": Site(re.compile(r"https://mail\.google\.com/mail/u/[0-9]+/?"), "#inbox/p{n}", "https://mail.google.com/mail/u/<n>/")}
NO_LEAVE = "Sign-in {name} does not let this agent read further pages. Do not retry; tell the person."
NO_PAGING = "There is no further page to read at this address: paging is not available here. This does not say the list ends."
NO_WHERE = "Paging works only at {at}. Read the list there with account_read, then ask for the next page."
NOT_READ = "Read this address with account_read first, then ask for the next page."
NO_ROWS = ("That page showed no rows that can be opened, which can mean the list ends or that the page did not load; say you "
           "cannot tell which. Do not retry in this turn.")
NO_NEXT = ("That page showed rows you have already read, which usually means there is no further page. Say that in your reply. "
           "Do not retry in this turn.")
NO_MORE = ("account_read has read a further page {n} times in this run, the most it may. Do not use next_page again; say in "
           "your reply which page you stopped at.")


def page_address(url: str, page: int) -> str | None:
    """`url` for page 1; for a later page the address with the site's fragment, when the site's entry admits `url`."""
    if type(page) is not int or page < 1:
        return None
    if page == 1:
        return url
    site = SITES.get(urlsplit(url).hostname or "")
    return url + site.fragment.format(n=page) if site and site.lists.fullmatch(url) else None


def turned(earlier: Iterable[frozenset[str]], new: frozenset[str]) -> bool:
    """Whether `new` is a page of its own: not empty, and under half of any earlier page's rows are still there."""
    return bool(new) and all(len(k & new) * 2 < len(k) for k in earlier if k)
