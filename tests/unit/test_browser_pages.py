"""The address of a list's later pages, from a per-site constant, and the proof that a page is another page."""
from __future__ import annotations

import re
import string

import pytest

from localharness.tools.builtin import browser_pages
from localharness.tools.builtin.browser_pages import SITES, Site, page_address, turned

HOST = "https://lists.example/"
PAGED = Site(re.compile(r"https://lists\.example/box/u/[0-9]+/?"), "#box/p{n}", "https://lists.example/box/u/<n>/")


@pytest.fixture
def paged(monkeypatch):
    monkeypatch.setitem(SITES, "lists.example", PAGED)


def test_a_host_with_no_entry_has_no_later_page_and_page_one_is_the_address_as_it_is():
    assert SITES.get("calendar.google.com") is None and SITES.get("example.org") is None
    assert page_address("https://example.org/a/b", 2) is None and page_address("https://example.org/a/b", 1) == "https://example.org/a/b"


def test_an_entry_holds_a_pattern_a_fragment_with_one_hole_and_no_code():
    for site in SITES.values():
        assert isinstance(site.lists, re.Pattern) and [f for _, f, *_ in string.Formatter().parse(site.fragment) if f is not None] == ["n"]
        assert "{" not in site.at and site.fragment.format(n=2).count("{") == 0
    assert all(isinstance(v, Site) for v in SITES.values()) and set(Site._fields) == {"lists", "fragment", "at"}


@pytest.mark.parametrize("url", ["https://lists.example/box/u/0", "https://lists.example/box/u/0/", "https://lists.example/box/u/12"])
def test_the_address_of_pages_two_to_six_is_the_address_with_the_one_fragment_with_or_without_its_closing_slash(paged, url):
    assert [page_address(url, n) for n in range(2, 7)] == [f"{url}#box/p{n}" for n in range(2, 7)]
    assert page_address(url, 1) == url and page_address(url, 9999) == f"{url}#box/p9999"


@pytest.mark.parametrize("url", ["https://lists.example/box/", "https://lists.example/box/u/0/x", "https://lists.example/box/u/0?a=1",
                                 "https://lists.example:8443/box/u/0", "https://lists.example/box/u/x", "https://lists.example/",
                                 "https://other.example/box/u/0"])
def test_an_address_the_entry_does_not_admit_has_no_later_page_but_is_its_own_page_one(paged, url):
    assert page_address(url, 2) is None and page_address(url, 6) is None and page_address(url, 1) == url


@pytest.mark.parametrize("page", [True, False, "2", 2.0, 0, -1, None])
def test_a_page_that_is_not_an_int_of_one_or_more_is_no_address(paged, page):
    assert page_address("https://lists.example/box/u/0", page) is None


def k(*names: str) -> frozenset[str]:
    return frozenset(names)


def test_a_page_turned_when_under_half_of_every_earlier_page_is_still_there():
    first = k(*"abcdefgh")
    assert turned([first], k(*"ijklmnop")) and turned([first], k("a", "i", "j")) and turned([first], k(*"abc" + "ijklm"))
    assert not turned([first], first) and not turned([first], k(*"abcd" + "ijkl")) and not turned([first], k(*"abcdefg"))
    assert turned([k(*"abcdefgh"), k(*"ijklmnop")], k(*"qrst")) and not turned([k(*"abcdefgh"), k(*"ijklmnop")], k(*"ijklmn"))


def test_no_rows_is_no_page_and_an_earlier_page_with_no_rows_says_nothing():
    assert not turned([k("a")], k()) and not turned([], k())
    assert turned([k(), k("a", "b")], k("c")) and turned([k()], k("c"))


def test_the_fixed_lines_say_what_each_means_and_those_that_end_a_path_say_not_to_retry():
    assert "{n}" in browser_pages.NO_MORE and "{at}" in browser_pages.NO_WHERE and "{name}" in browser_pages.NO_LEAVE
    assert "This does not say the list ends" in browser_pages.NO_PAGING
    assert all(line.endswith("Do not retry in this turn.") for line in (browser_pages.NO_ROWS, browser_pages.NO_NEXT))


def test_the_gmail_entry_pages_only_the_inbox_address_with_or_without_its_closing_slash():
    site = SITES["mail.google.com"]
    assert site.fragment == "#inbox/p{n}" and site.at == "https://mail.google.com/mail/u/<n>/"
    assert page_address("https://mail.google.com/mail/u/0", 3) == "https://mail.google.com/mail/u/0#inbox/p3"
    assert page_address("https://mail.google.com/mail/u/1/", 2) == "https://mail.google.com/mail/u/1/#inbox/p2"
    assert page_address("https://mail.google.com/mail/u/0/", 1) == "https://mail.google.com/mail/u/0/"
    for url in ("https://mail.google.com/mail/", "https://mail.google.com/mail/u/0/x", "https://mail.google.com/mail/u/0?a=1",
                "https://mail.google.com:8443/mail/u/0", "https://mail.google.com/mail/u/0/#inbox"):
        assert page_address(url, 2) is None
    assert page_address("https://calendar.google.com/calendar/u/0/r/day", 2) is None
