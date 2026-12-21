"""A site's entry as the machine's config gives it, which addresses are a list, and the proof that a page is another page."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from localharness.tools.builtin import browser_pages
from localharness.tools.builtin.browser_pages import Site, entry, listed, turned
from localharness.tools.builtin.browser_plugin import Control, SiteEntry

OLDER = Control(role="button", name="Show earlier items")
SITES = {"lists.example": SiteEntry(lists=["/box/u/0/", "/box/u/1"], older=OLDER)}
LIST = "https://lists.example/box/u/0"


def test_a_host_with_no_entry_has_none_and_an_entry_builds_each_address_without_its_closing_slash():
    assert entry(SITES, "other.example") is None and entry({}, "lists.example") is None and entry(SITES, "") is None
    site = entry(SITES, "lists.example")
    assert site == Site(("https://lists.example/box/u/0", "https://lists.example/box/u/1"), OLDER) and set(Site._fields) == {"lists", "older"}
    assert " or ".join(site.lists) == "https://lists.example/box/u/0 or https://lists.example/box/u/1"


@pytest.mark.parametrize("url", [LIST, LIST + "/", "https://lists.example/box/u/1", "https://lists.example/box/u/1/"])
def test_an_address_is_listed_with_or_without_one_closing_slash(url):
    assert listed(entry(SITES, "lists.example"), url)


@pytest.mark.parametrize("url", [
    "https://other.example/box/u/0", "http://lists.example/box/u/0", "https://lists.example:8443/box/u/0", "https://lists.example:443/box/u/0",
    "https://user@lists.example/box/u/0", "https://lists.example/box/u/0?a=1", "https://lists.example/box/u/0#inbox",
    "https://lists.example/box/u/0/x", "https://lists.example/box/u/0//", "https://lists.example/box/u/", "https://lists.example/box/u/2",
    "https://lists.example/", "https://lists.example", "HTTPS://lists.example/box/u/0", "https://Lists.example/box/u/0",
    "https://lists.example/box/u/0%2F", "https://lists.example/box/u/%30"])
def test_an_address_that_is_not_one_of_the_entrys_is_not_listed(url):
    assert not listed(entry(SITES, "lists.example"), url)


def test_no_pattern_is_built_from_an_entry_and_no_file_of_the_browser_code_names_a_site():
    assert not any(isinstance(v, re.Pattern) for v in entry(SITES, "lists.example"))
    src = Path(browser_pages.__file__).parent
    named = {f.name: re.findall(r"[a-z0-9-]+\.(?:com|org|net|io|dev)\b", f.read_text()) for f in map(src.joinpath, ("browser_pages.py", "browser_expand.py", "browser_signin.py", "browser_plugin.py", "browser_grant.py"))}
    assert {name: hosts for name, hosts in named.items() if hosts} == {}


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
    assert "{at}" in browser_pages.NO_WHERE and "{name}" in browser_pages.NO_LEAVE
    assert all(line.endswith("Do not retry in this turn.") for line in (browser_pages.NO_ROWS, browser_pages.NO_NEXT))


def test_no_entry_is_one_line_that_names_the_host_says_entries_are_read_at_start_and_does_not_say_the_list_ends():
    line = browser_pages.NO_ENTRY.format(host="lists.example")
    assert line == ("There is no entry for lists.example in the machine's config that this session has, so the harness does not know which "
                    "control turns its pages. Entries are read when a session starts. This does not say the list ends. "
                    "Do not retry; tell the person.")
