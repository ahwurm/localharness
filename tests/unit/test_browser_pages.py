"""A site's entry as the machine's config gives it, which addresses are a list, and the proof that a page is another page."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from localharness.tools.builtin import browser_pages
from localharness.tools.builtin.browser_pages import BUSY, INSIDE, POLL_MS, TURN_LINES, Site, entry, find, listed, turned, vetted
from localharness.tools.builtin.browser_plugin import Control, Move, SiteEntry

OLDER = Control(role="button", name="Show earlier items")
SITES = {"lists.example": SiteEntry(lists=["/box/u/0/", "/box/u/1"], older=OLDER)}
LIST = "https://lists.example/box/u/0"


def test_a_host_with_no_entry_has_none_and_an_entry_builds_each_address_without_its_closing_slash():
    assert entry(SITES, "other.example") is None and entry({}, "lists.example") is None and entry(SITES, "") is None
    site = entry(SITES, "lists.example")
    assert site == Site(("https://lists.example/box/u/0", "https://lists.example/box/u/1"), OLDER, None) and set(Site._fields) == {"lists", "older", "move"}
    assert " or ".join(site.lists) == "https://lists.example/box/u/0 or https://lists.example/box/u/1"


def test_an_entry_with_a_move_part_gives_its_site_that_part_and_one_without_gives_none():
    part = Move(archive_key="y", menu_key="m", id_attr="data-thread", back_entry="Home")
    assert entry({"lists.example": SiteEntry(lists=["/box/u/0/"], older=OLDER, move=part)}, "lists.example").move == part
    assert entry(SITES, "lists.example").move is None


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
    named = {f.name: re.findall(r"[a-z0-9-]+\.(?:com|org|net|io|dev)\b", f.read_text()) for f in src.glob("browser_*.py")}
    assert {name: sorted(set(hosts)) for name, hosts in named.items() if hosts} == {
        "browser_search.py": ["bing.com"], "browser_tool.py": ["googlesource.com", "localharness.dev"]}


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
    assert set(TURN_LINES) == {"last", "unknown", "not-one", "slow", "stopped", "unlisted"} and all("Do not retry" in line for line in TURN_LINES.values())
    assert {why for why, line in TURN_LINES.items() if "does not say the list ends" not in line} == {"last", "stopped", "unlisted"}
    assert "may end here" in TURN_LINES["last"] and "probably" in TURN_LINES["last"] and "cannot tell" in TURN_LINES["unknown"]


def test_no_entry_is_one_line_that_names_the_host_says_entries_are_read_at_start_and_does_not_say_the_list_ends():
    line = browser_pages.NO_ENTRY.format(host="lists.example")
    assert "lists.example" in line and "read when a session starts" in line and "does not say the list ends" in line
    assert line.endswith("Do not retry; tell the person.")


class Node:
    def __init__(self, visible=True, enabled=True, inside=0):
        self.visible, self.enabled, self.inside, self.asked = visible, enabled, inside, []

    async def is_visible(self):
        return self.visible

    async def is_enabled(self):
        return self.enabled

    def locator(self, selector):
        self.asked.append(selector)
        return Count(self.inside)


class Count:
    def __init__(self, n):
        self.n = n

    async def count(self):
        return self.n


class Spots:
    def __init__(self, page):
        self.page = page

    async def all(self):
        rounds = self.page.rounds
        return rounds.pop(0) if len(rounds) > 1 else rounds[0]


class Page:
    """A page whose control is looked up by role and name: each round is the nodes one look finds."""

    def __init__(self, *rounds, busy=0):
        self.rounds, self.busy, self.asked, self.waits = [list(r) for r in rounds], busy, [], 0

    def get_by_role(self, role, name, exact):
        self.asked.append((role, name, exact))
        return Spots(self)

    def locator(self, selector):
        self.asked.append(selector)
        return Count(self.busy)

    async def wait_for_timeout(self, ms):
        self.waits += 1
        assert ms == POLL_MS


SITE = entry(SITES, "lists.example")


async def test_the_control_is_looked_up_by_its_role_and_exact_name_and_the_one_clean_match_is_given():
    node = Node()
    page = Page([Node(visible=False), node])
    assert await find(page, SITE, False) is node
    assert page.asked == [("button", "Show earlier items", True), BUSY] and node.asked == [INSIDE]


@pytest.mark.parametrize("rounds, found, want", [
    ([[]], False, "unknown"), ([[]], True, "last"),
    ([[Node(visible=False)]], False, "unknown"), ([[Node(enabled=False)]], False, "unknown"), ([[Node(enabled=False)]], True, "last"),
    ([[Node(), Node()]], True, "not-one"), ([[Node(), Node(), Node(visible=False)]], False, "not-one"),
])
async def test_no_usable_control_is_last_when_one_was_usable_before_and_unknown_when_none_was_and_two_are_never_clicked(rounds, found, want):
    assert await find(Page(*rounds), SITE, found) == want


async def test_a_control_that_is_absent_or_switched_off_is_looked_for_again_for_as_many_looks_as_it_is_given():
    node = Node()
    page = Page([], [Node(enabled=False)], [node])
    assert await find(page, SITE, False, polls=5) is node and page.waits == 2
    page = Page([])
    assert await find(page, SITE, False, polls=3) == "unknown" and page.waits == 3
    page = Page([])
    assert await find(page, SITE, True) == "last" and page.waits == 0


async def test_a_second_visible_match_ends_the_looking_at_once():
    page = Page([], [Node(), Node()])
    assert await find(page, SITE, False, polls=4) == "not-one" and page.waits == 1


@pytest.mark.parametrize("inside", [1, 2])
async def test_a_control_inside_a_row_form_link_dialog_or_menu_is_not_the_one(inside):
    assert await find(Page([Node(inside=inside)]), SITE, True) == "not-one"


async def test_something_ticked_or_a_text_field_with_focus_is_not_clicked_over():
    assert await find(Page([Node()], busy=1), SITE, True) == "not-one"


def test_the_control_is_found_by_the_browsers_own_role_lookup_with_an_exact_name_and_only_two_constants_are_ever_a_selector():
    tree = ast.parse(Path(browser_pages.__file__).read_text())
    body = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "find")
    calls = [n for n in ast.walk(body) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    body = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "_shown")
    calls = [n for n in ast.walk(body) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)] + calls
    role = next(c for c in calls if c.func.attr == "get_by_role")
    assert [k.arg for k in role.keywords] == ["name", "exact"] and role.keywords[1].value.value is True
    assert [ast.unparse(a) for c in calls if c.func.attr == "locator" for a in c.args] == ["INSIDE", "BUSY"]
    assert not any(c.func.attr in {"evaluate", "evaluate_all", "query_selector", "query_selector_all", "eval_on_selector"} for c in calls)


def test_the_places_a_control_may_not_be_name_the_row_form_link_dialog_and_menu_and_not_a_toolbar():
    for word in ("self::tr", "self::li", "self::form", "self::a", "self::dialog", "@role='row'", "@role='listitem'", "@role='form'", "@role='dialog'",
                 "@role='alertdialog'", "@role='link'", "@role='menu'", "@role='menubar'", "@role='alert'", "@href", "@formaction", "@form"):
        assert word in INSIDE, word
    assert "toolbar" not in INSIDE
    for word in ("input[type=checkbox]:checked", "[role=checkbox][aria-checked=true]", "[role=row][aria-selected=true]",
                 "[role=option][aria-selected=true]", "input:focus", "textarea:focus", "select:focus",
                 "[contenteditable]:not([contenteditable=false]):focus"):
        assert word in BUSY, word


async def test_a_duplicate_that_is_drawn_after_the_first_look_is_counted_at_the_second_and_a_hidden_one_never_is():
    node = Node()
    page = Page([node], [node, Node()])
    assert await find(page, SITE, True) is node and await find(page, SITE, True) == "not-one"
    assert await find(Page([Node(visible=False), Node(visible=False), node]), SITE, True) is node


class Handle:
    def __init__(self, inside):
        self.inside = inside

    async def query_selector(self, selector):
        assert selector == INSIDE
        return object() if self.inside else None


@pytest.mark.parametrize("inside, busy, want", [(False, 0, True), (True, 0, False), (False, 1, False), (True, 1, False)])
async def test_the_element_about_to_be_clicked_is_vetted_for_its_place_and_for_anything_ticked_or_typed_in(inside, busy, want):
    assert await vetted(Page([Node()], busy=busy), SITE, Handle(inside)) is want


async def test_a_second_control_that_drew_after_the_first_look_is_counted_again_before_the_click_and_not_one():
    assert await vetted(Page([Node(), Node()]), SITE, Handle(False)) is False
    assert await vetted(Page([Node(), Node(visible=False)]), SITE, Handle(False)) is True


@pytest.mark.parametrize("url, want", [
    ("https://lists.example/box/u/0", "https://lists.example/box/u/0"), ("https://lists.example/box/u/0/", "https://lists.example/box/u/0"),
    ("https://lists.example/box/u/0/#box", "https://lists.example/box/u/0#box"), ("https://lists.example/box/u/0#box", "https://lists.example/box/u/0#box"),
    ("https://lists.example/box/u/0/#box/", "https://lists.example/box/u/0#box/"), ("https://lists.example/box/u/0//", "https://lists.example/box/u/0/"),
])
def test_bare_takes_one_closing_slash_off_the_path_and_leaves_the_fragment_as_written(url, want):
    assert browser_pages.bare(url) == want


FRAGMENTED = {"lists.example": SiteEntry(lists=["/box/u/0/#box", "/box/u/1"], older=OLDER)}


def test_entry_builds_each_list_through_bare_and_lists_plain_is_the_set_of_their_paths():
    site = entry(FRAGMENTED, "lists.example")
    assert site.lists == ("https://lists.example/box/u/0#box", "https://lists.example/box/u/1")
    assert browser_pages.lists_plain(site) == {"https://lists.example/box/u/0", "https://lists.example/box/u/1"}
    assert browser_pages.lists_plain(entry({"lists.example": SiteEntry(lists=["/box/u/0#a", "/box/u/0/#b"], older=OLDER)}, "lists.example")) == {"https://lists.example/box/u/0"}


@pytest.mark.parametrize("url, want", [
    ("https://lists.example/box/u/0#box", True), ("https://lists.example/box/u/0/#box", True), ("https://lists.example/box/u/0#other", False),
    ("https://lists.example/box/u/0", False), ("https://lists.example/box/u/0/", False), ("https://lists.example/box/u/0?a=1#box", False),
    ("https://other.example/box/u/0#box", False), ("https://lists.example/box/u/9#box", False), ("https://lists.example/box/u/1", True),
    ("https://lists.example/box/u/1#box", False)])
def test_listed_is_exact_for_the_loaded_address_fragment_included(url, want):
    assert listed(entry(FRAGMENTED, "lists.example"), url) is want


def test_asked_is_true_for_the_plain_path_of_an_entry_with_a_fragment_and_false_for_a_path_with_one():
    site = entry(FRAGMENTED, "lists.example")
    assert browser_pages.asked(site, "https://lists.example/box/u/0") and browser_pages.asked(site, "https://lists.example/box/u/0/")
    assert browser_pages.asked(site, "https://lists.example/box/u/1") and not browser_pages.asked(site, "https://lists.example/box/u/0#box")
    assert not browser_pages.asked(site, "https://lists.example/box/u/2")


def test_the_unlisted_line_names_the_host_and_says_nothing_was_clicked_and_where_to_look():
    line = TURN_LINES["unlisted"].format(host="lists.example")
    assert line == ("The page at lists.example was not at a list address your entry names, so nothing was clicked. The entry may lack the # part "
                    "the site shows. Do not retry; tell the person to check the entry's list address against the address bar.")
    assert browser_pages.turn_line("unlisted", entry(FRAGMENTED, "lists.example"), "lists.example") == line


def test_the_click_budget_line_says_a_row_of_a_later_page_is_neither_opened_nor_moved_after_it_is_spent():
    assert browser_pages.NO_CLICKS.format(n=50) == ("The harness has clicked a list's control 50 times in this run, the most it may. Do not read further pages "
                                                    "or open or move rows of a later page again; say in your reply where you stopped.")
