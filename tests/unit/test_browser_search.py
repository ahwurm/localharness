"""browser_search on the fake Chromium, with the reader's evaluations canned."""
from __future__ import annotations

import asyncio
import base64
from urllib.parse import quote_plus

import pytest

from localharness.plugins.builtin import BrowserPlugin
from localharness.tools.builtin import browser_search, browser_tool, web_tool
from localharness.tools.builtin.browser_search import BrowserSearchTool
from localharness.tools.builtin.web_tool import UNTRUSTED_BANNER
from tests.unit.test_browser_plugin import (  # noqa: F401  (fixtures)
    FakeError, FakePage, FakeTimeout, cache, install_shell, plugin_ctx, runtime, world)

QUERY = "invented lighthouse keeper recipes"
NEXT = "If web_search has not been tried for this query, use it; otherwise do not repeat either, and report that search failed."
NOT_SHOWN = f"browser_search: Bing did not show results. This is not an empty result. {NEXT}"


def address(query=QUERY):
    return f"https://www.bing.com/search?q={quote_plus(query)}"


def row(n=1, url=None, title=None, snippet=None):
    return [title or f"Title {n}", url or f"https://example.org/{n}", snippet or f"Snippet {n}"]


def seen(*rows, href=None):
    return [href or address(), list(rows)]


def wrapped(url):
    return "https://www.bing.com/ck/a?!&&p=abc&u=a1" + base64.urlsafe_b64encode(url.encode()).decode().rstrip("=") + "&ntb=1"


class Bing:
    """The reader's evaluations in order (the last repeats) and a clock that each wait advances."""

    def __init__(self, world):
        self.world, self.answers, self.evaluations, self.now, self.load_s = world, [seen(row())], 0, 0.0, 0
        world.pages[address()] = (200, "", "text/html")

    async def evaluate(self):
        answer = self.answers[min(self.evaluations, len(self.answers) - 1)]
        self.evaluations += 1
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def bing(world, monkeypatch):
    bing = Bing(world)
    real = FakePage.evaluate

    async def evaluate(page, expression, arg=None):
        return await (bing.evaluate() if expression == browser_search._ENTRIES else real(page, expression, arg))

    async def wait_for_timeout(page, ms):
        bing.now += ms / 1000

    async def on_goto(url):
        if url.startswith("https://www.bing.com/"):
            bing.now += bing.load_s

    monkeypatch.setattr(FakePage, "evaluate", evaluate)
    monkeypatch.setattr(FakePage, "wait_for_timeout", wait_for_timeout)
    monkeypatch.setattr(browser_search, "_now", lambda: bing.now)
    world.on_goto = on_goto
    return bing


@pytest.fixture
def tool(runtime):
    return BrowserSearchTool(runtime)


async def test_entries_become_numbered_results_naming_bing(tool, bing, world):
    bing.answers = [seen(row(1), row(2), row(3))]
    got = await tool.run(query=QUERY, max_results=2)
    assert got.success and got.metadata["result_count"] == 2
    assert got.output == (f"{UNTRUSTED_BANNER}Results from Bing:\n\n1. Title 1\n   https://example.org/1\n   Snippet 1"
                          "\n\n2. Title 2\n   https://example.org/2\n   Snippet 2")
    assert world.gotos[-1] == {"url": address(), "wait_until": "domcontentloaded",
                               "timeout": browser_tool.NAV_TIMEOUT_S * 1000}
    assert world.open_contexts() == 0


async def test_the_redirect_wrapper_is_decoded_and_never_fetched(tool, bing, world):
    target = "https://example.org/a/page?x=1&y=two"
    bing.answers = [seen(row(url=wrapped(target)))]
    got = await tool.run(query=QUERY)
    assert f"\n   {target}\n" in got.output and "/ck/a" not in got.output
    assert [g["url"] for g in world.gotos if "127.0.0.1" not in g["url"]] == [address()]


async def test_titles_and_snippets_are_flattened_and_bad_addresses_dropped(tool, bing):
    bad = ["javascript:void(0)", "https://example.org/a b", "https://example.org/a\nb", "https://example.org/\x07",
           wrapped("file:///etc/hosts"), "https://www.bing.com/ck/a?u=zz", "https://www.bing.com/ck/a?u=a1_w",
           "https://[broken"]
    bing.answers = [seen(*(row(url=u) for u in bad), ["Title", 7, "Snippet"], ["short"], "text",
                         row(title=" An\n  invented\ttitle ", snippet="word\n\n" + "s" * 300))]
    got = await tool.run(query=QUERY, max_results=15)
    assert got.output == (f"{UNTRUSTED_BANNER}Results from Bing:\n\n1. An invented title\n   https://example.org/1\n"
                          f"   word {'s' * 235}")


@pytest.mark.parametrize("href", ["http://www.bing.com/search?q=x", "https://bing.example.org/search?q=x",
                                  "https://www.bing.com/account", "https://[broken", "about:blank"])
async def test_a_wrong_address_is_not_used(tool, bing, href):
    bing.answers = [seen(row(), href=href)]
    got = await tool.run(query=QUERY)
    assert (got.success, got.output, got.error) == (False, "", NOT_SHOWN)


@pytest.mark.parametrize("answer", [seen(), None, ["only one"], [1, []], [address(), "rows"], FakeError("gone")])
async def test_nothing_visible_is_not_shown_never_no_results(tool, bing, answer):
    bing.answers = [answer]
    got = await tool.run(query=QUERY)
    assert (got.success, got.error) == (False, NOT_SHOWN) and "No results" not in got.error


@pytest.mark.parametrize("error", [FakeTimeout("Timeout 30000ms exceeded"), FakeError("net::ERR_FAILED")])
async def test_a_failed_load_is_not_shown(tool, bing, world, error):
    async def fail(url):
        if url == address():
            raise error

    world.on_goto = fail
    got = await tool.run(query=QUERY)
    assert (got.success, got.error) == (False, NOT_SHOWN) and world.open_contexts() == 0


@pytest.mark.parametrize("counts,evaluations", [
    ([0, 0, 1, 2, 3, 3], 6), ([2, None, 2, 2], 4), ([1, 1], 2)])
async def test_only_a_steady_count_ends_the_wait(tool, bing, counts, evaluations):
    bing.answers = [FakeError("Execution context was destroyed") if n is None else seen(*map(row, range(n)))
                    for n in counts]
    got = await tool.run(query=QUERY, max_results=15)
    assert bing.evaluations == evaluations and got.metadata["result_count"] == counts[-1]


@pytest.mark.parametrize("load_s,evaluations", [(0, 21), (30, 11), (45, 1)])
async def test_the_reader_stops_at_the_tools_deadline(tool, bing, load_s, evaluations):
    bing.load_s = load_s
    bing.answers = [seen(*map(row, range(n))) for n in range(1, 40)]
    got = await tool.run(query=QUERY, max_results=15)
    assert bing.evaluations == evaluations and got.success


async def test_the_query_is_only_the_encoded_value(tool, bing, world):
    query = "a&first=9 #frag /../x é"
    world.pages[address(query)] = (200, "", "text/html")
    bing.answers = [seen(row(), href=address(query))]
    assert (await tool.run(query=query)).success
    assert world.gotos[-1]["url"] == "https://www.bing.com/search?q=a%26first%3D9+%23frag+%2F..%2Fx+%C3%A9"


async def test_a_search_that_cannot_get_a_page_in_time_says_the_browser_was_busy(tool, bing, runtime, world):
    await runtime.ensure()
    for _ in range(browser_tool.MAX_CONTEXTS):
        await runtime._slots.acquire()
    tool.timeout_s = 5.2
    got = await tool.run(query=QUERY)
    assert (got.success, got.error) == (False, (
        f"browser_search: the browser was busy or could not start in time. This is not an empty result. {NEXT}"))
    assert address() not in [g["url"] for g in world.gotos]


async def test_two_searches_do_not_overlap(tool, bing, world):
    running, most = 0, 0

    async def on_goto(url):
        nonlocal running, most
        if url == address():
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.05)
            running -= 1

    world.on_goto = on_goto
    got = await asyncio.gather(tool.run(query=QUERY), tool.run(query=QUERY))
    assert [g.success for g in got] == [True, True] and most == 1


async def test_an_unavailable_browser_says_why(tool, bing, world):
    world.launch_error = FakeError("Executable doesn't exist")
    got = await tool.run(query=QUERY)
    assert (got.success, got.error) == (False, (
        f"browser_search is not available on this machine ({browser_tool.NOT_INSTALLED}). "
        f"The person can run `localharness doctor`. {NEXT}"))


async def test_no_browser_search_with_searxng_set(cache, tmp_path, monkeypatch):
    install_shell(cache)
    for url, offered in ((None, True), ("http://searx.example.org/search", False)):
        monkeypatch.setattr(web_tool, "_SEARXNG_URL", url)
        names = [t.info().name for t in await BrowserPlugin().tools(plugin_ctx(tmp_path))]
        assert ("browser_search" in names) is offered and "browser_fetch" in names
