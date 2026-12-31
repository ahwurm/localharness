"""browser_search: Bing's results page read in the headless browser, for when web_search gives nothing."""
from __future__ import annotations

import asyncio
import base64
from urllib.parse import parse_qs, quote_plus, urlsplit

from localharness.tools.base import Tool, ToolResult, ToolSchema
from localharness.tools.builtin.browser_tool import NAV_TIMEOUT_S, BrowserRuntime, RenderError, _now
from localharness.tools.builtin.web_tool import UNTRUSTED_BANNER, WebSearchTool

READ_S = 20
_ENTRIES = """() => [location.href, Array.from(document.querySelectorAll('li.b_algo h2 a'))
  .filter(a => a.checkVisibility({checkVisibilityCSS: true}))
  .map(a => {
    const li = a.closest('li.b_algo'), p = li.querySelector('.b_caption p') || li.querySelector('p');
    return [a.innerText, a.href, p ? p.innerText : ''];
  })]"""
_DESCRIPTION = (
    "Search Bing through the headless browser: title / URL / snippet, like web_search, but slower (about 10 to "
    "15 s). Use it when web_search fails or returns no results. Bing never says that nothing matched; it lists "
    "unrelated results instead, so check that each result answers the query.")
_NEXT = "If web_search has not been tried for this query, use it; otherwise do not repeat either, and report that search failed."
_NOT_SHOWN = f"browser_search: Bing did not show results. This is not an empty result. {_NEXT}"
_NOT_AVAILABLE = ("browser_search is not available on this machine ({reason}). The person can run "
                  f"`localharness doctor`. {_NEXT}")
_BUSY = f"browser_search: the browser was busy or could not start in time. This is not an empty result. {_NEXT}"


async def read_results(api, page, status: int, deadline: float) -> tuple[str, list]:
    """The page's address and its visible entries, once their count is steady or time is up."""
    until, before = min(deadline, _now() + READ_S), 0
    while True:
        try:
            got = await asyncio.wait_for(page.evaluate(_ENTRIES), max(until - _now(), 1))
        except (api.Error, asyncio.TimeoutError):
            got = ["", []]
        if not (isinstance(got, list) and len(got) == 2 and isinstance(got[0], str) and isinstance(got[1], list)):
            raise RenderError("failed")
        href, rows = got
        if (rows and len(rows) == before) or _now() >= until:
            return href, rows
        before = len(rows)
        await page.wait_for_timeout(1000)


def _address(url: str) -> str | None:
    """`url`, unwrapped from Bing's redirect, or None when it is not a plain http(s) address."""
    try:
        parts = urlsplit(url)
        if parts.hostname in ("bing.com", "www.bing.com") and parts.path == "/ck/a":
            wrapped = parse_qs(parts.query).get("u", [""])[0]
            if not wrapped.startswith("a1"):
                return None
            url = base64.urlsafe_b64decode(wrapped[2:] + "=" * (-len(wrapped[2:]) % 4)).decode()
        plain = urlsplit(url).scheme in ("http", "https") and " " not in url and url.isprintable()
    except ValueError:
        return None
    return url if plain else None


def _entries(rows: list) -> list[tuple[str, str, str]]:
    out = []
    for row in rows:
        if isinstance(row, list) and len(row) == 3 and all(isinstance(x, str) for x in row) and (url := _address(row[1])):
            out.append((" ".join(row[0].split()), url, " ".join(row[2].split())[:240]))
    return out


class BrowserSearchTool(Tool):
    timeout_s = NAV_TIMEOUT_S + 20

    def __init__(self, runtime: BrowserRuntime) -> None:
        super().__init__()
        self._runtime = runtime
        # Of two searches started together one failed, 2 tries of 2; cause unknown.
        self._searching = asyncio.Lock()

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="browser_search", group="web",
            gate_family="network", ingest="untrusted", host="safe", result_origin="untrusted",
            description=_DESCRIPTION, parameters=WebSearchTool().info().parameters,
            destructive=False, estimated_tokens=500)

    async def _execute(self, query: str, max_results: int = 5) -> ToolResult:
        deadline = _now() + self.timeout_s - 10
        try:
            async with asyncio.timeout(self.timeout_s - 5), self._searching:
                href, rows = await self._runtime.render(f"https://www.bing.com/search?q={quote_plus(query)}", deadline,
                                                        read=read_results, wait_until="domcontentloaded")
        except RenderError as e:
            return self.err(_NOT_AVAILABLE.format(reason=e.detail) if e.kind == "unavailable" else _NOT_SHOWN)
        except asyncio.TimeoutError:
            return self.err(_BUSY)
        found = _entries(rows)[:max_results] if href.partition("?")[0] == "https://www.bing.com/search" else []
        if not found:
            return self.err(_NOT_SHOWN)
        lines = [f"{i}. {title}\n   {url}\n   {snippet}" for i, (title, url, snippet) in enumerate(found, 1)]
        return self.ok(f"{UNTRUSTED_BANNER}Results from Bing:\n\n" + "\n\n".join(lines), result_count=len(found))
