"""Live: browser_search's reader in real Chromium on an offline page in Bing's shape."""
from __future__ import annotations

import base64
import os
from types import SimpleNamespace

import pytest

from localharness.tools.builtin import browser_plugin, browser_tool
from localharness.tools.builtin.browser_search import BrowserSearchTool
from localharness.tools.builtin.browser_tool import BrowserRuntime

pytestmark = [
    pytest.mark.skipif(not os.environ.get("LOCALHARNESS_LIVE_BROWSER"),
                       reason="live browser opt-in (LOCALHARNESS_LIVE_BROWSER=1)"),
]
# Read at import, before the suite's autouse fixtures point HOME at a temporary directory.
BROWSERS = str(browser_plugin._cache_root())
SANDBOX = os.environ.get("LOCALHARNESS_LIVE_BROWSER_SANDBOX", "on") != "off"
WRAPPED = "https://www.bing.com/ck/a?u=a1" + base64.urlsafe_b64encode(b"https://example.org/one").decode().rstrip("=")
PAGE = f"""<!doctype html><body><ol>
<li class="b_algo"><h2><a href="{WRAPPED}">First invented title</a></h2>
<div class="b_caption"><p>First invented snippet</p></div></li>
<li class="b_algo"><h2><a href="https://example.org/two">Second invented title</a></h2><p>Second invented snippet</p></li>
<li class="b_algo" style="visibility:hidden"><h2><a href="https://example.org/hidden">Hidden</a></h2></li>
<li class="b_algo" style="display:none"><h2><a href="https://example.org/absent">Absent</a></h2></li>
</ol></body>"""


async def _fixtures(route) -> None:
    if not route.request.url.startswith("https://www.bing.com/search?"):
        return await route.abort()
    await route.fulfill(status=200, content_type="text/html", body=PAGE)


async def test_the_reader_returns_the_visible_entries(monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", BROWSERS)
    monkeypatch.setattr(browser_tool, "_cost_route", _fixtures)
    runtime = BrowserRuntime(SimpleNamespace(idle_close_s=120, executable_path="", sandbox=SANDBOX))
    try:
        got = await BrowserSearchTool(runtime).run(query="invented lighthouse keeper recipes")
    finally:
        await runtime.close()
    assert got.success and got.metadata["result_count"] == 2
    assert got.output.endswith(
        "1. First invented title\n   https://example.org/one\n   First invented snippet\n\n"
        "2. Second invented title\n   https://example.org/two\n   Second invented snippet")
