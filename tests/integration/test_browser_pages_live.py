"""Reading the next page of a list on a real Chromium, on invented pages the test serves itself."""
from __future__ import annotations

import importlib.util
import os
import re
from types import SimpleNamespace

import pytest

from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin import browser_pages, browser_plugin, browser_tool
from localharness.tools.builtin.browser_expand import ExpandEmailTool, Numbers
from localharness.tools.builtin.browser_pages import NO_NEXT
from localharness.tools.builtin.browser_signin import AccountReadTool

pytestmark = [
    pytest.mark.real_sockets,
    pytest.mark.skipif(
        not os.environ.get("LOCALHARNESS_LIVE_BROWSER"),
        reason="live browser opt-in (set LOCALHARNESS_LIVE_BROWSER=1 with localharness[browser] and a full Chrome or Chromium installed)"),
]

BROWSERS = str(browser_plugin._cache_root())
SANDBOX = os.environ.get("LOCALHARNESS_LIVE_BROWSER_SANDBOX", "on") != "off"
HOST, LIST = "lists.example", "https://lists.example/mail/u/0/"
SITE = browser_pages.Site(re.compile(r"https://lists\.example/mail/u/[0-9]+/?"), "#p{n}", "https://lists.example/mail/u/<n>/")
SHOWN = re.compile(r"\[(\d{4})\] Invented mail (\d+) subject")
LIST_PAGE = """<!doctype html><html><head><meta charset=utf-8></head><body><ul id=l></ul><script>
const mode = %r, found = location.hash.match(/p(\\d+)$/);
let p = found ? +found[1] : 1;
if (mode === 'ignores') p = 1;
if (mode === 'falls back' && p > 2) p = 1;
for (let i = 0; i < 12; i++) {
  const li = document.createElement('li');
  li.innerHTML = '<div role="link">Invented mail ' + (100 * (p - 1) + i) + ' subject</div>';
  document.getElementById('l').append(li);
}
if (mode === 'rewrites') history.replaceState(null, '', '#renamed');
if (mode === 'navigates') { location.hash = '#elsewhere'; setTimeout(() => { location.href = '/mail/other'; }, 0); }
</script></body></html>"""
OPENED = "<!doctype html><html><body><p>The invented mail body</p></body></html>"


@pytest.fixture
async def lab(monkeypatch, tmp_path):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", BROWSERS)
    if importlib.util.find_spec("playwright") is None:
        pytest.fail("LOCALHARNESS_LIVE_BROWSER is set but playwright is not installed: uv sync --inexact --extra dev --extra browser")
    cfg = tmp_path / "cfg"
    try:
        browser = bg.trusted_browser(None, cfg)
    except bg.BrowserRefused as e:
        pytest.fail(f"LOCALHARNESS_LIVE_BROWSER is set but no full browser may be used: {e}")
    grant = bg.Grant("live", "reader", (bg.site("lists.example/mail"),), (), "", str(browser), bg.now(), expand=True)
    folder = bg.folder(cfg, "live")
    bg.make_private(folder)
    bg.write_grants(folder, (grant,))
    monkeypatch.setitem(browser_pages.SITES, HOST, SITE)
    lab = SimpleNamespace(mode="serves by fragment", served=[], events=[], numbers=Numbers())

    async def answer(route) -> None:
        url = route.request.url
        if url.split("/")[2] != HOST:
            await route.abort()
            return
        if route.request.resource_type == "document":
            lab.served.append(url.split(HOST)[1])
        body = LIST_PAGE % lab.mode if "/mail/u/" in url else OPENED if "/mail/m" in url else None
        await route.fulfill(status=200 if body else 404, content_type="text/html", body=body or "")

    async def publish(event) -> None:
        lab.events.append(event)

    monkeypatch.setattr(browser_tool, "_cost_route", answer)
    lab.read, lab.expand = (cls(cfg, "live", "reader", publish, SANDBOX, None, lab.numbers) for cls in (AccountReadTool, ExpandEmailTool))
    return lab


def shown(output: str) -> list[int]:
    return [int(subject) for _, subject in SHOWN.findall(output)]


async def test_a_site_that_serves_its_rows_by_fragment_gives_page_two_numbered_and_page_one_stays_good(lab):
    one = await lab.read.run(url=LIST, max_chars=20000)
    two = await lab.read.run(url=LIST, max_chars=20000, next_page=True)
    assert one.success and two.success, (one.error, two.error)
    assert shown(one.output) == list(range(12)) and shown(two.output) == list(range(100, 112))
    assert "[page 2, chars 0-" in two.output.splitlines()[-1] and two.metadata["page"] == 2 and "#" not in two.metadata["url"]
    assert [(e.outcome, e.clicked) for e in lab.events] == [("ok", False), ("ok", False)]
    assert lab.served == ["/mail/u/0/", "/mail/u/0/"]
    again = await lab.read.run(url=LIST, max_chars=20000, next_page=True)
    assert shown(again.output) == list(range(200, 212))


async def test_a_site_that_ignores_the_fragment_is_told_there_is_no_further_page(lab):
    lab.mode = "ignores"
    await lab.read.run(url=LIST, max_chars=20000)
    got = await lab.read.run(url=LIST, max_chars=20000, next_page=True)
    assert got.error == NO_NEXT and lab.numbers.page[LIST.rstrip("/")] == 1


async def test_a_site_that_serves_page_two_and_page_one_again_for_page_three_is_refused_at_page_three(lab):
    lab.mode = "falls back"
    await lab.read.run(url=LIST, max_chars=20000)
    assert shown((await lab.read.run(url=LIST, max_chars=20000, next_page=True)).output) == list(range(100, 112))
    assert (await lab.read.run(url=LIST, max_chars=20000, next_page=True)).error == NO_NEXT


async def test_a_site_that_rewrites_its_fragment_after_it_loads_is_read_all_the_same(lab):
    lab.mode = "rewrites"
    await lab.read.run(url=LIST, max_chars=20000)
    got = await lab.read.run(url=LIST, max_chars=20000, next_page=True)
    assert got.success and shown(got.output) == list(range(100, 112))


async def test_a_page_whose_script_moves_to_another_address_is_held_where_it_is_as_a_read_is(lab):
    lab.mode = "navigates"
    await lab.read.run(url=LIST, max_chars=20000)
    await lab.read.run(url=LIST, max_chars=20000, next_page=True)
    assert "/mail/other" not in lab.served
