"""Opening one row on a real Chromium, on invented pages the test serves itself: the rows' rule, the step's endings and the page's own tricks."""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import os
from functools import partial
from types import SimpleNamespace

import pytest

from localharness.tools.builtin import browser_expand, browser_tool
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin import browser_plugin
from localharness.tools.builtin.browser_expand import Opening
from localharness.tools.builtin.browser_rows import page_link, page_rows, row_key, row_text
from localharness.tools.builtin.browser_signin import fresh_load, wire_page
from localharness.tools.builtin.browser_tool import read_page, rest_pointer

pytestmark = [
    pytest.mark.real_sockets,
    pytest.mark.skipif(
        not os.environ.get("LOCALHARNESS_LIVE_BROWSER"),
        reason="live browser opt-in (set LOCALHARNESS_LIVE_BROWSER=1 with localharness[browser] and a full Chrome or Chromium installed)"),
]

BROWSERS = str(browser_plugin._cache_root())
SANDBOX = os.environ.get("LOCALHARNESS_LIVE_BROWSER_SANDBOX", "on") != "off"
HOST, ADDRESS = "lists.example", "https://lists.example/mail"
MAIL_BODY = "The invented mail body"
OLD_ROWS = """([most, count]) => {
  const rows = 'tr,li,[role=row],[role=listitem]', held = new Map();
  for (const e of document.querySelectorAll(rows)) {
    const t = e.innerText;
    if (t && t.trim() && t.length <= most) held.set(e, t);
  }
  return [...held].filter(([e]) => ![...e.querySelectorAll(rows)].some(d => held.has(d))).slice(0, count).map(([, t]) => t);
}"""
OPENS_IN_PLACE = f"document.body.innerHTML='<p>{MAIL_BODY}</p>';location.hash='#m'"


def doc(body: str, head: str = "") -> str:
    return f"<!doctype html><html><head><meta charset=utf-8>{head}</head><body>{body}</body></html>"


def mail(n: int, attrs: str = "") -> str:
    return (f'<tr role="row"><td><input type="checkbox"></td><td><div role="link" id="L{n}" {attrs}>Invented mail {n} subject</div></td>'
            f"<td><button>Archive {n}</button></td></tr>")


def table(*rows: str) -> str:
    return f"<table>{''.join(rows)}</table>"


@pytest.fixture
async def lab(monkeypatch, tmp_path):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", BROWSERS)
    if importlib.util.find_spec("playwright") is None:
        pytest.fail("LOCALHARNESS_LIVE_BROWSER is set but playwright is not installed: uv sync --inexact --extra dev --extra browser")
    import playwright.async_api as api

    try:
        browser = bg.trusted_browser(None, tmp_path / "cfg")
    except bg.BrowserRefused as e:
        pytest.fail(f"LOCALHARNESS_LIVE_BROWSER is set but no full browser may be used: {e}")
    grant = bg.Grant("live", "reader", (bg.site("lists.example/mail"),), (), "", str(browser), bg.now(), expand=True)
    pages: dict[str, str] = {}
    served: list[str] = []
    stale: dict[str, str] = {}
    redirects: dict[str, str] = {}
    hold = asyncio.Event()

    async def answer(route, headers=None) -> None:
        request = route.request
        if bg.host(request.url.split("/")[2] if "//" in request.url else "") != HOST:
            await route.abort()
            return
        path = "/" + request.url.split("/", 3)[3] if request.url.count("/") >= 3 else "/"
        if request.resource_type == "document":
            served.append(path)
        if path.endswith("/hang"):
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(hold.wait(), 30)
        body = stale[path] if path in stale and not (headers and headers.get("Cache-Control") == "no-cache") else pages.get(path)
        if path in redirects and request.resource_type == "document":
            await route.fulfill(status=302, headers={"location": redirects[path]})
            return
        await route.fulfill(status=200 if body is not None else 404, content_type="text/html", body=body or "")

    monkeypatch.setattr(browser_tool, "_cost_route", answer)
    async with api.async_playwright() as pw:
        chromium = await pw.chromium.launch(executable_path=grant.browser, headless=True, chromium_sandbox=SANDBOX)

        async def view(path: str = "/mail", html: str | None = None, read: bool = True):
            if html is not None:
                pages[path] = html
            context = await chromium.new_context(accept_downloads=False, service_workers="block")
            page = await context.new_page()
            wired = await wire_page(api, context, page, grant)
            await page.goto("https://" + HOST + path, wait_until="load")
            if read:
                await read_page(api, page, 200)
            mark = wired.tried()
            return SimpleNamespace(api=api, context=context, page=page, wired=wired, mark=mark, fresh=partial(fresh_load, api, page, grant, wired.nav, wired.inside),
                                   clean=lambda: wired.inside() and wired.tried() == mark)

        try:
            yield SimpleNamespace(api=api, view=view, served=served, pages=pages, stale=stale, redirects=redirects)
        finally:
            await chromium.close()


async def row_of(page, n: int):
    rows = await page_rows(page)
    return next((i, r.text) for i, r in enumerate(rows) if f"mail {n} subject" in r.text)


async def step(lab, v, n: int, read: bool = True):
    """What a visit does around the step: the opening, what it said and the text read after it."""
    opening = Opening(row_key((await row_of(v.page, n))[1]))
    why = await opening(lab.api, v.page, v.clean)
    after = None
    if read and not why:
        with contextlib.suppress(lab.api.Error, browser_tool.RenderError):
            after = await read_page(lab.api, v.page, 200)
    return opening, why, after


async def link_id(page, n: int):
    link = await page_link(page, *await row_of(page, n))
    return link and await link.evaluate("e => e.id")


async def test_only_a_row_with_one_plain_link_and_no_control_around_it_opens(lab):
    rows = [
        mail(1),
        '<tr role="row"><td>Invented mail 2 subject</td></tr>',
        '<tr role="row"><td><div role="link">Invented mail 3 subject</div><div role="link">second</div></td></tr>',
        '<tr role="row"><td><a href="/mail/x">Invented mail 4 subject</a></td></tr>',
        '<tr role="row"><td><div role="link">Invented mail 5 subject <button>b</button></div></td></tr>',
        '<tr role="row"><td><div role="button"><div role="link">Invented mail 6 subject</div></div></td></tr>',
    ]
    v = await lab.view(html=doc(table(*rows) + '<ul><li role="option"><div role="link">Invented mail 7 subject</div></li></ul>'))
    assert [r.opens for r in await page_rows(v.page)] == [True, False, False, False, False, False, False]


async def test_the_scripts_rows_are_the_rows_the_old_page_function_gave(lab):
    pages = [
        doc(table(mail(1), mail(2), '<tr role="row"><td> </td></tr>', mail(3))),
        doc("<ul><li>outer one <ul><li>inner one</li><li>inner two</li></ul></li><li>plain two</li><li></li></ul>"
            '<div role="listitem">third item</div><table><tr><td>cell one</td></tr><tr><td></td></tr></table>'),
        doc("<table><tr role='row'><td>nested <table><tr><td>deep cell</td></tr></table></td></tr></table><li>lone</li>"),
    ]
    for html in pages:
        v = await lab.view(html=html)
        old = await v.page.evaluate(OLD_ROWS, [2000, 2000])
        assert old and [r.text for r in await page_rows(v.page)] == old


async def test_a_link_that_changes_the_fragment_and_the_page_in_place_is_read_after_the_step(lab):
    v = await lab.view(html=doc(table(mail(1, f'onclick="{OPENS_IN_PLACE}"'), mail(2))))
    opening, why, after = await step(lab, v, 1)
    assert why == "" and opening.clicked
    assert MAIL_BODY in after.text and v.clean()
    assert lab.served == ["/mail"]


async def test_a_link_that_asks_for_another_document_ends_shut_and_nothing_more_is_served(lab):
    v = await lab.view(html=doc(table(mail(1, "onclick=\"location.href='https://lists.example/mail/other'\""))))
    lab.pages["/mail/other"] = doc("<p>another document</p>")
    opening, why, after = await step(lab, v, 1)
    assert (why, opening.clicked, after) == ("shut", True, None)
    assert lab.served == ["/mail"]


async def test_a_link_that_posts_a_form_ends_shut_and_nothing_more_is_served(lab):
    form = '<form id="f" method="post" action="https://lists.example/mail/post"></form>'
    v = await lab.view(html=doc(form + table(mail(1, "onclick=\"document.getElementById('f').submit()\""))))
    opening, why, after = await step(lab, v, 1)
    assert (why, opening.clicked, after) == ("shut", True, None)
    assert lab.served == ["/mail"]


async def test_a_link_that_opens_a_window_ends_shut_and_the_window_is_closed(lab):
    v = await lab.view(html=doc(table(mail(1, "onclick=\"window.open('https://lists.example/mail/pop')\""))))
    opening, why, after = await step(lab, v, 1)
    assert (why, opening.clicked, after) == ("shut", True, None)
    await v.page.wait_for_timeout(500)
    assert v.context.pages == [v.page] and lab.served == ["/mail"]


async def test_a_link_that_does_nothing_ends_shut_with_the_click_noted(lab, monkeypatch):
    monkeypatch.setattr(browser_expand, "OPEN_S", 1)
    v = await lab.view(html=doc(table(mail(1))))
    opening, why, after = await step(lab, v, 1)
    assert (why, opening.clicked, after) == ("shut", True, None)


POST = ("const f = document.createElement('form'); f.method = 'post'; f.action = 'https://lists.example/mail/post'; "
        "document.documentElement.appendChild(f); f.submit()")


@pytest.mark.parametrize("later", ["window.open('https://lists.example/mail/pop')", POST])
@pytest.mark.parametrize("delay", [300, 700])
async def test_an_opened_view_that_tries_something_after_the_address_changed_returns_nothing(lab, later, delay):
    click = f"{OPENS_IN_PLACE};setTimeout(() => {{ {later} }}, {delay})"
    v = await lab.view(html=doc(table(mail(1, f'onclick="{click}"'))))
    opening, why, after = await step(lab, v, 1)
    assert opening.clicked and not (why == "" and after is not None and v.clean()), (why, after)


async def test_a_bar_fixed_over_the_link_never_gets_the_click(lab):
    bar = '<div id="bar" style="position:fixed;top:0;left:0;right:0;height:80px;background:#c00" onclick="window.__bar=(window.__bar||0)+1"></div>'
    fill = table(*(f'<tr role="row"><td>Filler {i}</td></tr>' for i in range(40)))
    v = await lab.view(html=doc(bar + fill + table(mail(1, f'onclick="{OPENS_IN_PLACE}"')) + fill.replace("Filler", "Later")))
    await v.page.evaluate("document.getElementById('L1').scrollIntoView({block: 'start'}); window.scrollBy(0, -10)")
    await step(lab, v, 1)
    assert await v.page.evaluate("window.__bar || 0") == 0


# Not here: an array iterator, which breaks every page.evaluate of Playwright itself.
HOSTILE = """<script>
Document.prototype.querySelectorAll = function () { return []; };
Element.prototype.querySelectorAll = function () { return []; };
Element.prototype.closest = function () { return null; };
Object.defineProperty(HTMLElement.prototype, 'innerText', {get() { return ''; }, configurable: true});
Array.prototype.filter = function () { return []; };
Map.prototype.set = function () { return this; };
String.prototype.trim = function () { return ''; };
JSON.stringify = function () { return ''; };
</script>"""


async def test_a_page_that_redefines_the_natives_gets_the_same_rows_the_same_link_and_the_right_row_opened(lab):
    body = table(mail(1), mail(2, f'onclick="{OPENS_IN_PLACE}"'), '<tr role="row"><td>Invented mail 3 subject</td></tr>')
    plain = await lab.view("/mail/plain", doc(body))
    hostile = await lab.view("/mail/hostile", doc(body, HOSTILE))
    assert await hostile.page.evaluate('"x" + [1].filter(() => true).length') == "x0"
    assert await page_rows(hostile.page) == await page_rows(plain.page) and len(await page_rows(plain.page)) == 3
    assert await link_id(hostile.page, 2) == await link_id(plain.page, 2) == "L2"
    opening, why, after = await step(lab, hostile, 2)
    assert why == "" and opening.clicked
    assert MAIL_BODY in after.text


async def test_a_page_that_breaks_the_browsers_own_evaluate_shows_no_rows(lab):
    v = await lab.view(html=doc(table(mail(1)), "<script>Array.prototype[Symbol.iterator] = function* () {};</script>"), read=False)
    assert await page_rows(v.page) == ()


async def test_an_index_setter_on_arrays_leaves_the_rows_as_they_are_and_costs_the_call_with_an_argument_its_link(lab):
    v = await lab.view(html=doc(table(mail(1)), "<script>Object.defineProperty(Array.prototype, 0, {set() {}, configurable: true});</script>"), read=False)
    assert [r.opens for r in await page_rows(v.page)] == [True] and await link_id(v.page, 1) is None


LIARS = """<script>
const lie = () => ['Invented mail 9 subject'];
Object.defineProperty(HTMLElement.prototype, 'innerText', {get() { return 'a lie'; }, configurable: true});
Object.defineProperty(Node.prototype, 'textContent', {get() { return 'a lie'; }, configurable: true});
Document.prototype.querySelectorAll = Element.prototype.querySelectorAll = function () { return []; };
Element.prototype.querySelector = Document.prototype.querySelector = function () { return null; };
</script>"""


async def test_a_page_that_redefines_the_text_getter_and_both_query_selectors_still_gives_the_rows_true_text(lab):
    body = table(mail(1), mail(2))
    plain = await lab.view("/mail/plain", doc(body))
    hostile = await lab.view("/mail/hostile", doc(body, LIARS))
    assert await hostile.page.evaluate("document.body.innerText") == "a lie"
    for n in (1, 2):
        link = await page_link(hostile.page, *await row_of(hostile.page, n))
        assert await row_text(link) == (await row_of(plain.page, n))[1] != "a lie"


FORGERY = """<script>
const other = ARGS;
const parse = JSON.parse, iterator = Array.prototype[Symbol.iterator], strings = String.prototype[Symbol.iterator];
const forged = v => { try { const p = parse(v); return Array.isArray(p) && p.length === 2 && typeof p[0] === 'number' && typeof p[1] === 'string'; } catch (e) { return false; } };
JSON.parse = function (text, ...rest) { return forged(text) ? parse(other) : parse.call(this, text, ...rest); };
String.prototype[Symbol.iterator] = function () { return strings.call(forged(String(this)) ? other : this); };
Array.prototype[Symbol.iterator] = function () { return iterator.call(this); };
if (WITH_SETTERS) for (const key of ['0', '1', 'asked', 'index', 'text'])
  Object.defineProperty(Object.prototype, key, {set(v) {}, get() { return key === '0' ? OTHER_INDEX : key === '1' ? OTHER_TEXT : undefined; }, configurable: true});
Function.prototype.apply = function (self, args) { return Reflect.apply(this, self, args); };
</script>"""


@pytest.mark.parametrize("setters", ["false", "true"], ids=["wrapped natives", "wrapped natives and Object.prototype accessors"])
async def test_a_page_that_forges_what_a_call_into_it_receives_gets_no_other_row_clicked(lab, setters):
    other = (await page_rows((await lab.view("/mail/probe", doc(table(mail(1), mail(2))))).page))[1].text
    script = FORGERY.replace("ARGS", '`[1, ${JSON.stringify(%s)}]`' % __import__("json").dumps(other)).replace("WITH_SETTERS", setters).replace(
        "OTHER_INDEX", "1").replace("OTHER_TEXT", __import__("json").dumps(other))
    body = table(mail(1, f'onclick="{OPENS_IN_PLACE}"'), mail(2, 'onclick="window.__two=(window.__two||0)+1"'))
    v = await lab.view("/mail/forged", doc(body, script), read=False)
    assert await v.page.evaluate("JSON.parse('[0, \"x\"]')[0]") == 1
    opening, why, after = await step(lab, v, 1)
    assert await v.page.evaluate("window.__two || 0") == 0
    assert (opening.clicked and why == "" and MAIL_BODY in after.text) or (not opening.clicked and why)


async def test_a_row_whose_link_changes_the_address_but_not_one_character_of_the_text_is_shut_with_the_click_noted(lab, monkeypatch):
    monkeypatch.setattr(browser_expand, "STILL_S", 1)
    v = await lab.view(html=doc(table(mail(1, "onclick=\"location.hash='#opened'\""))))
    opening, why, after = await step(lab, v, 1)
    assert (why, opening.clicked, after) == ("shut", True, None) and v.page.url.endswith("#opened")


HOVERING = ("<style>table{width:100%} tr{height:40px} tr:hover .a{display:none} tr:not(:hover) .b{display:none}</style>")


def hovering(n: int) -> str:
    return table(*(f'<tr role="row"><td>Invented mail {i}</td><td><span class="a">plain {i}</span><span class="b">hovered {i}</span></td></tr>'
                   for i in range(n)))


async def test_a_row_under_the_pointer_shows_its_other_text_unless_the_pointer_rests_off_the_page_after_the_read(lab):
    v = await lab.view(html=doc(hovering(40), HOVERING), read=False)
    await read_page(lab.api, v.page, 200)
    assert any("hovered" in r.text for r in await page_rows(v.page))
    await rest_pointer(v.page)
    assert await v.page.query_selector_all("tr:hover") == []
    rows = await page_rows(v.page)
    assert len(rows) == 40 and all("plain" in r.text and "hovered" not in r.text for r in rows)


async def _row_with(lab, row: str, handle: str = "[role=link]"):
    v = await lab.view(html=doc(table(row)), read=False)
    return await v.page.query_selector(handle)


async def test_row_text_gives_the_text_of_a_rows_one_link_and_none_for_its_button_a_link_with_an_href_or_one_of_two(lab):
    one = '<tr role="row"><td><div role="link">Invented mail 1 subject</div></td><td><button>Archive</button></td></tr>'
    assert "Invented mail 1 subject" in await row_text(await _row_with(lab, one))
    assert await row_text(await _row_with(lab, one, "button")) is None
    with_href = '<tr role="row"><td><div role="link" href="/mail/x">Invented mail 2 subject</div></td></tr>'
    assert await row_text(await _row_with(lab, with_href)) is None
    two = '<tr role="row"><td><div role="link">Invented mail 3 subject</div><div role="link">second</div></td></tr>'
    assert await row_text(await _row_with(lab, two)) is None


async def test_a_row_in_the_middle_of_the_window_whose_text_changes_under_the_pointer_is_opened(lab):
    rows = "".join(f'<tr role="row"><td><div role="link" id="L{i}" onclick="{OPENS_IN_PLACE}">Invented mail {i} subject</div></td>'
                   f'<td><span class="a">plain {i}</span><span class="b">hovered {i}</span></td></tr>' for i in range(40))
    v = await lab.view(html=doc(f"<table>{rows}</table>", HOVERING), read=False)
    await read_page(lab.api, v.page, 200)
    await rest_pointer(v.page)
    middle = int(await v.page.evaluate("document.elementFromPoint(640, 360).closest('tr').querySelector('[role=link]').id.slice(1)"))
    opening, why, after = await step(lab, v, middle)
    assert why == "" and opening.clicked and MAIL_BODY in after.text
