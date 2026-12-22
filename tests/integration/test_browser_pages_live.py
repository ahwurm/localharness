"""Turning a list's pages by clicking its one control on a real Chromium, on invented pages the test serves itself."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import time
from types import SimpleNamespace

import pytest

from localharness.tools.builtin import browser_expand, browser_plugin, browser_tool
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_expand import ExpandEmailTool, Numbers
from localharness.tools.builtin.browser_pages import NO_MORE, NO_NEXT, TURN_LINES
from localharness.tools.builtin.browser_plugin import Control, SiteEntry
from localharness.tools.builtin.browser_signin import AccountReadTool

pytestmark = [
    pytest.mark.real_sockets,
    pytest.mark.skipif(
        not os.environ.get("LOCALHARNESS_LIVE_BROWSER"),
        reason="live browser opt-in (set LOCALHARNESS_LIVE_BROWSER=1 with localharness[browser] and a full Chrome or Chromium installed)"),
]

BROWSERS = str(browser_plugin._cache_root())
SANDBOX = os.environ.get("LOCALHARNESS_LIVE_BROWSER_SANDBOX", "on") != "off"
HOST, LIST = "lists.example", "https://lists.example/box/u/0/"
NAME = "Show earlier items"
SITES = {HOST: SiteEntry(lists=["/box/u/0/"], older=Control(role="button", name=NAME))}
SHOWN = re.compile(r"\[(\d{4})\] Invented mail (\d+) subject")
WRAPS = {"": "{b}", "form": "<form>{b}</form>", "row": "<ul><li>{b}</li></ul>", "link": '<a href="/box/x">{b}</a>',
         "dialog": "<dialog open>{b}</dialog>", "menu": '<div role="menu">{b}</div>'}
LIST_PAGE = """<!doctype html><html><head><meta charset=utf-8></head><body><ul id=l></ul>%(extra)s%(control)s<script>
const C = %(config)s;
let p = 1;
const ids = n => Array.from({length: 12}, (_, i) => 1000 + 12 * (n - 1) + i - (C.shift ? 12 * (C.load - 1) : 0));
const show = (n, keep) => {
  const l = document.getElementById('l');
  if (!keep) l.innerHTML = '';
  for (const id of ids(n)) {
    const li = document.createElement('li');
    li.innerHTML = '<div role="link">Invented mail ' + id + ' subject</div>';
    li.firstChild.onclick = () => { document.body.innerHTML = '<p>The invented mail body</p>'; location.hash = '#m'; };
    l.append(li);
  }
};
show(1);
if (C.fragment) setTimeout(() => { location.hash = C.fragment; }, C.fragment_delay);
const older = document.getElementById('older');
if (C.typing) document.getElementById('t').focus();
if (older) older.onclick = () => {
  if (C.nav === 'navigate') { location.href = '/box/other'; return; }
  if (C.nav === 'popup') { window.open('/box/popup'); return; }
  if (C.nav === 'push') history.pushState(null, '', '/elsewhere');
  if (C.nav === 'push-in') history.pushState(null, '', '/box/u/9/');
  setTimeout(() => {
    if (C.mode === 'nothing') return;
    p++;
    show(p, C.mode === 'append');
    if (C.hash) location.hash = '#p' + p;
    if (p >= C.last) { if (C.remove) older.remove(); else older.disabled = true; }
  }, C.delay);
};
</script></body></html>"""
MOVES = {
    "a second control": "const b = document.getElementById('older'); b.after(b.cloneNode(true))",
    "into a form": "const b = document.getElementById('older'), f = document.createElement('form'); b.replaceWith(f); f.append(b)",
    "for another node": ("const b = document.getElementById('older'), c = b.cloneNode(true); c.id = 'again'; c.onclick = b.onclick; "
                         "b.style.display = 'none'; b.after(c)"),
}


def page(config: dict) -> str:
    control = "" if config["none"] else WRAPS[config["wrap"]].format(b=f'<button id=older{" disabled" if config["off"] else ""}>{NAME}</button>')
    extra = ("<input type=checkbox checked>" if config["ticked"] else "") + ("<input id=t>" if config["typing"] else "")
    return LIST_PAGE % {"extra": extra, "control": control + (f"<button>{NAME}</button>" if config["twice"] else ""), "config": json.dumps(config)}


@pytest.fixture
async def lab(monkeypatch, tmp_path):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", BROWSERS)
    for var in ("LOCALHARNESS_DIR", "LOCALHARNESS_HOME"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    if importlib.util.find_spec("playwright") is None:
        pytest.fail("LOCALHARNESS_LIVE_BROWSER is set but playwright is not installed: uv sync --inexact --extra dev --extra browser")
    cfg = tmp_path / "cfg"
    try:
        browser = bg.trusted_browser(None, cfg)
    except bg.BrowserRefused as e:
        pytest.fail(f"LOCALHARNESS_LIVE_BROWSER is set but no full browser may be used: {e}")
    grant = bg.Grant("live", "reader", (bg.site("lists.example/box"),), (), "", str(browser), bg.now(), expand=True)
    folder = bg.folder(cfg, "live")
    bg.make_private(folder)
    bg.write_grants(folder, (grant,))
    monkeypatch.setattr(browser_expand, "TURN_S", 2)
    lab = SimpleNamespace(served=[], events=[], numbers=Numbers(SITES), loads=0, config=dict(
        delay=0, mode="", last=99, remove=False, shift=False, hash=False, nav="", wrap="", twice=False, ticked=False, typing=False,
        off=False, none=False, load=1, fragment="", fragment_delay=0))

    async def answer(route) -> None:
        url = route.request.url
        if url.split("/")[2] != HOST:
            await route.abort()
            return
        if route.request.resource_type == "document":
            lab.served.append(url.split(HOST)[1])
        listed = route.request.resource_type == "document" and "/box/u/0" in url
        if listed:
            lab.loads += 1
            lab.config["load"] = lab.loads
        await route.fulfill(status=200 if listed else 404, content_type="text/html", body=page(lab.config) if listed else "")

    async def publish(event) -> None:
        lab.events.append(event)

    monkeypatch.setattr(browser_tool, "_cost_route", answer)
    lab.read, lab.expand = (cls(cfg, "live", "reader", publish, SANDBOX, None, lab.numbers) for cls in (AccountReadTool, ExpandEmailTool))
    lab.line = lambda why: TURN_LINES[why].format(name=NAME, host=HOST)
    return lab


def shown(output: str) -> list[int]:
    return [int(subject) for _, subject in SHOWN.findall(output)]


def numbers_of(output: str) -> dict[int, int]:
    return {int(subject): int(n) for n, subject in SHOWN.findall(output)}


async def read(lab):
    return await lab.read.run(url=LIST, max_chars=20000)


async def turn(lab):
    return await lab.read.run(url=LIST, max_chars=20000, next_page=True)


def page_ids(k: int) -> list[int]:
    return list(range(1000 + 12 * (k - 1), 1012 + 12 * (k - 1)))


async def test_pages_two_to_six_are_read_by_clicks_numbered_like_the_first_and_page_ones_numbers_stay_good(lab):
    first = await read(lab)
    assert first.success and shown(first.output) == page_ids(1) and lab.numbers.usable == {HOST}
    for k in range(2, 7):
        got = await turn(lab)
        assert got.success, got.error
        assert shown(got.output) == page_ids(k) and f"[page {k}, chars 0-" in got.output.splitlines()[-1] and got.metadata["page"] == k
    assert (lab.numbers.turns, lab.numbers.clicks, lab.loads) == (5, 15, 6) and set(numbers_of(first.output).values()) <= lab.numbers.live
    assert (await turn(lab)).error == NO_MORE.format(n=5) and lab.loads == 6
    assert [(e.outcome, e.clicked) for e in lab.events] == [("ok", False)] + [("ok", True)] * 5


async def test_a_control_that_does_nothing_is_slow_and_one_that_adds_rows_is_slow_and_the_call_is_given_back_with_its_click_kept(lab):
    for mode in ("nothing", "append"):
        lab.config["mode"], lab.numbers.turns, lab.numbers.clicks = mode, 0, 0
        await read(lab)
        got = await turn(lab)
        assert got.error == lab.line("slow"), mode
        assert (lab.numbers.turns, lab.numbers.clicks) == (0, 1) and (lab.events[-1].outcome, lab.events[-1].clicked) == ("failed", True)


async def test_a_list_that_shifted_a_whole_page_between_two_calls_shows_a_page_already_read_and_is_refused_by_the_proof_across_calls(lab):
    lab.config["shift"] = True
    await read(lab)
    got = await turn(lab)
    assert got.error == NO_NEXT and lab.numbers.on(LIST) == 1 and (lab.numbers.turns, lab.numbers.clicks) == (1, 1)


@pytest.mark.parametrize("remove", [False, True], ids=["switched off", "removed"])
async def test_a_last_page_whose_control_is_switched_off_or_gone_is_probably_the_last_page_for_a_control_that_worked_before(lab, remove):
    lab.config.update(last=2, remove=remove)
    await read(lab)
    assert (await turn(lab)).success
    got = await turn(lab)
    assert got.error == lab.line("last") and "probably" in got.error
    assert lab.numbers.on(LIST) == 2 and lab.numbers.turns == 2


@pytest.mark.parametrize("config", [{"off": True}, {"none": True}], ids=["switched off on every list", "a one-page list"])
async def test_a_control_never_seen_usable_is_not_known_and_the_plain_read_of_such_a_list_is_unharmed(lab, config):
    lab.config.update(config)
    first = await read(lab)
    assert first.success and shown(first.output) == page_ids(1) and lab.numbers.usable == set()
    got = await turn(lab)
    assert got.error == lab.line("unknown") and f'"{NAME}"' in got.error and (lab.numbers.turns, lab.numbers.clicks) == (1, 0)
    assert (lab.events[-1].outcome, lab.events[-1].clicked) == ("failed", False)


async def test_a_site_that_adds_a_fragment_to_its_address_on_each_turn_is_stopped_at_its_first_turn(lab):
    lab.config["hash"] = True
    await read(lab)
    got = await turn(lab)
    assert got.error == lab.line("stopped") and got.output == "" and lab.events[-1].clicked and lab.numbers.on(LIST) == 1


@pytest.mark.parametrize("nav", ["navigate", "popup", "push"], ids=["asks for a document", "opens a window", "leaves the list's address"])
async def test_a_click_that_navigates_opens_a_window_or_leaves_the_list_is_stopped_and_returns_nothing(lab, nav):
    lab.config["nav"] = nav
    await read(lab)
    got = await turn(lab)
    assert got.error == lab.line("stopped") and got.output == "" and lab.events[-1].clicked
    assert "/box/other" not in lab.served and "/box/popup" not in lab.served


async def test_a_click_that_pushes_a_route_inside_the_prefix_that_is_not_a_list_is_stopped_and_gives_no_page(lab):
    lab.config["nav"] = "push-in"
    await read(lab)
    got = await turn(lab)
    assert got.error == lab.line("stopped") and got.output == "" and lab.events[-1].clicked and lab.numbers.on(LIST) == 1


async def test_two_controls_that_match_are_not_clicked(lab):
    lab.config["twice"] = True
    await read(lab)
    got = await turn(lab)
    assert got.error == lab.line("not-one") and (lab.events[-1].outcome, lab.events[-1].clicked) == ("failed", False)
    assert lab.numbers.clicks == 0 and lab.numbers.usable == set()


@pytest.mark.parametrize("wrap", [w for w in WRAPS if w])
async def test_a_control_inside_a_form_a_row_a_link_a_dialog_or_a_menu_is_not_clicked(lab, wrap):
    lab.config["wrap"] = wrap
    await read(lab)
    got = await turn(lab)
    assert got.error == lab.line("not-one") and not lab.events[-1].clicked and lab.numbers.clicks == 0


@pytest.mark.parametrize("config", [{"ticked": True}, {"typing": True}], ids=["something ticked", "a text field with focus"])
async def test_nothing_is_clicked_while_something_is_ticked_or_a_text_field_has_focus(lab, config):
    lab.config.update(config)
    await read(lab)
    got = await turn(lab)
    assert got.error == lab.line("not-one") and not lab.events[-1].clicked


@pytest.mark.parametrize("how", MOVES)
async def test_a_control_that_is_moved_or_swapped_between_the_two_looks_is_not_clicked(lab, monkeypatch, how):
    await read(lab)
    real, looks = browser_expand.find, []

    async def meddling(page, site, found, polls=0):
        looks.append(1)
        if len(looks) == 3:
            await page.evaluate(MOVES[how])
        return await real(page, site, found, polls)

    monkeypatch.setattr(browser_expand, "find", meddling)
    got = await turn(lab)
    assert got.error == lab.line("not-one") and len(looks) == 3 and not lab.events[-1].clicked


async def test_a_row_of_page_three_is_opened_after_two_clicks_in_a_fresh_visit_and_its_text_comes_back(lab):
    await read(lab)
    await turn(lab)
    got = await turn(lab)
    n = numbers_of(got.output)[page_ids(3)[4]]
    loads, clicks = lab.loads, lab.numbers.clicks
    opened = await lab.expand.run(n=n)
    assert opened.success, opened.error
    assert "The invented mail body" in opened.output and lab.loads == loads + 1 and lab.numbers.clicks == clicks + 2
    assert [(e.outcome, e.clicked) for e in lab.events][-1] == ("ok", True)


@pytest.mark.parametrize("delay", [200, 1000, 3000])
async def test_replay_time_of_pages_two_to_six_when_the_page_answers_a_click_after_a_delay(lab, monkeypatch, delay):
    monkeypatch.setattr(browser_expand, "TURN_S", 8)
    lab.config["delay"] = delay
    await read(lab)
    took = []
    for k in range(2, 7):
        start = time.monotonic()
        got = await turn(lab)
        took.append(time.monotonic() - start)
        assert got.success and shown(got.output) == page_ids(k), (k, got.error)
    per_click = (took[-1] - took[0]) / 4
    print(f"\nreplay delay {delay} ms: visit seconds for pages 2..6 {[round(t, 1) for t in took]}; per extra click {per_click:.1f}")
    assert took[-1] < 48


def named_fragment(lab, fragment: str = "#box") -> None:
    lab.config["fragment"] = fragment
    lab.numbers.sites = {HOST: SiteEntry(lists=["/box/u/0/" + fragment], older=Control(role="button", name=NAME))}


async def test_a_list_whose_address_gets_a_fragment_on_load_and_keeps_it_is_paged_when_the_entry_names_it(lab):
    named_fragment(lab)
    assert shown((await read(lab)).output) == page_ids(1)
    for k in range(2, 5):
        got = await turn(lab)
        assert got.success, got.error
        assert shown(got.output) == page_ids(k)
    assert (lab.numbers.turns, lab.numbers.clicks) == (3, 6)


async def test_the_same_list_with_an_entry_that_does_not_name_the_fragment_is_unlisted_before_its_first_click(lab):
    lab.config["fragment"] = "#box"
    await read(lab)
    got = await turn(lab)
    assert got.error == lab.line("unlisted") and (lab.numbers.turns, lab.numbers.clicks) == (1, 0)
    assert (lab.events[-1].outcome, lab.events[-1].clicked) == ("failed", False)


async def test_a_list_whose_fragment_appears_a_moment_after_the_load_is_paged(lab):
    named_fragment(lab)
    lab.config["fragment_delay"] = 700
    await read(lab)
    got = await turn(lab)
    assert got.success, got.error
    assert shown(got.output) == page_ids(2)


async def test_a_list_with_the_fragment_that_changes_it_on_each_turn_is_still_stopped_at_its_first_turn(lab):
    named_fragment(lab)
    lab.config["hash"] = True
    await read(lab)
    got = await turn(lab)
    assert got.error == lab.line("stopped") and lab.events[-1].clicked and lab.numbers.on(LIST) == 1
