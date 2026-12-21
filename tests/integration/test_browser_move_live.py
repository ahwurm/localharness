"""Moving one mail on a real Chromium, on an invented page the test serves itself that records every key, click and input and has Delete and Report spam beside Archive."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from localharness.tools.builtin.browser_expand import Turn
from localharness.tools.builtin.browser_move import Moving
from localharness.tools.builtin.browser_pages import entry
from localharness.tools.builtin.browser_plugin import Control, Move, SiteEntry
from localharness.tools.builtin.browser_rows import box_text, ident_of, page_box, page_rows, page_state, row_key
from localharness.tools.builtin.browser_tool import rest_pointer
from tests.integration import test_browser_expand_live as live

lab, pytestmark = live.lab, live.pytestmark
PATH, HOST = "/mail/u/0/", "lists.example"
LIST, HOSTS = f"https://{HOST}{PATH}", frozenset({HOST})
OLDER = Control(role="button", name="Show earlier items")


@pytest.fixture(autouse=True)
def apart(monkeypatch, tmp_path):
    for var in ("LOCALHARNESS_DIR", "LOCALHARNESS_HOME"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def site(key: str = "y"):
    move = Move(archive_key=key, menu_key="m", id_attr="data-thread", back_entry="Home", not_places=["Dump"])
    return entry({HOST: SiteEntry(lists=[PATH], older=OLDER, move=move)}, HOST)


STYLE = ("<style>[role=checkbox]{display:inline-block;width:16px;height:16px;border:1px solid} [role=row]:hover .a{display:none} "
         "[role=row]:not(:hover) .b{display:none} [role=row]{height:40px}</style>")
SCRIPT = """<script>
window.log = {keys: [], clicks: [], inputs: [], deletes: 0, spam: 0, other: 0};
const ticked = () => [...document.querySelectorAll('[role=row] [role=checkbox][aria-checked=true]')];
const typed = () => document.activeElement && document.activeElement.tagName === 'INPUT';
document.addEventListener('keydown', e => {
  log.keys.push(e.key);
  if (!['y', 'x'].includes(e.key)) log.other++;
  if ((e.key === 'y' || e.key === 'x') && !typed() && !window.off) {
    e.preventDefault();
    for (const box of ticked()) if (!window.instead) box.closest('[role=row]').remove();
    if (window.also) document.querySelector('[role=row]').remove();
    if (window.instead) { const first = document.querySelector('[role=row]'); first.remove(); }
  }
}, true);
document.addEventListener('click', e => log.clicks.push(e.target.getAttribute('role') || e.target.id || e.target.tagName), true);
document.addEventListener('input', e => log.inputs.push(e.data));
document.getElementById('delete').onclick = () => log.deletes++;
document.getElementById('spam').onclick = () => log.spam++;
const rows = (n) => Array.from({length: 4}, (_, i) => row('18c2f0a1' + String(1000 + 100 * n + i), 'mail ' + (100 * n + i)));
function row(id, name) {
  const r = document.createElement('div');
  r.setAttribute('role', 'row');
  r.innerHTML = '<div role="checkbox" aria-checked="false" tabindex="0"></div><span role="link" data-thread="' + id + '">Invented ' + name +
    ' subject</span><span class="a"> plain</span><span class="b"> hovered</span>';
  r.firstChild.onclick = () => r.firstChild.setAttribute('aria-checked', r.firstChild.getAttribute('aria-checked') === 'true' ? 'false' : 'true');
  return r;
}
let p = 1;
const list = document.getElementById('list');
if (!list.children.length) for (const r of rows(p)) list.append(r);
document.getElementById('older').onclick = () => { p++; list.innerHTML = ''; for (const r of rows(p)) list.append(r); };
</script>"""


def page(rows: str = "", outside: str = "") -> str:
    return (f'<!doctype html><html><head><meta charset=utf-8>{STYLE}</head><body><div id="bar"><button id="archive">Archive</button>'
            f'<button id="delete">Delete</button><button id="spam">Report spam</button><button id="older">Show earlier items</button></div>{outside}'
            f'<div role="table" id="list">{rows}</div>{SCRIPT}</body></html>')


def row(ident: str, n: int, ticked: bool = False, extra: str = "") -> str:
    return (f'<div role="row"><div role="checkbox" aria-checked="{str(ticked).lower()}" tabindex="0" onclick="this.setAttribute(\'aria-checked\', '
            f'this.getAttribute(\'aria-checked\') === \'true\' ? \'false\' : \'true\')"></div><span role="link" data-thread="{ident}">'
            f'Invented mail {n} subject</span><span class="a"> plain {n}</span><span class="b"> hovered {n}</span>{extra}</div>')


ROWS = "".join(row(f"18c2f0a1b3c4d5{n:02d}", n) for n in range(10, 14))


async def opened(lab, html: str):
    return await lab.view(PATH, html)


async def log(v) -> dict:
    return await v.page.evaluate("window.log")


def untouched(got: dict, keys: set[str]) -> None:
    assert got["deletes"] == got["spam"] == got["other"] == 0 and set(got["keys"]) <= keys and got["inputs"] == []
    assert all(c in ("checkbox", "older") for c in got["clicks"])


async def moving(lab, v, folder: Path, n: int = 0, key: str = "y", turn: Turn | None = None):
    await rest_pointer(v.page)
    rows = await page_rows(v.page)
    step = Moving(row_key(rows[n].text), "archive", site(key), 1, folder, "mail-reader", LIST, HOSTS, n, turn)
    return step, await step(lab.api, v.page, v.clean)


async def test_a_row_is_ticked_and_archived_with_one_key_and_nothing_that_deletes_or_reports_spam_is_reached(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    step, why = await moving(lab, v, tmp_path, 2)
    got = await log(v)
    assert why == "done" and step.pressed == "archive" and step.clicked and step.seq == 1
    assert got["keys"] == ["y"] and got["clicks"] == ["checkbox"]
    untouched(got, {"y"})
    lines = [json.loads(line) for line in (tmp_path / "moves.jsonl").read_text().splitlines()]
    assert len(await page_rows(v.page)) == 3 and [(m["place"], m["key"], m["result"], m["id"]) for m in lines] == [("archive", "y", "pending", "18c2f0a1b3c4d512")]


async def test_a_row_that_shows_other_text_under_the_pointer_is_still_found_and_moved(lab, tmp_path):
    v = await opened(lab, page("".join(row(f"18c2f0a1b3c4d5{n:02d}", n) for n in range(10, 40))))
    step, why = await moving(lab, v, tmp_path, 21)
    assert (why, step.stopped) == ("done", "") and len(await page_rows(v.page)) == 29
    untouched(await log(v), {"y"})


@pytest.mark.parametrize("flag, word", [("window.off = true", "still"), ("window.instead = true", "other"), ("window.also = true", "unproved")])
async def test_a_key_that_does_nothing_or_takes_another_row_too_is_still_or_other_and_nothing_else_is_pressed(lab, tmp_path, flag, word):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate(flag)
    step, why = await moving(lab, v, tmp_path, 1)
    got = await log(v)
    assert why == word and step.pressed == "archive" and got["keys"] == ["y"]
    untouched(got, {"y"})


@pytest.mark.parametrize("outside, extra", [
    ('<div role="checkbox" aria-checked="true"></div>', ""), ('<div role="dialog">a dialog</div>', ""), ('<div aria-modal="true">modal</div>', ""),
    ('<input id="f">', "focus"), ('<div contenteditable="true" id="f"></div>', "focus"), ("", "ticked"), ("", "long")])
async def test_a_second_ticked_box_anywhere_a_field_a_dialog_or_a_row_ticked_before_stops_the_tick_and_the_key(lab, tmp_path, outside, extra):
    rows = ROWS + (row("18c2f0a1b3c4d599", 99, ticked=True) if extra == "ticked" else "") + (
        row("18c2f0a1b3c4d598", 98, ticked=True, extra="<span>" + "x" * 2100 + "</span>") if extra == "long" else "")
    v = await opened(lab, page(rows, outside))
    if extra == "focus":
        await v.page.focus("#f")
    step, why = await moving(lab, v, tmp_path)
    got = await log(v)
    assert why == "shut" and step.stopped == "state" and got["keys"] == [] and got["clicks"] == [] and not step.pressed and not step.clicked
    assert not (tmp_path / "moves.jsonl").exists()


async def test_a_row_with_no_id_two_boxes_or_no_box_is_not_ticked_and_no_key_is_pressed(lab, tmp_path):
    two = row("18c2f0a1b3c4d501", 1).replace('<span role="link"', '<div role="checkbox" aria-checked="false"></div><span role="link"')
    for html, cause in ((page(row("18c2f0a1b3c4d501", 1).replace("data-thread", "data-other")), "id"), (page(two), "box"),
                        (page(row("18c2f0a1b3c4d501", 1).replace('role="checkbox"', 'role="button"')), "box")):
        v = await opened(lab, html)
        step, why = await moving(lab, v, tmp_path)
        got = await log(v)
        assert (why, step.stopped) == ("shut", cause) and got["keys"] == [] and got["clicks"] == []


async def test_a_row_whose_text_is_not_the_one_read_is_not_ticked(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await rest_pointer(v.page)
    step = Moving(row_key("another text"), "archive", site(), 1, tmp_path, "mail-reader", LIST, HOSTS, 0)
    assert await step(lab.api, v.page, v.clean) == "moved" and (await log(v))["keys"] == []


async def test_a_page_that_is_not_one_of_the_entrys_lists_gets_no_tick_and_no_key(lab, tmp_path):
    v = await lab.view("/mail/u/1/", page(ROWS))
    step, why = await moving(lab, v, tmp_path)
    assert (why, step.stopped) == ("shut", "address") and (await log(v))["keys"] == [] and (await log(v))["clicks"] == []


async def test_a_row_of_page_three_is_reached_by_two_replayed_clicks_of_the_older_button_then_ticked_and_archived(lab, tmp_path):
    v = await opened(lab, page())
    await rest_pointer(v.page)
    step = Moving(row_key("Invented mail 301 subject plain"), "archive", site(), 3, tmp_path, "mail-reader", LIST, HOSTS, 7, Turn(site(), 2, float("inf"), False))
    why = await step(lab.api, v.page, v.clean)
    got = await log(v)
    assert why == "done" and got["clicks"] == ["older", "older", "checkbox"] and got["keys"] == ["y"]
    untouched(got, {"y"})
    assert [m["page"] for m in map(json.loads, (tmp_path / "moves.jsonl").read_text().splitlines())] == [3] and len(await page_rows(v.page)) == 3


async def test_a_key_that_deletes_is_pressed_like_any_other_and_the_row_is_gone_and_the_proof_says_done(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    step, why = await moving(lab, v, tmp_path, 0, key="x")
    got = await log(v)
    assert why == "done" and got["keys"] == ["x"] and got["deletes"] == got["spam"] == 0
    assert [json.loads(line)["key"] for line in (tmp_path / "moves.jsonl").read_text().splitlines()] == ["x"]


TAMPER = ("<script>for (const k of ['querySelectorAll', 'closest', 'getAttribute', 'matches', 'getBoundingClientRect'])"
          " Element.prototype[k] = () => null; Document.prototype.querySelectorAll = () => []; JSON.stringify = () => '[]';"
          " window.getComputedStyle = () => ({getPropertyValue: () => ''});</script>")


async def test_a_page_that_replaces_the_methods_the_scripts_read_with_still_gets_the_true_state_and_the_true_box(lab):
    v = await opened(lab, page(row("18c2f0a1b3c4d501", 1, ticked=True) + row("18c2f0a1b3c4d502", 2)).replace("<body>", "<body>" + TAMPER))
    state = await page_state(v.page)
    assert state is not None and state.all == 1 and len(state.ticked) == 1 and "mail 1 subject" in state.ticked[0]
    text = (await page_rows(v.page))[0].text
    assert not isinstance(await page_box(v.page, 0, text), str) and await page_box(v.page, 1, text) == "none"


async def test_the_state_says_none_one_two_and_counts_a_box_outside_every_row(lab):
    v = await opened(lab, page(row("18c2f0a1b3c4d501", 1), row("18c2f0a1b3c4d502", 2)))
    assert (await page_state(v.page)) == (await page_state(v.page))._replace(ticked=(), all=0, typing=False, dialog=False)
    v = await opened(lab, page(row("18c2f0a1b3c4d501", 1, ticked=True), row("18c2f0a1b3c4d502", 2, ticked=True)))
    assert (await page_state(v.page)).all == 2 and len((await page_state(v.page)).ticked) == 2
    v = await opened(lab, page(row("18c2f0a1b3c4d501", 1), outside='<div role="checkbox" aria-checked="true"></div>'))
    assert (await page_state(v.page)).all == 1 and (await page_state(v.page)).ticked == ()


async def test_a_box_is_none_several_or_link_and_the_id_is_read_from_the_one_element_that_has_it(lab):
    two = row("18c2f0a1b3c4d501", 1).replace('<span role="link"', '<div role="checkbox" aria-checked="false"></div><span role="link"')
    none = row("18c2f0a1b3c4d502", 2).replace('role="checkbox"', 'role="button"')
    v = await opened(lab, page(two + none + row("18c2f0a1b3c4d503", 3) + row("18c2f0a1b3c4d504", 4).replace("data-thread", "data-x")))
    rows = await page_rows(v.page)
    assert [await page_box(v.page, i, r.text) for i, r in enumerate(rows)][:2] == ["several", "none"]
    box = await page_box(v.page, 2, rows[2].text)
    assert await ident_of(box, "data-thread") == "18c2f0a1b3c4d503" and "mail 3 subject" in (await box_text(box) or "")
    assert await ident_of(await page_box(v.page, 3, rows[3].text), "data-thread") == "none"

