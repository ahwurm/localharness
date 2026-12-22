"""Moving one mail on a real Chromium, on an invented page the test serves itself that records every key, click and input and has Delete and Report spam beside Archive."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from localharness.tools.builtin.browser_expand import Turn
from localharness.tools.builtin import browser_signin
from localharness.tools.builtin.browser_move import MOVE_S, SETTLE_S, Checking, Moving, PuttingBack, _says
from localharness.tools.builtin.browser_pages import entry
from localharness.tools.builtin.browser_plugin import Control, Move, SiteEntry
from localharness.tools.builtin.browser_rows import box_by_ident, box_text, ident_of, page_box, page_idents, page_menu, page_rows, page_state, row_key
from localharness.tools.builtin.browser_signin import Outcome
from localharness.tools.builtin.browser_tool import rest_pointer
from tests.integration import test_browser_expand_live as live

lab, pytestmark = live.lab, live.pytestmark
PATH, HOST, ID = "/mail/u/0/", "lists.example", "18c2f0a1b3c4d5e6"
LIST = f"https://{HOST}{PATH}"
OLDER = Control(role="button", name="Show earlier items")


@pytest.fixture(autouse=True)
def apart(monkeypatch, tmp_path):
    for var in ("LOCALHARNESS_DIR", "LOCALHARNESS_HOME"):
        monkeypatch.setenv(var, str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def site(key: str = "y", fragment: str = ""):
    move = Move(archive_key=key, menu_key="m", id_attr="data-thread", back_entry="Home", not_places=["Dump"])
    return entry({HOST: SiteEntry(lists=[PATH + fragment], older=OLDER, move=move)}, HOST)


STYLE = ("<style>[role=checkbox]{display:inline-block;width:16px;height:16px;border:1px solid} [role=row]:hover .a{display:none} "
         "[role=row]:not(:hover) .b{display:none} [role=row]{height:40px}</style>")
SCRIPT = """<script>
window.log = JSON.parse(sessionStorage.getItem('log') || 'null') || {keys: [], clicks: [], inputs: [], deletes: 0, spam: 0, other: 0};
const keep = () => sessionStorage.setItem('log', JSON.stringify(log));
const menu = document.getElementById('menu'), field = document.getElementById('field');
function show(text) {
  let first = true;
  for (const e of menu.querySelectorAll('[role=menuitem]')) {
    const hit = !!text && e.textContent.includes(text);
    e.style.display = hit || e.dataset.always ? '' : 'none';
    e.classList.remove('on');
    if (hit && first && !window.stuck) { first = false; if (window.nomark) continue; e.classList.add('on'); if (window.desc) field.setAttribute('aria-activedescendant', e.id); else e.setAttribute('aria-selected', 'true'); }
  }
  if (window.stuck) field.setAttribute('aria-activedescendant', window.stuck);
}
const gone = () => JSON.parse(localStorage.getItem('gone') || '[]');
const idOf = r => r.querySelector('[data-thread]').dataset.thread;
function saved(ids) {
  const send = () => localStorage.setItem('gone', JSON.stringify([...gone(), ...ids]));
  if (window.late) setTimeout(send, 20000); else if (!window.noSave) send();
  if (window.holdPost) fetch('/mail/u/0/hang', {method: 'POST'}).catch(() => {});
  if (window.refusedPost) fetch('https://static.example/save', {method: 'POST'}).catch(() => {});
  if (window.reword) for (const e of document.querySelectorAll('.a')) e.textContent = ' reworded';
  if (window.leave) location.href = 'https://lists.example/mail/other';
}
function drop(rows) {
  const ids = [];
  for (const r of rows) { ids.push(idOf(r)); r.remove(); }
  saved(ids);
}
for (const r of document.querySelectorAll('[role=row]')) if (gone().includes(idOf(r))) r.remove();
for (const id of JSON.parse(localStorage.getItem('arrive') || '[]').reverse()) {
  const first = document.querySelector('[role=row]'), r = first.cloneNode(true);
  for (const e of r.querySelectorAll('[data-thread]')) e.dataset.thread = id;
  first.before(r);
}
for (let size = +localStorage.getItem('size'); size && document.querySelectorAll('[role=row]').length > size;) document.querySelector('[role=row]:last-child').remove();
const ticked = () => [...document.querySelectorAll('[role=row] [role=checkbox][aria-checked=true]')];
const typed = () => document.activeElement && document.activeElement.tagName === 'INPUT';
document.addEventListener('keydown', e => {
  log.keys.push(e.key);
  if (!['y', 'x', 'm', 'Enter', 'Escape'].includes(e.key)) log.other++;
  keep();
  if (e.key === 'm' && !typed()) { e.preventDefault(); menu.hidden = false; field.value = ''; field.focus(); show(''); }
  if (e.key === 'Escape') menu.hidden = true;
  if (e.key === 'Enter' && !menu.hidden) {
    const on = menu.querySelector('.on');
    if (on && on.textContent === 'Taxes') drop(ticked().map(box => box.closest('[role=row]')));
    if (on && on.textContent === 'Home') for (const box of ticked()) { box.parentElement.insertAdjacentHTML('beforeend', '<span> Home</span>'); box.setAttribute('aria-checked', 'false'); }
    menu.hidden = true;
  }
  if ((e.key === 'y' || e.key === 'x') && !typed() && !window.off) {
    e.preventDefault();
    const out = window.instead ? [] : ticked().map(box => box.closest('[role=row]'));
    if (window.also || window.instead) out.push(document.querySelector('[role=row]'));
    drop(out);
  }
}, true);
document.addEventListener('click', e => { log.clicks.push(e.target.getAttribute('role') || e.target.id || e.target.tagName); keep(); }, true);
document.addEventListener('input', e => { log.inputs.push(e.data); show(field.value); keep(); });
document.getElementById('delete').onclick = () => { log.deletes++; keep(); };
document.getElementById('spam').onclick = () => { log.spam++; keep(); };
const rows = (n) => Array.from({length: 4}, (_, i) => row('18c2f0a1' + String(1000 + 100 * n + i), 'mail ' + (100 * n + i)));
function row(id, name) {
  const r = document.createElement('div');
  r.setAttribute('role', 'row');
  r.innerHTML = '<div role="checkbox" aria-checked="false" tabindex="0"></div><span role="link" data-thread="' + id + '">Invented ' + name +
    ' subject</span><i data-thread="' + id + '"></i><span class="a"> plain</span><span class="b"> hovered</span>';
  r.firstChild.onclick = () => r.firstChild.setAttribute('aria-checked', r.firstChild.getAttribute('aria-checked') === 'true' ? 'false' : 'true');
  return r;
}
let p = 1;
const list = document.getElementById('list');
if (!list.children.length) for (const r of rows(p)) list.append(r);
document.getElementById('older').onclick = () => { p++; list.innerHTML = ''; for (const r of rows(p)) if (!gone().includes(idOf(r))) list.append(r); };
</script>"""


def menu(*entries: str, applied: str = "") -> str:
    items = "".join(f'<div role="menuitem" id="e{n}" class="entry"{" data-always=1" if e.startswith("Make") else ""}'
                    f'{" aria-selected=true" if e == applied else ""}>{e}</div>' for n, e in enumerate(entries))
    return f'<div id="menu" role="menu" hidden><input id="field" role="searchbox" type="text">{items}</div>'


def page(rows: str = "", outside: str = "", entries: tuple[str, ...] = ("Inbox", "Taxes", "Home"), applied: str = "") -> str:
    return (f'<!doctype html><html><head><meta charset=utf-8>{STYLE}</head><body><div id="bar"><button id="archive">Archive</button>'
            f'<button id="delete">Delete</button><button id="spam">Report spam</button><button id="older">Show earlier items</button></div>{outside}'
            f'<div role="table" id="list">{rows}</div>{menu(*entries, applied=applied)}{SCRIPT}</body></html>')


def row(ident: str, n: int, ticked: bool = False, extra: str = "") -> str:
    return (f'<div role="row"><div role="checkbox" aria-checked="{str(ticked).lower()}" tabindex="0" onclick="this.setAttribute(\'aria-checked\', '
            f'this.getAttribute(\'aria-checked\') === \'true\' ? \'false\' : \'true\')"></div><span role="link" data-thread="{ident}">'
            f'Invented mail {n} subject</span><i data-thread="{ident}"></i><span class="a"> plain {n}</span><span class="b"> hovered {n}</span>{extra}</div>')


ROWS = "".join(row(f"18c2f0a1b3c4d5{n:02d}", n) for n in range(10, 14))


async def opened(lab, html: str):
    return await lab.view(PATH, html)


def freshly(step, v):
    step.fresh = v.fresh
    return step


async def log(v) -> dict:
    return await v.page.evaluate("window.log")


def untouched(got: dict, keys: set[str], inputs: list[str] = ()) -> None:
    assert got["deletes"] == got["spam"] == got["other"] == 0 and set(got["keys"]) <= keys and got["inputs"] == list(inputs)
    assert all(c in ("checkbox", "older") for c in got["clicks"])


async def moving(lab, v, folder: Path, n: int = 0, key: str = "y", turn: Turn | None = None, place: str = "archive", fragment: str = ""):
    await rest_pointer(v.page)
    rows = await page_rows(v.page)
    step = freshly(Moving(row_key(rows[n].text), place, site(key, fragment), 1, folder, "mail-reader", LIST, n, turn), v)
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
    step = freshly(Moving(row_key("another text"), "archive", site(), 1, tmp_path, "mail-reader", LIST, 0), v)
    assert await step(lab.api, v.page, v.clean) == "moved" and (await log(v))["keys"] == []


async def test_a_page_that_is_not_one_of_the_entrys_lists_gets_no_tick_and_no_key(lab, tmp_path):
    v = await lab.view("/mail/u/1/", page(ROWS))
    step, why = await moving(lab, v, tmp_path)
    assert (why, step.stopped) == ("shut", "address") and (await log(v))["keys"] == [] and (await log(v))["clicks"] == []


async def test_a_row_of_page_three_is_reached_by_two_replayed_clicks_of_the_older_button_then_ticked_and_archived(lab, tmp_path):
    v = await opened(lab, page())
    await rest_pointer(v.page)
    step = freshly(Moving(row_key("Invented mail 301 subject plain"), "archive", site(), 3, tmp_path, "mail-reader", LIST, 7, Turn(site(), 2, float("inf"), False)), v)
    why = await step(lab.api, v.page, v.clean)
    got = await log(v)
    assert why == "done" and got["clicks"] == ["older", "older", "checkbox", "older", "older"] and got["keys"] == ["y"]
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



# --- the fresh look -----------------------------------------------------------------------------------------

async def record(tmp_path) -> list[str]:
    return [json.loads(line)["result"] for line in (tmp_path / "moves.jsonl").read_text().splitlines()]


async def test_a_page_that_shows_the_row_leave_and_sends_nothing_reads_still_names_the_host_it_posted_to_and_records_still(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("window.noSave = true; window.refusedPost = true")
    step, why = await moving(lab, v, tmp_path, 2)
    assert why == "still" and step.after == tuple(f"18c2f0a1b3c4d5{n:02d}" for n in range(10, 14))
    assert "static.example" in v.wired.refused
    step.settle(Outcome("failed", why=why))
    assert await record(tmp_path) == ["still"]
    said = _says(step, HOST, Outcome("failed", why=why, refused=tuple(v.wired.refused)))
    assert "still shows its mail" in said and "The page was refused these hosts: static.example." in said and said.endswith("browser moves " + tmp_path.name)


async def test_a_page_that_really_removes_the_row_reads_done_and_a_fresh_look_was_made_in_the_same_visit(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    step, why = await moving(lab, v, tmp_path, 2)
    assert why == "done" and len(step.after) == 3 and "18c2f0a1b3c4d512" not in step.after and lab.served == [PATH, PATH]
    step.settle(Outcome("ok"))
    assert await record(tmp_path) == ["proved"]


async def test_a_page_whose_other_rows_change_their_text_after_the_key_while_the_ids_stay_reads_done(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("window.reword = true")
    assert (await moving(lab, v, tmp_path, 2))[1] == "done"


async def test_a_page_that_aborts_a_long_poll_after_the_key_reads_done(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("fetch('/mail/u/0/hang').catch(() => {})")
    assert (await moving(lab, v, tmp_path, 2))[1] == "done"


async def test_a_row_on_the_second_page_is_found_by_one_click_of_the_older_button_and_read_gone(lab, tmp_path):
    v = await opened(lab, page())
    await rest_pointer(v.page)
    await v.page.click("#older")
    await rest_pointer(v.page)
    step = freshly(Moving(row_key("Invented mail 201 subject plain"), "archive", site(), 2, tmp_path, "mail-reader", LIST, 7, Turn(site(), 0, float("inf"), True)), v)
    assert await step(lab.api, v.page, v.clean) == "done" and (await log(v))["clicks"] == ["older", "checkbox", "older"] and "18c2f0a11201" not in step.after
    assert len(step.after) == 3


async def test_the_moved_mail_and_a_middle_row_missing_is_unproved(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("window.also = true")
    assert (await moving(lab, v, tmp_path, 2))[1] == "unproved"


async def test_two_new_mails_before_the_key_and_the_last_row_off_a_full_page_still_reads_done(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("localStorage.setItem('arrive', JSON.stringify(['18c2f0a1b3c4d5a1', '18c2f0a1b3c4d5a2'])); localStorage.setItem('size', '4')")
    step, why = await moving(lab, v, tmp_path, 2)
    assert why == "done" and step.after == ("18c2f0a1b3c4d5a1", "18c2f0a1b3c4d5a2", "18c2f0a1b3c4d510", "18c2f0a1b3c4d511")


async def test_a_key_that_takes_another_row_instead_reads_other_and_still_has_the_moved_mail(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("window.instead = true")
    step, why = await moving(lab, v, tmp_path, 2)
    assert why == "other" and "18c2f0a1b3c4d512" in step.after and "18c2f0a1b3c4d510" not in step.after


async def test_a_page_that_serves_the_old_list_from_its_cache_is_read_right_only_because_the_look_says_no_cache(lab, tmp_path, monkeypatch):
    html = page(ROWS)
    lab.stale[PATH] = html.replace("localStorage.getItem('gone')", "null")
    v = await opened(lab, html)
    assert (await moving(lab, v, tmp_path, 2))[1] == "done"
    monkeypatch.setattr(browser_signin, "NO_CACHE", {})
    v = await opened(lab, html)
    assert (await moving(lab, v, tmp_path / "again", 2))[1] == "still" if (tmp_path / "again").mkdir() is None else False


@pytest.mark.parametrize("where", ["elsewhere", "redirect"])
async def test_a_second_load_on_an_address_not_in_the_entry_or_redirected_off_the_list_is_unproved(lab, tmp_path, where):
    v = await opened(lab, page(ROWS))
    await rest_pointer(v.page)
    step = freshly(Moving(row_key((await page_rows(v.page))[2].text), "archive", site(), 1, tmp_path, "mail-reader",
                          "https://lists.example/elsewhere/" if where == "elsewhere" else LIST, 2), v)
    if where == "redirect":
        lab.redirects[PATH] = "https://lists.example/elsewhere/"
    why = await step(lab.api, v.page, v.clean)
    assert why == "unproved" and step.after == () and step.pressed == "archive"


async def test_a_script_that_navigates_away_after_the_key_is_refused_and_the_move_is_unproved(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("window.leave = true")
    step, why = await moving(lab, v, tmp_path, 2)
    assert why == "unproved" and "/mail/other" not in lab.served


async def test_a_page_that_holds_a_post_open_after_the_key_reads_done_in_about_the_settle_time_and_not_the_move_time(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("window.holdPost = true")
    began = time.monotonic()
    step, why = await moving(lab, v, tmp_path, 2)
    assert why == "done" and SETTLE_S <= time.monotonic() - began < MOVE_S


async def test_a_page_that_sends_its_change_after_the_wait_reads_still(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    await v.page.evaluate("window.late = true")
    assert (await moving(lab, v, tmp_path, 2))[1] == "still"


async def test_the_ids_of_a_page_are_read_in_its_order_and_empty_for_a_repeated_a_bad_or_a_disagreeing_id(lab):
    v = await opened(lab, page(ROWS))
    assert await page_idents(v.page, "data-thread") == tuple(f"18c2f0a1b3c4d5{n:02d}" for n in range(10, 14)) and await page_idents(v.page, "bad attr") == ()
    for html in (page(row(ID, 1) + row(ID, 2)), page(row("BAD", 1)), page(row(ID, 1).replace(f'<i data-thread="{ID}">', '<i data-thread="18c2f0a1b3c4d5ff">'))):
        assert await page_idents((await opened(lab, html)).page, "data-thread") == ()
    skipped = page(row(ID, 1) + row("18c2f0a1b3c4d5e7", 2).replace("data-thread", "data-x"))
    assert await page_idents((await opened(lab, skipped)).page, "data-thread") == (ID,)


# --- a label, through the menu ---------------------------------------------------------------------------

async def test_a_row_is_moved_to_a_label_with_the_menu_key_the_name_as_input_only_and_enter_and_nothing_that_deletes_or_reports_spam_is_reached(lab, tmp_path):
    v = await opened(lab, page(ROWS))
    step, why = await moving(lab, v, tmp_path, 2, place="Taxes")
    got = await log(v)
    assert why == "done" and step.pressed == "Taxes" and got["keys"] == ["m", "Enter"] and got["clicks"] == ["checkbox"] and got["inputs"] == ["Taxes"]
    untouched(got, {"m", "Enter"}, ["Taxes"])
    lines = [json.loads(line) for line in (tmp_path / "moves.jsonl").read_text().splitlines()]
    assert len(await page_rows(v.page)) == 3 and [(m["place"], m["key"], m["word"]) for m in lines] == [("Taxes", "m", "Taxes")]


@pytest.mark.parametrize("entries, flag", [
    (("Inbox", "Taxes 2019"), ""), (("Inbox", "Scrap"), ""), (("Taxes", "Taxes"), ""), (('Make "Taxes"',), ""), ((), ""),
    (("Inbox", "Taxes"), "window.stuck = 'e0'")])
async def test_a_menu_with_no_one_highlighted_entry_equal_to_the_name_is_closed_and_enter_is_never_pressed(lab, tmp_path, entries, flag):
    v = await opened(lab, page(ROWS, entries=entries, applied="Taxes"))
    if flag:
        await v.page.evaluate(flag)
    step, why = await moving(lab, v, tmp_path, 0, place="Taxes")
    got = await log(v)
    assert (why, step.stopped, step.pressed) == ("shut", "entry", "") and got["keys"] == ["m", "Escape"] and got["inputs"] == ["Taxes"]
    untouched(got, {"m", "Escape"}, ["Taxes"])
    assert len(await page_rows(v.page)) == 4 and not (tmp_path / "moves.jsonl").exists()


async def test_an_entry_marked_applied_while_the_keyboard_is_on_another_is_not_chosen_and_the_one_the_field_names_is(lab, tmp_path):
    v = await opened(lab, page(ROWS, entries=("Inbox", "Taxes"), applied="Inbox"))
    await v.page.evaluate("window.desc = true")
    step, why = await moving(lab, v, tmp_path, 0, place="Taxes")
    assert why == "done" and (await log(v))["keys"] == ["m", "Enter"]
    v = await opened(lab, page(ROWS, entries=("Inbox", "Taxes"), applied="Taxes"))
    await v.page.evaluate("window.desc = true; window.stuck = 'e0'")
    step, why = await moving(lab, v, tmp_path, 0, place="Taxes")
    assert why == "shut" and (await log(v))["keys"] == ["m", "Escape"]


async def test_the_menu_says_its_field_its_entries_and_the_highlighted_one_and_none_when_the_field_names_an_entry_that_is_not_there(lab):
    v = await opened(lab, page(ROWS, entries=("Inbox", "Taxes")))
    assert (await page_menu(v.page)) == (await page_menu(v.page))._replace(field=False, entries=(), active=None)
    await v.page.keyboard.press("m")
    assert (await page_menu(v.page)).field
    await v.page.keyboard.insert_text("Tax")
    shown = await page_menu(v.page)
    assert shown.field and shown.entries == ("Taxes",) and shown.active == "Taxes"
    await v.page.evaluate("window.stuck = 'e0'; document.getElementById('field').dispatchEvent(new Event('input', {bubbles: true}))")
    assert (await page_menu(v.page)).active is None


# --- put-back ------------------------------------------------------------------------------------------

async def put(lab, v, fragment: str = "everything", listed_as: str = ""):
    await rest_pointer(v.page)
    step = freshly(PuttingBack(ID, "archive", site(fragment=listed_as), "everything", LIST), v)
    await v.page.evaluate(f"location.hash = '#{fragment}'")
    return step, await step(lab.api, v.page, v.clean)


async def test_a_mail_is_put_back_with_the_menu_key_the_back_entry_as_input_and_enter_and_its_row_changes(lab):
    v = await opened(lab, page(row(ID, 1) + row("18c2f0a1b3c4d5e7", 2)))
    step, why = await put(lab, v)
    got = await log(v)
    assert why == "done" and step.changed and got["keys"] == ["m", "Enter"] and got["clicks"] == ["checkbox"] and got["inputs"] == ["Home"]
    untouched(got, {"m", "Enter"}, ["Home"])


async def test_a_put_back_whose_fresh_look_does_not_find_the_mail_is_not_changed(lab):
    v = await opened(lab, page(row(ID, 1) + row("18c2f0a1b3c4d5e7", 2)))
    await v.page.evaluate(f"localStorage.setItem('gone', JSON.stringify(['{ID}']))")
    step, why = await put(lab, v)
    assert why == "done" and not step.changed


async def test_a_view_that_fell_back_to_another_is_a_veto_and_nothing_is_ticked_or_pressed(lab):
    v = await opened(lab, page(row(ID, 1)))
    step, why = await put(lab, v, "inbox")
    got = await log(v)
    assert why == "view" and got["keys"] == [] and got["clicks"] == [] and not step.changed


async def test_a_mail_that_is_not_in_the_view_or_is_in_it_twice_is_not_touched(lab):
    v = await opened(lab, page(row("18c2f0a1b3c4d5e7", 2)))
    assert (await put(lab, v))[1] == "missing" and (await log(v))["keys"] == []
    v = await opened(lab, page(row(ID, 1) + row(ID, 2)))
    assert (await put(lab, v))[1] == "twice" and (await log(v))["keys"] == []


async def test_a_put_back_menu_with_no_back_entry_is_closed_and_enter_is_never_pressed(lab):
    v = await opened(lab, page(row(ID, 1), entries=("Inbox", "Taxes")))
    step, why = await put(lab, v)
    assert why == "shut" and step.stopped == "entry" and (await log(v))["keys"] == ["m", "Escape"] and not step.changed


DISAGREE = "18c2f0a1b3c4d5ff"


async def test_a_row_whose_elements_carry_different_ids_is_not_ticked_and_the_cause_is_the_id(lab, tmp_path):
    v = await opened(lab, page(row(ID, 1).replace(f'<i data-thread="{ID}">', f'<i data-thread="{DISAGREE}">') + ROWS))
    step, why = await moving(lab, v, tmp_path, 0)
    got = await log(v)
    assert (why, step.stopped) == ("shut", "id") and got["keys"] == [] and got["clicks"] == []


async def test_an_element_that_carries_the_id_in_no_row_makes_a_second_match_and_the_put_back_stops_before_any_tick(lab):
    v = await opened(lab, page(row(ID, 1), outside=f'<div data-thread="{ID}"></div>'))
    step, why = await put(lab, v)
    got = await log(v)
    assert why == "twice" and got["keys"] == [] and got["clicks"] == []


async def test_the_id_of_a_row_is_the_value_both_its_elements_carry_and_a_row_with_one_element_or_none_is_read_as_before(lab):
    v = await opened(lab, page(row(ID, 1) + row("18c2f0a1b3c4d5e7", 2).replace('<i data-thread="18c2f0a1b3c4d5e7"></i>', "") +
                               row("18c2f0a1b3c4d5e8", 3).replace("data-thread", "data-x")))
    rows = await page_rows(v.page)
    got = [await ident_of(await page_box(v.page, i, r.text), "data-thread") for i, r in enumerate(rows)]
    assert got == [ID, "18c2f0a1b3c4d5e7", "none"]
    count, box = await box_by_ident(v.page, "data-thread", ID)
    assert count == 1 and box is not None and await box_by_ident(v.page, "data-thread", "18c2f0a1b3c4d5e9") == (0, None)


# --- a list whose address carries the fragment the site shows for it --------------------------------------------

HASH = "<script>location.hash = '#box';</script>"


async def test_a_move_on_a_list_whose_address_gets_a_fragment_on_load_runs_when_the_entry_names_it_and_stops_at_the_address_when_it_does_not(lab, tmp_path):
    v = await opened(lab, page(ROWS).replace("</body>", HASH + "</body>"))
    step, why = await moving(lab, v, tmp_path, 2, fragment="#box")
    got = await log(v)
    assert why == "done" and got["keys"] == ["y"] and got["clicks"] == ["checkbox"]
    untouched(got, {"y"})
    v = await opened(lab, page(ROWS).replace("</body>", HASH + "</body>"))
    step, why = await moving(lab, v, tmp_path, 2)
    got = await log(v)
    assert (why, step.stopped) == ("shut", "address") and got["keys"] == [] and got["clicks"] == []


async def test_a_put_back_on_the_view_of_a_list_whose_entry_names_a_fragment_finds_and_moves_the_row(lab):
    v = await opened(lab, page(row(ID, 1) + row("18c2f0a1b3c4d5e7", 2)).replace("</body>", HASH + "</body>"))
    step, why = await put(lab, v, listed_as="#box")
    got = await log(v)
    assert why == "done" and step.changed and got["keys"] == ["m", "Enter"] and got["inputs"] == ["Home"]


HOSTILE = ("<script>for (const k of ['0', '1', 'length']) Object.defineProperty(Object.prototype, k, {get() { return 7; }, set(v) {}, configurable: true});"
           " window.String = () => '0'; for (const k of ['get', 'set', 'has', 'forEach']) Map.prototype[k] = () => false;"
           " for (const k of ['push', 'filter', 'map', 'join']) Array.prototype[k] = () => 0; Array.prototype.length = 9; JSON.parse = () => ['x', 'y'];</script>")


async def test_a_page_that_replaces_what_the_counting_function_could_lean_on_cannot_change_the_count_or_the_row_it_gives(lab):
    html = page(row(ID, 1) + row("18c2f0a1b3c4d5e7", 2), outside='<div data-thread="18c2f0a1b3c4d5e9"></div>').replace("<body>", "<body>" + HOSTILE)
    v = await lab.view(PATH, html, read=False)
    count, box = await box_by_ident(v.page, "data-thread", ID)
    assert count == 1 and box is not None and "mail 1 subject" in (await box_text(box) or "")
    assert await box_by_ident(v.page, "data-thread", "18c2f0a1b3c4d5aa") == (0, None)
    assert await box_by_ident(v.page, "data-thread", "18c2f0a1b3c4d5e9") == (1, None)
    assert await ident_of(box, "data-thread") in (ID, "none")


PLAIN = '<input id="field" role="searchbox" type="text">'


def unmarked(html: str) -> str:
    return html.replace(PLAIN, '<input id="field" type="text">')


async def test_a_menu_whose_field_is_a_plain_input_with_no_role_and_whose_entries_carry_no_mark_has_its_field_seen_and_no_highlighted_entry(lab):
    v = await lab.view(PATH, unmarked(page(ROWS, entries=("Inbox", "Taxes", "Home"))), read=False)
    await v.page.evaluate("window.nomark = true")
    await v.page.keyboard.press("m")
    shown = await page_menu(v.page)
    assert shown.field is True
    await v.page.keyboard.insert_text("Taxes")
    shown = await page_menu(v.page)
    assert shown.field is True and shown.entries == ("Taxes",) and shown.active is None


async def test_with_that_menu_a_move_to_a_label_stops_with_the_entry_cause_and_the_archive_still_works(lab, tmp_path):
    v = await lab.view(PATH, unmarked(page(ROWS, entries=("Inbox", "Taxes", "Home"))), read=False)
    await v.page.evaluate("window.nomark = true")
    step, why = await moving(lab, v, tmp_path, 0, place="Taxes")
    got = await log(v)
    assert (why, step.stopped) == ("shut", "entry") and got["keys"] == ["m", "Escape"] and got["inputs"] == ["Taxes"] and not (tmp_path / "moves.jsonl").exists()
    v = await lab.view(PATH, unmarked(page(ROWS)), read=False)
    await v.page.evaluate("window.nomark = true")
    step, why = await moving(lab, v, tmp_path, 1)
    assert why == "done" and (await log(v))["keys"] == ["y"]


FIELDS = {
    "a text input": ('<input id="f" type="text">', True), "a search input": ('<input id="f" type="search">', True), "an input with no type": ('<input id="f">', True),
    "a text input with a role": ('<input id="f" type="text" role="button">', True), "a tick box": ('<input id="f" type="checkbox">', False),
    "a radio": ('<input id="f" type="radio">', False), "a password input": ('<input id="f" type="password">', False),
    "an email input": ('<input id="f" type="email">', False), "a disabled input": ('<input id="f" type="text" disabled>', False),
    "a read-only input": ('<input id="f" type="text" readonly>', False), "a button": ('<button id="f">x</button>', False),
    "a select": ('<select id="f"><option>x</option></select>', False), "a textarea": ('<textarea id="f"></textarea>', False),
    "an editable div": ('<div id="f" contenteditable="true" tabindex="0">x</div>', False), "a role textbox": ('<div id="f" role="textbox" tabindex="0">x</div>', True)}


@pytest.mark.parametrize("name", FIELDS)
async def test_the_field_is_the_focused_plain_text_or_search_input_or_a_role_textbox_inside_the_box_and_nothing_else(lab, name):
    markup, want = FIELDS[name]
    html = ('<!doctype html><html><body><div id="box" role="menu"><div role="menuitem">One</div>' + markup + '</div><input id="out" type="text"></body></html>')
    v = await lab.view(PATH, html, read=False)
    await v.page.evaluate("document.getElementById('f').focus()")
    assert (await page_menu(v.page)).field is want


async def test_an_input_outside_the_box_or_not_focused_is_not_the_field_and_a_page_that_redefines_the_input_getters_cannot_make_it_one(lab):
    html = ('<!doctype html><html><body><div id="box" role="menu"><div role="menuitem">One</div><input id="f" type="checkbox"></div>'
            '<input id="out" type="text"><script>for (const k of ["type", "disabled", "readOnly"]) Object.defineProperty(HTMLInputElement.prototype, k, '
            '{get() { return k === "type" ? "text" : false; }, configurable: true}); Object.defineProperty(Element.prototype, "tagName", {get() { return "INPUT"; }, configurable: true});'
            '</script></body></html>')
    v = await lab.view(PATH, html, read=False)
    await v.page.evaluate("document.getElementById('out').focus()")
    assert (await page_menu(v.page)).field is False
    await v.page.evaluate("document.getElementById('f').focus()")
    assert (await page_menu(v.page)).field is False
    await v.page.evaluate("document.getElementById('f').type = 'text'")
    assert (await page_menu(v.page)).field is True


# --- the check of the menu key ----------------------------------------------------------------------------

async def checked(lab, html: str):
    v = await opened(lab, html)
    await rest_pointer(v.page)
    step = Checking(site())
    return v, step, await step(lab.api, v.page, v.clean)


async def test_a_check_on_a_list_whose_shortcuts_are_on_opens_the_menus_field_and_closes_it_and_reaches_nothing_else(lab):
    v, step, got = await checked(lab, page(ROWS))
    log_ = await log(v)
    assert (got, step.seen) == ("done", "") and log_["keys"] == ["m", "Escape"] and log_["clicks"] == ["checkbox"] and log_["inputs"] == []
    untouched(log_, {"m", "Escape"})
    assert len(await page_rows(v.page)) == 4 and (await page_menu(v.page)).field is False


async def test_a_check_on_a_list_whose_shortcuts_are_off_sees_no_menu_and_still_closes(lab):
    v, step, got = await checked(lab, page(ROWS).replace("e.key === 'm' && !typed()", "e.key === 'no-such-key' && !typed()"))
    log_ = await log(v)
    assert (got, step.seen) == ("menu", "menu") and log_["keys"] == ["m", "Escape"] and log_["inputs"] == []


async def test_a_check_on_a_list_with_one_row_is_no_mail_and_ticks_and_presses_nothing(lab):
    v, step, got = await checked(lab, page(row(ID, 1)))
    log_ = await log(v)
    assert got == "nomail" and log_["keys"] == [] and log_["clicks"] == []


async def test_a_check_on_a_menu_that_shows_but_whose_field_never_takes_focus_is_field(lab):
    html = page(ROWS, entries=("Make one", "Taxes")).replace("field.focus(); show('');", "show('');")
    v, step, got = await checked(lab, html)
    log_ = await log(v)
    assert (got, step.seen) == ("field", "field") and log_["keys"] == ["m", "Escape"] and log_["inputs"] == [] and "Enter" not in log_["keys"]


async def test_a_check_on_a_page_with_a_menu_that_was_there_before_the_key_and_did_not_change_is_menu_and_not_field(lab):
    html = page(ROWS).replace('role="menu" hidden', 'role="menu"').replace("e.key === 'm' && !typed()", "e.key === 'no-such-key' && !typed()")
    v, step, got = await checked(lab, html)
    log_ = await log(v)
    assert (got, step.seen) == ("menu", "menu") and log_["keys"] == ["m", "Escape"] and log_["inputs"] == []
