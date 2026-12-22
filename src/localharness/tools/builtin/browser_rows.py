"""A page's rows, tick boxes, focus, dialogs and menus read by functions its script cannot replace, and its text placed in whole items."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Sequence
from itertools import accumulate
from typing import NamedTuple

from localharness.tools.builtin.browser_grant import ATTR, IDENT
from localharness.tools.builtin.web_tool import FETCH_MAX_CHARS

ROW_MAX, ROWS_MAX, ITEMS_MAX = 2000, 2000, 500
_LINE = re.compile(r"[^\n]*\S[^\n]*")
ROWS_INIT = r"""
(() => {
  const apply = Reflect.apply, define = Object.defineProperty, own = Object.getOwnPropertyDescriptor;
  const quote = JSON.stringify, parse = JSON.parse;
  const all = Document.prototype.querySelectorAll, within = Element.prototype.querySelectorAll;
  const closest = Element.prototype.closest, has = Element.prototype.hasAttribute, contains = Node.prototype.contains;
  const text = own(HTMLElement.prototype, 'innerText').get, size = own(NodeList.prototype, 'length').get;
  const attr = Element.prototype.getAttribute, rect = Element.prototype.getBoundingClientRect;
  const wide = own(DOMRectReadOnly.prototype, 'width').get, high = own(DOMRectReadOnly.prototype, 'height').get;
  const styled = window.getComputedStyle, said = CSSStyleDeclaration.prototype.getPropertyValue;
  const focused = own(Document.prototype, 'activeElement').get, squeeze = String.prototype.replace;
  const trim = String.prototype.trim, Held = Map, put = Map.prototype.set, holds = Map.prototype.has;
  const ROWS = 'tr,li,[role=row],[role=listitem]', LINKS = 'a[href],[role=link]';
  const CONTROLS = 'a[href],button,input,select,textarea,summary,label,[contenteditable],[role=button],[role=checkbox],' +
    '[role=switch],[role=tab],[role=option],[role=radio],[role=menuitem],[role=menuitemcheckbox],[role=menuitemradio]';
  const rows = (most, each) => {
    const nodes = apply(all, document, [ROWS]), n = apply(size, nodes, []), held = new Held(), texts = {__proto__: null};
    for (let i = 0; i < n; i++) {
      let t = '';
      try { t = apply(text, nodes[i], []); } catch (e) {}
      if (typeof t === 'string' && t.length <= most && apply(trim, t, [])) {
        apply(put, held, [nodes[i], true]);
        texts[i] = t;
      }
    }
    for (let i = 0, k = 0; i < n; i++) {
      if (!(i in texts)) continue;
      const inner = apply(within, nodes[i], [ROWS]);
      let innermost = true;
      for (let j = 0, m = apply(size, inner, []); j < m && innermost; j++) innermost = !apply(holds, held, [inner[j]]);
      if (innermost && each(nodes[i], texts[i], k++)) return;
    }
  };
  const link = row => {
    const links = apply(within, row, [LINKS]);
    if (apply(size, links, []) !== 1) return null;
    const one = links[0], control = apply(closest, one, [CONTROLS]);
    if (apply(has, one, ['href']) || (control && apply(contains, row, [control]))) return null;
    return apply(size, apply(within, one, [CONTROLS]), []) ? null : one;
  };
  const shown = e => {
    const r = apply(rect, e, []), s = apply(styled, window, [e]);
    return apply(wide, r, []) > 0 && apply(high, r, []) > 0 && apply(said, s, ['visibility']) !== 'hidden' && apply(said, s, ['display']) !== 'none';
  };
  const words = e => apply(trim, apply(squeeze, apply(text, e, []), [/\s+/g, ' ']), []);
  const fixed = (name, value) => define(window, name, {value, writable: false, configurable: false, enumerable: false});
  fixed('__lh_rows', () => {
    let out = '';
    rows(ROW_MAX, (e, t, k) => {
      out += (k ? ',' : '') + '[' + quote(t) + ',' + (link(e) ? 'true' : 'false') + ']';
      return k + 1 >= ROWS_MAX;
    });
    return '[' + out + ']';
  });
  fixed('__lh_link', asked => {
    let found = null, i = -1, t = null;
    try { const pair = parse(asked); i = pair[0]; t = pair[1]; } catch (e) {}
    if (typeof i !== 'number' || typeof t !== 'string') return null;
    rows(ROW_MAX, (e, s, k) => {
      if (k === i) found = s === t ? link(e) : null;
      return k >= i || k + 1 >= ROWS_MAX;
    });
    return found;
  });
  const TICKS = '[role=checkbox]';
  const get = Map.prototype.get, tag = own(Element.prototype, 'tagName').get, kind = own(HTMLInputElement.prototype, 'type').get;
  const off = own(HTMLInputElement.prototype, 'disabled').get, only = own(HTMLInputElement.prototype, 'readOnly').get;
  const plain = e => apply(tag, e, []) === 'INPUT' && (apply(kind, e, []) === 'text' || apply(kind, e, []) === 'search') && !apply(off, e, []) && !apply(only, e, []);
  const value = (row, name) => {
    const named = apply(within, row, ['[' + name + ']']);
    let found = null;
    for (let i = 0, m = apply(size, named, []); i < m; i++) {
      const v = apply(attr, named[i], [name]);
      if (found === null) found = v;
      else if (v !== found) return 'several';
    }
    return found === null ? 'none' : found;
  };
  fixed('__lh_values', value);
  fixed('__lh_idents', asked => {
    let name = '';
    try { name = parse(asked); } catch (e) {}
    if (typeof name !== 'string') return 'null';
    let out = '', bad = false;
    rows(ROW_MAX, (e, t, k) => {
      const v = value(e, name);
      if (v === 'several') bad = true;
      else if (v !== 'none') out += (out ? ',' : '') + quote(v);
      return bad || k + 1 >= ROWS_MAX;
    });
    return bad ? 'null' : '[' + out + ']';
  });
  const each = Map.prototype.forEach;
  fixed('__lh_holder', asked => {
    let name = '', ident = '';
    try { const pair = parse(asked); name = pair[0]; ident = pair[1]; } catch (e) {}
    const named = apply(all, document, ['[' + name + ']']), good = new Held();
    let planted = 0, count = 0, found = null;
    for (let i = 0, m = apply(size, named, []); i < m; i++) {
      const match = apply(attr, named[i], [name]) === ident, row = apply(closest, named[i], [ROWS]);
      if (!row) { if (match) planted++; continue; }
      apply(put, good, [row, apply(holds, good, [row]) ? apply(get, good, [row]) && match : match]);
    }
    apply(each, good, [(ok, row) => { if (ok) { count++; found = row; } }]);
    count += planted;
    return [count, count === 1 && !planted ? found : null];
  });
  fixed('__lh_box', asked => {
    let found = 'none', i = -1, t = null;
    try { const pair = parse(asked); i = pair[0]; t = pair[1]; } catch (e) {}
    if (typeof i !== 'number' || typeof t !== 'string') return found;
    rows(ROW_MAX, (e, s, k) => {
      if (k === i && s === t) {
        const boxes = apply(within, e, [TICKS]), n = apply(size, boxes, []);
        found = n > 1 ? 'several' : n < 1 ? 'none' : link(e) ? boxes[0] : 'link';
      }
      return k >= i || k + 1 >= ROWS_MAX;
    });
    return found;
  });
  fixed('__lh_state', () => {
    let ticked = '', n = 0;
    rows(ROW_MAX, (e, t, k) => {
      const boxes = apply(within, e, [TICKS]);
      if (apply(size, boxes, []) === 1 && apply(attr, boxes[0], ['aria-checked']) === 'true') ticked += (n++ ? ',' : '') + quote(t);
      return k + 1 >= ROWS_MAX;
    });
    const on = apply(all, document, ['[role=checkbox][aria-checked=true]']), here = apply(focused, document, []);
    const typing = !!here && !!apply(closest, here, ['input,textarea,select,[contenteditable],[role=textbox],[role=searchbox],[role=combobox]']);
    const dialogs = apply(all, document, ['[role=dialog],[role=alertdialog],[aria-modal=true]']);
    let dialog = false;
    for (let i = 0, m = apply(size, dialogs, []); i < m && !dialog; i++) dialog = shown(dialogs[i]);
    return '{"ticked":[' + ticked + '],"all":' + apply(size, on, []) + ',"typing":' + typing + ',"dialog":' + dialog + '}';
  });
  fixed('__lh_menu', () => {
    const boxes = apply(all, document, ['[role=menu],[role=listbox]']);
    let box = null, field = false, listed = '', active = null, current = 0, named = null;
    for (let i = 0, m = apply(size, boxes, []); i < m && !box; i++) if (shown(boxes[i])) box = boxes[i];
    if (box) {
      const here = apply(focused, document, []), role = here ? apply(attr, here, ['role']) : null;
      field = !!here && apply(contains, box, [here]) && (role === 'textbox' || role === 'searchbox' || role === 'combobox' || plain(here));
      named = field ? apply(attr, here, ['aria-activedescendant']) : null;
      const entries = apply(within, box, ['[role=menuitem],[role=option]']);
      for (let i = 0, k = 0, m = apply(size, entries, []); i < m; i++) {
        if (!shown(entries[i])) continue;
        const t = words(entries[i]);
        listed += (k++ ? ',' : '') + quote(t);
        const hit = named !== null ? apply(attr, entries[i], ['id']) === named
          : apply(attr, entries[i], ['aria-selected']) === 'true' || apply(attr, entries[i], ['aria-current']) === 'true';
        if (hit) { current++; active = t; }
      }
    }
    return '{"field":' + field + ',"entries":[' + listed + '],"active":' + (current === 1 ? quote(active) : 'null') + '}';
  });
})();
""".replace("ROWS_MAX", str(ROWS_MAX)).replace("ROW_MAX", str(ROW_MAX))
# Each call hands the page one string or nothing: an array or an object would be put together by the page's own code.
_ROWS = "() => window.__lh_rows()"
_LINK = "asked => window.__lh_link(asked)"
_BOX = "asked => window.__lh_box(asked)"
_VALUES = "(row, name) => window.__lh_values(row, name)"
_IDENTS = "asked => window.__lh_idents(asked)"
_HOLDER = "() => window.__lh_holder({asked})"
_STATE = "() => window.__lh_state()"
_MENU = "() => window.__lh_menu()"
_ROW_OF = "xpath=ancestor-or-self::*[self::tr or self::li or @role='row' or @role='listitem'][1]"
_LINKS = "a[href], [role=link]"
_BOXES = "[role=checkbox]"


class Row(NamedTuple):
    text: str
    opens: bool


async def page_rows(page) -> tuple[Row, ...]:
    """The page's rows in its order, each with whether its one link opens it; none when the page cannot say."""
    try:
        got = json.loads(await asyncio.wait_for(page.evaluate(_ROWS), 5))
        # All or nothing: a row's index here must be its index in the page, so no entry may be dropped.
        ok = len(got) <= ROWS_MAX and all(type(r) is list and len(r) == 2 and type(r[0]) is str and len(r[0]) <= ROW_MAX
                                           and type(r[1]) is bool for r in got)
        return tuple(Row(*r) for r in got) if ok else ()
    except Exception:  # noqa: BLE001
        return ()


async def page_idents(page, attr: str) -> tuple[str, ...]:
    """The ids of the page's rows that have one, in the page's order; none when a row's elements disagree, an id is bad or repeats, or the page cannot say."""
    try:
        got = json.loads(await asyncio.wait_for(page.evaluate(_IDENTS, json.dumps(attr)), 5)) if ATTR.fullmatch(attr) else None
    except Exception:  # noqa: BLE001
        return ()
    return tuple(got) if type(got) is list and all(type(i) is str and IDENT.fullmatch(i) for i in got) and len(set(got)) == len(got) else ()


async def page_link(page, index: int, text: str):
    """The element that opens row `index` while that row still has `text`; None otherwise."""
    try:
        return (await asyncio.wait_for(page.evaluate_handle(_LINK, json.dumps([index, text])), 5)).as_element()
    except Exception:  # noqa: BLE001
        return None


async def row_text(link) -> str | None:
    """The text of the row whose one link `link` is, read by Playwright in its own world, where a page's script changes nothing."""
    try:
        row = await asyncio.wait_for(link.query_selector(_ROW_OF), 5)
        if row is None or len(await asyncio.wait_for(row.query_selector_all(_LINKS), 5)) != 1:
            return None
        if await asyncio.wait_for(link.get_attribute("role"), 5) != "link" or await asyncio.wait_for(link.get_attribute("href"), 5) is not None:
            return None
        return await asyncio.wait_for(row.inner_text(), 5)
    except Exception:  # noqa: BLE001
        return None


def row_key(text: str) -> str:
    """One row's identity: a hash of its lines as `items` matches them."""
    lines = "\n".join(w for w in map(_one_line, text.split("\n")) if w)
    return hashlib.sha256(lines.encode("utf-8", "surrogatepass")).hexdigest()


def _one_line(text: str) -> str:
    return " ".join(text.split())


class Span(NamedTuple):
    start: int
    end: int
    row: int | None


def placed(text: str, rows: Sequence[str], end: int) -> list[Span]:
    """Each item of the text before `end`: the lines a row holds together, else one line, with the row's index or None for a line."""
    lines = [(m.start(), m.end(), _one_line(m.group())) for m in _LINE.finditer(text, 0, end)]
    words = [w if len(w) <= FETCH_MAX_CHARS else "" for _, _, w in lines]
    at = {offset: n for n, offset in enumerate(accumulate((len(w) + 1 for w in words), initial=1))}
    hay, last, which, after = "\n" + "\n".join(words) + "\n", dict[int, int](), dict[int, int](), dict[str, int]()
    for index, row in enumerate(rows):
        want = [w for w in map(_one_line, row.split("\n")) if w]
        key = "\n" + "\n".join(want) + "\n"
        found = hay.find(key, after.get(key, 0)) if want else -1
        if found < 0:
            continue
        after[key] = found + 1
        n = at[found + 1]
        m = n + len(want) - 1
        if lines[m][1] - lines[n][0] <= ROW_MAX and not any(k in last for k in range(n, m + 1)):
            last.update(dict.fromkeys(range(n, m + 1), m))
            which[n] = index
    spans, n = list[Span](), 0
    while n < len(lines):
        spans.append(Span(lines[n][0], lines[last.get(n, n)][1], which.get(n)))
        n = last.get(n, n) + 1
    return spans


def spans(text: str, rows: Sequence[str], start: int, size: int) -> list[Span]:
    """The whole items of one window: from the first that ends after `start`, while they end within `size` of where it starts."""
    end = text.find("\n", min(len(text), start + size + ROW_MAX))
    got = [s for s in placed(text, rows, len(text) if end < 0 else end) if s.end > start]
    return [s for n, s in enumerate(got[:ITEMS_MAX]) if not n or s.end <= got[0].start + size]


class State(NamedTuple):
    ticked: tuple[str, ...]
    all: int
    typing: bool
    dialog: bool


async def page_box(page, index: int, text: str):
    """The one tick box of row `index` while that row still has `text` and opens, else `none`, `several` or `link`."""
    try:
        got = await asyncio.wait_for(page.evaluate_handle(_BOX, json.dumps([index, text])), 5)
        return got.as_element() or (v if (v := await got.json_value()) in ("none", "several", "link") else "none")
    except Exception:  # noqa: BLE001
        return "none"


async def _row_of(box):
    """The row around `box`, when `box` is a checkbox and the only one in that row."""
    row = await asyncio.wait_for(box.query_selector(_ROW_OF), 5)
    if row is None or len(await asyncio.wait_for(row.query_selector_all(_BOXES), 5)) != 1:
        return None
    return row if await asyncio.wait_for(box.get_attribute("role"), 5) == "checkbox" else None


async def box_text(box) -> str | None:
    """The text of the row around a tick box, read by Playwright in its own world; None unless the box is the row's only one."""
    try:
        row = await _row_of(box)
        return None if row is None else await asyncio.wait_for(row.inner_text(), 5)
    except Exception:  # noqa: BLE001
        return None


async def ident_of(box, attr: str) -> str:
    """The one value all the elements of the box's row that carry `attr` agree on, when it is the shape of an id, else `none`, `several` or `shape`."""
    try:
        row = await _row_of(box) if ATTR.fullmatch(attr) else None
        value = "none" if row is None else await asyncio.wait_for(row.evaluate(_VALUES, attr), 5)
    except Exception:  # noqa: BLE001
        return "none"
    return value if value in ("none", "several") else value if isinstance(value, str) and IDENT.fullmatch(value) else "shape"


async def page_state(page) -> State | None:
    """What is ticked, how many boxes are ticked anywhere, whether focus is in a field and whether a dialog shows; None when the page cannot say."""
    try:
        got = json.loads(await asyncio.wait_for(page.evaluate(_STATE), 5))
        ok = (type(got) is dict and set(got) == {"ticked", "all", "typing", "dialog"} and type(got["ticked"]) is list
              and all(type(t) is str for t in got["ticked"]) and type(got["all"]) is int and type(got["typing"]) is bool and type(got["dialog"]) is bool)
        return State(tuple(got["ticked"]), got["all"], got["typing"], got["dialog"]) if ok else None
    except Exception:  # noqa: BLE001
        return None


class MenuState(NamedTuple):
    field: bool
    entries: tuple[str, ...]
    active: str | None


async def page_menu(page) -> MenuState | None:
    """Whether the open menu's field has focus, the text of its entries and the one it highlights; None when the page cannot say."""
    try:
        got = json.loads(await asyncio.wait_for(page.evaluate(_MENU), 5))
        ok = (type(got) is dict and set(got) == {"field", "entries", "active"} and type(got["field"]) is bool and type(got["entries"]) is list
              and all(type(e) is str for e in got["entries"]) and (got["active"] is None or type(got["active"]) is str))
        return MenuState(got["field"], tuple(got["entries"]), got["active"]) if ok else None
    except Exception:  # noqa: BLE001
        return None


async def box_by_ident(page, attr: str, ident: str) -> tuple[int, object]:
    """How many rows have every element that carries `attr` equal to `ident` (an element in no row counts as one), and the one tick box of the row when there is one."""
    try:
        if not (ATTR.fullmatch(attr) and IDENT.fullmatch(ident)):
            return 0, None
        got = await asyncio.wait_for(page.evaluate_handle(_HOLDER.format(asked=json.dumps(json.dumps([attr, ident])))), 5)
        held = await asyncio.wait_for(got.get_properties(), 5)
        count = await asyncio.wait_for(held["0"].json_value(), 5)
        if type(count) is not int or count != 1:
            return (count if type(count) is int and count >= 0 else 0), None
        row = held["1"].as_element()
        boxes = [] if row is None else await asyncio.wait_for(row.query_selector_all(_BOXES), 5)
        return 1, boxes[0] if len(boxes) == 1 else None
    except Exception:  # noqa: BLE001
        return 0, None
