"""A page's rows read by functions its script cannot replace, and its text placed in whole items."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Sequence
from itertools import accumulate
from typing import NamedTuple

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
})();
""".replace("ROWS_MAX", str(ROWS_MAX)).replace("ROW_MAX", str(ROW_MAX))
# Each call hands the page one string or nothing: an array or an object would be put together by the page's own code.
_ROWS = "() => window.__lh_rows()"
_LINK = "asked => window.__lh_link(asked)"
_ROW_OF = "xpath=ancestor-or-self::*[self::tr or self::li or @role='row' or @role='listitem'][1]"
_LINKS = "a[href], [role=link]"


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

