"""Moving one mail: the step that ticks and presses, the proof by order, the record of moves and the grant's places."""
from __future__ import annotations

import dataclasses
import json
import re
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.tools.builtin import browser_grant as bg
from localharness.core.filelock import LockHeld
from localharness.tools.builtin import browser_move
from localharness.tools.builtin.browser_move import MOVE_S, SETTLE_S, TAIL_S, Moving, refused_hosts, refused_line, verdict
from localharness.tools.builtin.browser_pages import entry
from localharness.tools.builtin.browser_plugin import Control, Move, SiteEntry
from localharness.tools.builtin.browser_rows import MenuState, Row, State, row_key
from localharness.tools.builtin.browser_signin import Outcome
from tests.unit.test_browser_signin import FakeError

LIST = "https://lists.example/box/u/0/"
MOVE = Move(archive_key="y", menu_key="m", id_attr="data-thread", back_entry="Home", not_places=["Dump", "Scrap"])
SITE = entry({"lists.example": SiteEntry(lists=["/box/u/0/"], older=Control(role="button", name="Show earlier items"), move=MOVE)}, "lists.example")
ROWS = ["Sender A\nSubject A", "Sender B\nSubject B", "Sender C\nSubject C"]
IDS = ["18c2f0a1b3c4d5e6", "28c2f0a1b3c4d5e6", "38c2f0a1b3c4d5e6"]
KEY, ID, API, HOSTS = row_key(ROWS[0]), "18c2f0a1b3c4d5e6", SimpleNamespace(Error=FakeError), frozenset({"lists.example"})


class Stage:
    """A list page of three rows whose first can be ticked, a key that archives it, and a clock that moves only when the step waits."""

    def __init__(self, monkeypatch, folder: Path) -> None:
        self.log, self.clock, self.folder, self.handlers = [], 0.0, folder, {}
        self.rows, self.opens, self.ticks, self.extra, self.typing, self.dialog = list(ROWS), True, True, 0, False, False
        self.ticked, self.same, self.word, self.ident, self.states = False, True, None, ID, []
        self.works, self.after_key = True, None
        self.menu, self.field, self.entries, self.active, self.typed, self.opened = False, True, ["Inbox", "Taxes"], "Taxes", [], False
        self.after_text, self.after_enter, self.row_text, self.at_menu, self.found = None, None, ROWS[0], [], (1, None)
        self.tick_text, self.turned = ROWS[0], []
        monkeypatch.setattr(browser_move, "Turn", lambda *a: (self.turned.append(a), Replay())[1])
        self.ids, self.server, self.loaded, self.load_ok, self.landing = dict(zip(ROWS, IDS)), list(IDS), False, True, None
        self.page = SimpleNamespace(url=LIST, wait_for_timeout=self.wait, on=self.on, keyboard=SimpleNamespace(press=self.press, insert_text=self.insert))
        self.box = SimpleNamespace(scroll_into_view_if_needed=self.scroll, evaluate=self.compare, click=self.click)
        for name, fn in (("page_state", self.state), ("page_menu", self.show), ("box_by_ident", self.byid), ("page_rows", self.read), ("page_idents", self.idents), ("page_box", self.find), ("ident_of", self.id), ("box_text", self.text),
                         ("rest_pointer", self.rest), ("_now", lambda: self.clock)):
            monkeypatch.setattr(browser_move, name, fn)
        real = bg.open_move
        monkeypatch.setattr(bg, "open_move", lambda f, line: (self.log.append("record"), real(f, line))[1])

    async def idents(self, page, attr):
        return tuple(self.server if self.loaded else [self.ids[r] for r in self.rows if r in self.ids])

    async def fresh(self, address):
        self.log.append(("load", address))
        self.loaded, self.page.url = True, self.landing or address
        return self.load_ok

    def gone(self):
        self.rows.remove(ROWS[0])
        self.server.remove(ID)

    async def wait(self, ms):
        self.clock += ms / 1000

    def on(self, event, handler):
        self.handlers[event] = handler

    async def scroll(self, timeout):
        self.log.append("scroll")

    async def compare(self, expression, other):
        return self.same

    async def click(self, timeout):
        self.log.append("click")
        self.ticked = self.ticks

    async def rest(self, page):
        self.log.append("rest")

    async def state(self, page):
        self.log.append("state")
        if self.states:
            return self.states.pop(0)
        return State((self.tick_text,) if self.ticked else (), int(self.ticked) + self.extra, self.typing, self.dialog)

    async def read(self, page):
        return tuple(Row(t, self.opens) for t in self.rows)

    async def find(self, page, index, text):
        return self.word or self.box

    async def id(self, box, attr):
        self.log.append(("id", attr))
        return self.ident if type(self.ident) is str else self.ident.pop(0)

    async def text(self, box):
        return self.row_text

    async def show(self, page):
        return MenuState(self.field, tuple(self.entries), self.active if self.typed else None) if self.opened else MenuState(False, (), None)

    async def byid(self, page, attr, ident):
        return (self.found[0], self.box if self.found[0] == 1 else None)

    async def insert(self, text):
        self.log.append(("type", text))
        self.typed.append(text)
        if self.after_text:
            self.after_text(self)

    async def press(self, key):
        self.log.append(("key", key))
        self.at_key = bg.read_moves(self.folder)
        if key == "m" and self.menu:
            self.opened, self.at_menu = True, bg.read_moves(self.folder)
        if key == "Escape":
            self.opened = False
        if key == "Enter" and self.opened:
            self.opened = False
            if self.works and self.rows and self.row_text == ROWS[0] and not self.after_enter:
                self.gone()
            if self.after_enter:
                self.after_enter(self)
        if self.works and key == "y":
            self.gone()
        if self.after_key:
            self.after_key(self)

    @property
    def keys(self):
        return [e[1] for e in self.log if isinstance(e, tuple) and e[0] == "key"]


@pytest.fixture
def stage(monkeypatch, tmp_path):
    folder = tmp_path / "sign-in"
    folder.mkdir()
    return Stage(monkeypatch, folder)


def moving(stage, turn=None, place="archive") -> Moving:
    step = Moving(KEY, place, SITE, 1, stage.folder, "mail-reader", LIST, 1234, turn)
    step.fresh = stage.fresh
    return step


async def run(stage, step=None, clean=lambda: True):
    step = step or moving(stage)
    return step, await step(API, stage.page, clean)


class Req:
    def __init__(self, method, kind, host) -> None:
        self.resource_type, self.method, self.url = kind, method, f"https://{host}/x"


def request(method="POST", kind="fetch", host="lists.example"):
    return Req(method, kind, host)


async def test_a_row_ticked_alone_and_archived_ends_done_with_its_line_written_after_the_last_look_and_before_the_key(stage):
    step, got = await run(stage)
    assert got == "done" and step.pressed == "archive" and step.stopped == "" and step.seq == 1 and step.clicked
    assert stage.keys == ["y"] and stage.log.count("click") == 1
    at = stage.log.index(("key", "y"))
    assert stage.log[at - 1] == "record" and "state" in stage.log[:at - 1] and stage.log.index("record") > max(i for i, e in enumerate(stage.log[:at]) if e == "state")
    assert [(m["place"], m["key"], m["word"], m["id"], m["list"], m["page"], m["result"]) for m in stage.at_key] == [
        ("archive", "y", "", ID, LIST, 1, "pending")]
    step.settle(Outcome("ok"))
    assert [m["result"] for m in bg.read_moves(stage.folder)] == ["proved"] and step.why == "done"


async def test_the_pointer_is_at_rest_after_the_tick_and_before_each_read_that_follows_it(stage):
    await run(stage)
    after = stage.log[stage.log.index("click"):]
    assert after[1] == "rest" and all(after[i - 1] == "rest" for i, e in enumerate(after) if e == "state" and i > 1 and after[i - 1] != "state")


async def test_the_one_key_pressed_is_the_entrys_archive_key(stage):
    await run(stage)
    assert stage.keys == [MOVE.archive_key]


CASES = [
    ("a page that is not a listed address", lambda s: setattr(s.page, "url", LIST + "x"), "shut", "address"),
    ("a focused field", lambda s: setattr(s, "typing", True), "shut", "state"),
    ("a dialog", lambda s: setattr(s, "dialog", True), "shut", "state"),
    ("a box ticked outside any row", lambda s: setattr(s, "extra", 1), "shut", "state"),
    ("a state that cannot be read", lambda s: s.states.append(None), "shut", "state"),
    ("a row twice", lambda s: setattr(s, "rows", [ROWS[0], ROWS[0]]), "moved", ""),
    ("no such row", lambda s: setattr(s, "rows", [ROWS[1]]), "moved", ""),
    ("a row that does not open", lambda s: setattr(s, "opens", False), "shut", "box"),
    ("no box", lambda s: setattr(s, "word", "none"), "shut", "box"),
    ("two boxes", lambda s: setattr(s, "word", "several"), "shut", "box"),
    ("a row that is not one link", lambda s: setattr(s, "word", "link"), "shut", "box"),
    ("no id", lambda s: setattr(s, "ident", "none"), "shut", "id"),
    ("two ids", lambda s: setattr(s, "ident", "several"), "shut", "id"),
    ("an id of another shape", lambda s: setattr(s, "ident", "shape"), "shut", "id"),
    ("a tick that does not show", lambda s: setattr(s, "ticks", False), "shut", "box"),
    ("a box that is another box at the second look", lambda s: setattr(s, "same", False), "moved", ""),
]


@pytest.mark.parametrize("what, change, word, cause", CASES, ids=[c[0] for c in CASES])
async def test_a_page_that_is_not_clear_ends_the_step_before_the_key_and_leaves_no_line(stage, what, change, word, cause):
    change(stage)
    step, got = await run(stage)
    assert (got, step.stopped, step.pressed) == (word, cause, "") and stage.keys == [] and bg.read_moves(stage.folder) == [] and not (stage.folder / "moves.jsonl").exists()


@pytest.mark.parametrize("what, change, cause", [
    ("a second box ticked between the looks", lambda s: setattr(s, "states", [State((), 0, False, False), State((), 1, False, False)]), "state"),
    ("a dialog opened between the looks", lambda s: setattr(s, "states", [State((), 0, False, False), State((), 0, False, True)]), "state"),
    ("a handle with another id", lambda s: setattr(s, "ident", [ID, "28c2f0a1b3c4d5e6"]), "id"),
])
async def test_nothing_is_clicked_when_the_vet_of_the_handle_that_would_be_clicked_fails_and_the_cause_is_the_state_or_the_id_not_a_missing_row(stage, what, change, cause):
    change(stage)
    step, got = await run(stage)
    assert (got, step.stopped) == ("shut", cause) and "click" not in stage.log and stage.keys == [] and not step.clicked


async def test_a_page_that_stops_being_clean_after_the_tick_or_before_the_key_presses_nothing(stage):
    flags = iter([True, True, False])
    step, got = await run(stage, clean=lambda: next(flags, False))
    assert got == "shut" and step.stopped == "address" and stage.keys == [] and not (stage.folder / "moves.jsonl").exists()


async def test_a_row_that_stops_being_the_only_one_ticked_before_the_key_presses_nothing(stage, monkeypatch):
    calls = iter(range(100))
    real = stage.state

    async def late(page):
        got = await real(page)
        return got._replace(all=2) if stage.ticked and next(calls) >= 1 else got

    monkeypatch.setattr(browser_move, "page_state", late)
    step, got = await run(stage)
    assert got == "shut" and step.stopped == "state" and stage.keys == [] and not (stage.folder / "moves.jsonl").exists()


async def test_a_record_that_cannot_be_written_means_no_key(stage, monkeypatch):
    def refuse(folder, line):
        raise OSError("read-only")

    monkeypatch.setattr(bg, "open_move", refuse)
    step, got = await run(stage)
    assert (got, step.stopped, step.pressed, step.seq) == ("shut", "record", "", 0) and stage.keys == [] and step.clicked


@pytest.mark.parametrize("have, goes", [(49, True), (50, False)])
async def test_the_day_limit_is_read_under_the_lock_and_at_fifty_nothing_is_ticked(stage, have, goes):
    for _ in range(have):
        bg.open_move(stage.folder, {"agent": "mail-reader", "place": "archive", "key": "y", "word": "", "id": ID, "list": LIST, "page": 1})
    step, got = await run(stage)
    assert (got == "done") is goes and (stage.keys == ["y"]) is goes and ("click" in stage.log) is goes
    assert goes or got == "limit"


class Replay:
    def __init__(self, why="", until=1000.0) -> None:
        self.why, self.until, self.clicked, self.count = why, until, True, 2

    async def __call__(self, api, page, clean):
        return self.why


@pytest.mark.parametrize("why", ["last", "unknown", "not-one", "slow", "stopped"])
async def test_a_replay_that_stops_ends_the_step_with_its_reason_and_ticks_nothing(stage, why):
    step, got = await run(stage, moving(stage, Replay(why)))
    assert got == why and "click" not in stage.log and stage.keys == [] and step.clicked and not (stage.folder / "moves.jsonl").exists()


@pytest.mark.parametrize("left, goes", [(TAIL_S + 1, True), (TAIL_S - 1, False)])
async def test_a_replay_that_leaves_less_than_the_tail_s_time_ends_slow_and_ticks_nothing(stage, left, goes):
    step, got = await run(stage, moving(stage, Replay(until=left)))
    assert (got == "done") is goes and ("click" in stage.log) is goes and (goes or got == "slow")


@pytest.mark.parametrize("effect, after_key, want", [
    ("the row leaves", None, "done"),
    ("nothing happens", "stay", "still"),
    ("a different row leaves", "other", "other"),
    ("every row goes", "empty", "unproved"),
    ("the page shows it leave and the server keeps it", "shown", "still"),
])
async def test_each_ending_after_the_key_is_told_by_a_fresh_look_and_closes_the_line_with_its_result(stage, effect, after_key, want):
    if after_key == "stay":
        stage.works = False
    if after_key == "other":
        stage.works = False
        stage.after_key = lambda s: s.server.remove(IDS[1])
    if after_key == "empty":
        stage.after_key = lambda s: s.server.clear()
    if after_key == "shown":
        stage.works = False
        stage.after_key = lambda s: s.rows.remove(ROWS[0])
    step, got = await run(stage)
    assert got == want and step.pressed == "archive" and step.before == tuple(IDS) and step.after == tuple(stage.server)
    assert ("load", LIST) in stage.log
    step.settle(Outcome("ok") if got == "done" else Outcome("failed", why=got))
    assert bg.read_moves(stage.folder)[0]["result"] == {"done": "proved", "other": "other", "still": "still"}.get(got, "unproved") and step.why == got


ROWS_KEYS = [row_key(r) for r in ROWS]


async def test_the_step_waits_settle_s_after_the_rows_key_is_gone_and_never_longer_than_move_s_from_the_key(stage):
    await run(stage)
    assert SETTLE_S <= stage.clock < MOVE_S
    stage.rows, stage.works, stage.clock, stage.ticked, stage.server, stage.loaded = list(ROWS), False, 0.0, False, list(IDS), False
    await run(stage)
    assert MOVE_S <= stage.clock < MOVE_S + 10


async def test_the_pages_own_requests_are_not_read_and_the_look_happens_whatever_the_page_is_doing(stage):
    step, got = await run(stage)
    assert got == "done" and "request" not in stage.handlers and not hasattr(step, "unfinished")


async def test_a_look_that_cannot_load_or_never_settles_or_is_not_clean_leaves_the_move_unproved(stage):
    stage.load_ok = False
    step, got = await run(stage)
    assert (got, step.after, step.pressed) == ("unproved", (), "archive")


async def test_a_page_that_is_not_clean_after_the_look_is_unproved(stage):
    step, got = await run(stage, clean=lambda: not stage.loaded)
    assert (got, step.after) == ("unproved", ())


async def test_a_move_on_a_later_page_turns_the_same_pages_again_after_the_look(stage):
    first = moving(stage, Replay(until=1000.0))
    first.page = 3
    step, got = await run(stage, first)
    assert got == "done" and stage.turned == [(SITE, 2, 1000.0, True)] and step.after == tuple(stage.server)


async def test_a_second_turn_that_stops_leaves_the_move_unproved(stage, monkeypatch):
    monkeypatch.setattr(browser_move, "Turn", lambda *a: Replay("slow"))
    first = moving(stage, Replay(until=1000.0))
    first.page = 3
    step, got = await run(stage, first)
    assert (got, step.after) == ("unproved", ())


async def test_a_before_read_without_the_moved_id_refuses_before_the_key(stage):
    stage.ids[ROWS[0]] = "ffffffffffffffff"
    step, got = await run(stage)
    assert got == "moved" and stage.keys == [] and not step.seq and not (stage.folder / "moves.jsonl").exists()


async def test_a_visit_that_fails_after_the_key_is_unproved_and_before_it_is_stopped_on_the_tick_or_the_state(stage):
    stage.after_key = lambda s: (_ for _ in ()).throw(FakeError("closed"))
    step, got = await run(stage)
    assert (got, step.pressed) == ("unproved", "archive")

    async def broken(page, index, text):
        raise FakeError("detached")

    stage.after_key, stage.rows = None, list(ROWS)
    browser_move.page_box = broken
    step, got = await run(stage)
    assert (got, step.pressed, step.stopped) == ("shut", "", "state")


def test_a_step_that_was_asked_to_click_has_clicked_and_a_turn_that_clicked_counts(stage):
    step = moving(stage)
    assert not step.clicked
    step.click_asked()
    assert step.clicked and moving(stage, SimpleNamespace(clicked=True)).clicked


def test_settle_leaves_a_line_pending_when_the_record_cannot_be_written_and_names_a_timeout_after_the_key_unproved(stage, monkeypatch):
    step = moving(stage)
    step.pressed, step.seq = "archive", bg.open_move(stage.folder, {"agent": "mail-reader", "place": "archive", "key": "y", "word": "", "id": ID, "list": LIST, "page": 1})
    monkeypatch.setattr(bg, "close_move", lambda *a, **k: (_ for _ in ()).throw(OSError("gone")))
    step.settle(Outcome("failed"))
    assert step.why == "unproved" and bg.read_moves(stage.folder)[0]["result"] == "pending"


# --- the proof ---------------------------------------------------------------------------------------

def v(before, after, ident="K", clean=True):
    return verdict(tuple(before.split()), tuple(after.split()), ident, clean)


@pytest.mark.parametrize("before, after, want", [
    ("a K c d", "a c d", "done"),
    ("a K c d", "a c d e", "done"),
    ("a b K", "a b", "done"),
    ("a b K", "a b x", "done"),
    ("a K c d e", "N1 N2 a c d", "done"),
    ("a K c d", "N a c d", "done"),
    ("a K c d", "a K c d", "still"),
    ("a K c d", "N a K c d", "still"),
    ("a K c d", "a K c d e", "still"),
    ("a K c d", "a K c", "other"),
    ("a K c d", "a K d", "other"),
    ("a K c d", "N a K d", "other"),
    ("a K c d", "a c", "unproved"),
    ("a K c d", "N1 N2 a K", "still"),
    ("a K c d", "N1 a K", "unproved"),
    ("a K c d e f", "N a c d", "unproved"),
    ("a K c d", "p q r s", "unproved"),
    ("a K c d", "", "unproved"),
    ("K c d", "N c d", "done"),
    ("a K c d e f g h", "N1 N2 N3 N4 a c d e", "done"),
    ("a K c d e f g h", "N1 N2 N3 N4 N5 a c d", "unproved"),
    ("a K c d e f g h", "N1 a c d e f", "unproved"),
    ("a K c d e f g h", "a K c d e f g h", "still"),
    ("a K c d e f g h", "a K c d e f", "unproved"),
    ("a K c d e f g h", "a K c d e", "unproved"),
    ("a K c d e f g h", "N1 N2 a c d e f g", "done"),
    ("a K c d e f g h", "N1 a c d e f g", "unproved"),
    ("a K c d e f g h", "a d e f g h", "unproved"),
    ("a K c d e f g h", "a K d e f g h", "other"),
    ("a K c d e f g h", "a K e f g h", "unproved"),
    ("a K c d e f g h", "N a K c d e f g", "still"),
    ("a K c d e f g h", "N1 N2 a K c d e f", "still"),
])
def test_the_ids_before_and_after_the_key_in_a_fresh_look_give_the_ending(before, after, want):
    assert v(before, after) == want


@pytest.mark.parametrize("before, after, want", [
    ("id000001 id000002 id000003 id000004 id000005", "id000009 id000008 id000001 id000003 id000004", "done"),
    ("id000001 id000002 id000003 id000004 id000005", "id000001 id000003 id000004 id000005 id000007", "done"),
    ("id000001 id000002 id000003 id000004 id000005", "id000001 id000004 id000005 id000009 id000008", "unproved"),
    ("id000001 id000002 id000003 id000004 id000005", "id000009 id000008 id000001 id000002 id000003", "still"),
])
def test_the_four_worked_examples_of_the_tail_rule(before, after, want):
    assert v(before, after, "id000002") == want


def test_a_page_that_is_not_clean_or_a_moved_id_not_in_the_before_read_is_unproved():
    assert v("a K c", "a c", clean=False) == "unproved" and v("a b c", "a c", "K") == "unproved" and v("", "a c") == "unproved"


# --- the hosts of the page ------------------------------------------------------------------------------

def test_refused_hosts_keep_at_most_eight_that_the_grant_takes_and_drop_the_long_the_hyphened_the_dotted_and_the_bad():
    long = "a" * 64 + ".example"
    got = refused_hosts([long, "-x.example", ".x.example", "bad host", "Upper.example", "", *(f"h{i}.example" for i in range(9))])
    assert got == [f"h{i}.example" for i in range(8)] and refused_hosts(["a" * 63 + ".example"]) == []


def test_refused_line_names_the_hosts_and_is_empty_with_none():
    assert refused_line(["static.example"]).startswith("The page was refused these hosts: static.example. ") and refused_line(["-x.example"]) == ""


# --- the grant's places and the record -----------------------------------------------------------------

def plant(folder, seq, **fields):
    path = folder / "moves.jsonl"
    path.write_text("".join(json.dumps({**d, **fields} if d.get("seq") == seq else d) + "\n" for d in map(json.loads, path.read_text().splitlines())))


def line(**fields):
    return {"agent": "mail-reader", "place": "archive", "key": "y", "word": "", "id": ID, "list": LIST, "page": 1, **fields}


@pytest.mark.parametrize("value", ["archive", "Taxes", "Büro", "Scrap-mail", "a" * 40, "Kids 2019", "R.2_b", "7"])
def test_a_place_is_archive_or_a_label_of_letters_digits_spaces_and_three_marks(value):
    assert bg.place_ok(value) == value


@pytest.mark.parametrize("value", ["", "a" * 41, "Taxes/2019", "R&D", "Kids (school)", "Bills: 2019", "Scrap?", " x", "x ", "\u200bx", "-x", "it's", None, 7])
def test_a_place_with_another_mark_or_edge_is_refused_with_the_line_that_names_the_marks(value):
    with pytest.raises(ValueError, match=r"A place is up to 40 letters, digits, spaces and \. _ - ; a label with / & \( \) : ' \? or another mark cannot be a place\."):
        bg.place_ok(value)


def test_a_grant_with_one_bad_place_reads_as_having_none_and_places_keep_their_order_without_repeats():
    assert bg._places(["archive", "Taxes", "archive"]) == (("archive", "Taxes"), ()) and bg._places(["archive", "Bad/x"]) == ((), ("Bad/x",))
    assert bg._places(None) == ((), ()) and bg._places("archive") == ((), ())


def test_a_place_the_entry_keeps_for_itself_is_refused_without_case():
    assert bg.place_refused("Taxes", SITE) == "Taxes" and bg.place_refused("Scrap-mail", SITE) == "Scrap-mail"
    for name in ("Scrap", "scrap", "DUMP", "Home", "home"):
        with pytest.raises(ValueError, match=f"{name} is a place the harness never moves to; choose another name."):
            bg.place_refused(name, SITE)
    with pytest.raises(ValueError, match="cannot be a place"):
        bg.place_refused("Taxes/2019", SITE)


def test_numbered_is_true_for_expand_or_places_and_a_reader_keeps_its_places_through_every_change(tmp_path):
    base = bg.Grant("g", "a", ("lists.example/box",), (), "x/y", "/b", "2026-01-01T00:00:00Z")
    assert not base.numbered
    assert dataclasses.replace(base, expand=True).numbered and dataclasses.replace(base, places=("archive",)).numbered
    folder = tmp_path / "g"
    folder.mkdir()
    bg.write_grants(folder, (dataclasses.replace(base, places=("archive",)),))
    assert bg.read_grants(folder)[0].places == ("archive",)
    bg.write_grants(folder, (dataclasses.replace(bg.read_grants(folder)[0], expand=True),), replace=True)
    assert bg.read_grants(folder)[0].places == ("archive",)


def test_a_move_gets_the_next_number_and_a_line_is_closed_by_its_number_and_the_file_is_private(tmp_path):
    assert (bg.open_move(tmp_path, line()), bg.open_move(tmp_path, line())) == (1, 2)
    bg.close_move(tmp_path, 2, "proved")
    assert [(m["seq"], m["result"]) for m in bg.read_moves(tmp_path)] == [(1, "pending"), (2, "proved")]
    assert stat.S_IMODE((tmp_path / "moves.jsonl").stat().st_mode) == 0o600


def test_the_two_hundred_and_first_move_drops_the_first(tmp_path):
    for _ in range(bg.MOVES_KEPT + 1):
        bg.open_move(tmp_path, line())
    kept = bg.read_moves(tmp_path)
    assert len(kept) == bg.MOVES_KEPT and kept[0]["seq"] == 2 and kept[-1]["seq"] == bg.MOVES_KEPT + 1


@pytest.mark.parametrize("have, counted", [(49, 49), (50, 50)])
def test_every_move_of_the_day_counts_whatever_its_result(tmp_path, have, counted):
    for i in range(have):
        bg.open_move(tmp_path, line())
        bg.close_move(tmp_path, i + 1, ["proved", "unproved", "other", "pending"][i % 4])
    assert len(bg.moved_since(tmp_path)) == counted


def test_a_move_older_than_a_day_does_not_count_and_one_younger_does(tmp_path):
    for hours in (25, 23):
        seq = bg.open_move(tmp_path, line())
        plant(tmp_path, seq, at=(datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    assert len(bg.moved_since(tmp_path)) == 1 and bg.moved_since(tmp_path / "none") == []


@pytest.mark.parametrize("change", [{"id": "BAD"}, {"place": "Taxes/2019"}, {"agent": "Bad Agent"}, {"key": "Y"}, {"list": "http://x/"}, {"list": "https://x.example/" + "a" * 300}, {"page": "1"}])
def test_a_line_whose_shape_is_wrong_is_skipped(tmp_path, change):
    bg.open_move(tmp_path, line())
    with (tmp_path / "moves.jsonl").open("a") as f:
        f.write(json.dumps({"seq": 9, "at": bg.now(), **line(**change), "result": "proved"}) + "\nnot json\n[]\n")
    assert [m["seq"] for m in bg.read_moves(tmp_path)] == [1]


def test_the_cap_of_the_record_holds_the_most_lines_of_the_longest_shape():
    longest = json.dumps({"seq": 10 ** 9, "at": "2026-12-21T09:14:03Z", "agent": "a" * 32, "place": "p" * 40, "key": "y", "word": "w" * 40, "id": "f" * 40,
                          "list": "https://" + "h" * (bg.LIST_MAX - 9) + "/", "page": 5, "result": "unproved", "back": "2026-12-21T09:14:03Z"})
    assert bg.RECORD_MAX >= bg.MOVES_KEPT * (len(longest) + 1) and bg.MOVES_KEPT > bg.MOVES_DAY


def test_a_record_over_the_cap_or_unreadable_counts_as_the_limit_and_is_never_written_over(tmp_path):
    path = tmp_path / "moves.jsonl"
    path.write_text("x" * (bg.RECORD_MAX + 1))
    assert len(bg.moved_since(tmp_path)) == bg.MOVES_DAY and bg.lost(tmp_path) and bg.read_moves(tmp_path) == []
    with pytest.raises(OSError):
        bg.open_move(tmp_path, line())
    with pytest.raises(OSError):
        bg.close_move(tmp_path, 1, "proved")
    assert path.read_text() == "x" * (bg.RECORD_MAX + 1)
    path.unlink()
    path.mkdir()
    assert bg.lost(tmp_path) and len(bg.moved_since(tmp_path)) == bg.MOVES_DAY


def test_a_record_that_is_not_there_is_no_moves(tmp_path):
    assert bg.moved_since(tmp_path) == [] and bg.read_moves(tmp_path) == [] and not bg.lost(tmp_path)


def test_lifts_names_the_moment_the_oldest_time_leaves_the_day():
    assert bg.lifts(["2026-12-21T09:14:03Z", "2026-12-21T10:00:00Z"]) == "2026-12-22 09:14 UTC" and bg.lifts(["", "x"]) == "" and bg.lifts([]) == ""


def test_a_stamp_keeps_the_place_pressed_and_the_cause_a_move_stopped_on(tmp_path):
    folder = tmp_path / "s"
    folder.mkdir()
    bg.record(folder, "a", "failed", None, None, "archive", "")
    bg.record(folder, "b", "failed", None, None, "", "box")
    assert bg.read_last(folder, "a")["attempt"]["pressed"] == "archive" and "stopped" not in bg.read_last(folder, "a")["attempt"]
    assert bg.read_last(folder, "b")["attempt"]["stopped"] == "box" and "pressed" not in bg.read_last(folder, "b")["attempt"]


def test_no_line_of_the_record_holds_text_of_a_mail():
    assert re.fullmatch(r"[0-9a-z]{8,40}", ID) and set(line()) == {"agent", "place", "key", "word", "id", "list", "page"}


def test_a_put_back_is_a_line_of_its_own_that_read_moves_joins_to_its_move_and_a_second_move_is_not_touched(tmp_path):
    bg.open_move(tmp_path, line())
    bg.open_move(tmp_path, line(place="Taxes", key="m", word="Taxes"))
    bg.back_move(tmp_path, 2, "m", "Home")
    got = bg.read_moves(tmp_path)
    assert [(m["seq"], bool(m.get("back")), m["key"], m["word"]) for m in got] == [(1, False, "y", ""), (2, True, "m", "Taxes")]
    assert len(bg.moved_since(tmp_path)) == 2


def test_the_two_hundred_and_first_move_drops_its_back_line_with_it(tmp_path):
    for _ in range(bg.MOVES_KEPT + 1):
        bg.open_move(tmp_path, line())
    bg.back_move(tmp_path, 1, "m", "Home")
    bg.open_move(tmp_path, line())
    assert all(d.get("seq") != 1 for d in map(json.loads, (tmp_path / "moves.jsonl").read_text().splitlines())) and len(bg.read_moves(tmp_path)) == bg.MOVES_KEPT


# --- the menu --------------------------------------------------------------------------------------

def label(stage, **fields):
    stage.menu = True
    for k, v in fields.items():
        setattr(stage, k, v)
    return moving(stage, place="Taxes")


async def test_a_label_is_moved_with_the_menu_key_the_name_as_input_only_and_enter_and_the_line_is_written_just_before_enter(stage):
    step = label(stage)
    got = (await run(stage, step))[1]
    assert got == "done" and stage.keys == ["m", "Enter"] and stage.typed == ["Taxes"] and step.pressed == "Taxes"
    assert stage.at_menu == [] and [(m["place"], m["key"], m["word"], m["result"]) for m in stage.at_key] == [("Taxes", "m", "Taxes", "pending")]


@pytest.mark.parametrize("what, change", [
    ("two entries of the name", dict(entries=["Taxes", "Taxes"])),
    ("a create entry highlighted", dict(entries=["Make one"], active="Make one")),
    ("a longer name highlighted", dict(entries=["Taxes 2019"], active="Taxes 2019")),
    ("an equal entry that is not highlighted", dict(active="Inbox")),
    ("no highlighted entry", dict(active=None)),
    ("no entry", dict(entries=[])),
])
async def test_a_menu_without_exactly_one_highlighted_entry_equal_to_the_name_is_closed_and_enter_is_never_pressed(stage, what, change):
    step = label(stage, **change)
    got = (await run(stage, step))[1]
    assert (got, step.stopped, step.pressed) == ("shut", "entry", "") and stage.keys == ["m", "Escape"] and not (stage.folder / "moves.jsonl").exists()


async def test_a_menu_whose_field_does_not_take_focus_is_closed_and_nothing_is_typed(stage):
    step = label(stage, field=False)
    assert (await run(stage, step))[1] == "shut" and step.stopped == "menu" and stage.keys == ["m", "Escape"] and stage.typed == []


async def test_a_selection_that_changes_after_the_menu_opened_closes_it_and_presses_no_enter(stage):
    step = label(stage, after_text=lambda s: setattr(s, "extra", 1))
    assert (await run(stage, step))[1] == "shut" and step.stopped == "state" and stage.keys == ["m", "Escape"] and not (stage.folder / "moves.jsonl").exists()


async def test_a_record_that_cannot_be_written_closes_the_menu_and_presses_no_enter(stage, monkeypatch):
    monkeypatch.setattr(bg, "open_move", lambda f, line: (_ for _ in ()).throw(OSError("read-only")))
    step = label(stage)
    assert (await run(stage, step))[1] == "shut" and step.stopped == "record" and stage.keys == ["m", "Escape"]


async def test_a_typing_focus_or_dialog_in_the_menu_is_not_read_because_an_open_menu_may_set_them(stage):
    step = label(stage, after_text=lambda s: (setattr(s, "typing", True), setattr(s, "dialog", True)))
    assert (await run(stage, step))[1] == "done" and stage.keys == ["m", "Enter"]


async def test_a_label_that_is_not_proved_ends_the_runs_moves_like_any_key_and_records_the_menu_key_and_word(stage):
    stage.works = False
    step = label(stage)
    assert (await run(stage, step))[1] == "still" and step.pressed == "Taxes"


# --- the view and put-back ---------------------------------------------------------------------------

def view(stage, fragment="everything"):
    stage.page.url = LIST + "#" + fragment
    stage.found = (1, stage.box)


def putting(stage, place="archive", site=SITE, expect="everything"):
    step = browser_move.PuttingBack(ID, place, site, expect, LIST)
    step.fresh = stage.fresh
    return step


async def test_a_view_that_is_not_the_one_built_is_a_veto_and_nothing_is_ticked_or_pressed(stage):
    view(stage, "inbox")
    step = putting(stage)
    assert await step(API, stage.page, lambda: True) == "view" and stage.keys == [] and "click" not in stage.log
    stage.page.url = "https://lists.example/other/#everything"
    assert await putting(stage)(API, stage.page, lambda: True) == "view"


async def test_a_view_is_read_without_percent_encoding_and_spaces_as_plus(stage):
    stage.page.url = LIST + "#tag/Tax%202019"
    stage.found = (1, stage.box)
    stage.menu, stage.entries, stage.active = True, ["Home"], "Home"
    step = putting(stage, "Tax 2019", expect="tag/Tax+2019")
    assert await step(API, stage.page, lambda: True) == "done"


@pytest.mark.parametrize("found, want", [((0, None), "missing"), ((2, None), "twice")])
async def test_a_conversation_that_is_not_on_the_page_or_is_on_it_twice_is_not_touched(stage, found, want):
    view(stage)
    stage.found = found
    assert await putting(stage)(API, stage.page, lambda: True) == want and stage.keys == [] and "click" not in stage.log


async def test_a_row_found_by_its_id_is_ticked_and_moved_back_with_the_menu_key_the_back_entry_as_input_and_enter(stage):
    view(stage)
    stage.menu, stage.entries, stage.active = True, ["Home", "Taxes"], "Home"
    stage.after_enter = lambda s: setattr(s, "row_text", "Sender A\nSubject A\nHome")
    step = putting(stage)
    assert await step(API, stage.page, lambda: True) == "done" and step.changed
    assert stage.keys == ["m", "Enter"] and stage.typed == ["Home"] and stage.log.count("click") == 1 and not (stage.folder / "moves.jsonl").exists()


async def test_a_put_back_whose_fresh_look_does_not_find_the_mail_is_not_changed(stage):
    view(stage)
    stage.menu, stage.entries, stage.active = True, ["Home"], "Home"
    stage.works = False
    stage.server.remove(ID)
    step = putting(stage)
    assert await step(API, stage.page, lambda: True) == "done" and not step.changed


async def test_a_put_back_menu_with_no_back_entry_is_closed_with_no_enter(stage):
    view(stage)
    stage.menu, stage.entries, stage.active = True, ["Taxes"], "Taxes"
    step = putting(stage)
    assert await step(API, stage.page, lambda: True) == "shut" and step.stopped == "entry" and stage.keys == ["m", "Escape"]


def test_a_view_is_the_lists_address_and_the_entrys_fragment_with_spaces_as_plus_and_none_without_one():
    full = SITE._replace(move=MOVE.model_copy(update={"archive_view": "#everything", "label_view": "#tag/{name}"}))
    assert browser_move.view_url(full, line()) == LIST + "#everything"
    assert browser_move.view_url(full, line(place="Tax 2019")) == LIST + "#tag/Tax+2019"
    assert browser_move.view_url(SITE, line()) is None and browser_move.view_url(SITE, line(place="Taxes")) is None
    for bad in ({"list": "https://lists.example/box/u/9/"}, {"id": "ABC"}, {"place": "Tax/es"}, {"list": None}):
        assert browser_move.view_url(full, line(**bad)) is None
    assert browser_move.view_url(SITE._replace(move=None), line()) is None


@pytest.fixture
def putback(monkeypatch, tmp_path):
    full = SITE._replace(move=MOVE.model_copy(update={"archive_view": "#everything", "label_view": "#tag/{name}"}))
    folder = tmp_path / "sign-in"
    folder.mkdir()
    seq = bg.open_move(folder, line())
    bg.close_move(folder, seq, "proved")
    grant = bg.Grant("g", "mail-reader", ("lists.example/box",), (), "x/y", "/b", "2026-01-01T00:00:00Z")
    state = SimpleNamespace(out=Outcome("ok"), changed=True, urls=[], site=full, pressed=False, stopped="")
    monkeypatch.setattr(bg, "trusted_browser", lambda path, base: Path("/b"))

    async def visit(folder, grant, browser, url, sandbox, seconds, step, places=()):
        state.urls.append((url, places))
        step.changed, step.pressed, step.stopped = state.changed, state.pressed and "archive", state.stopped
        return state.out

    monkeypatch.setattr(browser_move, "guarded_visit", visit)
    return SimpleNamespace(folder=folder, grant=grant, state=state, run=lambda: browser_move.put_back(tmp_path, folder, grant, bg.read_moves(folder)[0], state.site)[0],
                           done=lambda: browser_move.put_back(tmp_path, folder, grant, bg.read_moves(folder)[0], state.site)[1])


def test_a_proved_move_whose_row_changed_is_put_back_and_the_back_line_is_written_with_the_menu_key_and_word(putback):
    assert putback.run() == browser_move.PUT_BACK.format(seq=1)
    assert putback.state.urls == [(LIST + "#everything", ("archive",))]
    assert bg.read_moves(putback.folder)[0]["back"] and [json.loads(x)["word"] for x in (putback.folder / "moves.jsonl").read_text().splitlines()][-1] == "Home"


def test_a_move_not_proved_is_not_marked_put_back_and_a_mail_a_fresh_look_does_not_find_says_it_may_or_may_not_be_back(putback):
    bg.close_move(putback.folder, 1, "unproved")
    assert putback.run() == browser_move.UNPROVED_BACK.format(seq=1) and "back" not in bg.read_moves(putback.folder)[0]
    bg.close_move(putback.folder, 1, "proved")
    putback.state.changed = False
    assert putback.run() == ("Move 1: the keys were sent, and a fresh look at the list did not find the mail in it, so it may or may not be back. "
                             "Nothing is recorded as put back. Look in archive and in the list.") and "back" not in bg.read_moves(putback.folder)[0]
    assert putback.done() is False


@pytest.mark.parametrize("why, stopped, line_", [
    ("view", "view", browser_move.NO_VIEW.format(seq=1, place="archive")),
    ("missing", "", browser_move.NOT_FOUND.format(seq=1, place="archive")),
    ("twice", "", "Move 1 could not be put back: its row was found twice. Nothing was moved."),
    ("moved", "", "Move 1 could not be put back: its row changed while it was being ticked. Nothing was moved."),
    ("shut", "entry", "Move 1 could not be put back: the menu showed no one entry named Home. Nothing was moved."),
    ("shut", "menu", "Move 1 could not be put back: the menu's field did not take focus. Nothing was moved."),
    ("shut", "selection", "Move 1 could not be put back: the selection changed after the menu opened. Nothing was moved."),
    ("shut", "box", "Move 1 could not be put back: its row could not be ticked alone. Nothing was moved."),
])
def test_each_way_a_put_back_stops_before_its_keys_has_its_line_and_writes_no_back_line(putback, why, stopped, line_):
    putback.state.out, putback.state.stopped = Outcome("failed", why=why), stopped
    assert putback.run() == line_ and putback.done() is False and "back" not in bg.read_moves(putback.folder)[0]


@pytest.mark.parametrize("why, pressed", [("", False), ("slow", False), ("unproved", True), ("shut", True)])
def test_a_put_back_that_did_not_finish_or_whose_keys_were_sent_never_says_nothing_was_moved(putback, why, pressed):
    putback.state.out, putback.state.pressed = Outcome("failed", why=why), pressed
    assert putback.run() == "Move 1: the put-back did not finish, so the mail may or may not be back in the list. Look in archive and in the list."
    assert putback.done() is False and "back" not in bg.read_moves(putback.folder)[0]


def test_a_lapsed_sign_in_a_grant_that_changed_and_an_entry_with_no_view_are_told_and_a_busy_sign_in_raises(putback):
    putback.state.out = Outcome("lapsed")
    assert putback.run().endswith("Nothing was done.") and "lapsed" in putback.run()
    putback.state.out = Outcome("in-use")
    with pytest.raises(LockHeld):
        putback.run()
    putback.state.out = None
    assert "changed while you were reading" in putback.run()
    putback.state.site = None
    assert putback.run() == browser_move.NO_WAY.format(seq=1, place="archive")


def test_a_back_line_that_cannot_be_written_is_told_and_the_put_back_stays_done(putback, monkeypatch):
    monkeypatch.setattr(bg, "back_move", lambda *a, **k: (_ for _ in ()).throw(OSError("full")))
    assert putback.run() == browser_move.NOT_NOTED.format(seq=1)


# --- put-back counts a change as the move does ---------------------------------------------------------

async def put_with(stage, after):
    view(stage)
    stage.menu, stage.entries, stage.active = True, ["Home"], "Home"
    stage.after_enter = after
    step = putting(stage)
    return step, await step(API, stage.page, lambda: True)


async def test_a_mail_a_fresh_look_finds_in_the_list_is_changed_and_one_it_does_not_find_is_not(stage):
    step, why = await put_with(stage, lambda s: None)
    assert why == "done" and step.changed and ("load", LIST) in stage.log


async def test_a_put_back_whose_fresh_look_lacks_the_id_is_not_changed_with_the_others_there(stage):
    stage.works = False
    stage.server.remove(ID)
    step, why = await put_with(stage, lambda s: None)
    assert why == "done" and not step.changed and stage.server == IDS[1:]


async def test_a_browser_error_after_the_keys_is_not_a_stop_before_them(stage):
    step, why = await put_with(stage, lambda s: (_ for _ in ()).throw(FakeError("closed")))
    assert why == "unproved" and step.pressed == "archive" and not step.changed


async def test_a_selection_that_changes_after_the_menu_opened_is_its_own_cause(stage):
    view(stage)
    stage.menu, stage.entries, stage.active = True, ["Home"], "Home"
    stage.after_text = lambda s: setattr(s, "extra", 1)
    step = putting(stage)
    assert await step(API, stage.page, lambda: True) == "shut" and step.stopped == "selection" and stage.keys == ["m", "Escape"]


async def test_the_handle_put_back_clicks_is_the_one_just_looked_up(stage, monkeypatch):
    view(stage)
    stage.menu, stage.entries, stage.active = True, ["Home"], "Home"
    calls = []

    async def byid(page, attr, ident):
        calls.append(len(calls) + 1)
        n = calls[-1]

        async def click(timeout):
            stage.log.append(("clicked", n))
            stage.ticked = True

        return 1, SimpleNamespace(scroll_into_view_if_needed=stage.scroll, evaluate=stage.compare, click=click)

    monkeypatch.setattr(browser_move, "box_by_ident", byid)
    await putting(stage)(API, stage.page, lambda: True)
    assert [e for e in stage.log if isinstance(e, tuple) and e[0] == "clicked"] == [("clicked", 5)]


# --- a record line the harness writes is one it keeps and counts ----------------------------------------

async def test_a_list_address_the_record_would_drop_stops_the_move_before_the_tick_and_writes_no_line(stage):
    step = moving(stage)
    step.url = "https://" + "h" * 200 + ".example/box/u/0/"
    got = (await run(stage, step))[1]
    assert (got, step.stopped) == ("shut", "address") and "click" not in stage.log and stage.keys == [] and not (stage.folder / "moves.jsonl").exists()


async def test_every_line_the_step_writes_is_counted_and_listed_whatever_the_address_it_was_given(stage):
    step, got = await run(stage)
    assert got == "done" and len(bg.moved_since(stage.folder)) == 1 and len(bg.read_moves(stage.folder)) == 1


# --- what the model is told after a key ---------------------------------------------------------------

@pytest.mark.parametrize("after, clause", [
    ((), ", and the list could not be read again after the key"),
    (("i0", "i2"), ", and the list changed in other ways"),
    (("i0", "i1", "i2", "i3"), ""),
])
def test_the_list_changed_in_other_ways_is_told_only_when_a_look_was_read_and_lacks_more_than_the_moved_mail(stage, after, clause):
    step = moving(stage)
    step.pressed, step.seq, step.ident, step.before, step.after = "archive", 3, "i1", ("i0", "i1", "i2", "i3"), after
    said = browser_move._says(step, "lists.example", Outcome("failed", why="unproved"))
    assert ("that its mail left it" + clause + "; it may or may not have moved. Do not ask again") in said


def test_the_hosts_the_page_was_refused_follow_a_still_or_unproved_line_with_the_command_and_not_an_other_or_none(stage):
    step = moving(stage)
    step.pressed, step.seq, step.ident, step.before, step.after, step.why = "archive", 3, "i1", ("i1", "i2"), ("i1", "i2"), "still"
    out = Outcome("failed", why="still", refused=tuple(f"h{i}.example" for i in range(9)) + ("-x.example",))
    said = browser_move._says(step, "lists.example", out)
    assert said.endswith(" Tell the person to run: localharness browser moves sign-in") and "h7.example" in said and "h8.example" not in said and "-x" not in said
    assert "refused" not in (bare := browser_move._says(step, "lists.example", Outcome("failed", why="still")))
    assert bare.endswith(" Tell the person to run: localharness browser moves sign-in")
    step.why = "unproved"
    assert browser_move._says(step, "lists.example", Outcome("failed", why="unproved")).endswith("localharness browser moves sign-in")
    assert "The page was refused these hosts" in browser_move._says(step, "lists.example", out)
    step.why = "other"
    assert "refused" not in browser_move._says(step, "lists.example", out)


async def test_a_visit_that_ends_after_the_key_with_the_page_unread_says_it_could_not_read_it(stage):
    stage.after_key = lambda s: (_ for _ in ()).throw(FakeError("closed"))
    step, got = await run(stage)
    assert got == "unproved" and step.after == ()
    assert "the list could not be read again after the key" in browser_move._says(step, "lists.example", Outcome("failed", why="unproved"))


async def test_the_line_for_a_move_that_worked_says_the_person_can_put_it_back_only_when_the_entry_has_a_view_for_its_place(stage):
    full = SITE._replace(move=MOVE.model_copy(update={"archive_view": "#everything"}))
    for site, clause in ((full, ", so the person can put it back"), (SITE, "")):
        step = moving(stage)
        step.site = site
        stage.rows, stage.ticked, stage.log, stage.server, stage.loaded = list(ROWS), False, [], list(IDS), False
        await run(stage, step)
        assert step.finish(Outcome("ok")).output == (
            f"A fresh look at the list shows the mail [1234] gone after the key for archive, and no other mail missing. It is recorded as move {step.seq}{clause}; "
            "give that number in your reply.")
        (stage.folder / "moves.jsonl").unlink()


# --- a list whose address carries the fragment the site shows for it --------------------------------------

FRAG = entry({"lists.example": SiteEntry(lists=["/box/u/0/#box"], older=Control(role="button", name="Show earlier items"),
                                         move=MOVE.model_copy(update={"archive_view": "#everything"}))}, "lists.example")


def test_a_view_is_built_from_the_plain_address_of_a_list_whose_entry_names_a_fragment_and_not_from_any_other():
    assert browser_move.view_url(FRAG, line()) == LIST + "#everything"
    assert browser_move.view_url(FRAG, line(list="https://lists.example/box/u/0/#box")) is None
    assert browser_move.view_url(FRAG, line(list="https://lists.example/box/u/9/")) is None


async def test_a_put_back_on_a_view_of_a_list_whose_entry_names_a_fragment_finds_its_row(stage):
    view(stage)
    stage.menu, stage.entries, stage.active = True, ["Home"], "Home"
    stage.after_enter = lambda s: setattr(s, "row_text", "Sender A\nSubject A\nHome")
    stage.landing = LIST + "#box"
    step = putting(stage, site=FRAG)
    assert await step(API, stage.page, lambda: True) == "done" and step.changed and stage.keys == ["m", "Enter"]
    stage.page.url = "https://lists.example/box/u/0/#inbox"
    assert await putting(stage, site=FRAG)(API, stage.page, lambda: True) == "view"


async def test_a_move_on_a_list_that_carries_its_fragment_runs_and_one_that_does_not_stops_with_the_address_cause(stage):
    stage.page.url = stage.landing = LIST + "#box"
    step = moving(stage)
    step.site = FRAG
    assert (await run(stage, step))[1] == "done"
    stage.page.url = LIST
    stage.rows, stage.ticked, stage.log = list(ROWS), False, []
    step = moving(stage)
    step.site = FRAG
    assert (await run(stage, step))[1] == "shut" and step.stopped == "address" and "click" not in stage.log


async def test_a_replay_that_ends_unlisted_is_stamped_with_the_address_cause_and_ticks_nothing(stage):
    step, got = await run(stage, moving(stage, Replay("unlisted")))
    assert (got, step.stopped) == ("unlisted", "address") and "click" not in stage.log and stage.keys == []


async def test_a_move_on_page_one_waits_for_the_listed_address_as_a_later_page_does(stage):
    stage.page.url = LIST
    step = moving(stage)
    step.site = FRAG

    async def late(ms):
        stage.clock += ms / 1000
        if stage.clock >= 1.0:
            stage.page.url = LIST + "#box"

    stage.page.wait_for_timeout = late
    assert (await run(stage, step))[1] == "done"


async def test_a_move_on_page_one_whose_address_never_gets_its_fragment_stops_at_the_address_after_the_wait(stage):
    stage.page.url = LIST
    step = moving(stage)
    step.site = FRAG
    assert (await run(stage, step))[1] == "shut" and step.stopped == "address" and stage.clock >= browser_move.STATE_S and "click" not in stage.log


async def test_a_view_that_changes_after_the_address_check_and_before_the_key_stops_the_move_with_no_key(stage):
    stage.page.url = LIST + "#box"
    real = stage.click

    async def click(timeout):
        await real(timeout)
        stage.page.url = LIST + "#other"

    stage.box.click = click
    step = moving(stage)
    step.site = FRAG
    got = (await run(stage, step))[1]
    assert (got, step.stopped, step.pressed) == ("shut", "address", "") and stage.keys == [] and not (stage.folder / "moves.jsonl").exists()


@pytest.mark.parametrize("place", ["archive", "Taxes"])
async def test_a_view_that_changes_between_the_last_look_and_the_line_writes_no_line_and_presses_no_key(stage, place):
    stage.page.url = LIST + "#box"
    stage.menu = True
    real = stage.state
    seen = []

    async def state(page):
        got = await real(page)
        seen.append(1)
        if stage.ticked and len(seen) >= 4:
            stage.page.url = LIST + "#other"
        return got

    browser_move.page_state = state
    step = moving(stage, place=place)
    step.site = FRAG
    try:
        got = (await run(stage, step))[1]
    finally:
        browser_move.page_state = real
    assert got == "shut" and step.stopped in ("address", "entry") and "Enter" not in stage.keys and "y" not in stage.keys and not (stage.folder / "moves.jsonl").exists()


async def test_a_put_back_whose_view_changes_after_the_check_presses_no_enter(stage):
    view(stage)
    stage.menu, stage.entries, stage.active = True, ["Home"], "Home"
    stage.after_text = lambda s: setattr(s.page, "url", LIST + "#inbox")
    step = putting(stage)
    assert await step(API, stage.page, lambda: True) == "shut" and "Enter" not in stage.keys and not step.pressed


# --- the check of the menu key ---------------------------------------------------------------------------

def checking(stage) -> browser_move.Checking:
    stage.row_text = stage.tick_text = ROWS[1]
    stage.menu = True
    return browser_move.Checking(SITE)


async def check(stage, step=None, clean=lambda: True):
    step = step or checking(stage)
    return step, await step(API, stage.page, clean)


async def test_a_check_ticks_the_first_mail_below_the_first_row_presses_the_menu_key_and_closes_the_menu_and_nothing_else(stage):
    step, got = await check(stage)
    assert (got, step.seen, step.stopped) == ("done", "", "") and step.ident == ID
    assert stage.keys == ["m", "Escape"] and stage.typed == [] and stage.log.count("click") == 1 and not (stage.folder / "moves.jsonl").exists()
    assert step.moves is False and step.pressed == "" and stage.opened is False


@pytest.mark.parametrize("field, menu, seen", [(False, True, "field"), (True, False, "menu")])
async def test_a_check_whose_menu_shows_without_a_field_is_field_and_one_with_no_menu_is_menu_and_both_close_the_menu(stage, field, menu, seen):
    step = checking(stage)
    stage.field, stage.menu = field, menu
    got = (await check(stage, step))[1]
    assert (got, step.seen) == (seen, seen) and stage.keys == ["m", "Escape"] and stage.typed == []


@pytest.mark.parametrize("rows, opens", [([ROWS[0]], True), (list(ROWS), False)])
async def test_a_list_with_no_second_row_that_is_a_mail_is_no_mail_after_the_wait_and_nothing_is_ticked_or_pressed(stage, rows, opens):
    step = checking(stage)
    stage.rows, stage.opens = list(rows), opens
    got = (await check(stage, step))[1]
    assert got == "nomail" and stage.keys == [] and "click" not in stage.log and stage.clock >= browser_move.STATE_S


async def test_a_second_row_that_appears_within_the_wait_is_chosen(stage):
    stage.rows = [ROWS[0]]

    async def late(ms):
        stage.clock += ms / 1000
        if stage.clock >= 1.0:
            stage.rows = list(ROWS)

    stage.page.wait_for_timeout = late
    assert (await check(stage))[1] == "done"


@pytest.mark.parametrize("what, change, cause", [
    ("a page that is no list", lambda s: setattr(s.page, "url", LIST + "x"), "address"), ("a field with focus", lambda s: setattr(s, "typing", True), "state"),
    ("no tick box", lambda s: setattr(s, "word", "none"), "box"), ("no id", lambda s: setattr(s, "ident", "none"), "id")])
async def test_a_check_that_cannot_tick_stops_with_the_cause_and_presses_no_key(stage, what, change, cause):
    step = checking(stage)
    change(stage)
    got = (await check(stage, step))[1]
    assert (got, step.stopped) == ("shut", cause) and stage.keys == []


async def test_a_visit_that_fails_after_the_key_still_closes_the_menu_and_says_the_key_was_pressed(stage, monkeypatch):
    step = checking(stage)
    calls = []

    async def broken(page):
        calls.append(1)
        if len(calls) > 1:
            raise FakeError("closed")
        return MenuState(True, ("x",), None)

    monkeypatch.setattr(browser_move, "page_menu", broken)
    got = (await check(stage, step))[1]
    assert got == "closed" and stage.keys == ["m", "Escape"]


async def test_a_visit_that_fails_before_the_key_is_not_told_as_closed_after_it(stage, monkeypatch):
    step = checking(stage)

    async def broken(page):
        raise FakeError("closed")

    monkeypatch.setattr(browser_move, "page_menu", broken)
    got = (await check(stage, step))[1]
    assert got == "shut" and "m" not in stage.keys


@pytest.mark.parametrize("after, seen", [(("Inbox", "Taxes"), "menu"), (("Inbox", "Taxes", "Bills"), "field")])
async def test_a_menu_that_was_there_before_the_key_is_a_menu_that_opened_only_when_its_entries_changed(stage, monkeypatch, after, seen):
    step, pressed = checking(stage), []

    async def menu(page):
        return MenuState(False, after if pressed else ("Inbox", "Taxes"), None)

    async def key(page, name):
        pressed.append(name)

    monkeypatch.setattr(browser_move, "page_menu", menu)
    monkeypatch.setattr(browser_move, "_key", key)
    assert (await check(stage, step))[1] == seen and pressed == ["m", "Escape"]


def test_open_presses_the_menu_key_and_checking_open_and_ticked_name_no_key_but_that_one():
    import inspect

    for part in (browser_move.Checking, browser_move._open, browser_move._ticked):
        source = inspect.getsource(part)
        assert not any(word in source for word in ("CHOOSE", "archive_key", "insert_text", "open_move", "close_move"))
