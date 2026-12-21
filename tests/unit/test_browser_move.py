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
from localharness.tools.builtin import browser_move
from localharness.tools.builtin.browser_move import CAUSES, SETTLE_S, TAIL_S, Moving, held, verdict
from localharness.tools.builtin.browser_pages import entry
from localharness.tools.builtin.browser_plugin import Control, Move, SiteEntry
from localharness.tools.builtin.browser_rows import Row, State, row_key
from localharness.tools.builtin.browser_signin import Outcome
from tests.unit.test_browser_signin import FakeError

LIST = "https://lists.example/box/u/0/"
MOVE = Move(archive_key="y", menu_key="m", id_attr="data-thread", back_entry="Home", not_places=["Dump", "Scrap"])
SITE = entry({"lists.example": SiteEntry(lists=["/box/u/0/"], older=Control(role="button", name="Show earlier items"), move=MOVE)}, "lists.example")
ROWS = ["Sender A\nSubject A", "Sender B\nSubject B", "Sender C\nSubject C"]
KEY, ID, API = row_key(ROWS[0]), "18c2f0a1b3c4d5e6", SimpleNamespace(Error=FakeError)


class Stage:
    """A list page of three rows whose first can be ticked, a key that archives it, and a clock that moves only when the step waits."""

    def __init__(self, monkeypatch, folder: Path) -> None:
        self.log, self.clock, self.folder, self.handlers = [], 0.0, folder, {}
        self.rows, self.opens, self.ticks, self.extra, self.typing, self.dialog = list(ROWS), True, True, 0, False, False
        self.ticked, self.same, self.word, self.ident, self.states = False, True, None, ID, []
        self.works, self.after_key = True, None
        self.page = SimpleNamespace(url=LIST, wait_for_timeout=self.wait, on=self.on, keyboard=SimpleNamespace(press=self.press))
        self.box = SimpleNamespace(scroll_into_view_if_needed=self.scroll, evaluate=self.compare, click=self.click)
        for name, fn in (("page_state", self.state), ("page_rows", self.read), ("page_box", self.find), ("ident_of", self.id), ("box_text", self.text),
                         ("rest_pointer", self.rest), ("_now", lambda: self.clock)):
            monkeypatch.setattr(browser_move, name, fn)
        real = bg.open_move
        monkeypatch.setattr(bg, "open_move", lambda f, line: (self.log.append("record"), real(f, line))[1])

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
        return State((ROWS[0],) if self.ticked else (), int(self.ticked) + self.extra, self.typing, self.dialog)

    async def read(self, page):
        return tuple(Row(t, self.opens) for t in self.rows)

    async def find(self, page, index, text):
        return self.word or self.box

    async def id(self, box, attr):
        self.log.append(("id", attr))
        return self.ident if type(self.ident) is str else self.ident.pop(0)

    async def text(self, box):
        return ROWS[0]

    async def press(self, key):
        self.log.append(("key", key))
        self.at_key = bg.read_moves(self.folder)
        if self.works and key == "y":
            self.rows.remove(ROWS[0])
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
    return Moving(KEY, place, SITE, 1, stage.folder, "mail-reader", LIST, frozenset({"lists.example"}), 1234, turn)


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


@pytest.mark.parametrize("what, change", [
    ("a second box ticked between the looks", lambda s: setattr(s, "states", [State((), 0, False, False), State((), 1, False, False)])),
    ("a handle with another id", lambda s: setattr(s, "ident", [ID, "28c2f0a1b3c4d5e6"])),
])
async def test_nothing_is_clicked_when_the_vet_of_the_handle_that_would_be_clicked_fails(stage, what, change):
    change(stage)
    step, got = await run(stage)
    assert got == "moved" and "click" not in stage.log and stage.keys == [] and not step.clicked


async def test_a_page_that_stops_being_clean_after_the_tick_or_before_the_key_presses_nothing(stage):
    flags = iter([True, True, False])
    step, got = await run(stage, clean=lambda: next(flags, False))
    assert got == "shut" and step.stopped == "address" and stage.keys == [] and not (stage.folder / "moves.jsonl").exists()


async def test_a_row_that_stops_being_the_only_one_ticked_before_the_key_presses_nothing(stage, monkeypatch):
    calls = iter(range(100))
    real = stage.state

    async def late(page):
        got = await real(page)
        return got._replace(all=2) if stage.ticked and next(calls) >= 2 else got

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
])
async def test_each_ending_after_the_key_is_told_by_the_rows_and_closes_the_line_with_its_result(stage, effect, after_key, want):
    if after_key == "stay":
        stage.works = False
    if after_key == "other":
        stage.works = False
        stage.after_key = lambda s: s.rows.remove(ROWS[1])
    if after_key == "empty":
        stage.after_key = lambda s: s.rows.clear()
    step, got = await run(stage)
    assert got == want and step.pressed == "archive" and step.before == ROWS_KEYS and step.after == [row_key(r) for r in stage.rows]
    step.settle(Outcome("ok") if got == "done" else Outcome("failed", why=got))
    assert bg.read_moves(stage.folder)[0]["result"] == {"done": "proved", "other": "other"}.get(got, "unproved") and step.why == got


ROWS_KEYS = [row_key(r) for r in ROWS]


async def test_the_step_waits_at_least_the_settle_time_after_the_key_before_it_reads_the_rows_again(stage):
    await run(stage)
    assert stage.clock >= SETTLE_S


@pytest.mark.parametrize("what, make, want", [
    ("a failed fetch to an unlisted host", lambda: (request(host="other.example"), "fail"), "done"),
    ("a failed GET", lambda: (request("GET"), "fail"), "done"),
    ("a failed POST to a listed host", lambda: (request(), "fail"), "unproved"),
    ("a 500 to a listed host", lambda: (request(), 500), "unproved"),
    ("a 204 to a listed host", lambda: (request(), 204), "done"),
    ("a request still unfinished", lambda: (request(), "open"), "unproved"),
    ("an image", lambda: (request(kind="image"), "fail"), "done"),
])
async def test_a_proved_move_is_unproved_when_a_counted_write_request_fails_and_not_otherwise(stage, what, make, want):
    def after(s):
        req, how = make()
        s.handlers["request"](req)
        if how == "fail":
            s.handlers["requestfailed"](req)
        elif how != "open":
            s.handlers["response"](SimpleNamespace(request=req, status=how))
            s.handlers["requestfinished"](req)

    stage.after_key = after
    assert (await run(stage))[1] == want


async def test_a_visit_that_fails_after_the_key_is_unproved_and_before_it_is_stopped_on_the_tick_or_the_state(stage):
    stage.after_key = lambda s: (_ for _ in ()).throw(FakeError("closed"))
    step, got = await run(stage)
    assert (got, step.pressed) == ("unproved", "archive")

    async def broken(page, index, text):
        raise FakeError("detached")

    stage.after_key = None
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
    monkeypatch.setattr(bg, "edit_move", lambda *a, **k: (_ for _ in ()).throw(OSError("gone")))
    step.settle(Outcome("failed"))
    assert step.why == "unproved" and bg.read_moves(stage.folder)[0]["result"] == "pending"


# --- the proof ---------------------------------------------------------------------------------------

def v(before, after, key="K", failed=False, clean=True):
    return verdict(before.split(), after.split(), key, failed, clean)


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
])
def test_the_order_of_the_rows_before_and_after_the_key_gives_the_ending(before, after, want):
    assert v(before, after) == want


def test_a_failed_write_or_a_page_that_is_not_clean_makes_a_row_that_left_unproved():
    assert v("a K c", "a c", failed=True) == "unproved" and v("a K c", "a c", clean=False) == "unproved"


def test_held_needs_the_first_row_in_the_list_and_never_holds_an_empty_one():
    assert not held([], ["a"]) and not held(["z"], ["a"]) and held(["a", "b"], ["x", "a", "b"]) and not held(["a", "b", "c"], ["x", "a"])
    assert held(["a", "b", "c"], ["x", "a", "b"])


# --- the cause words ---------------------------------------------------------------------------------

def test_there_are_eight_causes_with_a_phrase_and_one_thing_to_check_each():
    assert set(CAUSES) == {"address", "state", "box", "id", "menu", "entry", "record", "view"}
    assert all(len(v) == 2 and all(isinstance(x, str) and x for x in v) for v in CAUSES.values())


# --- the grant's places and the record -----------------------------------------------------------------

def line(**fields):
    return {"agent": "mail-reader", "place": "archive", "key": "y", "word": "", "id": ID, "list": LIST, "page": 1, **fields}


def test_a_place_is_archive_and_a_grant_with_any_other_place_reads_as_having_none(tmp_path):
    assert bg.place_ok("archive") == "archive"
    for bad in ("Archive", "", "Taxes", "a" * 41):
        with pytest.raises(ValueError):
            bg.place_ok(bad)
    assert bg._places(["archive", "archive"]) == ("archive",) and bg._places(["archive", "Taxes"]) == () and bg._places("archive") == () and bg._places(None) == ()


def test_a_place_the_entry_keeps_for_itself_is_refused_without_case():
    assert bg.place_refused("archive", SITE) == "archive" and bg.place_refused("archive", None) == "archive"
    keeps = SITE._replace(move=MOVE.model_copy(update={"not_places": ["ARCHIVE"]}))
    with pytest.raises(ValueError, match="archive is a place the harness never moves to; choose another name."):
        bg.place_refused("archive", keeps)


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
    bg.edit_move(tmp_path, 2, result="proved")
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
        bg.edit_move(tmp_path, i + 1, result=["proved", "unproved", "other", "pending"][i % 4])
    assert len(bg.moved_since(tmp_path)) == counted


def test_a_move_older_than_a_day_does_not_count_and_one_younger_does(tmp_path):
    for hours in (25, 23):
        seq = bg.open_move(tmp_path, line())
        bg.edit_move(tmp_path, seq, at=(datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    assert len(bg.moved_since(tmp_path)) == 1 and bg.moved_since(tmp_path / "none") == []


@pytest.mark.parametrize("change", [{"id": "BAD"}, {"place": "Taxes"}, {"agent": "Bad Agent"}, {"key": "Y"}, {"list": "http://x/"}, {"list": "https://x.example/" + "a" * 300}, {"page": "1"}])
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
        bg.edit_move(tmp_path, 1, result="proved")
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
