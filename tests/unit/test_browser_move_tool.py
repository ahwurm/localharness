"""move_email: what it declares, each refusal in its order, each ending's line, and what a call counts and gives back."""
from __future__ import annotations

import pytest

from localharness.agent.gate_types import ToolMeta, Verdict
from localharness.agent.verdict import evaluate
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_expand import Numbers
from localharness.tools.builtin.browser_move import ROW_SHUT, MoveEmailTool, Moving
from localharness.tools.builtin.browser_pages import (
    DAY_FULL, HALTED, MOVE_MANY, NO_CLICKS, NO_MOVE, NO_MOVE_HERE, NO_NUMBER, NO_PLACE, RECORD_LOST, SPENT, TURN_LINES)
from localharness.tools.builtin.browser_plugin import Move, SiteEntry
from localharness.tools.builtin.browser_rows import row_key
from localharness.core.filelock import LockHeld
from localharness.tools.base import ToolResult
from localharness.tools.builtin.browser_signin import IN_USE, LAPSED, AccountReadTool, Outcome, Reads
from localharness.tools.registry import _build_validator_model
from tests.unit.test_browser_expand import AGENT, LIST, MODES, OLDER, SETTINGS, book, desk, make_ctx, named, next_page  # noqa: F401
from tests.unit.test_browser_signin import cfg, world  # noqa: F401
from tests.unit.test_browser_move import ID

MOVE = Move(archive_key="y", menu_key="m", id_attr="data-thread", back_entry="Home", not_places=["Dump"])
MAIL = {"calendar.example": SiteEntry(lists=["/calendar/a/0/day"], older=OLDER, move=MOVE)}


@pytest.fixture
def mail(book):  # noqa: F811
    book.numbers = Numbers(MAIL)
    book.set(places=("archive",))
    book.read, book.move = book.make(AccountReadTool, book.numbers), book.make(MoveEmailTool, book.numbers)
    return book


def number(d, name: str, page: int = 1) -> int:
    key = row_key(named(name)[0].text)
    return next(n for n, (_, p, k) in d.numbers.row.items() if k == key and p == page)


def pressing(why: str = "", before=3, after=2, place="archive"):
    """A visit that ticks, presses the key, and ends as `why` says: empty is done."""
    async def visit(step: Moving):
        step.click_asked()
        step.pressed = place
        step.seq = bg.open_move(step.folder, {"agent": step.agent, "place": place, "key": "y", "word": "", "id": ID, "list": step.url, "page": step.page})
        step.ident, step.before = "i1", tuple(f"i{i}" for i in range(before))
        step.after = tuple(i for i in step.before if i != "i1")[:after]
        return Outcome("ok") if not why else Outcome("failed", why=why)

    return visit


async def ask(d, name="a", to="archive", page=1):
    return await d.move.run(n=number(d, name, page), to=to)


# --- what it declares -------------------------------------------------------------------------------

def test_move_email_declares_a_writing_untrusted_web_tool_that_takes_a_number_and_one_of_the_places(mail):
    mail.set(places=("archive",))
    info = mail.move.info()
    assert (info.name, info.group, info.ingest, info.host, info.result_origin, info.gate_family, info.destructive) == (
        "move_email", "web", "untrusted", "safe", "untrusted", "allow", True)
    assert tuple(info.parameters["properties"]) == ("n", "to") and info.parameters["required"] == ["n", "to"]
    assert info.parameters["properties"]["to"]["enum"] == ["archive"] and info.parameters["properties"]["n"]["type"] == "integer"
    assert mail.move.timeout_s == 150
    assert info.description.startswith("Move one conversation of a list you read with account_read in this run to one of the places the person "
                                       "allowed: archive (slow). Give the number shown as [n] in front of its row and the place. The harness "
                                       "ticks that one row and presses the site's own key; it creates nothing. A move it cannot prove is not "
                                       "repeated. You can call it 10 times in a run. When you have finished, list in your reply every mail "
                                       "you moved, each with its move number, and every one you could not move, so the person can have one put back.")
    check = _build_validator_model("move_email", info.parameters)
    for bad in ({"n": "x", "to": "archive"}, {"n": 1}, {"to": "archive"}):
        with pytest.raises(Exception):
            check(**bad)


@pytest.mark.parametrize("mode", MODES)
def test_the_gate_refuses_move_email_in_read_only_mode_and_asks_in_none(tmp_path, mail, mode):
    meta = mail.move.info()
    asked = evaluate("move_email", {"n": 1234, "to": "archive"}, ToolMeta(destructive=meta.destructive, group=meta.group, gate_family=meta.gate_family),
                     make_ctx(tmp_path, mode=mode), SETTINGS)
    assert asked.verdict is (Verdict.DENY if mode == "read-only" else Verdict.ALLOW)


async def test_a_reader_with_places_and_no_expand_has_its_list_numbered_and_no_next_page(mail):
    mail.set(expand=False)
    info = mail.read.info()
    assert "next_page" not in info.parameters["properties"] and info.description.endswith(" A row you can move with move_email begins with its number, as [n].")
    assert (await mail.show("a", "b")) == {} and bg.read_grant(mail.folder, AGENT).numbered
    mail.set(expand=True)
    assert mail.read.info().description.endswith(" A row you can open with expand_email, or move with move_email, begins with its number, as [n].")
    mail.set(expand=True, places=())
    assert mail.read.info().description.endswith(" A row you can open with expand_email begins with its number, as [n].")


# --- the refusals, in their order -------------------------------------------------------------------

async def test_a_grant_without_places_or_a_place_the_person_did_not_list_or_a_number_not_shown_is_refused_with_no_visit(mail):
    await mail.show("a", "b")
    calls, n, before = len(mail.calls), number(mail, "a"), mail.last()
    mail.set(places=())
    got = await mail.move.run(n=n, to="archive")
    assert got.error == NO_MOVE.format(name="google") and mail.sent[-1].outcome == "refused-url"
    mail.set(places=("archive",))
    got = await mail.move.run(n=n, to="Taxes")
    assert got.error == NO_PLACE.format(to="Taxes", places="archive") and mail.sent[-1].outcome == "refused-url"
    for bad in (True, 7.0, "7", None, 1234, n + 1):
        got = await mail.move.run(n=bad, to="archive")
        assert got.error == NO_NUMBER.format(n=str(bad)[:20]) and mail.sent[-1].outcome == "refused-url"
    assert len(mail.calls) == calls and mail.last() == before and mail.numbers._asked == 0


async def test_a_place_the_entry_keeps_for_itself_is_refused_each_call(mail):
    await mail.show("a")
    mail.numbers.sites = {"calendar.example": SiteEntry(lists=["/calendar/a/0/day"], older=OLDER, move=MOVE.model_copy(update={"not_places": ["ARCHIVE"]}))}
    got = await ask(mail)
    assert got.error == NO_PLACE.format(to="archive", places="archive") and mail.numbers._asked == 0


@pytest.mark.parametrize("sites", [{}, {"calendar.example": SiteEntry(lists=["/calendar/a/0/day"], older=OLDER)},
                                   {"calendar.example": SiteEntry(lists=["/calendar/a/0/week"], older=OLDER, move=MOVE)}])
async def test_a_host_with_no_entry_or_no_move_part_or_a_page_not_listed_has_one_line_and_counts_nothing(mail, sites):
    await mail.show("a")
    n = number(mail, "a")
    mail.numbers.sites = sites
    got = await mail.move.run(n=n, to="archive")
    assert got.error == NO_MOVE_HERE.format(host="calendar.example") and mail.numbers._asked == 0 and mail.sent[-1].outcome == "refused-url"


async def test_a_number_is_refused_after_a_key_was_pressed_for_it_and_after_a_key_not_proved_no_number_works(mail):
    await mail.show("a", "b")
    mail.visit = pressing("unproved")
    assert "Recorded as move 1" in (await ask(mail, "a")).error
    assert (await ask(mail, "a")).error == SPENT.format(n=number(mail, "a"))
    assert (await ask(mail, "b")).error == HALTED.format(m=number(mail, "a")) and len(mail.calls) == 2


async def test_after_a_proved_move_the_next_call_is_allowed(mail):
    await mail.show("a", "b")
    mail.visit = pressing()
    assert (await ask(mail, "a")).success
    assert (await ask(mail, "b")).success and len(mail.calls) == 3


async def test_a_day_of_fifty_moves_is_refused_with_no_browser_no_lock_and_no_count(mail):
    await mail.show("a")
    for _ in range(bg.MOVES_DAY):
        bg.open_move(mail.folder, {"agent": AGENT, "place": "archive", "key": "y", "word": "", "id": ID, "list": LIST, "page": 1})
    got = await ask(mail)
    assert got.error == DAY_FULL.format(day=50) and len(mail.calls) == 1 and mail.numbers._asked == 0


async def test_a_record_that_cannot_be_read_stops_the_call_before_anything_is_counted(mail):
    await mail.show("a")
    before = mail.last()
    (mail.folder / "moves.jsonl").mkdir()
    got = await ask(mail)
    assert got.error == RECORD_LOST and len(mail.calls) == 1 and mail.numbers._asked == 0 and mail.last() == before


async def test_the_ten_calls_are_counted_at_the_visit_and_not_given_back_for_a_held_lock_and_the_eleventh_is_refused(mail):
    await mail.show("a")
    with bg.lock(mail.folder):
        for _ in range(10):
            assert (await ask(mail)).error == IN_USE.format(name="google")
    got = await ask(mail)
    assert got.error == MOVE_MANY.format(calls=10) and mail.numbers._asked == 10 and len(mail.calls) == 1


async def test_a_call_refused_by_the_clicks_is_not_counted_toward_the_ten(mail):
    await mail.show("a")
    n = number(mail, "a")
    mail.visit = lambda step: pytest.fail("a visit")
    mail.numbers.page = {}
    mail.numbers.row[n] = (LIST, 3, mail.numbers.row[n][2])
    mail.numbers.clicks = 49
    got = await mail.move.run(n=n, to="archive")
    assert got.error == NO_CLICKS.format(n=50) and mail.numbers._asked == 0 and mail.numbers.clicks == 49


# --- the endings -------------------------------------------------------------------------------------

@pytest.mark.parametrize("why, text", [
    ("", "gone after the key for archive"),
    ("still", "still shows its mail: the site did not keep the move"),
    ("other", "is missing a different one"),
    ("unproved", "could not prove with a fresh look"),
])
async def test_each_ending_after_the_key_names_the_move_number_and_spends_the_number(mail, why, text):
    await mail.show("a")
    mail.visit = pressing(why)
    got = await ask(mail)
    assert text in (got.output if got.success else got.error) and "move 1" in (got.output if got.success else got.error) and "{" not in (got.output or got.error)
    assert number(mail, "a") in mail.numbers._spent and [m["result"] for m in bg.read_moves(mail.folder)] == [
        {"": "proved", "other": "other", "still": "still"}.get(why, "unproved")]
    assert mail.last()["attempt"]["pressed"] == "archive" and mail.sent[-1].pressed == "archive" and mail.sent[-1].clicked


async def test_the_unproved_line_says_the_list_changed_in_other_ways_only_when_more_than_the_asked_row_is_missing(mail):
    await mail.show("a", "b")
    mail.visit = pressing("unproved", before=4, after=2)
    assert ", and the list changed in other ways" in (await ask(mail, "a")).error
    mail.numbers._halt = None
    mail.visit = pressing("unproved", before=3, after=2)
    assert "left it; it may or may not have moved" in (await ask(mail, "b")).error


async def test_a_visit_that_ends_after_the_key_is_told_as_unproved_never_as_a_slow_turn(mail):
    await mail.show("a")
    mail.visit = pressing("slow")
    got = await ask(mail)
    assert "could not prove with a fresh look" in got.error and "Nothing was moved" not in got.error


@pytest.mark.parametrize("why, line", [
    ("moved", "That row was not found on the page. Nothing was moved."),
    ("limit", DAY_FULL.format(day=50)),
] + [(w, "Nothing was moved. " + TURN_LINES[w].format(name="Show earlier items", host="calendar.example")) for w in sorted(TURN_LINES)])
async def test_a_stop_before_the_key_with_no_cause_is_told_by_its_class_and_leaves_the_last_result_alone(mail, why, line):
    await mail.show("a")
    before = mail.last()

    async def visit(step):
        step.click_asked()
        return Outcome("failed", why=why)

    mail.visit = visit
    got = await ask(mail)
    assert got.error.startswith(line) and "{" not in got.error and mail.last() == before and not (mail.folder / "moves.jsonl").exists()
    assert mail.sent[-1].pressed == "" and mail.numbers._spent == set() and mail.numbers._halt is None


async def test_a_cause_word_goes_to_the_event_and_the_stamp_and_not_to_the_model(mail):
    await mail.show("a")

    async def visit(step):
        step.click_asked()
        step.stopped = "id"
        return Outcome("failed", why="shut")

    mail.visit = visit
    got = await ask(mail)
    assert got.error == ROW_SHUT.format(menu="") and mail.sent[-1].stopped == "id"
    assert mail.last()["attempt"]["stopped"] == "id" and mail.last()["attempt"]["place"] == "archive"


async def test_a_record_that_could_not_be_written_says_so_and_a_lapsed_sign_in_is_told_by_account_reads_line(mail):
    await mail.show("a", "b")

    async def visit(step):
        step.stopped = "record"
        return Outcome("failed", why="shut")

    mail.visit = visit
    assert (await ask(mail, "a")).error == RECORD_LOST

    async def lapsed(step):
        return Outcome("lapsed")

    mail.visit = lapsed
    assert (await ask(mail, "b")).error == LAPSED.format(name="google")


# --- a row of a later page ----------------------------------------------------------------------------

async def test_a_row_of_page_three_replays_two_clicks_first_and_returns_them_when_none_was_made(mail):
    await mail.show("a", "b")
    await next_page(mail, "c", "d")
    await next_page(mail, "e", "f")
    spent = mail.numbers.clicks
    n = number(mail, "e", 3)

    async def nothing(step):
        return Outcome("failed", why="not-one")

    mail.visit = nothing
    got = await mail.move.run(n=n, to="archive")
    step = mail.calls[-1][1]
    assert step.turn.count == 2 and got.error.startswith("Nothing was moved. ") and mail.numbers.clicks == spent

    async def clicked_then_slow(step):
        step.turn.clicked = True
        return Outcome("failed", why="slow")

    mail.visit = clicked_then_slow
    got = await mail.move.run(n=number(mail, "f", 3), to="archive")
    assert got.error.startswith("Nothing was moved. ") and mail.numbers.clicks == spent + 4


async def test_a_row_of_page_three_that_is_ticked_and_pressed_is_recorded_with_its_page_and_its_clicks_kept(mail):
    await mail.show("a", "b")
    await next_page(mail, "c", "d")
    await next_page(mail, "e", "f")
    spent = mail.numbers.clicks

    async def visit(step):
        step.turn.clicked = True
        return await pressing()(step)

    mail.visit = visit
    got = await mail.move.run(n=number(mail, "e", 3), to="archive")
    assert got.success and bg.read_moves(mail.folder)[0]["page"] == 3 and mail.numbers.clicks == spent + 4


# --- the call path that a step with its own ending, finish and settle goes through -----------------------

class Spy(Reads):
    clicked = True

    def __init__(self, folder) -> None:
        self.folder, self.settled, self.finished, self.free = folder, [], 0, []

    def settle(self, out) -> None:
        self.settled.append(out.kind)
        try:
            bg.lock(self.folder)
            self.free.append(True)
        except LockHeld:
            self.free.append(False)

    def finish(self, out) -> ToolResult:
        self.finished += 1
        return ToolResult(output="finished", success=True)


@pytest.mark.parametrize("out, finished", [(Outcome("ok"), 1), (Outcome("failed", why="shut"), 0), (Outcome("lapsed"), 0), (Outcome("in-use"), 0)])
async def test_finish_is_called_for_an_ok_visit_and_settle_once_under_the_lock_on_every_path_that_records(mail, out, finished):
    spy = Spy(mail.folder)

    async def visit(step):
        return out

    mail.visit = visit
    got = await mail.move._through(bg.read_grant(mail.folder, AGENT), LIST, 0, 20000, 1e9, str, step=spy)
    assert (spy.settled, spy.free, spy.finished, len(mail.sent)) == ([out.kind], [False], finished, 1) and got.success is (finished == 1)


async def test_settle_runs_once_under_the_lock_on_the_path_of_an_error_and_the_error_goes_on(mail):
    spy = Spy(mail.folder)

    async def visit(step):
        raise RuntimeError("the browser died")

    mail.visit = visit
    with pytest.raises(RuntimeError):
        await mail.move._through(bg.read_grant(mail.folder, AGENT), LIST, 0, 20000, 1e9, str, step=spy)
    assert (spy.settled, spy.free, len(mail.sent)) == (["failed"], [False], 1)


async def test_a_settle_that_raises_still_lets_the_visit_be_recorded(mail):
    spy = Spy(mail.folder)
    spy.settle = lambda out: (_ for _ in ()).throw(OSError("full"))

    async def visit(step):
        return Outcome("ok")

    mail.visit = visit
    got = await mail.move._through(bg.read_grant(mail.folder, AGENT), LIST, 0, 20000, 1e9, str, step=spy)
    assert got.success and len(mail.sent) == 1


async def test_a_label_move_tells_where_to_look_and_a_menu_that_showed_no_one_entry_says_so(mail):
    mail.set(places=("archive", "Taxes"))
    await mail.show("a", "b")
    mail.visit = pressing("unproved", place="Taxes")
    assert "look in Taxes, the archive and the bin and in the list" in (await ask(mail, "a", "Taxes")).error
    mail.numbers._halt = None

    async def visit(step):
        step.click_asked()
        step.stopped = "entry"
        return Outcome("failed", why="shut")

    mail.visit = visit
    assert (await ask(mail, "b", "Taxes")).error == ROW_SHUT.format(menu=", or the menu showed no one entry named Taxes")


async def test_a_place_the_entry_refuses_as_a_label_is_refused_each_call(mail):
    mail.set(places=("archive", "Dump"))
    await mail.show("a")
    assert (await ask(mail, "a", "Dump")).error == NO_PLACE.format(to="Dump", places="archive, Dump") and mail.numbers._asked == 0


async def test_a_stop_that_has_a_cause_stamps_it_for_doctor_and_a_timeout_after_the_key_with_the_page_unread_is_told_as_unproved(mail):
    await mail.show("a", "b")

    async def stopped(step):
        step.click_asked()
        step.stopped = "box"
        return Outcome("failed", why="shut")

    mail.visit = stopped
    await ask(mail, "a")
    assert mail.last()["attempt"] == {**mail.last()["attempt"], "outcome": "failed", "stopped": "box", "place": "archive"}

    async def late(step):
        step.click_asked()
        step.pressed, step.seq = "archive", bg.open_move(step.folder, {"agent": step.agent, "place": "archive", "key": "y", "word": "", "id": ID, "list": step.url, "page": 1})
        step.ident, step.before = "i1", ("i0", "i1", "i2")
        return Outcome("failed")

    mail.numbers._halt = None
    mail.visit = late
    got = await ask(mail, "b")
    assert "the list could not be read again after the key" in got.error and "changed in other ways" not in got.error and "Recorded as move 1" in got.error


async def test_a_number_on_a_list_whose_entry_names_a_fragment_is_asked_by_its_plain_address(mail):
    mail.numbers.sites = {"calendar.example": SiteEntry(lists=["/calendar/a/0/day#box"], older=OLDER, move=MOVE)}
    await mail.show("a", "b")
    mail.visit = pressing()
    got = await ask(mail, "a")
    assert got.success and mail.calls[-1][0] == LIST


# --- the owner's review ------------------------------------------------------------------------------

def set_review(d, value) -> None:
    import json
    path = d.folder / "grant.json"
    data = json.loads(path.read_text())
    data["readers"][0]["review"] = value
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("value, family", [(True, "review"), (False, "allow"), ("yes", "review"), (0, "review"), (None, "review")])
def test_info_declares_review_for_the_switch_and_for_a_field_that_is_not_a_plain_boolean(mail, value, family):
    set_review(mail, value)
    assert mail.move.info().gate_family == family


def test_info_declares_review_when_the_grant_cannot_be_read_and_allow_when_the_field_is_absent(mail):
    import json
    path = mail.folder / "grant.json"
    data = json.loads(path.read_text())
    del data["readers"][0]["review"]
    path.write_text(json.dumps(data))
    assert mail.move.info().gate_family == "allow"
    path.write_text("{")
    assert mail.move.info().gate_family == "review"


async def test_the_card_for_a_row_the_run_knows_is_the_exact_line_with_no_key(mail):
    mail.set(review=True)
    await mail.show("a")
    n = number(mail, "a")
    assert mail.move.review_card({"n": n, "to": "archive"}) == (
        f"{AGENT} asks to move mail [{n}] to archive. text from the mail: `a: subject a`")


async def test_the_card_cleans_the_mails_text_of_control_format_characters_and_backticks_and_cuts_each_line(mail):
    mail.set(review=True)
    await mail.show("a")
    n = number(mail, "a")
    mail.numbers.lines[n] = ("ev\u202eil`\x07`x" + "s" * 80, "``\u200b")
    got = mail.move.review_card({"n": n, "to": "archive"})
    assert got.split("`")[1] == "evilx" + "s" * 55 and got.count("`") == 2
    mail.numbers.lines[n] = ("only one",)
    assert "`only one`" in mail.move.review_card({"n": n, "to": "archive"})
    mail.numbers.lines[n] = ("`\u202e",)
    assert mail.move.review_card({"n": n, "to": "archive"}) is None


async def test_the_card_is_refused_for_a_number_or_a_place_the_run_does_not_know(mail):
    mail.set(review=True)
    await mail.show("a")
    n = number(mail, "a")
    for bad in ({"n": True, "to": "archive"}, {"n": str(n), "to": "archive"}, {"n": n + 1, "to": "archive"}, {"n": n, "to": "Taxes"},
                {"n": n, "to": 3}, {"n": n}, {"to": "archive"}, {"n": n, "to": "archive`"}):
        assert mail.move.review_card(bad) is None
    mail.numbers.live.discard(n)
    assert mail.move.review_card({"n": n, "to": "archive"}) is None


async def test_the_rows_first_two_lines_are_kept_in_memory_only(mail):
    await mail.show("a")
    n = number(mail, "a")
    assert mail.numbers.lines[n] == ("a", "subject a")
    assert "subject a" not in (mail.folder / "grant.json").read_text()


def test_the_hint_names_the_sign_in(mail):
    assert mail.move.review_hint() == ("Tell the person: run it where a channel can ask, or turn the review off for this tool "
                                       "(for a reader's moves: localharness browser move google --no-review).")


async def test_a_held_call_that_never_reaches_execute_counts_nothing_toward_the_ten(mail):
    mail.set(review=True)
    await mail.show("a")
    assert mail.move.review_card({"n": number(mail, "a"), "to": "Taxes"}) is None
    assert mail.numbers._asked == 0 and len(mail.calls) == 1


async def test_an_approved_call_the_moves_own_limits_refuse_is_told_with_the_approval_words(mail):
    mail.set(review=True)
    await mail.show("a")
    mail.numbers._asked = 10
    got = await ask(mail)
    assert got.error == "The owner approved moving [" + str(number(mail, "a")) + "], but it was not made: " + MOVE_MANY.format(calls=10)


async def test_a_call_with_no_review_is_told_by_the_moves_own_line(mail):
    await mail.show("a")
    mail.numbers._asked = 10
    assert (await ask(mail)).error == MOVE_MANY.format(calls=10)


# --- no card for a call the run will not make ---------------------------------------------------------

def _bad(mail, how):
    n = number(mail, "a")
    if how == "place":
        return {"n": n, "to": "Taxes"}
    if how == "number":
        return {"n": n + 1, "to": "archive"}
    if how == "spent":
        mail.numbers._spent.add(n)
    if how == "no move here":
        mail.numbers.sites = {"calendar.example": SiteEntry(lists=["/calendar/a/0/week"], older=OLDER, move=MOVE)}
    if how == "halted":
        mail.numbers._halt = n + 1
    if how == "day":
        for _ in range(bg.MOVES_DAY):
            bg.open_move(mail.folder, {"agent": AGENT, "place": "archive", "key": "y", "word": "", "id": ID, "list": LIST, "page": 1})
    if how == "calls":
        mail.numbers._asked = 10
    if how == "clicks":
        mail.numbers.row[n] = (LIST, 3, mail.numbers.row[n][2])
        mail.numbers.clicks = 49
    return {"n": n, "to": "archive"}


@pytest.mark.parametrize("how", ["place", "number", "spent", "no move here", "halted", "day", "calls", "clicks"])
async def test_a_call_the_run_will_not_make_gets_no_card_and_the_line_the_call_would_be_refused_with(mail, how):
    mail.set(review=True)
    await mail.show("a")
    params = _bad(mail, how)
    asked = mail.numbers.ask_move(params["n"], params["to"], ("archive",), bg.moved_since(mail.folder))
    seen = (mail.numbers.clicks, mail.numbers._asked)
    got = mail.numbers.refusal(params["n"], params["to"], ("archive",), bg.moved_since(mail.folder))
    assert got is not None and got == asked and (mail.numbers.clicks, mail.numbers._asked) == seen
    assert mail.move.review_card(params) is None and mail.move.review_unshown(params) == got.line


async def test_a_call_that_will_be_made_has_a_card_and_no_unshown_line_and_a_ground_the_tool_has_is_told(mail):
    mail.set(review=True)
    await mail.show("a")
    params = {"n": number(mail, "a"), "to": "archive"}
    assert mail.move.review_card(params) and mail.move.review_unshown(params) == ""
    mail.set(places=())
    assert mail.move.review_card(params) is None and mail.move.review_unshown(params) == NO_MOVE.format(name="google")
    mail.set(places=("archive",))
    (mail.folder / "moves.jsonl").mkdir()
    assert mail.move.review_card(params) is None and mail.move.review_unshown(params) == RECORD_LOST
    assert mail.move.review_unshown({}) in (NO_PLACE.format(to="None", places="archive"), RECORD_LOST)


async def test_a_refused_call_does_not_repeat_the_checks_and_records_a_refusal_once(mail):
    await mail.show("a")
    mail.set(places=())
    got = await mail.move.run(n=number(mail, "a"), to="archive")
    assert got.error == NO_MOVE.format(name="google") and [e.outcome for e in mail.sent].count("refused-url") == 1


async def test_a_call_made_reserves_two_clicks_for_each_page_behind_the_row(mail):
    await mail.show("a", "b")
    n = number(mail, "a")
    mail.numbers.row[n] = (LIST, 3, mail.numbers.row[n][2])
    assert mail.numbers.ask_move(n, "archive", ("archive",), []).page == 3 and mail.numbers.clicks == 4 and mail.numbers._asked == 1
