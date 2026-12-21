"""The commands that let a sign-in's reader move mails and list what it moved: who may run them, what they ask and print, and where the grant is shown."""
from __future__ import annotations

import dataclasses
import json
import shlex
from datetime import datetime, timedelta, timezone

import pytest

from localharness.agent.verdict import Verdict
from localharness.cli import browser_cmd
from localharness.tools.builtin import browser_grant as bg
from tests.unit.test_browser_readers import (  # noqa: F401  (desk and cfg are fixtures)
    MAIL, add, cfg, desk, mail, raw, run, two)
from tests.unit.test_browser_signin import make_grant, runner, saved
from tests.unit.test_gate_own_cli import MODES, make_ctx, shell, ws  # noqa: F401  (ws is a fixture)

ASK = "Let mail-reader move mails to these places?"
MOVE = 'archive_key: "y"\n        menu_key: "m"\n        id_attr: data-thread\n        back_entry: "Home"\n'
ENTRY = ("browser:\n  site_entries:\n    mail.example:\n      lists: [/mail/inbox/]\n      older: {role: button, name: Older}\n"
         f"      move:\n        {MOVE}")
NO_MOVE = ENTRY.split("      move:")[0]
LIST = "https://mail.example/mail/inbox/"
REFUSED = "Moving mails needs your config's entry for one of this sign-in's pages to hold a part for moving; "
WRITE = ' Write one: docs/plugins/browser.md, "Moving one mail".'


def question(cfg) -> list[str]:  # noqa: F811
    return [
        "mail-reader reads these pages through sign-in google: mail.example/mail",
        "It could then also move a conversation of a list it has read there: the harness ticks its row and presses the site's own key.",
        f"  it presses only this key, which your config's entry for mail.example ({cfg / 'config.yaml'}) names: y to archive",
        "  to these places only: archive",
        "  a move takes the whole conversation out of the list; a reply to an archived one may bring it back",
        "  the harness does not know what a key does on the site: if the entry names a key that deletes, that is the key it presses; "
        "text on a page can ask it to move mails, which can take a mail out of your list without you seeing it",
        "  which mails it moves is its choice; at most 10 times each time the agent is asked and at most 50 in any 24 hours through "
        "this sign-in, and you are not asked for each one",
        "  each move is kept, without text, with the key that was pressed: localharness browser moves google lists them",
        "  it needs the site's keyboard shortcuts on; answer no unless y is what the site does on your account today",
    ]


def places(folder, agent=MAIL) -> tuple[str, ...]:
    return bg.read_grant(folder, agent).places


# --- the grant ---------------------------------------------------------------------------------

def test_the_places_are_read_only_as_a_list_of_places_and_every_reader_is_written_with_them(cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    assert [g.places for g in bg.read_grants(folder)] == [(), ("archive",)]
    assert [r["places"] for r in json.loads((folder / "grant.json").read_text())["readers"]] == [[], ["archive"]]
    for value in ("archive", 1, None, {}, ["Taxes"], ["archive", "x" * 50], [["archive"]]):
        raw(folder, lambda d: d["readers"][1].update(places=value))
        assert places(folder) == ()
    raw(folder, lambda d: d["readers"][1].update(places=["archive", "archive"]))
    assert places(folder) == ("archive",)
    raw(folder, lambda d: d["readers"][1].pop("places"))
    assert bg.read_grants(folder) == (make_grant(), mail())


@pytest.mark.parametrize("numbered", [dict(), dict(expand=True), dict(places=("archive",)), dict(expand=True, places=("archive",))])
def test_a_reader_is_numbered_when_it_may_open_rows_or_move_mails(numbered):
    assert mail(**numbered).numbered is bool(numbered)


# --- the command -------------------------------------------------------------------------------

def test_a_yes_at_a_terminal_gives_one_reader_the_places_and_says_how_to_take_them_back(desk, cfg):  # noqa: F811
    folder = two(cfg)
    (cfg / "config.yaml").write_text(ENTRY)
    several = "Sign-in google has 2 readers: calendar-reader, mail-reader. Say which with --agent.\n"
    assert run(cfg, "move", "google", "--place", "archive").output == several and run(cfg, "move", "google", "--off").output == several
    assert run(cfg, "move", "gogle", "--place", "archive").output == "There is no sign-in named gogle.\n"
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive")
    assert got.exit_code == 0, got.output
    assert got.output.splitlines() == [*question(cfg), "Sign-in google now lets mail-reader move mails to archive, from the next time it is asked. "
                                       "To take it back: localharness browser move google --agent mail-reader --off"]
    assert desk.asked == [(ASK, False)] and [g.places for g in bg.read_grants(folder)] == [(), ("archive",)]
    audit = desk.audit.read_text()
    assert '"path":"browser.sign-ins.google.mail-reader"' in audit and '"places":["archive"]' in audit and '"places":[]' in audit
    assert desk.reads == desk.windows == []


def test_a_reader_that_is_alone_is_named_without_the_option_and_a_no_changes_nothing(desk, cfg):  # noqa: F811
    folder = saved(cfg)
    (cfg / "config.yaml").write_text(ENTRY.replace("mail.example", "calendar.example"))
    desk.says = False
    got = run(cfg, "move", "google", "--place", "archive")
    assert got.exit_code == 1 and got.output.splitlines()[-1] == "Nothing changed." and places(folder, "calendar-reader") == ()
    desk.says = True
    assert run(cfg, "move", "google", "--place", "archive").output.splitlines()[-1] == (
        "Sign-in google now lets calendar-reader move mails to archive, from the next time it is asked. To take it back: "
        "localharness browser move google --off")


def test_turning_it_on_needs_a_terminal_and_taking_it_back_needs_none_and_asks_nothing(desk, cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    (cfg / "config.yaml").write_text(ENTRY)
    desk.there = False
    got = run(cfg, "move", "google", "--agent", MAIL, "--off")
    assert (got.exit_code, got.output) == (0, "Sign-in google no longer lets mail-reader move mails.\n")
    assert desk.asked == [] and places(folder) == () and '"places":["archive"]' in desk.audit.read_text()
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive")
    assert (got.exit_code, got.output) == (1, "Letting an agent move mails through sign-in google needs you at a terminal, with no pipe on its input or output.\n")
    assert desk.asked == [] and places(folder) == ()


def test_a_second_run_in_either_direction_changes_nothing_and_exits_0(desk, cfg):  # noqa: F811
    folder = two(cfg)
    (cfg / "config.yaml").write_text(ENTRY)
    off = run(cfg, "move", "google", "--agent", MAIL, "--off")
    assert (off.exit_code, off.output) == (0, "Sign-in google already does not let mail-reader move mails.\n")
    assert not desk.audit.exists() and desk.asked == []
    run(cfg, "move", "google", "--agent", MAIL, "--place", "archive")
    written, audit = (folder / "grant.json").read_text(), desk.audit.read_text()
    desk.there = False
    on = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive", "--place", "archive")
    assert (on.exit_code, on.output) == (0, "Sign-in google already lets mail-reader move mails to archive.\n")
    assert (folder / "grant.json").read_text() == written and desk.audit.read_text() == audit and len(desk.asked) == 1


def test_the_command_alone_shows_the_places_and_place_with_off_is_refused(desk, cfg):  # noqa: F811
    two(cfg, places=("archive",))
    assert run(cfg, "move", "google", "--agent", MAIL).output == "Sign-in google lets mail-reader move mails to archive.\n"
    assert run(cfg, "move", "google", "--agent", "calendar-reader").output == "Sign-in google does not let calendar-reader move mails.\n"
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive", "--off")
    assert (got.exit_code, got.output) == (1, "Give --place or --off, not both.\n") and desk.asked == []


@pytest.mark.parametrize("config, line", [
    (None, f"{REFUSED}your config has no entry for mail.example.{WRITE}"),
    (ENTRY.replace("mail.example", "other.example"), f"{REFUSED}your config has no entry for mail.example.{WRITE}"),
    (NO_MOVE, f"{REFUSED}the entry for mail.example has none: add a move part.{WRITE}"),
    (ENTRY.replace("role: button", "role: link"), f"{REFUSED}your config's browser section is not valid, so run localharness doctor."),
])
def test_a_sign_in_none_of_whose_pages_has_an_entry_with_a_move_part_is_refused_before_the_question(desk, cfg, config, line):  # noqa: F811
    folder = two(cfg)
    if config:
        (cfg / "config.yaml").write_text(config)
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive")
    assert (got.exit_code, got.output) == (1, line + "\n") and desk.asked == [] and places(folder) == ()


def test_a_place_that_is_not_archive_or_that_the_entry_refuses_is_refused_with_its_line(desk, cfg):  # noqa: F811
    two(cfg)
    (cfg / "config.yaml").write_text(ENTRY)
    assert run(cfg, "move", "google", "--agent", MAIL, "--place", "Taxes").output == "The only place is archive.\n"
    (cfg / "config.yaml").write_text(ENTRY.replace('back_entry: "Home"', 'back_entry: "Archive"'))
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive")
    assert got.output == "archive is a place the harness never moves to; choose another name.\n" and desk.asked == []


def test_the_question_names_the_key_the_entry_gives_and_the_counts(desk, cfg):  # noqa: F811
    two(cfg)
    (cfg / "config.yaml").write_text(ENTRY.replace('archive_key: "y"', 'archive_key: "e"'))
    lines = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive").output.splitlines()
    assert lines[2].endswith("names: e to archive") and lines[-2].endswith("answer no unless e is what the site does on your account today")
    assert not any("menu" in line or "label" in line for line in lines[:-1])


def test_the_help_says_what_the_command_gives():
    helps = " ".join(runner.invoke(browser_cmd.app, ["move", "--help"], env={"COLUMNS": "400"}).output.replace("│", " ").split())
    assert ("Let a sign-in's agent move one mail at a time of a list it has read to the places you name, with move_email: archive. "
            "It cannot create a label. --place replaces the list. --off takes it back.") in helps
    assert all(option in helps for option in ("--agent", "--place", "--off", "--config-dir"))


@pytest.mark.parametrize("command", ["localharness browser move google --agent mail-reader --place archive", "localharness browser move google --off",
                                     "localharness browser moves google"])
def test_a_model_s_shell_run_of_the_commands_is_refused_in_every_mode(ws, command):  # noqa: F811
    for mode in MODES:
        assert shell(make_ctx(ws, mode=mode), command).verdict is Verdict.DENY


# --- what keeps it -----------------------------------------------------------------------------

def test_withhold_expand_forget_agent_and_an_added_reader_keep_the_places(desk, cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    desk.meanwhile = lambda: None
    assert run(cfg, "withhold", "google", "codes", "--agent", MAIL).exit_code == 0
    assert run(cfg, "expand", "google", "--agent", MAIL).exit_code == 0
    assert bg.read_grant(folder, MAIL) == mail(withhold="codes", expand=True, places=("archive",))
    assert run(cfg, "login", "google").exit_code == 0 and places(folder) == ("archive",)
    other = dataclasses.replace(mail(), agent="other-reader", sites=("mail.example/other",))
    assert run(cfg, "login", "google", "--agent", other.agent, "--site", other.sites[0]).exit_code == 0
    assert [(g.agent, g.places) for g in bg.read_grants(folder)] == [("calendar-reader", ()), (MAIL, ("archive",)), ("other-reader", ())]
    assert run(cfg, "forget", "google", "--agent", "other-reader").exit_code == 0 and places(folder) == ("archive",)


def test_a_reader_removed_and_added_again_starts_without_places(desk, cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    assert run(cfg, "forget", "google", "--agent", MAIL).exit_code == 0
    assert add(cfg).exit_code == 0 and places(folder) == ()


# --- the commands the harness prints to make a reader again ------------------------------------

def test_the_line_under_a_printed_login_command_gives_the_places_back_with_each_value_quoted():
    grant = mail(places=("archive",), expand=True)
    login, expand, move = (browser_cmd._relogin(grant) + browser_cmd._then(grant)).split("\n")
    assert expand.startswith("Then, to let it open rows again")
    assert move == "Then, to let it move mails again: localharness browser move google --agent mail-reader --place archive"
    assert shlex.split(move.split(": ", 1)[1]) == ["localharness", "browser", "move", "google", "--agent", MAIL, "--place", "archive"]
    assert "move" not in browser_cmd._then(mail(expand=True)) and browser_cmd._then(mail()) == ""
    assert browser_cmd._then(mail(places=("archive",))).startswith("\nThen, to let it move mails again")


def test_the_grant_page_the_audit_summary_and_the_doctor_row_show_the_places(desk, cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    assert browser_cmd._summary(bg.read_grant(folder, MAIL)) == {
        "agent": MAIL, "sites": ["mail.example/mail"], "contacts": [], "withhold": "", "expand": False, "places": ["archive"]}
    page = browser_cmd._grant_page(bg.read_grants(folder))
    assert page.count("moves mails of its pages to") == 1 and "to these places only: archive" in page
    assert "moves mails" not in browser_cmd._grant_page((mail(),))


# --- the list of moves -------------------------------------------------------------------------

def put(folder, agent=MAIL, place="archive", key="y", result="proved", ident="18c2f0a1b3c4d5e6", ago=0, page=1) -> int:
    seq = bg.open_move(folder, {"agent": agent, "place": place, "key": key, "word": "", "id": ident, "list": LIST, "page": page})
    when = (datetime.now(timezone.utc) - timedelta(hours=ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    bg.edit_move(folder, seq, result=result, at=when)
    return seq


def test_moves_lists_newest_first_with_the_key_and_no_id_and_says_what_to_check_for_a_row_not_seen_to_leave(desk, cfg):  # noqa: F811
    folder = two(cfg)
    for result in ("proved", "unproved", "other", "pending"):
        put(folder, result=result)
    got = run(cfg, "moves", "google")
    lines = got.output.splitlines()
    assert got.exit_code == 0 and lines[0] == "Moves through sign-in google, newest first, times in UTC (no mail text is kept):"
    suffixes = [ln.split("  pressed y  ")[1] for ln in lines[1:5]]
    assert suffixes == ["not checked: the run ended before it was",
                        "a different mail may have left: compare your list with the one the agent read",
                        "row not seen to leave", "row left the list"]
    assert [ln.split()[0] for ln in lines[1:5]] == ["4", "3", "2", "1"] and all("mail-reader  archive" in ln for ln in lines[1:5])
    assert lines[5:] == ["If a row was not seen to leave, nothing may have happened (the site's keyboard shortcuts may be off), or another mail may "
                         "have left your list: compare it with the one the agent read and look in the places above, the archive and the bin for what is missing."]
    assert "18c2f0a1b3c4d5e6" not in got.output and "mail.example" not in got.output and "put-back" not in got.output


def test_moves_with_every_row_proved_prints_no_footer_and_a_limit_adds_when_the_next_can_be_moved(desk, cfg):  # noqa: F811
    folder = two(cfg)
    put(folder)
    assert run(cfg, "moves", "google").output.splitlines()[1:] == [f"   1  {_shown(folder)}  mail-reader  archive  pressed y  row left the list"]
    for _ in range(bg.MOVES_DAY - 1):
        put(folder, ago=2)
    lines = run(cfg, "moves", "google", "--limit", "1").output.splitlines()
    assert len(lines) == 3 and lines[-1].startswith("The limit of 50 moves in 24 hours is reached. The next can be moved after ")
    assert lines[-1].endswith(" UTC.")


def _shown(folder) -> str:
    return browser_cmd._shown(bg.read_moves(folder)[0]["at"])


def test_moves_filters_by_reader_says_none_when_there_are_none_and_reports_an_unreadable_record(desk, cfg):  # noqa: F811
    folder = two(cfg)
    assert run(cfg, "moves", "google").output == "Sign-in google has moved no mail.\n"
    put(folder, agent=MAIL)
    put(folder, agent="calendar-reader")
    assert len(run(cfg, "moves", "google").output.splitlines()) == 3 and len(run(cfg, "moves", "google", "--agent", MAIL).output.splitlines()) == 2
    assert run(cfg, "moves", "gogle").output == "There is no sign-in named gogle.\n"
    (folder / "moves.jsonl").write_text("x" * (bg.RECORD_MAX + 1))
    got = run(cfg, "moves", "google")
    assert got.exit_code == 1 and got.output == (
        f"The record of moves, {folder / 'moves.jsonl'}, cannot be read, so no move is listed or counted, and the agent moves none until it can be read.\n")


def test_a_damaged_line_is_left_out_and_a_field_that_fails_its_shape_is_printed_as_a_question_mark(desk, cfg):  # noqa: F811
    folder = two(cfg)
    put(folder)
    with (folder / "moves.jsonl").open("a") as f:
        f.write("not json\n" + json.dumps({"seq": 9, "agent": MAIL, "place": "archive", "key": "y", "id": "../x", "list": LIST, "page": 1}) + "\n")
    raw_line = json.loads((folder / "moves.jsonl").read_text().splitlines()[0])
    raw_line.update(result="surprise", at="yesterday")
    (folder / "moves.jsonl").write_text(json.dumps(raw_line) + "\n")
    assert run(cfg, "moves", "google").output.splitlines()[1].endswith("pressed y  ?") and "?  mail-reader" in run(cfg, "moves", "google").output


# --- doctor ------------------------------------------------------------------------------------


from localharness.tools.builtin.browser_move import CAUSES  # noqa: E402
from localharness.tools.builtin.browser_plugin import BrowserConfig  # noqa: E402
from tests.unit.test_browser_readers import rows  # noqa: E402,F401  (a fixture)


def moved_row(rows, cfg, stamp, entries=None, **fields):  # noqa: F811
    folder = two(cfg) if not bg.folder(cfg, "google").exists() else bg.folder(cfg, "google")
    bg.write_grants(folder, (make_grant(), mail(**fields)), replace=True)
    rows.ctx.config = BrowserConfig.model_validate({"site_entries": entries or {}})
    bg.record(folder, MAIL, "failed", **stamp)
    return rows()[1]


def test_the_reader_row_says_where_it_moves_to_after_the_words_for_opening_rows_and_is_unchanged_without_places(rows, cfg):  # noqa: F811
    two(cfg, expand=True, places=("archive",))
    assert f"{MAIL} reads mail.example/mail, opens rows, moves to archive;" in rows()[1].detail
    two_plain = rows()[0].detail
    assert "moves" not in two_plain


def entries_with(move):
    return {"mail.example": {"lists": ["/mail/inbox/"], "older": {"role": "button", "name": "Older"}, "move": move}}


@pytest.mark.parametrize("word", sorted(set(CAUSES) - {"view"}))
def test_a_move_that_stopped_before_its_key_has_a_hint_from_its_cause_with_the_values_of_the_entry(rows, cfg, word):  # noqa: F811
    move = {"archive_key": "y", "menu_key": "m", "id_attr": "data-thread", "back_entry": "Home"}
    row = moved_row(rows, cfg, {"stopped": word}, entries_with(move), places=("archive",))
    phrase, check = CAUSES[word]
    said = phrase.format(id_attr="data-thread", menu_key="m", place="archive")
    assert f"the last move stopped before its key: {said}. {check}" in row.hint and "moves google" not in row.hint
    assert "the last read failed" not in row.hint and row.status == "warn"


def test_a_move_that_stopped_on_view_gets_the_plain_hint_and_an_unknown_word_too(rows, cfg):  # noqa: F811
    for word in ("view", "surprise"):
        row = moved_row(rows, cfg, {"stopped": word}, places=("archive",))
        assert "stopped before its key" not in row.hint and "the last read failed" in row.hint


def test_a_move_whose_key_was_pressed_and_not_proved_points_to_the_list_of_moves(rows, cfg):  # noqa: F811
    row = moved_row(rows, cfg, {"pressed": "archive"}, places=("archive",))
    assert ("the last move was not seen to finish (the site's keyboard shortcuts may be off): localharness browser moves google" in row.hint
            and "the last read failed" not in row.hint)


def test_a_place_the_grant_holds_that_no_longer_passes_is_named_with_the_command_that_sets_places_again(rows, cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    raw(folder, lambda d: d["readers"][1].update(places=["archive", "Taxes/2019"]))
    row = rows()[1]
    assert ("its places hold Taxes/2019, which can no longer be places, so it moves nothing: "
            "localharness browser move google --agent mail-reader --place archive") in row.hint
    assert "moves to" not in row.detail
