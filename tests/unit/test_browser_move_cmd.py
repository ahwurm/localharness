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
        "  each move is kept, without text, with the key that was pressed: localharness browser moves google lists them, and put-back puts one back if it is recent",
        "  it needs the site's keyboard shortcuts on; answer no unless y is what the site does on your account today",
    ]


def places(folder, agent=MAIL) -> tuple[str, ...]:
    return bg.read_grant(folder, agent).places


# --- the grant ---------------------------------------------------------------------------------

def test_the_places_are_read_only_as_a_list_of_places_and_every_reader_is_written_with_them(cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    assert [g.places for g in bg.read_grants(folder)] == [(), ("archive",)]
    assert [r["places"] for r in json.loads((folder / "grant.json").read_text())["readers"]] == [[], ["archive"]]
    for value in ("archive", 1, None, {}, ["Taxes/2019"], ["archive", "x" * 50], [["archive"]]):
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
                                       "To see whether its keys act: localharness browser move google --agent mail-reader --check. "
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
        "Sign-in google now lets calendar-reader move mails to archive, from the next time it is asked. To see whether its keys act: "
        "localharness browser move google --check. To take it back: "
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
    bad = "A place is up to 40 letters, digits, spaces and . _ - ; a label with / & ( ) : ' ? or another mark cannot be a place.\n"
    for name in ("Taxes/2019", "R&D", "Kids (school)", "Bills: 2019", "Scrap?", "a" * 41):
        assert run(cfg, "move", "google", "--agent", MAIL, "--place", name).output == bad
    (cfg / "config.yaml").write_text(ENTRY.replace('back_entry: "Home"\n', 'back_entry: "Home"\n        not_places: ["Dump"]\n'))
    for name in ("dump", "HOME"):
        assert run(cfg, "move", "google", "--agent", MAIL, "--place", name).output == f"{name} is a place the harness never moves to; choose another name.\n"
    (cfg / "config.yaml").write_text(ENTRY)
    (cfg / "config.yaml").write_text(ENTRY.replace('back_entry: "Home"', 'back_entry: "Archive"'))
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive")
    assert got.output == "archive is a place the harness never moves to; choose another name.\n" and desk.asked == []


def test_the_question_names_the_key_the_entry_gives_and_the_counts(desk, cfg):  # noqa: F811
    two(cfg)
    (cfg / "config.yaml").write_text(ENTRY.replace('archive_key: "y"', 'archive_key: "q"'))
    lines = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive").output.splitlines()
    assert lines[2].endswith("names: q to archive") and lines[-2].endswith("answer no unless q is what the site does on your account today")
    assert not any("menu" in line or "label" in line for line in lines[:-1])


def test_the_help_says_what_the_command_gives():
    helps = " ".join(runner.invoke(browser_cmd.app, ["move", "--help"], env={"COLUMNS": "400"}).output.replace("│", " ").split())
    assert ("Let a sign-in's agent move one mail at a time of a list it has read to the places you name, with move_email: archive, or a label of yours. "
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
        "agent": MAIL, "sites": ["mail.example/mail"], "contacts": [], "withhold": "", "expand": False, "places": ["archive"], "review": False}
    page = browser_cmd._grant_page(bg.read_grants(folder))
    assert page.count("moves mails of its pages to") == 1 and "to these places only: archive" in page
    assert "moves mails" not in browser_cmd._grant_page((mail(),))


# --- the list of moves -------------------------------------------------------------------------

def stamp(folder, seq, **fields) -> None:
    path = folder / "moves.jsonl"
    path.write_text("".join(json.dumps({**d, **fields} if d.get("seq") == seq else d) + "\n" for d in map(json.loads, path.read_text().splitlines())))


def put(folder, agent=MAIL, place="archive", key="y", result="proved", ident="18c2f0a1b3c4d5e6", ago=0, page=1) -> int:
    seq = bg.open_move(folder, {"agent": agent, "place": place, "key": key, "word": "", "id": ident, "list": LIST, "page": page})
    when = (datetime.now(timezone.utc) - timedelta(hours=ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    stamp(folder, seq, result=result, at=when)
    return seq


def test_moves_lists_newest_first_with_the_key_and_no_id_and_says_what_to_check_for_a_move_not_proved(desk, cfg):  # noqa: F811
    folder = two(cfg)
    (cfg / "config.yaml").write_text(LABELS)
    for result in ("proved", "unproved", "other", "pending"):
        put(folder, result=result)
    got = run(cfg, "moves", "google")
    lines = got.output.splitlines()
    assert got.exit_code == 0 and lines[0] == "Moves through sign-in google, newest first, times in UTC (no mail text is kept):"
    suffixes = [ln.split("  pressed y  ")[1] for ln in lines[1:5]]
    assert suffixes == ["not checked: the run ended before it was",
                        "a different mail may have left: compare your list with the one the agent read",
                        "not proved: a fresh look could not show it gone", "the mail was gone from a fresh look at the list"]
    assert [ln.split()[0] for ln in lines[1:5]] == ["4", "3", "2", "1"] and all("mail-reader  archive" in ln for ln in lines[1:5])
    assert lines[5:] == ["To put one back: localharness browser put-back google 1", browser_cmd.NOT_SEEN.format(name="google")]
    assert lines[-1].endswith("run: localharness browser move google --check")
    assert "18c2f0a1b3c4d5e6" not in got.output and "mail.example" not in got.output and "mail.example" not in got.output


def test_moves_with_every_row_proved_prints_no_footer_and_a_limit_adds_when_the_next_can_be_moved(desk, cfg):  # noqa: F811
    folder = two(cfg)
    (cfg / "config.yaml").write_text(LABELS)
    put(folder)
    assert run(cfg, "moves", "google").output.splitlines()[1:] == [f"   1  {_shown(folder)}  mail-reader  archive  pressed y  the mail was gone from a fresh look at the list",
                                                                    "To put one back: localharness browser put-back google 1"]
    for _ in range(bg.MOVES_DAY - 1):
        put(folder, ago=2)
    lines = run(cfg, "moves", "google", "--limit", "1").output.splitlines()
    assert len(lines) == 4 and lines[-1].startswith("The limit of 50 moves in 24 hours is reached. The next can be moved after ")
    assert lines[-1].endswith(" UTC.")


def kept(cfg, *agents, refused=("static.example",)):  # noqa: F811
    """A sign-in whose readers each have a move the site did not keep and a last visit that was refused `refused`."""
    folder = bg.folder(cfg, "google")
    bg.make_private(folder)
    bg.write_grants(folder, (mail(contacts=("cdn.example",)), *(mail(agent=a, contacts=("cdn.example",)) for a in agents)))
    for a in (MAIL, *agents):
        put(folder, agent=a, result="still")
        bg.record(folder, a, "failed", refused)
    return folder


def test_moves_names_the_hosts_a_move_not_kept_was_refused_and_prints_the_two_commands_and_each_host_once(desk, cfg):  # noqa: F811
    folder = kept(cfg, refused=("static.example", "-x.example", "bad host", "cdn.example"))
    got = run(cfg, "moves", "google")
    lines = got.output.splitlines()
    grant = bg.read_grant(folder, MAIL)
    login = browser_cmd._relogin(grant)
    assert got.exit_code == 0 and "the site did not keep the move" in lines[1]
    at = lines.index("  localharness browser forget google")
    assert lines[at - 2].startswith("Sign-in google did not keep a move: the page of reader mail-reader may need hosts it was refused.")
    assert "Add only a host you recognise." in lines[at - 1] and lines[at + 1] == f"  {login}" and "--contact cdn.example" in login
    assert lines[-3:] == ["The page was refused these hosts (the names are the page's own). Add only a host you recognise:",
                          "  --contact=static.example", "Once it has these hosts the page may ask for more, so this may take more than one round."]
    assert "-x.example" not in got.output and "bad host" not in got.output and "static.example" not in login
    assert got.output.count("localharness browser forget google") == 1 and got.output.count("--contact=static.example") == 1


def test_moves_prints_the_pair_once_for_a_sign_in_with_two_readers_whose_moves_were_not_kept(desk, cfg):  # noqa: F811
    kept(cfg, "second-reader")
    got = run(cfg, "moves", "google")
    assert got.output.count("localharness browser forget google") == 1 and got.output.count("localharness browser login google") == 1
    assert "reader second-reader, mail-reader" in got.output and got.output.count("--contact=static.example") == 1


def test_moves_gives_the_expand_and_move_lines_after_the_commands_and_leaves_all_out_with_no_host_or_no_grant(desk, cfg):  # noqa: F811
    folder = kept(cfg)
    bg.write_grants(folder, (mail(contacts=("cdn.example",), expand=True, places=("archive",)),), replace=True)
    out = run(cfg, "moves", "google").output
    assert out.index("localharness browser login google") < out.index("localharness browser expand google") < out.rindex("localharness browser move google")
    bg.record(folder, MAIL, "failed", ())
    assert "did not keep a move" not in run(cfg, "moves", "google").output
    bg.record(folder, MAIL, "failed", ("static.example",))
    bg.write_grants(folder, (make_grant(),), replace=True)
    assert "did not keep a move" not in run(cfg, "moves", "google").output


def test_doctor_points_to_the_moves_only_when_the_readers_newest_move_was_not_kept(rows, cfg):  # noqa: F811
    folder = kept(cfg)
    rows.ctx.config = BrowserConfig.model_validate({"site_entries": {}})
    assert "the last move was not proved or not kept by the site: see localharness browser moves google" in rows()[0].hint
    put(folder, result="unproved")
    assert "the last move was not proved or not kept by the site: see localharness browser moves google" in rows()[0].hint
    put(folder, result="proved")
    assert "not kept by the site" not in rows()[0].hint


def _shown(folder) -> str:
    return browser_cmd._shown(bg.read_moves(folder)[0]["at"])


def test_moves_filters_by_reader_says_none_when_there_are_none_and_reports_an_unreadable_record(desk, cfg):  # noqa: F811
    folder = two(cfg)
    (cfg / "config.yaml").write_text(LABELS)
    assert run(cfg, "moves", "google").output == "Sign-in google has moved no mail.\n"
    put(folder, agent=MAIL)
    put(folder, agent="calendar-reader")
    assert len(run(cfg, "moves", "google").output.splitlines()) == 4 and len(run(cfg, "moves", "google", "--agent", MAIL).output.splitlines()) == 3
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
    row = moved_row(rows, cfg, {"stopped": word, "place": "Taxes"}, entries_with(move), places=("archive", "Taxes"))
    phrase, check = CAUSES[word]
    said = phrase.format(id_attr="data-thread", menu_key="m", place="Taxes")
    assert f"the last move stopped before its key: {said}. {check}" in row.hint and "moves google" not in row.hint
    assert "the last read failed" not in row.hint and row.status == "warn" and "archive, Taxes" not in row.hint


def test_a_hint_for_a_reader_with_several_places_names_the_place_the_stopped_move_was_for_and_a_stamp_without_one_says_its_place(rows, cfg):  # noqa: F811
    move = {"archive_key": "y", "menu_key": "m", "id_attr": "data-thread", "back_entry": "Home"}
    named = moved_row(rows, cfg, {"stopped": "entry", "place": "Taxes"}, entries_with(move), places=("archive", "Taxes"))
    assert "no one highlighted entry named Taxes" in named.hint
    bare = moved_row(rows, cfg, {"stopped": "entry"}, entries_with(move), places=("archive", "Taxes"))
    assert "no one highlighted entry named its place" in bare.hint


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


# --- labels, the question for them, and put-back ---------------------------------------------------------

LABELS = ENTRY.replace('back_entry: "Home"\n', 'back_entry: "Home"\n        not_places: ["Dump", "Scrap"]\n        archive_view: "#all"\n')


def test_the_question_for_a_label_names_the_menu_key_and_words_the_refused_names_and_the_label_rule(desk, cfg):  # noqa: F811
    two(cfg)
    (cfg / "config.yaml").write_text(LABELS)
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive", "--place", "Taxes").output.splitlines()
    assert got[1].endswith("presses the site's own keys.") and got[2].startswith("  it presses only these keys, which your config's entry for mail.example")
    assert got[2].endswith("names: y to archive, m to open the menu of places, and Enter and Escape inside that menu")
    assert got[3] == '  it uses these words of that entry\'s menu: "Home" is the entry that puts a mail back; a label\'s name is typed into the menu\'s own field'
    assert got[4] == "  to these places only: archive, Taxes; never list a place the entry refuses (Home, Dump, Scrap)"
    assert got[5] == "  a place other than archive is a label of yours: up to 40 letters, digits, spaces and . _ - only"
    assert "y and m are what the site does on your account today" in got[-2]


def test_a_reader_that_has_places_is_asked_only_about_the_places_it_gains(desk, cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    (cfg / "config.yaml").write_text(LABELS)
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive", "--place", "Receipts")
    assert got.output.splitlines()[0] == "  to these places only: archive, Receipts; never list a place the entry refuses (Home, Dump, Scrap)"
    assert desk.asked[-1][0] == "Let mail-reader also move mails to Receipts?" and places(folder) == ("archive", "Receipts")
    run(cfg, "move", "google", "--agent", MAIL, "--place", "Taxes")
    assert desk.asked[-1][0] == "Change mail-reader's places from archive, Receipts to Taxes?"


def test_a_place_named_archive_in_capitals_is_read_as_a_label_and_the_question_says_so(desk, cfg):  # noqa: F811
    two(cfg)
    (cfg / "config.yaml").write_text(ENTRY)
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "Archive").output.splitlines()
    assert got[0] == "Archive is read as a label of yours; for the site's archive write archive."


def test_moves_marks_a_put_back_move_and_names_the_newest_proved_one_that_is_not(desk, cfg):  # noqa: F811
    folder = two(cfg)
    (cfg / "config.yaml").write_text(LABELS)
    first, second = put(folder), put(folder)
    bg.back_move(folder, second, "m", "Home")
    lines = run(cfg, "moves", "google").output.splitlines()
    assert lines[1].split("fresh look at the list")[1].startswith("; put back ") and lines[2].endswith("fresh look at the list")
    assert lines[3] == f"To put one back: localharness browser put-back google {first}" and len(lines) == 4
    assert "18c2f0a1b3c4d5e6" not in "\n".join(lines)


@pytest.fixture
def putting(desk, cfg, monkeypatch):  # noqa: F811
    from localharness.tools.builtin import browser_move

    folder = two(cfg, places=("archive",))
    (cfg / "config.yaml").write_text(LABELS)
    seq = put(folder, page=1)
    desk.put = []
    desk.done = True
    monkeypatch.setattr(browser_move, "put_back", lambda base, f, grant, line, site, sandbox=True: (desk.put.append(line["seq"]), f"Put move {line['seq']} back.", desk.done)[1:],
                        raising=False)
    desk.folder, desk.seq = folder, seq
    return desk


def test_put_back_needs_a_terminal_prints_what_it_takes_and_what_the_run_said_and_audits_it(putting, cfg):
    putting.there = False
    got = run(cfg, "put-back", "google")
    assert got.output == "Putting a move back needs you at a terminal, with no pipe on its input or output.\n" and putting.put == []
    putting.there = True
    got = run(cfg, "put-back", "google", "1")
    assert got.exit_code == 0, got.output
    lines = got.output.splitlines()
    assert lines[0].startswith("Putting back move 1 (") and lines[0].endswith(", to archive).") and lines[1] == "Put move 1 back." and putting.put == [1]
    assert '"put_back":1' in putting.audit.read_text() and '"key":"y"' in putting.audit.read_text() and '"done":true' in putting.audit.read_text()
    putting.done = False
    assert run(cfg, "put-back", "google", "1").exit_code == 1 and '"done":false' in putting.audit.read_text()


@pytest.mark.parametrize("args, line", [
    (("9",), "Sign-in google has no move 9. To list them: localharness browser moves google"),
    (("--agent", "calendar-reader"), "Sign-in google has moved no mail."),
])
def test_put_back_refuses_a_number_not_in_the_record_and_a_reader_with_no_moves(putting, cfg, args, line):
    got = run(cfg, "put-back", "google", *args)
    assert got.exit_code == 1 and got.output == line + "\n" and putting.put == []


def test_put_back_refuses_a_move_put_back_and_one_of_another_mail(putting, cfg):
    bg.back_move(putting.folder, putting.seq, "m", "Home")
    when = browser_cmd._shown(bg.read_moves(putting.folder)[0]["back"])
    assert run(cfg, "put-back", "google").output == f"Move 1 was already put back on {when}. To put back another: localharness browser moves google\n"
    other = put(putting.folder, result="other")
    assert run(cfg, "put-back", "google", str(other)).output.startswith(f"Move {other} was not the mail that was recorded: another mail may have left your list.")
    assert putting.put == []


def test_put_back_prints_the_record_line_before_anything_when_the_record_cannot_be_read(putting, cfg):
    (putting.folder / "moves.jsonl").unlink()
    (putting.folder / "moves.jsonl").mkdir()
    got = run(cfg, "put-back", "google")
    assert got.output.startswith("The record of moves, ") and putting.put == []


@pytest.mark.parametrize("command", ["localharness browser put-back google", "localharness browser put-back google 3 --agent mail-reader"])
def test_a_model_s_shell_run_of_put_back_is_refused_in_every_mode(ws, command):  # noqa: F811
    for mode in MODES:
        assert shell(make_ctx(ws, mode=mode), command).verdict is Verdict.DENY


def test_a_put_back_that_did_not_succeed_prints_its_line_and_exits_1_and_one_that_did_exits_0(putting, cfg):
    putting.done = False
    got = run(cfg, "put-back", "google")
    assert got.exit_code == 1 and got.output.splitlines()[-1] == "Put move 1 back." and putting.put == [1]
    putting.done = True
    assert run(cfg, "put-back", "google").exit_code == 0


def test_put_back_of_a_move_whose_place_has_no_view_in_the_entry_prints_the_line_and_never_putting_back(putting, cfg):
    (cfg / "config.yaml").write_text(ENTRY)
    got = run(cfg, "put-back", "google")
    assert got.exit_code == 1 and "Putting back" not in got.output and putting.put == []
    assert got.output == "Move 1: your config's entry has no view address for archive, so there is no way to put a move back from here; nothing was done.\n"


def test_put_back_of_a_move_whose_reader_was_removed_or_no_longer_covers_its_page_does_nothing(putting, cfg):
    bg.write_grants(putting.folder, (bg.read_grant(putting.folder, "calendar-reader"),), replace=True)
    got = run(cfg, "put-back", "google")
    assert got.exit_code == 1 and got.output.startswith("Move 1: its reader mail-reader was removed from sign-in google; nothing was done.") and putting.put == []
    bg.write_grants(putting.folder, (bg.read_grant(putting.folder, "calendar-reader"), dataclasses.replace(make_grant(), agent=MAIL, sites=("other.example/x",))), replace=True)
    got = run(cfg, "put-back", "google")
    assert got.exit_code == 1 and got.output.startswith("Move 1: its reader mail-reader no longer reads the page it was moved from; nothing was done.") and putting.put == []


def test_places_can_be_taken_away_while_the_entry_is_missing_or_invalid_and_adding_one_still_needs_it(desk, cfg):  # noqa: F811
    folder = two(cfg, places=("archive", "Taxes"))
    (cfg / "config.yaml").write_text(ENTRY.replace("role: button", "role: link"))
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive")
    assert got.exit_code == 0 and places(folder) == ("archive",)
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive", "--place", "Taxes")
    assert got.exit_code == 1 and "not valid" in got.output and places(folder) == ("archive",)


def test_moves_for_a_reader_with_none_names_the_reader_and_the_footer_needs_a_view_for_the_place(desk, cfg):  # noqa: F811
    folder = two(cfg)
    put(folder)
    (cfg / "config.yaml").write_text(ENTRY)
    got = run(cfg, "moves", "google", "--agent", "calendar-reader")
    assert got.output == "Reader calendar-reader has moved no mail through sign-in google.\n"
    assert "To put one back" not in run(cfg, "moves", "google").output
    (cfg / "config.yaml").write_text(LABELS)
    assert "To put one back: localharness browser put-back google 1" in run(cfg, "moves", "google").output


# --- the check of the menu key ---------------------------------------------------------------------------

@pytest.fixture
def checking(desk, cfg, monkeypatch):  # noqa: F811
    from localharness.tools.builtin import browser_move

    folder = two(cfg, places=("archive",))
    (cfg / "config.yaml").write_text(LABELS)
    desk.checked, desk.got, desk.folder = [], browser_move.Checked("done"), folder
    monkeypatch.setattr(browser_move, "check_keys", lambda base, f, grant, site, address, sandbox=True: (desk.checked.append((grant.agent, address)), desk.got)[1])
    return desk


PLAN = ("Checking sign-in google: it will load https://mail.example/mail/inbox, tick the first mail below the list's first row, press m to open the menu, "
        "and close it with Escape. It presses no other key, chooses nothing and moves nothing.")


def test_a_check_needs_a_terminal_and_stands_alone_and_a_reader_with_no_place_is_asked_to_get_one_first(checking, cfg):
    for extra in (("--place", "archive"), ("--off",)):
        assert run(cfg, "move", "google", "--agent", MAIL, "--check", *extra).output == "Give --check alone, not with --place or --off.\n"
    checking.there = False
    assert run(cfg, "move", "google", "--agent", MAIL, "--check").output == "Checking the site's keys needs you at a terminal, with no pipe on its input or output.\n"
    checking.there = True
    assert run(cfg, "move", "google", "--agent", "calendar-reader", "--check").output == (
        "Sign-in google has no place for calendar-reader yet; give it one first: localharness browser move google --place archive\n")
    assert run(cfg, "move", "google", "--check").output.startswith("Sign-in google has 2 readers") and checking.checked == []


@pytest.mark.parametrize("config, line", [
    (None, "your config has no entry for mail.example"), (NO_MOVE, "the entry for mail.example has none: add a move part"),
    ("browser: {site_entries: 3}", "your config's browser section is not valid, so run localharness doctor")])
def test_a_check_refuses_with_the_three_refusals_of_move_before_anything_is_loaded(checking, cfg, config, line):
    (cfg / "config.yaml").write_text(config or "{}\n")
    got = run(cfg, "move", "google", "--agent", MAIL, "--check")
    assert got.exit_code == 1 and line in got.output and checking.checked == []


@pytest.mark.parametrize("got, code, last", [
    (("done", ""), 0, "The site's keyboard shortcuts are on: with a mail ticked, the menu key m gave the menu's field focus, and the check closed it with Escape. "
                         "The archive key and the menu's entries were not tried. Nothing was chosen, moved or recorded."),
    (("field", ""), 1, "The menu key m opened a menu but the harness saw no text field take focus. The shortcuts seem to work; nothing in your entry sets the field, "
                          "so this site's menu may need a change in the harness. Nothing was chosen, moved or recorded."),
    (("menu", ""), 1, "The menu key m did nothing that was seen: no menu showed within the wait. The site's keyboard shortcuts are probably off, or m is not the site's "
                         "menu key: turn the shortcuts on in the site's settings (docs/plugins/browser.md, \"Moving one mail\") and compare menu_key in your entry, then run "
                         "this check again. Nothing was chosen, moved or recorded."),
    (("closed", ""), 2, "The check could not run to its end: the page closed after the menu key m was pressed. Nothing was chosen, moved or recorded."),
    (("nomail", ""), 2, "The check could not run: no second row that is a mail was seen. Nothing was ticked."),
    (("failed", ""), 2, "The check could not run: the page could not be loaded. Nothing was done."),
    (("lapsed", ""), 2, "Sign-in google has lapsed. Sign in again on the machine: localharness browser login google Nothing was done."),
    (("cause", "box"), 2, "The check could not run: no single tick box was found in the row, or its tick did not show. read the row's tick box in the developer tools: "
                             "it needs role checkbox and an aria-checked that a click sets"),
    (("cause", "id"), 2, 'The check could not run: no one id was read from the row: no element has id_attr "data-thread", its elements carry different values, or the '
                            "value does not fit. compare id_attr with an attribute of the row in the developer tools"),
])
def test_each_ending_of_a_check_prints_its_line_and_its_exit_status_and_one_audit_entry_and_moves_and_records_nothing(checking, cfg, got, code, last):
    from localharness.tools.builtin import browser_move

    checking.got = browser_move.Checked(got[0], got[1])
    before = bg.read_grants(checking.folder)
    result = run(cfg, "move", "google", "--agent", MAIL, "--check")
    lines = result.output.splitlines()
    assert result.exit_code == code and lines[0] == PLAN and len(lines) == 2 and lines[1] == last
    assert checking.checked == [(MAIL, "https://mail.example/mail/inbox")] and bg.read_grants(checking.folder) == before
    assert not (checking.folder / "moves.jsonl").exists() and '"check":"menu"' in checking.audit.read_text() and '"key":"m"' in checking.audit.read_text()


def test_the_audit_entry_of_a_check_holds_its_result_and_no_text(checking, cfg):
    run(cfg, "move", "google", "--agent", MAIL, "--check")
    assert '"result":"acts"' in checking.audit.read_text()


def test_a_sign_in_in_use_or_changed_is_could_not_run_and_writes_no_audit_entry(checking, cfg, monkeypatch):
    from localharness.core.filelock import LockHeld
    from localharness.tools.builtin import browser_move

    def busy(*a, **k):
        raise LockHeld("")

    monkeypatch.setattr(browser_move, "check_keys", busy)
    got = run(cfg, "move", "google", "--agent", MAIL, "--check")
    assert got.exit_code == 2 and got.output.splitlines()[-1] == "Sign-in google is in use by a login window or a read; try again when it ends."
    monkeypatch.setattr(browser_move, "check_keys", lambda *a, **k: browser_move.Checked("changed"))
    got = run(cfg, "move", "google", "--agent", MAIL, "--check")
    assert got.exit_code == 2 and got.output.splitlines()[-1] == "Sign-in google changed while you were reading; nothing was checked. Run the command again."
    assert not checking.audit.exists() or '"check"' not in checking.audit.read_text()


# --- the owner's review ------------------------------------------------------------------------

ON = ("Sign-in google now asks you before mail-reader moves a mail, on your Discord channel; the card carries the mail's sender and subject to that "
      "channel. Each card waits 30 minutes for your answer. To take it back: localharness browser move google --agent mail-reader --no-review")
NO_OWNER = ("No owner is set for your channel (set dispatch.discord.owner, or allow just one id in dispatch.discord.allow): a move waits for your "
            "approval only in a session on Discord with an owner set, and everywhere else it is refused.")
REVIEW_LINE = ("  each move waits for your approval on your Discord channel: the card shows the reader, the place, the mail's number and the mail's "
               "sender and subject (text from the mail), and nothing moves unless you approve that call there")


def reviewing(folder) -> bool:
    return bg.read_grant(folder, MAIL).review


def test_review_needs_no_terminal_and_says_where_the_card_goes_and_that_no_owner_is_set(desk, cfg, monkeypatch):  # noqa: F811
    folder = two(cfg, places=("archive",))
    desk.there = False
    monkeypatch.setattr(bg, "owner_set", lambda config_dir: False)
    got = run(cfg, "move", "google", "--agent", MAIL, "--review")
    assert (got.exit_code, got.output.splitlines()) == (0, [ON, NO_OWNER]) and reviewing(folder) and desk.asked == []
    assert '"review":true' in desk.audit.read_text()
    desk.there = True
    run(cfg, "move", "google", "--agent", MAIL, "--no-review")
    monkeypatch.setattr(bg, "owner_set", lambda config_dir: True)
    assert run(cfg, "move", "google", "--agent", MAIL, "--review").output.splitlines() == [ON]


def test_a_reader_alone_is_named_without_the_option_in_the_way_back(desk, cfg):  # noqa: F811
    saved(cfg)
    assert run(cfg, "move", "google", "--review").output.splitlines()[0].endswith("localharness browser move google --no-review")


def test_no_review_needs_a_terminal_and_asks_no_question(desk, cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    run(cfg, "move", "google", "--agent", MAIL, "--review")
    desk.there = False
    got = run(cfg, "move", "google", "--agent", MAIL, "--no-review")
    assert (got.exit_code, got.output) == (1, "Taking the review off needs you at a terminal, with no pipe on its input or output.\n") and reviewing(folder)
    desk.there = True
    got = run(cfg, "move", "google", "--agent", MAIL, "--no-review")
    assert (got.exit_code, got.output) == (0, "Sign-in google no longer asks you before mail-reader moves a mail.\n")
    assert not reviewing(folder) and desk.asked == []


def test_a_second_run_changes_nothing_and_a_run_with_no_terminal_still_says_so(desk, cfg):  # noqa: F811
    folder = two(cfg, places=("archive",))
    desk.there = False
    off = run(cfg, "move", "google", "--agent", MAIL, "--no-review")
    assert (off.exit_code, off.output) == (0, "Sign-in google does not ask you before mail-reader moves a mail.\n") and not desk.audit.exists()
    run(cfg, "move", "google", "--agent", MAIL, "--review")
    written = (folder / "grant.json").read_text()
    on = run(cfg, "move", "google", "--agent", MAIL, "--review")
    assert (on.exit_code, on.output) == (0, "Sign-in google already asks you before mail-reader moves a mail.\n") and (folder / "grant.json").read_text() == written


@pytest.mark.parametrize("extra", [["--place", "archive"], ["--off"], ["--check"], ["--no-review"]])
def test_review_alone_not_with_place_off_check_or_no_review(desk, cfg, extra):  # noqa: F811
    folder = two(cfg, places=("archive",))
    for flag in ("--review", "--no-review"):
        if flag == extra[0]:
            continue
        got = run(cfg, "move", "google", "--agent", MAIL, flag, *extra)
        assert (got.exit_code, got.output) == (1, "Give --review or --no-review alone, not with --place, --off or --check.\n")
    assert not reviewing(folder)


def test_the_question_for_a_reader_with_review_gains_the_line_and_the_confirmation_of_place_is_unchanged(desk, cfg):  # noqa: F811
    folder = two(cfg)
    (cfg / "config.yaml").write_text(ENTRY)
    run(cfg, "move", "google", "--agent", MAIL, "--review")
    got = run(cfg, "move", "google", "--agent", MAIL, "--place", "archive")
    assert got.output.splitlines() == [*question(cfg)[:-2], REVIEW_LINE, *question(cfg)[-2:], got.output.splitlines()[-1]]
    assert got.output.splitlines()[-1].startswith("Sign-in google now lets mail-reader move mails to archive, from the next time it is asked.")
    assert reviewing(folder)
    assert REVIEW_LINE not in "\n".join(question(cfg))


def test_the_grants_review_is_written_for_every_reader_and_read_closed(cfg):  # noqa: F811
    folder = two(cfg)
    assert [r["review"] for r in json.loads((folder / "grant.json").read_text())["readers"]] == [False, False]
    bg.write_grants(folder, (make_grant(), mail(review=True)), replace=True)
    assert [g.review for g in bg.read_grants(folder)] == [False, True]
    for value, got in ((True, True), (False, False), ("no", True), (0, True), (1, True), (None, True), ([], True)):
        raw(folder, lambda d: d["readers"][1].update(review=value))
        assert reviewing(folder) is got
    raw(folder, lambda d: d["readers"][1].pop("review"))
    assert reviewing(folder) is False


def test_owner_set_is_false_without_the_dispatch_plugin_or_the_field(cfg):  # noqa: F811
    assert bg.owner_set(cfg) is False


def test_owner_set_reads_the_one_allowlisted_id_as_the_owner(cfg):  # noqa: F811
    cfg.mkdir(exist_ok=True)
    (cfg / "config.yaml").write_text("dispatch:\n  enabled: true\n  discord:\n    allow: ['1234']\n")
    assert bg.owner_set(cfg) is True
    (cfg / "config.yaml").write_text("dispatch:\n  enabled: true\n  discord:\n    allow: ['1234', '5678']\n")
    assert bg.owner_set(cfg) is False
    (cfg / "config.yaml").write_text("dispatch:\n  enabled: true\n  discord:\n    allow: ['1234', '5678']\n    owner: '5678'\n")
    assert bg.owner_set(cfg) is True


def test_owner_set_is_false_when_the_config_cannot_be_loaded(cfg):  # noqa: F811
    cfg.mkdir(exist_ok=True)
    (cfg / "config.yaml").write_text("a: [unclosed\n")
    assert bg.owner_set(cfg) is False


def test_the_wait_is_the_asks_timeout_when_set_else_the_default(cfg, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    from localharness.config.loader import ConfigLoader

    assert bg.ask_wait_s(cfg, MAIL) == 1800
    for timeout, wait in ((600, 600), (0, 1800), (None, 1800)):
        monkeypatch.setattr(ConfigLoader, "load_agent", lambda self, name, timeout=timeout: SimpleNamespace(permissions=SimpleNamespace(ask=SimpleNamespace(timeout_s=timeout))))
        assert bg.ask_wait_s(cfg, MAIL) == wait


def test_the_reader_row_says_each_move_is_asked_of_you_and_hints_when_no_owner_is_set(rows, cfg, monkeypatch):  # noqa: F811
    folder = two(cfg, expand=True, places=("archive",))
    assert "asked of you" not in rows()[1].detail and "no owner" not in rows()[1].hint
    bg.write_grants(folder, (make_grant(), mail(expand=True, places=("archive",), review=True)), replace=True)
    monkeypatch.setattr(bg, "owner_set", lambda config_dir: True)
    got = rows()[1]
    assert f"{MAIL} reads mail.example/mail, opens rows, moves to archive (each move asked of you);" in got.detail
    assert "no owner is set" not in got.hint
    monkeypatch.setattr(bg, "owner_set", lambda config_dir: False)
    assert ("no owner is set for your channel: every move of this reader is refused outside a Discord session with an owner; "
            "set dispatch.discord.owner or allow just one id in dispatch.discord.allow, or localharness browser move google --agent " + MAIL + " --no-review") in rows()[1].hint
