"""The command that lets a sign-in's reader open rows: who may run it, what it asks and prints, what keeps it, and where it is shown."""
from __future__ import annotations

import dataclasses
import json
import shlex
import sys

import pytest

from localharness.agent.verdict import OWN_CLI_DENY_REASON, Verdict
from localharness.cli import browser_cmd
from localharness.cli.app import main
from localharness.tools.builtin import browser_grant as bg
from tests.unit.test_browser_readers import (  # noqa: F401  (desk, rows and cfg are fixtures)
    INBOX, MAIL, add, cfg, desk, mail, raw, rows, run, two)
from tests.unit.test_browser_signin import make_grant, runner, saved
from tests.unit.test_gate_own_cli import MODES, isolated, make_ctx, shell, ws  # noqa: F401  (ws and isolated are fixtures)

ASK = "Let mail-reader open rows on these pages?"
ASK_PAGED = "Let mail-reader open rows and read further pages on these pages?"
QUESTION = [
    "mail-reader reads these pages through sign-in google: mail.example/mail",
    "It could then also open a row of a page it has read there: the harness clicks the row's one link.",
    "  in a list of mails that opens the mail, and the mail may then be marked read; elsewhere it does what that link does on the site",
    "  which rows it opens is its choice, and text on a page can ask it to",
    "  the site sees which rows it opens; on a work or school account that returns read receipts without asking, so does each sender",
    "  it cannot read further pages of a list: your config has no entry for mail.example, which would name the list's control for older items",
    "  at most 5 times each time the agent is asked to open a row, and you are not asked for each one",
]
THEN = "Then, to let it open rows and read further pages again: localharness browser expand google --agent mail-reader"
GRANTED = ("Sign-in google now lets mail-reader open rows, from the next time it is asked. "
           "To take it back: localharness browser expand google --agent mail-reader --off")
GRANTED_PAGED = GRANTED.replace("open rows,", "open rows and read further pages,")


ENTRY = "browser:\n  site_entries:\n    mail.example:\n      lists: [/mail/inbox/]\n      older: {role: button, name: Older}\n"
INVALID = ENTRY.replace("role: button", "role: link")
INVALID_LINE = "  it cannot read further pages of a list: your config's browser section is not valid, so the browser plugin is off, paging with it; run localharness doctor"


def expands(folder, agent=MAIL) -> bool:
    return bg.read_grant(folder, agent).expand


# --- the grant ---------------------------------------------------------------------------------

def test_the_permission_is_read_only_when_it_is_exactly_true_and_every_reader_is_written_with_it(cfg):  # noqa: F811
    folder = two(cfg, expand=True)
    assert [g.expand for g in bg.read_grants(folder)] == [False, True]
    assert [r["expand"] for r in json.loads((folder / "grant.json").read_text())["readers"]] == [False, True]
    for value in ("yes", 1, "true", None, [], {"expand": True}):
        raw(folder, lambda d: d["readers"][1].update(expand=value))
        assert expands(folder) is False
    raw(folder, lambda d: d["readers"][1].pop("expand"))
    assert bg.read_grants(folder) == (make_grant(), mail())
    first = bg.read_grants(folder)[0]
    flat = {"name": first.name, "agent": first.agent, "sites": list(first.sites), "contacts": list(first.contacts),
            "signed_out": first.signed_out, "browser": first.browser, "created": first.created}
    (folder / "grant.json").write_text(json.dumps(flat))
    assert bg.read_grants(folder) == (first,)
    (folder / "grant.json").write_text(json.dumps({**flat, "expand": True}))
    assert bg.read_grants(folder) == (dataclasses.replace(first, expand=True),)


# --- the command -------------------------------------------------------------------------------

def test_a_yes_at_a_terminal_gives_one_reader_the_permission_and_says_how_to_take_it_back(desk, cfg):  # noqa: F811
    folder = two(cfg)
    several = "Sign-in google has 2 readers: calendar-reader, mail-reader. Say which with --agent.\n"
    assert run(cfg, "expand", "google").output == several and run(cfg, "expand", "google", "--off").output == several
    assert run(cfg, "expand", "google", "--agent", "other").output == "other is not a reader of sign-in google: calendar-reader, mail-reader.\n"
    assert run(cfg, "expand", "gogle").output == "There is no sign-in named gogle.\n"
    got = run(cfg, "expand", "google", "--agent", MAIL)
    assert got.exit_code == 0, got.output
    assert got.output.splitlines() == [*QUESTION, GRANTED]
    assert desk.asked == [(ASK, False)]
    assert [g.expand for g in bg.read_grants(folder)] == [False, True]
    audit = desk.audit.read_text()
    assert '"path":"browser.sign-ins.google.mail-reader"' in audit and '"expand":false' in audit and '"expand":true' in audit
    assert desk.reads == desk.windows == []


def test_a_reader_that_is_alone_is_named_without_the_option_and_the_line_to_take_it_back_has_none(desk, cfg):  # noqa: F811
    folder = saved(cfg)
    got = run(cfg, "expand", "google")
    assert got.exit_code == 0 and got.output.splitlines()[-1] == (
        "Sign-in google now lets calendar-reader open rows, from the next time it is asked. "
        "To take it back: localharness browser expand google --off")
    assert got.output.splitlines()[0] == "calendar-reader reads these pages through sign-in google: calendar.example/calendar"
    assert bg.read_grants(folder)[0].expand and desk.asked == [("Let calendar-reader open rows on these pages?", False)]


def test_turning_it_on_needs_a_terminal_and_a_yes_and_a_sign_in_that_did_not_change_or_is_not_in_use(desk, cfg):  # noqa: F811
    folder = two(cfg)
    desk.there = False
    got = run(cfg, "expand", "google", "--agent", MAIL)
    assert (got.exit_code, got.output) == (
        1, "Letting an agent open rows and read further pages through sign-in google needs you at a terminal, with no pipe on its input or output.\n")
    assert desk.asked == [] and expands(folder) is False
    desk.there, desk.says = True, False
    got = run(cfg, "expand", "google", "--agent", MAIL)
    assert (got.exit_code, got.output.splitlines()[-1]) == (1, "Nothing changed.") and expands(folder) is False
    desk.says = True
    edited = dataclasses.replace(mail(), contacts=("other.example.com",))
    desk.meanwhile = lambda: bg.write_grants(folder, (make_grant(), edited), replace=True)
    got = run(cfg, "expand", "google", "--agent", MAIL)
    assert (got.exit_code, got.output.splitlines()[-1]) == (
        1, "Sign-in google changed while you were reading; nothing was changed. Run the command again.")
    assert bg.read_grant(folder, MAIL) == edited
    desk.meanwhile = lambda: None
    with bg.lock(folder):
        busy = run(cfg, "expand", "google", "--agent", MAIL)
    assert (busy.exit_code, busy.output.splitlines()[-1]) == (
        1, "Sign-in google is in use by a login window or a read; try again when it ends.")
    assert bg.read_grant(folder, MAIL) == edited and not desk.audit.exists()


def test_turning_it_off_needs_no_terminal_and_asks_nothing(desk, cfg):  # noqa: F811
    folder = two(cfg, expand=True)
    desk.there = False
    got = run(cfg, "expand", "google", "--agent", MAIL, "--off")
    assert (got.exit_code, got.output) == (0, "Sign-in google no longer lets mail-reader open rows or read further pages.\n")
    assert desk.asked == [] and [g.expand for g in bg.read_grants(folder)] == [False, False]
    assert '"expand":true' in desk.audit.read_text()


def test_a_second_run_in_either_direction_changes_nothing_and_exits_0(desk, cfg):  # noqa: F811
    folder = two(cfg)
    off = run(cfg, "expand", "google", "--agent", MAIL, "--off")
    assert (off.exit_code, off.output) == (0, "Sign-in google already does not let mail-reader open rows.\n")
    assert not desk.audit.exists() and desk.asked == []
    run(cfg, "expand", "google", "--agent", MAIL)
    written, audit = (folder / "grant.json").read_text(), desk.audit.read_text()
    desk.there = False
    on = run(cfg, "expand", "google", "--agent", MAIL)
    assert (on.exit_code, on.output) == (0, "Sign-in google already lets mail-reader open rows.\n")
    assert (folder / "grant.json").read_text() == written and desk.audit.read_text() == audit and len(desk.asked) == 1


def test_the_help_says_what_the_command_gives():
    helps = " ".join(runner.invoke(browser_cmd.app, ["expand", "--help"], env={"COLUMNS": "400"}).output.replace("│", " ").split())
    assert ("Let a sign-in's agent open one row at a time of a page it has read, with expand_email: in a list of mails that opens "
            "the mail, which may then be marked read; with a list's next pages it can also read, by clicking the list's control for older items. --off takes it back.") in helps
    assert all(option in helps for option in ("--agent", "--off", "--config-dir"))


def test_a_model_s_shell_run_of_the_command_is_refused_in_every_mode_as_withhold_is(ws):  # noqa: F811
    for mode in MODES:
        for command in ("localharness browser expand google --agent mail-reader", "localharness browser expand google --off",
                        "localharness browser withhold google codes"):
            assert shell(make_ctx(ws, mode=mode), command).verdict is Verdict.DENY


@pytest.mark.parametrize("marker", ("1", "private"))
def test_the_cli_refuses_the_command_when_the_agent_started_it(isolated, monkeypatch, marker):  # noqa: F811
    monkeypatch.setenv("LOCALHARNESS_COMMIT", marker)
    monkeypatch.setattr(sys, "argv", ["localharness", "browser", "expand", "google", "--off"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == OWN_CLI_DENY_REASON


# --- what keeps it and what does not -----------------------------------------------------------

def test_withhold_forget_agent_a_renewal_and_an_added_reader_keep_another_readers_permission(desk, cfg):  # noqa: F811
    folder = two(cfg, expand=True)
    desk.meanwhile = lambda: None
    assert run(cfg, "withhold", "google", "links", "--agent", "calendar-reader").exit_code == 0
    assert [g.expand for g in bg.read_grants(folder)] == [False, True]
    assert run(cfg, "withhold", "google", "codes", "--agent", MAIL).exit_code == 0
    assert bg.read_grant(folder, MAIL) == mail(withhold="codes", expand=True)
    assert run(cfg, "login", "google").exit_code == 0
    assert expands(folder) and not expands(folder, "calendar-reader")
    other = dataclasses.replace(mail(), agent="other-reader", sites=("mail.example/other",))
    bg.write_grants(folder, (dataclasses.replace(make_grant(), expand=True), mail()), replace=True)
    got = run(cfg, "login", "google", "--agent", other.agent, "--site", other.sites[0])
    assert got.exit_code == 0, got.output
    assert [(g.agent, g.expand) for g in bg.read_grants(folder)] == [("calendar-reader", True), (MAIL, False), ("other-reader", False)]
    assert run(cfg, "forget", "google", "--agent", MAIL).exit_code == 0
    assert [(g.agent, g.expand) for g in bg.read_grants(folder)] == [("calendar-reader", True), ("other-reader", False)]


def test_a_reader_removed_and_added_again_starts_without_the_permission(desk, cfg):  # noqa: F811
    folder = two(cfg, expand=True)
    assert run(cfg, "forget", "google", "--agent", MAIL).exit_code == 0
    assert add(cfg).exit_code == 0
    assert bg.read_grant(folder, MAIL) == mail() and expands(folder) is False


def test_a_new_sign_in_s_reader_starts_without_the_permission(desk, cfg):  # noqa: F811
    got = run(cfg, "login", "google", "--agent", MAIL, "--site", "mail.example/mail")
    assert got.exit_code == 0, got.output
    assert [g.expand for g in bg.read_grants(desk.folder)] == [False]


# --- the commands the harness prints to make a reader again -----------------------------------

def login_of(line: str) -> list[str]:
    return shlex.split(line)


@pytest.mark.parametrize("permitted", [True, False])
def test_each_place_that_tells_how_to_make_a_reader_again_adds_the_expand_line_only_for_a_reader_that_has_it(desk, cfg, permitted):  # noqa: F811
    note = [THEN] if permitted else []
    line = "a 'b' $c"
    folder = two(cfg, withhold=line, expand=permitted)
    asked = run(cfg, "login", "google", "--agent", MAIL, "--site", "mail.example/other", "--contact", "x.example.com").output.splitlines()
    head, command = asked[0].split(", then: ")
    assert head.endswith("localharness browser forget google --agent mail-reader")
    assert login_of(command) == ["localharness", "browser", "login", "google", "--agent", MAIL, "--site", "mail.example/other",
                                 "--contact", "x.example.com", "--withhold", line] and asked[1:] == note
    forgot = run(cfg, "forget", "google", "--agent", MAIL).output.splitlines()
    assert forgot[0] == "mail-reader no longer reads through sign-in google." and forgot[1].startswith("To put it back: ")
    assert login_of(forgot[1].removeprefix("To put it back: "))[-2:] == ["--withhold", line] and forgot[2:] == note
    bg.write_grants(folder, (make_grant(), mail(withhold=line, expand=permitted)), replace=True)
    whole = run(cfg, "forget", "google").output.splitlines()
    assert whole[0].startswith("Removed sign-in google.") and whole[1].startswith("To make this sign-in again: ")
    assert whole[2].startswith("To make this sign-in again: ") and login_of(whole[2].removeprefix("To make this sign-in again: "))[-2:] == [
        "--withhold", line] and whole[3:] == note
    saved(cfg, dataclasses.replace(mail(withhold=line, expand=permitted), name="mailbox", contacts=("play.example",)))
    moved = add(cfg, site=None).output.splitlines()
    head, command = moved[0].split(", then: ")
    assert head.endswith("localharness browser forget mailbox")
    assert login_of(command)[:6] == ["localharness", "browser", "login", "google", "--agent", MAIL] and moved[1:] == note


@pytest.mark.parametrize("permitted", [True, False])
def test_the_line_for_a_reader_that_is_alone_on_its_sign_in_adds_the_expand_line_too(desk, cfg, permitted):  # noqa: F811
    saved(cfg, dataclasses.replace(make_grant(), expand=permitted))
    got = run(cfg, "login", "google", "--agent", "calendar-reader", "--site", "calendar.example/other")
    assert got.output.splitlines()[0].endswith("To change it: localharness browser forget google, then sign in again.")
    assert got.output.splitlines()[1:] == (["Then, to let it open rows and read further pages again: localharness browser expand google --agent calendar-reader"]
                                           if permitted else [])


# --- where the permission is shown -------------------------------------------------------------

def test_the_doctor_row_the_grant_page_and_the_audit_summary_show_it(rows, desk, cfg):  # noqa: F811
    folder = two(cfg, withhold="codes")
    assert rows()[0].detail.count("opens rows") == 0 and rows()[1].detail.count("opens rows") == 0
    assert run(cfg, "expand", "google", "--agent", MAIL).exit_code == 0
    first, second = rows()
    assert "opens rows" not in first.detail and f"{MAIL} reads mail.example/mail, withholding, opens rows;" in second.detail
    rows.ctx.config.site_entries = {"mail.example": object()}
    assert f"{MAIL} reads mail.example/mail, withholding, opens rows and pages;" in rows()[1].detail
    asked = {"agent": MAIL, "sites": ["mail.example/mail"], "contacts": [], "withhold": "codes", "expand": True}
    assert browser_cmd._summary(bg.read_grant(folder, MAIL)) == asked
    shown = [line.strip() for line in browser_cmd.EXPANDS.splitlines()]
    page = browser_cmd._grant_page(bg.read_grants(folder))
    assert all(line.replace("&", "&amp;") in page for line in shown) and page.count("opens rows of its pages") == 1
    assert "opens rows and reads further list pages" not in page and "opens rows" not in browser_cmd._grant_page((mail(),))
    paged = browser_cmd._grant_page(bg.read_grants(folder), paged=frozenset({"mail.example"}))
    assert paged.count("opens rows and reads further list pages") == 1 and "opens rows of its pages" not in paged
    assert shown == [q.strip() for q in QUESTION[2:5] + QUESTION[-1:]] and browser_cmd.ALLOWS == "open rows and read further pages"


def test_a_printed_login_command_still_splits_into_its_own_arguments_and_the_permission_is_on_the_line_under_it():
    line = "codes; it's \"mine\" & more"
    grant = bg.Grant("google", "mail-reader", ("mail.example/mail",), ("static.example",), "", "/usr/bin/chromium",
                     "2026-01-01T00:00:00Z", line, True)
    login, then = (browser_cmd._relogin(grant) + browser_cmd._then(grant)).split("\n")
    assert shlex.split(login) == ["localharness", "browser", "login", "google", "--agent", "mail-reader", "--site",
                                  "mail.example/mail", "--contact", "static.example", "--withhold", line]
    assert then == THEN and shlex.split(then.split(": ", 1)[1]) == ["localharness", "browser", "expand", "google", "--agent", "mail-reader"]
    assert browser_cmd._then(dataclasses.replace(grant, expand=False)) == ""


def asked(cfg, config: str | None, **fields) -> list[str]:  # noqa: F811
    folder = bg.folder(cfg, "google")
    bg.make_private(folder)
    bg.write_grants(folder, (make_grant(), mail(**fields)), replace=True)
    if config is not None:
        (cfg / "config.yaml").write_text(config)
    return run(cfg, "expand", "google", "--agent", MAIL).output.splitlines()[:-1]


def test_the_question_says_the_config_has_no_entry_for_the_hosts_when_none_of_them_has_one(desk, cfg):  # noqa: F811
    assert asked(cfg, None) == QUESTION
    wrong = ENTRY.replace("mail.example", "other.example")
    assert asked(cfg, wrong, sites=("mail.example/mail", "news.example/n"))[-2:] == [
        "  it cannot read further pages of a list: your config has no entry for mail.example, news.example, "
        "which would name the list's control for older items", QUESTION[-1]]


PAGING = ('  it can also read the next pages of a list at mail.example by clicking the button your config names there, "Older", which does '
          "what that button does on the site; which pages it reads is its choice, and text on a page can ask it to")
PAGING_LAST = ("  at most 5 times each time the agent is asked to open a row and 5 times to read a page, clicking that control at most 50 times "
               "in all, and you are not asked for each one")


def test_the_question_names_the_button_of_each_host_with_an_entry_and_the_counts_of_pages_and_clicks(desk, cfg):  # noqa: F811
    assert asked(cfg, ENTRY) == [*QUESTION[:-2], PAGING, PAGING_LAST]
    assert asked(cfg, ENTRY.replace("mail.example", "other.example"), sites=("mail.example/mail", "other.example/x"))[-2:] == [
        '  it can also read the next pages of a list at other.example by clicking the button your config names there, "Older", which does '
        "what that button does on the site; which pages it reads is its choice, and text on a page can ask it to", PAGING_LAST]


def test_a_browser_section_that_is_not_valid_says_so_and_never_says_there_is_no_entry(desk, cfg):  # noqa: F811
    got = asked(cfg, INVALID)
    assert got == [*QUESTION[:-2], INVALID_LINE, QUESTION[-1]] and not any("no entry" in line for line in got)
    assert desk.asked == [(ASK, False)]


def test_with_an_entry_for_one_of_its_hosts_the_prompt_and_the_confirmation_say_pages_too(desk, cfg):  # noqa: F811
    folder = two(cfg)
    (cfg / "config.yaml").write_text(ENTRY)
    got = run(cfg, "expand", "google", "--agent", MAIL)
    assert got.exit_code == 0 and got.output.splitlines()[-1] == GRANTED_PAGED and desk.asked == [(ASK_PAGED, False)]
    assert run(cfg, "expand", "google", "--agent", MAIL).output == "Sign-in google already lets mail-reader open rows and read further pages.\n"
    assert expands(folder)
