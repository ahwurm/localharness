"""One sign-in, several readers: the grant as a list, each reader held to its own pages, a lapse told once, and the commands that add and remove a reader."""
from __future__ import annotations

import dataclasses
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.cli import browser_cmd
from localharness.core.bus import EventBus
from localharness.core.filelock import LockHeld
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin import browser_plugin, browser_signin
from localharness.tools.builtin.browser_signin import AccountReadTool, Outcome
from tests.unit.test_browser_signin import (  # noqa: F401  (cfg and world are fixtures)
    COOKIE, SIGNED_OUT, URL, browser_file, cfg, make_grant, playwright_there, read, runner, saved, world)

MAIL, INBOX = "mail-reader", "https://mail.example/mail"
LAPSED = Outcome("lapsed", place=SIGNED_OUT)
SAID = ('Before mail-reader sees a page, the model it runs on reads it and the harness withholds the lines or rows that hold: '
        '"{line}". A model\'s judgment misses sometimes.')
NO_FILE = f"There is no agent {MAIL} yet. Write {{path}}; the sign-in works once it exists."


def mail(**fields) -> bg.Grant:
    return dataclasses.replace(make_grant(), **{"agent": MAIL, "sites": ("mail.example/mail",), "contacts": (), **fields})


def two(cfg, **fields):  # noqa: F811
    """A sign-in with a calendar reader and a mail reader, as two logins would leave it."""
    folder = bg.folder(cfg, "google")
    bg.make_private(folder)
    bg.write_grants(folder, (make_grant(), mail(**fields)))
    return folder


def raw(folder: Path, change) -> None:
    d = json.loads((folder / "grant.json").read_text())
    change(d)
    (folder / "grant.json").write_text(json.dumps(d))


# --- the grant as a list of readers ----------------------------------------------------------

def test_a_grant_holds_its_readers_and_one_in_todays_shape_reads_as_its_one(cfg):  # noqa: F811
    folder = two(cfg, withhold="codes")
    assert bg.read_grants(folder) == (make_grant(), mail(withhold="codes")) == tuple(bg.grants(cfg))
    assert bg.read_grant(folder, MAIL) == bg.for_agent(cfg, MAIL) == mail(withhold="codes") and bg.read_grant(folder, "other") is None
    assert json.loads((folder / "grant.json").read_text())["readers"][1] == {
        "agent": MAIL, "sites": ["mail.example/mail"], "contacts": [], "signed_out": SIGNED_OUT, "withhold": "codes", "expand": False, "places": [], "review": False}
    with pytest.raises(FileExistsError):
        bg.write_grants(folder, (make_grant(),))
    first = make_grant()
    flat = {"name": first.name, "agent": first.agent, "sites": list(first.sites), "contacts": list(first.contacts),
            "signed_out": first.signed_out, "browser": first.browser, "created": first.created}
    (folder / "grant.json").write_text(json.dumps(flat))
    assert bg.read_grants(folder) == (first,)
    (folder / "grant.json").write_text(json.dumps({**flat, "readers": json.loads(json.dumps([dataclasses.asdict(mail())]))}))
    assert [g.agent for g in bg.read_grants(folder)] == [MAIL]


@pytest.mark.parametrize("change", [
    lambda d: d["readers"][1].update(agent="calendar-reader"),
    lambda d: d["readers"][1].update(sites=["not a site"]),
    lambda d: d["readers"][1].update(agent="orchestrator"),
    lambda d: d.update(readers=[]),
    lambda d: d.update(readers=[{**d["readers"][0], "agent": f"reader-{n}"} for n in range(9)]),
    lambda d: d.update(readers=[], **d["readers"][0]),
    lambda d: d.update(readers={"agent": "calendar-reader"}),
    lambda d: d.update(name="other"),
])
def test_a_file_that_does_not_pass_reads_as_no_grant_for_any_of_its_readers(cfg, change):  # noqa: F811
    folder = two(cfg)
    raw(folder, change)
    assert bg.read_grants(folder) == () and bg.read_grant(folder, "calendar-reader") is None and bg.for_agent(cfg, MAIL) is None


def test_an_agent_two_sign_ins_name_gets_no_tool(cfg):  # noqa: F811
    saved(cfg)
    saved(cfg, make_grant(name="second"))
    assert bg.for_agent(cfg, "calendar-reader") is None and len(bg.grants(cfg)) == 2


# --- each reader's tool ----------------------------------------------------------------------

@pytest.fixture
def pair(monkeypatch, cfg):  # noqa: F811
    folder = two(cfg, withhold="codes")
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path))
    sent, seen, answers = [], [], {}

    async def publish(event):
        sent.append(event)

    async def read(grant, url, profile, sandbox=True, deadline=float("inf"), step=None):
        seen.append((grant.agent, sorted(grant.hosts), url))
        return answers.get(grant.agent, Outcome("ok", f"{grant.agent}'s page"))

    monkeypatch.setattr(browser_signin, "read_through", read)
    tools = {agent: AccountReadTool(cfg, "google", agent, publish) for agent in ("calendar-reader", MAIL)}
    return SimpleNamespace(folder=folder, calendar=tools["calendar-reader"], mail=tools[MAIL], sent=sent, seen=seen, answers=answers)


async def test_each_reader_reads_its_own_pages_through_its_own_hosts_and_is_refused_the_others(pair):
    assert "calendar-reader's page" in (await pair.calendar.run(url=URL)).output
    assert pair.seen == [("calendar-reader", ["calendar.example", "static.example"], URL)]
    assert (await pair.calendar.run(url=INBOX)).error == "account_read reads only: calendar.example/calendar (a plain address, no ? or #)."
    assert (await pair.mail.run(url=URL)).error == "account_read reads only: mail.example/mail (a plain address, no ? or #)."
    assert len(pair.seen) == 1 and [e.agent for e in pair.sent] == ["calendar-reader", "calendar-reader", MAIL]
    theirs, mine = pair.calendar.info().description, pair.mail.info().description
    assert "calendar.example/calendar" in theirs and "mail.example" not in theirs and "withheld" not in theirs
    assert "mail.example/mail" in mine and "calendar" not in mine and "say in your reply how many were withheld" in mine


async def test_a_redirect_to_another_readers_pages_returns_nothing(world):  # noqa: F811
    world.listed.add("mail.example")
    world.redirects[URL] = ["https://mail.example/mail/a/0"]
    assert await read(make_grant()) == Outcome("failed", place="mail.example/mail")
    world.redirects["https://mail.example/mail"] = ["https://mail.example/mail/a/0"]
    assert (await read(mail(), "https://mail.example/mail")).kind == "ok"


async def test_a_reader_that_was_removed_and_one_whose_grant_no_longer_reads_get_the_same_line(pair, cfg):  # noqa: F811
    gone = "Sign-in google is not available to read. Do not retry; tell the person."
    bg.write_grants(pair.folder, (make_grant(),), replace=True)
    assert (await pair.mail.run(url=INBOX)).error == gone and bg.for_agent(cfg, MAIL) is None
    (pair.folder / "grant.json").write_text("{")
    assert (await pair.calendar.run(url=URL)).error == gone and bg.for_agent(cfg, "calendar-reader") is None and pair.seen == []


async def test_one_lapse_of_the_account_is_told_once_whichever_reader_meets_it(pair):
    async def calendar():
        await pair.calendar.run(url=URL)

    async def inbox():
        await pair.mail.run(url=INBOX)

    (pair.folder / "last.json").write_text(json.dumps({"decided": {"outcome": "lapsed", "at": bg.now()}}))
    (pair.folder / "last-ghost.json").write_text(json.dumps({"decided": {"outcome": "lapsed", "at": bg.now()}}))
    assert bg.read_last(pair.folder, "calendar-reader") == {} and not bg.lapsed(pair.folder)
    pair.answers["calendar-reader"] = LAPSED
    await calendar()
    pair.answers[MAIL] = LAPSED
    await inbox()
    del pair.answers["calendar-reader"]
    await calendar()
    await inbox()
    for agent in ("calendar-reader", MAIL):
        bg.record(pair.folder, agent, "ok")
    await inbox()
    assert [(e.agent, e.outcome, e.first_lapse) for e in pair.sent] == [
        ("calendar-reader", "lapsed", True), (MAIL, "lapsed", False), ("calendar-reader", "ok", False), (MAIL, "lapsed", False),
        (MAIL, "lapsed", True)]
    assert sorted(p.name for p in pair.folder.glob("last-*.json")) == ["last-calendar-reader.json", "last-ghost.json", "last-mail-reader.json"]
    assert bg.read_last(pair.folder, "calendar-reader")["decided"]["outcome"] == "ok"


# --- doctor ----------------------------------------------------------------------------------

@pytest.fixture
def rows(monkeypatch, cfg):  # noqa: F811
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path))
    (cfg / "agents").mkdir(parents=True)
    for agent in ("calendar-reader", MAIL):
        (cfg / "agents" / f"{agent}.yaml").write_text(f"name: {agent}\n")
    ctx = SimpleNamespace(paths=SimpleNamespace(global_config_dir=cfg, workspace=None), config=SimpleNamespace(site_entries={}))
    read = lambda: browser_plugin._sign_in_rows(ctx)  # noqa: E731
    read.ctx = ctx
    return read


def test_doctor_shows_each_reader_with_its_own_last_result_and_the_sign_ins_own_hints_once(rows, cfg):  # noqa: F811
    folder = two(cfg, withhold="codes")
    bg.record(folder, "calendar-reader", "lapsed")
    bg.record(folder, MAIL, "ok", None, (3, 52))
    folder.chmod(0o755)
    first, second = rows()
    assert first.name == second.name == "sign-in google" and (first.status, second.status) == ("warn", "pass")
    assert first.detail == "calendar-reader reads calendar.example/calendar (+1 hosts); lapsed just now"
    assert first.hint == f"localharness browser login google; open to other accounts; run chmod -R go-rwx {folder}"
    assert second.detail == f"{MAIL} reads mail.example/mail, withholding; ok just now, last read withheld 3 of 52 items" and second.hint == ""


def test_doctor_shows_a_sign_in_whose_grant_cannot_be_read_and_quotes_a_folder_whose_name_is_not_one(rows, cfg):  # noqa: F811
    folder = two(cfg)
    (folder / "grant.json").write_text("{")
    odd = bg.root(cfg) / "not a name\x1b[31m"
    odd.mkdir()
    (odd / "grant.json").write_text("{")
    (bg.root(cfg) / "empty").mkdir()
    named, quoted = rows()
    assert (named.name, named.status, named.detail) == ("sign-in google", "warn", "its grant cannot be read")
    assert named.hint == ("to drop one reader: localharness browser forget google --agent <agent>; "
                          "to remove the sign-in: localharness browser forget google")
    assert quoted.name == f"sign-in folder {str(odd)!r}" and "\x1b" not in quoted.name and quoted.hint == ""


# --- login: adding a reader ------------------------------------------------------------------

@pytest.fixture
def desk(monkeypatch, tmp_path, cfg):  # noqa: F811
    """A person at a terminal who answers the one question, a browser that starts, and reads that answer what `answers` holds for an address."""
    chrome, folder = browser_file(tmp_path, "bin", "chrome"), bg.folder(cfg, "google")
    d = SimpleNamespace(folder=folder, audit=tmp_path / "audit.jsonl", says=True, asked=[], meanwhile=lambda: None, reads=[],
                        windows=[], answers={}, signed_out=Outcome("failed", place=SIGNED_OUT), there=True, trusted=None)

    def held() -> bool:
        try:
            bg.lock(folder).close()
        except LockHeld:
            return True
        except FileNotFoundError:
            pass
        return False

    def trusted_browser(path, config_dir):
        if d.trusted:
            raise bg.BrowserRefused(d.trusted)
        return Path(path or chrome)

    async def read_through(grant, url, profile, sandbox=True, deadline=float("inf")):
        own = Path(profile).parent == folder
        d.reads.append((grant.agent, url, own, held()))
        answer = d.answers.get(url, Outcome("ok", "t")) if own else d.signed_out
        answer = answer.pop(0) if isinstance(answer, list) else answer
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def run(argv, **kw):
        d.windows.append(SimpleNamespace(argv=argv, page=(folder / "grant.html").read_text(), held=held()))
        return SimpleNamespace(returncode=0)

    def confirm(text, **kw):
        d.asked.append((text, held()))
        d.meanwhile()
        return d.says

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(bg, "trusted_browser", trusted_browser)
    monkeypatch.setattr(browser_cmd, "_settings", lambda config_dir: SimpleNamespace(executable_path="", sandbox=True))
    monkeypatch.setattr(browser_cmd, "audit_bus", lambda config_dir: EventBus(persist_path=d.audit))
    monkeypatch.setattr("localharness.cli.workspace.resolve_workspace_layer", lambda *a, **k: None)
    monkeypatch.setattr("localharness.cli.workspace.local_operator", lambda no_input: d.there)
    monkeypatch.setattr(browser_cmd, "read_through", read_through)
    monkeypatch.setattr(browser_cmd.subprocess, "run", run)
    monkeypatch.setattr(browser_cmd.typer, "confirm", confirm)
    return d


def run(cfg, *args):  # noqa: F811
    return runner.invoke(browser_cmd.app, [*args, "--config-dir", str(cfg)])


def add(cfg, *extra, site="mail.example/mail"):  # noqa: F811
    return run(cfg, "login", "google", "--agent", MAIL, *(("--site", site) if site else ()), *extra)


def test_a_reader_whose_pages_read_at_once_is_added_after_one_question_with_no_window(desk, cfg):  # noqa: F811
    folder = saved(cfg)
    (folder / "profile").mkdir()
    (folder / "profile" / "Cookies").write_text(COOKIE)
    (folder / "last-mail-reader.json").write_text(json.dumps({"decided": {"outcome": "lapsed", "at": bg.now()}}))
    got = add(cfg, "--withhold", "sign-in codes")
    assert got.exit_code == 0, got.output
    assert got.output.splitlines() == [
        "Sign-in google is read by: calendar-reader (calendar.example/calendar).",
        "mail-reader would read as you, at any time, without asking: mail.example/mail",
        "  hosts those pages may contact: none",
        '  withheld before it sees a page: "sign-in codes"',
        "mail-reader can now read mail.example/mail through sign-in google. What it reads goes to the agent that asked, which can use the web.",
        SAID.format(line="sign-in codes"), NO_FILE.format(path=cfg / "agents" / "mail-reader.yaml")]
    assert desk.asked == [("Let mail-reader read these pages through sign-in google?", False)]
    assert desk.reads == [(MAIL, INBOX, False, False), (MAIL, INBOX, True, True)] and desk.windows == []
    assert sorted(p.name for p in (folder / "profile").iterdir()) == ["Cookies"] and (folder / "profile" / "Cookies").read_text() == COOKIE
    assert bg.read_grants(folder) == (make_grant(), mail(withhold="sign-in codes"))
    last = bg.read_last(folder, MAIL)
    assert last["decided"]["outcome"] == "ok" and last["refused"] == [] and bg.read_last(folder, "calendar-reader") == {}
    assert '"path":"browser.sign-ins.google.mail-reader"' in desk.audit.read_text()


def test_a_sign_in_in_todays_shape_gains_a_reader_and_reads_as_both(desk, cfg):  # noqa: F811
    first, folder = make_grant(), bg.folder(cfg, "google")
    bg.make_private(folder)
    (folder / "grant.json").write_text(json.dumps({
        "name": "google", "agent": first.agent, "sites": list(first.sites), "contacts": list(first.contacts),
        "signed_out": first.signed_out, "browser": first.browser, "created": first.created}))
    assert add(cfg).exit_code == 0 and bg.read_grants(folder) == (first, mail())


def test_a_site_the_profile_has_not_opened_gets_the_window_and_is_added_when_it_then_reads(desk, cfg):  # noqa: F811
    folder = saved(cfg)
    desk.answers[INBOX] = [LAPSED, Outcome("ok", "t", refused=("play.example",))]
    got = add(cfg)
    assert got.exit_code == 0, got.output
    assert ("Sign-in google has not opened mail.example yet. Open it in the window, then close the window. "
            "If it asks you to sign in, do.") in got.output.splitlines()
    assert ("If it was incomplete, remove this reader (localharness browser forget google --agent mail-reader) and add it again "
            "with the ones you recognise as --contact.") in got.output
    (window,) = desk.windows
    assert window.held and f"--user-data-dir={folder / 'profile'}" in window.argv and not (folder / "grant.html").exists()
    assert ("Sign-in google is also read by: calendar-reader (calendar.example/calendar). Closing this window ends the visit. "
            "mail-reader is added only if its pages then read.") in window.page
    assert '<a href="https://mail.example/mail">Open mail.example</a>' in window.page and window.page.count("<a ") == 1
    assert "The agent mail-reader will be able to read these pages" in window.page and "The agent calendar-reader" not in window.page
    assert [r[2:] for r in desk.reads] == [(False, False), (True, True), (True, True)] and len(bg.read_grants(folder)) == 2


@pytest.mark.parametrize("first, windows, tail", [
    ([LAPSED, LAPSED], 1, "Reader not added; nothing was granted. Run the same command again."),
    ([Outcome("failed", place="elsewhere.example.com/x")], 0, "Reader not added; nothing was granted. Run the same command again."),
    ([Outcome("failed")], 0, "Reader not added; nothing was granted. Run the same command again."),
    ([Outcome("failed", status=503)], 0, "Reader not added; nothing was granted. Run the same command again."),
    ([Outcome("in-use")], 0, "Reader not added; nothing was granted. Run the same command again."),
])
def test_a_reader_whose_pages_do_not_read_is_not_added_and_a_window_opens_only_for_a_site_not_yet_opened(desk, cfg, first, windows, tail):  # noqa: F811
    folder = saved(cfg)
    bg.record(folder, "calendar-reader", "ok")
    before = (folder / "grant.json").read_text(), (folder / "last-calendar-reader.json").read_text()
    desk.answers[INBOX] = first
    got = add(cfg)
    assert (got.exit_code, got.output.splitlines()[-1]) == (2, tail) and len(desk.windows) == windows
    assert before == ((folder / "grant.json").read_text(), (folder / "last-calendar-reader.json").read_text())
    assert not (folder / "last-mail-reader.json").exists() and not desk.audit.exists()
    bg.lock(folder).close()


def test_a_reader_not_added_says_how_its_check_read_ended(desk, cfg):  # noqa: F811
    saved(cfg)
    desk.answers[INBOX] = [Outcome("failed", status=503)]
    got = add(cfg)
    assert "The check read of mail.example ended: the site answered HTTP 503." in got.output.splitlines()
    assert "Sign in until" not in got.output
    desk.answers[INBOX] = [LAPSED, LAPSED]
    assert "Sign in until the page you want is on the screen, then close the window." in add(cfg).output.splitlines()


def test_with_no_screen_a_reader_that_reads_at_once_is_added_and_one_that_needs_the_window_is_not(desk, cfg, monkeypatch):  # noqa: F811
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(browser_cmd.sys, "platform", "linux")
    folder = saved(cfg)
    desk.answers[INBOX] = [LAPSED]
    got = add(cfg)
    assert (got.exit_code, got.output.splitlines()[-1]) == (
        2, "Sign-in google has not opened mail.example yet, and opening it needs a screen on this machine; there is none. "
           "Nothing was granted.")
    assert desk.windows == [] and len(bg.read_grants(folder)) == 1
    desk.answers.clear()
    assert add(cfg).exit_code == 0 and len(bg.read_grants(folder)) == 2
    assert run(cfg, "login", "google").output == "Signing in needs a screen on this machine; there is none.\n"


def refused(desk, cfg, *extra, site="mail.example/mail"):  # noqa: F811
    folder = bg.folder(cfg, "google")
    before = (folder / "grant.json").read_text()
    got = add(cfg, *extra, site=site)
    assert before == (folder / "grant.json").read_text() and desk.windows == [] and not desk.audit.exists()
    return got.exit_code, got.output.splitlines()[-1]


def test_an_add_is_refused_with_its_line_and_nothing_touched(desk, cfg, monkeypatch):  # noqa: F811
    folder = saved(cfg)
    assert refused(desk, cfg, site=None) == (1, "To let mail-reader read through sign-in google, give --site.")
    desk.there = False
    alone = "Letting another agent read through sign-in google needs you at a terminal, with no pipe on its input or output."
    assert refused(desk, cfg) == (1, alone)
    monkeypatch.undo()
    playwright_there(monkeypatch)
    monkeypatch.setattr("localharness.cli.workspace._stdin_is_a_terminal", lambda: True)
    monkeypatch.setattr("localharness.cli.workspace._stdout_is_a_terminal", lambda: True)
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    assert add(cfg).output.splitlines()[-1] == alone and len(bg.read_grants(folder)) == 1 and desk.reads == desk.asked == []


def test_an_add_stops_before_its_question_for_a_browser_that_does_not_pass_or_a_site_that_cannot_be_reached(desk, cfg):  # noqa: F811
    saved(cfg)
    desk.trusted = "/b/chrome is not a browser binary."
    assert refused(desk, cfg) == (1, "/b/chrome is not a browser binary.") and desk.reads == desk.asked == []
    desk.trusted = None
    desk.signed_out = Outcome("failed")
    assert refused(desk, cfg) == (1, "Could not load mail.example to see where it sends a signed-out visitor. Check the network, "
                                     "then run the same command again.") and desk.asked == []
    desk.signed_out = bg.BrowserRefused("/b/chrome could not start.")
    assert refused(desk, cfg) == (1, "/b/chrome could not start.") and desk.asked == []


def test_a_no_a_grant_that_changed_meanwhile_and_a_ninth_reader_add_nothing(desk, cfg):  # noqa: F811
    folder = saved(cfg)
    desk.says = False
    assert refused(desk, cfg) == (1, "Nothing was granted.") and desk.reads == [(MAIL, INBOX, False, False)]
    desk.says = True
    desk.meanwhile = lambda: bg.write_grants(folder, (make_grant(contacts=("other.example.com",)),), replace=True)
    got = add(cfg)
    assert (got.exit_code, got.output.splitlines()[-1]) == (
        1, "Sign-in google changed while you were reading; nothing was granted. Run the command again.")
    assert [g.agent for g in bg.read_grants(folder)] == ["calendar-reader"] and len(desk.reads) == 2
    desk.meanwhile = lambda: None
    bg.write_grants(folder, [dataclasses.replace(make_grant(), agent=f"reader-{n}") for n in range(8)], replace=True)
    assert refused(desk, cfg) == (1, "A sign-in has at most 8 readers.")


def test_an_agent_that_reads_another_sign_in_is_refused_with_the_two_commands_that_move_it(desk, cfg):  # noqa: F811
    saved(cfg)
    line = "a 'b' $c"
    saved(cfg, dataclasses.replace(mail(withhold=line), name="mailbox", contacts=("play.example",)))
    got = add(cfg, site=None)
    head, command = got.output.strip().split(", then: ")
    assert got.exit_code == 1 and head == ("Agent mail-reader already reads through sign-in mailbox; one agent has one sign-in. "
                                           "To move it here: localharness browser forget mailbox")
    assert shlex.split(command) == ["localharness", "browser", "login", "google", "--agent", MAIL, "--site", "mail.example/mail",
                                    "--contact", "play.example", "--withhold", line]
    typed = add(cfg, "--withhold", "", site="mail.example/mail/a").output.strip().split(", then: ")[1]
    assert shlex.split(typed) == ["localharness", "browser", "login", "google", "--agent", MAIL, "--site", "mail.example/mail/a",
                                  "--contact", "play.example"]
    bg.write_grants(bg.folder(cfg, "mailbox"), (make_grant(name="mailbox", agent="other"), dataclasses.replace(mail(), name="mailbox")),
                    replace=True)
    assert "localharness browser forget mailbox --agent mail-reader, then: " in add(cfg).output
    assert desk.reads == desk.asked == [] and len(bg.read_grants(bg.folder(cfg, "google"))) == 1


@pytest.mark.parametrize("new, other, said", [
    (("example.com/",), ("example.com/calendar",), "mail-reader could read calendar-reader's pages too: example.com/ holds example.com/calendar."),
    (("example.com/a",), ("example.com/a",), "mail-reader could read calendar-reader's pages too: example.com/a holds example.com/a."),
    (("example.com/mail",), ("example.com/",), "calendar-reader already reads these pages: example.com/ holds example.com/mail."),
    (("example.com/mail", "other.example.com/"), ("example.com/calendar",), "Its pages can connect to example.com, where calendar-reader reads."),
    (("example.com/mailbox",), ("example.com/mail",), "Its pages can connect to example.com, where calendar-reader reads."),
    (("mail.example.com/",), ("example.com/",), None),
])
def test_the_question_says_the_strongest_true_thing_about_a_reader_on_the_same_host(new, other, said):
    theirs = make_grant(sites=other, contacts=("shared.example.net",))
    assert browser_cmd._meets(mail(sites=new, contacts=("shared.example.net",)), theirs) == said
    if said and "could read" in said:
        assert browser_cmd._meets(mail(sites=new), dataclasses.replace(theirs, withhold="codes")) == (
            f"{said} What is withheld from calendar-reader is not withheld from it.")


def test_the_question_names_a_contact_host_another_reader_reads_and_shows_hosts_and_no_line(desk, cfg):  # noqa: F811
    saved(cfg)
    desk.says = False
    got = add(cfg, "--contact", "calendar.example", "--contact", "play.example")
    assert got.output.splitlines()[2:5] == ["  hosts those pages may contact: calendar.example, play.example",
                                            "  withheld before it sees a page: nothing",
                                            "Its pages can connect to calendar.example, where calendar-reader reads."]


# --- login: a sign-in with several readers ---------------------------------------------------

def test_the_name_alone_renews_every_reader_with_a_link_each(desk, cfg):  # noqa: F811
    folder = two(cfg, withhold="codes")
    bg.record(folder, MAIL, "lapsed")
    got = run(cfg, "login", "google")
    assert got.exit_code == 0, got.output
    assert got.output.splitlines() == [
        "Waiting for you to sign in to calendar.example in the window that opened. Closing it without signing in cancels.",
        "Signed in. calendar-reader can now read calendar.example/calendar. What it reads goes to the agent that asked, which can use the web.",
        f"There is no agent calendar-reader yet. Write {cfg / 'agents' / 'calendar-reader.yaml'}; the sign-in works once it exists.",
        "Signed in. mail-reader can now read mail.example/mail. What it reads goes to the agent that asked, which can use the web.",
        SAID.format(line="codes"), NO_FILE.format(path=cfg / "agents" / "mail-reader.yaml")]
    (window,) = desk.windows
    assert window.held and window.page.count("<a ") == 2 and 'href="https://mail.example/mail">Sign in at mail.example</a>' in window.page
    assert "Closing it without signing in cancels. Open each link once.</p>" in window.page
    assert [r[:2] for r in desk.reads] == [("calendar-reader", "https://calendar.example/calendar"), (MAIL, INBOX)]
    assert [bg.read_last(folder, a)["decided"]["outcome"] for a in ("calendar-reader", MAIL)] == ["ok", "ok"] and not bg.lapsed(folder)
    audit = desk.audit.read_text()
    assert '"path":"browser.sign-ins.google.calendar-reader"' in audit and '"path":"browser.sign-ins.google.mail-reader"' in audit
    assert bg.read_grants(folder) == (make_grant(), mail(withhold="codes"))


def test_a_renewal_renews_the_readers_that_read_and_names_the_one_that_does_not(desk, cfg):  # noqa: F811
    folder = two(cfg)
    bg.record(folder, MAIL, "lapsed", ("old.example.com",))
    desk.answers[INBOX] = Outcome("failed", status=503)
    got = run(cfg, "login", "google")
    assert got.exit_code == 0, got.output
    assert got.output.splitlines()[-1] == ("mail-reader could not read mail.example/mail. Run the same command again, or to drop it: "
                                           "localharness browser forget google --agent mail-reader")
    assert "Signed in. calendar-reader can now read calendar.example/calendar." in got.output and "Signed in. mail-reader" not in got.output
    assert bg.read_last(folder, "calendar-reader")["decided"]["outcome"] == "ok"
    assert list(bg.read_last(folder, MAIL)) == ["attempt"] and bg.read_last(folder, MAIL)["attempt"]["outcome"] == "failed"
    assert not bg.lapsed(folder) and "browser.sign-ins.google.mail-reader" not in desk.audit.read_text()
    desk.answers["https://calendar.example/calendar"] = LAPSED
    before = (folder / "last-calendar-reader.json").read_text()
    none = run(cfg, "login", "google")
    assert (none.exit_code, none.output.splitlines()[-1]) == (2, "Sign-in not renewed. Run the same command again to retry.")
    assert "could not read" not in none.output and before == (folder / "last-calendar-reader.json").read_text()


def test_a_refusal_says_the_fact_and_then_the_commands_that_do_what_was_asked(desk, cfg):  # noqa: F811
    folder = two(cfg, withhold="codes")
    several = "Sign-in google has 2 readers: calendar-reader, mail-reader. Say which with --agent, or name a new agent to add one.\n"
    assert run(cfg, "login", "google", "--site", "mail.example/other").output == several
    assert run(cfg, "login", "google", "--withhold", "x").output == several
    assert run(cfg, "login", "google", "--agent", MAIL, "--site", "mail.example/other").output == (
        "sign-in google reads mail.example/mail; you asked for mail.example/other. To change it: localharness browser forget google "
        "--agent mail-reader, then: localharness browser login google --agent mail-reader --site mail.example/other --withhold codes\n")
    assert run(cfg, "login", "google", "--agent", MAIL, "--withhold", "a b").output == (
        "sign-in google withholds \"codes\"; you asked for \"a b\". To change it: localharness browser withhold google --agent mail-reader 'a b'\n")
    bg.write_grants(folder, (make_grant(),), replace=True)
    assert run(cfg, "login", "google", "--site", "mail.example/mail").output == (
        "sign-in google reads calendar.example/calendar; you asked for mail.example/mail. To let another agent read these pages: "
        "localharness browser login google --agent <name> --site mail.example/mail. To change it: localharness browser forget google, "
        "then sign in again.\n")
    assert desk.reads == desk.windows == [] and bg.read_grants(folder) == (make_grant(),)


# --- forget and withhold, by reader ----------------------------------------------------------

def test_forget_with_an_agent_removes_that_reader_and_prints_the_command_that_puts_it_back(desk, cfg):  # noqa: F811
    folder = two(cfg, withhold="it's $mine")
    (folder / "profile").mkdir()
    for agent in ("calendar-reader", MAIL):
        bg.record(folder, agent, "ok")
    got = run(cfg, "forget", "google", "--agent", MAIL)
    said, command = got.output.splitlines()
    assert got.exit_code == 0 and said == "mail-reader no longer reads through sign-in google." and command.startswith("To put it back: ")
    assert shlex.split(command.removeprefix("To put it back: ")) == [
        "localharness", "browser", "login", "google", "--agent", MAIL, "--site", "mail.example/mail", "--withhold", "it's $mine"]
    assert bg.read_grants(folder) == (make_grant(),) and (folder / "profile").is_dir()
    assert sorted(p.name for p in folder.glob("last-*.json")) == ["last-calendar-reader.json", "last-mail-reader.json"]
    audit = desk.audit.read_text()
    assert '"path":"browser.sign-ins.google.mail-reader"' in audit and '"after_value":null' in audit
    only = "calendar-reader is the only reader of sign-in google. To remove the sign-in: localharness browser forget google\n"
    assert run(cfg, "forget", "google", "--agent", "calendar-reader").output == only
    assert run(cfg, "forget", "google", "--agent", MAIL).output == "mail-reader is not a reader of sign-in google: calendar-reader.\n"
    assert bg.read_grants(folder) == (make_grant(),)


def test_forget_with_an_agent_works_on_the_file_as_written(desk, cfg):  # noqa: F811
    cannot = ("Sign-in google has a grant that cannot be read. To drop one reader: localharness browser forget google --agent <agent>. "
              "To remove the sign-in: localharness browser forget google")
    folder = two(cfg)
    raw(folder, lambda d: d["readers"].extend([{**d["readers"][1], "sites": ["bad; rm -rf\n\x1b[31m"]}, {"agent": "Not A Name"}]))
    assert bg.read_grants(folder) == ()
    got = run(cfg, "forget", "google", "--agent", MAIL)
    assert got.output.splitlines() == ["mail-reader no longer reads through sign-in google.", cannot] and "rm -rf" not in got.output
    assert [r["agent"] for r in json.loads((folder / "grant.json").read_text())["readers"]] == ["calendar-reader", "Not A Name"]
    assert run(cfg, "forget", "google", "--agent", "other").output == (
        "other is not a reader of sign-in google: calendar-reader and 1 whose name is not a name.\n")
    raw(folder, lambda d: d["readers"].pop())
    assert bg.read_grants(folder) == (make_grant(),)
    first = json.loads((folder / "grant.json").read_text())["readers"][0]
    (folder / "grant.json").write_text(json.dumps({"name": "google", "browser": "/b/chrome", "created": "now", **first}))
    assert "is the only reader of sign-in google" in run(cfg, "forget", "google", "--agent", "calendar-reader").output
    for unreadable in ("{", "[]", json.dumps({"name": "google", "readers": {"agent": "x"}}), json.dumps({"readers": ["x"]})):
        (folder / "grant.json").write_text(unreadable)
        assert run(cfg, "forget", "google", "--agent", MAIL).output == cannot + "\n" and (folder / "grant.json").read_text() == unreadable


def test_forgetting_a_sign_in_prints_the_command_that_makes_each_reader_again(desk, cfg):  # noqa: F811
    folder = two(cfg, withhold="codes")
    got = run(cfg, "forget", "google")
    assert got.output.splitlines() == [
        "Removed sign-in google. The site still counts this browser as signed in until you sign it out there.",
        "To make this sign-in again: localharness browser login google --agent calendar-reader --site calendar.example/calendar "
        "--contact static.example",
        "To make this sign-in again: localharness browser login google --agent mail-reader --site mail.example/mail --withhold codes"]
    assert not folder.exists() and desk.audit.read_text().count('"path":"browser.sign-ins.google.') == 2


def test_withhold_shows_every_readers_line_and_changes_one_only_when_it_is_named(desk, cfg):  # noqa: F811
    folder = two(cfg, withhold="codes")
    assert run(cfg, "withhold", "google").output.splitlines() == [
        "Sign-in google withholds nothing from calendar-reader.", 'Sign-in google withholds "codes" from mail-reader.']
    assert run(cfg, "withhold", "google", "--agent", MAIL).output == 'Sign-in google withholds "codes" from mail-reader.\n'
    assert run(cfg, "withhold", "google", "links").output == "Sign-in google has 2 readers: calendar-reader, mail-reader. Say which with --agent.\n"
    assert run(cfg, "withhold", "google", "links", "--agent", "other").output == "other is not a reader of sign-in google: calendar-reader, mail-reader.\n"
    got = run(cfg, "withhold", "google", "links", "--agent", MAIL)
    assert got.output.splitlines()[0] == 'Sign-in google now withholds "links" from mail-reader.'
    assert desk.asked == [('Sign-in google withholds "codes" from mail-reader. Change that to "links"?', False)]
    assert bg.read_grants(folder) == (make_grant(), mail(withhold="links"))
    desk.meanwhile = lambda: bg.write_grants(folder, (make_grant(), mail(withhold="links"), dataclasses.replace(mail(), agent="third")), replace=True)
    late = run(cfg, "withhold", "google", "", "--agent", MAIL)
    assert late.output == "Sign-in google changed while you were reading; nothing was changed. Run the command again.\n"
    assert [g.withhold for g in bg.read_grants(folder)] == ["", "links", ""]
