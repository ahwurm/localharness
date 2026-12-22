"""`localharness browser login` and `browser forget`: the browser plugin's commands, mounted from its manifest and imported only when one runs."""
from __future__ import annotations

import asyncio
import dataclasses
import html
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any, NoReturn, Optional
from urllib.parse import urlsplit

import typer

from localharness.config.paths import resolve_config_dir
from localharness.core.filelock import LockHeld
from localharness.core.private_files import atomic_write_text
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_pages import entry
from localharness.tools.builtin.browser_signin import Outcome, audit_bus, ended, place, plain_url, read_through, scrubbed_env

app = typer.Typer(help="Sign in once, so the agents you name can each read their own pages of your account.", no_args_is_help=True)
ConfigDir = Annotated[Optional[str], typer.Option(
    "--config-dir", envvar="LOCALHARNESS_DIR", show_default=False,
    help="Config directory. Default: $LOCALHARNESS_DIR, else $LOCALHARNESS_HOME, else ~/.localharness.")]
BUSY = "Sign-in {name} is in use by a login window or a read; try again when it ends."
UNREADABLE = ("Sign-in {name} has a grant that cannot be read. To drop one reader: localharness browser forget {name} "
              "--agent <agent>. To remove the sign-in: localharness browser forget {name}")
CHANGED = "Sign-in {name} changed while you were reading; nothing was {what}. Run the command again."
WITHHOLDS = ('Before {agent} sees a page, the model it runs on reads it and the harness withholds the lines or rows that hold: '
             '"{line}". A model\'s judgment misses sometimes.')
EXPANDS = f"""  in a list of mails that opens the mail, and the mail may then be marked read; elsewhere it does what that link does on the site
  which rows it opens is its choice, and text on a page can ask it to
  the site sees which rows it opens; on a work or school account that returns read receipts without asking, so does each sender
  at most {bg.EXPAND_CALLS} times each time the agent is asked to open a row, and you are not asked for each one"""
EXPANDS_LAST = EXPANDS.splitlines()[-1]
ALLOWS = "open rows and read further pages"
PAGING_LINE = ('  it can also read the next pages of a list at {host} by clicking the button your config names there, "{name}", which does '
               "what that button does on the site; which pages it reads is its choice, and text on a page can ask it to")
PAGING_LAST = (f"  at most {bg.EXPAND_CALLS} times each time the agent is asked to open a row and {bg.PAGE_CALLS} times to read a page, "
               f"clicking that control at most {bg.TURN_CLICKS} times in all, and you are not asked for each one")
NO_ENTRY_LINE = "  it cannot read further pages of a list: your config has no entry for {hosts}, which would name the list's control for older items"
BAD_SECTION_LINE = "  it cannot read further pages of a list: your config's browser section is not valid, so the browser plugin is off, paging with it; run localharness doctor"
MOVE_LINES = f"""  a move takes the whole conversation out of the list; a reply to an archived one may bring it back
  the harness does not know what a key does on the site: if the entry names a key that deletes, that is the key it presses; text on a page can ask it to move mails, which can take a mail out of your list without you seeing it
  which mails it moves is its choice; at most {bg.MOVE_CALLS} times each time the agent is asked and at most {bg.MOVES_DAY} in any 24 hours through this sign-in, and you are not asked for each one""".splitlines()
MOVE_NEEDS = "  it needs the site's keyboard shortcuts on"
NO_MOVE_PART = ("Moving mails needs your config's entry for one of this sign-in's pages to hold a part for moving; {why}.")
WRITE_ONE = ' Write one: docs/plugins/browser.md, "Moving one mail".'
SEEN = {"proved": "the mail was gone from a fresh look at the list", "pending": "not checked: the run ended before it was",
        "still": "the mail was still in the list in a fresh look: the site did not keep the move",
        "unproved": "not proved: a fresh look could not show it gone",
        "other": "a different mail may have left: compare your list with the one the agent read"}
NOT_SEEN = ("A move that was not proved or not kept may not have happened: look in the list. To test whether the site's keyboard shortcuts "
            "are on, run: localharness browser move {name} --check")
NOT_KEPT = ("Sign-in {name} did not keep a move: the page of reader {readers} may need hosts it was refused. A site that cannot reach the hosts it needs "
            "may show a move and not send it.\n"
            "Removing the sign-in removes every reader of it and its record of moves (put back first any mail you want back); the sign-in window "
            "opens again and you sign in again. Add only a host you recognise.\n  localharness browser forget {name}\n  {login}\n{then}"
            "The page was refused these hosts (the names are the page's own). Add only a host you recognise:\n{hosts}\n"
            "Once it has these hosts the page may ask for more, so this may take more than one round.")
GONE_READER = ("Move {seq}: its reader {agent} was removed from sign-in {name}; nothing was done. To add it again, run the login command "
               "that `forget --agent` printed for it, then run put-back again.")
NOT_COVERED = ("Move {seq}: its reader {agent} no longer reads the page it was moved from; nothing was done. To read it again: "
               "localharness browser forget {name} --agent {agent}, then localharness browser login {name} --agent {agent} --site {site}")
OTHER_MAIL = ("Move {seq} was not the mail that was recorded: another mail may have left your list. Compare your list with the one the agent "
              "read and look in the archive and the bin; nothing was touched. To put back another: localharness browser moves {name}")
ALREADY = "Move {seq} was already put back on {back}. To put back another: localharness browser moves {name}"
LABEL_LINE = f"  a place other than archive is a label of yours: up to {bg.PLACE_MAX} letters, digits, spaces and . _ - only"
RECORD_LOST_AT = "The record of moves, {path}, cannot be read, so no move is listed or counted, and the agent moves none until it can be read."
PROFILE_LINES = ("profile localharness-browser {path} flags=(unconfined) {{", "  userns,", "}}")
PROFILE_FILE = "/etc/apparmor.d/localharness-browser"
APPARMOR_ENABLED = Path("/sys/module/apparmor/parameters/enabled")
USERNS_SYSCTL = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
APPARMOR_DIR = Path("/etc/apparmor.d")
NO_PROFILE = "No AppArmor profile is needed: {why}."
PREFERENCES = {"credentials_enable_service": False, "profile": {"password_manager_enabled": False},
               "autofill": {"profile_enabled": False, "credit_card_enabled": False}}


def _fail(message: str, code: int = 1) -> NoReturn:
    typer.echo(message)
    raise typer.Exit(code)


def _valid(check, value: str) -> str:
    try:
        return check(value)
    except ValueError as e:
        _fail(str(e))


def _section(config_dir: Path) -> Any:
    """The resolved `browser` section, or None when it could not be read."""
    from localharness.config.loader import ConfigLoader
    from localharness.plugins.resolve import resolve

    return resolve(ConfigLoader(config_dir=config_dir)).settings.get("browser")


def _settings(config_dir: Path) -> Any:
    """browser.* as a session reads it; the two keys a sign-in uses are machine-level only."""
    from localharness.tools.builtin.browser_plugin import BrowserConfig

    found = _section(config_dir)
    return found.config if found is not None else BrowserConfig()


def _entry_hosts(config_dir: Path) -> frozenset[str]:
    return frozenset(found.config.site_entries) if (found := _section(config_dir)) else frozenset()


def _allows(config_dir: Path, grant: bg.Grant) -> str:
    """What the yes lets the reader do: read further pages too only where the config has an entry for one of its hosts."""
    return ALLOWS if _entry_hosts(config_dir) & {bg.split_site(s)[0] for s in grant.sites} else "open rows"


def _paging(config_dir: Path, grant: bg.Grant) -> list[str]:
    """The question's lines about further pages and its last line: a line for each host with an entry, else why there is none."""
    found = _section(config_dir)
    hosts = list(dict.fromkeys(bg.split_site(s)[0] for s in grant.sites))
    if found is None:
        return [BAD_SECTION_LINE, EXPANDS_LAST]
    entries = found.config.site_entries
    lines = [PAGING_LINE.format(host=h, name=entries[h].older.name) for h in hosts if h in entries]
    return [*lines, PAGING_LAST] if lines else [NO_ENTRY_LINE.format(hosts=", ".join(hosts)), EXPANDS_LAST]


def _audit(config_dir: Path, name: str, agent: str | None, before: Any, after: Any) -> None:
    from localharness.core.events import ComponentMutated

    try:
        asyncio.run(audit_bus(config_dir).publish(ComponentMutated(
            path=".".join(filter(None, ("browser.sign-ins", name, agent))), before_value=before, after_value=after,
            layer="user", actor="cli")))
    except Exception as e:  # noqa: BLE001 — the sign-in is already made or removed; say the log was not
        typer.echo(f"The audit log could not be written: {e}")


def _summary(grant: bg.Grant | None) -> dict | None:
    return {"agent": grant.agent, "sites": list(grant.sites), "contacts": list(grant.contacts),
            "withhold": grant.withhold, "expand": grant.expand, "places": list(grant.places), "review": grant.review} if grant else None


def _quoted(line: str) -> str:
    return f'"{line}"' if line else "nothing"


def _readers(grants: Sequence[bg.Grant]) -> str:
    return "; ".join(f"{g.agent} ({', '.join(g.sites)})" for g in grants)


def _relogin(grant: bg.Grant) -> str:
    """The `login` command that makes this reader, each value quoted for a shell."""
    options = [("--agent", grant.agent), *(("--site", s) for s in grant.sites), *(("--contact", c) for c in grant.contacts),
               *([("--withhold", grant.withhold)] if grant.withhold else [])]
    return " ".join([f"localharness browser login {grant.name}", *(f"{flag} {shlex.quote(value)}" for flag, value in options)])


def _then(grant: bg.Grant) -> str:
    """The lines under a printed `login` command that give the reader its permissions again, when it had them."""
    moves = " ".join(f"--place {shlex.quote(p)}" for p in grant.places)
    return ((f"\nThen, to let it open rows again: localharness browser expand {grant.name} --agent {grant.agent}" if grant.expand else "")
            + (f"\nThen, to let it move mails again: localharness browser move {grant.name} --agent {grant.agent} {moves}" if grant.places else ""))


def _differs(old: bg.Grant, sites: tuple[str, ...], contacts: tuple[str, ...]) -> str | None:
    if set(old.sites) != set(sites):
        return f"sign-in {old.name} reads {', '.join(old.sites)}; you asked for {', '.join(sites)}."
    if set(old.contacts) != set(contacts):
        return (f"sign-in {old.name} may contact {', '.join(old.contacts) or 'no other host'}; "
                f"you asked for {', '.join(contacts) or 'none'}.")
    return None


def _same(mine: bg.Grant, named: bool, sites: tuple[str, ...], contacts: tuple[str, ...], withhold: str, alone: bool) -> None:
    """Refuses options that differ from a reader's, with the commands that would make the change."""
    name = mine.name
    if why := _differs(mine, sites, contacts):
        add = (f" To let another agent read these pages: localharness browser login {name} --agent <name> "
               f"{' '.join(f'--site {shlex.quote(s)}' for s in sites)}." if alone and not named and set(sites) != set(mine.sites) else "")
        asked = dataclasses.replace(mine, sites=sites, contacts=contacts, withhold=withhold)
        _fail(f"{why}{add} To change it: " + (f"localharness browser forget {name}, then sign in again." if alone else
                                              f"localharness browser forget {name} --agent {mine.agent}, then: {_relogin(asked)}") + _then(mine))
    if withhold != mine.withhold:
        _fail(f"sign-in {name} withholds {_quoted(mine.withhold)}; you asked for {_quoted(withhold)}. To change it: "
              f"localharness browser withhold {name} {'' if alone else f'--agent {mine.agent} '}{shlex.quote(withhold)}")


def _holds(site: str, other: str) -> bool:
    (host, path), (other_host, other_path) = bg.split_site(site), bg.split_site(other)
    return host == other_host and other_path[:len(path)] == path


def _meets(new: bg.Grant, other: bg.Grant) -> str | None:
    """Where a reader to add meets one the sign-in has: the strongest line that is true of the two."""
    pairs = [(mine, theirs) for mine in new.sites for theirs in other.sites]
    if over := next((pair for pair in pairs if _holds(*pair)), None):
        return (f"{new.agent} could read {other.agent}'s pages too: {over[0]} holds {over[1]}."
                + (f" What is withheld from {other.agent} is not withheld from it." if other.withhold else ""))
    if under := next((pair for pair in pairs if _holds(*reversed(pair))), None):
        return f"{other.agent} already reads these pages: {under[1]} holds {under[0]}."
    shared = sorted(new.hosts & {bg.split_site(s)[0] for s in other.sites})
    return f"Its pages can connect to {', '.join(shared)}, where {other.agent} reads." if shared else None


def _question(readers: Sequence[bg.Grant], new: bg.Grant) -> list[str]:
    """What a yes to a new reader grants, and where it meets the readers the sign-in has."""
    return [f"Sign-in {new.name} is read by: {_readers(readers)}.",
            f"{new.agent} would read as you, at any time, without asking: {', '.join(new.sites)}",
            f"  hosts those pages may contact: {', '.join(new.contacts) or 'none'}",
            f"  withheld before it sees a page: {_quoted(new.withhold)}",
            *filter(None, (_meets(new, g) for g in readers))]


GRANT_STYLE = """
:root{color-scheme:dark;--bg:oklch(17% .012 265);--surface:oklch(20.5% .014 265);--edge:oklch(29% .016 265);
--ink:oklch(94% .005 265);--dim:oklch(70% .012 265);--accent:oklch(80% .17 152);--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
body{margin:0;color:var(--dim);font:1.0625rem/1.6 ui-sans-serif,system-ui,sans-serif;background:
linear-gradient(90deg,oklch(80% .17 152/2.5%) 1px,transparent 1px) 0 0/96px 96px,
linear-gradient(oklch(80% .17 152/2.5%) 1px,transparent 1px) 0 0/96px 96px,
linear-gradient(90deg,oklch(94% .005 265/1.5%) 1px,transparent 1px) 0 0/24px 24px,
linear-gradient(oklch(94% .005 265/1.5%) 1px,transparent 1px) 0 0/24px 24px,var(--bg)}
main{max-width:38rem;margin:0 auto;padding:4rem 1.5rem}
p{margin:0}
.wm,.label,ul,a,small{font-family:var(--mono)}
.wm{margin-bottom:3rem;color:var(--ink);font-weight:600;letter-spacing:-.025em}
.label{margin-top:2rem;font-size:.8125rem;letter-spacing:.08em}
.label::before{content:"_";color:var(--accent)}
h1{margin:.25rem 0 1rem;color:var(--ink);font-size:1.875rem;font-weight:600;letter-spacing:-.025em}
.lead{color:var(--ink);text-wrap:pretty}
ul{list-style:none;margin:.5rem 0 0;padding:.75rem 1rem;border:1px solid var(--edge);background:var(--surface);
color:var(--ink);font-size:.8125rem;overflow-wrap:anywhere}
a{display:inline-flex;box-sizing:border-box;align-items:center;gap:.5rem;min-height:2.75rem;margin:2.5rem 0 1rem;padding:.625rem 1.25rem;
border:1px solid oklch(80% .17 152/50%);background:oklch(80% .17 152/10%);color:var(--accent);font-size:.875rem;
text-decoration:none;transition:border-color .2s,background-color .2s}
a::before{content:">"}
a:hover{border-color:var(--accent);background:oklch(80% .17 152/15%)}
a:focus-visible{outline:2px solid oklch(80% .17 152/70%);outline-offset:2px}
small{display:block;margin-top:2rem;font-size:.75rem;overflow-wrap:anywhere}
"""


def _grant_page(shown: Sequence[bg.Grant], already: Sequence[bg.Grant] = (), paged: frozenset[str] = frozenset()) -> str:
    """The page a sign-in's window opens on: each reader it shows, with a link to its first site. `already` are the readers the sign-in has when one is being added."""
    e, first = html.escape, shown[0]

    def items(values: tuple[str, ...]) -> str:
        return "".join(f"<li>{e(v)}</li>" for v in values) or "<li>none</li>"

    def reader(g: bg.Grant) -> str:
        return (f"<p class=lead>The agent {e(g.agent)} will be able to read these pages as you, at any time, without asking.</p>\n"
                f"<p class=label>pages it may read</p><ul>{items(g.sites)}</ul>\n"
                f"<p class=label>hosts those pages may contact</p><ul>{items(g.contacts)}</ul>\n"
                + (f"<p class=label>withheld before the agent sees a page</p>"
                   f"<p>{e(WITHHOLDS.format(agent=g.agent, line=g.withhold))}</p>\n" if g.withhold else "") +
                (f"<p class=label>opens rows{' and reads further list pages' if paged & {bg.split_site(x)[0] for x in g.sites} else ' of its pages'}</p><ul>{items(tuple(map(str.strip, EXPANDS.splitlines())))}</ul>\n"
                   if g.expand else "") +
                (f"<p class=label>moves mails of its pages to</p><ul>{items((f'to these places only: {', '.join(g.places)}', *([LABEL_LINE.strip()] if any(p != 'archive' for p in g.places) else []), *map(str.strip, MOVE_LINES), MOVE_NEEDS.strip()))}</ul>\n"
                 if g.places else "") +
                f'<a href="https://{e(g.sites[0])}">{"Open" if already else "Sign in at"} {e(bg.split_site(g.sites[0])[0])}</a>\n')

    close = (f"Sign-in {first.name} is also read by: {_readers(already)}. Closing this window ends the visit. "
             f"{first.agent} is added only if its pages then read." if already else
             "Sign in as you normally would, then close this window. Closing it without signing in cancels."
             + (" Open each link once." if len(shown) > 1 else ""))
    return (f"<!doctype html><meta charset=utf-8><title>Sign in {e(first.name)}</title><style>{GRANT_STYLE}</style>\n"
            f"<main><p class=wm>localharness</p>\n<p class=label>sign-in</p><h1>{e(first.name)}</h1>\n"
            f"{''.join(map(reader, shown))}<p>{e(close)}</p>\n<small>Browser: {e(first.browser)}</small></main>\n")


def window_argv(browser: str, profile: Path, sandbox: bool) -> list[str]:
    """A plain browser on `profile`, with no automation in it: a site may refuse a sign-in to a browser software controls."""
    return [browser, f"--user-data-dir={profile}", "--password-store=basic", "--use-mock-keychain", "--no-first-run",
            "--no-default-browser-check", "--disable-sync", *([] if sandbox else ["--no-sandbox"])]


def _read(grant: bg.Grant, site: str, profile: Path, sandbox: bool) -> Outcome:
    return asyncio.run(read_through(grant, f"https://{site}", profile, sandbox))


def _reads(grant: bg.Grant, profile: Path, sandbox: bool) -> list[Outcome]:
    return [_read(grant, s, profile, sandbox) for s in grant.sites]


def _screen() -> bool:
    return not sys.platform.startswith("linux") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _signed_out(grant: bg.Grant, sandbox: bool) -> bg.Grant:
    """The grant with the place its first site sends a signed-out visitor, learned on an empty throwaway profile."""
    host = bg.split_site(grant.sites[0])[0]
    with tempfile.TemporaryDirectory() as empty:
        out = _read(grant, grant.sites[0], Path(empty), sandbox)
    if not out.place and out.kind != "ok" and not out.status:
        _fail(f"Could not load {host} to see where it sends a signed-out visitor. Check the network, then run the same command again.")
    if not out.place:
        typer.echo(f"{host} does not send a signed-out visitor elsewhere, so a lapsed sign-in will not be noticed.")
    return dataclasses.replace(grant, signed_out=out.place)


def _window(folder: Path, page: str, browser: str, sandbox: bool) -> None:
    """The sign-in's own plain browser window on a grant page, until the person closes it."""
    file = folder / "grant.html"
    atomic_write_text(file, page)
    try:
        code = subprocess.run([*window_argv(browser, folder / "profile", sandbox), str(file)], env=scrubbed_env(),
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    except OSError as e:
        _fail(f"Could not start {browser}: {e.strerror}.")
    finally:
        file.unlink(missing_ok=True)
    if code:
        typer.echo(f"The browser ended with an error (exit status {code}).")


def _granted(base: Path, folder: Path, grant: bg.Grant, before: dict | None, results: list[Outcome], layer: Path | None,
             said: str, alone: bool) -> None:
    """A reader whose pages read: its last result, its audit entry and the lines the person gets about it."""
    refused = tuple(dict.fromkeys(h for r in results for h in r.refused))[:bg.MAX_REFUSED]
    bg.record(folder, grant.agent, "ok", refused)
    _audit(base, grant.name, grant.agent, before, _summary(grant))
    typer.echo(f"{said} What it reads goes to the agent that asked, which can use the web.")
    if grant.withhold:
        typer.echo(WITHHOLDS.format(agent=grant.agent, line=grant.withhold))
    machine, project = base / "agents" / f"{grant.agent}.yaml", layer and layer / "agents" / f"{grant.agent}.yaml"
    if project and project.exists():
        typer.echo(f"{project} is ignored for this agent; it is loaded from {base}.")
    if not machine.exists():
        typer.echo(f"There is no agent {grant.agent} yet. Write {machine}; the sign-in works once it exists.")
    if refused:
        again = ("forget this sign-in and sign in again" if alone else
                 f"remove this reader (localharness browser forget {grant.name} --agent {grant.agent}) and add it again")
        typer.echo(f"The page asked for {len(refused)} host{'s' * (len(refused) != 1)} not on the list: {', '.join(refused)}. "
                   f"These names come from the page. If it was incomplete, {again} with the ones you recognise as --contact.")


def _sign_in(base: Path, folder: Path, agent: str | None, sites: tuple[str, ...], contacts: tuple[str, ...] | None,
             withhold: str | None, layer: Path | None) -> None:
    """A new sign-in or a renewal, run while the sign-in's lock is held; what is on disk is read here and not before. An option left out is the reader's."""
    name, profile, old = folder.name, folder / "profile", bg.read_grants(folder)
    if not old and (folder / "grant.json").exists():
        _fail(UNREADABLE.format(name=name))
    if not old and not (agent and sites):
        _fail(f"There is no sign-in named {name}; to make one, give --site and --agent.")
    mine = next((g for g in old if g.agent == agent), old[0] if len(old) == 1 and not agent else None)
    if old and agent and mine is None:
        _fail(CHANGED.format(name=name, what="granted"))
    if old and mine is None and (sites or contacts is not None or withhold is not None):
        _fail(f"Sign-in {name} has {len(old)} readers: {', '.join(g.agent for g in old)}. "
              "Say which with --agent, or name a new agent to add one.")
    if mine:
        _same(mine, bool(agent), sites or mine.sites, mine.contacts if contacts is None else contacts,
              mine.withhold if withhold is None else withhold, alone=len(old) == 1)
    settings = _settings(base)
    browser = str(bg.trusted_browser(old[0].browser if old else settings.executable_path or None, base))
    readers = [dataclasses.replace(g, browser=browser) for g in old] or [
        _signed_out(bg.Grant(name, agent, sites, contacts or (), "", browser, bg.now(), withhold or ""), settings.sandbox)]
    if not old:
        shutil.rmtree(profile, ignore_errors=True)
        try:
            profile.mkdir(mode=0o700)
            (profile / "Default").mkdir(mode=0o700)
        except OSError as e:
            _fail(f"{profile} could not be emptied: {e.strerror}.")
        atomic_write_text(profile / "Default" / "Preferences", json.dumps(PREFERENCES))
    typer.echo(f"Waiting for you to sign in to {bg.split_site(readers[0].sites[0])[0]} in the window that opened. "
               "Closing it without signing in cancels.")
    _window(folder, _grant_page(readers, paged=_entry_hosts(base)), browser, settings.sandbox)
    results = [_reads(g, profile, settings.sandbox) for g in readers]
    if not any(all(r.kind == "ok" for r in read) for read in results):
        _say_ended(results, [g.sites for g in readers])
        _fail(f"Sign-in not {'renewed' if old else 'made; nothing was granted'}. Run the same command again to retry.", 2)
    if not old:
        bg.write_grants(folder, readers)
    for g, read in zip(readers, results):
        if bad := next((s for s, r in zip(g.sites, read) if r.kind != "ok"), None):
            (folder / f"last-{g.agent}.json").unlink(missing_ok=True)
            bg.record(folder, g.agent, "failed")
            typer.echo(f"{g.agent} could not read {bad}. Run the same command again, or to drop it: "
                       f"localharness browser forget {name} --agent {g.agent}")
        else:
            _granted(base, folder, g, _summary(g) if old else None, read, layer,
                     f"Signed in. {g.agent} can now read {', '.join(g.sites)}.", alone=len(readers) == 1)


ENDED_STEPS = {"lapsed": "Sign in until the page you want is on the screen, then close the window.",
               "in-use": "Close any other window of this sign-in, then run the same command again."}
NOT_LOADED_STEP = ("Run the same command once more. If it ends the same way, open {host} in an ordinary browser to see whether it "
                   "loads there.")


def _say_ended(reads: Sequence[Sequence[Outcome]], sites: Sequence[Sequence[str]]) -> None:
    """The first read that was not ok, and what to do about it."""
    if bad := next(((s, r) for ss, rs in zip(sites, reads) for s, r in zip(ss, rs) if r.kind != "ok"), None):
        host, out = bg.split_site(bad[0])[0], bad[1]
        typer.echo(f"The check read of {host} ended: {ended(out)}.")
        if step := ENDED_STEPS.get(out.kind) or ("" if out.place or out.status else NOT_LOADED_STEP.format(host=host)):
            typer.echo(step)


def _add_reader(base: Path, folder: Path, readers: tuple[bg.Grant, ...], new: bg.Grant, layer: Path | None) -> None:
    """One more reader for a sign-in that exists: asked for before the lock is taken, and written only if its pages read."""
    from localharness.cli.workspace import local_operator

    name, profile = folder.name, folder / "profile"
    if not new.sites:
        _fail(f"To let {new.agent} read through sign-in {name}, give --site.")
    if len(readers) >= bg.READERS_MAX:
        _fail(f"A sign-in has at most {bg.READERS_MAX} readers.")
    if not local_operator(False):
        _fail(f"Letting another agent read through sign-in {name} needs you at a terminal, with no pipe on its input or output.")
    settings = _settings(base)
    new = _signed_out(dataclasses.replace(new, browser=str(bg.trusted_browser(readers[0].browser, base))), settings.sandbox)
    for line in _question(readers, new):
        typer.echo(line)
    if not typer.confirm(f"Let {new.agent} read these pages through sign-in {name}?"):
        _fail("Nothing was granted.")
    try:
        held = bg.lock(folder)
    except FileNotFoundError:
        _fail(CHANGED.format(name=name, what="granted"))
    except LockHeld:
        _fail(BUSY.format(name=name))
    with held:
        if bg.read_grants(folder) != readers:
            _fail(CHANGED.format(name=name, what="granted"))
        results = _reads(new, profile, settings.sandbox)
        if unopened := next((s for s, r in zip(new.sites, results) if r.kind == "lapsed"), None):
            host = bg.split_site(unopened)[0]
            if not _screen():
                _fail(f"Sign-in {name} has not opened {host} yet, and opening it needs a screen on this machine; there is none. "
                      "Nothing was granted.", 2)
            typer.echo(f"Sign-in {name} has not opened {host} yet. Open it in the window, then close the window. "
                       "If it asks you to sign in, do.")
            _window(folder, _grant_page((new,), readers, _entry_hosts(base)), new.browser, settings.sandbox)
            results = _reads(new, profile, settings.sandbox)
        if any(r.kind != "ok" for r in results):
            _say_ended([results], [new.sites])
            _fail("Reader not added; nothing was granted. Run the same command again.", 2)
        bg.write_grants(folder, (*readers, new), replace=True)
        (folder / f"last-{new.agent}.json").unlink(missing_ok=True)
        _granted(base, folder, new, None, results, layer,
                 f"{new.agent} can now read {', '.join(new.sites)} through sign-in {name}.", alone=False)


def _unneeded(path: Path, says: Callable[[str], bool]) -> bool:
    """True when the file is absent or its text says no profile is needed; a file that cannot be read says nothing."""
    try:
        return says(path.read_text().strip())
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False


def _skipped(name: str) -> bool:
    """The names libapparmor's `_aa_is_blacklisted` makes the loader skip."""
    return name.startswith(".") or name == "README" or name.endswith(
        ("~", ".dpkg-new", ".dpkg-old", ".dpkg-dist", ".dpkg-bak", ".dpkg-remove", ".pacsave", ".pacnew",
         ".rpmnew", ".rpmsave", ".orig", ".rej"))


def _installed(path: str) -> Path | None:
    """The file in the AppArmor folder, one the loader reads, with a line that starts a profile for exactly `path`."""
    starts = re.compile(rf"^ *(?:profile +(?:\S+ +)?)?{re.escape(path)}(?=[ {{])[^{{#]*\{{")
    try:
        files = sorted(f for f in APPARMOR_DIR.iterdir() if not _skipped(f.name) and not f.is_symlink() and f.is_file())
    except OSError:
        return None
    for f in files:
        try:
            if any(starts.match(line) for line in f.read_text().splitlines()):
                return f
        except (OSError, ValueError):
            pass
    return None


@app.command()
def apparmor(name: Annotated[Optional[str], typer.Argument(help="A sign-in; its recorded browser is the one profiled.")] = None,
             config_dir: ConfigDir = None) -> None:
    """Print the AppArmor profile the sign-in browser needs and the commands that install it. Installs nothing."""
    from localharness.cli.workspace import visible_text

    if name:
        _valid(bg.name_ok, name)
    for file, unneeded, why in ((APPARMOR_ENABLED, lambda v: v != "Y", "AppArmor is not enabled on this machine"),
                                (USERNS_SYSCTL, lambda v: v == "0", "this machine does not restrict unprivileged user namespaces")):
        if _unneeded(file, unneeded):
            typer.echo(NO_PROFILE.format(why=why))
            raise typer.Exit(0)
    base = resolve_config_dir(config_dir)
    old = bg.read_grants(bg.folder(base, name)) if name else []
    if name and not old and (bg.folder(base, name) / "grant.json").exists():
        _fail(UNREADABLE.format(name=name))
    try:
        path = str(bg.trusted_browser(old[0].browser if old else _settings(base).executable_path or None, base))
    except bg.BrowserRefused as e:
        _fail(str(e))
    if not re.fullmatch(r"[A-Za-z0-9._/+-]+", path):
        _fail(f"{visible_text(path)} has a character a profile path may not hold (letters, digits and . _ / + - are allowed). "
              "Use a browser at another path, or run the browser without its sandbox with browser.sandbox: false in the machine-level config.")
    if file := _installed(path):
        typer.echo(f"A profile for {path} is already in {visible_text(str(file))}. If login still cannot start it sandboxed, "
                   f"check that the profile allows userns and is not in complain mode, then load it with: sudo apparmor_parser -r {shlex.quote(str(file))}")
        raise typer.Exit(0)
    if name and not old:
        typer.echo(f"{name} has no sign-in yet, so this is for the browser a new sign-in opens.")
    lines = [line.format(path=path) for line in PROFILE_LINES]
    typer.echo(f"AppArmor profile for {path}. If this browser cannot start sandboxed (Ubuntu 23.10 and later restrict "
               "unprivileged user namespaces), it needs this profile.\n")
    typer.echo("\n".join(lines) + "\n")
    typer.echo("To install it, run these two commands, one line each. They replace any earlier localharness-browser profile, need sudo, and this command ran neither:")
    typer.echo(f"printf '%s\\n' {' '.join(map(shlex.quote, lines))} | sudo tee {PROFILE_FILE} >/dev/null")
    typer.echo(f"sudo apparmor_parser -r {PROFILE_FILE}\n")
    typer.echo(f"Then run localharness browser login {name or '<name>'} again.")


@app.command()
def login(
    name: Annotated[str, typer.Argument(help="A name for this sign-in.")],
    site: Annotated[Optional[list[str]], typer.Option(
        "--site", help="A page the agent may read, as host/path (repeatable).")] = None,
    agent: Annotated[Optional[str], typer.Option(
        "--agent", help="The agent that may read those pages. One the sign-in does not have yet is added to it.")] = None,
    contact: Annotated[Optional[list[str]], typer.Option(
        "--contact", help="A host those pages may connect to (repeatable).")] = None,
    withhold: Annotated[Optional[str], typer.Option(
        "--withhold", help="What the agent must not see, in your words (one line, at most 200 characters). "
        'Change it later: localharness browser withhold <name> "<line>".')] = None,
    config_dir: ConfigDir = None,
) -> None:
    """Open a window to sign in, then check the agent can read through it. On a sign-in that exists, an option left out is the one it has: the name alone renews it, and a new agent is added to it."""
    from localharness.cli.workspace import resolve_workspace_layer
    from localharness.tools.builtin.browser_plugin import _INSTALL_HINT

    if importlib.util.find_spec("playwright") is None:
        _fail(f"Signing in needs the playwright package: {_INSTALL_HINT}")
    base = resolve_config_dir(config_dir)
    name, agent = _valid(bg.name_ok, name), agent and _valid(bg.agent_ok, agent)
    sites = tuple(dict.fromkeys(_valid(bg.site, s) for s in site or ()))
    contacts = tuple(dict.fromkeys(_valid(bg.host, c) for c in contact)) if contact else None
    withhold = withhold if withhold is None else _valid(bg.withhold_ok, withhold)
    folder = bg.folder(base, name)
    readers = bg.read_grants(folder)
    if other := next((g for g in bg.grants(base) if g.agent == agent and g.name != name), None):
        moved = dataclasses.replace(other, name=name, sites=sites or other.sites,
                                    contacts=other.contacts if contacts is None else contacts,
                                    withhold=other.withhold if withhold is None else withhold)
        only = "" if len(bg.read_grants(bg.folder(base, other.name))) == 1 else f" --agent {agent}"
        _fail(f"Agent {agent} already reads through sign-in {other.name}; one agent has one sign-in. To move it here: "
              f"localharness browser forget {other.name}{only}, then: {_relogin(moved)}{_then(moved)}")
    layer = resolve_workspace_layer(config_dir, interactive=False)
    if readers and agent and all(g.agent != agent for g in readers):
        new = bg.Grant(name, agent, sites, contacts or (), "", readers[0].browser, readers[0].created, withhold or "")
        try:
            return _add_reader(base, folder, readers, new, layer)
        except bg.BrowserRefused as e:
            _fail(str(e))
    if not _screen():
        _fail("Signing in needs a screen on this machine; there is none.")
    bg.make_private(folder)
    try:
        held = bg.lock(folder)
    except LockHeld:
        _fail(BUSY.format(name=name))
    with held:
        try:
            _sign_in(base, folder, agent, sites, contacts, withhold, layer)
        except BaseException as e:
            if not (folder / "grant.json").exists():
                shutil.rmtree(folder, ignore_errors=True)
            if isinstance(e, bg.BrowserRefused):
                _fail(str(e))
            raise


@app.command()
def forget(
    name: Annotated[str, typer.Argument(help="The sign-in to remove.")],
    agent: Annotated[Optional[str], typer.Option("--agent", help="Remove only this reader and keep the sign-in.")] = None,
    config_dir: ConfigDir = None,
) -> None:
    """Remove a sign-in: its profile, grant and last results. With --agent, remove one reader of it."""
    base = resolve_config_dir(config_dir)
    folder, agent = bg.folder(base, _valid(bg.name_ok, name)), agent and _valid(bg.name_ok, agent)
    try:
        held = bg.lock(folder)
    except FileNotFoundError:
        _fail(f"There is no sign-in named {name}.")
    except LockHeld:
        _fail(BUSY.format(name=name))
    with held:
        readers = bg.read_grants(folder)
        if agent:
            return _forget_reader(base, folder, agent, bg.read_grant(folder, agent))
        shutil.rmtree(folder)
    for g in readers or [None]:
        _audit(base, name, g and g.agent, _summary(g), None)
    typer.echo(f"Removed sign-in {name}. The site still counts this browser as signed in until you sign it out there.")
    for g in readers:
        typer.echo(f"To make this sign-in again: {_relogin(g)}{_then(g)}")


def _forget_reader(base: Path, folder: Path, agent: str, gone: bg.Grant | None) -> None:
    """Takes one reader out of the grant as it is written, so one that no longer passes `login`'s checks can go without the sign-in."""
    name = folder.name
    try:
        d = json.loads((folder / "grant.json").read_text())
        entries = d["readers"] if "readers" in d else [d]
        rest = [r for r in entries if r["agent"] != agent]
    except (OSError, ValueError, KeyError, TypeError):
        _fail(UNREADABLE.format(name=name))
    if len(rest) == len(entries):
        named = [r["agent"] for r in entries if isinstance(r["agent"], str) and bg.NAME.fullmatch(r["agent"])]
        more = f" and {len(entries) - len(named)} whose name is not a name" if len(named) < len(entries) else ""
        _fail(f"{agent} is not a reader of sign-in {name}: {', '.join(named) or 'none'}{more}.")
    if not rest:
        _fail(f"{agent} is the only reader of sign-in {name}. To remove the sign-in: localharness browser forget {name}")
    atomic_write_text(folder / "grant.json", json.dumps({**d, "readers": rest}, indent=1))
    _audit(base, name, agent, _summary(gone), None)
    typer.echo(f"{agent} no longer reads through sign-in {name}.")
    if gone:
        typer.echo(f"To put it back: {_relogin(gone)}{_then(gone)}")
    if not bg.read_grants(folder):
        typer.echo(UNREADABLE.format(name=name))


def _readers_of(folder: Path, name: str, agent: str | None) -> tuple[tuple[bg.Grant, ...], bg.Grant | None]:
    """The sign-in's readers and the one `agent` names, or the only one when none is named; the command stops when the sign-in or the agent is not there."""
    shown = bg.read_grants(folder)
    if not shown:
        _fail(UNREADABLE.format(name=name) if (folder / "grant.json").exists() else f"There is no sign-in named {name}.")
    mine = next((g for g in shown if g.agent == agent), shown[0] if len(shown) == 1 and not agent else None)
    if agent and mine is None:
        _fail(f"{agent} is not a reader of sign-in {name}: {', '.join(g.agent for g in shown)}.")
    return shown, mine


def _change(name: str, agent: str | None, config_dir: str | None, change: Callable[[bg.Grant], bg.Grant] | None, *,
            same: Callable[[bg.Grant], str], terminal: str, question: Callable[[bg.Grant, bg.Grant], list[str]],
            prompt: Callable[[bg.Grant, bg.Grant], str], said: Callable[[bg.Grant, bool], list[str]],
            show: Callable[[bg.Grant], str] | None = None) -> None:
    """Changes one field of one reader's grant after the question, or shows it when `change` is None; the sign-in is read again under its lock."""
    from localharness.cli.workspace import local_operator

    base = resolve_config_dir(config_dir)
    folder = bg.folder(base, _valid(bg.name_ok, name))
    shown, mine = _readers_of(folder, name, agent)
    if change is None:
        for g in [mine] if mine else shown:
            typer.echo(show(g))
        return
    if mine is None:
        _fail(f"Sign-in {name} has {len(shown)} readers: {', '.join(g.agent for g in shown)}. Say which with --agent.")
    if (grant := change(mine)) == mine:
        typer.echo(same(mine))
        return
    if (p := prompt(mine, grant)) and terminal and not local_operator(False):
        _fail(terminal)
    if p:
        for line in question(mine, grant):
            typer.echo(line)
        if not typer.confirm(p):
            _fail("Nothing changed.")
    try:
        held = bg.lock(folder)
    except FileNotFoundError:
        _fail(CHANGED.format(name=name, what="changed"))
    except LockHeld:
        _fail(BUSY.format(name=name))
    with held:
        if bg.read_grants(folder) != shown:
            _fail(CHANGED.format(name=name, what="changed"))
        bg.write_grants(folder, [grant if g is mine else g for g in shown], replace=True)
    _audit(base, name, grant.agent, _summary(mine), _summary(grant))
    for line in said(grant, len(shown) == 1):
        typer.echo(line)


@app.command()
def withhold(
    name: Annotated[str, typer.Argument(help="The sign-in.")],
    line: Annotated[Optional[str], typer.Argument(
        help="What the agent must not see, in your words; an empty line for nothing. Leave it out to see the line.")] = None,
    agent: Annotated[Optional[str], typer.Option("--agent", help="Which reader, when the sign-in has several.")] = None,
    config_dir: ConfigDir = None,
) -> None:
    """Show what a sign-in withholds from its readers, or change one reader's line after one question at a terminal."""
    _change(
        name, agent, config_dir, None if line is None else lambda g: dataclasses.replace(g, withhold=_valid(bg.withhold_ok, line)),
        same=lambda g: f"Sign-in {name} already withholds that from {g.agent}.",
        terminal=f"Changing what sign-in {name} withholds needs you at a terminal, with no pipe on its input or output.",
        question=lambda old, g: [],
        prompt=lambda old, g: f"Sign-in {name} withholds {_quoted(old.withhold)} from {old.agent}. Change that to {_quoted(g.withhold)}?",
        said=lambda g, alone: [f"Sign-in {name} now withholds {_quoted(g.withhold)} from {g.agent}.",
                               *([WITHHOLDS.format(agent=g.agent, line=g.withhold)] if g.withhold else [])],
        show=lambda g: f"Sign-in {name} withholds {_quoted(g.withhold)} from {g.agent}.")


@app.command()
def expand(
    name: Annotated[str, typer.Argument(help="The sign-in.")],
    agent: Annotated[Optional[str], typer.Option("--agent", help="Which reader, when the sign-in has several.")] = None,
    off: Annotated[bool, typer.Option("--off", help="Take it back.")] = False,
    config_dir: ConfigDir = None,
) -> None:
    """Let a sign-in's agent open one row at a time of a page it has read, with expand_email: in a list of mails that opens the mail, which may then be marked read; with a list's next pages it can also read, by clicking the list's control for older items. --off takes it back."""
    _change(
        name, agent, config_dir, lambda g: dataclasses.replace(g, expand=not off),
        same=lambda g: f"Sign-in {name} already {'does not let' if off else 'lets'} {g.agent} {_allows(resolve_config_dir(config_dir), g)}.",
        terminal="" if off else f"Letting an agent open rows through sign-in {name} needs you at a terminal, with no pipe on its input or output.",
        question=lambda old, g: [f"{g.agent} reads these pages through sign-in {name}: {', '.join(g.sites)}",
                            "It could then also open a row of a page it has read there: the harness clicks the row's one link.",
                            *EXPANDS.splitlines()[:-1], *_paging(resolve_config_dir(config_dir), g)],
        prompt=lambda old, g: "" if off else (f"Let {g.agent} {ALLOWS} of a list there?" if _allows(resolve_config_dir(config_dir), g) == ALLOWS
                                              else f"Let {g.agent} open rows on these pages?"),
        said=lambda g, alone: [f"Sign-in {name} no longer lets {g.agent} open rows or read further pages." if off else
                               f"Sign-in {name} now lets {g.agent} {_allows(resolve_config_dir(config_dir), g)}, from the next time it is asked. To take it back: "
                               f"localharness browser expand {name}{'' if alone else f' --agent {g.agent}'} --off"])


def _moving(config_dir: Path, grant: bg.Grant) -> tuple[str, Any]:
    """The host and entry that give the grant its move part, or the line that says why none does."""
    hosts = list(dict.fromkeys(bg.split_site(s)[0] for s in grant.sites))
    if _section(config_dir) is None:
        return "", NO_MOVE_PART.format(why="your config's browser section is not valid, so run localharness doctor")
    entries = _entries(config_dir)
    if host := next((h for h in hosts if h in entries and entries[h].move), ""):
        return host, entries[host]
    have = [h for h in hosts if h in entries]
    why = f"the entry for {', '.join(have)} has none: add a move part" if have else f"your config has no entry for {', '.join(hosts)}"
    return "", NO_MOVE_PART.format(why=why) + WRITE_ONE


def _config_file(config_dir: Path) -> str:
    path = str(config_dir / "config.yaml")
    home = str(Path.home())
    return "~" + path[len(home):] if path.startswith(home + os.sep) else path


REVIEW_LINE = ("  each move waits for your approval on your Discord channel: the card shows the reader, the place, the mail's number and the mail's "
               "sender and subject (text from the mail), and nothing moves unless you approve that call there")
REVIEW_ON = ("Sign-in {name} now asks you before {agent} moves a mail, on your Discord channel; the card carries the mail's sender and subject to that "
             "channel. Each card waits {minutes} minutes for your answer. To take it back: localharness browser move {name}{who} --no-review")
NO_OWNER = ("No owner is set for your channel (set dispatch.discord.owner, or allow just one id in dispatch.discord.allow): a move waits for your "
            "approval only in a session on Discord with an owner set, and everywhere else it is refused.")


def _places_line(grant: bg.Grant, labels: bool, move) -> str:
    refused = ", ".join((move.back_entry, *move.not_places))
    return f"  to these places only: {', '.join(grant.places)}" + (f"; never list a place the entry refuses ({refused})" if labels else "")


def _move_question(config_dir: Path, old: bg.Grant, grant: bg.Grant) -> list[str]:
    host, found = _moving(config_dir, grant)
    move, added = found.move, [p for p in grant.places if p not in old.places]
    note = ["Archive is read as a label of yours; for the site's archive write archive."] if any(p.casefold() == "archive" and p != "archive" for p in added) else []
    if old.places:
        return [*note, _places_line(grant, any(p != "archive" for p in added), move)]
    labels = any(p != "archive" for p in grant.places)
    keys = (f", which your config's entry for {host} ({_config_file(config_dir)}) names: {move.archive_key} to archive, {move.menu_key} to open the menu "
            "of places, and Enter and Escape inside that menu") if labels else (
        f", which your config's entry for {host} ({_config_file(config_dir)}) names: {move.archive_key} to archive")
    return [*note, f"{grant.agent} reads these pages through sign-in {grant.name}: {', '.join(grant.sites)}",
            "It could then also move a conversation of a list it has read there: the harness ticks its row and presses the site's own key"
            + ("s." if labels else "."),
            f"  it presses only {'these keys' if labels else 'this key'}{keys}",
            *([f'  it uses these words of that entry\'s menu: "{move.back_entry}" is the entry that puts a mail back; a label\'s name is typed into the menu\'s own field'] if labels else []),
            _places_line(grant, labels, move), *([LABEL_LINE] if labels else []), *MOVE_LINES, *([REVIEW_LINE] if grant.review else []),
            f"  each move is kept, without text, with the key that was pressed: localharness browser moves {grant.name} lists them, "
            "and put-back puts one back if it is recent",
            f"{MOVE_NEEDS}; answer no unless {move.archive_key}{f' and {move.menu_key}' if labels else ''} {'are' if labels else 'is'} what the site does on your account today"]


@app.command()
def move(
    name: Annotated[str, typer.Argument(help="The sign-in.")],
    agent: Annotated[Optional[str], typer.Option("--agent", help="Which reader, when the sign-in has several.")] = None,
    place: Annotated[Optional[list[str]], typer.Option("--place", help="A place it may move mails to: archive, or a label of yours (repeatable).")] = None,
    off: Annotated[bool, typer.Option("--off", help="Take it back.")] = False,
    check: Annotated[bool, typer.Option("--check", help="Tick one mail, press the entry's menu key, see whether the menu opens and close it: whether the site's keyboard shortcuts are on. Moves nothing.")] = False,
    review: Annotated[bool, typer.Option("--review", help="Each move waits for your approval on your Discord channel.")] = False,
    no_review: Annotated[bool, typer.Option("--no-review", help="Take the review off; needs you at a terminal.")] = False,
    config_dir: ConfigDir = None,
) -> None:
    """Let a sign-in's agent move one mail at a time of a list it has read to the places you name, with move_email: archive, or a label of yours. It cannot create a label. --place replaces the list. --off takes it back. --check tests the site's menu key. --review makes each move wait for your approval on your Discord channel; --no-review takes that off."""
    if (review or no_review) and (check or off or place or (review and no_review)):
        _fail("Give --review or --no-review alone, not with --place, --off or --check.")
    if check and (off or place):
        _fail("Give --check alone, not with --place or --off.")
    if off and place:
        _fail("Give --place or --off, not both.")
    base = resolve_config_dir(config_dir)
    if check:
        return _check(base, name, agent)
    if review or no_review:
        return _review(base, name, agent, config_dir, review)

    def change(g: bg.Grant) -> bg.Grant:
        asked = tuple(dict.fromkeys(place or ()))
        if off or set(asked) == set(g.places):
            return dataclasses.replace(g, places=() if off else g.places)
        grant = dataclasses.replace(g, places=asked)
        if added := [p for p in asked if p not in g.places]:
            host, found = _moving(base, grant)
            if not host:
                _fail(found)
            for p in added:
                _valid(lambda v: bg.place_refused(v, entry(_entries(base), host)), p)
        return grant

    _change(
        name, agent, config_dir, change if off or place else None,
        same=lambda g: f"Sign-in {name} already {'does not let' if off else 'lets'} {g.agent} move mails{'' if off else ' to ' + ', '.join(g.places)}.",
        terminal=f"Letting an agent move mails through sign-in {name} needs you at a terminal, with no pipe on its input or output.",
        question=lambda old, g: _move_question(base, old, g),
        prompt=lambda old, g: _move_prompt(old, g),
        said=lambda g, alone: [f"Sign-in {name} now lets {g.agent} move mails to {', '.join(g.places)}, from the next time it is asked. To see whether its keys act: "
                               f"localharness browser move {name}{'' if alone else f' --agent {g.agent}'} --check. To take it back: "
                               f"localharness browser move {name}{'' if alone else f' --agent {g.agent}'} --off" if g.places else
                               f"Sign-in {name} no longer lets {g.agent} move mails."],
        show=lambda g: f"Sign-in {name} lets {g.agent} move mails to {', '.join(g.places)}." if g.places else
                       f"Sign-in {name} does not let {g.agent} move mails.")


def _review(base: Path, name: str, agent: str | None, config_dir: str | None, on: bool) -> None:
    from localharness.cli.workspace import local_operator

    def change(g: bg.Grant) -> bg.Grant:
        if g.review and not on and not local_operator(False):
            _fail("Taking the review off needs you at a terminal, with no pipe on its input or output.")
        return dataclasses.replace(g, review=on)

    _change(
        name, agent, config_dir, change,
        same=lambda g: f"Sign-in {name} {'already asks' if on else 'does not ask'} you before {g.agent} moves a mail.",
        terminal="", question=lambda old, g: [], prompt=lambda old, g: "",
        said=lambda g, alone: [REVIEW_ON.format(name=name, agent=g.agent, minutes=bg.ask_wait_s(base, g.agent) // 60, who="" if alone else f" --agent {g.agent}")
                               if on else f"Sign-in {name} no longer asks you before {g.agent} moves a mail.",
                               *([NO_OWNER] if on and not bg.owner_set(base) else [])])


CHECK_PLAN = ("Checking sign-in {name}: it will load {address}, tick the first mail below the list's first row, press {key} to open the menu, and close it with "
              "Escape. It presses no other key, chooses nothing and moves nothing.")
CHECK_ENDS = {
    "done": ("acts", 0, "The site's keyboard shortcuts are on: with a mail ticked, the menu key {key} gave the menu's field focus, and the check closed it "
                       "with Escape. The archive key and the menu's entries were not tried. Nothing was chosen, moved or recorded."),
    "field": ("field", 1, "The menu key {key} opened a menu but the harness saw no text field take focus. The shortcuts seem to work; nothing in your entry sets the "
                          "field, so this site's menu may need a change in the harness. Nothing was chosen, moved or recorded."),
    "menu": ("nothing", 1, "The menu key {key} did nothing that was seen: no menu showed within the wait. The site's keyboard shortcuts are probably off, or {key} is not "
                           "the site's menu key: turn the shortcuts on in the site's settings (docs/plugins/browser.md, \"Moving one mail\") and compare menu_key in your "
                           "entry, then run this check again. Nothing was chosen, moved or recorded."),
    "closed": ("closed", 2, "The check could not run to its end: the page closed after the menu key {key} was pressed. Nothing was chosen, moved or recorded."),
    "nomail": ("no mail", 2, "The check could not run: no second row that is a mail was seen. Nothing was ticked."),
    "failed": ("failed", 2, "The check could not run: the page could not be loaded. Nothing was done."),
}


def _check(base: Path, name: str, agent: str | None) -> None:
    """Ticks one mail, presses the entry's menu key and closes the menu, and says what the key did; moves and records nothing."""
    from localharness.cli.workspace import local_operator
    from localharness.tools.builtin.browser_move import CAUSES, check_address, check_keys
    from localharness.tools.builtin.browser_signin import LAPSED

    if not local_operator(False):
        _fail("Checking the site's keys needs you at a terminal, with no pipe on its input or output.")
    folder = bg.folder(base, _valid(bg.name_ok, name))
    shown, mine = _readers_of(folder, name, agent)
    if mine is None:
        _fail(f"Sign-in {name} has {len(shown)} readers: {', '.join(g.agent for g in shown)}. Say which with --agent.")
    if not mine.places:
        _fail(f"Sign-in {name} has no place for {mine.agent} yet; give it one first: localharness browser move {name} --place archive")
    host, found = _moving(base, mine)
    if not host:
        _fail(found)
    site = entry(_entries(base), host)
    if (address := check_address(mine, site)) is None:
        _fail("The check could not run: no list address of your entry is one of this reader's pages. Nothing was done.", 2)
    key = site.move.menu_key
    typer.echo(CHECK_PLAN.format(name=name, address=address, key=key))
    try:
        got = check_keys(base, folder, mine, site, address, _settings(base).sandbox)
    except bg.BrowserRefused as e:
        _fail(str(e), 2)
    except LockHeld:
        _fail(BUSY.format(name=name), 2)
    except FileNotFoundError:
        _fail(CHANGED.format(name=name, what="checked"), 2)
    if got.kind == "changed":
        _fail(CHANGED.format(name=name, what="checked"), 2)
    result, code, line = (got.cause, 2, "The check could not run: {phrase}. {check}".format(
        phrase=CAUSES[got.cause][0].format(id_attr=site.move.id_attr, menu_key=key, place=""), check=CAUSES[got.cause][1])) if got.kind == "cause" else (
        ("lapsed", 2, LAPSED.format(name=name) + " Nothing was done.") if got.kind == "lapsed" else CHECK_ENDS[got.kind])
    _audit(base, name, mine.agent, None, {"check": "menu", "key": key, "result": result})
    typer.echo(line.format(key=key))
    if code:
        raise typer.Exit(code)


def _move_prompt(old: bg.Grant, g: bg.Grant) -> str:
    if not (added := [p for p in g.places if p not in old.places]):
        return ""
    if not old.places:
        return f"Let {g.agent} move mails to these places?"
    if set(old.places) <= set(g.places):
        return f"Let {g.agent} also move mails to {', '.join(added)}?"
    return f"Change {g.agent}'s places from {', '.join(old.places)} to {', '.join(g.places)}?"


def _entries(config_dir: Path) -> dict:
    return found.config.site_entries if (found := _section(config_dir)) else {}


def _found(folder: Path, agent: str | None) -> list[dict]:
    return [m for m in bg.read_moves(folder) if not agent or m["agent"] == agent]


def _view_of(entries: dict, line: dict) -> str | None:
    from localharness.tools.builtin.browser_move import view_url

    return view_url(entry(entries, urlsplit(line["list"]).hostname or ""), line)


def _shown(at: object) -> str:
    return f"{at[:10]} {at[11:16]}" if isinstance(at, str) and bg.TIME.fullmatch(at) else "?"


def _not_kept(folder: Path, name: str, agents: list[str]) -> None:
    """Once for the sign-in: the commands to sign in again and the hosts the pages of the readers whose move was not kept were refused."""
    from localharness.tools.builtin.browser_move import refused_hosts

    grants = [g for a in dict.fromkeys(agents) if (g := bg.read_grant(folder, a))]
    hosts = dict.fromkeys(h for g in grants for h in refused_hosts(bg.read_last(folder, g.agent).get("refused") or ()) if h not in g.hosts)
    if grants and hosts:
        then = "".join(f"{line}\n" for line in _then(grants[0]).splitlines() if line)
        typer.echo(NOT_KEPT.format(name=name, readers=", ".join(g.agent for g in grants), login=_relogin(grants[0]), then=then,
                                   hosts="\n".join(f"  --contact={h}" for h in hosts)))


@app.command()
def moves(
    name: Annotated[str, typer.Argument(help="The sign-in.")],
    agent: Annotated[Optional[str], typer.Option("--agent", help="List only this reader's moves.")] = None,
    limit: Annotated[int, typer.Option("--limit", min=1, help="How many to list.")] = 20,
    config_dir: ConfigDir = None,
) -> None:
    """List the last mails a reader moved through a sign-in, newest first: the number, when, where to, the key pressed and whether its row was seen to leave. No mail text is kept."""
    folder = bg.folder(resolve_config_dir(config_dir), _valid(bg.name_ok, name))
    if not folder.is_dir():
        _fail(f"There is no sign-in named {name}.")
    if bg.lost(folder):
        _fail(RECORD_LOST_AT.format(path=folder / "moves.jsonl"))
    if not (found := _found(folder, agent)):
        return typer.echo(f"Reader {agent} has moved no mail through sign-in {name}." if agent else f"Sign-in {name} has moved no mail.")
    shown = found[::-1][:limit]
    width = (max(len(m["agent"]) for m in shown), max(len(m["place"]) for m in shown))
    typer.echo(f"Moves through sign-in {name}, newest first, times in UTC (no mail text is kept):")
    for m in shown:
        back = f"; put back {_shown(m['back'])}" if "back" in m else ""
        typer.echo(f"  {m['seq']:>2}  {_shown(m.get('at'))}  {m['agent']:<{width[0]}}  {m['place']:<{width[1]}}  pressed {m['key']}  {SEEN.get(m.get('result'), '?')}{back}")
    entries = _entries(resolve_config_dir(config_dir))
    if (newest := next((m["seq"] for m in shown if m.get("result") == "proved" and "back" not in m and _view_of(entries, m)), None)) is not None:
        typer.echo(f"To put one back: localharness browser put-back {name} {newest}")
    if any(m.get("result") != "proved" for m in shown):
        typer.echo(NOT_SEEN.format(name=name))
    _not_kept(folder, name, [m["agent"] for m in shown if m.get("result") == "still"])
    if len(counted := bg.moved_since(folder)) >= bg.MOVES_DAY:
        typer.echo(f"The limit of {bg.MOVES_DAY} moves in 24 hours is reached." + (f" The next can be moved after {when}." if (when := bg.lifts(counted)) else ""))


@app.command("put-back")
def put_back(
    name: Annotated[str, typer.Argument(help="The sign-in.")],
    number: Annotated[Optional[int], typer.Argument(help="The number `moves` shows; the newest move when left out.")] = None,
    agent: Annotated[Optional[str], typer.Option("--agent", help="Take the newest move of this reader.")] = None,
    config_dir: ConfigDir = None,
) -> None:
    """Put one moved mail back in the list: the harness looks for it by its id on the first page of the place it was moved to, ticks it, and moves it back with the entry's own menu word. Recent mail only. With no number it takes the newest move."""
    from localharness.cli.workspace import local_operator
    from localharness.tools.builtin.browser_move import NO_WAY, view_url
    from localharness.tools.builtin.browser_move import put_back as run

    base = resolve_config_dir(config_dir)
    folder = bg.folder(base, _valid(bg.name_ok, name))
    if not folder.is_dir():
        _fail(f"There is no sign-in named {name}.")
    if not local_operator(False):
        _fail("Putting a move back needs you at a terminal, with no pipe on its input or output.")
    if bg.lost(folder):
        _fail(RECORD_LOST_AT.format(path=folder / "moves.jsonl"))
    if not (line := next((m for m in reversed(_found(folder, agent)) if number is None or m["seq"] == number), None)):
        _fail(f"Sign-in {name} has moved no mail." if number is None else f"Sign-in {name} has no move {number}. To list them: localharness browser moves {name}")
    seq = line["seq"]
    if "back" in line:
        _fail(ALREADY.format(seq=seq, back=_shown(line["back"]), name=name))
    if line.get("result") == "other":
        _fail(OTHER_MAIL.format(seq=seq, name=name))
    where = shlex.quote(place(line["list"]))
    if (grant := bg.read_grant(folder, line["agent"])) is None:
        _fail(GONE_READER.format(seq=seq, agent=line["agent"], name=name))
    if not plain_url(grant.sites, line["list"]):
        _fail(NOT_COVERED.format(seq=seq, agent=grant.agent, name=name, site=where))
    site = entry(_entries(base), urlsplit(line["list"]).hostname or "")
    if view_url(site, line) is None:
        _fail(NO_WAY.format(seq=seq, place=line["place"]))
    typer.echo(f"Putting back move {seq} ({_shown(line.get('at'))}, to {line['place']}).")
    try:
        said, done = run(base, folder, grant, line, site, _settings(base).sandbox)
    except bg.BrowserRefused as e:
        _fail(str(e))
    except LockHeld:
        _fail(BUSY.format(name=name))
    except FileNotFoundError:
        _fail(CHANGED.format(name=name, what="put back"))
    _audit(base, name, grant.agent, None, {"put_back": seq, "place": line["place"], "key": line.get("key"), "done": done})
    typer.echo(said)
    if not done:
        raise typer.Exit(1)
