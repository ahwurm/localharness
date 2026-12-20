"""`localharness browser login` and `browser forget`: the browser plugin's commands, mounted from its manifest and imported only when one runs."""
from __future__ import annotations

import asyncio
import dataclasses
import html
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Any, NoReturn, Optional

import typer

from localharness.config.paths import resolve_config_dir
from localharness.core.filelock import LockHeld
from localharness.core.private_files import atomic_write_text
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_signin import Outcome, audit_bus, read_through, scrubbed_env

app = typer.Typer(help="Sign in once, so one named agent can read your account's pages.", no_args_is_help=True)
ConfigDir = Annotated[Optional[str], typer.Option(
    "--config-dir", envvar="LOCALHARNESS_DIR", show_default=False,
    help="Config directory. Default: $LOCALHARNESS_DIR, else $LOCALHARNESS_HOME, else ~/.localharness.")]
BUSY = "Sign-in {name} is in use by a login window or a read; try again when it ends."
UNREADABLE = "Sign-in {name} has a grant that cannot be read. Remove it first: localharness browser forget {name}"
WITHHOLDS = ('Before {agent} sees a page, the model it runs on reads it and the harness withholds the lines or rows that hold: '
             '"{line}". A model\'s judgment misses sometimes.')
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


def _settings(config_dir: Path) -> Any:
    """browser.* as a session reads it; the two keys a sign-in uses are machine-level only."""
    from localharness.config.loader import ConfigLoader
    from localharness.plugins.resolve import resolve
    from localharness.tools.builtin.browser_plugin import BrowserConfig

    found = resolve(ConfigLoader(config_dir=config_dir)).settings.get("browser")
    return found.config if found is not None else BrowserConfig()


def _audit(config_dir: Path, name: str, before: Any, after: Any) -> None:
    from localharness.core.events import ComponentMutated

    try:
        asyncio.run(audit_bus(config_dir).publish(ComponentMutated(
            path=f"browser.sign-ins.{name}", before_value=before, after_value=after, layer="user", actor="cli")))
    except Exception as e:  # noqa: BLE001 — the sign-in is already made or removed; say the log was not
        typer.echo(f"The audit log could not be written: {e}")


def _summary(grant: bg.Grant | None) -> dict | None:
    return {"agent": grant.agent, "sites": list(grant.sites), "contacts": list(grant.contacts),
            "withhold": grant.withhold} if grant else None


def _quoted(line: str) -> str:
    return f'"{line}"' if line else "nothing"


def _differs(old: bg.Grant, agent: str, sites: tuple[str, ...], contacts: tuple[str, ...]) -> str | None:
    if set(old.sites) != set(sites):
        return f"sign-in {old.name} reads {', '.join(old.sites)}; you asked for {', '.join(sites)}."
    if old.agent != agent:
        return f"sign-in {old.name} is read by {old.agent}; you asked for {agent}."
    if set(old.contacts) != set(contacts):
        return (f"sign-in {old.name} may contact {', '.join(old.contacts) or 'no other host'}; "
                f"you asked for {', '.join(contacts) or 'none'}.")
    return None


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


def _grant_page(grant: bg.Grant) -> str:
    e = html.escape

    def items(values: tuple[str, ...]) -> str:
        return "".join(f"<li>{e(v)}</li>" for v in values) or "<li>none</li>"

    return (f"<!doctype html><meta charset=utf-8><title>Sign in {e(grant.name)}</title><style>{GRANT_STYLE}</style>\n"
            f"<main><p class=wm>localharness</p>\n<p class=label>sign-in</p><h1>{e(grant.name)}</h1>\n"
            f"<p class=lead>The agent {e(grant.agent)} will be able to read these pages as you, at any time, without asking.</p>\n"
            f"<p class=label>pages it may read</p><ul>{items(grant.sites)}</ul>\n"
            f"<p class=label>hosts those pages may contact</p><ul>{items(grant.contacts)}</ul>\n"
            + (f"<p class=label>withheld before the agent sees a page</p>"
               f"<p>{e(WITHHOLDS.format(agent=grant.agent, line=grant.withhold))}</p>\n" if grant.withhold else "") +
            f'<a href="https://{e(grant.sites[0])}">Sign in at {e(bg.split_site(grant.sites[0])[0])}</a>\n'
            f"<p>Sign in as you normally would, then close this window. Closing it without signing in cancels.</p>\n"
            f"<small>Browser: {e(grant.browser)}</small></main>\n")


def window_argv(browser: str, profile: Path, sandbox: bool) -> list[str]:
    """A plain browser on `profile`, with no automation in it: a site may refuse a sign-in to a browser software controls."""
    return [browser, f"--user-data-dir={profile}", "--password-store=basic", "--use-mock-keychain", "--no-first-run",
            "--no-default-browser-check", "--disable-sync", *([] if sandbox else ["--no-sandbox"])]


def _read(grant: bg.Grant, site: str, profile: Path, sandbox: bool) -> Outcome:
    return asyncio.run(read_through(grant, f"https://{site}", profile, sandbox))


def _sign_in(base: Path, folder: Path, agent: str | None, sites: tuple[str, ...], contacts: tuple[str, ...] | None,
             withhold: str | None, layer: Path | None) -> None:
    """One login, run while the sign-in's lock is held; what is on disk is read here and not before. An option left out is the grant's."""
    name, profile = folder.name, folder / "profile"
    old = bg.read_grant(folder)
    if old is None and (folder / "grant.json").exists():
        _fail(UNREADABLE.format(name=name))
    if old is None and not (agent and sites):
        _fail(f"There is no sign-in named {name}; to make one, give --site and --agent.")
    agent, sites = agent or old.agent, sites or old.sites
    contacts = (old.contacts if old else ()) if contacts is None else contacts
    withhold = (old.withhold if old else "") if withhold is None else withhold
    if (other := bg.for_agent(base, agent)) and other.name != name:
        _fail(f"Agent {agent} already reads through sign-in {other.name}; one agent has one sign-in.")
    if old and (why := _differs(old, agent, sites, contacts)):
        _fail(f"{why} To change it: localharness browser forget {name}, then sign in again.")
    if old and withhold != old.withhold:
        _fail(f"sign-in {name} withholds {_quoted(old.withhold)}; you asked for {_quoted(withhold)}. "
              f"To change it: localharness browser withhold {name} {shlex.quote(withhold)}")
    settings = _settings(base)
    browser = str(bg.trusted_browser(old.browser if old else settings.executable_path or None, base))
    grant = dataclasses.replace(old, browser=browser) if old else bg.Grant(name, agent, sites, contacts, "", browser, bg.now(), withhold)
    sites, host = grant.sites, bg.split_site(grant.sites[0])[0]
    if old is None:
        with tempfile.TemporaryDirectory() as empty:
            signed_out = _read(grant, sites[0], Path(empty), settings.sandbox)
        if signed_out.place:
            grant = dataclasses.replace(grant, signed_out=signed_out.place)
        elif signed_out.kind == "ok" or signed_out.status:
            typer.echo(f"{host} does not send a signed-out visitor elsewhere, so a lapsed sign-in will not be noticed.")
        else:
            _fail(f"Could not load {host} to see where it sends a signed-out visitor. Check the network, then run the same command again.")
        shutil.rmtree(profile, ignore_errors=True)
        try:
            profile.mkdir(mode=0o700)
            (profile / "Default").mkdir(mode=0o700)
        except OSError as e:
            _fail(f"{profile} could not be emptied: {e.strerror}.")
        atomic_write_text(profile / "Default" / "Preferences", json.dumps(PREFERENCES))
    page = folder / "grant.html"
    atomic_write_text(page, _grant_page(grant))
    typer.echo(f"Waiting for you to sign in to {host} in the window that opened. Closing it without signing in cancels.")
    try:
        code = subprocess.run([*window_argv(browser, profile, settings.sandbox), str(page)], env=scrubbed_env(),
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    except OSError as e:
        _fail(f"Could not start {browser}: {e.strerror}.")
    finally:
        page.unlink(missing_ok=True)
    if code:
        typer.echo(f"The browser ended with an error (exit status {code}).")
    results = [_read(grant, s, profile, settings.sandbox) for s in sites]
    if any(r.kind != "ok" for r in results):
        _fail(f"Sign-in not {'renewed' if old else 'made; nothing was granted'}. Run the same command again to retry.", 2)
    refused = tuple(dict.fromkeys(h for r in results for h in r.refused))[:bg.MAX_REFUSED]
    if old is None:
        bg.write_grant(folder, grant)
    bg.record(folder, "ok", refused)
    _audit(base, name, _summary(old), _summary(grant))
    typer.echo(f"Signed in. {agent} can now read {', '.join(sites)}. "
               "What it reads goes to the agent that asked, which can use the web.")
    if grant.withhold:
        typer.echo(WITHHOLDS.format(agent=agent, line=grant.withhold))
    machine, project = base / "agents" / f"{agent}.yaml", layer and layer / "agents" / f"{agent}.yaml"
    if project and project.exists():
        typer.echo(f"{project} is ignored for this agent; it is loaded from {base}.")
    if not machine.exists():
        typer.echo(f"There is no agent {agent} yet. Write {machine}; the sign-in works once it exists.")
    if refused:
        typer.echo(f"The page asked for {len(refused)} host{'s' * (len(refused) != 1)} not on the list: {', '.join(refused)}. "
                   "These names come from the page. If it was incomplete, forget this sign-in and sign in again "
                   "with the ones you recognise as --contact.")


@app.command()
def login(
    name: Annotated[str, typer.Argument(help="A name for this sign-in.")],
    site: Annotated[Optional[list[str]], typer.Option(
        "--site", help="A page the agent may read, as host/path (repeatable).")] = None,
    agent: Annotated[Optional[str], typer.Option("--agent", help="The one agent that may read through it.")] = None,
    contact: Annotated[Optional[list[str]], typer.Option(
        "--contact", help="A host those pages may connect to (repeatable).")] = None,
    withhold: Annotated[Optional[str], typer.Option(
        "--withhold", help="What the agent must not see, in your words (one line, at most 200 characters). "
        'Change it later: localharness browser withhold <name> "<line>".')] = None,
    config_dir: ConfigDir = None,
) -> None:
    """Open a window to sign in, then check the agent can read through it. On a sign-in that exists, an option left out is the one it has: the name alone renews it."""
    from localharness.cli.workspace import resolve_workspace_layer
    from localharness.tools.builtin.browser_plugin import _INSTALL_HINT

    if importlib.util.find_spec("playwright") is None:
        _fail(f"Signing in needs the playwright package: {_INSTALL_HINT}")
    base = resolve_config_dir(config_dir)
    name, agent = _valid(bg.name_ok, name), agent and _valid(bg.agent_ok, agent)
    sites = tuple(dict.fromkeys(_valid(bg.site, s) for s in site or ()))
    contacts = tuple(dict.fromkeys(_valid(bg.host, c) for c in contact)) if contact else None
    withhold = withhold if withhold is None else _valid(bg.withhold_ok, withhold)
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        _fail("Signing in needs a screen on this machine; there is none.")
    folder = bg.folder(base, name)
    bg.make_private(folder)
    try:
        held = bg.lock(folder)
    except LockHeld:
        _fail(BUSY.format(name=name))
    with held:
        try:
            _sign_in(base, folder, agent, sites, contacts, withhold, resolve_workspace_layer(config_dir, interactive=False))
        except BaseException as e:
            if not (folder / "grant.json").exists():
                shutil.rmtree(folder, ignore_errors=True)
            if isinstance(e, bg.BrowserRefused):
                _fail(str(e))
            raise


@app.command()
def forget(name: Annotated[str, typer.Argument(help="The sign-in to remove.")], config_dir: ConfigDir = None) -> None:
    """Remove a sign-in: its profile, grant and last result."""
    base = resolve_config_dir(config_dir)
    folder = bg.folder(base, _valid(bg.name_ok, name))
    try:
        held = bg.lock(folder)
    except FileNotFoundError:
        _fail(f"There is no sign-in named {name}.")
    except LockHeld:
        _fail(BUSY.format(name=name))
    with held:
        before = _summary(bg.read_grant(folder))
        shutil.rmtree(folder)
    _audit(base, name, before, None)
    typer.echo(f"Removed sign-in {name}. The site still counts this browser as signed in until you sign it out there.")


@app.command()
def withhold(
    name: Annotated[str, typer.Argument(help="The sign-in.")],
    line: Annotated[Optional[str], typer.Argument(
        help="What the agent must not see, in your words; an empty line for nothing. Leave it out to see the line.")] = None,
    config_dir: ConfigDir = None,
) -> None:
    """Show what a sign-in withholds from its agent, or change it after one question at a terminal."""
    from localharness.cli.workspace import local_operator

    base = resolve_config_dir(config_dir)
    folder = bg.folder(base, _valid(bg.name_ok, name))
    shown = bg.read_grant(folder)
    if shown is None:
        _fail(UNREADABLE.format(name=name) if (folder / "grant.json").exists() else f"There is no sign-in named {name}.")
    if line is None or (line := _valid(bg.withhold_ok, line)) == shown.withhold:
        typer.echo(f"Sign-in {name} withholds {_quoted(shown.withhold)}." if line is None else f"Sign-in {name} already withholds that.")
        return
    if not local_operator(False):
        _fail(f"Changing what sign-in {name} withholds needs you at a terminal, with no pipe on its input or output.")
    if not typer.confirm(f"Sign-in {name} withholds {_quoted(shown.withhold)}. Change that to {_quoted(line)}?"):
        _fail("Nothing changed.")
    changed = f"Sign-in {name} changed while you were reading; nothing was changed. Run the command again."
    try:
        held = bg.lock(folder)
    except FileNotFoundError:
        _fail(changed)
    except LockHeld:
        _fail(BUSY.format(name=name))
    with held:
        if bg.read_grant(folder) != shown:
            _fail(changed)
        grant = dataclasses.replace(shown, withhold=line)
        bg.write_grant(folder, grant, replace=True)
    _audit(base, name, _summary(shown), _summary(grant))
    typer.echo(f"Sign-in {name} now withholds {_quoted(line)}.")
    if line:
        typer.echo(WITHHOLDS.format(agent=grant.agent, line=line))
