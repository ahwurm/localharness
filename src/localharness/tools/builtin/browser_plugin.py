"""The browser plugin: browser_fetch, browser_search, the browser_open, click, type and scroll session tools, the signed-in `browser` commands, the Chromium download and its doctor rows.

Off by default. plugins/builtin.py imports this module for every `--help`, `doctor` and `plugins list`,
so it imports only pydantic and the plugin API; playwright, the tool and the runtime are imported
when a session or a check asks for them."""
from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from localharness.plugins.api import (
    GLOBAL_ONLY, Availability, Check, CliDescriptor, Plugin, PluginContext, PluginManifest)

if TYPE_CHECKING:
    from localharness.tools.base import ToolProtocol


_FRAGMENT = re.compile(r"[A-Za-z0-9/_.-]{1,40}")


def _address(value: str) -> str:
    from localharness.tools.builtin import browser_grant as bg

    path, hash_, fragment = value.partition("#")
    with contextlib.suppress(ValueError):
        bg.plain_path(path)
        if not hash_ or _FRAGMENT.fullmatch(fragment):
            return value
    raise PydanticCustomError("address", "each address is a path from / of letters, digits and . _ ~ - with no empty, . or .. part, and may end in # and a fragment of letters, digits and / _ . -")


def _name(value: str) -> str:
    if not value.isprintable() or value != value.strip():
        raise PydanticCustomError("name", "must have no control character and no space at either end")
    return value


Word = Annotated[str, Field(min_length=1, max_length=40), AfterValidator(_name)]
Key = Annotated[str, Field(pattern=r"^[a-z0-9#!?/.,*=-]$")]
_VIEW = re.compile(r"#[A-Za-z0-9/_.{}-]{1,40}")


def _view(value: str | None, hole: bool) -> str | None:
    if value is not None and not (_VIEW.fullmatch(value) and value.count("{") + value.count("}") == 2 * hole and value.count("{name}") == hole):
        raise PydanticCustomError("view", "a view is a fragment: # then letters, digits and / _ . - only; the label's has {hole} once, the archive's has none", {"hole": "{name}"})
    return value


class Control(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["button"]
    name: Word


class Move(BaseModel):
    model_config = ConfigDict(extra="forbid")
    archive_key: Key
    menu_key: Key
    id_attr: str
    back_entry: Word
    not_places: list[Word] = Field(default_factory=list, max_length=12)
    archive_view: str | None = None
    label_view: str | None = None

    @model_validator(mode="after")
    def _keys_differ(self) -> Move:
        if self.archive_key == self.menu_key:
            raise PydanticCustomError("keys", "the archive key and the menu key must differ")
        return self

    @field_validator("id_attr")
    @classmethod
    def _attr(cls, value: str) -> str:
        from localharness.tools.builtin.browser_grant import ATTR

        if not ATTR.fullmatch(value):
            raise PydanticCustomError("string_pattern_mismatch", "String should match pattern '^{pattern}$'", {"pattern": ATTR.pattern})
        return value

    @field_validator("archive_view", "label_view")
    @classmethod
    def _views(cls, value: str | None, info) -> str | None:
        return _view(value, info.field_name == "label_view")


class SiteEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lists: list[Annotated[str, Field(max_length=80), AfterValidator(_address)]] = Field(min_length=1, max_length=4)
    older: Control
    move: Move | None = None


class BrowserConfig(BaseModel):
    """The `browser:` section. executable_path, sandbox and site_entries are machine-level only: they choose the
    program the harness starts, whether it is sandboxed and which buttons a visit may click, so a project folder must never set them."""

    model_config = ConfigDict(extra="forbid")
    idle_close_s: int = Field(120, ge=1, le=3600,
                              description="Seconds without a call before the browser process is closed.")
    executable_path: str = Field("", json_schema_extra=GLOBAL_ONLY,
                                 description="Your own Chromium; empty uses the one Playwright installed.")
    sandbox: bool = Field(True, json_schema_extra=GLOBAL_ONLY,
                          description="Launch Chromium sandboxed; false accepts an unsandboxed browser.")
    site_entries: dict[str, SiteEntry] = Field(default_factory=dict, json_schema_extra=GLOBAL_ONLY,
                                               description="Machine-level only. For each site host: which addresses are a list (a path, with the fragment the site shows for it, if it has one), the button that shows its older items and, for a move, the keys and menu words.")

    @field_validator("site_entries")
    @classmethod
    def _hosts(cls, entries: dict[str, SiteEntry]) -> dict[str, SiteEntry]:
        from localharness.tools.builtin import browser_grant as bg

        def exact(key: str) -> bool:
            try:
                return bg.host(key) == key
            except ValueError:
                return False

        for key in entries:
            if not exact(key):
                raise PydanticCustomError("host", "{host}: the host must be exact: lower-case ASCII letters, digits, hyphens and dots, no wildcard, port or path", {"host": key})
        return entries


BROWSER_AGENT_PROMPT = (
    "Set up LocalHarness browser_fetch on this machine. Install LocalHarness with its browser extra,\n"
    "keeping the extras I already use (a reinstall keeps only the extras it names). Then run\n"
    "`localharness plugins enable browser` and answer yes to downloading Playwright's headless\n"
    "Chromium (about 100 MB). On Linux, if `localharness doctor` says system libraries are missing,\n"
    "run the deps install it names (apt only; otherwise set browser.executable_path to a system\n"
    "Chromium). If doctor says the sandbox is unavailable, add an AppArmor profile for the downloaded\n"
    "headless shell or, accepting the residual, set browser.sandbox: false in the machine-level\n"
    "config. You are done when `localharness doctor` shows browser-package, browser-binary,\n"
    "browser-launch and browser-sandbox all passing.")

_DOWNLOAD_HINT = "run `localharness plugins enable browser` to download it"
_SANDBOX_HINT = ("add an AppArmor profile for the downloaded headless shell (Ubuntu 23.10 and later restrict "
                 "unprivileged user namespaces), or accept the residual with browser.sandbox: false in the "
                 "machine-level config")
_INSTALL_HINT = ("uv tool install 'localharness[browser]', naming the other extras you use too "
                 "(a reinstall keeps only the extras it names)")


def _cache_root() -> Path:
    path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if path == "0":
        spec = importlib.util.find_spec("playwright")
        if spec and spec.origin:
            return Path(spec.origin).parent / "driver" / "package" / ".local-browsers"
    elif path:
        return Path(path)
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "ms-playwright"


def setup_help() -> str:
    try:
        cache = _cache_root()
    except RuntimeError:  # no home directory to anchor the default cache
        cache = "Playwright's cache"
    return f"""\
Browser needs Playwright's headless Chromium on this machine, from Playwright's CDN:
  {sys.executable} -P -m playwright install --only-shell chromium        (about 100 MB, into {cache})
  sudo {sys.executable} -P -m playwright install-deps chromium    (Linux libraries; apt only — else set browser.executable_path)"""


def _revision(folder: Path) -> int:
    n = folder.name.rpartition("-")[2]
    return int(n) if n.isdigit() else 0


def _binary(cfg: BrowserConfig) -> str | None:
    """The installed Chromium's label, found offline without starting anything; None when there is none."""
    if cfg.executable_path:
        return cfg.executable_path if Path(cfg.executable_path).is_file() else None
    shells = [d for d in _cache_root().glob("chromium_headless_shell-*") if d.is_dir()]
    return max(shells, key=_revision).name if shells else None


def _missing(cfg: BrowserConfig) -> str:
    return (f"browser.executable_path {cfg.executable_path} is not a file" if cfg.executable_path
            else f"no chromium_headless_shell-* folder in {_cache_root()}")


def _package_row() -> Check:
    try:
        return Check(name="browser-package", status="pass",
                     detail=f"playwright {importlib.metadata.version('playwright')}")
    except importlib.metadata.PackageNotFoundError:
        return Check(name="browser-package", status="fail", detail="the playwright package is not installed",
                     hint=_INSTALL_HINT)


async def _launch_rows(cfg: BrowserConfig) -> list[Check]:
    """The launch and sandbox rows, from one real launch on a runtime of their own, closed again."""
    from localharness.tools.builtin.browser_tool import (
        MISSING_LIBS, NO_PROCESS_LIST, NOT_INSTALLED, REACH_FAILED, SANDBOX_FAILED, SANDBOX_OFF, BrowserRuntime, RenderError)

    runtime, reason = BrowserRuntime(cfg), None
    try:
        await runtime.ensure()
    except RenderError as e:
        reason = e.detail
    finally:
        await runtime.close()
    if reason is None:
        return [Check(name="browser-launch", status="pass", detail="reach check ok"),
                Check(name="browser-sandbox", status="pass") if cfg.sandbox else
                Check(name="browser-sandbox", status="warn",
                      detail="off: browser.sandbox is false in the machine-level config, so Chromium runs unsandboxed")]
    if reason in (SANDBOX_FAILED, SANDBOX_OFF):
        return [Check(name="browser-launch", status="skip", detail="needs the sandbox"),
                Check(name="browser-sandbox", status="fail", detail=reason, hint=_SANDBOX_HINT)]
    detail, hint = {
        MISSING_LIBS: ("Host system is missing dependencies to run browsers",
                       f"sudo {sys.executable} -P -m playwright install-deps chromium (apt only), "
                       "or set browser.executable_path to a system Chromium"),
        NOT_INSTALLED: (reason, _DOWNLOAD_HINT),
        NO_PROCESS_LIST: (reason, "browser_fetch stays off on a platform where the launch check cannot read the "
                                  "browser's command line; it is checked on Linux and macOS"),
        REACH_FAILED: (reason, "browser_fetch stays off until a launch passes; this Chromium did not go "
                               "through its checking proxy"),
    }.get(reason, (reason, "this is Chromium's own error; set browser.executable_path to another Chromium, "
                           "or run `localharness doctor` again"))
    return [Check(name="browser-launch", status="fail", detail=detail, hint=hint),
            Check(name="browser-sandbox", status="skip", detail="needs a working launch")]


def _age(at: str) -> str:
    try:
        secs = (datetime.now(timezone.utc) - datetime.strptime(at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds()
    except (TypeError, ValueError):
        return "at an unknown time"
    return next((f"{int(secs // size)} {unit} ago" for unit, size in (("d", 86400), ("h", 3600), ("min", 60)) if secs >= size), "just now")


def _sign_in_rows(ctx: PluginContext) -> list[Check]:
    """One row per reader of each sign-in, from its grant and that reader's last result on disk; no browser is started and nothing is asked of the network."""
    from localharness.tools.builtin import browser_grant as bg

    base, rows = ctx.paths.global_config_dir, []
    for folder in sorted(bg.root(base).glob("*")):
        readers = bg.read_grants(folder)
        if not readers and (folder / "grant.json").exists():
            rows.append(_unreadable(folder))
        for g in readers:
            rows.append(_reader_row(ctx, folder, g, first=g is readers[0]))
    return rows


def _entry_rows(ctx: PluginContext) -> list[Check]:
    """One row per entry of `browser.site_entries`: valid and in the file, not that its name ever matched a page."""
    from localharness.tools.builtin import browser_grant as bg
    from localharness.tools.builtin.browser_pages import entry, lists_plain
    from localharness.tools.builtin.browser_signin import plain_url

    grants = [g for f in bg.root(ctx.paths.global_config_dir).glob("*") for g in bg.read_grants(f)]
    rows = []
    for host in sorted(ctx.config.site_entries):
        site, covering = entry(ctx.config.site_entries, host), [g for g in grants if host in {bg.split_site(x)[0] for x in g.sites}]
        using = [g for g in covering if g.numbered]
        detail = (f"in the config file, which a running session reads at start; lists at {' or '.join(site.lists)}; "
                  f'clicks the button named "{site.older.name}"'
                  + (f'; moves with the keys {site.move.archive_key} and {site.move.menu_key}, menu word "{site.move.back_entry}"' if site.move else ""))
        if not using:
            first = covering[0] if covering else None
            said, hint = f"{detail}; no reader can use it", (
                f"localharness browser expand {first.name} --agent {first.agent} lets that reader use it" if first else
                f"no sign-in reads {host}: run localharness browser login <name> --agent <agent> --site {host}/<path> first")
        elif not any(plain_url(g.sites, a) for g in using for a in lists_plain(site)):
            said, hint = f"{detail}; its lists lie outside every page a reader may read", "change the entry's lists, or the sign-in's --site"
        else:
            said, hint = f"{detail}; read by {', '.join(sorted({g.agent for g in using}))}; not yet matched on a page", ""
        rows.append(Check(name=f"browser-entry {host}", status="warn" if hint else "pass", detail=said, hint=hint))
    return rows


def _unreadable(folder: Path) -> Check:
    """The row of a sign-in none of whose readers shows; a folder name nothing has checked is shown quoted, with no command."""
    from localharness.tools.builtin import browser_grant as bg

    try:
        name = bg.name_ok(folder.name)
    except ValueError:
        return Check(name=f"sign-in folder {str(folder)!r}", status="warn", detail="its grant cannot be read")
    return Check(name=f"sign-in {name}", status="warn", detail="its grant cannot be read",
                 hint=f"to drop one reader: localharness browser forget {name} --agent <agent>; "
                      f"to remove the sign-in: localharness browser forget {name}")


def _stopped(ctx: PluginContext, g, attempt: dict) -> str | None:
    """The hint for a move that stopped before its key, from the table of causes; none for `view`, which only `put-back` ends on."""
    from localharness.tools.builtin import browser_grant as bg
    from localharness.tools.builtin.browser_move import CAUSES

    if not isinstance(word := attempt.get("stopped"), str) or word == "view" or word not in CAUSES:
        return None
    phrase, check = CAUSES[word]
    move = next((m for h in dict.fromkeys(bg.split_site(x)[0] for x in g.sites) if (m := getattr(ctx.config.site_entries.get(h), "move", None))), None)
    place = attempt.get("place") if isinstance(attempt.get("place"), str) and attempt["place"] and attempt["place"].isprintable() else "its place"
    said = phrase.format(id_attr=move.id_attr if move else "?", menu_key=move.menu_key if move else "?", place=place)
    return f"the last move stopped before its key: {said}. {check}"


def _reader_row(ctx: PluginContext, folder: Path, g, first: bool) -> Check:
    from localharness.tools.builtin import browser_grant as bg

    base, last = ctx.paths.global_config_dir, bg.read_last(folder, g.agent)
    decided, attempt, refused = last.get("decided") or {}, last.get("attempt") or {}, last.get("refused") or []
    machine, project = base / "agents" / f"{g.agent}.yaml", ctx.paths.workspace and ctx.paths.workspace / "agents" / f"{g.agent}.yaml"
    hints = [f"localharness browser login {g.name}"] if decided.get("outcome") == "lapsed" else []
    if attempt.get("outcome") == "failed" and attempt.get("pressed") and isinstance(attempt["pressed"], str):
        hints.append(f"the last move was not seen to finish (the site's keyboard shortcuts may be off): localharness browser moves {g.name}")
    elif attempt.get("outcome") == "failed" and (why := _stopped(ctx, g, attempt)):
        hints.append(why)
    elif attempt.get("outcome") in ("failed", "in-use"):
        hints.append(f"the last read {'failed' if attempt['outcome'] == 'failed' else 'found the sign-in in use'}")
    if bad := g.refused:
        hints.append(f"its places hold {', '.join(bad)}, which can no longer be places, so it moves nothing: "
                     f"localharness browser move {g.name} --agent {g.agent} --place archive")
    if next((m.get("result") for m in reversed(bg.read_moves(folder)) if m["agent"] == g.agent), None) in ("still", "unproved"):
        hints.append(f"the last move was not proved or not kept by the site: see localharness browser moves {g.name}")
    if refused:
        hints.append(f"the last page asked for {len(refused)} hosts not on the list (names from the page): {', '.join(refused)}")
    if not machine.exists():
        hints.append(f"write {machine}")
    if project and project.exists():
        hints.append(f"{project} is ignored for this agent; it is loaded from {base}")
    if first:
        try:
            bg.trusted_browser(g.browser, base)
        except bg.BrowserRefused as e:
            hints.append(str(e))
        if any(p.exists() and p.stat().st_mode & 0o077 for p in (folder, folder / "profile", folder / "grant.json", *folder.glob("last-*.json"))):
            hints.append(f"open to other accounts; run chmod -R go-rwx {folder}")
    judged = decided.get("judged") if decided.get("outcome") == "ok" else None
    if isinstance(judged, str) and judged.isprintable():
        hints.append(f"the last read could not check its page ({judged[:60]}), so none of it was shown; the next read "
                     "tries again, and if it repeats, check the model server")
    counted = isinstance(judged, list) and len(judged) == 2 and all(type(n) is int for n in judged) and 0 <= judged[0] <= judged[1]
    state = f"{decided['outcome']} {_age(decided.get('at', ''))}" if decided else "not read yet"
    state += f", last read withheld {judged[0]} of {judged[1]} items" if counted else ""
    extra = (f" (+{len(g.contacts)} hosts)" if g.contacts else "") + (", withholding" if g.withhold else "") + (", opens rows" + (" and pages" if {bg.split_site(x)[0] for x in g.sites} & ctx.config.site_entries.keys() else "") if g.expand else "") + (f", moves to {', '.join(g.places)}" if g.places else "") + (" (each move asked of you)" if g.places and g.review else "")
    if g.review and not bg.owner_set(base):
        hints.append(f"no owner is set for your channel: every move of this reader is refused outside a Discord session with an owner; set dispatch.discord.owner or allow just one id in dispatch.discord.allow, or localharness browser move {g.name} --agent {g.agent} --no-review")
    return Check(name=f"sign-in {g.name}", status="warn" if hints else "pass",
                 detail=f"{g.agent} reads {', '.join(g.sites)}{extra}; {state}", hint="; ".join(hints))


class BrowserPlugin(Plugin):
    """reads JavaScript-rendered pages through a sandboxed headless Chromium, searches Bing with it, clicks through them anonymously, and lets one agent read your own account's pages through a sign-in you make"""

    manifest = PluginManifest(
        name="browser", version="0.1.0", kind="tools", enabled_by_default=False, requires_extra="browser",
        cli=(CliDescriptor(name="browser", help="Sign in once, so one named agent can read your account's pages.",
                           target="localharness.cli.browser_cmd:app"),),
        setup_action="Download Playwright's headless Chromium now? About 100 MB from Playwright's CDN; "
                     "it runs as a program on this machine (sandboxed by default).",
        setup_help=setup_help(), agent_prompt=BROWSER_AGENT_PROMPT,
        next_steps="browser_fetch reads pages that need JavaScript, browser_search searches Bing, and browser_open, click, type and scroll "
                   "let the web researcher click through them anonymously, once Chromium is downloaded and "
                   "`localharness doctor` shows every browser row passing; `localharness plugins enable "
                   "browser` does the download.",
    )
    ConfigModel = BrowserConfig
    _runtime = None

    async def configure(self, ctx: PluginContext) -> Availability:
        """Finds the package and nothing else; the binary is a doctor row, so no start ever warns about it."""
        if importlib.util.find_spec("playwright") is None:
            raise ImportError("the playwright package is not installed — install localharness[browser]")
        return "ready"

    async def tools(self, ctx: PluginContext) -> list[ToolProtocol]:
        """Nothing without Chromium: a tool that cannot work never reaches a prompt or the model's budget."""
        if _binary(ctx.config) is None:
            return []
        from localharness.tools.builtin.browser_search import BrowserSearchTool
        from localharness.tools.builtin.browser_session import (
            BrowserClickTool, BrowserOpenTool, BrowserScrollTool, BrowserTypeTool)
        from localharness.tools.builtin.browser_tool import BrowserFetchTool, BrowserRuntime
        from localharness.tools.builtin.web_tool import _SEARXNG_URL, WebFetchTool

        self._runtime = BrowserRuntime(ctx.config)
        fetch = next((t for t in ctx.tools.global_tools() if isinstance(t, WebFetchTool)), None)
        session = (cls(self._runtime) for cls in (BrowserOpenTool, BrowserClickTool, BrowserTypeTool, BrowserScrollTool))
        search = [] if _SEARXNG_URL else [BrowserSearchTool(self._runtime)]
        return [BrowserFetchTool(self._runtime, save_root=getattr(fetch, "save_root", None)), *search, *session]

    async def start(self, ctx: PluginContext) -> None:
        """Gives a sign-in's agent its one tool, read from the sign-ins on disk at each ask so a login or a forget takes effect at once."""
        from localharness.tools.builtin import browser_grant as bg
        from localharness.tools.builtin.browser_expand import ExpandEmailTool, Numbers
        from localharness.tools.builtin.browser_signin import AccountReadTool, audit_bus

        base, audit = ctx.paths.global_config_dir, []

        async def publish(event) -> None:
            audit[:] = audit or [audit_bus(base)]
            await audit[0].publish(event)
            await ctx.bus.publish(event)

        def sole_tools(agent: str) -> tuple:
            if not (grant := bg.for_agent(base, agent)):
                return ()
            if not grant.numbered:
                return (AccountReadTool(base, grant.name, agent, publish, ctx.config.sandbox, ctx.idle_llm),)
            from localharness.tools.builtin.browser_move import MoveEmailTool

            moves = grant.places and any(getattr(ctx.config.site_entries.get(bg.split_site(s)[0]), "move", None) for s in grant.sites)
            table = Numbers(ctx.config.site_entries)
            return tuple(cls(base, grant.name, agent, publish, ctx.config.sandbox, ctx.idle_llm, table)
                         for cls in (AccountReadTool, *([ExpandEmailTool] if grant.expand else []), *([MoveEmailTool] if moves else [])))

        ctx.tools.sole_tools = sole_tools

    async def stop(self, ctx: PluginContext) -> None:
        if self._runtime is not None:
            await self._runtime.close()

    async def doctor(self, ctx: PluginContext) -> list[Check]:
        rows = [_package_row()]
        if (label := _binary(ctx.config)) is not None:
            return [*rows, Check(name="browser-binary", status="pass", detail=label), *await _launch_rows(ctx.config),
                    *_sign_in_rows(ctx), *_entry_rows(ctx)]
        return [*rows,
                Check(name="browser-binary", status="fail", detail=_missing(ctx.config), hint=_DOWNLOAD_HINT),
                Check(name="browser-launch", status="skip", detail="needs the binary"),
                Check(name="browser-sandbox", status="skip", detail="needs the binary"),
                *_sign_in_rows(ctx), *_entry_rows(ctx)]

    def setup_action(self, ctx: PluginContext) -> list[Check]:
        """Playwright's own installer, inheriting this terminal so its progress shows."""
        done = subprocess.run([sys.executable, "-P", "-m", "playwright", "install", "--only-shell", "chromium"])
        hint = "the download is Playwright's own; check the network, then run `localharness plugins enable browser` again"
        if done.returncode:
            return [Check(name="browser-binary", status="fail",
                          detail=f"the download exited with code {done.returncode}", hint=hint)]
        if (label := _binary(ctx.config)) is None:
            return [Check(name="browser-binary", status="fail", detail=_missing(ctx.config), hint=hint)]
        return [Check(name="browser-binary", status="pass", detail=f"{label} installed")]
