"""Reading through a browser sign-in: `read_through` on the harness's own profile, and the `account_read` tool over it."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib
import logging
import os
import re
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol
from urllib.parse import urlsplit

from localharness.core.filelock import LockHeld
from localharness.tools.base import Tool, ToolResult, ToolSchema
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin.browser_pages import NO_CLICKS, NO_LEAVE, bare, entry, lists_plain, turn_line
from localharness.tools.builtin.browser_proxy import NAV_TIMEOUT_S, serve
from localharness.tools.builtin.browser_tool import (
    _ARGS, _CAPPED, _INIT, _LAUNCH_ERRORS, _SKIPPED_TYPES, _STILL_LOADING, MISSING_LIBS, RenderError, RouteFlags, _now,
    assert_flags, browser_argv, canary, frame_of, in_main_frame, read_page, rest_pointer, route_handler)
from localharness.tools.builtin.browser_rows import ROWS_INIT, Row, page_rows
from localharness.tools.builtin.browser_withhold import Unchecked, withhold
from localharness.tools.builtin.web_tool import FETCH_DEFAULT_CHARS, FETCH_MAX_CHARS, UNTRUSTED_BANNER

_API: Any = None  # the tests' stand-in for playwright.async_api
log = logging.getLogger(__name__)
_URL = re.compile(r"https://([a-z0-9.-]+)(/.*)")
NO_CACHE = {"Cache-Control": "no-cache", "Pragma": "no-cache"}
LOAD_GRACE_S = 8  # a page may hold its load event back for as long as it lives; its content is read after this
NOT_PLAIN = "account_read reads only: {sites} (a plain address, no ? or #)."
IN_USE = "Sign-in {name} is in use by a login window or another read. Do not retry in this turn."
LAPSED = "Sign-in {name} has lapsed. Sign in again on the machine: localharness browser login {name}"
LEFT = "account_read left the listed pages and returned nothing."
NOT_LOADED = "account_read could not load the page. Do not retry in this turn."
HTTP_ERROR = "The page answered HTTP {status}."
GONE = "Sign-in {name} is not available to read. Do not retry; tell the person."
UNCHECKED = "account_read could not check this page before you saw it, so none of it is shown. Do not retry in this turn."
PAGING = (" To read further back in a list, call again with the same address and next_page=true: the harness clicks the list's own "
          "control for older items and gives the page after the one you last read there, at most {n} times in a run. Paging works "
          "only at {at}. A row of an earlier page can still be opened. When there is no further page, the call returns a line that "
          "says the list may end or why the harness cannot tell.")
NEXT_PAGE = "true to read the page after the one you last read at this address, from its top. start_index is ignored with it."
BAD_FLAG = "next_page is true or false."
DONE = "done"
NUMBERED_BY = " A row you can {tools} begins with its number, as [n]."
NUMBERED = NUMBERED_BY.format(tools="open with expand_email")
WITHHOLDS = (" A line saying an item was withheld stands for text you may not see: do not try to get it, and say in your "
             "reply how many were withheld, or that a page could not be checked.")
NO_LIBS = " On Debian or Ubuntu: sudo {python} -m playwright install-deps chromium"
NO_SANDBOX = ("{browser} cannot start sandboxed on this machine. Add an AppArmor profile for it (Ubuntu 23.10 and later "
              "restrict unprivileged user namespaces): run localharness browser apparmor {name} and follow what it prints. "
              "Or run the browser without its sandbox with browser.sandbox: false in the machine-level config.")


class Reads:
    """What `_through` reads of a step, and what a step that ticks a row shares: a plain read has the defaults."""

    fresh: Callable[[str], Awaitable[bool]] | None = None
    place = ""
    pressed = ""
    stopped = ""
    ticked = False
    moves = False
    finish: Callable[[Any], ToolResult] | None = None
    settle: Callable[[Any], None] | None = None

    @property
    def clicked(self) -> bool:
        return self.ticked

    def click_asked(self) -> None:
        self.ticked = True

    def _stop(self, cause: str) -> str:
        self.stopped = cause
        return "shut"


class Turning(Protocol):
    """What a visit needs of the step that turns pages."""

    count: int
    until: float
    worked: bool


@dataclass(frozen=True)
class Outcome:
    """How a read ended. `place` is set when it ended outside the listed pages, `status` when a listed page answered an HTTP error."""

    kind: Literal["ok", "lapsed", "failed", "in-use"]
    text: str = ""
    place: str = ""
    refused: tuple[str, ...] = ()
    status: int = 0
    rows: tuple[Row, ...] = ()
    why: str = ""


def ended(out: Outcome) -> str:
    """How a read that was not ok ended, in words for a person; no page text."""
    how = {"in-use": "the profile was still in use",
           "lapsed": f"the site sent the read to {out.place or 'another page'}: it does not count this browser as signed in"}.get(out.kind) or (
        f"the read left the listed pages for {out.place}" if out.place else f"the site answered HTTP {out.status}" if out.status
        else "the page could not be loaded")
    return how + (f" ({out.why})" if out.why else "") + (f"; the page was refused {len(out.refused)} hosts" if out.refused else "")


def _under(sites: tuple[str, ...], host: str, segments: tuple[str, ...]) -> bool:
    return any(h == host and segments[:len(p)] == p for h, p in map(bg.split_site, sites))


def plain_url(sites: tuple[str, ...], url: str) -> bool:
    """A plain https address at or under a site's prefix: no userinfo, port, query, fragment, escape or odd segment."""
    if not (m := _URL.fullmatch(url)):
        return False
    try:
        return _under(sites, m[1], bg.plain_path(m[2]))
    except ValueError:
        return False


def in_prefix(sites: tuple[str, ...], url: str) -> bool:
    """Whether an address the browser reports is https, on a site's host and default port, under its prefix."""
    try:
        u = urlsplit(url)
        port = u.port
    except ValueError:
        return False
    return (u.scheme == "https" and port in (None, 443) and u.username is None
            and _under(sites, u.hostname or "", tuple(s for s in u.path.split("/") if s)))


def place(url: str) -> str:
    """Host and first path segment of an https address, which is how a signed-out redirect is recognised; empty for any other."""
    u = urlsplit(url)
    if u.scheme != "https" or not u.hostname:
        return ""
    first = next((s for s in u.path.split("/") if s), "")
    return f"{u.hostname}/{first}" if first else u.hostname


def scrubbed_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith(("CHROME_", "LD_", "DYLD_")) and k != "CHROMIUM_FLAGS"}


@dataclass
class _Nav:
    """The model's own navigation: its newest request, and where a redirect first left the listed pages."""

    last: Any = None
    expected: str = ""
    fresh: Any = None
    left: str = ""
    refused: int = 0
    closed: int = 0
    posted: int = 0


def _own_navigation(page, nav: _Nav) -> Callable[[Any], bool]:
    """Allows the first main-frame document request on `page`, and one more GET of exactly the address in `nav.expected`. A script's navigation or a popup's is refused."""
    def allowed(request) -> bool:
        again = nav.last is not None and bool(nav.expected) and request.method == "GET" and bare(request.url) == nav.expected
        if (nav.last is not None and not again) or (frame := frame_of(request)) is None or frame.page is not page:
            nav.refused += 1
            return False
        if again:
            nav.expected, nav.fresh = "", request
        nav.last = request
        return True

    return allowed


def _follow(sites: tuple[str, ...], nav: _Nav) -> Callable[[Any], None]:
    """Follows the navigation's redirects, which a route never sees, so one that leaves the listed pages is known by address."""
    def seen(request) -> None:
        if request.resource_type == "document" and request.method != "GET":
            nav.posted += 1
        if nav.last is None or request.redirected_from is not nav.last or nav.left:
            return
        if in_prefix(sites, request.url):
            nav.last = request
        else:
            nav.left = request.url

    return seen


def _note_refused(hosts: frozenset[str], out: list[str], request) -> None:
    """Keeps the host of a sub-request the page made to a plain host that is not listed."""
    if request.resource_type in _SKIPPED_TYPES or (request.resource_type == "document" and in_main_frame(request)):
        return
    with contextlib.suppress(ValueError):
        h = bg.host(urlsplit(request.url).hostname or "")
        if h not in hosts and h not in out and len(out) < bg.MAX_REFUSED:
            out.append(h)


class Wired(NamedTuple):
    nav: _Nav
    refused: list[str]
    inside: Callable[[], bool]
    tried: Callable[[], tuple[int, int, int]]


async def wire_page(api, context, page, grant: bg.Grant) -> Wired:
    """Everything a visit puts on its page: the two scripts, the listeners, the window closer and the route."""
    nav, refused = _Nav(), list[str]()
    page.on("request", _follow(grant.sites, nav))
    page.on("requestfailed", partial(_note_refused, grant.hosts, refused))

    async def close(other) -> None:
        nav.closed += 1
        with contextlib.suppress(api.Error):
            await other.close()

    context.on("page", close)
    await context.add_init_script(_INIT)
    if grant.withhold or grant.numbered:
        await context.add_init_script(ROWS_INIT)
    await context.route("**/*", route_handler(RouteFlags(), _own_navigation(page, nav), lambda request: NO_CACHE if request is nav.fresh else None))
    return Wired(nav, refused, lambda: not nav.left and in_prefix(grant.sites, page.url),
                 lambda: (nav.refused, nav.closed, nav.posted))


async def _loaded(api, page, url: str):
    """The response of a load of `url`, once the page's content is there and its load event has had a short wait."""
    response = await page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_S * 1000)
    with contextlib.suppress(api.Error):
        await page.wait_for_load_state("load", timeout=LOAD_GRACE_S * 1000)
    return response


async def fresh_load(api, page, grant: bg.Grant, nav: _Nav, inside: Callable[[], bool], address: str) -> bool:
    """Loads a listed `address` again on `page`, the one second load a visit allows; whether it answered under 400 and stayed on the listed pages."""
    if not plain_url(grant.sites, address):
        return False
    nav.expected = bare(address)
    try:
        response = await _loaded(api, page, address)
        return (response.status if response else 200) < 400 and inside()
    except api.Error:
        return False
    finally:
        nav.expected = ""


async def _visit(api, context, proxy, grant: bg.Grant, url: str, sandbox: bool, deadline: float, step=None) -> Outcome:
    assert_flags(await browser_argv(proxy), proxy, sandbox)
    page, *others = context.pages or [await context.new_page()]
    for other in others:
        await other.close()
    await canary(api, page, proxy)
    nav, refused, inside, tried = await wire_page(api, context, page, grant)
    status, got, rows, why, clean = 0, None, (), "", inside

    with contextlib.suppress(api.Error, RenderError):
        response = await _loaded(api, page, url)
        status = response.status if response else 200
        if inside() and status < 400:
            if step is not None:
                if isinstance(step, Reads):
                    step.fresh = partial(fresh_load, api, page, grant, nav, inside)
                await read_page(api, page, status, deadline)
                await rest_pointer(page)
                mark = tried()
                clean = lambda: inside() and tried() == mark  # noqa: E731
                why = await step(api, page, clean)
            if why == DONE:
                return Outcome("ok", refused=tuple(refused))
            if not why:
                got = await read_page(api, page, status, deadline)
                if grant.withhold or grant.numbered:
                    await rest_pointer(page)
                    rows = await page_rows(page)
    if why:
        return Outcome("failed", refused=tuple(refused), why=why)
    if clean() and got is not None:
        notes = (f"\n{_CAPPED}" if got.capped else "") + (f"\n{_STILL_LOADING}" if got.growing else "")
        return Outcome("ok", got.text + notes, refused=tuple(refused), rows=rows)
    where = "" if inside() else place(nav.left or page.url)
    return Outcome("lapsed" if where and where == grant.signed_out else "failed", place=where, refused=tuple(refused),
                   status=status if inside() and status >= 400 else 0)


async def read_through(grant: bg.Grant, url: str, profile: Path, sandbox: bool = True,
                       deadline: float = float("inf"), step=None) -> Outcome:
    """Load `url` in the grant's browser on `profile`, behind the grant's host list, and say how that ended; BrowserRefused when the browser cannot be used. Neither locks nor records. A `step` runs between the load and the read."""
    api = _API or importlib.import_module("playwright.async_api")
    proxy, pw, context = await serve(None, grant.hosts), None, None
    try:
        pw = await api.async_playwright().start()
        try:
            context = await pw.chromium.launch_persistent_context(
                str(profile), executable_path=grant.browser, headless=True, chromium_sandbox=sandbox,
                accept_downloads=False, service_workers="block", handle_sigint=False, env=scrubbed_env(),
                proxy={"server": f"http://127.0.0.1:{proxy.port}", "bypass": "<-loopback>",
                       "username": proxy.username, "password": proxy.password},
                args=[*_ARGS, "--disable-domain-reliability", "--no-pings"])
        except api.Error as e:
            if "ProcessSingleton" in str(e):
                return Outcome("in-use")
            why = next((f": {reason}" for needle, reason in _LAUNCH_ERRORS if needle in str(e)), "")
            fix = NO_LIBS.format(python=sys.executable) if MISSING_LIBS in why else ""
            raise bg.BrowserRefused(NO_SANDBOX.format(browser=grant.browser, name=grant.name) if "sandbox" in str(e).lower() else
                                    f"{grant.browser} could not start{why}.{fix}") from None
        return await _visit(api, context, proxy, grant, url, sandbox, deadline, step)
    except RenderError as e:
        raise bg.BrowserRefused(f"{grant.browser} was stopped before it read anything: {e.detail}.") from None
    except api.Error:
        return Outcome("failed")
    finally:
        for handle, stop in ((context, "close"), (pw, "stop")):
            if handle is not None:
                with contextlib.suppress(Exception):
                    await getattr(handle, stop)()
        await proxy.close()


async def guarded_visit(folder: Path, grant: bg.Grant, browser: Path, url: str, sandbox: bool, seconds: float, step=None,
                        places: tuple[str, ...] = ()) -> Outcome | None:
    """One visit under the sign-in's lock, which the caller holds: None when the grant changed since the caller read it; `slow` when the time ran out in a step that turns pages. `places` go into the grant the browser reads under."""
    if bg.read_grant(folder, grant.agent) != grant:
        return None
    seen, deadline, turn = dataclasses.replace(grant, browser=str(browser), **({"places": places} if places else {})), _now() + seconds - 12, getattr(step, "turn", step)
    if hasattr(turn, "until"):
        turn.until = deadline
    try:
        async with asyncio.timeout(seconds - 2):
            return await read_through(seen, url, folder / "profile", sandbox, deadline, step)
    except TimeoutError:
        return Outcome("failed", why="slow" if getattr(turn, "count", 0) else "")


def audit_bus(config_dir: Path):
    """A bus that appends to `org.audit_log_path`, which the session's own bus does not."""
    from localharness.config.loader import ConfigLoader
    from localharness.config.paths import resolve_runtime_path
    from localharness.core.bus import EventBus

    path = ConfigLoader(config_dir=config_dir).load_harness().org.audit_log_path
    return EventBus(persist_path=resolve_runtime_path(path, config_dir) if path else None)


def _window(text: str, url: str, start: int, end: int, call: Callable[[int], str], shown: str | None = None,
            lead: str = "", **meta: Any) -> ToolResult:
    """One window of the page under the untrusted banner; the tail names the call for the next `start_index`."""
    full = len(text)
    if start >= full:
        return ToolResult(output="", success=False, error_type="validation_error",
                          error=f"start_index {start} is past the end of the page ({full} chars total)")
    tail = f"[{lead}chars {start}-{end} of {full}" + (f" | {call(end)}]" if end < full else "]")
    return ToolResult(output=f"{UNTRUSTED_BANNER}{text[start:end] if shown is None else shown}\n\n{tail}", success=True, truncated=end < full,
                      original_length=full, metadata={"url": url, "start_index": start,
                                                      "next_start_index": end if end < full else None, **meta})


class AccountReadTool(Tool):
    name = "account_read"
    timeout_s = NAV_TIMEOUT_S + 30

    def __init__(self, config_dir: Path, sign_in: str, agent: str, publish: Callable[[Any], Awaitable[None]],
                 sandbox: bool = True, llm: Any = None, numbers: Any = None) -> None:
        self.sign_in, self._agent, self._config_dir, self._folder = sign_in, agent, config_dir, bg.folder(config_dir, sign_in)
        self._publish, self._sandbox, self._llm, self._numbers, self._tasks = publish, sandbox, llm, numbers, set[asyncio.Task]()

    def info(self) -> ToolSchema:
        grant = bg.read_grant(self._folder, self._agent)
        pages = f" It reads: {', '.join(grant.sites)}." if grant else ""
        tools = [t for t, on in (("open with expand_email", grant and grant.expand), ("move with move_email", grant and grant.places)) if on]
        numbered = NUMBERED_BY.format(tools=", or ".join(tools) + "," * (len(tools) > 1)) if tools and self._numbers is not None else ""
        paging = {" or ".join(sorted(lists_plain(e))) for h, _ in map(bg.split_site, grant.sites) if (e := entry(self._numbers.sites, h))} if numbered and grant.expand else set()
        cannot = "you cannot click, type or leave those pages yourself" if paging else "it cannot click, type or leave those pages"
        turning = PAGING.format(n=bg.PAGE_CALLS, at=", ".join(sorted(paging))) if paging else ""
        return ToolSchema(
            name="account_read", group="web", gate_family="allow", ingest="untrusted", host="safe",
            result_origin="untrusted",
            description=("Read one page of a signed-in account and return its text (slow, up to 45 s). Give a plain https "
                         f"address (no ? or #) at or under a listed page; {cannot}. "
                         f"Call again with start_index for the next window.{pages}{WITHHOLDS if grant and grant.withhold else ''}{turning}{numbered}"),
            parameters={"type": "object", "properties": {
                "url": {"type": "string", "description": "The plain https address to read."},
                "max_chars": {"type": "integer", "description": f"Characters to return (default {FETCH_DEFAULT_CHARS}, "
                              f"at most {FETCH_MAX_CHARS}).", "default": FETCH_DEFAULT_CHARS, "minimum": 500},
                "start_index": {"type": "integer", "description": "Character offset to start reading from (default 0).",
                                "default": 0, "minimum": 0},
                **({"next_page": {"type": "boolean", "description": NEXT_PAGE, "default": False}} if paging else {})},
                "required": ["url"]},
            destructive=False, estimated_tokens=FETCH_DEFAULT_CHARS // 4)

    async def _record(self, host: str, outcome: str, refused: tuple[str, ...] | None = None,
                      judged: tuple[int, int] | str | None = None, clicked: bool = False, remember: bool = True, pressed: str = "",
                      stopped: str = "", place: str = "") -> None:
        from localharness.core.events import SignInRead

        told = bg.lapsed(self._folder)
        log.info("%s %s: %s%s", self.name, self.sign_in, outcome, f", page not checked ({judged})" if isinstance(judged, str) else "")
        try:
            await self._publish(SignInRead(sign_in=self.sign_in, agent=self._agent, host=host, outcome=outcome,  # type: ignore[arg-type]
                                           first_lapse=outcome == "lapsed" and not told, clicked=clicked,
                                           pressed=pressed, stopped=stopped))
        finally:
            if outcome != "refused-url" and remember:
                bg.record(self._folder, self._agent, outcome, refused, judged, pressed, stopped, place)

    async def _closed(self, settle: Callable[[Outcome], None] | None, out: Outcome, record: Awaitable[None]) -> None:
        """Runs the step's `settle`, then `record`, which runs whether or not `settle` raised."""
        try:
            if settle:
                settle(out)
        finally:
            await record

    async def _kept(self, work: Awaitable[None]) -> None:
        """Runs `work` to its end however often this call is cancelled meanwhile, then lets the cancellation go on."""
        task, cancelled = asyncio.ensure_future(work), False
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
            except Exception as e:  # noqa: BLE001 — the text of an error can quote a path or a page; its class name cannot
                log.warning("%s %s: the record of a click was not written (%s)", self.name, self.sign_in, type(e).__name__)
        if cancelled:
            raise asyncio.CancelledError

    async def _execute(self, url: str, max_chars: int = FETCH_DEFAULT_CHARS, start_index: int = 0, next_page: Any = False) -> ToolResult:
        until = _now() + self.timeout_s
        start, size = max(0, int(start_index)), max(500, min(int(max_chars), FETCH_MAX_CHARS))
        if (grant := bg.read_grant(self._folder, self._agent)) is None:
            return self.err(GONE.format(name=self.sign_in))
        if not isinstance(url, str) or not plain_url(grant.sites, url):
            await self._record(bg.split_site(grant.sites[0])[0], "refused-url")
            return self.err(NOT_PLAIN.format(sites=", ".join(grant.sites)), error_type="validation_error")
        if next_page is not True and next_page is not False:
            return self.err(BAD_FLAG, error_type="validation_error")
        numbers, page, reserved = self._numbers, 1, (0, 0)
        numbered = grant.expand and numbers is not None
        if next_page and not numbered:
            await self._record(bg.split_site(grant.sites[0])[0], "refused-url")
            return self.err(NO_LEAVE.format(name=self.sign_in))
        if next_page:
            if isinstance(got := numbers.turn(url), tuple):
                if got[2]:
                    await self._record(urlsplit(url).hostname or "", "refused-url")
                return self.err(got[0], error_type=got[1] or "execution_error")
            page, start, reserved = got, 0, (got - 1, 1)
        elif start and numbered:
            if (page := numbers.on(url)) > 1 and not numbers.reserve(page - 1):
                return self.err(NO_CLICKS.format(n=bg.TURN_CLICKS))
            reserved = (page - 1, 0)
        step = numbers.step(url, page - 1) if numbered else None
        call = f"account_read start_index={{}} for the next window{f' of page {page}' if page > 1 else ''}".format
        return await self._through(grant, url, start, size, until, call, numbered=grant.numbered and numbers is not None, page=page, reserved=reserved, step=step, turn=step,
                                   says=step and (lambda out: turn_line(out.why, step.site, urlsplit(url).hostname or "")),
                                   lead=f"page {page}, " if page > 1 else "", proved=partial(numbers.proved, url) if next_page else None)

    async def _through(self, grant: bg.Grant, url: str, start: int, size: int, until: float, call: Callable[[int], str], *,
                       step: Any = None, numbered: bool = False, says: Callable[[Outcome], str | None] | None = None, page: int = 1,
                       lead: str = "", proved: Callable[[tuple[Row, ...]], str | None] | None = None,
                       reserved: tuple[int, int] = (0, 0), turn: Turning | None = None, **meta: Any) -> ToolResult:
        """The call path of both tools: the browser, the lock, the grant compared under the lock, the time limit, the visit, the window with its judge, the record."""
        host = urlsplit(url).hostname or ""
        numbers, seen = self._numbers, step or Reads()

        def give(clicked: bool = False, turn: bool = True) -> None:
            """Returns what was reserved and not used: the clicks unless one was made, the turn when `turn`."""
            if numbers is not None:
                numbers.refund(0 if clicked else reserved[0], reserved[1] if turn else 0)

        try:
            browser = bg.trusted_browser(grant.browser, self._config_dir)
            held = bg.lock(self._folder)
        except bg.BrowserRefused as e:
            give()
            await self._record(host, "failed")
            return self.err(str(e))
        except LockHeld:
            give()
            await self._record(host, "in-use")
            return self.err(IN_USE.format(name=grant.name))
        except FileNotFoundError:
            give()
            return self.err(GONE.format(name=self.sign_in))
        with held:
            try:
                if (out := await guarded_visit(self._folder, grant, browser, url, self._sandbox, self.timeout_s, step)) is None:
                    give()
                    return self.err(GONE.format(name=self.sign_in))
                text, shown, judged = out.text or "(the page has no text)", None, None
                end = min(len(text), start + size)
                not_a_page = proved(out.rows) if out.kind == "ok" and proved else None
                if out.kind == "ok" and out.text and not not_a_page and start < len(text) and (grant.withhold or numbered or step is not None):
                    try:
                        w = await withhold(self._llm, grant.withhold, text, [r.text for r in out.rows], start, size, until)
                        start, end, shown, judged = w.start, w.end, w.text, (w.withheld, w.of) if grant.withhold else None
                        if numbered:
                            shown = self._numbers.mark(url, page, out.rows, w)
                    except Unchecked as e:
                        judged = str(e)
            except bg.BrowserRefused as e:
                give()
                await self._record(host, "failed")
                return self.err(str(e))
            except BaseException:
                give(seen.clicked)
                if seen.clicked:
                    await self._kept(self._closed(seen.settle, Outcome("failed"), self._record(
                        host, "failed", clicked=True, remember=bool(seen.pressed) or not seen.moves, pressed=seen.pressed, stopped=seen.stopped, place=seen.place)))
                raise
            clicked = bool(seen.clicked)
            if turn and turn.worked:
                numbers.sight(host)
            if out.why == "slow":
                give(clicked)
            elif not clicked:
                give(turn=False)
            record = self._closed(seen.settle, out, self._record(
                host, out.kind, out.refused, judged, clicked, pressed=seen.pressed, stopped=seen.stopped, place=seen.place,
                remember=bool(seen.pressed or seen.stopped) or not out.why or (clicked and not seen.moves)))
            await (self._kept(record) if clicked else record)
        if out.kind == "ok" and seen.finish:
            return seen.finish(out)
        if not_a_page:
            return self.err(not_a_page)
        if out.kind == "ok":
            return self.err(UNCHECKED.replace("account_read", self.name)) if isinstance(judged, str) else _window(
                text, url, start, end, call, shown, lead, page=page, **meta)
        if line := says and says(out):
            return self.err(line)
        line = {"lapsed": LAPSED, "in-use": IN_USE}.get(out.kind) or (
            HTTP_ERROR if out.status else LEFT if out.place else NOT_LOADED).replace("account_read", self.name)
        return self.err(line.format(name=grant.name, status=out.status))
