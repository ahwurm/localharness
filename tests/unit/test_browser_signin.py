"""The signed-in browser: the address rule, the grant on disk, the browser check, the proxy host list, a read on a fake Chromium, account_read, login, forget and the doctor rows."""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from localharness.cli import browser_cmd
from localharness.core.bus import EventBus
from localharness.core.events import SignInRead
from localharness.core.filelock import LockHeld
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin import browser_plugin, browser_proxy, browser_signin, browser_tool, netguard
from localharness.tools.builtin.browser_signin import AccountReadTool, Outcome, in_prefix, place, plain_url
from localharness.tools.builtin.browser_rows import Row
from localharness.tools.builtin.browser_tool import Rendered, RenderError
from localharness.tools.builtin.web_tool import UNTRUSTED_BANNER
from tests.unit.test_browser_proxy import PUBLIC, dialled, echo  # noqa: F401  (fixtures)
from tests.unit.test_browser_withhold import CODE, Judge, listing, mail
from tests.unit.test_web_fetch_guard import public_web

ELF = b"\x7fELF" + bytes(60)
SITES = ("calendar.example/calendar",)
SIGNED_OUT = "login.example/signin"
URL = "https://calendar.example/calendar/a/0/day"
COOKIE = "COOKIE-VALUE-9f3a"


def playwright_there(monkeypatch) -> None:
    """`login` finds the package it asks for, whether or not this environment has it."""
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "playwright" else find_spec(name, *a))


@pytest.fixture(autouse=True)
def cfg(monkeypatch, tmp_path):
    """The machine config dir of every test here; the environment names another one, which nothing may touch."""
    monkeypatch.setenv("LOCALHARNESS_DIR", str(tmp_path / "from-env"))
    monkeypatch.delenv("LOCALHARNESS_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    playwright_there(monkeypatch)
    return tmp_path / "cfg"


def make_grant(name="google", agent="calendar-reader", sites=SITES, contacts=("static.example",), browser="/b/chrome"):
    return bg.Grant(name, agent, tuple(sites), tuple(contacts), SIGNED_OUT, browser, "2026-12-11T09:00:00Z")


def saved(cfg, grant=None):
    """A sign-in on disk, as a login leaves it."""
    grant = grant or make_grant()
    folder = bg.folder(cfg, grant.name)
    bg.make_private(folder)
    bg.write_grants(folder, (grant,))
    return folder


def browser_file(*parts, content=ELF, mode=0o755):
    path = Path(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(mode)
    return path


# --- the address rule -----------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://calendar.example/calendar", "https://calendar.example/calendar/",
    "https://calendar.example/calendar/a/0/day",
])
def test_a_plain_address_at_or_under_the_prefix_passes(url):
    assert plain_url(SITES, url)


@pytest.mark.parametrize("url", [
    "https://user@calendar.example/calendar", "https://user:pw@calendar.example/calendar",
    "https://calendar.example:443/calendar", "https://calendar.example/calendar?x=1",
    "https://calendar.example/calendar#x", "https://mail.example/calendar", "https://calendar.example/",
    "https://calendar.example/calendar-evil", "https://calendar.example/calendar/../x",
    "https://calendar.example/calendar/%2e/x", "https://calendar.example/calendar/%2E%2E/x",
    "https://calendar.example/calendar/%252e", "https://calendar.example/calendar;x",
    "https://calendar.example//calendar", "https://calendar.example/calendar//x",
    "https://calendar.example\\calendar", "https://calendar.example/calendar\\x",
    "http://calendar.example/calendar", "https://calendar．example/calendar",
    "https://calendar.example.evil.com/calendar", "https://calendar-example.com/calendar",
    "https://Calendar.Example/calendar", "https://calendar.example./calendar",
    "https://calendar.example", "https://calendar.example/calendar\n", "https://calendar.example/calendar/ x",
])
def test_every_other_spelling_is_refused(url):
    assert not plain_url(SITES, url)


def test_an_address_the_browser_reports_is_judged_by_scheme_host_port_and_prefix():
    assert in_prefix(SITES, "https://calendar.example/calendar/a/0?x=1")
    assert in_prefix(SITES, "https://calendar.example:443/calendar")
    for url in ("https://calendar.example:8443/calendar", "https://u@calendar.example/calendar",
                "http://calendar.example/calendar", "https://calendar.example/other", "https://[bad/calendar",
                "chrome-error://chromewebdata/", "about:blank"):
        assert not in_prefix(SITES, url)


def test_a_place_is_the_host_and_first_segment_of_an_https_address_and_nothing_for_any_other():
    assert place("https://login.example/signin?continue=x") == SIGNED_OUT
    assert place("https://github.com/") == "github.com"
    assert place("chrome-error://chromewebdata/") == place("about:blank") == place("http://a.com/x") == ""


# --- the grant on disk ----------------------------------------------------------------------

@pytest.mark.parametrize("value", ["", "Google", "-a", "a_b", "x" * 33, "a b", "gö"])
def test_a_bad_name_is_refused(value):
    with pytest.raises(ValueError):
        bg.name_ok(value)


@pytest.mark.parametrize("agent", ["explore", "web-researcher", "search-verifier", "cruncher", "orchestrator", "mcp-files"])
def test_a_name_the_harness_uses_itself_is_no_agent_for_a_sign_in(cfg, agent):
    with pytest.raises(ValueError, match="a name the harness uses itself"):
        bg.agent_ok(agent)
    folder = saved(cfg)
    kept = json.loads((folder / "grant.json").read_text())
    (folder / "grant.json").write_text(json.dumps({**kept, "readers": [{**kept["readers"][0], "agent": agent}]}))
    assert bg.read_grant(folder, agent) is None and bg.for_agent(cfg, agent) is None and bg.grants(cfg) == []


def test_hosts_are_exact_ascii_lower_cased_and_lose_a_trailing_dot():
    assert bg.host("Calendar.Example.") == "calendar.example"
    for bad in ("*.example", "a..b", "", "ex ample.com", "K.com", "ｅxample.com", "a/b", "a:443"):
        with pytest.raises(ValueError):
            bg.host(bad)


def test_a_site_is_a_host_and_a_path_prefix():
    assert bg.site("Calendar.Example/calendar/") == "calendar.example/calendar"
    assert bg.site("example.com/") == "example.com/" and bg.split_site("example.com/") == ("example.com", ())
    assert bg.split_site("calendar.example/calendar/u") == ("calendar.example", ("calendar", "u"))
    for bad in ("calendar.example", "calendar.example/a/../b", "calendar.example//a", "calendar.example/a//",
                "calendar.example/a?b", "*.example/a"):
        with pytest.raises(ValueError):
            bg.site(bad)


def test_a_grant_is_written_once_private_and_read_back_checked(cfg):
    grant = make_grant()
    folder = saved(cfg, grant)
    assert folder == cfg / "browser" / "sign-ins" / "google"
    assert stat.S_IMODE((folder / "grant.json").stat().st_mode) == 0o600 and all(
        stat.S_IMODE(d.stat().st_mode) == 0o700 for d in (folder, folder.parent, folder.parent.parent))
    assert bg.read_grant(folder, "calendar-reader") == grant and bg.for_agent(cfg, "calendar-reader") == grant and bg.grants(cfg) == [grant]
    with pytest.raises(FileExistsError):
        bg.write_grants(folder, (make_grant(sites=("mail.example/mail",)),))


@pytest.mark.parametrize("change", [{"sites": ["*.example/x"]}, {"sites": []}, {"sites": [1]}, {"sites": "x"},
                                    {"contacts": None}, {"contacts": ["*.static.example"]}, {"name": "other"}, {"agent": 5}])
def test_a_grant_changed_by_hand_into_something_login_would_refuse_is_no_grant(cfg, change):
    folder = saved(cfg)
    kept = json.loads((folder / "grant.json").read_text())
    top = {k: v for k, v in change.items() if k == "name"}
    (folder / "grant.json").write_text(json.dumps({**kept, **top, "readers": [{**kept["readers"][0], **{k: v for k, v in change.items() if k not in top}}]}))
    assert bg.read_grant(folder, "calendar-reader") is None and bg.grants(cfg) == []
    (folder / "grant.json").write_text("[not json")
    assert bg.read_grant(folder, "calendar-reader") is None


def test_the_last_result_keeps_the_decided_outcome_through_a_contended_attempt_and_caps_refused_hosts(cfg):
    folder = saved(cfg)
    bg.record(folder, "calendar-reader", "ok", tuple(f"h{i}.example.com" for i in range(12)))
    bg.record(folder, "calendar-reader", "in-use")
    last = bg.read_last(folder, "calendar-reader")
    assert last["decided"]["outcome"] == "ok" and last["attempt"]["outcome"] == "in-use" and len(last["refused"]) == 8
    assert stat.S_IMODE((folder / "last-calendar-reader.json").stat().st_mode) == 0o600


def test_nothing_is_recorded_or_locked_once_the_sign_in_is_gone(cfg):
    folder = bg.folder(cfg, "google")
    bg.record(folder, "calendar-reader", "ok")
    with pytest.raises(FileNotFoundError):
        bg.lock(folder)
    assert not cfg.exists()


def test_the_lock_is_taken_without_waiting(cfg):
    folder = saved(cfg)
    with bg.lock(folder), pytest.raises(LockHeld):
        bg.lock(folder)
    bg.lock(folder).close()


# --- the browser a sign-in is opened with ---------------------------------------------------

def refused(path, cfg) -> str:
    with pytest.raises(bg.BrowserRefused) as e:
        bg.trusted_browser(str(path), cfg)
    return str(e.value)


def test_a_binary_the_person_owns_in_a_closed_directory_is_trusted(tmp_path, cfg):
    path = browser_file(tmp_path, "bin", "chrome")
    assert bg.trusted_browser(str(path), cfg) == path.resolve()


def test_a_script_a_missing_file_and_another_accounts_file_are_refused(tmp_path, cfg, monkeypatch):
    assert "not a browser binary" in refused(browser_file(tmp_path, "script", content=b"#!/bin/sh\nexec chrome\n"), cfg)
    assert refused(tmp_path / "gone", cfg) == f"{tmp_path / 'gone'} is not a file."
    path = browser_file(tmp_path, "bin", "chrome")
    monkeypatch.setattr(os, "geteuid", lambda: 54321)
    assert "owned by another account" in refused(path, cfg)


def test_a_write_bit_is_refused_unless_its_group_is_the_persons_alone(tmp_path, cfg, monkeypatch):
    path = browser_file(tmp_path, "bin", "chrome", mode=0o775)
    monkeypatch.setattr(bg, "_only_mine", lambda gid, me: True)
    assert bg.trusted_browser(str(path), cfg)
    path.chmod(0o777)
    assert "writable" in refused(path, cfg)
    path.chmod(0o775)
    monkeypatch.setattr(bg, "_only_mine", lambda gid, me: False)
    assert "writable" in refused(path, cfg)
    path.chmod(0o755)
    path.parent.chmod(0o777)
    assert "writable" in refused(path, cfg)
    path.parent.chmod(0o755)
    assert bg.trusted_browser(str(path), cfg)


def test_a_group_is_the_persons_alone_when_it_holds_only_them_and_root(monkeypatch):
    import grp
    import pwd

    names = {"root": 0, "me": 1000, "other": 1001}
    primary = {0: 0, 1000: 1000, 1001: 1001}
    members = {1000: [], 5: ["me", "root"], 6: ["me", "other"], 7: ["nobody-there"]}
    monkeypatch.setattr(pwd, "getpwnam", lambda n: SimpleNamespace(pw_uid=names[n]))
    monkeypatch.setattr(grp, "getgrgid", lambda gid: SimpleNamespace(gr_mem=members[gid]))
    monkeypatch.setattr(pwd, "getpwall", lambda: [SimpleNamespace(pw_uid=u, pw_gid=g) for u, g in primary.items()])
    assert bg._only_mine(1000, 1000) and bg._only_mine(5, 1000)
    assert not bg._only_mine(6, 1000) and not bg._only_mine(7, 1000) and not bg._only_mine(99, 1000)
    primary[1002] = 1000
    assert not bg._only_mine(1000, 1000)


def test_a_browser_in_the_config_dir_or_a_workspace_is_refused(tmp_path, cfg, monkeypatch):
    assert "inside a workspace or the config folder" in refused(browser_file(cfg, "x", "chrome"), cfg)
    work = tmp_path / "proj"
    monkeypatch.setattr(bg, "discover_workspace_dir", lambda: work / ".localharness")
    assert "inside a workspace" in refused(browser_file(work, "bin", "chrome"), cfg)


def test_a_snap_is_refused_with_its_reason(tmp_path, cfg):
    msg = refused(browser_file(tmp_path, "snap", "chromium", "chrome"), cfg)
    assert msg.endswith("is a snap package, which cannot open a profile outside its own folders. Install Chrome, or set browser.executable_path.")


def test_with_no_path_the_first_browser_that_passes_is_taken_and_the_headless_shell_never(tmp_path, cfg, monkeypatch):
    cache = tmp_path / "pw"
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    monkeypatch.setattr(bg, "_SYSTEM_BROWSERS", (str(tmp_path / "absent"),))
    browser_file(cache, "chromium_headless_shell-1300", "chrome-linux", "headless_shell")
    with pytest.raises(bg.BrowserRefused, match="No Chrome or Chromium that can show a window is installed .+ "
                                                "or run: .+ -m playwright install chromium$"):
        bg.trusted_browser(None, cfg)
    browser_file(cache, "chromium-1200", "chrome-linux64", "chrome")
    newest = browser_file(cache, "chromium-1300", "chrome-linux", "chrome")
    assert bg.trusted_browser(None, cfg) == newest.resolve()
    script = browser_file(tmp_path, "system", "chrome", content=b"#!/bin/sh\n")
    monkeypatch.setattr(bg, "_SYSTEM_BROWSERS", (str(script),))
    assert bg.trusted_browser(None, cfg) == newest.resolve()
    shutil.rmtree(cache)
    with pytest.raises(bg.BrowserRefused, match="is not a browser binary"):
        bg.trusted_browser(None, cfg)


# --- the proxy host list --------------------------------------------------------------------

@pytest.fixture
async def listed(monkeypatch, dialled):  # noqa: F811
    monkeypatch.setattr(netguard, "_ALLOW_PRIVATE", ())
    public_web(monkeypatch, PUBLIC)
    calls = []
    real = netguard.check

    async def spy(url, **kw):
        calls.append(url)
        return await real(url, **kw)

    monkeypatch.setattr(netguard, "check", spy)
    p = await browser_proxy.serve(None, frozenset({"calendar.example"}))
    yield p, calls, dialled
    await asyncio.wait_for(p.close(), 5)


async def status(p, authority: str) -> str:
    reader, writer = await asyncio.open_connection("127.0.0.1", p.port)
    token = base64.b64encode(f"{p.username}:{p.password}".encode()).decode()
    writer.write(f"CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\nProxy-Authorization: Basic {token}\r\n\r\n".encode())
    line = (await asyncio.wait_for(reader.readline(), 5)).decode()
    writer.close()
    return line


@pytest.mark.parametrize("authority", ["evil.example.com:443", "EVIL.example.com:443", "evil.example.com.:443",
                                        "calendar.example:80", "calendar.example.evil.com:443", "127.0.0.1:443"])
async def test_an_unlisted_host_or_port_is_refused_before_any_name_is_looked_up(listed, authority):
    p, calls, dials = listed
    assert (await status(p, authority)).startswith("HTTP/1.1 403")
    assert calls == [] and dials == []


@pytest.mark.parametrize("authority", ["calendar.example:443", "Calendar.Example.:443"])
async def test_a_listed_host_still_goes_through_the_public_address_check(listed, authority):
    p, calls, dials = listed
    assert (await status(p, authority)).startswith("HTTP/1.1 200")
    assert len(calls) == 1 and dials == [(PUBLIC, 443)]


async def test_without_a_list_the_proxy_is_unchanged(monkeypatch, dialled):  # noqa: F811
    monkeypatch.setattr(netguard, "_ALLOW_PRIVATE", ())
    public_web(monkeypatch, PUBLIC)
    p = await browser_proxy.serve(None)
    try:
        assert (await status(p, "anything.example.com:8443")).startswith("HTTP/1.1 200")
    finally:
        await p.close()


# --- the launch checks both browsers share --------------------------------------------------

def test_the_flag_assertion_refuses_an_extension_a_debugging_port_a_second_proxy_and_a_missing_sandbox():
    proxy = SimpleNamespace(port=4000)
    good = ["chrome", "--proxy-server=http://127.0.0.1:4000", "--proxy-bypass-list=<-loopback>", *browser_tool._ARGS]
    browser_tool.assert_flags(good, proxy, True)
    for extra in ("--load-extension=/x", "--remote-debugging-port=9222", "--proxy-server=http://evil:1", "--no-sandbox"):
        with pytest.raises(RenderError):
            browser_tool.assert_flags([*good, extra], proxy, True)
    browser_tool.assert_flags([*good, "--no-sandbox"], proxy, False)


class FakeError(Exception):
    pass


async def test_the_canary_passes_a_page_the_listing_proxy_refuses_and_fails_one_it_does_not(monkeypatch):
    monkeypatch.setattr(netguard, "_ALLOW_PRIVATE", ())
    p = await browser_proxy.serve(None, frozenset({"calendar.example"}))

    class Page:
        def __init__(self, dial):
            self.dial = dial

        async def evaluate(self, expression):
            return "UA"

        async def goto(self, url, timeout=None):
            if self.dial:
                await status(p, urlsplit_netloc(url))
            raise FakeError("net::ERR_TUNNEL_CONNECTION_FAILED")

    try:
        api = SimpleNamespace(Error=FakeError)
        assert await browser_tool.canary(api, Page(True), p) == "UA"
        with pytest.raises(RenderError):
            await browser_tool.canary(api, Page(False), p)
        p.refused.clear()
        p.refused.append(f"127.0.0.1:{p.port} refused for another reason")
        with pytest.raises(RenderError):
            await browser_tool.canary(api, Page(False), p)
    finally:
        await p.close()


def urlsplit_netloc(url: str) -> str:
    return re.match(r"https://([^/]+)", url)[1]


# --- a read on a fake Chromium --------------------------------------------------------------
# The fake keeps what a real Chromium was measured to do: a route sees a navigation's first request and a
# script's own navigations, never a redirect; a redirect reaches only the page's "request" listeners.

class FakeRequest:
    def __init__(self, url, page, redirected_from=None, resource_type="document"):
        self.url, self.method, self.resource_type = url, "GET", resource_type
        self.redirected_from, self.frame, self.headers = redirected_from, SimpleNamespace(page=page, parent_frame=None), {"accept": "text/html", "cache-control": "max-age=0"}


class FakeRoute:
    def __init__(self, request):
        self.request, self.aborted, self.sent = request, False, None

    async def abort(self, code=None):
        self.aborted = True

    async def continue_(self, headers=None):
        self.sent = headers


class FakePage:
    def __init__(self, world, context):
        self.world, self.context, self.url, self.closed, self.handlers, self.last = world, context, "about:blank", False, {}, None

    def on(self, event, handler):
        self.handlers[event] = handler

    async def close(self):
        self.closed = True

    async def navigate(self, url, redirected_from=None) -> bool:
        """One document request: its listener hears every one, the route only one that is no redirect."""
        request = FakeRequest(url, self, redirected_from)
        if "request" in self.handlers:
            self.handlers["request"](request)
        self.world.requested.append(url)
        if redirected_from is None:
            route = FakeRoute(request)
            await self.context.handler(route)
            if route.aborted:
                return False
        self.last = request
        return True

    async def wait_for_load_state(self, state, timeout=None):
        self.world.waited_for = (state, timeout)

    async def goto(self, url, wait_until=None, timeout=None):
        w = self.world
        w.goto_waited_for = wait_until
        if url in w.unreachable or not await self.navigate(url):
            self.url = "chrome-error://chromewebdata/"
            raise FakeError("net::ERR_FAILED at " + url)
        for hop in w.redirects.get(url, []):
            await self.navigate(hop, self.last)
            if urlsplit_netloc(hop) not in w.listed:
                self.url = "chrome-error://chromewebdata/"
                raise FakeError("net::ERR_TUNNEL_CONNECTION_FAILED at " + hop)
        self.url = self.last.url
        if w.popup:
            other = await self.context.new_page()
            await self.context.on_page(other)
            await other.navigate(w.popup)
        if w.script_navigation and await self.navigate(w.script_navigation):
            self.url = w.script_navigation
        self.url = w.pushed or self.url
        for failed in w.failed:
            self.handlers["requestfailed"](FakeRequest(failed, self, resource_type="xhr"))
        return SimpleNamespace(status=w.status)


class FakeContext:
    def __init__(self, world):
        self.world, self.handler, self.on_page, self.scripts = world, None, None, []
        self.pages = [FakePage(world, self) for _ in range(world.restored)]

    async def new_page(self):
        self.pages.append(page := FakePage(self.world, self))
        return page

    async def route(self, pattern, handler):
        self.handler = handler

    async def add_init_script(self, script):
        self.scripts.append(script)

    def on(self, event, handler):
        self.on_page = handler

    async def close(self):
        self.world.closed += 1


class World:
    Error = FakeError

    def __init__(self):
        self.redirects, self.listed, self.unreachable, self.failed = {}, {"calendar.example", "static.example"}, set(), []
        self.text, self.status, self.capped, self.growing, self.restored = "the day's events", 200, False, False, 1
        self.popup = self.script_navigation = self.pushed = self.launch_error = None
        self.launches, self.contexts, self.requested, self.closed, self.stopped = [], [], [], 0, 0

    def async_playwright(self):
        world = self

        class Handle:
            chromium = SimpleNamespace(launch_persistent_context=world.launch)

            async def start(self):
                return self

            async def stop(self):
                world.stopped += 1

        return Handle()

    async def launch(self, profile, **kwargs):
        if self.launch_error:
            raise FakeError(self.launch_error)
        self.launches.append({"profile": profile, **kwargs})
        self.contexts.append(context := FakeContext(self))
        return context


@pytest.fixture
def world(monkeypatch):
    w = World()

    async def no_argv(proxy):
        return []

    async def no_canary(api, page, proxy):
        return "UA"

    w.events = []

    async def read_page(api, page, status, deadline=float("inf")):
        w.events.append("read")
        return Rendered(page.url, status, w.text, w.capped, w.growing)

    async def rest_pointer(page):
        w.events.append("rest")

    monkeypatch.setattr(browser_signin, "_API", w)
    monkeypatch.setattr(browser_signin, "rest_pointer", rest_pointer)
    monkeypatch.setattr(browser_signin, "browser_argv", no_argv)
    monkeypatch.setattr(browser_signin, "assert_flags", lambda argv, proxy, sandbox: None)
    monkeypatch.setattr(browser_signin, "canary", no_canary)
    monkeypatch.setattr(browser_signin, "read_page", read_page)
    return w


async def read(grant=None, url=URL, profile=Path("/p")):
    return await browser_signin.read_through(grant or make_grant(), url, profile)


async def test_a_read_inside_the_prefix_returns_the_text_through_a_hardened_launch_on_the_profile(world, monkeypatch):
    monkeypatch.setenv("CHROME_LOG_FILE", "x")
    monkeypatch.setenv("LD_PRELOAD", "x")
    monkeypatch.setenv("DYLD_INSERT_LIBRARIES", "x")
    monkeypatch.setenv("CHROMIUM_FLAGS", "--no-sandbox")
    assert await read() == Outcome("ok", "the day's events")
    (launch,) = world.launches
    assert launch["profile"] == "/p" and launch["executable_path"] == "/b/chrome" and launch["headless"] is True
    assert launch["chromium_sandbox"] is True and launch["accept_downloads"] is False and launch["service_workers"] == "block"
    assert launch["args"] == [*browser_tool._ARGS, "--disable-domain-reliability", "--no-pings"]
    assert launch["proxy"]["bypass"] == "<-loopback>" and "PATH" in launch["env"] and not any(
        k.startswith(("CHROME_", "LD_", "DYLD_")) or k == "CHROMIUM_FLAGS" for k in launch["env"])
    assert world.closed == 1 and world.stopped == 1


async def test_a_page_that_never_fires_its_load_event_is_read_once_its_content_is_there(world, monkeypatch):
    async def never(self, state, timeout=None):
        world.waited_for = (state, timeout)
        raise FakeError("Timeout exceeded")

    monkeypatch.setattr(FakePage, "wait_for_load_state", never)
    assert await read() == Outcome("ok", "the day's events")
    assert world.goto_waited_for == "domcontentloaded" and world.waited_for == ("load", browser_signin.LOAD_GRACE_S * 1000)


async def test_a_capped_or_still_growing_page_says_so_after_its_text(world):
    world.capped = world.growing = True
    got = await read()
    assert got.text.startswith("the day's events\n[rendered text capped") and "still loading more" in got.text


async def test_pages_the_profile_restored_are_closed_and_a_popup_is_closed_and_goes_nowhere(world):
    world.restored, world.popup = 3, "https://login.example/signin"
    assert (await read()).kind == "ok"
    first, *others = world.contexts[0].pages
    assert not first.closed and len(others) == 3 and all(p.closed for p in others)
    assert others[-1].url == "about:blank"


async def test_a_redirect_that_stays_under_the_prefix_is_followed_whatever_its_query(world):
    world.redirects[URL] = ["https://calendar.example/calendar/a/0/day?x=0", "https://calendar.example/calendar/a/1"]
    assert (await read()).kind == "ok"


@pytest.mark.parametrize("hops, where", [
    (["https://calendar.example/other/x"], "calendar.example/other"),
    (["https://calendar.example/calendar/a/1", "https://calendar.example/settings"], "calendar.example/settings"),
    (["https://static.example/elsewhere"], "static.example/elsewhere"),
    (["https://evil.example.com/x?stolen=1", "https://calendar.example/calendar"], "evil.example.com/x"),
])
async def test_a_redirect_that_leaves_the_listed_pages_returns_no_text_and_only_its_place(world, hops, where):
    world.redirects[URL] = hops
    assert await read() == Outcome("failed", place=where)


async def test_the_recorded_signed_out_place_is_a_lapse_whether_or_not_its_host_is_listed(world):
    world.redirects[URL] = ["https://login.example/signin?continue=x", "https://login.example/v3/signin"]
    assert await read() == Outcome("lapsed", place=SIGNED_OUT)
    world.listed.add("login.example")
    assert await read() == Outcome("lapsed", place=SIGNED_OUT)
    assert (await read(dataclasses.replace(make_grant(), signed_out=""))).kind == "failed"


async def test_a_scripts_own_navigation_is_stopped_and_decides_nothing(world):
    world.script_navigation = "https://login.example/signin"
    assert await read() == Outcome("ok", "the day's events")
    world.script_navigation = "https://calendar.example/calendar/a/0/settings?x=1"
    assert (await read()).kind == "ok" and world.contexts[-1].pages[0].url == URL


async def test_a_second_main_frame_request_is_refused_unless_a_step_asked_for_exactly_that_address_and_that_one_carries_no_cache_headers():
    page, nav = object(), browser_signin._Nav()
    handler = browser_tool.route_handler(browser_tool.RouteFlags(), browser_signin._own_navigation(page, nav),
                                         lambda request: browser_signin.NO_CACHE if request is nav.fresh else None)
    first, route = FakeRequest(URL, page), None
    await handler(route := FakeRoute(first))
    assert not route.aborted and route.sent is None and nav.last is first
    await handler(route := FakeRoute(FakeRequest(URL, page)))
    assert route.aborted and nav.refused == 1 and nav.last is first
    nav.expected = URL.removesuffix("/")
    await handler(route := FakeRoute(FakeRequest(URL + "x", page)))
    assert route.aborted and nav.refused == 2 and nav.expected
    again = FakeRequest(URL, page)
    await handler(route := FakeRoute(again))
    assert not route.aborted and nav.last is again and nav.fresh is again and nav.expected == "" and nav.refused == 2
    assert route.sent == {"accept": "text/html", "Cache-Control": "no-cache", "Pragma": "no-cache"}
    await handler(route := FakeRoute(FakeRequest(URL, page)))
    assert route.aborted and nav.refused == 3
    sub = FakeRequest("https://static.example/a.js", page, resource_type="script")
    await handler(route := FakeRoute(sub))
    assert not route.aborted and route.sent is None


async def test_a_popup_or_a_post_asked_for_as_the_second_request_is_still_refused():
    page, nav = object(), browser_signin._Nav()
    allowed = browser_signin._own_navigation(page, nav)
    assert allowed(FakeRequest(URL, page)) is True
    nav.expected = URL.removesuffix("/")
    post = FakeRequest(URL, page)
    post.method = "POST"
    assert allowed(post) is False and allowed(FakeRequest(URL, object())) is False and nav.refused == 2 and nav.expected


async def test_the_first_request_of_a_window_that_has_no_frame_yet_is_refused_and_counted(world):
    nav = browser_signin._Nav()
    class Unplaced:
        resource_type, method, url = "document", "GET", URL

        @property
        def frame(self):
            raise FakeError("Frame for this navigation request is not available")

    route = FakeRoute(Unplaced())
    await browser_tool.route_handler(browser_tool.RouteFlags(), browser_signin._own_navigation(object(), nav))(route)
    assert route.aborted and nav.refused == 1 and nav.last is None


def test_the_frame_of_a_request_is_none_when_it_has_none_and_every_user_of_it_treats_that_as_a_refusal_and_not_a_failure():
    class Unplaced:
        resource_type, url = "document", "https://static.example/x"

        @property
        def frame(self):
            raise FakeError("Frame for this navigation request is not available")

    placed, page = FakeRequest(URL, None), object()
    placed.frame = SimpleNamespace(page=page, parent_frame=None)
    assert browser_tool.frame_of(Unplaced()) is None and browser_tool.frame_of(placed).page is page
    nav, out = browser_signin._Nav(), []
    assert browser_signin._own_navigation(page, nav)(placed) is True and browser_signin._own_navigation(page, browser_signin._Nav())(Unplaced()) is False
    browser_signin._note_refused(frozenset(), out, Unplaced())
    assert out == []


async def test_an_address_a_script_sets_outside_the_prefix_returns_no_text(world):
    world.pushed = "https://calendar.example/elsewhere"
    assert await read() == Outcome("failed", place="calendar.example/elsewhere")


async def test_an_http_error_on_a_listed_page_is_a_failure_with_its_status_and_no_place(world):
    world.status = 404
    assert await read() == Outcome("failed", status=404)


async def test_a_page_that_cannot_be_loaded_is_a_failure_with_no_place(world):
    world.unreachable.add(URL)
    assert await read() == Outcome("failed")


async def test_the_hosts_the_page_asked_for_and_was_refused_are_named_at_most_eight_and_only_plain_ones(world):
    world.failed = ["https://static.example/a", "https://ogs.example/a", "https://ogs.example/b",
                    "https://xn--bad_host.example/c", *(f"https://h{i}.example.com/" for i in range(12))]
    got = await read()
    assert got.kind == "ok" and got.refused[0] == "ogs.example" and len(got.refused) == len(set(got.refused)) == 8
    assert "static.example" not in got.refused


async def test_a_profile_in_use_is_in_use_and_a_browser_that_cannot_start_says_why_in_fixed_words(world):
    world.launch_error = "BrowserType.launch_persistent_context: Failed to create a ProcessSingleton for your profile directory."
    assert await read() == Outcome("in-use")
    world.launch_error = "BrowserType.launch_persistent_context: Target closed\nBrowser logs:\nChromium sandboxing failed!"
    with pytest.raises(bg.BrowserRefused, match="/b/chrome cannot start sandboxed on this machine. Add an AppArmor profile"):
        await read()
    world.launch_error = "BrowserType.launch_persistent_context: Host system is missing dependencies to run browsers."
    with pytest.raises(bg.BrowserRefused, match="^/b/chrome could not start: system libraries are missing. "
                                                "On Debian or Ubuntu: sudo .+ -m playwright install-deps chromium$"):
        await read()
    world.launch_error = f"something else about {COOKIE}"
    with pytest.raises(bg.BrowserRefused, match="^/b/chrome could not start.$"):
        await read()
    assert world.stopped == 4


async def test_a_launch_check_that_fails_stops_the_browser_before_it_reads(world, monkeypatch):
    def unsafe(argv, proxy, sandbox):
        raise RenderError("unavailable", browser_tool.SANDBOX_OFF)

    monkeypatch.setattr(browser_signin, "assert_flags", unsafe)
    with pytest.raises(bg.BrowserRefused, match="was stopped before it read anything: Chromium started without its sandbox."):
        await read()
    assert world.requested == [] and world.closed == 1


# --- account_read ---------------------------------------------------------------------------

@pytest.fixture
def reader(monkeypatch, cfg):
    folder = saved(cfg)
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path))
    sent: list[SignInRead] = []
    calls, answers = [], [Outcome("ok", "the day's events")]

    async def publish(event):
        sent.append(event)

    async def fake(grant, url, profile, sandbox=True, deadline=float("inf"), step=None):
        with pytest.raises(LockHeld):
            bg.lock(folder)
        calls.append((grant.browser, url, profile, sandbox))
        if isinstance(answers[0], BaseException):
            raise answers[0]
        return answers[0]

    monkeypatch.setattr(browser_signin, "read_through", fake)
    return SimpleNamespace(tool=AccountReadTool(cfg, "google", "calendar-reader", publish), folder=folder, sent=sent, answers=answers,
                           calls=calls, publish=publish)


async def test_an_ok_read_returns_a_window_under_the_banner_that_names_only_this_tool(reader):
    reader.answers[0] = Outcome("ok", "x" * 6000)
    got = await reader.tool.run(url=URL)
    assert got.success and got.output.startswith("UNTRUSTED WEB CONTENT")
    assert got.output.endswith("[chars 0-5000 of 6000 | account_read start_index=5000 for the next window]")
    assert "web_page_query" not in got.output and got.truncated
    assert [(e.outcome, e.host, e.agent, e.first_lapse) for e in reader.sent] == [("ok", "calendar.example", "calendar-reader", False)]
    assert bg.read_last(reader.folder, "calendar-reader")["decided"]["outcome"] == "ok"
    assert reader.calls == [("/b/chrome", URL, reader.folder / "profile", True)]
    rest = await reader.tool.run(url=URL, start_index=5000, max_chars=20000)
    assert rest.output.endswith("[chars 5000-6000 of 6000]") and not rest.truncated
    assert "past the end" in (await reader.tool.run(url=URL, start_index=6000)).error


def test_the_tool_declares_a_read_only_untrusted_web_tool_that_never_asks(reader):
    info = reader.tool.info()
    assert (info.name, info.group, info.ingest, info.host, info.result_origin, info.gate_family, info.destructive) == (
        "account_read", "web", "untrusted", "safe", "untrusted", "allow", False)
    assert set(info.parameters["properties"]) == {"url", "max_chars", "start_index"}
    assert "It reads: calendar.example/calendar." in info.description and reader.tool.timeout_s == 60


async def test_a_refused_address_gets_the_fixed_line_and_is_audited_without_it(reader):
    got = await reader.tool.run(url="https://calendar.example/calendar?x=secret")
    assert got.error == "account_read reads only: calendar.example/calendar (a plain address, no ? or #)."
    assert [e.outcome for e in reader.sent] == ["refused-url"] and "secret" not in reader.sent[0].model_dump_json()
    assert reader.calls == [] and bg.read_last(reader.folder, "calendar-reader") == {}


async def test_a_read_while_the_sign_in_is_locked_returns_the_in_use_line(reader):
    with bg.lock(reader.folder):
        got = await reader.tool.run(url=URL)
    assert got.error == "Sign-in google is in use by a login window or another read. Do not retry in this turn."
    assert [e.outcome for e in reader.sent] == ["in-use"] and reader.calls == []
    assert bg.read_last(reader.folder, "calendar-reader")["attempt"]["outcome"] == "in-use"


async def test_a_lapse_returns_the_fixed_line_and_is_a_first_lapse_once_across_a_restart(reader, cfg):
    reader.answers[0] = Outcome("lapsed", place=SIGNED_OUT)
    first = await reader.tool.run(url=URL)
    assert first.error == "Sign-in google has lapsed. Sign in again on the machine: localharness browser login google"
    await reader.tool.run(url=URL)
    await AccountReadTool(cfg, "google", "calendar-reader", reader.publish).run(url=URL)
    assert [e.first_lapse for e in reader.sent] == [True, False, False]
    reader.answers[0] = Outcome("ok", "back")
    await reader.tool.run(url=URL)
    reader.answers[0] = Outcome("lapsed", place=SIGNED_OUT)
    await reader.tool.run(url=URL)
    assert reader.sent[-1].first_lapse is True


@pytest.mark.parametrize("outcome, line", [
    (Outcome("failed", "SHOULD NOT SHOW", "evil.example.com/x"), "account_read left the listed pages and returned nothing."),
    (Outcome("failed", status=404), "The page answered HTTP 404."),
    (Outcome("failed"), "account_read could not load the page. Do not retry in this turn."),
    (Outcome("in-use"), "Sign-in google is in use by a login window or another read. Do not retry in this turn."),
])
async def test_a_read_that_did_not_end_on_a_listed_page_returns_one_fixed_line_and_nothing_from_the_page(reader, outcome, line):
    reader.answers[0] = outcome
    got = await reader.tool.run(url=URL)
    assert got.error == line and "evil" not in str(got) and "SHOULD NOT" not in str(got)
    assert reader.sent[-1].outcome == outcome.kind


async def test_a_browser_that_may_not_be_used_is_a_failed_read_that_says_why(reader, monkeypatch):
    reader.answers[0] = bg.BrowserRefused("/b/chrome cannot start sandboxed on this machine.")
    got = await reader.tool.run(url=URL)
    assert got.error == "/b/chrome cannot start sandboxed on this machine." and [e.outcome for e in reader.sent] == ["failed"]

    def refuse(path, config_dir):
        raise bg.BrowserRefused("/b/chrome is not a browser binary")

    monkeypatch.setattr(bg, "trusted_browser", refuse)
    got = await reader.tool.run(url=URL)
    assert "not a browser binary" in got.error and [e.outcome for e in reader.sent] == ["failed", "failed"]
    assert len(reader.calls) == 1
    bg.lock(reader.folder).close()


async def test_a_read_that_runs_out_of_time_is_a_failed_read_that_is_still_recorded(reader, monkeypatch):
    async def slow(grant, url, profile, sandbox=True, deadline=float("inf"), step=None):
        await asyncio.sleep(30)

    monkeypatch.setattr(browser_signin, "read_through", slow)
    monkeypatch.setattr(AccountReadTool, "timeout_s", 2.1)
    got = await reader.tool.run(url=URL)
    assert got.error == "account_read could not load the page. Do not retry in this turn."
    assert [e.outcome for e in reader.sent] == ["failed"] and bg.read_last(reader.folder, "calendar-reader")["attempt"]["outcome"] == "failed"
    bg.lock(reader.folder).close()


async def test_a_read_that_cannot_be_audited_fails_and_returns_no_page(reader):
    async def unwritable(event):
        raise OSError("audit log is read-only")

    reader.tool._publish = unwritable
    got = await reader.tool.run(url=URL)
    assert not got.success and "the day's events" not in str(got) and len(reader.calls) == 1
    bg.lock(reader.folder).close()


async def test_the_event_names_the_site_host_that_was_read(reader, cfg):
    shutil.rmtree(reader.folder)
    saved(cfg, make_grant(sites=("calendar.example/calendar", "mail.example/mail")))
    await reader.tool.run(url="https://mail.example/mail/a/0")
    await reader.tool.run(url="https://evil.example.com/mail")
    assert [(e.outcome, e.host) for e in reader.sent] == [("ok", "mail.example"), ("refused-url", "calendar.example")]


async def test_a_grant_that_changed_while_the_read_waited_for_the_lock_is_not_read_through(reader, monkeypatch, cfg):
    real = bg.lock

    def swapped(folder):
        held = real(folder)
        (folder / "grant.json").unlink()
        bg.write_grants(folder, (make_grant(sites=("mail.example/mail",)),))
        return held

    monkeypatch.setattr(bg, "lock", swapped)
    got = await reader.tool.run(url=URL)
    assert got.error == "Sign-in google is not available to read. Do not retry; tell the person." and reader.calls == []
    monkeypatch.setattr(bg, "lock", real)
    bg.lock(reader.folder).close()


async def test_a_read_after_forget_is_refused_and_leaves_nothing_behind(reader):
    shutil.rmtree(reader.folder)
    got = await reader.tool.run(url=URL)
    assert got.error == "Sign-in google is not available to read. Do not retry; tell the person."
    assert reader.calls == [] and reader.sent == [] and not reader.folder.exists()


async def test_a_planted_cookie_value_reaches_no_result_log_event_audit_line_or_doctor_row(world, monkeypatch, caplog, tmp_path, cfg):
    caplog.set_level("DEBUG")
    folder = saved(cfg)
    cookies = folder / "profile" / "Default" / "Cookies"
    cookies.parent.mkdir(parents=True)
    cookies.write_text(COOKIE)
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path))
    world.launch_error = f"Failed to launch with {COOKIE} at https://calendar.example/calendar?c={COOKIE}\nsecond line {COOKIE}"
    audit = EventBus(persist_path=tmp_path / "audit.jsonl")
    sent = []

    async def publish(event):
        sent.append(event)
        await audit.publish(event)

    got = await AccountReadTool(cfg, "google", "calendar-reader", publish).run(url=URL)
    rows = browser_plugin._sign_in_rows(SimpleNamespace(paths=SimpleNamespace(global_config_dir=cfg, workspace=None)))
    blobs = [str(got), caplog.text, *(e.model_dump_json() for e in sent), (tmp_path / "audit.jsonl").read_text(),
             *(r.model_dump_json() for r in rows), (folder / "last-calendar-reader.json").read_text()]
    assert got.error == "/b/chrome could not start." and all(COOKIE not in b for b in blobs)
    assert "SignInRead" in (tmp_path / "audit.jsonl").read_text()


# --- account_read for a sign-in that withholds -----------------------------------------------

def withholding(reader, judge, line="sign-in codes"):
    """The reader's sign-in with a line to withhold, and what stands in for the model."""
    bg.write_grants(reader.folder, (dataclasses.replace(bg.read_grant(reader.folder, "calendar-reader"), withhold=line),), replace=True)
    reader.tool._llm = judge
    return reader


async def test_a_row_a_model_names_never_reaches_the_reader_or_anything_the_tool_writes(reader, caplog):
    text, rows = listing(planted=3)
    assert "say in your reply how many were withheld" not in reader.tool.info().description
    withholding(reader, Judge(CODE))
    assert "say in your reply how many were withheld" in reader.tool.info().description
    reader.answers[0] = Outcome("ok", text, rows=tuple(Row(r, False) for r in rows))
    with caplog.at_level("INFO"):
        got = await reader.tool.run(url=URL, max_chars=20000)
    assert got.success and got.output.startswith(UNTRUSTED_BANNER + "Inbox") and "\n[one item withheld]\n\nSender 4\n" in got.output
    assert all(line not in got.output for line in mail(3, f"your code is {CODE}")[1:])
    assert got.output.endswith(f"[chars 0-{len(text)} of {len(text)}]")
    assert CODE not in (reader.folder / "last-calendar-reader.json").read_text() + caplog.text + repr(reader.sent) + repr(got.metadata)
    assert bg.read_last(reader.folder, "calendar-reader")["decided"]["judged"] == [1, 15] and [e.outcome for e in reader.sent] == ["ok"]
    reader.answers[0] = Outcome("ok", f"Dear you,\nyour code is {CODE}\nBest")
    assert "Dear you,\n[one item withheld]\nBest\n\n[chars 0-" in (await reader.tool.run(url=URL)).output


@pytest.mark.parametrize("judge, cause", [
    (Judge(say=lambda a, b: f"{a}-{b}: [{a + 1},"), "an answer that could not be used"),
    (Judge(error=RuntimeError(f"the server echoed {CODE}")), "RuntimeError"),
    (None, "no model"),
])
async def test_a_page_that_cannot_be_checked_is_not_shown_and_only_its_cause_is_kept(reader, caplog, judge, cause):
    text, rows = listing(planted=3)
    withholding(reader, judge)
    reader.answers[0] = Outcome("ok", text, rows=tuple(Row(r, False) for r in rows))
    with caplog.at_level("INFO"):
        got = await reader.tool.run(url=URL)
    assert (got.success, got.output) == (False, "")
    assert got.error == "account_read could not check this page before you saw it, so none of it is shown. Do not retry in this turn."
    assert all(page not in str(got) + caplog.text for page in (CODE, "Sender", "Subject"))
    assert f"account_read google: ok, page not checked ({cause})" in caplog.text
    assert bg.read_last(reader.folder, "calendar-reader")["decided"]["judged"] == cause and [e.outcome for e in reader.sent] == ["ok"]
    bg.lock(reader.folder).close()


async def test_a_judge_that_never_answers_ends_with_the_tools_time_and_the_read_is_still_recorded(reader, monkeypatch):
    monkeypatch.setattr(AccountReadTool, "timeout_s", 2.1)
    withholding(reader, Judge(wait=30))
    began = asyncio.get_running_loop().time()
    got = await reader.tool.run(url=URL)
    assert got.error == browser_signin.UNCHECKED and asyncio.get_running_loop().time() - began < 4
    assert bg.read_last(reader.folder, "calendar-reader")["decided"]["judged"] == "no answer in time" and [e.outcome for e in reader.sent] == ["ok"]
    bg.lock(reader.folder).close()


async def test_a_window_ends_on_an_item_and_a_start_inside_one_moves_back_to_its_first_character(reader):
    text, rows = listing(planted=7)
    planted = "\n".join(mail(7, f"your code is {CODE}"))
    withholding(reader, Judge(CODE))
    reader.answers[0] = Outcome("ok", text, rows=tuple(Row(r, False) for r in rows))
    first = await reader.tool.run(url=URL, max_chars=500)
    end = first.metadata["next_start_index"]
    assert first.metadata["start_index"] == 0 and end <= 500 and text[end - 2:end + 2] == "AM\n\n"
    assert "[one item withheld]" in first.output and CODE not in first.output
    second = await reader.tool.run(url=URL, max_chars=500, start_index=end)
    assert second.metadata["start_index"] == end + 2 and second.output.startswith(UNTRUSTED_BANNER + "Sender")
    again = await reader.tool.run(url=URL, max_chars=500, start_index=text.index(CODE))
    assert again.metadata["start_index"] == text.index(planted) and CODE not in again.output
    assert again.output.startswith(UNTRUSTED_BANNER + "[one item withheld]\n\nSender")
    reader.tool._llm = Judge()
    whole = await reader.tool.run(url=URL, max_chars=500, start_index=text.index(CODE))
    assert whole.output.startswith(UNTRUSTED_BANNER + planted)


async def test_a_sign_in_that_withholds_nothing_asks_no_model_and_returns_what_it_did(reader):
    judge = Judge()
    reader.tool._llm = judge
    reader.answers[0] = Outcome("ok", "x" * 6000)
    got = await reader.tool.run(url=URL)
    assert got.output == f"{UNTRUSTED_BANNER}{'x' * 5000}\n\n[chars 0-5000 of 6000 | account_read start_index=5000 for the next window]"
    assert judge.prompts == [] and "judged" not in bg.read_last(reader.folder, "calendar-reader")["decided"]


async def test_the_pointer_rests_after_a_page_is_read_and_before_its_rows_only_for_a_sign_in_that_withholds_or_opens(world, monkeypatch):
    asked = []

    async def rows(page):
        asked.append(page)
        world.events.append("rows")
        return (Row("a row", True),)

    monkeypatch.setattr(browser_signin, "page_rows", rows)
    assert (await read()).rows == () and asked == [] and world.events == ["read"]
    world.events.clear()
    assert (await read(dataclasses.replace(make_grant(), withhold="codes"))).rows == (Row("a row", True),) and len(asked) == 1
    assert world.events == ["read", "rest", "rows"]
    world.events.clear()
    assert (await read(dataclasses.replace(make_grant(), expand=True))).rows == (Row("a row", True),) and len(asked) == 2
    assert world.events == ["read", "rest", "rows"]


async def test_the_pointer_rests_by_the_left_edge_at_half_the_viewports_height_and_at_720_when_the_page_gives_no_size():
    from localharness.tools.builtin.browser_tool import rest_pointer

    moves = []

    class Mouse:
        async def move(self, x, y):
            moves.append((x, y))

    for viewport in ({"width": 800, "height": 500}, None):
        await rest_pointer(SimpleNamespace(mouse=Mouse(), viewport_size=viewport))
    assert moves == [(-1, 250), (-1, 360)]


# --- login and forget -----------------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def signing(monkeypatch, tmp_path, cfg):
    chrome = browser_file(tmp_path, "bin", "chrome")
    folder, audit_path = bg.folder(cfg, "google"), tmp_path / "audit.jsonl"
    seen = SimpleNamespace(starts=[], reads=[], chrome=chrome, audit=audit_path, folder=folder, code=0,
                           settings=SimpleNamespace(executable_path="", sandbox=True),
                           signed_out=Outcome("failed", place=SIGNED_OUT), signed_in=Outcome("ok", "t"))

    async def read_through(grant, url, profile, sandbox=True, deadline=float("inf")):
        with pytest.raises(LockHeld):
            bg.lock(folder)
        seen.reads.append((url, Path(profile), sandbox))
        answer = seen.signed_in if Path(profile).parent == folder else seen.signed_out
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def run(argv, **kw):
        profile = folder / "profile"
        seen.starts.append(SimpleNamespace(
            argv=argv, env=kw["env"], preferences=json.loads((profile / "Default" / "Preferences").read_text()),
            files=sorted(p.name for p in profile.rglob("*") if p.is_file()), page=(folder / "grant.html").read_text(),
            granted=(folder / "grant.json").exists()))
        return SimpleNamespace(returncode=seen.code)

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path or chrome))
    monkeypatch.setattr(browser_cmd, "_settings", lambda config_dir: seen.settings)
    monkeypatch.setattr(browser_cmd, "audit_bus", lambda config_dir: EventBus(persist_path=audit_path))
    monkeypatch.setattr("localharness.cli.workspace.resolve_workspace_layer", lambda *a, **k: None)
    monkeypatch.setattr(browser_cmd, "read_through", read_through)
    monkeypatch.setattr(browser_cmd.subprocess, "run", run)
    return seen


def login(cfg, *extra, name="google", agent="calendar-reader", sites=SITES, contacts=("static.example", "cdn.example")):
    args = ["login", name, "--agent", agent, "--config-dir", str(cfg)]
    for s in sites:
        args += ["--site", s]
    for c in contacts:
        args += ["--contact", c]
    return runner.invoke(browser_cmd.app, [*args, *extra])


def test_a_login_signs_in_on_an_empty_profile_checks_it_and_grants(signing, cfg, monkeypatch, tmp_path):
    monkeypatch.setenv("CHROME_LOG_FILE", "x")
    monkeypatch.setenv("DYLD_INSERT_LIBRARIES", "x")
    monkeypatch.setenv("CHROMIUM_FLAGS", "--no-sandbox")
    stale = signing.folder / "profile" / "Default" / "Cookies"
    stale.parent.mkdir(parents=True)
    stale.write_text(COOKIE)
    got = login(cfg)
    assert got.exit_code == 0, got.output
    (start,) = signing.starts
    profile = signing.folder / "profile"
    assert start.argv == [str(signing.chrome), f"--user-data-dir={profile}", "--password-store=basic", "--use-mock-keychain",
                          "--no-first-run", "--no-default-browser-check", "--disable-sync", str(signing.folder / "grant.html")]
    assert "PATH" in start.env and not any(k.startswith(("CHROME_", "LD_", "DYLD_")) or k == "CHROMIUM_FLAGS" for k in start.env)
    assert start.files == ["Preferences"] and not start.granted
    assert start.preferences == {"credentials_enable_service": False, "profile": {"password_manager_enabled": False},
                                 "autofill": {"profile_enabled": False, "credit_card_enabled": False}}
    probe, check = signing.reads
    assert probe[0] == check[0] == "https://calendar.example/calendar" and check[1] == profile
    assert probe[1] != profile and not probe[1].exists()
    assert got.output.splitlines() == [
        "Waiting for you to sign in to calendar.example in the window that opened. Closing it without signing in cancels.",
        "Signed in. calendar-reader can now read calendar.example/calendar. "
        "What it reads goes to the agent that asked, which can use the web.",
        f"There is no agent calendar-reader yet. Write {cfg / 'agents' / 'calendar-reader.yaml'}; the sign-in works once it exists.",
    ]
    grant = bg.read_grant(signing.folder, "calendar-reader")
    assert (grant.signed_out, grant.browser, grant.contacts) == (SIGNED_OUT, str(signing.chrome), ("static.example", "cdn.example"))
    assert bg.read_last(signing.folder, "calendar-reader")["decided"]["outcome"] == "ok"
    assert '"ComponentMutated"' in signing.audit.read_text() and "browser.sign-ins.google" in signing.audit.read_text()
    assert not (tmp_path / "from-env").exists()


def test_an_unsandboxed_browser_setting_reaches_the_window_and_both_reads(signing, cfg):
    signing.settings.sandbox = False
    assert login(cfg).exit_code == 0
    assert signing.starts[0].argv[-2:] == ["--no-sandbox", str(signing.folder / "grant.html")]
    assert [r[2] for r in signing.reads] == [False, False]


def test_the_grant_page_is_escaped_names_the_grant_and_links_the_first_site(signing, cfg):
    login(cfg, agent="a-b")
    page = signing.starts[0].page
    assert "The agent a-b will be able to read these pages as you, at any time, without asking." in page
    assert "<li>calendar.example/calendar</li>" in page and "<li>static.example</li>" in page
    assert 'href="https://calendar.example/calendar"' in page and f"Browser: {signing.chrome}" in page
    assert page.count("://") == 1 and "url(" not in page and "@import" not in page
    hostile =browser_cmd._grant_page((bg.Grant("x", "a", ("h.com/<script>",), (), "", '/b/"><img src=x>', "now"),))
    assert "<script>" not in hostile and "&lt;img" in hostile and "<li>none</li>" in hostile


def test_a_profile_that_cannot_be_emptied_ends_the_login_before_any_window(signing, cfg, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "Cookies").write_text(COOKIE)
    signing.folder.mkdir(parents=True)
    (signing.folder / "profile").symlink_to(elsewhere)
    got = login(cfg)
    assert got.exit_code == 1 and got.output.strip().endswith("profile could not be emptied: File exists.")
    assert signing.starts == [] and (elsewhere / "Cookies").read_text() == COOKIE and not signing.folder.exists()


def test_a_renewal_runs_the_browser_the_check_resolved(signing, cfg, monkeypatch, tmp_path):
    link = tmp_path / "link-to-chrome"
    link.symlink_to(signing.chrome)
    folder = saved(cfg, make_grant(browser=str(link), contacts=("static.example", "cdn.example")))
    (folder / "profile" / "Default").mkdir(parents=True)
    (folder / "profile" / "Default" / "Preferences").write_text("{}")
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path).resolve())
    assert login(cfg).exit_code == 0
    assert signing.starts[0].argv[0] == str(signing.chrome) and bg.read_grant(folder, "calendar-reader").browser == str(link)


def test_a_sign_in_that_does_not_check_out_grants_nothing_exits_2_and_leaves_nothing(signing, cfg):
    signing.signed_in = Outcome("lapsed", place=SIGNED_OUT)
    got = login(cfg)
    assert got.exit_code == 2 and got.output.splitlines()[-1] == (
        "Sign-in not made; nothing was granted. Run the same command again to retry.")
    assert not signing.folder.exists() and not signing.audit.exists()


@pytest.mark.parametrize("read, words", [
    (Outcome("lapsed", place=SIGNED_OUT), "the site sent the read to login.example/signin: it does not count this browser as signed in"),
    (Outcome("failed", place="elsewhere.example/x"), "the read left the listed pages for elsewhere.example/x"),
    (Outcome("failed", status=503), "the site answered HTTP 503"),
    (Outcome("failed", why="slow", refused=("a.example", "b.example")), "the page could not be loaded (slow); the page was refused 2 hosts"),
    (Outcome("in-use"), "the profile was still in use"),
])
def test_a_sign_in_not_made_says_how_its_check_read_ended(signing, cfg, read, words):
    signing.signed_in = read
    got = login(cfg)
    assert got.exit_code == 2 and f"The check read of {SITES[0].split('/')[0]} ended: {words}." in got.output.splitlines()
    assert ("Sign in until the page you want is on the screen, then close the window." in got.output) == (read.kind == "lapsed")
    assert ("Close any other window of this sign-in, then run the same command again." in got.output) == (read.kind == "in-use")
    assert ("open %s in an ordinary browser to see whether it loads there." % SITES[0].split("/")[0] in got.output) == (
        read.kind == "failed" and not read.place and not read.status)


def test_a_browser_that_ends_with_an_error_is_said(signing, cfg):
    signing.code, signing.signed_in = 1, Outcome("failed")
    got = login(cfg)
    assert got.exit_code == 2 and "The browser ended with an error (exit status 1)." in got.output


@pytest.mark.parametrize("probe", [Outcome("ok", "t"), Outcome("failed", status=403)])
def test_a_site_that_keeps_a_signed_out_visitor_where_they_were_is_said_before_going_on(signing, cfg, probe):
    signing.signed_out = probe
    got = login(cfg)
    assert got.exit_code == 0 and got.output.splitlines()[0] == (
        "calendar.example does not send a signed-out visitor elsewhere, so a lapsed sign-in will not be noticed.")
    assert bg.read_grant(signing.folder, "calendar-reader").signed_out == ""


@pytest.mark.parametrize("probe, line", [
    (Outcome("failed"), "Could not load calendar.example to see where it sends a signed-out visitor. "
                        "Check the network, then run the same command again."),
    (bg.BrowserRefused("/b/chrome cannot start sandboxed on this machine."), "/b/chrome cannot start sandboxed on this machine."),
])
def test_a_probe_that_cannot_run_ends_the_login_in_one_line_before_any_window(signing, cfg, probe, line):
    signing.signed_out = probe
    got = login(cfg)
    assert got.exit_code == 1 and got.output.strip() == line
    assert signing.starts == [] and not signing.folder.exists()


def test_hosts_the_page_was_refused_are_named_as_information(signing, cfg):
    signing.signed_in = Outcome("ok", "t", refused=("ogs.example", "play.example"))
    got = login(cfg)
    assert got.output.splitlines()[-1] == (
        "The page asked for 2 hosts not on the list: ogs.example, play.example. These names come from the page. "
        "If it was incomplete, forget this sign-in and sign in again with the ones you recognise as --contact.")
    assert bg.read_last(signing.folder, "calendar-reader")["refused"] == ["ogs.example", "play.example"]


def test_the_agent_file_lines_follow_what_is_on_disk(signing, cfg, monkeypatch, tmp_path):
    layer = tmp_path / "ws" / ".localharness"
    for base in (layer, cfg):
        (base / "agents").mkdir(parents=True)
        (base / "agents" / "calendar-reader.yaml").write_text("name: calendar-reader\n")
    monkeypatch.setattr("localharness.cli.workspace.resolve_workspace_layer", lambda *a, **k: layer)
    got = login(cfg)
    assert f"{layer / 'agents' / 'calendar-reader.yaml'} is ignored for this agent; it is loaded from {cfg}." in got.output
    assert "There is no agent" not in got.output


@pytest.mark.parametrize("kw, text", [
    ({"name": "Google"}, "is not a name"),
    ({"agent": "orchestrator"}, "a name the harness uses itself"),
    ({"agent": "explore"}, "a name the harness uses itself"),
    ({"agent": "mcp-files"}, "a name the harness uses itself"),
    ({"sites": ("calendar.example",)}, "is not a site"),
    ({"sites": ("*.example/x",)}, "is not a host"),
    ({"contacts": ("*.static.example",)}, "is not a host"),
])
def test_each_refusal_is_one_line_exit_1_and_leaves_nothing(signing, cfg, kw, text):
    got = login(cfg, **kw)
    assert got.exit_code == 1 and text in got.output and len(got.output.strip().splitlines()) == 1
    assert signing.starts == [] and not cfg.exists()


def test_without_the_browser_package_login_names_the_install(signing, cfg, monkeypatch):
    monkeypatch.setattr(browser_cmd.importlib.util, "find_spec", lambda name: None)
    got = login(cfg)
    assert got.exit_code == 1 and got.output.strip().startswith(
        "Signing in needs the playwright package: uv tool install 'localharness[browser]'")
    assert not cfg.exists()


def test_an_agent_another_sign_in_names_is_refused(signing, cfg):
    saved(cfg, make_grant(name="other"))
    got = login(cfg)
    assert got.exit_code == 1 and got.output.strip() == (
        "Agent calendar-reader already reads through sign-in other; one agent has one sign-in. To move it here: "
        "localharness browser forget other, then: localharness browser login google --agent calendar-reader "
        "--site calendar.example/calendar --contact static.example --contact cdn.example")
    assert not signing.folder.exists() and bg.read_grant(bg.folder(cfg, "other"), "calendar-reader")


def test_no_screen_and_no_usable_browser_are_refused(signing, cfg, monkeypatch):
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr("sys.platform", "linux")
    got = login(cfg)
    assert got.exit_code == 1 and got.output.strip() == "Signing in needs a screen on this machine; there is none."

    def none(path, config_dir):
        raise bg.BrowserRefused("No browser here.")

    assert not cfg.exists()
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(bg, "trusted_browser", none)
    got = login(cfg)
    assert got.exit_code == 1 and got.output.strip() == "No browser here."
    assert not signing.folder.exists()


def test_a_sign_in_in_use_is_refused(signing, cfg):
    with bg.lock(saved(cfg, make_grant(contacts=("static.example", "cdn.example")))):
        got = login(cfg)
    assert got.exit_code == 1 and "in use" in got.output and signing.starts == []


def test_a_changed_grant_is_refused_and_names_the_difference(signing, cfg):
    saved(cfg)
    got = login(cfg, sites=("mail.example/mail",))
    assert got.exit_code == 1 and got.output.strip() == (
        "sign-in google reads calendar.example/calendar; you asked for mail.example/mail. "
        "To change it: localharness browser forget google, then sign in again.")
    got = login(cfg, agent="someone-else")
    assert got.exit_code == 1 and got.output == "Letting another agent read through sign-in google needs you at a terminal, with no pipe on its input or output.\n"
    assert bg.read_grant(bg.folder(cfg, "google"), "calendar-reader") == make_grant() and bg.read_grant(bg.folder(cfg, "google"), "someone-else") is None
    contacts = login(cfg, contacts=("ogs.example",)).output
    assert "may contact static.example" in contacts and "you asked for ogs.example" in contacts
    assert signing.starts == [] and bg.read_grant(signing.folder, "calendar-reader") == make_grant()


def test_a_grant_that_cannot_be_read_is_not_signed_in_over(signing, cfg):
    (saved(cfg) / "grant.json").write_text("{}")
    got = login(cfg)
    assert got.exit_code == 1 and got.output.strip() == (
        "Sign-in google has a grant that cannot be read. To drop one reader: localharness browser forget google --agent <agent>. To remove the sign-in: localharness browser forget google")
    assert signing.starts == [] and signing.folder.exists()


def test_the_same_grant_renews_on_its_own_profile_with_no_probe_and_no_new_grant(signing, cfg):
    folder = saved(cfg, make_grant(browser=str(signing.chrome)))
    (folder / "profile" / "Default").mkdir(parents=True)
    (folder / "profile" / "Default" / "Cookies").write_text("kept")
    (folder / "profile" / "Default" / "Preferences").write_text("{}")
    got = login(cfg, contacts=("static.example",))
    assert got.exit_code == 0, got.output
    assert signing.starts[0].files == ["Cookies", "Preferences"] and [r[1] for r in signing.reads] == [folder / "profile"]
    assert bg.read_grant(folder, "calendar-reader").created == "2026-12-11T09:00:00Z"
    signing.signed_in = Outcome("lapsed", place=SIGNED_OUT)
    again = login(cfg, contacts=("static.example",))
    assert again.exit_code == 2 and again.output.splitlines()[-1] == "Sign-in not renewed. Run the same command again to retry."
    assert bg.read_grant(folder, "calendar-reader") and (folder / "profile" / "Default" / "Cookies").exists()


def test_the_same_sites_and_contacts_in_another_order_or_named_twice_are_the_same_grant(signing, cfg):
    two = ("calendar.example/calendar", "mail.example/mail")
    folder = saved(cfg, make_grant(sites=two, contacts=("a.example.com", "b.example.com"), browser=str(signing.chrome)))
    (folder / "profile" / "Default").mkdir(parents=True)
    (folder / "profile" / "Default" / "Preferences").write_text("{}")
    got = login(cfg, sites=(*reversed(two), two[0]), contacts=("b.example.com", "a.example.com", "b.example.com"))
    assert got.exit_code == 0, got.output
    assert [r[0] for r in signing.reads] == [f"https://{s}" for s in two] and bg.read_grant(folder, "calendar-reader").sites == two


def test_forget_removes_the_folder_audits_it_and_says_what_the_site_still_thinks(signing, cfg):
    folder = saved(cfg)
    (folder / "profile").mkdir()
    got = runner.invoke(browser_cmd.app, ["forget", "google", "--config-dir", str(cfg)])
    assert got.exit_code == 0 and not folder.exists()
    assert got.output.strip() == "Removed sign-in google. The site still counts this browser as signed in until you sign it out there.\n" \
        "To make this sign-in again: localharness browser login google --agent calendar-reader --site calendar.example/calendar --contact static.example"
    assert "browser.sign-ins.google" in signing.audit.read_text()
    again = runner.invoke(browser_cmd.app, ["forget", "google", "--config-dir", str(cfg)])
    assert again.exit_code == 1 and again.output.strip() == "There is no sign-in named google." and not folder.exists()


def test_forget_refuses_while_the_sign_in_is_in_use(signing, cfg):
    folder = saved(cfg)
    with bg.lock(folder):
        got = runner.invoke(browser_cmd.app, ["forget", "google", "--config-dir", str(cfg)])
    assert got.exit_code == 1 and "in use" in got.output and bg.read_grant(folder, "calendar-reader")


# --- the line a sign-in withholds: at login, left out, and the withhold command ----------------

SAID = ('Before calendar-reader sees a page, the model it runs on reads it and the harness withholds the lines or rows that hold: '
        '"{line}". A model\'s judgment misses sometimes.')


def renewable(cfg, **fields):
    """A sign-in as the `login` helper's own arguments would have made it, with a profile to renew on."""
    folder = saved(cfg, dataclasses.replace(make_grant(contacts=("static.example", "cdn.example")), **fields))
    (folder / "profile" / "Default").mkdir(parents=True)
    (folder / "profile" / "Default" / "Preferences").write_text("{}")
    return folder


def test_a_login_with_a_line_grants_it_and_says_it_on_the_grant_page_and_after(signing, cfg):
    got = login(cfg, "--withhold", "codes &\n <b>reset</b> links")
    assert got.exit_code == 0, got.output
    assert bg.read_grant(signing.folder, "calendar-reader").withhold == "codes & <b>reset</b> links"
    assert SAID.format(line="codes & <b>reset</b> links") in got.output.splitlines()
    page = signing.starts[0].page
    assert "<p class=label>withheld before the agent sees a page</p>" in page and "<b>" not in page
    assert "the lines or rows that hold: &quot;codes &amp; &lt;b&gt;reset&lt;/b&gt; links&quot;. A model&#x27;s judgment misses sometimes." in page
    assert '"withhold":"codes & <b>reset</b> links"' in signing.audit.read_text()


def test_a_login_without_a_line_says_nothing_of_withholding(signing, cfg):
    got = login(cfg)
    assert got.exit_code == 0 and "withh" not in got.output + signing.starts[0].page and bg.read_grant(signing.folder, "calendar-reader").withhold == ""


@pytest.mark.parametrize("line, why", [("x" * 201, "--withhold takes at most 200 characters; this one has 201."),
                                       ("a\u200bb", "--withhold takes plain text; this one holds a character that cannot be printed.")])
def test_a_line_that_is_too_long_or_cannot_be_printed_is_refused_before_anything_is_touched(signing, cfg, line, why):
    got = login(cfg, "--withhold", line)
    assert (got.exit_code, got.output.strip()) == (1, why) and signing.starts == signing.reads == [] and not signing.folder.exists()


def test_a_grant_written_before_the_line_withholds_nothing(cfg):
    folder = saved(cfg)
    kept = json.loads((folder / "grant.json").read_text())
    (reader,) = kept.pop("readers")
    assert reader.pop("withhold") == ""
    kept = {**kept, **reader}
    (folder / "grant.json").write_text(json.dumps(kept))
    assert bg.read_grant(folder, "calendar-reader") == make_grant() and bg.read_grant(folder, "calendar-reader").withhold == ""
    (folder / "grant.json").write_text(json.dumps({**kept, "withhold": 7}))
    assert bg.read_grant(folder, "calendar-reader") is None


def test_the_name_alone_renews_a_sign_in_with_everything_its_grant_holds(signing, cfg):
    folder = renewable(cfg, withhold="codes")
    before = bg.read_grant(folder, "calendar-reader")
    got = runner.invoke(browser_cmd.app, ["login", "google", "--config-dir", str(cfg)])
    assert got.exit_code == 0, got.output
    assert [r[0] for r in signing.reads] == ["https://calendar.example/calendar"] and len(signing.starts) == 1
    assert bg.read_grant(folder, "calendar-reader") == before and SAID.format(line="codes") in got.output
    assert "Signed in. calendar-reader can now read calendar.example/calendar." in got.output
    assert login(cfg, "--withhold", "codes").exit_code == 0


def test_a_name_with_no_sign_in_and_no_site_or_agent_is_refused_and_leaves_nothing(signing, cfg):
    for args in (["login", "gogle"], ["login", "gogle", "--site", "example.com/a"], ["login", "gogle", "--agent", "a-reader"]):
        got = runner.invoke(browser_cmd.app, [*args, "--config-dir", str(cfg)])
        assert (got.exit_code, got.output.strip()) == (1, "There is no sign-in named gogle; to make one, give --site and --agent.")
    assert signing.starts == signing.reads == [] and not bg.folder(cfg, "gogle").exists()


def test_a_grant_that_cannot_be_read_is_said_whatever_is_left_out(signing, cfg):
    folder = saved(cfg)
    (folder / "grant.json").write_text("{")
    for args in (["login", "google"], ["withhold", "google"], ["withhold", "google", "codes"]):
        got = runner.invoke(browser_cmd.app, [*args, "--config-dir", str(cfg)])
        assert (got.exit_code, got.output.strip()) == (
            1, "Sign-in google has a grant that cannot be read. To drop one reader: localharness browser forget google --agent <agent>. To remove the sign-in: localharness browser forget google")


@pytest.mark.parametrize("asked, said", [("a b", "\"a b\". To change it: localharness browser withhold google 'a b'"),
                                         ("", "nothing. To change it: localharness browser withhold google ''")])
def test_a_different_line_at_login_is_refused_with_the_command_that_changes_it(signing, cfg, asked, said):
    folder = renewable(cfg, withhold="codes")
    got = login(cfg, "--withhold", asked)
    assert (got.exit_code, got.output.strip()) == (1, f'sign-in google withholds "codes"; you asked for {said}')
    assert signing.starts == [] and bg.read_grant(folder, "calendar-reader").withhold == "codes"
    assert "To change it: localharness browser forget google, then sign in again." in login(cfg, "--withhold", asked, sites=("x.example.com/a",)).output


@pytest.fixture
def person(monkeypatch):
    """Somebody is at a terminal, and answers the one question with what `says` holds."""
    there = SimpleNamespace(says=True, asked=[], meanwhile=lambda: None)

    def confirm(text, **kw):
        there.asked.append(text)
        there.meanwhile()
        return there.says

    monkeypatch.setattr("localharness.cli.workspace.local_operator", lambda no_input: True)
    monkeypatch.setattr(browser_cmd.typer, "confirm", confirm)
    return there


def withhold(cfg, *line):
    return runner.invoke(browser_cmd.app, ["withhold", "google", *line, "--config-dir", str(cfg)])


def test_withhold_shows_the_line_with_nobody_there(cfg):
    folder = saved(cfg)
    assert (withhold(cfg).exit_code, withhold(cfg).output) == (0, "Sign-in google withholds nothing from calendar-reader.\n")
    bg.write_grants(folder, (dataclasses.replace(make_grant(), withhold="codes"),), replace=True)
    assert withhold(cfg).output == 'Sign-in google withholds "codes" from calendar-reader.\n'
    assert (withhold(cfg, "codes").exit_code, withhold(cfg, " codes\n").output) == (0, "Sign-in google already withholds that from calendar-reader.\n")
    gone = runner.invoke(browser_cmd.app, ["withhold", "gogle", "codes", "--config-dir", str(cfg)])
    assert (gone.exit_code, gone.output) == (1, "There is no sign-in named gogle.\n") and not bg.folder(cfg, "gogle").exists()


def test_a_yes_at_a_terminal_changes_the_line_and_nothing_else_with_no_browser(signing, person, cfg, monkeypatch):
    monkeypatch.delenv("DISPLAY")
    monkeypatch.setattr(browser_cmd.importlib.util, "find_spec", lambda name: None)
    folder = saved(cfg)
    person.meanwhile = lambda: bg.lock(folder).close()
    got = withhold(cfg, "sign-in codes")
    assert got.exit_code == 0, got.output
    assert got.output.splitlines() == ['Sign-in google now withholds "sign-in codes" from calendar-reader.', SAID.format(line="sign-in codes")]
    assert person.asked == ['Sign-in google withholds nothing from calendar-reader. Change that to "sign-in codes"?']
    assert bg.read_grant(folder, "calendar-reader") == dataclasses.replace(make_grant(), withhold="sign-in codes")
    assert signing.starts == signing.reads == [] and not (folder / "last-calendar-reader.json").exists()
    audit = signing.audit.read_text()
    assert '"withhold":""' in audit and '"withhold":"sign-in codes"' in audit and "browser.sign-ins.google" in audit
    assert withhold(cfg, "codes, links").exit_code == 0 and withhold(cfg, "").output == "Sign-in google now withholds nothing from calendar-reader.\n"
    assert person.asked[1:] == ['Sign-in google withholds "sign-in codes" from calendar-reader. Change that to "codes, links"?',
                                'Sign-in google withholds "codes, links" from calendar-reader. Change that to nothing?']
    bg.lock(folder).close()


def test_a_no_a_grant_that_changed_meanwhile_and_a_sign_in_in_use_change_nothing(signing, person, cfg):
    folder = saved(cfg)
    person.says = False
    assert (withhold(cfg, "codes").exit_code, withhold(cfg, "codes").output) == (1, "Nothing changed.\n")
    person.says = True
    edited = dataclasses.replace(make_grant(), contacts=("other.example.com",))
    person.meanwhile = lambda: bg.write_grants(folder, (edited,), replace=True)
    got = withhold(cfg, "codes")
    assert (got.exit_code, got.output) == (1, "Sign-in google changed while you were reading; nothing was changed. Run the command again.\n")
    assert bg.read_grant(folder, "calendar-reader") == edited
    person.meanwhile = lambda: None
    with bg.lock(folder):
        busy = withhold(cfg, "codes")
    assert (busy.exit_code, busy.output) == (1, "Sign-in google is in use by a login window or a read; try again when it ends.\n")
    assert bg.read_grant(folder, "calendar-reader") == edited and signing.audit.exists() is False


def test_a_change_with_nobody_at_a_terminal_or_from_a_command_a_model_runs_is_refused(cfg, monkeypatch):
    folder = saved(cfg)
    said = "Changing what sign-in google withholds needs you at a terminal, with no pipe on its input or output.\n"
    assert (withhold(cfg, "codes").exit_code, withhold(cfg, "codes").output) == (1, said)
    monkeypatch.setattr("localharness.cli.workspace._stdin_is_a_terminal", lambda: True)
    monkeypatch.setattr("localharness.cli.workspace._stdout_is_a_terminal", lambda: True)
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    assert withhold(cfg, "codes").output == said and bg.read_grant(folder, "calendar-reader").withhold == ""


def test_the_step_is_called_a_boundary_only_where_security_md_says_it_is_not():
    from localharness.tools.builtin import browser_withhold

    repo = Path(__file__).parents[2]
    docs = (repo / "docs" / "plugins" / "browser.md").read_text()
    section = docs[docs.index("### Withholding before the agent reads"):docs.index("`localharness doctor` shows one row per reader of a sign-in:")]
    helps = "".join(runner.invoke(browser_cmd.app, [verb, "--help"]).output for verb in ("login", "withhold"))
    said = (browser_cmd.WITHHOLDS, browser_signin.WITHHOLDS, browser_signin.UNCHECKED, browser_withhold.WITHHELD, section, helps)
    assert "--withhold" in helps and all(word not in text.lower() for text in said for word in ("filter", "sanitiz", "boundary"))
    security = (repo / "SECURITY.md").read_text()
    assert "It is not the boundary" in security and "which misses" in security and "no model screens pages." not in security


# --- the plugin: commands, the one tool, doctor rows -----------------------------------------

def test_the_manifest_mounts_the_browser_commands():
    (cli,) = browser_plugin.BrowserPlugin.manifest.cli
    assert (cli.name, cli.target) == ("browser", "localharness.cli.browser_cmd:app")


async def test_start_gives_a_sign_ins_agent_its_tool_from_the_sessions_config_dir_as_it_stands(monkeypatch, cfg, tmp_path):
    audit, session, heard = EventBus(persist_path=tmp_path / "audit.jsonl"), EventBus(), []
    monkeypatch.setattr(browser_signin, "audit_bus", lambda config_dir: audit)
    ctx = SimpleNamespace(config=SimpleNamespace(sandbox=False), bus=session, paths=SimpleNamespace(global_config_dir=cfg),
                          tools=SimpleNamespace(sole_tools=lambda name: ()), idle_llm=Judge())
    await browser_plugin.BrowserPlugin().start(ctx)
    assert ctx.tools.sole_tools("calendar-reader") == ()
    folder = saved(cfg)
    (tool,) = ctx.tools.sole_tools("calendar-reader")
    assert tool.info().name == "account_read" and tool.sign_in == "google" and tool._sandbox is False
    assert tool._llm is ctx.idle_llm
    assert ctx.tools.sole_tools("other") == ()

    async def hear(event):
        heard.append(event.outcome)

    session.subscribe(SignInRead, hear)
    assert not (await tool.run(url="https://calendar.example/elsewhere")).success
    assert heard == ["refused-url"] and "refused-url" in (tmp_path / "audit.jsonl").read_text()
    shutil.rmtree(folder)
    assert ctx.tools.sole_tools("calendar-reader") == ()


@pytest.fixture
def rows(monkeypatch, cfg):
    monkeypatch.setattr(bg, "trusted_browser", lambda path, config_dir: Path(path))
    (cfg / "agents").mkdir(parents=True)
    (cfg / "agents" / "calendar-reader.yaml").write_text("name: calendar-reader\n")
    ctx = SimpleNamespace(paths=SimpleNamespace(global_config_dir=cfg, workspace=None))
    folder = saved(cfg, make_grant(contacts=("a.example.com", "b.example.com")))
    return SimpleNamespace(run=lambda: browser_plugin._sign_in_rows(ctx), ctx=ctx, folder=folder)


def test_a_good_sign_in_is_one_passing_row_with_what_it_grants_and_its_age(rows):
    bg.record(rows.folder, "calendar-reader", "ok")
    (row,) = rows.run()
    assert (row.name, row.status, row.hint) == ("sign-in google", "pass", "")
    assert row.detail == "calendar-reader reads calendar.example/calendar (+2 hosts); ok just now"
    last = json.loads((rows.folder / "last-calendar-reader.json").read_text())
    for secs, text in ((300, "ok 5 min ago"), (7200, "ok 2 h ago"), (3 * 86400, "ok 3 d ago")):
        last["decided"]["at"] = (datetime.now(timezone.utc) - timedelta(seconds=secs)).strftime("%Y-%m-%dT%H:%M:%SZ")
        (rows.folder / "last-calendar-reader.json").write_text(json.dumps(last))
        assert rows.run()[0].detail.endswith(text)


def test_a_lapsed_sign_in_warns_with_the_login_command_and_one_not_read_yet_says_so(rows):
    (row,) = rows.run()
    assert row.status == "pass" and row.detail.endswith("not read yet")
    bg.record(rows.folder, "calendar-reader", "lapsed")
    (row,) = rows.run()
    assert row.status == "warn" and row.detail.endswith("lapsed just now") and row.hint == "localharness browser login google"


def test_a_contended_or_failed_read_after_a_good_one_still_shows_ok_and_warns(rows):
    bg.record(rows.folder, "calendar-reader", "ok")
    bg.record(rows.folder, "calendar-reader", "in-use")
    (row,) = rows.run()
    assert row.detail.endswith("ok just now") and row.status == "warn" and row.hint == "the last read found the sign-in in use"
    bg.record(rows.folder, "calendar-reader", "failed")
    assert rows.run()[0].hint == "the last read failed" and rows.run()[0].detail.endswith("ok just now")


def test_the_refused_hosts_are_listed_at_most_eight_and_said_to_come_from_the_page(rows):
    bg.record(rows.folder, "calendar-reader", "ok", tuple(f"h{i}.example.com" for i in range(12)))
    (row,) = rows.run()
    assert row.hint.startswith("the last page asked for 8 hosts not on the list (names from the page): h0.example.com")
    assert "h7.example.com" in row.hint and "h8.example.com" not in row.hint


def test_a_missing_agent_file_an_ignored_project_file_a_refused_browser_and_open_permissions_each_warn(rows, monkeypatch, tmp_path, cfg):
    bg.record(rows.folder, "calendar-reader", "ok")
    (cfg / "agents" / "calendar-reader.yaml").unlink()
    project = tmp_path / "ws"
    (project / "agents").mkdir(parents=True)
    (project / "agents" / "calendar-reader.yaml").write_text("x: 1\n")
    rows.ctx.paths.workspace = project

    def refuse(path, config_dir):
        raise bg.BrowserRefused("/b/chrome is a snap package")

    monkeypatch.setattr(bg, "trusted_browser", refuse)
    rows.folder.chmod(0o755)
    (row,) = rows.run()
    assert row.status == "warn" and row.hint.split("; ") == [
        f"write {cfg / 'agents' / 'calendar-reader.yaml'}",
        f"{project / 'agents' / 'calendar-reader.yaml'} is ignored for this agent", f"it is loaded from {cfg}",
        "/b/chrome is a snap package", "open to other accounts", f"run chmod -R go-rwx {rows.folder}"]


def withholds(rows, judged=None, outcome="ok"):
    bg.write_grants(rows.folder, (dataclasses.replace(bg.read_grant(rows.folder, "calendar-reader"), withhold="what I wrote"),), replace=True)
    bg.record(rows.folder, "calendar-reader", outcome, None, judged)
    (row,) = rows.run()
    return row


def test_a_sign_in_that_withholds_says_so_with_the_last_reads_count_and_never_the_line(rows):
    row = withholds(rows, (3, 52))
    assert row.status == "pass" and "what I wrote" not in row.detail + row.hint
    assert row.detail == "calendar-reader reads calendar.example/calendar (+2 hosts), withholding; ok just now, last read withheld 3 of 52 items"
    assert withholds(rows).detail.endswith("withholding; ok just now")
    assert withholds(rows, (3, 52)) and withholds(rows, outcome="lapsed").detail.endswith("withholding; lapsed just now")


def test_a_page_that_could_not_be_checked_warns_with_its_cause_and_what_comes_next(rows):
    row = withholds(rows, "no answer in time")
    assert row.status == "warn" and row.detail.endswith("withholding; ok just now")
    assert row.hint == ("the last read could not check its page (no answer in time), so none of it was shown; the next read "
                        "tries again, and if it repeats, check the model server")
    assert len(withholds(rows, "x" * 400).hint) < 250


@pytest.mark.parametrize("judged", [True, [True, 2], [-1, 5], [5, 3], [1, 2, 3], [1.5, 2], "red \x1b[31m", {"a": 1}])
def test_a_stamp_edited_into_something_else_shows_neither_a_count_nor_a_cause(rows, judged):
    withholds(rows, (1, 2))
    last = json.loads((rows.folder / "last-calendar-reader.json").read_text())
    last["decided"]["judged"] = judged
    (rows.folder / "last-calendar-reader.json").write_text(json.dumps(last))
    (row,) = rows.run()
    assert (row.status, row.hint) == ("pass", "") and row.detail.endswith("withholding; ok just now")


# --- browser apparmor -----------------------------------------------------------------------

PROFILE = ("profile localharness-browser {path} flags=(unconfined) {{", "  userns,", "}}")
INSTALL_LEAD = ("To install it, run these two commands, one line each. They replace any earlier localharness-browser profile, "
                "need sudo, and this command ran neither:")
THEN = "Then run localharness browser login <name> again."
OFF = "No AppArmor profile is needed: AppArmor is not enabled on this machine."
UNRESTRICTED = "No AppArmor profile is needed: this machine does not restrict unprivileged user namespaces."


@pytest.fixture
def apparmor(monkeypatch, tmp_path, cfg):
    """AppArmor on, namespaces restricted, no profile installed, and a browser at an invented path."""
    where = SimpleNamespace(enabled=tmp_path / "sys" / "enabled", sysctl=tmp_path / "proc" / "restrict", dir=tmp_path / "etc-apparmor.d",
                            chrome=browser_file(tmp_path, "opt", "example-browser", "chrome"))
    where.settings = SimpleNamespace(executable_path=str(where.chrome))
    where.enabled.parent.mkdir()
    where.sysctl.parent.mkdir()
    where.dir.mkdir()
    where.enabled.write_text("Y\n")
    where.sysctl.write_text("1\n")
    monkeypatch.setattr(browser_cmd, "APPARMOR_ENABLED", where.enabled)
    monkeypatch.setattr(browser_cmd, "USERNS_SYSCTL", where.sysctl)
    monkeypatch.setattr(browser_cmd, "APPARMOR_DIR", where.dir)
    monkeypatch.setattr(browser_cmd, "_settings", lambda config_dir: where.settings)
    return where


def apparmor_run(cfg, *extra):
    return runner.invoke(browser_cmd.app, ["apparmor", *extra, "--config-dir", str(cfg)])


async def test_the_profile_is_for_the_browser_login_would_open_and_for_a_named_sign_in_the_one_it_recorded(apparmor, cfg, world, tmp_path):
    other = browser_file(tmp_path, "opt", "example-other", "chrome")
    path = str(apparmor.chrome.resolve())
    got = apparmor_run(cfg)
    assert got.exit_code == 0
    await read(make_grant(browser=str(bg.trusted_browser(apparmor.settings.executable_path, cfg))))
    assert world.launches[0]["executable_path"] == path
    assert got.output.splitlines()[2:5] == [ln.format(path=path) for ln in PROFILE]
    saved(cfg, make_grant(browser=str(other)))
    assert str(other.resolve()) in apparmor_run(cfg, "google").output and path in apparmor_run(cfg).output


def test_the_printf_line_writes_the_profile_back_through_a_shell_into_a_temp_file(apparmor, cfg, tmp_path):
    printf = next(ln for ln in apparmor_run(cfg).output.splitlines() if ln.startswith("printf"))
    target = tmp_path / "written"
    assert printf.endswith(f" | sudo tee {browser_cmd.PROFILE_FILE} >/dev/null")
    swapped = printf.replace(f"sudo tee {browser_cmd.PROFILE_FILE}", f"tee {target}")
    subprocess.run(["/bin/sh", "-c", swapped], check=True)
    assert target.read_text().splitlines() == [ln.format(path=str(apparmor.chrome.resolve())) for ln in PROFILE]


def test_the_output_is_word_for_word_the_header_the_profile_two_commands_and_what_to_do_next(apparmor, cfg):
    path = str(apparmor.chrome.resolve())
    assert apparmor_run(cfg).output == "\n".join([
        f"AppArmor profile for {path}. If this browser cannot start sandboxed (Ubuntu 23.10 and later restrict "
        "unprivileged user namespaces), it needs this profile.", "",
        *(ln.format(path=path) for ln in PROFILE), "", INSTALL_LEAD,
        f"printf '%s\\n' 'profile localharness-browser {path} flags=(unconfined) {{' '  userns,' '}}' "
        f"| sudo tee {browser_cmd.PROFILE_FILE} >/dev/null",
        f"sudo apparmor_parser -r {browser_cmd.PROFILE_FILE}", "", THEN, ""])


def test_the_last_line_names_the_sign_in_when_one_was_given_and_no_line_holds_a_heredoc(apparmor, cfg):
    saved(cfg, make_grant(browser=str(apparmor.chrome)))
    lines = apparmor_run(cfg, "google").output.splitlines()
    assert lines[-1] == "Then run localharness browser login google again." and not any("<<" in ln for ln in lines)


def test_the_command_starts_no_process_writes_nothing_and_says_nothing_on_stderr(apparmor, cfg, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("started a process")

    for target in ("run", "Popen", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, target, boom)
    monkeypatch.setattr(os, "system", boom)
    before = sorted(cfg.parent.rglob("*"))
    got = apparmor_run(cfg)
    assert got.exit_code == 0 and sorted(cfg.parent.rglob("*")) == before and got.stderr == ""


@pytest.mark.parametrize("enabled", [None, "N\n", "\n"])
def test_apparmor_that_is_absent_or_not_on_needs_no_profile(apparmor, cfg, enabled):
    apparmor.enabled.unlink() if enabled is None else apparmor.enabled.write_text(enabled)
    got = apparmor_run(cfg)
    assert (got.exit_code, got.output) == (0, OFF + "\n")


@pytest.mark.parametrize("sysctl", [None, "0\n"])
def test_a_machine_that_does_not_restrict_namespaces_needs_no_profile(apparmor, cfg, sysctl):
    apparmor.sysctl.unlink() if sysctl is None else apparmor.sysctl.write_text(sysctl)
    got = apparmor_run(cfg)
    assert (got.exit_code, got.output) == (0, UNRESTRICTED + "\n")


def test_a_reading_that_is_unexpected_or_unreadable_goes_on_to_print(apparmor, cfg, monkeypatch):
    apparmor.sysctl.write_text("2\n")
    assert apparmor_run(cfg).output.splitlines()[-1] == THEN
    read_text = Path.read_text

    def denied(self, *a, **k):
        if self in (apparmor.enabled, apparmor.sysctl):
            raise PermissionError(13, "denied")
        return read_text(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", denied)
    assert apparmor_run(cfg).output.splitlines()[-1] == THEN


def with_profile(apparmor, cfg, text) -> str:
    (apparmor.dir / "browser-profile").write_text(text)
    return apparmor_run(cfg).output


def test_a_profile_that_starts_for_exactly_the_path_is_found_and_the_line_says_how_to_load_it(apparmor, cfg):
    path, file = str(apparmor.chrome.resolve()), apparmor.dir / "browser-profile"
    for text in (f"profile example {path} flags=(unconfined) {{\n  userns,\n}}\n", f"  {path} {{\n  userns,\n}}\n",
                 f"{path}{{\n}}\n", f"abi <abi/4.0>,\nprofile example {path} {{\n}}\n"):
        assert with_profile(apparmor, cfg, text) == (
            f"A profile for {path} is already in {file}. If login still cannot start it sandboxed, "
            f"check that the profile allows userns and is not in complain mode, then load it with: sudo apparmor_parser -r {file}\n")


@pytest.mark.parametrize("name", ["browser.dpkg-old", "browser.orig", "browser.rpmsave", "browser~", ".browser", "README"])
def test_a_file_the_loader_skips_is_no_profile(apparmor, cfg, name):
    (apparmor.dir / name).write_text(f"profile example {apparmor.chrome.resolve()} {{\n}}\n")
    got = apparmor_run(cfg)
    assert got.exit_code == 0 and got.output.splitlines()[-1] == THEN


def test_a_symlink_is_no_profile(apparmor, cfg, tmp_path):
    (tmp_path / "elsewhere").write_text(f"profile example {apparmor.chrome.resolve()} {{\n}}\n")
    (apparmor.dir / "linked").symlink_to(tmp_path / "elsewhere")
    assert apparmor_run(cfg).output.splitlines()[-1] == THEN


def test_the_file_is_quoted_in_the_command(apparmor, cfg):
    (apparmor.dir / "my profile").write_text(f"profile example {apparmor.chrome.resolve()} {{\n}}\n")
    assert f"load it with: sudo apparmor_parser -r '{apparmor.dir / 'my profile'}'" in apparmor_run(cfg).output


def test_a_name_with_no_sign_in_yet_gets_a_note_then_the_profile_for_the_configured_browser(apparmor, cfg):
    got = apparmor_run(cfg, "nobody")
    plain = apparmor_run(cfg).output.splitlines()
    lines = got.output.splitlines()
    assert got.exit_code == 0 and lines[0] == "nobody has no sign-in yet, so this is for the browser a new sign-in opens."
    assert lines[1:-1] == plain[:-1] and lines[-1] == "Then run localharness browser login nobody again."


def test_the_three_outcomes_that_need_nothing_come_before_the_note(apparmor, cfg):
    apparmor.enabled.write_text("N\n")
    assert apparmor_run(cfg, "nobody").output == OFF + "\n"
    apparmor.enabled.write_text("Y\n")
    apparmor.sysctl.write_text("0\n")
    assert apparmor_run(cfg, "nobody").output == UNRESTRICTED + "\n"
    apparmor.sysctl.write_text("1\n")
    (apparmor.dir / "p").write_text(f"profile example {apparmor.chrome.resolve()} {{\n}}\n")
    assert "no sign-in yet" not in apparmor_run(cfg, "nobody").output


def test_a_grant_that_cannot_be_read_still_gets_its_own_line(apparmor, cfg):
    folder = bg.folder(cfg, "broken")
    folder.mkdir(parents=True)
    (folder / "grant.json").write_text("{")
    got = apparmor_run(cfg, "broken")
    assert (got.exit_code, got.output) == (1, browser_cmd.UNREADABLE.format(name="broken") + "\n")


def test_a_reading_that_cannot_be_decoded_goes_on_to_print(apparmor, cfg):
    apparmor.sysctl.write_bytes(b"\xff\xfe")
    assert apparmor_run(cfg).output.splitlines()[-1] == THEN


def test_a_comment_a_rule_in_another_profile_a_longer_path_a_glob_and_an_unreadable_folder_do_not_count(apparmor, cfg, monkeypatch):
    path = str(apparmor.chrome.resolve())
    for text in (f"# profile example {path} {{\n", f"profile other /usr/bin/other {{\n  {path} mr,\n}}\n",
                 f"profile example {path}-sandbox {{\n}}\n", f"profile example {path[:-2]}* {{\n}}\n"):
        assert with_profile(apparmor, cfg, text).splitlines()[-1] == THEN
    (apparmor.dir / "browser-profile").write_text(f"profile example {path} {{\n}}\n")
    iterdir = Path.iterdir

    def denied(self):
        if self == apparmor.dir:
            raise PermissionError(13, "denied")
        return iterdir(self)

    monkeypatch.setattr(Path, "iterdir", denied)
    assert apparmor_run(cfg).output.splitlines()[-1] == THEN


def test_a_browser_that_fails_its_checks_a_bad_name_and_a_path_a_profile_cannot_hold_exit_1_with_a_line(apparmor, cfg, tmp_path):
    apparmor.settings.executable_path = str(tmp_path / "gone")
    got = apparmor_run(cfg)
    assert (got.exit_code, got.output) == (1, f"{tmp_path / 'gone'} is not a file.\n")
    assert apparmor_run(cfg, "Bad Name").exit_code == 1
    for odd in ("with space", "star*"):
        apparmor.settings.executable_path = str(browser_file(tmp_path, "opt", odd, "chrome"))
        got = apparmor_run(cfg)
        assert got.exit_code == 1 and got.output == (
            f"{Path(apparmor.settings.executable_path).resolve()} has a character a profile path may not hold (letters, digits "
            "and . _ / + - are allowed). Use a browser at another path, or run the browser without its sandbox with "
            "browser.sandbox: false in the machine-level config.\n")


async def test_the_sandbox_failure_line_names_the_command_with_the_sign_ins_name(world):
    world.launch_error = "BrowserType.launch_persistent_context: Target closed\nBrowser logs:\nChromium sandboxing failed!"
    with pytest.raises(bg.BrowserRefused) as e:
        await read(make_grant(name="mail"))
    assert str(e.value) == (
        "/b/chrome cannot start sandboxed on this machine. Add an AppArmor profile for it (Ubuntu 23.10 and later restrict "
        "unprivileged user namespaces): run localharness browser apparmor mail and follow what it prints. Or run the browser "
        "without its sandbox with browser.sandbox: false in the machine-level config.")


def test_the_browser_page_says_what_the_command_prints_and_the_help_lists_it():
    docs = " ".join((Path(__file__).parents[2] / "docs" / "plugins" / "browser.md").read_text().split())
    assert "as the headless shell does. `localharness browser apparmor [name]` prints the profile for the browser that sign-in would open" in docs
    helps = " ".join(runner.invoke(browser_cmd.app, ["--help"], env={"COLUMNS": "400"}).output.replace("│", " ").split())
    assert "apparmor Print the AppArmor profile the sign-in browser needs and the commands that install it. Installs nothing." in helps


def test_a_profile_file_that_cannot_be_decoded_is_skipped(apparmor, cfg):
    (apparmor.dir / "a-binary").write_bytes(b"\xff\xfe\x00")
    assert apparmor_run(cfg).output.splitlines()[-1] == THEN


async def test_a_step_that_returns_done_ends_the_visit_ok_with_no_text_no_second_read_and_no_rows(world):
    async def step(api, page, clean):
        return "done"

    got = await browser_signin.read_through(dataclasses.replace(make_grant(), places=("archive",)), URL, Path("/p"), step=step)
    assert got == Outcome("ok") and world.events.count("read") == 1


@pytest.mark.parametrize("word", ["shut", "moved", "unproved", "still", "other", "limit", "slow"])
async def test_any_other_word_a_step_returns_ends_the_visit_failed_with_the_word_as_why(world, word):
    async def step(api, page, clean):
        return word

    assert await browser_signin.read_through(make_grant(), URL, Path("/p"), step=step) == Outcome("failed", why=word)


async def test_the_rows_script_is_installed_for_a_reader_with_places_and_for_one_with_expand_and_not_for_one_with_neither(world):
    async def step(api, page, clean):
        return ""

    for fields, installed in (({"places": ("archive",)}, True), ({"expand": True}, True), ({}, False)):
        world.contexts.clear()
        await browser_signin.read_through(dataclasses.replace(make_grant(), **fields), URL, Path("/p"), step=step)
        assert any(browser_signin.ROWS_INIT in s for s in world.contexts[0].scripts) is installed
