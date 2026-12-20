"""Reading through a sign-in on a real Chromium: the launch checks, the host list, a signed-out redirect, and a plain window's cookies read back."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import subprocess

import pytest

from localharness.cli.browser_cmd import PREFERENCES, window_argv
from localharness.tools.builtin import browser_grant as bg
from localharness.tools.builtin import browser_plugin
from localharness.tools.builtin.browser_signin import read_through, scrubbed_env
from tests.conftest import _minimal_config

pytestmark = [
    pytest.mark.real_sockets,
    pytest.mark.skipif(
        not os.environ.get("LOCALHARNESS_LIVE_BROWSER"),
        reason="live browser opt-in (set LOCALHARNESS_LIVE_BROWSER=1 with localharness[browser] and a full Chrome or Chromium installed)"),
]

# Read at import, before the suite's autouse fixtures point HOME at a temporary directory.
BROWSERS = str(browser_plugin._cache_root())
SANDBOX = os.environ.get("LOCALHARNESS_LIVE_BROWSER_SANDBOX", "on") != "off"
PUBLIC = os.environ.get("LOCALHARNESS_LIVE_SIGNIN_URL", "https://example.com/")
SIGNED_OUT_SITE = os.environ.get("LOCALHARNESS_LIVE_SIGNIN_SITE", "github.com/notifications")


@pytest.fixture
def grant(monkeypatch, tmp_path):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", BROWSERS)
    if importlib.util.find_spec("playwright") is None:
        pytest.fail("LOCALHARNESS_LIVE_BROWSER is set but playwright is not installed: uv sync --inexact --extra dev --extra browser")
    try:
        browser = bg.trusted_browser(None, tmp_path / "cfg")
    except bg.BrowserRefused as e:
        pytest.fail(f"LOCALHARNESS_LIVE_BROWSER is set but no full browser may be used: {e}")
    host, _, path = PUBLIC.removeprefix("https://").partition("/")
    return bg.Grant("live", "reader", (bg.site(f"{host}/{path}"),), (), "", str(browser), bg.now())


async def read(grant, url, profile):
    return await read_through(grant, url, profile, SANDBOX)


async def test_a_listed_page_is_read_through_the_real_launch_checks(grant, tmp_path):
    got = await read(grant, PUBLIC, tmp_path / "profile")
    assert got.kind == "ok" and len(got.text) > 80, got
    nowhere = dataclasses.replace(grant, sites=("localharness.invalid/",))
    assert await read(nowhere, "https://localharness.invalid/", tmp_path / "nowhere") == dataclasses.replace(got, kind="failed", text="")


async def test_hosts_a_page_asks_for_beyond_the_list_are_refused_and_named(grant, tmp_path):
    got = await read(dataclasses.replace(grant, sites=("github.com/",)), "https://github.com/", tmp_path / "profile")
    assert got.kind == "ok" and got.refused and "github.com" not in got.refused, got


async def test_a_signed_out_redirect_is_recognised_by_where_it_went_and_returns_nothing(grant, tmp_path):
    site = dataclasses.replace(grant, sites=(SIGNED_OUT_SITE,))
    probe = await read(site, f"https://{SIGNED_OUT_SITE}", tmp_path / "empty")
    assert probe.kind == "failed" and probe.place and not probe.text, probe
    again = await read(dataclasses.replace(site, signed_out=probe.place), f"https://{SIGNED_OUT_SITE}", tmp_path / "empty")
    assert (again.kind, again.place, again.text) == ("lapsed", probe.place, "")


async def test_a_profile_another_browser_holds_is_in_use(grant, tmp_path):
    import playwright.async_api as api

    async with api.async_playwright() as pw:
        holder = await pw.chromium.launch_persistent_context(
            str(tmp_path / "profile"), executable_path=grant.browser, headless=True, chromium_sandbox=SANDBOX)
        try:
            assert (await read(grant, PUBLIC, tmp_path / "profile")).kind == "in-use"
        finally:
            await holder.close()


async def test_a_plain_window_keeps_its_cookies_for_the_read_and_the_password_manager_stays_off(grant, tmp_path):
    import playwright.async_api as api

    profile = tmp_path / "profile"
    (profile / "Default").mkdir(parents=True)
    (profile / "Default" / "Preferences").write_text(json.dumps(PREFERENCES))
    plain = subprocess.run([*window_argv(grant.browser, profile, SANDBOX), "--headless=new", "--virtual-time-budget=8000",
                            "--dump-dom", "https://github.com/"], env=scrubbed_env(), capture_output=True, timeout=120)
    assert plain.returncode == 0, plain.stderr[-400:]
    async with api.async_playwright() as pw:
        context = await pw.chromium.launch_persistent_context(
            str(profile), executable_path=grant.browser, headless=True, chromium_sandbox=SANDBOX)
        try:
            kept = [c["name"] for c in await context.cookies("https://github.com") if c.get("expires", -1) > 0]
        finally:
            await context.close()
    assert kept, "the automated launch read no cookie the plain window stored"
    prefs = json.loads((profile / "Default" / "Preferences").read_text())
    assert prefs["credentials_enable_service"] is False and prefs["profile"]["password_manager_enabled"] is False
    assert prefs["autofill"]["profile_enabled"] is False and prefs["autofill"]["credit_card_enabled"] is False


async def test_the_plugin_gives_the_sign_ins_agent_its_one_tool_and_a_read_is_audited_recorded_and_shown(grant, tmp_path):
    from localharness.config.models import ToolConfig
    from localharness.core.bus import EventBus
    from localharness.plugins.api import PluginContext, PluginPaths
    from localharness.tools.builtin.browser_plugin import BrowserConfig, BrowserPlugin
    from localharness.tools.registry import ToolRegistry

    cfg = tmp_path / "cfg"
    folder = bg.folder(cfg, grant.name)
    bg.make_private(folder)
    bg.write_grants(folder, (grant,))
    (cfg / "config.yaml").write_text(_minimal_config())
    (cfg / "agents").mkdir()
    (cfg / "agents" / "reader.yaml").write_text("name: reader\nrole: reads one page\n")
    base = ToolRegistry()
    ctx = PluginContext(bus=EventBus(), tools=base, hooks=None, config=BrowserConfig(sandbox=SANDBOX), agent_config=None,
                        paths=PluginPaths(global_config_dir=cfg, workspace=None, state_dir=tmp_path / "state"), llm=None)
    await BrowserPlugin().start(ctx)
    child = ToolRegistry.from_allowed(["read", "bash_exec"], base_registry=base, agent_id="reader")
    assert list(child.get_tools_for_agent("reader", "default", ToolConfig())) == ["account_read"]
    got = await child.dispatch("account_read", {"url": PUBLIC}, agent_id="reader", division_id="default", tool_config=ToolConfig())
    assert got.success and got.output.startswith("UNTRUSTED WEB CONTENT"), got
    audit = [json.loads(line) for line in (cfg / "audit.jsonl").read_text().splitlines()]
    assert [(e["event_type"], e["sign_in"], e["agent"], e["outcome"]) for e in audit] == [("SignInRead", "live", "reader", "ok")]
    assert set(audit[0]) >= {"host"} and not {"url", "path", "text"} & set(audit[0])
    (row,) = browser_plugin._sign_in_rows(ctx)
    assert (row.name, row.status) == ("sign-in live", "pass") and row.detail.endswith("ok just now"), row
    assert ToolRegistry.from_allowed(["account_read"], base_registry=base, agent_id="other").has("account_read") is False


async def test_two_readers_of_one_sign_in_each_read_their_own_page_and_are_refused_the_others(grant, tmp_path):
    from localharness.config.models import ToolConfig
    from localharness.core.bus import EventBus
    from localharness.plugins.api import PluginContext, PluginPaths
    from localharness.tools.builtin.browser_plugin import BrowserConfig, BrowserPlugin
    from localharness.tools.registry import ToolRegistry

    cfg, second = tmp_path / "cfg", dataclasses.replace(grant, agent="second", sites=("github.com/",))
    folder = bg.folder(cfg, grant.name)
    bg.make_private(folder)
    bg.write_grants(folder, (grant, second))
    (cfg / "config.yaml").write_text(_minimal_config())
    (cfg / "agents").mkdir()
    base = ToolRegistry()
    ctx = PluginContext(bus=EventBus(), tools=base, hooks=None, config=BrowserConfig(sandbox=SANDBOX), agent_config=None,
                        paths=PluginPaths(global_config_dir=cfg, workspace=None, state_dir=tmp_path / "state"), llm=None)
    await BrowserPlugin().start(ctx)
    for mine, other in ((grant, second), (second, grant)):
        (cfg / "agents" / f"{mine.agent}.yaml").write_text(f"name: {mine.agent}\nrole: reads one page\n")
        child = ToolRegistry.from_allowed(["read"], base_registry=base, agent_id=mine.agent)
        call = dict(agent_id=mine.agent, division_id="default", tool_config=ToolConfig())
        own = await child.dispatch("account_read", {"url": f"https://{mine.sites[0]}"}, **call)
        theirs = await child.dispatch("account_read", {"url": f"https://{other.sites[0]}"}, **call)
        assert own.success and own.output.startswith("UNTRUSTED WEB CONTENT"), own
        assert theirs.error == f"account_read reads only: {mine.sites[0]} (a plain address, no ? or #)."
    audit = [json.loads(line) for line in (cfg / "audit.jsonl").read_text().splitlines()]
    assert [(e["agent"], e["outcome"]) for e in audit] == [
        ("reader", "ok"), ("reader", "refused-url"), ("second", "ok"), ("second", "refused-url")]
    first, other = browser_plugin._sign_in_rows(ctx)
    assert (first.name, first.status, first.detail.split(" ")[0]) == ("sign-in live", "pass", "reader"), first
    assert (other.name, other.detail.split(" ")[0]) == ("sign-in live", "second") and other.detail.endswith("ok just now"), other
    assert other.hint.startswith("the last page asked for") or other.status == "pass", other
