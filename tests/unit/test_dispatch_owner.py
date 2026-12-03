"""Who the Discord bot may message first, and how a send with no message to answer reaches them."""
from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from localharness.config.loader import ConfigLoader
from localharness.core.bus import EventBus
from localharness.dispatch.config import DiscordSettings, DispatchConfig
from localharness.dispatch.plugin import OWNER_LESS_LINE, DispatchPlugin
from localharness.plugins.api import PluginContext, PluginPaths
from localharness.plugins.resolve import resolve
from localharness.tools.registry import ToolRegistry
from tests.dispatch_support import build_dispatch_discord, install_fake_discord, isolate_discord_env

_MINIMAL = {
    "version": "1",
    "provider": {"provider_type": "vllm", "base_url": "http://localhost:8000/v1",
                 "default_model": "global-model"},
}


def _layers(tmp_path, discord: dict, workspace: dict | None = None):
    g, ws = tmp_path / "global", tmp_path / "proj" / ".localharness"
    ws.mkdir(parents=True)
    g.mkdir()
    (g / "config.yaml").write_text(
        yaml.dump({**_MINIMAL, "dispatch": {"enabled": True, "discord": {"token": "t", **discord}}}),
        encoding="utf-8")
    if workspace is not None:
        (ws / "config.yaml").write_text(yaml.dump({"dispatch": {"discord": workspace}}), encoding="utf-8")
    return resolve(ConfigLoader(config_dir=g, local_config_dir=ws), extra_installed=lambda extra: True)


@pytest.mark.parametrize("allow, owner, resolved", [
    (["42"], "", "42"),
    (["42", "43"], "43", "43"),
    (["42", "43"], "", ""),
    ([], "", ""),
])
def test_owner_is_single_allow_entry(allow, owner, resolved):
    assert DiscordSettings(allow=allow, owner=owner).resolved_owner() == resolved


@pytest.mark.parametrize("raw", [43, "43", [43]])
def test_owner_is_one_id(raw):
    assert DiscordSettings(allow=["42", "43"], owner=raw).owner == "43"


@pytest.mark.parametrize("raw", [True, "abc", "42,43", [42, 43]])
def test_owner_refuses_anything_but_one_id(raw):
    with pytest.raises(ValidationError):
        DiscordSettings(allow=["42", "43"], owner=raw)


def test_owner_key_must_be_allowed(tmp_path):
    with pytest.raises(ValidationError) as e:
        DiscordSettings(allow=["42"], owner="43")
    assert e.value.errors()[0]["loc"] == ("owner",)
    assert "owner must be one of dispatch.discord.allow" in e.value.errors()[0]["msg"]

    entry = _layers(tmp_path, {"allow": ["42"], "owner": "43"}).plan.entry("dispatch")
    assert entry.state == "failed" and entry.reason.startswith("invalid settings — dispatch.discord.owner: ")


def test_workspace_layer_cannot_set_the_owner(tmp_path):
    r = _layers(tmp_path, {"allow": ["42"]}, workspace={"owner": "43"})
    assert any("ignoring dispatch.discord.owner in " in w for w in r.warnings)
    assert r.settings["dispatch"].config.discord.resolved_owner() == "42"
    assert isinstance(r.settings["dispatch"].config, DispatchConfig)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    isolate_discord_env(monkeypatch, tmp_path)
    return install_fake_discord(monkeypatch)


def _ctx(tmp_path, **discord) -> PluginContext:
    paths = PluginPaths(global_config_dir=tmp_path / "global", workspace=None, state_dir=tmp_path / "state")
    return PluginContext(bus=EventBus(), tools=ToolRegistry(), hooks=None,
                         config=DispatchConfig(discord=discord), agent_config=None, paths=paths, llm=None)


def test_no_owner_with_several_allowed(tmp_path, fake):
    assert OWNER_LESS_LINE == ("discord: several accounts are allowed and none is the owner, so nothing is "
                               "sent first: localharness plugins enable dispatch --set discord.owner=<id>")
    rows = DispatchPlugin().doctor(_ctx(tmp_path, token="t", allow=["42", "43"]))
    assert [(r.status, r.detail) for r in rows][1:] == [("warn", OWNER_LESS_LINE)] and rows[0].status == "pass"
    for discord in ({"allow": ["42", "43"], "owner": "43"}, {"allow": ["42"]}):
        assert [r.status for r in DispatchPlugin().doctor(_ctx(tmp_path, token="t", **discord))] == ["pass"]
    assert [r.status for r in DispatchPlugin().doctor(_ctx(tmp_path))] == ["skip"]


@pytest.mark.parametrize("discord, owner", [
    ({"allow": ["42"]}, "42"),
    ({"allow": ["42", "43"], "owner": "43"}, "43"),
    ({"allow": ["42", "43"]}, ""),
])
async def test_make_channel_carries_the_owner(tmp_path, fake, discord, owner):
    p = DispatchPlugin()
    await p.start(_ctx(tmp_path, token="t", **discord))
    assert p.make_channel("discord", EventBus())._owner == owner


async def test_owner_conversation_is_opened_once(fake):
    ch = build_dispatch_discord(EventBus(), allow=["42"], channels=(), ack="", owner="42")
    await ch.start()
    try:
        first = await ch._adapter.owner_conversation("42")
        assert await ch._adapter.owner_conversation("42") is first
        assert first is fake.dm_channel(42) and first.id == 10042
        assert fake.owner_lookups == [42]
        await ch._adapter.send(first, "hello")
        assert ("send", "c10042", "hello") in fake.log
    finally:
        await ch.stop()


def test_the_installed_library_opens_a_direct_message_the_way_the_adapter_does():
    discord = pytest.importorskip("discord")
    from inspect import iscoroutinefunction

    assert iscoroutinefunction(discord.Client.fetch_user)
    assert iscoroutinefunction(discord.User.create_dm)
    assert issubclass(discord.Forbidden, discord.HTTPException)
