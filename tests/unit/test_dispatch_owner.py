"""Who the Discord bot may message first, and how a send with no message to answer reaches them."""
from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from localharness.config.loader import ConfigLoader
from localharness.dispatch.config import DiscordSettings, DispatchConfig
from localharness.plugins.resolve import resolve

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
