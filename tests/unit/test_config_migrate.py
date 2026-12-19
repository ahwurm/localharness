"""Tests for `localharness config migrate`.

Regression cover for the v0.9.1 upgrade gap (#15): `localharness init` bakes the
fully-resolved `org.permissions.deny_patterns` into config.yaml, so a later growth of
the shipped default deny list never reaches an existing install. `config migrate`
additively syncs the missing shipped defaults into an existing config — appending only,
never removing/reordering the user's own entries, and never touching any other key.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from localharness.cli.app import app
from localharness.config.defaults import CURRENT_INIT_NULLS_REVISION
from localharness.config.models import PermissionConfig

runner = CliRunner()

# The real v0.9.0 shipped default deny list (7 patterns), including the historically
# broken `bash_exec(sudo:*)` — the glob required a literal colon after `sudo`, so it
# matched no real command until v0.9.1 corrected it to `bash_exec(*sudo *)`.
OLD_7 = [
    "write(*/.env)",
    "write(*/secrets*)",
    "write(*/config.yaml)",
    "write(*/agents/*.yaml)",
    "bash_exec(sudo:*)",
    "bash_exec(rm -rf *)",
    "bash_exec(chmod 777 *)",
]


_ABSENT = object()


def _write_config(config_dir: Path, deny: list[str], *, allow_patterns=_ABSENT) -> Path:
    """Write a valid v0.9.0-shaped config.yaml with the given deny_patterns.

    `allow_patterns` reproduces the key every pre-v0.14 `init` wrote (D2); left out by default,
    because most of this file is about the deny list.
    """
    cfg = {
        "version": "1",
        "provider": {
            "provider_type": "vllm",
            "base_url": "http://localhost:8081/v1",
            "api_key": "none",
            "default_model": "Qwen/Qwen3-30B",
            "available_models": ["Qwen/Qwen3-30B"],
            "supports_function_calling": True,
            "timeout_seconds": 600.0,
        },
        "org": {
            "name": "default",
            "default_model": "Qwen/Qwen3-30B",
            "default_temperature": 0.6,
            "default_max_tokens": 4096,
            "permissions": {
                "mode": "auto",
                "deny_patterns": list(deny),
                "budget": {
                    "max_actions": 100,
                    "max_duration_minutes": 30.0,
                    "kill_file": "~/.localharness/KILL",
                },
            },
            "log_level": "info",
        },
    }
    if allow_patterns is not _ABSENT:
        cfg["org"]["permissions"]["allow_patterns"] = allow_patterns
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / "config.yaml"
    path.write_text(
        yaml.safe_dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8"
    )
    return path


def _run(config_dir: Path, *args: str):
    return runner.invoke(
        app, ["config", "migrate", "--config-dir", str(config_dir), *args]
    )


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(output: str) -> str:
    """`result.output` with the escape codes removed.

    Rich's highlighter colors parentheses and filenames, so `bash_exec(*sudo *)` is emitted as
    `bash_exec` + an escape + `(` + an escape + … — a literal substring that is present on screen
    and absent from the string. Whether color is on depends on what the runner thinks stdout is,
    which is not what any of these assertions are about: they are about the words the user reads.
    """
    return _ANSI.sub("", output)


def _deny(config_file: Path) -> list[str]:
    return yaml.safe_load(config_file.read_text())["org"]["permissions"]["deny_patterns"]


def test_migrate_adds_missing_shipped_defaults(tmp_path):
    """v0.9.0 config → migrate brings it to a superset incl. all 24 current defaults."""
    cfg = _write_config(tmp_path, OLD_7)
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output

    new_deny = _deny(cfg)
    shipped = PermissionConfig().deny_patterns
    # every shipped default is now present (superset incl. all 24)
    assert set(shipped).issubset(set(new_deny))
    # additive: the user's original 7 stay, in order, at the front
    assert new_deny[: len(OLD_7)] == OLD_7
    # the historically-broken sudo pattern STAYS (additive never removes)
    assert "bash_exec(sudo:*)" in new_deny
    # the corrected sudo pattern ARRIVES
    assert "bash_exec(*sudo *)" in new_deny
    # exactly the missing shipped defaults were appended, nothing else
    expected_missing = [p for p in shipped if p not in OLD_7]
    assert len(expected_missing) > 0
    assert new_deny == OLD_7 + expected_missing


def test_migrate_preserves_custom_user_pattern(tmp_path):
    """A user-added custom deny pattern survives the migration verbatim."""
    user = OLD_7 + ["bash_exec(*curl*)"]
    cfg = _write_config(tmp_path, user)
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output

    new_deny = _deny(cfg)
    assert "bash_exec(*curl*)" in new_deny
    # the user's whole list is preserved, in order, at the front
    assert new_deny[: len(user)] == user
    assert set(PermissionConfig().deny_patterns).issubset(set(new_deny))


def test_migrate_leaves_other_keys_semantically_unchanged(tmp_path):
    """Only org.permissions.deny_patterns changes; every other key re-parses identically."""
    cfg = _write_config(tmp_path, OLD_7)
    before = yaml.safe_load(cfg.read_text())
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output

    after = yaml.safe_load(cfg.read_text())
    for d in (before, after):
        d["org"]["permissions"].pop("deny_patterns")
        # the migration's own revision stamps are bookkeeping, not user keys
        d["org"]["permissions"].pop("defaults_revision", None)
        d["org"]["permissions"].pop("init_nulls_revision", None)
    # ...and this stale fixture carries init's old `max_actions: 100`, which the init-nulls step clears
    before["org"]["permissions"]["budget"]["max_actions"] = None
    # revision 2 clears init's dumped temperature (it was never applied) the same way
    before["org"]["default_temperature"] = None
    assert after == before


def test_migrate_dry_run_writes_nothing(tmp_path):
    """--dry-run reports what would change but leaves the file byte-identical, no backup."""
    cfg = _write_config(tmp_path, OLD_7)
    before = cfg.read_bytes()
    result = _run(tmp_path, "--dry-run")
    assert result.exit_code == 0, result.output

    assert cfg.read_bytes() == before
    assert list(tmp_path.glob("config.yaml.bak-*")) == []
    # still reports the patterns it WOULD add
    assert "bash_exec(*sudo *)" in _plain(result.output)


def test_migrate_writes_backup_with_premigration_bytes(tmp_path):
    """A real run writes a timestamped backup equal to the pre-migration bytes."""
    cfg = _write_config(tmp_path, OLD_7)
    before = cfg.read_bytes()
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output

    backups = list(tmp_path.glob("config.yaml.bak-*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == before
    # and the live file actually changed
    assert cfg.read_bytes() != before


def test_migrate_is_idempotent(tmp_path):
    """A second run is a no-op: reports up to date, adds nothing, writes no new backup."""
    cfg = _write_config(tmp_path, OLD_7)
    first = _run(tmp_path)
    assert first.exit_code == 0, first.output
    after_first = cfg.read_bytes()
    backups_after_first = sorted(tmp_path.glob("config.yaml.bak-*"))
    assert len(backups_after_first) == 1

    second = _run(tmp_path)
    assert second.exit_code == 0, second.output
    assert "up to date" in second.output.lower()
    # no change, no new backup
    assert cfg.read_bytes() == after_first
    assert sorted(tmp_path.glob("config.yaml.bak-*")) == backups_after_first


def test_migrate_missing_config_fails(tmp_path):
    """No config.yaml → clear failure pointing at init, non-zero exit."""
    result = _run(tmp_path)
    assert result.exit_code != 0
    assert "init" in result.output.lower()


def test_migrate_broken_yaml_fails(tmp_path):
    """Unparseable config.yaml → non-zero exit, nothing written."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.yaml").write_text("{ broken: [unterminated\n", encoding="utf-8")
    result = _run(tmp_path)
    assert result.exit_code != 0
    assert list(tmp_path.glob("config.yaml.bak-*")) == []


# --------------------------------------------------------------------------- #
# Revision-stamping semantics (redesign: the sync auto-applies on first start
# after a package upgrade; the stamp is what makes auto-apply safe).
# --------------------------------------------------------------------------- #

def test_migrate_stamps_current_defaults_revision(tmp_path):
    """After migrating, the config is stamped at the current shipped defaults revision."""
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION

    cfg = _write_config(tmp_path, OLD_7)
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    data = yaml.safe_load(cfg.read_text())
    assert data["org"]["permissions"]["defaults_revision"] == CURRENT_DEFAULTS_REVISION


def test_absent_revision_key_reads_as_zero_and_plans_migration(tmp_path):
    """A config with no defaults_revision key = revision 0 → a migration is planned."""
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION
    from localharness.config.migrate import plan

    cfg = _write_config(tmp_path, OLD_7)
    data = yaml.safe_load(cfg.read_text())
    assert "defaults_revision" not in data["org"]["permissions"]

    p = plan(data)
    assert p is not None
    assert p.from_revision == 0
    assert p.to_revision == CURRENT_DEFAULTS_REVISION
    assert len(p.added) > 0


def test_migrate_respects_deliberate_removal_after_stamp(tmp_path):
    """THE load-bearing property: a default deleted AFTER the config is stamped current is
    never re-added — subsequent migrations/startups add nothing and never nag. This is why
    auto-apply is safe."""
    cfg = _write_config(tmp_path, OLD_7)
    assert _run(tmp_path).exit_code == 0  # brings config to current revision + full list

    # user deliberately deletes a shipped default
    data = yaml.safe_load(cfg.read_text())
    removed = "bash_exec(*poweroff*)"
    assert removed in data["org"]["permissions"]["deny_patterns"]
    data["org"]["permissions"]["deny_patterns"].remove(removed)
    cfg.write_text(yaml.safe_dump(data, default_flow_style=False, sort_keys=False))
    before = cfg.read_bytes()

    # migrate again → removal respected: nothing re-added, up to date, zero writes
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert "up to date" in result.output.lower()
    assert removed not in _deny(cfg)
    assert cfg.read_bytes() == before


# --------------------------------------------------------------------------- #
# Startup auto-apply seam (first `start` after a package upgrade folds it in).
# Driven directly the way existing start_cmd tests import helpers.
# --------------------------------------------------------------------------- #

def test_start_auto_migrate_applies_stamps_and_backs_up_once_then_quiet(tmp_path):
    """The `start` seam runs the same engine: a stale config is migrated, stamped, and
    backed up exactly once; a second call is a no-op (zero writes, zero new backups)."""
    from localharness.cli.start_cmd import _auto_migrate_deny_defaults
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION

    cfg = _write_config(tmp_path, OLD_7)
    _auto_migrate_deny_defaults(cfg)

    data = yaml.safe_load(cfg.read_text())
    assert set(PermissionConfig().deny_patterns).issubset(
        set(data["org"]["permissions"]["deny_patterns"])
    )
    assert data["org"]["permissions"]["defaults_revision"] == CURRENT_DEFAULTS_REVISION
    assert len(list(tmp_path.glob("config.yaml.bak-*"))) == 1
    after_first = cfg.read_bytes()

    # second call: already at current revision → no-op
    _auto_migrate_deny_defaults(cfg)
    assert cfg.read_bytes() == after_first
    assert len(list(tmp_path.glob("config.yaml.bak-*"))) == 1


def test_start_auto_migrate_failure_does_not_raise(tmp_path, monkeypatch):
    """A migration failure must NEVER block startup — the seam swallows it and returns."""
    from localharness.cli import start_cmd
    from localharness.config import migrate as migrate_mod

    cfg = _write_config(tmp_path, OLD_7)
    before = cfg.read_bytes()

    def _boom(*a, **k):
        raise OSError("simulated write failure")

    monkeypatch.setattr(migrate_mod, "apply", _boom)

    # must not raise out of startup
    start_cmd._auto_migrate_deny_defaults(cfg)
    # config untouched, no partial backup
    assert cfg.read_bytes() == before
    assert list(tmp_path.glob("config.yaml.bak-*")) == []


# --------------------------------------------------------------------------- #
# D2 — the v0.14 removal of `org.permissions.allow_patterns`.
#
# Every pre-v0.14 `localharness init` wrote `allow_patterns: []`. v0.14 removed the key, which
# made those configs unloadable — and `config migrate`, the documented repair, failed on the
# same validator before it could write. These pin both halves: an old-init-shaped config loads
# through the model, and migrate strips the key and writes.
# --------------------------------------------------------------------------- #

def _perms(config_file: Path) -> dict:
    return yaml.safe_load(config_file.read_text())["org"]["permissions"]


def test_an_old_init_config_loads_through_the_real_loader(tmp_path, caplog):
    """The exact shape `init` wrote before v0.14: mode `auto` + `allow_patterns: []` + denies.

    Through `HarnessConfig`, not a bare `PermissionConfig` — this is what `start` does, and it
    is what failed with "Value error, permissions.allow_patterns was removed in v0.14".

    The mode those files carry has had two lives. v0.14.0 read `auto` as the retired v0.13
    spelling and remapped it onto `guarded` with a deprecation notice; the owner ruling of
    2026-09-11 made `auto` a real mode and the shipped default, so the same word in the same
    old file now loads as itself and says nothing. Either way the property this test is for is
    unchanged: an untouched pre-v0.14 config still starts.
    """
    from localharness.agent.gate_types import DEFAULT_MODE
    from localharness.config.models import HarnessConfig

    cfg = _write_config(tmp_path, OLD_7, allow_patterns=[])
    with caplog.at_level(logging.WARNING, logger="localharness.config.models"):
        loaded = HarnessConfig.model_validate(yaml.safe_load(cfg.read_text()))
    assert loaded.org.permissions.mode == DEFAULT_MODE == "auto"
    assert loaded.org.permissions.deny_patterns == OLD_7
    # The deprecation notice is a LOG record, never `warnings.warn`: a validator that raises
    # under `-W error::DeprecationWarning` takes `config migrate` — the repair for this exact
    # config — down with it.
    notices = "\n".join(r.getMessage() for r in caplog.records)
    assert "allow_patterns" in notices and "grants.yaml" in notices
    assert "permissions.mode" not in notices, "a real mode was reported as a retired spelling"


def test_migrate_strips_an_empty_allow_patterns_and_writes(tmp_path):
    """The repair path: migrate removes the key, the result validates, the file is written."""
    cfg = _write_config(tmp_path, OLD_7, allow_patterns=[])
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert "allow_patterns" not in _perms(cfg)
    assert "permissions.allow_patterns" in _plain(result.output)
    # and the migrated file is loadable — the thing that was broken
    from localharness.config.models import HarnessConfig

    HarnessConfig.model_validate(yaml.safe_load(cfg.read_text()))


def test_migrate_strips_a_populated_allow_patterns_and_names_the_entries(tmp_path):
    """A non-empty list is a real loosening intent this release does not honor. It is removed
    too — migrate is the ONLY way past a validator that otherwise blocks every start — and the
    output says the entries were never honored rather than dropping them silently."""
    cfg = _write_config(tmp_path, OLD_7, allow_patterns=["bash_exec(*)", "write(*)"])
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert "allow_patterns" not in _perms(cfg)
    assert "bash_exec(*)" in _plain(result.output) and "never honored" in _plain(result.output)


def test_migrate_repairs_the_dead_key_even_when_already_stamped_current(tmp_path):
    """Revision-gating alone would refuse: `allow_patterns` blocks loading at ANY stamp."""
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION

    cfg = _write_config(tmp_path, PermissionConfig().deny_patterns, allow_patterns=[])
    data = yaml.safe_load(cfg.read_text())
    data["org"]["permissions"]["defaults_revision"] = CURRENT_DEFAULTS_REVISION
    data["org"]["permissions"]["init_nulls_revision"] = CURRENT_INIT_NULLS_REVISION
    cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert "allow_patterns" not in _perms(cfg)


def test_migrate_carries_the_embedded_chmod_fix_into_an_old_config(tmp_path):
    r"""#159: `bash_exec(chmod 777 *)` is anchored, so `find . -exec chmod 777 {} \;` passed it.

    The embedded form must actually REACH an old install — which it could not while the same
    config's `allow_patterns` made migrate refuse to write.
    """
    cfg = _write_config(tmp_path, OLD_7, allow_patterns=[])
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert "bash_exec(*chmod 777*)" in cfg.read_text()


def test_migrate_leaves_other_keys_unchanged_when_stripping_the_dead_key(tmp_path):
    """The removal is surgical: nothing else in the file moves."""
    cfg = _write_config(tmp_path, OLD_7, allow_patterns=[])
    before = yaml.safe_load(cfg.read_text())
    before["org"]["permissions"].pop("allow_patterns")
    assert _run(tmp_path).exit_code == 0

    after = yaml.safe_load(cfg.read_text())
    for d in (before, after):
        d["org"]["permissions"].pop("deny_patterns")
        d["org"]["permissions"].pop("defaults_revision", None)
        d["org"]["permissions"].pop("init_nulls_revision", None)
    before["org"]["permissions"]["budget"]["max_actions"] = None  # init's old 100, cleared once
    before["org"]["default_temperature"] = None  # revision 2: init's dumped 0.6, cleared once
    assert after == before


def test_start_auto_migrate_repairs_the_dead_key_before_the_loader_reads_it(tmp_path):
    """`start` runs the same engine before loading, so an upgrading user never sees the error."""
    from localharness.cli.start_cmd import _auto_migrate_deny_defaults

    cfg = _write_config(tmp_path, OLD_7, allow_patterns=[])
    _auto_migrate_deny_defaults(cfg)
    assert "allow_patterns" not in _perms(cfg)
    assert len(list(tmp_path.glob("config.yaml.bak-*"))) == 1


# --------------------------------------------------------------------------- #
# R10: the dead-key repair must not smuggle the deny defaults back in, and it
# has to reach the agent/division files `write_agent` stamped the same way.
# --------------------------------------------------------------------------- #

def test_repairing_the_dead_key_at_the_current_stamp_re_adds_nothing(tmp_path):
    """R10: the removal-respect promise survives the repair path.

    A config stamped current still gets a plan when `allow_patterns` is present — but that plan
    is the removal and NOTHING else. Re-appending a shipped default the user deliberately
    deleted, just because the dead key happened to be in the same file, contradicts the whole
    reason auto-apply is safe to run unattended."""
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION
    from localharness.config.migrate import plan

    deny = list(PermissionConfig().deny_patterns)
    deleted = deny.pop()  # a shipped default the user removed on purpose
    cfg = _write_config(tmp_path, deny, allow_patterns=[])
    data = yaml.safe_load(cfg.read_text())
    data["org"]["permissions"]["defaults_revision"] = CURRENT_DEFAULTS_REVISION
    data["org"]["permissions"]["init_nulls_revision"] = CURRENT_INIT_NULLS_REVISION
    cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    p = plan(yaml.safe_load(cfg.read_text()))
    assert p is not None
    assert p.added == [], "a stamped-current config must not have defaults re-added"
    assert p.removed_allow_patterns == []

    assert _run(tmp_path).exit_code == 0
    assert "allow_patterns" not in _perms(cfg)
    assert deleted not in _deny(cfg), "the deleted default came back"


def _write_agent_file(config_dir: Path, name: str, *, allow_patterns, subdir: str = "agents") -> Path:
    """An agent/division file exactly as pre-v0.14 `write_agent` wrote it: the model's own
    serialization, `allow_patterns: []` and all."""
    perms: dict = {"mode": "guarded", "deny_patterns": []}
    if allow_patterns is not _ABSENT:
        perms["allow_patterns"] = allow_patterns
    body: dict = {"name": name, "role": f"{name} agent.", "permissions": perms}
    if subdir == "divisions":
        body = {"name": name, "description": f"{name} division.", "permissions": body["permissions"]}
    path = config_dir / subdir / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


def test_migrate_strips_the_dead_key_from_an_agent_file_that_only_warns(tmp_path, caplog):
    """R10: `write_agent` stamped every agent file with `allow_patterns: []` too, and migrate
    never looked there — so the file warned on every single load with no repair path."""
    from localharness.config.loader import ConfigLoader

    _write_config(tmp_path, PermissionConfig().deny_patterns)
    agent = _write_agent_file(tmp_path, "scout", allow_patterns=[])

    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert "scout.yaml" in _plain(result.output)
    assert "allow_patterns" not in yaml.safe_load(agent.read_text())["permissions"]
    assert len(list((tmp_path / "agents").glob("scout.yaml.bak-*"))) == 1

    with caplog.at_level(logging.WARNING, logger="localharness.config.models"):
        assert ConfigLoader(config_dir=tmp_path).load_agent("scout").name == "scout"
    assert not [r for r in caplog.records if "allow_patterns" in r.getMessage()], (
        "the repaired file must load with no deprecation notice left to emit"
    )


def test_migrate_strips_a_populated_dead_key_from_an_agent_file_and_names_it(tmp_path):
    """A populated `allow_patterns` in an agent file does not warn — it fails validation, so the
    agent cannot be loaded at all. Migrate removes it and says the entries were never honored."""
    from localharness.config.loader import ConfigLoader

    _write_config(tmp_path, PermissionConfig().deny_patterns)
    agent = _write_agent_file(tmp_path, "scout", allow_patterns=["bash_exec(*)"])

    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert "scout.yaml" in _plain(result.output) and "bash_exec(*)" in _plain(result.output)
    assert "allow_patterns" not in yaml.safe_load(agent.read_text())["permissions"]
    assert ConfigLoader(config_dir=tmp_path).load_agent("scout").name == "scout"


def test_migrate_strips_the_dead_key_from_a_division_file(tmp_path):
    """Divisions sit on the same cascade (`loader._global_layer_permission`) and were written by
    the same serializer, so they carry the same dead key."""
    _write_config(tmp_path, PermissionConfig().deny_patterns)
    division = _write_agent_file(tmp_path, "research", allow_patterns=[], subdir="divisions")

    assert _run(tmp_path).exit_code == 0
    assert "allow_patterns" not in yaml.safe_load(division.read_text())["permissions"]


def test_a_clean_tree_plans_nothing(tmp_path):
    """No config work, no agent file carrying the dead key → None, zero writes, zero backups."""
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION
    from localharness.config.migrate import load_plan

    cfg = _write_config(tmp_path, PermissionConfig().deny_patterns)
    data = yaml.safe_load(cfg.read_text())
    data["org"]["permissions"]["defaults_revision"] = CURRENT_DEFAULTS_REVISION
    data["org"]["permissions"]["init_nulls_revision"] = CURRENT_INIT_NULLS_REVISION
    cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    _write_agent_file(tmp_path, "scout", allow_patterns=_ABSENT)

    _original, p = load_plan(cfg)
    assert p is None

    before = cfg.read_bytes()
    result = _run(tmp_path)
    assert result.exit_code == 0
    assert "up to date" in result.output.lower()
    assert cfg.read_bytes() == before
    assert list(tmp_path.glob("**/*.bak-*")) == []


def test_start_auto_migrate_repairs_an_agent_file_and_says_so(tmp_path):
    """The startup receipt names the sidecar files too — a silent file rewrite is not a receipt."""
    import io
    from contextlib import redirect_stdout

    from localharness.cli.start_cmd import _auto_migrate_deny_defaults

    cfg = _write_config(tmp_path, PermissionConfig().deny_patterns)
    data = yaml.safe_load(cfg.read_text())
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION

    data["org"]["permissions"]["defaults_revision"] = CURRENT_DEFAULTS_REVISION

    data["org"]["permissions"]["init_nulls_revision"] = CURRENT_INIT_NULLS_REVISION
    cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    agent = _write_agent_file(tmp_path, "scout", allow_patterns=[])

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        _auto_migrate_deny_defaults(cfg)
    out = buffer.getvalue()

    assert "allow_patterns" not in yaml.safe_load(agent.read_text())["permissions"]
    assert "scout.yaml" in out
    assert list(tmp_path.glob("config.yaml.bak-*")) == [], "config.yaml needed nothing — leave it"


# --------------------------------------------------------------------------- #
# `write(*/agents/*.yaml)` left the shipped defaults (the agent may build its own specialists;
# what one starts, loads or loosens waits for the user at start). New installs ship without it;
# the migration never re-adds it and never takes it away from a config that holds it.
# --------------------------------------------------------------------------- #

AGENTS_YAML_DENY = "write(*/agents/*.yaml)"


def test_plan_never_re_adds_the_agents_yaml_deny(tmp_path):
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION
    from localharness.config.migrate import plan

    # Revision 2's 25 patterns without this one: the 3 other writes and the 21 shell patterns.
    without = [p for p in PermissionConfig().deny_patterns if p != AGENTS_YAML_DENY][:24]
    cfg = _write_config(tmp_path, without)
    data = yaml.safe_load(cfg.read_text())
    data["org"]["permissions"]["defaults_revision"] = 2
    cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    p = plan(yaml.safe_load(cfg.read_text()))
    assert p is not None and p.from_revision == 2
    assert AGENTS_YAML_DENY not in p.added

    data["org"]["permissions"]["defaults_revision"] = CURRENT_DEFAULTS_REVISION

    data["org"]["permissions"]["init_nulls_revision"] = CURRENT_INIT_NULLS_REVISION
    assert plan(data) is None

    assert _run(tmp_path).exit_code == 0
    assert AGENTS_YAML_DENY not in _deny(cfg)
    assert _perms(cfg)["defaults_revision"] == CURRENT_DEFAULTS_REVISION


def test_a_config_that_holds_the_agents_yaml_deny_keeps_it(tmp_path):
    cfg = _write_config(tmp_path, OLD_7)

    assert _run(tmp_path).exit_code == 0

    new_deny = _deny(cfg)
    assert new_deny[: len(OLD_7)] == OLD_7, "kept, in place"
    assert new_deny.count(AGENTS_YAML_DENY) == 1


# --------------------------------------------------------------------------- #
# `agent.self_check` left the config (`AgentConfig` forbids unknown keys): migrate drops it from the
# global agent files and the global overrides' `agent:` section, and says so only when it was on.
# --------------------------------------------------------------------------- #


def _current_config(tmp_path: Path) -> Path:
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION

    cfg = _write_config(tmp_path, PermissionConfig().deny_patterns)
    data = yaml.safe_load(cfg.read_text())
    data["org"]["permissions"]["defaults_revision"] = CURRENT_DEFAULTS_REVISION
    data["org"]["permissions"]["init_nulls_revision"] = CURRENT_INIT_NULLS_REVISION
    cfg.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return cfg


def _agent_with_self_check(config_dir: Path, name: str, self_check) -> Path:
    path = config_dir / "agents" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"name": name, "role": f"{name} agent.", "self_check": self_check}, sort_keys=False),
        encoding="utf-8")
    return path


def _overrides_with_self_check(config_dir: Path, self_check) -> Path:
    path = config_dir / "overrides.yaml"
    path.write_text(
        yaml.safe_dump({"agent": {"self_check": self_check, "baton_gate": {"enabled": True}}},
                       sort_keys=False), encoding="utf-8")
    return path


def _start_receipt(cfg: Path) -> str:
    import io
    from contextlib import redirect_stdout

    from localharness.cli.start_cmd import _auto_migrate_deny_defaults

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        _auto_migrate_deny_defaults(cfg)
    return " ".join(buffer.getvalue().split())


def test_self_check_enabled_in_an_agent_file_is_dropped_and_said_once(tmp_path):
    from localharness.config.migrate import SELF_CHECK_DROPPED, load_plan

    cfg = _current_config(tmp_path)
    agent = _agent_with_self_check(tmp_path, "scout", {"enabled": True})

    _original, p = load_plan(cfg)
    assert p is not None and [s.path for s in p.sidecars] == [agent]
    assert p.sidecars[0].self_check is True and "self_check" not in p.sidecars[0].updated

    out = _start_receipt(cfg)
    assert out.count(SELF_CHECK_DROPPED) == 1
    assert "self_check" not in yaml.safe_load(agent.read_text())
    assert len(list((tmp_path / "agents").glob("scout.yaml.bak-*"))) == 1
    assert list(tmp_path.glob("config.yaml.bak-*")) == []


def test_self_check_disabled_is_dropped_without_the_line(tmp_path):
    from localharness.config.migrate import SELF_CHECK_DROPPED

    cfg = _current_config(tmp_path)
    off = _agent_with_self_check(tmp_path, "off", {"enabled": False})
    bare = _agent_with_self_check(tmp_path, "bare", {})

    out = _start_receipt(cfg)
    assert SELF_CHECK_DROPPED not in out
    for path in (off, bare):
        assert "self_check" not in yaml.safe_load(path.read_text())
        assert len(list(path.parent.glob(f"{path.name}.bak-*"))) == 1


def test_self_check_enabled_in_two_files_is_said_once(tmp_path):
    from localharness.config.migrate import SELF_CHECK_DROPPED

    cfg = _current_config(tmp_path)
    agent = _agent_with_self_check(tmp_path, "scout", {"enabled": True})
    overrides = _overrides_with_self_check(tmp_path, {"enabled": True})

    assert _start_receipt(cfg).count(SELF_CHECK_DROPPED) == 1
    assert "self_check" not in yaml.safe_load(agent.read_text())
    assert yaml.safe_load(overrides.read_text()) == {"agent": {"baton_gate": {"enabled": True}}}


def test_self_check_in_overrides_alone_rewrites_only_that_file(tmp_path):
    from localharness.config.migrate import SELF_CHECK_DROPPED, load_plan

    cfg = _current_config(tmp_path)
    overrides = _overrides_with_self_check(tmp_path, {"enabled": True})
    before = cfg.read_bytes()

    _original, p = load_plan(cfg)
    assert p is not None and p.config_unchanged and [s.path for s in p.sidecars] == [overrides]

    assert SELF_CHECK_DROPPED in _start_receipt(cfg)
    assert cfg.read_bytes() == before
    assert "self_check" not in yaml.safe_load(overrides.read_text())["agent"]
    assert len(list(tmp_path.glob("overrides.yaml.bak-*"))) == 1
    assert load_plan(cfg)[1] is None


def test_self_check_absent_leaves_every_file_alone(tmp_path):
    from localharness.config.migrate import load_plan

    cfg = _current_config(tmp_path)
    agent = _write_agent_file(tmp_path, "scout", allow_patterns=_ABSENT)
    overrides = tmp_path / "overrides.yaml"
    overrides.write_text(yaml.safe_dump({"agent": {"baton_gate": {"enabled": True}}}), encoding="utf-8")
    before = (agent.read_bytes(), overrides.read_bytes())

    assert load_plan(cfg)[1] is None
    assert _start_receipt(cfg) == ""
    assert (agent.read_bytes(), overrides.read_bytes()) == before


def test_self_check_is_dropped_even_while_the_init_nulls_step_is_held_back(tmp_path):
    import os

    import pytest

    from localharness.config import migrate

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root writes a read-only file")
    cfg = _write_config(tmp_path, PermissionConfig().deny_patterns)
    agent = _agent_with_self_check(tmp_path, "scout", {"enabled": True})
    data = yaml.safe_load(agent.read_text())
    data["permissions"] = {"budget": {"max_actions": 100}}
    agent.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    cfg.chmod(0o444)
    try:
        original, p = migrate.load_plan(cfg)
        assert p is not None and p.init_nulls_due
        try:
            migrate.apply(cfg, original, p)
        except migrate.PartialMigrationError as exc:
            assert exc.nulls_held
    finally:
        cfg.chmod(0o644)
    on_disk = yaml.safe_load(agent.read_text())
    assert "self_check" not in on_disk
    assert on_disk["permissions"]["budget"]["max_actions"] == 100, "init's value waits for the stamp"


def test_self_check_dry_run_lists_the_drop_and_writes_nothing(tmp_path):
    from localharness.config.migrate import SELF_CHECK_DROPPED

    _current_config(tmp_path)
    agent = _agent_with_self_check(tmp_path, "scout", {"enabled": True})
    before = agent.read_bytes()

    result = _run(tmp_path, "--dry-run")
    assert result.exit_code == 0, result.output
    assert " ".join(_plain(result.output).split()).count(SELF_CHECK_DROPPED) == 1
    assert agent.read_bytes() == before and list(tmp_path.glob("**/*.bak-*")) == []

    _agent_with_self_check(tmp_path, "scout", {"enabled": False})
    assert SELF_CHECK_DROPPED not in " ".join(_plain(_run(tmp_path, "--dry-run").output).split())


# --------------------------------------------------------------------------- #
# the retired `task_flow` entries: migrate drops them from the global agent files and the global
# overrides' `agent:` section, and says so once.
# --------------------------------------------------------------------------- #

RETIRED_TASK_FLOW = {
    "executor": {"actions": 30, "minutes": 20}, "explorer": {"actions": 12, "minutes": 8}, "flow_cap_minutes": 120,
    "revisions": {"reply": 2, "plan": 3, "run": 1}, "panels": {"reply": ["factual"], "plan": ["factual"]},
    "critics": {"jtbd": {"actions": 12, "minutes": 10}}, "reply_opening": False,
}
KEPT_TASK_FLOW = {
    "revisions": {"reply": 2}, "panels": {"reply": ["factual"]},
    "critics": {"jtbd": {"actions": 12, "minutes": 10}}, "reply_opening": False,
}


def _agent_with_task_flow(config_dir: Path, name: str, task_flow) -> Path:
    path = config_dir / "agents" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"name": name, "role": f"{name} agent.", "permissions": {"mode": "guarded"},
                                    "task_flow": task_flow}, sort_keys=False), encoding="utf-8")
    return path


def _overrides_with_task_flow(config_dir: Path, task_flow) -> Path:
    path = config_dir / "overrides.yaml"
    path.write_text(yaml.safe_dump({"agent": {"task_flow": task_flow, "baton_gate": {"enabled": True}}},
                                   sort_keys=False), encoding="utf-8")
    return path


def _task_flow_notes(config_dir: Path, name: str = "scout") -> tuple[str, ...]:
    from localharness.config.loader import ConfigLoader
    from localharness.orchestrator.task_flow.limits import limited
    from localharness.orchestrator.task_flow.panel import critic_names

    return limited(ConfigLoader(config_dir=config_dir, local_config_dir=None).load_agent(name).task_flow,
                   known=critic_names())[1]


def test_task_flow_executor_in_an_agent_file_is_dropped_the_agent_loads_and_the_receipt_is_said_once(tmp_path):
    import pytest

    from localharness.config.loader import RETIRED_KEY_HINT, ConfigLoader, ConfigValidationError
    from localharness.config.migrate import TASK_FLOW_DROPPED, load_plan

    cfg = _current_config(tmp_path)
    task_flow = {"executor": {"actions": 30, "minutes": 20}, "critics": {"jtbd": {"actions": 12, "minutes": 10}},
                 "reply_opening": False}
    agent = _agent_with_task_flow(tmp_path, "scout", task_flow)
    before, original = agent.read_bytes(), yaml.safe_load(agent.read_text())
    with pytest.raises(ConfigValidationError) as refused:
        ConfigLoader(config_dir=tmp_path, local_config_dir=None).load_agent("scout")
    line = agent.read_text().splitlines().index("  executor:") + 1
    assert f"task_flow.executor (line {line}): {RETIRED_KEY_HINT}" in str(refused.value)

    _original, p = load_plan(cfg)
    assert p is not None and [s.path for s in p.sidecars] == [agent]
    assert p.sidecars[0].task_flow == ("task_flow.executor",)

    assert _start_receipt(cfg).count(TASK_FLOW_DROPPED) == 1
    assert yaml.safe_load(agent.read_text()) == {
        **original, "task_flow": {k: v for k, v in task_flow.items() if k != "executor"}}
    backups = list((tmp_path / "agents").glob("scout.yaml.bak-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == before
    assert list(tmp_path.glob("config.yaml.bak-*")) == []
    assert _task_flow_notes(tmp_path) == ()
    assert load_plan(cfg)[1] is None and _start_receipt(cfg) == ""


def test_task_flow_revisions_plan_in_an_agent_file_is_dropped_and_the_reply_level_stays(tmp_path):
    from localharness.config.migrate import TASK_FLOW_DROPPED

    cfg = _current_config(tmp_path)
    agent = _agent_with_task_flow(tmp_path, "scout", {"revisions": {"reply": 2, "plan": 3}})
    assert _task_flow_notes(tmp_path) == ("task_flow.revisions.plan: has no revisions to configure; dropped",)

    assert _start_receipt(cfg).count(TASK_FLOW_DROPPED) == 1
    assert yaml.safe_load(agent.read_text())["task_flow"] == {"revisions": {"reply": 2}}
    assert _task_flow_notes(tmp_path) == ()


def test_task_flow_panels_plan_in_an_agent_file_is_dropped_and_the_reply_panel_stays(tmp_path):
    from localharness.config.migrate import TASK_FLOW_DROPPED

    cfg = _current_config(tmp_path)
    agent = _agent_with_task_flow(tmp_path, "scout", {"panels": {"reply": ["factual"], "plan": ["factual"]}})
    assert _task_flow_notes(tmp_path) == ("task_flow.panels.plan: is not a boundary; dropped",)

    assert _start_receipt(cfg).count(TASK_FLOW_DROPPED) == 1
    assert yaml.safe_load(agent.read_text())["task_flow"] == {"panels": {"reply": ["factual"]}}
    assert not any("is not a boundary" in note for note in _task_flow_notes(tmp_path))


def test_task_flow_every_retired_entry_in_an_agent_file_and_overrides_loads_clean_and_is_said_once(tmp_path):
    from localharness.config.migrate import TASK_FLOW_DROPPED, load_plan

    cfg = _current_config(tmp_path)
    agent = _agent_with_task_flow(tmp_path, "scout", RETIRED_TASK_FLOW)
    overrides = _overrides_with_task_flow(tmp_path, {"executor": {"actions": 30, "minutes": 20}, "revisions": {"plan": 1}})
    assert [s.task_flow for s in load_plan(cfg)[1].sidecars] == [
        ("task_flow.executor", "task_flow.explorer", "task_flow.flow_cap_minutes", "task_flow.revisions.plan",
         "task_flow.revisions.run", "task_flow.panels.plan"),
        ("task_flow.executor", "task_flow.revisions.plan")]

    assert _start_receipt(cfg).count(TASK_FLOW_DROPPED) == 1
    assert yaml.safe_load(agent.read_text())["task_flow"] == KEPT_TASK_FLOW
    assert yaml.safe_load(overrides.read_text())["agent"] == {"task_flow": {"revisions": {}}, "baton_gate": {"enabled": True}}
    assert len(list((tmp_path / "agents").glob("scout.yaml.bak-*"))) == 1
    assert len(list(tmp_path.glob("overrides.yaml.bak-*"))) == 1
    assert not any(note.startswith("task_flow.") for note in _task_flow_notes(tmp_path))
    assert load_plan(cfg)[1] is None and _start_receipt(cfg) == ""


def test_task_flow_retired_entries_in_overrides_alone_rewrite_only_that_file(tmp_path):
    from localharness.config.migrate import TASK_FLOW_DROPPED, load_plan

    cfg = _current_config(tmp_path)
    overrides = _overrides_with_task_flow(tmp_path, RETIRED_TASK_FLOW)
    before = cfg.read_bytes()

    _original, p = load_plan(cfg)
    assert p is not None and p.config_unchanged and [s.path for s in p.sidecars] == [overrides]

    assert _start_receipt(cfg).count(TASK_FLOW_DROPPED) == 1
    assert cfg.read_bytes() == before
    assert yaml.safe_load(overrides.read_text())["agent"] == {"task_flow": KEPT_TASK_FLOW, "baton_gate": {"enabled": True}}
    assert len(list(tmp_path.glob("overrides.yaml.bak-*"))) == 1
    assert load_plan(cfg)[1] is None


def test_task_flow_drop_keeps_every_other_key_value_for_value_and_in_order(tmp_path):
    cfg = _current_config(tmp_path)
    agent = tmp_path / "agents" / "scout.yaml"
    agent.parent.mkdir(parents=True)
    before = {"name": "scout", "role": "scout agent.", "task_flow": RETIRED_TASK_FLOW,
              "permissions": {"mode": "guarded", "deny_patterns": ["write(*/out.csv)"]}}
    agent.write_text(yaml.safe_dump(before, sort_keys=False), encoding="utf-8")

    _start_receipt(cfg)
    after = yaml.safe_load(agent.read_text())
    assert after == {**before, "task_flow": KEPT_TASK_FLOW}
    assert list(after) == list(before)
    assert list(after["task_flow"]) == [k for k in before["task_flow"] if k not in ("executor", "explorer", "flow_cap_minutes")]


def test_task_flow_without_retired_entries_leaves_every_file_alone(tmp_path):
    from localharness.config.migrate import load_plan

    cfg = _current_config(tmp_path)
    agent = _agent_with_task_flow(tmp_path, "scout", {
        "revisions": {"reply": 2}, "panels": {"open": ["parsimony"]},
        "critics": {"jtbd": {"actions": 12, "minutes": 10}}, "reply_opening": False})
    overrides = _overrides_with_task_flow(tmp_path, {"revisions": {"reply": 1}, "panels": {"check": ["security"]}})
    before = (agent.read_bytes(), overrides.read_bytes())

    assert load_plan(cfg)[1] is None
    assert _start_receipt(cfg) == ""
    assert (agent.read_bytes(), overrides.read_bytes()) == before
    assert list(tmp_path.glob("**/*.bak-*")) == []


def test_task_flow_in_a_file_that_does_not_parse_is_left_alone(tmp_path):
    from localharness.config.migrate import load_plan

    cfg = _current_config(tmp_path)
    broken = tmp_path / "agents" / "broken.yaml"
    broken.parent.mkdir(parents=True)
    broken.write_text("task_flow: {executor: [", encoding="utf-8")
    before = broken.read_bytes()

    _original, p = load_plan(cfg)
    assert p is None or broken not in [s.path for s in p.sidecars]
    assert _start_receipt(cfg) == ""
    assert broken.read_bytes() == before and list(tmp_path.glob("**/*.bak-*")) == []


def test_task_flow_in_a_file_that_cannot_be_written_stays_and_the_receipt_is_not_said(tmp_path, capsys):
    import os

    import pytest

    from localharness.config.loader import RETIRED_KEY_HINT, ConfigLoader, ConfigValidationError
    from localharness.config.migrate import RETIRED_TASK_FLOW_KEYS, TASK_FLOW_DROPPED, load_plan

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root writes a read-only file")
    cfg = _current_config(tmp_path)
    agent = _agent_with_task_flow(tmp_path, "scout", RETIRED_TASK_FLOW)
    before = agent.read_bytes()
    agent.chmod(0o444)
    try:
        out = _start_receipt(cfg)
        err = " ".join(capsys.readouterr().err.split())
        assert err.count("Could not finish updating the config") == 1 and str(agent) in err
        assert err.endswith(f"{agent} will not load until you delete its retired task_flow key, or make it "
                            "writable and run 'localharness config migrate'; continuing with the current config.")
        assert "to finish" not in err
        assert TASK_FLOW_DROPPED not in out and TASK_FLOW_DROPPED not in err
        assert agent.read_bytes() == before and list((tmp_path / "agents").glob("scout.yaml.bak-*")) == []
        assert [s.path for s in load_plan(cfg)[1].sidecars] == [agent]
        with pytest.raises(ConfigValidationError) as refused:
            ConfigLoader(config_dir=tmp_path, local_config_dir=None).load_agent("scout")
        assert all(f"task_flow.{key} (line" in str(refused.value) for key in RETIRED_TASK_FLOW_KEYS)
        assert str(refused.value).count(RETIRED_KEY_HINT) == len(RETIRED_TASK_FLOW_KEYS)
    finally:
        agent.chmod(0o644)


def test_task_flow_several_files_that_cannot_be_written_are_each_named_in_one_warning(tmp_path, capsys):
    import os

    import pytest

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root writes a read-only file")
    cfg = _current_config(tmp_path)
    agents = [_agent_with_task_flow(tmp_path, name, RETIRED_TASK_FLOW) for name in ("scout", "writer")]
    for agent in agents:
        agent.chmod(0o444)
    try:
        _start_receipt(cfg)
        err = " ".join(capsys.readouterr().err.split())
        assert err.count("Could not finish updating the config") == 1 and "to finish" not in err
        for agent in agents:
            assert (f"{agent} will not load until you delete its retired task_flow key, or make it writable "
                    "and run 'localharness config migrate'") in err
        assert err.count("will not load") == 2 and err.endswith("; continuing with the current config.")
    finally:
        for agent in agents:
            agent.chmod(0o644)


def test_task_flow_overrides_that_cannot_be_written_names_the_agents_it_applies_to(tmp_path, capsys):
    import os

    import pytest

    from localharness.config.loader import ConfigLoader, ConfigValidationError

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root writes a read-only file")
    cfg = _current_config(tmp_path)
    _agent_with_task_flow(tmp_path, "scout", {"reply_opening": False})
    overrides = _overrides_with_task_flow(tmp_path, RETIRED_TASK_FLOW)
    overrides.chmod(0o444)
    try:
        _start_receipt(cfg)
        err = " ".join(capsys.readouterr().err.split())
        assert err.count("Could not finish updating the config") == 1 and "to finish" not in err
        assert err.endswith(f"the agents {overrides} applies to will not load until you delete its retired "
                            "task_flow key, or make it writable and run 'localharness config migrate'; "
                            "continuing with the current config.")
        with pytest.raises(ConfigValidationError):
            ConfigLoader(config_dir=tmp_path, local_config_dir=None).load_agent("scout")
    finally:
        overrides.chmod(0o644)


def test_task_flow_a_file_that_cannot_be_written_and_loads_anyway_keeps_the_shared_sentence(tmp_path, capsys):
    import os

    import pytest

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root writes a read-only file")
    cfg = _current_config(tmp_path)
    agent = _agent_with_task_flow(tmp_path, "scout", {"revisions": {"reply": 2, "plan": 3}})
    agent.chmod(0o444)
    try:
        _start_receipt(cfg)
        err = " ".join(capsys.readouterr().err.split())
        assert str(agent) in err and err.endswith("Run 'localharness config migrate' to finish; "
                                                  "continuing with the current config.")
    finally:
        agent.chmod(0o644)


def test_task_flow_in_a_project_agent_file_is_not_rewritten_and_is_ignored_with_a_note(tmp_path):
    from localharness.config.loader import ConfigLoader

    cfg = _current_config(tmp_path)
    _write_agent_file(tmp_path, "scout", allow_patterns=_ABSENT)
    ws = tmp_path / "proj" / ".localharness"
    project = ws / "agents" / "scout.yaml"
    project.parent.mkdir(parents=True)
    project.write_text(yaml.safe_dump({"name": "scout", "role": "scout agent.",
                                       "task_flow": {"executor": {"actions": 30, "minutes": 20}}}, sort_keys=False),
                       encoding="utf-8")
    before = project.read_bytes()

    _start_receipt(cfg)
    assert project.read_bytes() == before and list(ws.glob("**/*.bak-*")) == []
    loader = ConfigLoader(config_dir=tmp_path, local_config_dir=ws)
    loader.load_agent("scout")
    notes = [n for n in loader.agent_warnings if "task_flow" in n]
    assert len(notes) == 1 and notes[0].endswith("only the global config may set it")


def test_task_flow_and_self_check_in_one_file_are_each_said_once(tmp_path):
    from localharness.config.migrate import SELF_CHECK_DROPPED, TASK_FLOW_DROPPED

    cfg = _current_config(tmp_path)
    agent = tmp_path / "agents" / "scout.yaml"
    agent.parent.mkdir(parents=True)
    agent.write_text(yaml.safe_dump({"name": "scout", "role": "scout agent.", "self_check": {"enabled": True},
                                     "task_flow": {"executor": {"actions": 30, "minutes": 20}}}, sort_keys=False),
                     encoding="utf-8")

    out = _start_receipt(cfg)
    assert out.count(SELF_CHECK_DROPPED) == 1 and out.count(TASK_FLOW_DROPPED) == 1
    assert len(list((tmp_path / "agents").glob("scout.yaml.bak-*"))) == 1


def test_task_flow_retired_entry_is_dropped_even_while_the_init_nulls_step_is_held_back(tmp_path):
    import os

    from localharness.config import migrate

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root writes a read-only file")
    cfg = _write_config(tmp_path, PermissionConfig().deny_patterns)
    agent = _agent_with_task_flow(tmp_path, "scout", {"executor": {"actions": 30, "minutes": 20}, "reply_opening": False})
    data = yaml.safe_load(agent.read_text())
    data["permissions"]["budget"] = {"max_actions": 100}
    agent.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    cfg.chmod(0o444)
    try:
        original, p = migrate.load_plan(cfg)
        assert p is not None and p.init_nulls_due
        try:
            migrate.apply(cfg, original, p)
        except migrate.PartialMigrationError as exc:
            assert exc.nulls_held
    finally:
        cfg.chmod(0o644)
    on_disk = yaml.safe_load(agent.read_text())
    assert on_disk["task_flow"] == {"reply_opening": False}
    assert on_disk["permissions"]["budget"]["max_actions"] == 100, "init's value waits for the stamp"


def test_task_flow_dry_run_lists_the_drop_once_and_writes_nothing(tmp_path):
    from localharness.config.migrate import TASK_FLOW_DROPPED

    _current_config(tmp_path)
    agent = _agent_with_task_flow(tmp_path, "scout", RETIRED_TASK_FLOW)
    overrides = _overrides_with_task_flow(tmp_path, {"revisions": {"plan": 1}})
    before = (agent.read_bytes(), overrides.read_bytes())

    result = _run(tmp_path, "--dry-run")
    assert result.exit_code == 0, result.output
    assert " ".join(_plain(result.output).split()).count(TASK_FLOW_DROPPED) == 1
    assert (agent.read_bytes(), overrides.read_bytes()) == before and list(tmp_path.glob("**/*.bak-*")) == []

    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    done = " ".join(_plain(result.output).split("✓")[-1].split())
    assert done.startswith("Added") and done.count(TASK_FLOW_DROPPED) == 1


AGENT_BY_HAND = """\
# reviewer for the parser package
name: scout
role: |
  You read the parser's diff — line by line.
  You name each naïve shortcut you find.
  You reply with a list.
purpose: '0123'
act_guard: true
temperature: 0.3
skills: [lint, tests]
permissions:
  mode: guarded
  deny_patterns:
  - write(*/build/*)
task_flow:
  executor: {actions: 30, minutes: 20}
  reply_opening: false
"""


def _key_order(value):
    if isinstance(value, dict):
        return [(k, _key_order(v)) for k, v in value.items()]
    return [_key_order(v) for v in value] if isinstance(value, list) else None


def test_a_rewrite_keeps_a_hand_written_role_as_a_block_with_its_characters_as_written(tmp_path):
    cfg = _current_config(tmp_path)
    agent = tmp_path / "agents" / "scout.yaml"
    agent.parent.mkdir(parents=True)
    agent.write_text(AGENT_BY_HAND, encoding="utf-8")
    expected = {**yaml.safe_load(AGENT_BY_HAND), "task_flow": {"reply_opening": False}}

    _start_receipt(cfg)
    text = agent.read_text(encoding="utf-8")
    assert "role: |\n  You read the parser's diff — line by line.\n  You name each naïve shortcut you find.\n" \
           "  You reply with a list.\n" in text
    assert "executor" not in text
    after = yaml.safe_load(text)
    assert after == expected and _key_order(after) == _key_order(expected)
    backups = list(agent.parent.glob("scout.yaml.bak-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == AGENT_BY_HAND.encode()


@pytest.mark.parametrize("odd, falls_back", [
    ("one \ntwo\n", False), ("one\r\ntwo\n", False), ("\tone\ntwo\n", False), ("one\x07\ntwo\n", False),
    ("one\x85two\nthree\n", True), ("one\ntwo\x85", True), ("one\x85two", True)])
def test_a_rewrite_writes_the_escaped_form_when_the_block_form_would_not_load_back_equal(tmp_path, odd, falls_back):
    from localharness.config.migrate import _write_with_backup

    path = tmp_path / "scout.yaml"
    data = {"name": "scout", "role": "one — two\nthree\n", "skills": [odd]}
    _write_with_backup(path, b"name: scout\n", data)
    text = path.read_text(encoding="utf-8")
    assert yaml.safe_load(text) == data
    assert (text == yaml.safe_dump(data, default_flow_style=False, sort_keys=False)) is falls_back
    assert ("role: |\n  one — two\n  three\n" in text) is not falls_back


def test_a_rewrite_of_a_file_that_holds_itself_writes_the_escaped_form_and_drops_the_retired_entry(tmp_path):
    cfg = _current_config(tmp_path)
    agent = tmp_path / "agents" / "scout.yaml"
    agent.parent.mkdir(parents=True)
    agent.write_text("name: scout\nrole: one\nloop: &r [*r]\ntask_flow:\n  executor: {actions: 30, minutes: 20}\n",
                     encoding="utf-8")

    _start_receipt(cfg)
    text = agent.read_text(encoding="utf-8")
    assert "executor" not in text and "&id001" in text
    assert len(list(agent.parent.glob("scout.yaml.bak-*"))) == 1
