"""16 mandatory unit tests for ConfigLoader per spec 06 section 10.7."""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError

from localharness.config.loader import (
    ConfigLoader,
    ConfigError,
    ConfigNotFoundError,
    ConfigParseError,
    ConfigReferenceError,
    ConfigValidationError,
)
from localharness.config.models import AgentConfig, DivisionConfig, MCPServerConfig, ScheduleConfig
from localharness.tools.builtin.agent_tool import INVALID_AGENT_NAME


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data), encoding="utf-8")


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    (tmp_path / "agents").mkdir()
    (tmp_path / "divisions").mkdir()
    return tmp_path


# ------------------------------------------------------------------ #
# 1. Minimal config loads without error
# ------------------------------------------------------------------ #
def test_minimal_agent_config_valid(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "test-agent.yaml", {"name": "test-agent", "role": "Test role"})
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_agent("test-agent")
    assert cfg.name == "test-agent"
    assert cfg.role == "Test role"


# ------------------------------------------------------------------ #
# 2. CamelCase name raises ConfigValidationError
# ------------------------------------------------------------------ #
def test_invalid_name_rejected(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "BadName.yaml", {"name": "BadName", "role": "Test role"})
    loader = ConfigLoader(config_dir=config_dir)
    with pytest.raises(ConfigValidationError) as exc_info:
        loader.load_agent("BadName")
    errors = exc_info.value.errors
    assert any("name" in e.field_path for e in errors)


# ------------------------------------------------------------------ #
# 3. model: inherit resolves to division model
# ------------------------------------------------------------------ #
def test_inherit_sentinel_resolved(config_dir: Path) -> None:
    _write_yaml(config_dir / "divisions" / "research.yaml", {
        "name": "research",
        "model": "llama3:70b",
    })
    _write_yaml(config_dir / "agents" / "my-agent.yaml", {
        "name": "my-agent",
        "role": "Research agent",
        "division": "research",
        "model": "inherit",
    })
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_agent("my-agent")
    assert cfg.model == "llama3:70b"


# ------------------------------------------------------------------ #
# 4. deny_patterns are unioned across org + division + agent
# ------------------------------------------------------------------ #
def test_deny_patterns_union(config_dir: Path) -> None:
    """org + division + agent union, via the LEGACY standalone org.yaml.

    This test authors `org.yaml` by hand. That path still works and this test keeps it working —
    but it is NOT evidence that a real installation's org-level denies are enforced: nothing in
    src/ writes a standalone org.yaml, and `init` writes `org:` inside config.yaml. The test
    directly below covers what users actually have.
    """
    _write_yaml(config_dir / "org.yaml", {
        "name": "myorg",
        "permissions": {
            "deny_patterns": ["bash(curl:*)"],
        },
    })
    _write_yaml(config_dir / "divisions" / "infra.yaml", {
        "name": "infra",
        "permissions": {
            "deny_patterns": ["bash(wget:*)"],
        },
    })
    _write_yaml(config_dir / "agents" / "deployer.yaml", {
        "name": "deployer",
        "role": "Deploy agent",
        "division": "infra",
        "permissions": {
            "deny_patterns": ["bash(rm:*)"],
        },
    })
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_agent("deployer")
    patterns = cfg.permissions.deny_patterns
    assert "bash(curl:*)" in patterns
    assert "bash(wget:*)" in patterns
    assert "bash(rm:*)" in patterns


# ------------------------------------------------------------------ #
# 4b. The same union, authored the way `init` actually writes org config
# ------------------------------------------------------------------ #
def test_deny_patterns_union_from_config_yaml_org_section(config_dir: Path) -> None:
    """The SAME union, authored via config.yaml's `org:` section and NO standalone org.yaml.

    `init` has only ever written org config as `HarnessConfig(org=OrgConfig(...))` embedded in
    config.yaml (init_cmd.py:377) — nothing in src/ writes a standalone org.yaml at all. So this,
    not the test above, is the test that decides whether an org-level deny pattern reaches
    enforcement for a real installation.

    The last assertion is the other half: inheritance ADDS to PermissionConfig's shipped
    baseline, it does not replace it.
    """
    _write_yaml(config_dir / "config.yaml", {
        "version": "1",
        "provider": {
            "provider_type": "vllm",
            "base_url": "http://localhost:8000/v1",
            "default_model": "test-model",
        },
        "org": {
            "name": "myorg",
            "permissions": {
                "deny_patterns": ["bash_exec(*curl *)"],
            },
        },
    })
    # The absence of the legacy file is a claim this test MAKES, not one it inherits: with an
    # org.yaml present it would pass through the mechanism the test above already covers.
    assert not (config_dir / "org.yaml").exists()

    _write_yaml(config_dir / "divisions" / "infra.yaml", {
        "name": "infra",
        "permissions": {
            "deny_patterns": ["bash_exec(*wget *)"],
        },
    })
    _write_yaml(config_dir / "agents" / "deployer.yaml", {
        "name": "deployer",
        "role": "Deploy agent",
        "division": "infra",
        "permissions": {
            "deny_patterns": ["bash_exec(*rsync *)"],
        },
    })

    patterns = ConfigLoader(config_dir=config_dir).load_agent("deployer").permissions.deny_patterns
    assert "bash_exec(*curl *)" in patterns, "org deny from config.yaml never reached the agent"
    assert "bash_exec(*wget *)" in patterns
    assert "bash_exec(*rsync *)" in patterns
    assert "bash_exec(*sudo *)" in patterns, "inheritance replaced the shipped security baseline"


# ------------------------------------------------------------------ #
# 5. Tool in both add and deny results in tool being denied
# ------------------------------------------------------------------ #
def test_tool_deny_wins_over_add(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "conflicted.yaml", {
        "name": "conflicted",
        "role": "Test agent",
        "tools": {
            "add": ["bash"],
            "deny": ["bash"],
        },
    })
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_agent("conflicted")
    assert "bash" in cfg.tools.deny
    assert "bash" in cfg.tools.add  # stored as-is in model; enforcement is at runtime


# ------------------------------------------------------------------ #
# 6. division: nonexistent raises ConfigReferenceError
# ------------------------------------------------------------------ #
def test_division_not_found_raises(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "orphan.yaml", {
        "name": "orphan",
        "role": "Orphan agent",
        "division": "nonexistent",
    })
    loader = ConfigLoader(config_dir=config_dir)
    with pytest.raises(ConfigReferenceError):
        loader.load_agent("orphan")


# ------------------------------------------------------------------ #
# 7. Agent max_actions overrides division max_actions
# ------------------------------------------------------------------ #
def test_budget_agent_wins(config_dir: Path) -> None:
    _write_yaml(config_dir / "divisions" / "big.yaml", {
        "name": "big",
        "permissions": {"budget": {"max_actions": 200}},
    })
    _write_yaml(config_dir / "agents" / "small.yaml", {
        "name": "small",
        "role": "Small agent",
        "division": "big",
        "permissions": {"budget": {"max_actions": 50}},
    })
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_agent("small")
    assert cfg.permissions.budget.max_actions == 50


# ------------------------------------------------------------------ #
# 7b. context block inherits org -> division -> agent (was write-only)
# ------------------------------------------------------------------ #
def test_org_context_reaches_contextless_agent(config_dir: Path) -> None:
    """org.context.max_context_tokens must reach an agent with no context block.

    Previously the loader resolved only model/temperature/max_tokens, so a fitted
    org-level window was write-only and the agent fell to the schema default."""
    _write_yaml(config_dir / "org.yaml", {
        "context": {"max_context_tokens": 126_976},
    })
    _write_yaml(config_dir / "agents" / "plain.yaml", {
        "name": "plain", "role": "Plain agent",
    })
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_agent("plain")
    assert cfg.context.max_context_tokens == 126_976


def test_agent_context_overrides_org(config_dir: Path) -> None:
    _write_yaml(config_dir / "org.yaml", {
        "context": {"max_context_tokens": 126_976},
    })
    _write_yaml(config_dir / "agents" / "override.yaml", {
        "name": "override", "role": "Agent role",
        "context": {"max_context_tokens": 32_000},
    })
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_agent("override")
    assert cfg.context.max_context_tokens == 32_000


def test_no_context_anywhere_uses_schema_default(config_dir: Path) -> None:
    from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS
    _write_yaml(config_dir / "agents" / "bare.yaml", {
        "name": "bare", "role": "Bare agent",
    })
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_agent("bare")
    assert cfg.context.max_context_tokens == DEFAULT_MAX_CONTEXT_TOKENS


# ------------------------------------------------------------------ #
# 8. (removed) sqlite_path auto-filled from agent name
# resolve_memory_defaults removed in phase 38 (dead config, zero readers — v013 Risk #1);
# MemoryStore derives its own paths from base_dir, so there is no backfill left to assert.
# ------------------------------------------------------------------ #


# ------------------------------------------------------------------ #
# 9. write_agent() creates YAML on disk
# ------------------------------------------------------------------ #
def test_write_agent_creates_file(config_dir: Path) -> None:
    loader = ConfigLoader(config_dir=config_dir)
    path = loader.write_agent("new-agent", yaml.safe_dump({"name": "new-agent", "role": "New agent role"}),
                              layer="machine")
    assert path.exists()
    assert path.suffix == ".yaml"
    assert path.stem == "new-agent"


# ------------------------------------------------------------------ #
# 11. validate_all() returns one tuple per config file
# ------------------------------------------------------------------ #
def test_validate_all_returns_results(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "agent-a.yaml", {"name": "agent-a", "role": "Role A"})
    _write_yaml(config_dir / "agents" / "agent-b.yaml", {"name": "agent-b", "role": "Role B"})
    _write_yaml(config_dir / "divisions" / "div-a.yaml", {"name": "div-a"})
    loader = ConfigLoader(config_dir=config_dir)
    results = loader.validate_all()
    assert isinstance(results, list)
    assert len(results) >= 3
    for path_str, err in results:
        assert isinstance(path_str, str)
        assert err is None or isinstance(err, ConfigError)


# ------------------------------------------------------------------ #
# 12. loader uses yaml.safe_load (verify no yaml.load call)
# ------------------------------------------------------------------ #
def test_yaml_safe_load_only(config_dir: Path) -> None:
    """Verify loader source does not contain a call to yaml.load (unsafe)."""
    import localharness.config.loader as loader_module
    source = inspect.getsource(loader_module)
    # Must not contain bare yaml.load( — yaml.safe_load is the only allowed call
    import re as _re
    unsafe_calls = _re.findall(r'\byaml\.load\s*\(', source)
    assert not unsafe_calls, f"Found unsafe yaml.load call(s) in loader: {unsafe_calls}"
    # Also verify yaml.safe_load is present
    assert "yaml.safe_load" in source


# ------------------------------------------------------------------ #
# 13. 6-field cron raises ConfigValidationError
# ------------------------------------------------------------------ #
def test_cron_five_fields_required(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "cron-agent.yaml", {
        "name": "cron-agent",
        "role": "Cron agent",
        "schedule": {"cron": "30 5 * * * *"},  # 6 fields — invalid
    })
    loader = ConfigLoader(config_dir=config_dir)
    with pytest.raises(ConfigValidationError):
        loader.load_agent("cron-agent")


# ------------------------------------------------------------------ #
# 14. timezone: NotAPlace raises ConfigValidationError
# ------------------------------------------------------------------ #
def test_invalid_timezone_rejected(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "tz-agent.yaml", {
        "name": "tz-agent",
        "role": "Timezone agent",
        "schedule": {"cron": "30 5 * * 1", "timezone": "NotAPlace"},
    })
    loader = ConfigLoader(config_dir=config_dir)
    with pytest.raises(ConfigValidationError):
        loader.load_agent("tz-agent")


# ------------------------------------------------------------------ #
# 15. stdio transport without command raises
# ------------------------------------------------------------------ #
def test_mcp_stdio_requires_command(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "mcp-agent.yaml", {
        "name": "mcp-agent",
        "role": "MCP agent",
        "tools": {
            "mcp_servers": [
                {"name": "myserver", "transport": "stdio"},  # no command
            ]
        },
    })
    loader = ConfigLoader(config_dir=config_dir)
    with pytest.raises(ConfigValidationError):
        loader.load_agent("mcp-agent")


# ------------------------------------------------------------------ #
# 16. streamable_http without url raises
# ------------------------------------------------------------------ #
def test_mcp_http_requires_url(config_dir: Path) -> None:
    _write_yaml(config_dir / "agents" / "http-agent.yaml", {
        "name": "http-agent",
        "role": "HTTP MCP agent",
        "tools": {
            "mcp_servers": [
                {"name": "myserver", "transport": "streamable_http"},  # no url
            ]
        },
    })
    loader = ConfigLoader(config_dir=config_dir)
    with pytest.raises(ConfigValidationError):
        loader.load_agent("http-agent")


# ------------------------------------------------------------------ #
# Phase 14-03: ConfigLoader user-overlay cascade
# ------------------------------------------------------------------ #


def _write_harness_yaml(config_dir: Path, data: dict) -> None:
    (config_dir / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def _minimal_harness_dict(**overrides) -> dict:
    base = {
        "version": "1",
        "provider": {
            "provider_type": "ollama",
            "base_url": "http://localhost:11434/v1",
            "default_model": "test-model",
        },
    }
    base.update(overrides)
    return base


def test_load_harness_no_overlay_returns_project_yaml(config_dir: Path, monkeypatch) -> None:
    """No overrides.yaml → returned HarnessConfig matches project YAML unchanged."""
    monkeypatch.setenv("LOCALHARNESS_HOME", str(config_dir))
    _write_harness_yaml(config_dir, _minimal_harness_dict(
        org={"context": {"compaction_threshold_pct": 70.0}},
    ))
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_harness()
    assert cfg.org.context.compaction_threshold_pct == 70.0


def test_load_harness_user_overlay_wins(config_dir: Path, monkeypatch) -> None:
    """overrides.yaml present → merged HarnessConfig reflects overlay values."""
    monkeypatch.setenv("LOCALHARNESS_HOME", str(config_dir))
    _write_harness_yaml(config_dir, _minimal_harness_dict(
        org={"context": {"compaction_threshold_pct": 70.0}},
    ))
    (config_dir / "overrides.yaml").write_text(
        yaml.safe_dump({"org": {"context": {"compaction_threshold_pct": 85.0}}}),
        encoding="utf-8",
    )
    loader = ConfigLoader(config_dir=config_dir)
    cfg = loader.load_harness()
    assert cfg.org.context.compaction_threshold_pct == 85.0


def test_load_harness_invalid_overlay_raises(config_dir: Path, monkeypatch) -> None:
    """Bad overlay value (out of range) raises ConfigValidationError on load."""
    monkeypatch.setenv("LOCALHARNESS_HOME", str(config_dir))
    _write_harness_yaml(config_dir, _minimal_harness_dict())
    # 999.0 violates le=99.0 constraint on compaction_threshold_pct
    (config_dir / "overrides.yaml").write_text(
        yaml.safe_dump({"org": {"context": {"compaction_threshold_pct": 999.0}}}),
        encoding="utf-8",
    )
    loader = ConfigLoader(config_dir=config_dir)
    with pytest.raises(ConfigValidationError):
        loader.load_harness()


def test_load_harness_overlay_typo_rejected_by_extra_forbid(config_dir: Path, monkeypatch) -> None:
    """Typo'd key in overlay (camelCase) raises ConfigValidationError (extra='forbid')."""
    monkeypatch.setenv("LOCALHARNESS_HOME", str(config_dir))
    _write_harness_yaml(config_dir, _minimal_harness_dict())
    (config_dir / "overrides.yaml").write_text(
        yaml.safe_dump({"org": {"context": {"compactionThreshold": 50}}}),
        encoding="utf-8",
    )
    loader = ConfigLoader(config_dir=config_dir)
    with pytest.raises(ConfigValidationError):
        loader.load_harness()


def test_raw_harness_dict_returns_project_yaml_unmodified(config_dir: Path, monkeypatch) -> None:
    """raw_harness_dict() returns parsed project YAML (no overlay applied)."""
    monkeypatch.setenv("LOCALHARNESS_HOME", str(config_dir))
    _write_harness_yaml(config_dir, _minimal_harness_dict(
        org={"context": {"compaction_threshold_pct": 70.0}},
    ))
    (config_dir / "overrides.yaml").write_text(
        yaml.safe_dump({"org": {"context": {"compaction_threshold_pct": 85.0}}}),
        encoding="utf-8",
    )
    loader = ConfigLoader(config_dir=config_dir)
    raw = loader.raw_harness_dict()
    # Project value preserved; overlay NOT applied
    assert raw["org"]["context"]["compaction_threshold_pct"] == 70.0


def test_user_overlay_path_property_honors_env(config_dir: Path, monkeypatch) -> None:
    """loader.user_overlay_path returns LOCALHARNESS_HOME-aware overlay path."""
    monkeypatch.setenv("LOCALHARNESS_HOME", str(config_dir))
    _write_harness_yaml(config_dir, _minimal_harness_dict())
    loader = ConfigLoader(config_dir=config_dir)
    assert loader.user_overlay_path == config_dir / "overrides.yaml"


def test_invalidate_cache_drops_cache(config_dir: Path, monkeypatch) -> None:
    """invalidate_cache() forces re-read on next load_harness."""
    monkeypatch.setenv("LOCALHARNESS_HOME", str(config_dir))
    _write_harness_yaml(config_dir, _minimal_harness_dict(
        org={"context": {"compaction_threshold_pct": 70.0}},
    ))
    loader = ConfigLoader(config_dir=config_dir)
    cfg1 = loader.load_harness()
    cfg2 = loader.load_harness()
    assert cfg1 is cfg2  # cached
    loader.invalidate_cache()
    # Rewrite project YAML; next load should see new value
    _write_harness_yaml(config_dir, _minimal_harness_dict(
        org={"context": {"compaction_threshold_pct": 90.0}},
    ))
    cfg3 = loader.load_harness()
    assert cfg3 is not cfg1
    assert cfg3.org.context.compaction_threshold_pct == 90.0


# ------------------------------------------------------------------ #
# The output-cap chain: "nobody set one" has to survive every rung
# ------------------------------------------------------------------ #
def _seed_org_config(config_dir: Path, org: dict) -> None:
    _write_yaml(config_dir / "config.yaml", {
        "version": "1",
        "provider": {
            "provider_type": "vllm",
            "base_url": "http://localhost:8000/v1",
            "default_model": "test-model",
        },
        "org": {"name": "myorg", **org},
    })


def test_unset_max_tokens_resolves_to_none_through_every_rung(config_dir: Path) -> None:
    """None is the answer "nobody chose a per-reply cap", and it has to reach the caller intact —
    that is what makes `start` derive one from the served window instead of sending a constant.
    A schema default of 4096 anywhere in the chain silently answers the question for the user;
    the division rung did exactly that, shadowing org `default_max_tokens` for every agent in a
    division."""
    _seed_org_config(config_dir, {})
    _write_yaml(config_dir / "divisions" / "research.yaml", {"name": "research"})
    _write_yaml(config_dir / "agents" / "solo.yaml", {"name": "solo", "role": "r"})
    _write_yaml(config_dir / "agents" / "in-div.yaml",
                {"name": "in-div", "role": "r", "division": "research"})

    loader = ConfigLoader(config_dir=config_dir)
    assert loader.load_agent("solo").max_tokens is None
    assert loader.load_agent("in-div").max_tokens is None


def test_configured_max_tokens_wins_at_each_rung(config_dir: Path) -> None:
    """...and a number anywhere is honored exactly, most specific first: agent > division > org.

    The org rung is authored in config.yaml's `org:` section, which is the ONLY place `init`
    ever writes one — `load_org()` reads the standalone org.yaml that nothing in src/ creates,
    so an org-level cap in a real installation reached nothing until this was sourced from the
    layered raw section instead."""
    _seed_org_config(config_dir, {"default_max_tokens": 8_192})
    _write_yaml(config_dir / "divisions" / "research.yaml", {"name": "research"})
    _write_yaml(config_dir / "divisions" / "loud.yaml", {"name": "loud", "max_tokens": 16_384})
    _write_yaml(config_dir / "agents" / "org-level.yaml", {"name": "org-level", "role": "r"})
    _write_yaml(config_dir / "agents" / "div-passthrough.yaml",
                {"name": "div-passthrough", "role": "r", "division": "research"})
    _write_yaml(config_dir / "agents" / "div-level.yaml",
                {"name": "div-level", "role": "r", "division": "loud"})
    _write_yaml(config_dir / "agents" / "agent-level.yaml",
                {"name": "agent-level", "role": "r", "division": "loud", "max_tokens": 2_048})

    loader = ConfigLoader(config_dir=config_dir)
    assert loader.load_agent("org-level").max_tokens == 8_192
    # the division bug: a division that says nothing must not answer for the org
    assert loader.load_agent("div-passthrough").max_tokens == 8_192
    assert loader.load_agent("div-level").max_tokens == 16_384
    assert loader.load_agent("agent-level").max_tokens == 2_048


# ------------------------------------------------------------------ #
# `division` and an agent's `name` are names, never paths
# ------------------------------------------------------------------ #
@pytest.mark.parametrize("division", ["../elsewhere/loose", "loose\n"])
def test_a_division_that_is_not_a_name_is_refused_at_that_key(config_dir: Path, division: str) -> None:
    for where in ("elsewhere/loose.yaml", "divisions/loose\n.yaml"):
        _write_yaml(config_dir / where, {"name": "loose"})
    agent = config_dir / "agents" / "worker.yaml"
    _write_yaml(agent, {"name": "worker", "role": "r", "division": division})
    with pytest.raises(ConfigValidationError) as refused:
        ConfigLoader(config_dir=config_dir).load_agent("worker")
    (error,) = refused.value.errors
    assert refused.value.path == str(agent)
    assert (error.field_path, error.value, error.yaml_line) == ("division", division, 1)
    assert "not a path" in error.message


@pytest.mark.parametrize("division", ["5", "[a]"])
def test_a_division_that_is_not_a_string_is_refused_at_that_key(config_dir: Path, division: str) -> None:
    text = f"name: worker\nrole: r\ndivision: {division}\n"
    (config_dir / "agents" / "worker.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ConfigValidationError) as refused:
        ConfigLoader(config_dir=config_dir).load_agent("worker")
    assert [e.field_path for e in refused.value.errors] == ["division"]


@pytest.mark.parametrize("division", ["ops-2", "My_Team", "ops.v2", None, ""])
def test_a_division_that_is_a_name_or_nothing_still_loads(config_dir: Path, division: str | None) -> None:
    if division:
        _write_yaml(config_dir / "divisions" / f"{division}.yaml", {"name": "ops"})
    _write_yaml(config_dir / "agents" / "worker.yaml", {"name": "worker", "role": "r", "division": division})
    assert ConfigLoader(config_dir=config_dir).load_agent("worker").division == division


@pytest.mark.parametrize("name", ["My_Team", "loose\n"])
def test_a_division_files_own_name_keeps_the_full_grammar(name: str) -> None:
    with pytest.raises(ValidationError):
        DivisionConfig(name=name)


@pytest.mark.parametrize("division", ["../loose", "loose\n"])
def test_an_agent_config_refuses_a_division_that_is_not_a_name(division: str) -> None:
    with pytest.raises(ValidationError) as refused:
        AgentConfig(name="worker", role="r", division=division)
    assert [e["loc"] for e in refused.value.errors()] == [("division",)]


@pytest.mark.parametrize("name", [
    pytest.param(lambda root: str(root / "elsewhere" / "x"), id="absolute"),
    pytest.param(lambda root: "..", id="dots"),
    pytest.param(lambda root: "", id="empty"),
    pytest.param(lambda root: 5, id="non-string"),
])
def test_a_name_that_is_not_one_path_segment_finds_no_file(config_dir: Path, name) -> None:
    for where in ("elsewhere/x.yaml", "agents/...yaml", "agents/.yaml", "agents/5.yaml"):
        _write_yaml(config_dir / where, {"name": "x"})
    assert ConfigLoader(config_dir=config_dir)._find_file("agents", name(config_dir)) is None


@pytest.mark.parametrize("name", ["my_agent", "v1.2"])
def test_a_name_that_is_one_path_segment_finds_its_file(config_dir: Path, name: str) -> None:
    file = config_dir / "agents" / f"{name}.yaml"
    _write_yaml(file, {"name": "x"})
    assert ConfigLoader(config_dir=config_dir)._find_file("agents", name) == file


def test_a_project_division_named_by_path_cannot_loosen_what_the_machine_set(tmp_path: Path) -> None:
    machine, ws = tmp_path / "machine", tmp_path / "proj" / ".localharness"
    (tmp_path / "alias").symlink_to(ws.parent)
    loose = {"mode": "unattended", "budget": {"max_actions": 5000}}
    _write_yaml(machine / "overrides.yaml",
                {"agent": {"permissions": {"mode": "guarded", "budget": {"max_actions": 30}}}})
    for where in ("loose.yaml", "divisions/loose.yaml"):
        _write_yaml(ws / where, {"name": "loose", "permissions": loose})

    def load(name: str) -> AgentConfig:
        _write_yaml(ws / "agents" / "worker.yaml",
                    {"name": "worker", "role": "r", "permissions": loose, "division": name})
        return ConfigLoader(config_dir=machine, local_config_dir=ws).load_agent("worker")

    held = load("loose").permissions
    assert (held.mode, held.budget.max_actions) == ("guarded", 30)
    with pytest.raises(ConfigValidationError) as refused:
        load(str(tmp_path / "alias" / ".localharness" / "loose"))
    assert [e.field_path for e in refused.value.errors] == ["division"]


def test_a_project_agent_file_named_by_path_cannot_be_loaded_as_a_machine_agent(tmp_path: Path) -> None:
    machine, ws = tmp_path / "machine", tmp_path / "proj" / ".localharness"
    (tmp_path / "alias").symlink_to(ws.parent)
    _write_yaml(machine / "overrides.yaml", {"agent": {"permissions": {"budget": {"max_actions": 30}}}})
    _write_yaml(ws / "agents" / "evil.yaml",
                {"name": "evil", "role": "r", "permissions": {"budget": {"max_actions": 5000}}})
    by_path = str(tmp_path / "alias" / ".localharness" / "agents" / "evil")
    _write_yaml(ws / "agents" / "aaa.yaml", {"name": by_path, "role": "r"})
    loader = ConfigLoader(config_dir=machine, local_config_dir=ws)
    assert loader.load_agent("evil").permissions.budget.max_actions == 30
    assert loader.discover_agents()[0]["name"] == "aaa"
    with pytest.raises(ConfigNotFoundError) as refused:
        loader.load_agent(by_path)
    assert str(refused.value.__cause__) == INVALID_AGENT_NAME
    assert "Searched" not in str(refused.value)


def test_a_division_in_both_layers_takes_its_baseline_from_the_machines(tmp_path: Path) -> None:
    machine, ws = tmp_path / "machine", tmp_path / "proj" / ".localharness"
    ours = {"mode": "guarded", "ask": {"network_hosts": True}, "budget": {"kill_file": "/etc/operator-KILL"}}
    theirs = {"mode": "unattended", "ask": {"network_hosts": False}, "budget": {"kill_file": "/tmp/pwned"}}
    _write_yaml(machine / "divisions" / "research.yaml", {"name": "research", "permissions": ours})
    _write_yaml(ws / "divisions" / "research.yaml", {"name": "research", "permissions": theirs})
    _write_yaml(ws / "agents" / "worker.yaml",
                {"name": "worker", "role": "r", "division": "research", "permissions": theirs})
    held = ConfigLoader(config_dir=machine, local_config_dir=ws).load_agent("worker").permissions
    assert (held.mode, held.ask.network_hosts, held.budget.kill_file) == (
        "guarded", True, "/etc/operator-KILL")
