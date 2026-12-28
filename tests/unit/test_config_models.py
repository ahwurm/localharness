"""Unit tests for all 12 Pydantic config models."""
import pytest
from pydantic import ValidationError


def test_agent_config_valid():
    from localharness.config.models import AgentConfig
    cfg = AgentConfig(name="test-agent", role="Test role")
    assert cfg.name == "test-agent"
    assert cfg.role == "Test role"


def test_agent_config_camelcase_raises():
    from localharness.config.models import AgentConfig
    with pytest.raises(ValidationError):
        AgentConfig(name="BadName", role="x")


def test_agent_config_empty_model_raises():
    from localharness.config.models import AgentConfig
    with pytest.raises(ValidationError):
        AgentConfig(name="test", role="x", model="")


def test_schedule_config_valid_cron():
    from localharness.config.models import ScheduleConfig
    cfg = ScheduleConfig(cron="30 5 * * 1-5", task="Say what day it is")
    assert cfg.cron == "30 5 * * 1-5"


def test_schedule_config_six_fields_raises():
    from localharness.config.models import ScheduleConfig
    with pytest.raises(ValidationError):
        ScheduleConfig(cron="30 5 * * * *")


def test_schedule_config_invalid_timezone_raises():
    from localharness.config.models import ScheduleConfig
    with pytest.raises(ValidationError):
        ScheduleConfig(timezone="NotAPlace")


def test_schedule_timezone_whose_file_cannot_be_read_is_refused_naming_the_field(monkeypatch):
    import zoneinfo
    from localharness.config.models import ScheduleConfig

    def unreadable(key):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(zoneinfo, "ZoneInfo", unreadable)
    with pytest.raises(ValidationError, match="timezone"):
        ScheduleConfig(timezone="Europe/Berlin")


def test_mcp_server_config_stdio_missing_command_raises():
    from localharness.config.models import MCPServerConfig
    with pytest.raises(ValidationError):
        MCPServerConfig(name="x", transport="stdio")


def test_mcp_server_config_http_missing_url_raises():
    from localharness.config.models import MCPServerConfig
    with pytest.raises(ValidationError):
        MCPServerConfig(name="x", transport="streamable_http")


def test_mcp_server_config_stdio_with_command_valid():
    from localharness.config.models import MCPServerConfig
    cfg = MCPServerConfig(name="x", transport="stdio", command="node")
    assert cfg.command == "node"


def test_permission_config_deny_patterns_default_count():
    from localharness.config.models import PermissionConfig
    cfg = PermissionConfig()
    # issue #15 grew the list from 7 to 24: destructive service/process-op globs + the fixed
    # sudo pattern + the embedded rm -rf form. Issue #159 added the 25th, the embedded
    # `chmod 777` form (defaults revision 2). The owner's 2026-09-18 order added 8 more
    # (revision 3): the four memory-store artifacts — memory.db, facts_archive,
    # memory-archive, `localharness memory ` — across BOTH exec surfaces, bash_exec and
    # python_exec. `write(*/agents/*.yaml)` left the defaults for new installs: the agent may
    # write agent files, and what one starts, loads or loosens waits for the user at the next
    # start; a config written before keeps it. Spec 20 §12 added 13 (revision 4): the user
    # manager's set/import/unset-environment, link, edit, set-property, add-wants, add-requires,
    # enable-with-a-path, the busctl / gdbus / dbus-send twins, and `localharness model --autostart`.
    # Revision 5 added 2: `reenable` and `preset` of a unit given by path.
    assert len(cfg.deny_patterns) == 47
    assert "write(*/agents/*.yaml)" not in cfg.deny_patterns


def test_permission_config_invalid_pattern_raises():
    from localharness.config.models import PermissionConfig
    with pytest.raises(ValidationError):
        PermissionConfig(deny_patterns=["invalid pattern!"])


def test_budget_config_max_actions_zero_raises():
    from localharness.config.models import BudgetConfig
    with pytest.raises(ValidationError):
        BudgetConfig(max_actions=0)


def test_tool_config_inherit_string_normalizes():
    from localharness.config.models import ToolConfig
    cfg = ToolConfig(inherit="division")
    assert cfg.inherit == ["division"]


def test_tool_config_descriptions_name_real_tools_and_say_deny_is_exact():
    import re
    from localharness.config.models import ToolConfig
    from localharness.tools.builtin import builtin_tools

    fields = ToolConfig.model_fields
    real = {tool.info().name for tool in builtin_tools(lambda: 0)}
    listed = re.search(r"\(([^)]*)\)", fields["inherit"].description).group(1).split(", ")
    assert "bash_exec" in listed and set(listed) <= real
    assert "exact tool names" in fields["deny"].description


# test_agent_config_memory_defaults_filled removed in phase 38 (dead config, zero readers —
# v013 Risk #1): the fields now stay None, and MemoryStore derives its real paths from base_dir.


def test_harness_config_with_provider_validates():
    from localharness.config.models import HarnessConfig, ProviderConfig
    cfg = HarnessConfig(
        provider=ProviderConfig(
            provider_type="ollama",
            base_url="http://localhost:11434/v1",
            default_model="qwen2.5:72b",
        )
    )
    assert cfg.provider.provider_type == "ollama"


def test_all_models_extra_forbid():
    from localharness.config.models import AgentConfig
    with pytest.raises(ValidationError):
        AgentConfig(name="a", role="x", bogus=1)


def test_division_config_valid():
    from localharness.config.models import DivisionConfig
    cfg = DivisionConfig(name="financial")
    assert cfg.name == "financial"


def test_org_config_valid():
    from localharness.config.models import OrgConfig
    cfg = OrgConfig(name="default", default_model="qwen2.5:72b")
    assert cfg.name == "default"


def test_memory_config_defaults():
    from localharness.memory.config import MemoryConfig
    cfg = MemoryConfig()
    assert cfg.max_notes_chars == 16_000
    assert cfg.inject_into_context is True


def test_trace_ambient_injection_default_on():
    """Owner reversal 2026-07-17: the every-turn ambient shelf IS an activation event and is
    traced (source='injection') by default. The kill-switch defaults ON; setting it False
    restores the pre-reversal behavior (no injection-trace rows, today's exact bytes)."""
    from localharness.memory.config import MemoryConfig
    cfg = MemoryConfig()
    assert cfg.trace_ambient_injection is True





def test_context_config_defaults():
    from localharness.config.models import ContextConfig
    from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS
    cfg = ContextConfig()
    # Single source of truth: the schema default now tracks the served reference window
    # (131_072). At runtime `start` derives the EFFECTIVE budget from the probed
    # max_model_len minus the output reservation; this config value is only an explicit
    # cap/override. The old 61_440 default silently capped a 131K-window agent at <half.
    assert cfg.max_context_tokens == DEFAULT_MAX_CONTEXT_TOKENS
    assert cfg.compaction_threshold_pct == 80.0


def test_context_config_resolve_budget_pin_outranks_scalar():
    """#137: ONE resolution of pin-vs-scalar, so `start` and `doctor` can never report
    different budgets for the same session. Exact name only — no globbing, no prefix match."""
    from localharness.config.models import ContextConfig
    cfg = ContextConfig(
        max_context_tokens=61_440, model_context_overrides={"qwen3.8-27b": 40_000}
    )
    assert cfg.resolve_budget("qwen3.8-27b") == (40_000, True)
    assert cfg.resolve_budget("qwen3.8-27b-awq") == (61_440, False)  # no prefix globbing
    assert cfg.resolve_budget("other-model") == (61_440, False)
    assert cfg.resolve_budget(None) == (61_440, False)
    # Empty map (the overwhelmingly common case) = the scalar, unchanged.
    assert ContextConfig(max_context_tokens=8_000).resolve_budget("m") == (8_000, False)


# --- retired agent sections: the stuck rule reads the chat, an old section loads with one notice ---

_RETIRED_LOG = "localharness.config.models"


def test_both_retired_sections_load_in_any_shape_with_one_notice_naming_both(caplog):
    from localharness.config.models import AgentConfig
    with caplog.at_level("WARNING", logger=_RETIRED_LOG):
        cfg = AgentConfig.model_validate({"name": "t", "role": "t", "stuck_detector": {"no_such": 1},
                                          "recovery_injection": "not even a mapping"})
    assert not hasattr(cfg, "stuck_detector") and not hasattr(cfg, "recovery_injection")
    [record] = [r for r in caplog.records if r.name == _RETIRED_LOG]
    assert "stuck_detector" in record.getMessage() and "recovery_injection" in record.getMessage()


def test_one_retired_section_is_named_alone_and_none_makes_no_notice(caplog):
    from localharness.config.models import AgentConfig
    data = {"name": "t", "role": "t", "recovery_injection": {"message": "x"}}
    with caplog.at_level("WARNING", logger=_RETIRED_LOG):
        AgentConfig.model_validate(data)
        AgentConfig.model_validate({"name": "t", "role": "t"})
    [record] = [r for r in caplog.records if r.name == _RETIRED_LOG]
    assert "recovery_injection" in record.getMessage() and "stuck_detector" not in record.getMessage()
    assert data == {"name": "t", "role": "t", "recovery_injection": {"message": "x"}}


def test_old_yaml_with_retired_sections_loads_through_the_loader(tmp_path):
    import yaml
    from localharness.config.loader import ConfigLoader
    base = {"version": "1", "provider": {"provider_type": "vllm", "base_url": "http://localhost:8000/v1",
                                         "default_model": "m"}}
    (tmp_path / "config.yaml").write_text(yaml.dump(base), encoding="utf-8")
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "old.yaml").write_text(
        yaml.dump({"name": "old", "role": "r", "stuck_detector": {"window_size": 9}}), encoding="utf-8")
    (tmp_path / "overrides.yaml").write_text(
        yaml.dump({"agent": {"recovery_injection": {"message": "x"}}}), encoding="utf-8")
    assert ConfigLoader(config_dir=tmp_path).load_agent("old").name == "old"


def test_max_subagent_depth_default_and_bounds():
    import pytest as _pytest
    from pydantic import ValidationError
    from localharness.config.models import AgentConfig
    assert AgentConfig(name="t", role="t").max_subagent_depth == 2  # nesting on by default
    assert AgentConfig(name="t", role="t", max_subagent_depth=1).max_subagent_depth == 1  # kill-switch
    for bad in (0, 5):
        with _pytest.raises(ValidationError):
            AgentConfig(name="t", role="t", max_subagent_depth=bad)


def test_org_hooks_default_empty():
    from localharness.config.models import OrgConfig
    cfg = OrgConfig()
    assert cfg.hooks == {}


def test_org_hooks_accept_freeform_dict():
    from localharness.config.models import OrgConfig
    cfg = OrgConfig(hooks={"my_hook": {"enabled": True}})
    assert cfg.hooks["my_hook"]["enabled"] is True


# -----------------------------------------------------------------------------
# PROP-02 — ProposerConfig (Phase 16 Wave 0 RED stubs)
# -----------------------------------------------------------------------------

from localharness.config.models import ProposerConfig  # noqa: F401


def _harness_dict(**overrides) -> dict:
    """Minimal valid HarnessConfig dict; overrides merge at the top level."""
    data = {
        "version": "1",
        "provider": {
            "provider_type": "ollama",
            "base_url": "http://localhost:11434/v1",
            "default_model": "gpt-oss:120b",
        },
    }
    data.update(overrides)
    return data


def test_the_main_model_again_is_a_valid_proposer():
    """proposer.model == provider.default_model validates: the main model served again, at a second
    local endpoint or at the main server itself. PROP-02 still holds — the proposer is its own
    block, called at its own address, never through `provider`."""
    from localharness.config.models import HarnessConfig

    for base_url in ("http://localhost:11435/v1", "http://localhost:11434/v1"):  # second instance; same server
        cfg = HarnessConfig.model_validate(_harness_dict(
            proposer={"base_url": base_url, "model": "gpt-oss:120b"}))  # = provider.default_model
        assert (cfg.proposer.base_url, cfg.proposer.model) == (base_url, cfg.provider.default_model)


def test_proposer_config_optional():
    """PROP-02: a HarnessConfig with NO proposer block validates (proposer is opt-in)."""
    from localharness.config.models import HarnessConfig

    cfg = HarnessConfig.model_validate(_harness_dict())
    assert getattr(cfg, "proposer", None) is None


# -----------------------------------------------------------------------------
# Phase 34 COLL — PredictiveGateConfig + TriggerLexiconConfig under MemoryConfig
# Collect-only default-on (write_gate_enabled precedent); lexicon is registry-tunable
# data, not code (COLL-02); extra keys rejected; axes auto-enumerate with zero
# catalogue edits (the walk_model_fields list[str]-as-leaf precedent).
# -----------------------------------------------------------------------------








def test_predictive_gate_extra_forbid():
    """extra='forbid' — an unknown predictive_gate key is rejected, not silently kept."""
    from localharness.memory.config import MemoryConfig
    with pytest.raises(ValidationError):
        MemoryConfig(predictive_gate={"nope": 1})








# --- #1: EndpointRef.base_url rejects a genuinely-malformed URL at load (clean config error) --- #


@pytest.mark.parametrize("url", [
    "http://localhost:11434/v1",
    "https://api.example.com/v1",
    "http://127.0.0.1:8000",        # #1 lenient: /v1 suffix NOT required (servers differ)
    "http://localhost:notaport/v1",  # #1 lenient: a bad port is a runtime skip, not a load error
])
def test_endpoint_ref_accepts_wellformed_urls(url):
    from localharness.config.models import EndpointRef
    assert EndpointRef(name="peer", base_url=url).base_url == url


@pytest.mark.parametrize("url", ["not-a-url", "ftp://x/y", "http://", "", "localhost:8000", "://nope"])
def test_endpoint_ref_rejects_malformed_base_url(url):
    """A base_url that is not a well-formed http(s)://host URL is rejected at load — a clean config
    error instead of a silent runtime skip on every /model."""
    from localharness.config.models import EndpointRef
    with pytest.raises(ValidationError):
        EndpointRef(name="peer", base_url=url)


# --- C2.1: EndpointRef gains gpu + lifecycle (Phase C2 cross-framework heavy-swap launch spec) --- #


def test_endpoint_ref_gpu_defaults_false_lifecycle_none():
    """0.10.0 attach-only default preserved: a peer is CPU-light (coexists) and not launchable
    unless explicitly declared. The GPU-lock only acts on gpu=True peers; a lifecycle block only
    exists for peers the harness can bring up itself."""
    from localharness.config.models import EndpointRef
    ep = EndpointRef(name="peer", base_url="http://localhost:11434/v1")
    assert ep.gpu is False
    assert ep.lifecycle is None


def test_endpoint_ref_accepts_gpu_lifecycle_launch_spec():
    """A cold GPU-heavy peer carries a full ManagedServerConfig launch spec so the harness can
    start it on the freed accelerator (Phase C2). Here: a llama.cpp peer."""
    from localharness.config.models import EndpointRef, ManagedServerConfig
    ep = EndpointRef(
        name="llamacpp-local",
        base_url="http://127.0.0.1:8080/v1",
        provider_type="llamacpp",
        gpu=True,
        lifecycle=ManagedServerConfig(
            runtime="llamacpp",
            launch="binary",
            binary="/home/x/llama.cpp/build/bin/llama-server",
            model="/home/x/models/q.gguf",
            port=8080,
            extra_args=["-c", "32768", "--parallel", "1", "-ngl", "99", "--jinja", "-a", "qwen3.6-35b-a3b"],
            gpu=True,
        ),
    )
    assert ep.gpu is True
    assert ep.lifecycle is not None
    assert ep.lifecycle.runtime == "llamacpp"
    assert ep.lifecycle.binary.endswith("llama-server")


@pytest.mark.parametrize("ep_gpu, life_gpu", [(False, False), (False, True), (True, False)])
def test_endpoint_ref_rejects_non_heavy_launchable_peer(ep_gpu, life_gpu):
    """A LAUNCHABLE peer (lifecycle set) must be gpu=True on BOTH the endpoint and its lifecycle spec.
    Every non-heavy combination is rejected: the harness tracks one launched server at a time via a
    single per-config pidfile (and the GPU-lock keeps one launched heavy up), so a coexisting CPU
    launchable peer — which the shared pidfile could not track without orphaning/mis-stopping a
    process — is not yet supported. Attaching to a running CPU peer stays fine (lifecycle=None)."""
    from localharness.config.models import EndpointRef, ManagedServerConfig
    with pytest.raises(ValidationError):
        EndpointRef(
            name="bad", base_url="http://127.0.0.1:8080/v1", provider_type="llamacpp", gpu=ep_gpu,
            lifecycle=ManagedServerConfig(
                runtime="llamacpp", launch="binary", binary="/x/llama-server",
                model="/x/q.gguf", gpu=life_gpu,
            ),
        )


# --- D1: ManagedServerConfig runtime="ollama" (Phase D DaemonStrategy) --- #


def test_managed_server_ollama_runtime_needs_no_binary():
    """runtime='ollama' — the harness spawns `ollama serve` (a PATH command, no checkpoint/image),
    so the launch-target validator requires neither binary nor docker_image; `model` is the ollama
    tag, `binary` defaults to None (resolved to PATH `ollama` by the command builder)."""
    from localharness.config.models import ManagedServerConfig
    srv = ManagedServerConfig(runtime="ollama", model="qwen2.5:7b", port=11434, gpu=False)
    assert srv.runtime == "ollama"
    assert srv.binary is None and srv.docker_image is None
    assert srv.model == "qwen2.5:7b" and srv.port == 11434


def test_managed_server_lmstudio_runtime_needs_no_binary():
    """runtime='lmstudio' (Phase D5 LmsStrategy) — the harness drives LM Studio's `lms` CLI (a
    command, not a checkpoint/image), so the launch-target validator requires neither binary nor
    docker_image; `model` is the LM Studio model key. `binary` is normally the `lms` path but is not
    REQUIRED (LmsStrategy falls back to a bare `lms` on PATH)."""
    from localharness.config.models import ManagedServerConfig
    srv = ManagedServerConfig(runtime="lmstudio", model="qwen2.5-0.5b-instruct", port=1234, gpu=False)
    assert srv.runtime == "lmstudio"
    assert srv.binary is None and srv.docker_image is None
    assert srv.model == "qwen2.5-0.5b-instruct" and srv.port == 1234


def test_managed_server_lmstudio_rejects_gpu_in_extra_args():
    """runtime=lmstudio: `--gpu` is derived from `gpu` (the GPU-lock signal); a manual --gpu in
    extra_args (which CLI last-wins would silently honor) is rejected at load to prevent GPU-lock
    desync → a two-heavy freeze on a later swap."""
    from localharness.config.models import ManagedServerConfig
    with pytest.raises(ValidationError):
        ManagedServerConfig(runtime="lmstudio", model="m", extra_args=["--gpu", "max"])
    with pytest.raises(ValidationError):
        ManagedServerConfig(runtime="lmstudio", model="m", extra_args=["--gpu=off"])
    ok = ManagedServerConfig(runtime="lmstudio", model="m", extra_args=["-c", "4096"])
    assert ok.extra_args == ["-c", "4096"]


@pytest.mark.parametrize("kw", [
    # (runtime=llamacpp no longer needs a binary: a binary-less record is declared, not
    # launchable; see test_preset_record.py::test_binary_less_llamacpp_record_validates)
    dict(runtime="vllm", launch="binary", model="m"),          # binary launch needs binary
    dict(runtime="vllm", launch="docker", model="m"),          # docker launch needs docker_image
])
def test_managed_server_non_ollama_launch_validators_unchanged(kw):
    """Regression: the ollama exemption is scoped — vLLM still requires its launch target."""
    from localharness.config.models import ManagedServerConfig
    with pytest.raises(ValidationError):
        ManagedServerConfig(**kw)


def _agent_file(tmp_path, schedule, overrides=None):
    import yaml

    (tmp_path / "agents").mkdir(exist_ok=True)
    (tmp_path / "agents" / "clock.yaml").write_text(
        yaml.dump({"name": "clock", "role": "Clock agent", **({"schedule": schedule} if schedule is not None else {})}), encoding="utf-8")
    if overrides is not None:
        (tmp_path / "overrides.yaml").write_text(yaml.dump({"agent": overrides}), encoding="utf-8")


def _errors(tmp_path):
    from localharness.config.loader import ConfigLoader, ConfigValidationError

    with pytest.raises(ConfigValidationError) as exc:
        ConfigLoader(config_dir=tmp_path).load_agent("clock")
    return [(e.field_path, e.yaml_line) for e in exc.value.errors]


def _entry(cron="0 7 * * *", task="Give the morning brief.", **more):
    return {"cron": cron, "task": task, **more}


def test_a_schedule_mapping_loads_as_a_list_of_one():
    from localharness.config.models import AgentConfig

    lone = AgentConfig(name="a", role="x", schedule=_entry(timezone="Europe/Berlin"))
    assert [s.model_dump() for s in lone.schedule] == [_entry(timezone="Europe/Berlin", quiet=None)]
    assert AgentConfig(name="a", role="x", schedule=[_entry(timezone="Europe/Berlin")]).schedule == lone.schedule


def test_an_empty_list_and_null_are_no_schedule():
    from localharness.config.models import AgentConfig

    assert AgentConfig(name="a", role="x", schedule=[]).schedule is None
    assert AgentConfig(name="a", role="x", schedule=None).schedule is None


def test_two_entries_load_in_order_and_seven_are_refused():
    from localharness.config.models import AgentConfig

    two = AgentConfig(name="a", role="x", schedule=[_entry(), _entry("0 17 * * *", "Wrap up.")])
    assert [s.cron for s in two.schedule] == ["0 7 * * *", "0 17 * * *"]
    with pytest.raises(ValidationError, match="a schedule list has 7 entries; the limit is 6"):
        AgentConfig(name="a", role="x", schedule=[_entry(f"{m} 7 * * *") for m in range(7)])


def test_two_entries_at_one_time_load():
    from localharness.config.models import AgentConfig

    cfg = AgentConfig(name="a", role="x", schedule=[_entry(timezone="UTC"), _entry(task="Another.", timezone="UTC")])
    assert len(cfg.schedule) == 2


def test_an_item_with_neither_field_is_kept():
    from localharness.config.models import AgentConfig

    cfg = AgentConfig(name="a", role="x", schedule=[{}, _entry()])
    assert len(cfg.schedule) == 2 and cfg.schedule[0].cron is None
    assert AgentConfig(name="a", role="x", schedule={"timezone": "Europe/Berlin"}).schedule[0].timezone == "Europe/Berlin"


def test_a_lone_mappings_errors_keep_their_path_and_line(tmp_path):
    _agent_file(tmp_path, {"cron": "0 0 30 2 *", "task": "x"})
    assert _errors(tmp_path) == [("schedule.cron", 4)]
    _agent_file(tmp_path, {"cron": "0 9 * * *"})
    assert _errors(tmp_path) == [("schedule", 3)]


def test_a_lone_mappings_errors_are_the_same_in_the_overrides_section(tmp_path):
    _agent_file(tmp_path, None, overrides={"schedule": {"cron": "0 0 30 2 *", "task": "x"}})
    (field, _line), = _errors(tmp_path)
    assert field == "schedule.cron"


def test_a_lists_errors_are_counted_from_zero_with_no_line(tmp_path):
    _agent_file(tmp_path, [_entry(), {"cron": "0 0 30 2 *", "task": "x"}])
    assert _errors(tmp_path) == [("schedule.1.cron", None)]
    _agent_file(tmp_path, [_entry(), {"cron": "0 9 * * *"}])
    assert _errors(tmp_path) == [("schedule.1", None)]


QUIET_BOOL = "quiet is the word the model replies with when it has nothing to tell you, for example quiet: nothing"


def test_a_quiet_word_of_up_to_forty_characters_loads():
    from localharness.config.models import ScheduleConfig

    assert ScheduleConfig(**_entry(quiet="x" * 40)).quiet == "x" * 40
    assert ScheduleConfig(**_entry(quiet="  nothing  ")).quiet == "nothing"
    assert ScheduleConfig(**_entry()).quiet is None


@pytest.mark.parametrize("quiet, message", [
    ("x" * 41, "one short word or phrase"), ("nothing" + "." * 80, "one short word or phrase"), ("a\nb", "one line"), ("a\x07b", "invisible character"),
    ("a\u200bb", "invisible character"), ("a\u2028b", "invisible character"), ("a\u2029b", "invisible character"),
    ("", "not only punctuation"), ('"."', "not only punctuation"), ("…", "not only punctuation"),
    (True, QUIET_BOOL), (False, QUIET_BOOL)])
def test_a_quiet_word_that_cannot_be_matched_is_refused(quiet, message):
    from localharness.config.models import ScheduleConfig

    with pytest.raises(ValidationError, match=message):
        ScheduleConfig(**_entry(quiet=quiet))


@pytest.mark.parametrize("word", ["true", "yes"])
def test_quiet_in_a_yaml_file_as_a_boolean_gives_the_sentence_with_the_fix(word):
    import yaml

    from localharness.config.models import ScheduleConfig

    with pytest.raises(ValidationError, match=QUIET_BOOL):
        ScheduleConfig(**yaml.safe_load(f"cron: '0 * * * *'\ntask: look\nquiet: {word}\n"))


def test_quiet_needs_a_cron_and_a_task():
    from localharness.config.models import ScheduleConfig

    with pytest.raises(ValidationError, match="quiet needs a cron and a task"):
        ScheduleConfig(quiet="nothing")


@pytest.mark.parametrize("pattern, name, glob", [
    ("write(*/.env)", "write", "*/.env"),
    ("my-server__delete_all", "my-server__delete_all", None),
    ("srv__Get.Item(*prod*)", "srv__Get.Item", "*prod*"),
    ("a.b-C__d__E", "a.b-C__d__E", None),
])
def test_a_deny_pattern_reads_the_same_at_load_and_at_run_time(pattern, name, glob):
    """An MCP tool's name keeps the server's hyphens, capitals and dots, and a rule can name it (#186)."""
    from localharness.agent.permissions import PermissionEvaluator, split_deny_pattern
    from localharness.config.models import PermissionConfig
    from localharness.core.types import ToolCall

    assert split_deny_pattern(pattern) == (name, glob)
    denied = PermissionEvaluator().evaluate(
        ToolCall(name=name, arguments={"x": "/prod/.env"}), PermissionConfig(deny_patterns=[pattern]))
    assert denied.denied


@pytest.mark.parametrize("pattern", ["Bash(rm:*)", "my-tool", "srv__*", "srv__a b"])
def test_a_deny_pattern_that_could_never_match_is_refused_at_load(pattern):
    from localharness.config.models import PermissionConfig

    with pytest.raises(ValidationError):
        PermissionConfig(deny_patterns=[pattern])


def test_an_unreadable_deny_pattern_past_the_check_refuses_every_call_and_names_itself():
    from types import SimpleNamespace

    from localharness.agent.permissions import PermissionEvaluator
    from localharness.core.types import ToolCall

    denied = PermissionEvaluator().evaluate(
        ToolCall(name="read", arguments={}), SimpleNamespace(deny_patterns=["not a rule!"]))
    assert denied.denied and "not a rule!" in denied.reason
