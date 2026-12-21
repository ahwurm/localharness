"""`localharness model` CLI — list + switch parity with the REPL /model (gap #4).

Offline: the live-model probe is faked at model_ops.list_live_models so no runtime is hit.
"""
from __future__ import annotations

import json as _json
from types import SimpleNamespace as NS

import pytest
import yaml
from typer.testing import CliRunner

from localharness.cli import model_ops
from localharness.cli.app import app
from localharness.config.overlay import load_overlay

runner = CliRunner()


class _HtmlResp:
    """A reached endpoint whose body isn't an OpenAI model list (e.g. an HTML error page)."""

    def json(self):
        raise _json.JSONDecodeError("Expecting value", "<html></html>", 0)


def test_list_live_models_unreachable_on_network_error(monkeypatch):
    """#38: a transport error (connection refused/DNS/timeout) is unreachable → ([], False)."""
    import httpx

    def _boom(*a, **k):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", _boom)
    assert model_ops.list_live_models("http://localhost:9/v1") == ([], False)


def test_list_live_models_malformed_raises_distinct_signal(monkeypatch):
    """#38: reached-but-malformed (bad JSON / wrong shape) is NOT unreachable — it's a distinct
    typed signal so callers stop saying 'is it running?' at a live-but-wrong endpoint."""
    import httpx

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _HtmlResp())
    with pytest.raises(model_ops.MalformedModelListError):
        model_ops.list_live_models("http://localhost:8081/v1")


def test_list_live_models_empty_body_is_reachable(monkeypatch):
    """Reached-but-empty ({"data": []}) stays distinct from unreachable (a legit empty result)."""
    import httpx

    class _EmptyResp:
        def json(self):
            return {"data": []}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _EmptyResp())
    assert model_ops.list_live_models("http://x/v1") == ([], True)


def test_model_list_malformed_response_distinct_from_unreachable(components_home, monkeypatch):
    """#38: a reached-but-malformed /models body renders as its OWN message, NOT 'Is it running?'
    (which wrongly implies the server is down)."""
    import httpx

    _seed_config(components_home)
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _HtmlResp())
    result = runner.invoke(app, ["model"])
    assert result.exit_code == 2, result.output
    out = result.output.lower()
    assert "is it running" not in out
    assert "wasn't understood" in out or "openai-compatible" in out


def _seed_config(home, *, agents=None) -> None:
    """Write a minimal loadable HarnessConfig at LOCALHARNESS_HOME/config.yaml (audit → tmp)."""
    data = {
        "version": "1",
        "provider": {
            "provider_type": "vllm",
            "base_url": "http://localhost:8081/v1",
            "default_model": "model-a",
            "available_models": ["model-a"],
        },
        "org": {"default_model": "model-a", "audit_log_path": str(home / "audit.jsonl")},
    }
    (home / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    if agents:
        adir = home / "agents"
        adir.mkdir(exist_ok=True)
        for fname, body in agents.items():
            (adir / fname).write_text(body, encoding="utf-8")


def _fake_live(models, reachable=True):
    return lambda *a, **k: (list(models), reachable)


def test_model_list_shows_served_and_active(components_home, monkeypatch):
    _seed_config(components_home)
    monkeypatch.setattr(model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False)
    result = runner.invoke(app, ["model"])
    assert result.exit_code == 0, result.output
    assert "  1. model-a · serving · active" in result.output
    assert "model-b" in result.output


def test_model_switch_persists_default(components_home, monkeypatch):
    _seed_config(components_home)
    monkeypatch.setattr(model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False)
    result = runner.invoke(app, ["model", "model-b"])
    assert result.exit_code == 0, result.output
    assert "model-b" in result.output
    overlay = load_overlay(components_home / "overrides.yaml")
    assert overlay["provider"]["default_model"] == "model-b"
    assert overlay["org"]["default_model"] == "model-b"


def test_model_switch_by_number(components_home, monkeypatch):
    _seed_config(components_home)
    monkeypatch.setattr(model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False)
    result = runner.invoke(app, ["model", "2"])
    assert result.exit_code == 0, result.output
    overlay = load_overlay(components_home / "overrides.yaml")
    assert overlay["provider"]["default_model"] == "model-b"


def test_model_switch_unknown_hard_errors_naming_available(components_home, monkeypatch):
    _seed_config(components_home)
    monkeypatch.setattr(model_ops, "list_live_models", _fake_live(["model-a"]), raising=False)
    result = runner.invoke(app, ["model", "ghost"])
    assert result.exit_code == 2
    assert "ghost" in result.output and "model-a" in result.output


def test_model_switch_case_insensitive_suggestion(components_home, monkeypatch):
    """Polish: an unknown name that case-insensitively matches a served model suggests it."""
    _seed_config(components_home)
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live(["Model-A", "model-b"]), raising=False
    )
    result = runner.invoke(app, ["model", "model-a"])  # right model, wrong case
    assert result.exit_code == 2, result.output
    assert "did you mean" in result.output.lower() and "Model-A" in result.output


def test_model_switch_out_of_range_number_reports_count(components_home, monkeypatch):
    """Polish: a numeric arg out of range says how many models are listed."""
    _seed_config(components_home)
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False
    )
    result = runner.invoke(app, ["model", "9"])
    assert result.exit_code == 2, result.output
    assert "out of range" in result.output.lower() and "2" in result.output  # names the count


def test_model_switch_unreachable_degrades_with_disclosure(components_home, monkeypatch):
    _seed_config(components_home)
    monkeypatch.setattr(model_ops, "list_live_models", _fake_live([], reachable=False), raising=False)
    result = runner.invoke(app, ["model", "future-model"])
    assert result.exit_code == 0, result.output
    assert "future-model" in result.output
    # Degraded but persisted, with an explicit "could not verify" disclosure.
    assert "verif" in result.output.lower() or "unverified" in result.output.lower()
    overlay = load_overlay(components_home / "overrides.yaml")
    assert overlay["provider"]["default_model"] == "future-model"


def test_model_config_dir_isolates_overlay(tmp_path, monkeypatch):
    """#35: `--config-dir` must isolate the overlay — a switch under dirA writes dirA's
    overlay and NEVER touches a sibling config dir. Before the fix the overlay keyed only on
    LOCALHARNESS_HOME/~-default, so `--config-dir` was ignored (isolation was a lie)."""
    dir_a = tmp_path / "a"
    dir_a.mkdir()
    dir_b = tmp_path / "b"
    dir_b.mkdir()
    _seed_config(dir_a)
    _seed_config(dir_b)
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False
    )
    result = runner.invoke(app, ["model", "model-b", "--config-dir", str(dir_a)])
    assert result.exit_code == 0, result.output
    assert load_overlay(dir_a / "overrides.yaml")["provider"]["default_model"] == "model-b"
    # Fully isolated: the sibling config dir is never written.
    assert not (dir_b / "overrides.yaml").exists()


def test_model_config_dir_env_var_honored(tmp_path, monkeypatch):
    """#35: the LOCALHARNESS_DIR env var (what --config-dir binds) routes the overlay too."""
    cfg_dir = tmp_path / "envdir"
    cfg_dir.mkdir()
    _seed_config(cfg_dir)
    monkeypatch.setenv("LOCALHARNESS_DIR", str(cfg_dir))
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False
    )
    result = runner.invoke(app, ["model", "model-b"])
    assert result.exit_code == 0, result.output
    assert load_overlay(cfg_dir / "overrides.yaml")["provider"]["default_model"] == "model-b"


def test_model_switch_persists_server_model_survives_reload(tmp_path):
    """#34: a switch on a managed-server harness must persist server.model too — else cold start
    rebuilds `vllm serve <srv.model>` from the STALE config value and relaunches the old model.
    Prove it survives a fresh ConfigLoader (the exact cold-start path)."""
    import asyncio

    from localharness.config.loader import ConfigLoader

    home = tmp_path / ".localharness"
    home.mkdir()
    data = {
        "version": "1",
        "provider": {
            "provider_type": "vllm",
            "base_url": "http://localhost:8081/v1",
            "default_model": "model-a",
            "available_models": ["model-a"],
        },
        "org": {"default_model": "model-a"},
        "server": {"runtime": "vllm", "launch": "binary", "binary": "/x/vllm", "model": "model-a"},
    }
    (home / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    harness = ConfigLoader(config_dir=home).load_harness()
    assert harness.server.model == "model-a"

    asyncio.run(model_ops.persist_default_model(harness, "model-b", config_dir=home))

    fresh = ConfigLoader(config_dir=home).load_harness()
    assert fresh.provider.default_model == "model-b"
    assert fresh.server.model == "model-b"  # THE gap: server.model persisted + survives reload
    assert load_overlay(home / "overrides.yaml")["server"]["model"] == "model-b"


def test_model_switch_no_server_never_invents_server_key(tmp_path):
    """#34 invariant: with NO managed server configured, persist must never write a server.* key
    (a bare server:{model} would fail ManagedServerConfig validation — binary/launch required)."""
    import asyncio

    from localharness.config.loader import ConfigLoader

    home = tmp_path / ".localharness"
    home.mkdir()
    data = {
        "version": "1",
        "provider": {
            "provider_type": "vllm",
            "base_url": "http://localhost:8081/v1",
            "default_model": "model-a",
            "available_models": ["model-a"],
        },
        "org": {"default_model": "model-a"},
    }
    (home / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    harness = ConfigLoader(config_dir=home).load_harness()
    assert harness.server is None

    asyncio.run(model_ops.persist_default_model(harness, "model-b", config_dir=home))

    assert "server" not in load_overlay(home / "overrides.yaml")
    fresh = ConfigLoader(config_dir=home).load_harness()
    assert fresh.provider.default_model == "model-b" and fresh.server is None


def test_model_switch_audit_failure_still_persists_exit_zero(components_home, monkeypatch):
    """#37: an audit-log emit failure must NOT be reported as a persist failure. The durable
    overlay write already succeeded — surface a secondary warning and exit 0, not exit 2."""
    _seed_config(components_home)
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False
    )

    class _BoomBus:
        def __init__(self, *a, **k):
            pass

        async def publish(self, *a, **k):
            raise RuntimeError("audit disk full")

    monkeypatch.setattr(model_ops, "EventBus", _BoomBus)
    result = runner.invoke(app, ["model", "model-b"])
    assert result.exit_code == 0, result.output  # persist succeeded despite audit failure
    # Overlay durably written.
    assert (
        load_overlay(components_home / "overrides.yaml")["provider"]["default_model"] == "model-b"
    )
    # Secondary warning surfaced, honestly labeled as audit-only.
    assert "audit" in result.output.lower()


def test_pinned_agents_includes_division_pin(tmp_path):
    """#36: a division-pinned model traps an inheriting agent too — start resolves
    agent->division->org, so a persisted org/provider switch never reaches it. pinned_agents
    must list it (annotated 'via division <name>') alongside agent-level pins; a full inheritor
    (agent + division both inherit) is NOT listed."""
    (tmp_path / "agents").mkdir()
    (tmp_path / "divisions").mkdir()
    (tmp_path / "divisions" / "research.yaml").write_text(
        "name: research\nmodel: division-pinned-model\n", encoding="utf-8"
    )
    (tmp_path / "agents" / "writer.yaml").write_text(  # inherits at agent level, division pins
        "name: writer\nrole: x\ndivision: research\n", encoding="utf-8"
    )
    (tmp_path / "agents" / "pinned.yaml").write_text(  # agent-level pin
        "name: pinned-agent\nrole: x\nmodel: agent-pinned-model\n", encoding="utf-8"
    )
    (tmp_path / "agents" / "plain.yaml").write_text(  # inherits all the way to org
        "name: plain\nrole: x\nmodel: inherit\n", encoding="utf-8"
    )

    result = dict(model_ops.pinned_agents(tmp_path))
    assert result["pinned-agent"] == "agent-pinned-model"  # agent-level pin still listed
    assert result["writer (via division research)"] == "division-pinned-model"  # division pin
    assert not any("plain" in name for name in result)  # a full inheritor is never listed


def test_model_switch_rejects_empty_name(components_home, monkeypatch):
    """#39: an empty/whitespace name must be rejected loudly (exit 2), never resolved or
    persisted. Before the fix "" fell through to the unreachable-degrade branch and persisted ""."""
    _seed_config(components_home)
    # Unreachable endpoint = the degrade branch that used to swallow "" as the new default.
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live([], reachable=False), raising=False
    )
    for bad in ("", "   "):
        result = runner.invoke(app, ["model", bad])
        assert result.exit_code == 2, (bad, result.output)
        assert not (components_home / "overrides.yaml").exists()  # nothing persisted


def test_model_switch_empty_name_rejected_before_checkpoint_branch(components_home, monkeypatch):
    """#39: Path("").expanduser().exists() is truthy (== cwd), so an empty name could slip
    through the managed-server checkpoint branch and persist "". The guard must reject FIRST."""
    data = {
        "version": "1",
        "provider": {
            "provider_type": "vllm",
            "base_url": "http://localhost:8081/v1",
            "default_model": "model-a",
            "available_models": ["model-a"],
        },
        "org": {"default_model": "model-a", "audit_log_path": str(components_home / "audit.jsonl")},
        "server": {"runtime": "vllm", "launch": "binary", "binary": "/x/vllm", "model": "model-a"},
    }
    (components_home / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live([], reachable=True), raising=False
    )
    from localharness.provider import server as managed_server

    monkeypatch.setattr(managed_server, "list_cached_models", lambda: [], raising=False)
    result = runner.invoke(app, ["model", ""])
    assert result.exit_code == 2, result.output
    assert not (components_home / "overrides.yaml").exists()


def test_model_list_warns_when_default_not_served(components_home, monkeypatch):
    """#50: server reachable but the configured default is NOT among the served models —
    the list must state so plainly instead of silently showing no [active] marker anywhere."""
    _seed_config(components_home)  # default_model = model-a
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live(["model-x", "model-y"]), raising=False
    )
    result = runner.invoke(app, ["model"])
    assert result.exit_code == 0, result.output
    assert "not among the served models" in result.output
    assert "model-a" in result.output  # names the stale default


def test_model_list_no_warning_when_default_served(components_home, monkeypatch):
    """#50: when the configured default IS served, the mismatch warning must NOT fire."""
    _seed_config(components_home)  # default_model = model-a
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False
    )
    result = runner.invoke(app, ["model"])
    assert result.exit_code == 0, result.output
    assert "not among the served models" not in result.output


def test_model_cli_warns_on_pinned_agent(components_home, monkeypatch):
    _seed_config(
        components_home,
        agents={"pinned.yaml": "name: pinned-agent\nrole: x\nmodel: some-pinned-model\n"},
    )
    monkeypatch.setattr(model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False)
    result = runner.invoke(app, ["model", "model-b"])
    assert result.exit_code == 0, result.output
    assert "pinned-agent" in result.output and "some-pinned-model" in result.output


# ---------------------------------------------------------------------------
# --download / --file: standalone Hugging Face download routing. huggingface_hub itself is
# never invoked in these tests — provider.server's download_model/download_file (the ONLY
# boundary that would reach the network) is mocked, so CI never touches the network. No
# config or running server is required (the download path runs before ConfigLoader).
# ---------------------------------------------------------------------------

def test_model_download_full_snapshot_without_file(monkeypatch):
    """--download alone pulls the whole repo snapshot via download_model, not download_file."""
    from localharness.provider import server as managed_server

    snapshot_calls: list[str] = []
    file_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        managed_server, "download_model",
        lambda repo_id: snapshot_calls.append(repo_id) or f"/fake/cache/{repo_id}",
        raising=False,
    )
    monkeypatch.setattr(
        managed_server, "download_file",
        lambda repo_id, filename: file_calls.append((repo_id, filename)),
        raising=False,
    )

    result = runner.invoke(app, ["model", "--download", "org/repo"])

    assert result.exit_code == 0, result.output
    assert snapshot_calls == ["org/repo"]
    assert file_calls == [], "whole-repo download must not touch the single-file path"
    assert "/fake/cache/org/repo" in result.output


def test_model_download_with_file_fetches_one_sibling(monkeypatch):
    """--download with --file fetches exactly ONE sibling file via download_file — not the
    whole-repo snapshot — the correct way to grab a single GGUF quant out of a multi-quant repo."""
    from localharness.provider import server as managed_server

    snapshot_calls: list[str] = []
    file_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        managed_server, "download_model",
        lambda repo_id: snapshot_calls.append(repo_id),
        raising=False,
    )
    monkeypatch.setattr(
        managed_server, "download_file",
        lambda repo_id, filename, revision=None: file_calls.append((repo_id, filename))
        or f"/fake/cache/{filename}",
        raising=False,
    )

    result = runner.invoke(
        app, ["model", "--download", "org/gguf-repo", "--file", "model-Q4_K_M.gguf"]
    )

    assert result.exit_code == 0, result.output
    assert file_calls == [("org/gguf-repo", "model-Q4_K_M.gguf")]
    assert snapshot_calls == [], "the whole-repo snapshot_download path must not run with --file"
    assert "/fake/cache/model-Q4_K_M.gguf" in result.output


def test_model_file_alone_without_download_errors():
    """--file with no --download is a usage error, not a silent no-op or a switch attempt."""
    result = runner.invoke(app, ["model", "--file", "model-Q4_K_M.gguf"])
    assert result.exit_code == 2, result.output
    assert "--download" in result.output


def test_model_download_failure_reported_not_swallowed(monkeypatch):
    """A download failure (bad repo id, network error inside huggingface_hub) surfaces as an
    error exit, never a silent success."""
    from localharness.provider import server as managed_server

    monkeypatch.setattr(
        managed_server, "download_model",
        lambda repo_id: (_ for _ in ()).throw(RuntimeError("repo not found")),
        raising=False,
    )

    result = runner.invoke(app, ["model", "--download", "org/does-not-exist"])

    assert result.exit_code == 2, result.output
    assert "repo not found" in result.output


# ------------------------------------------------------------------ who may adopt (D-19, TRUST-09)


class _Stdin:
    def __init__(self, tty: bool):
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


@pytest.mark.parametrize(
    ("tty", "marker", "expected"),
    [(True, False, True), (True, True, False), (False, False, False), (False, True, False)],
)
def test_only_a_tty_without_the_shell_tools_marker_is_a_local_operator(
        monkeypatch, tty, marker, expected):
    from localharness.cli import workspace

    monkeypatch.setattr("sys.stdin", _Stdin(tty))
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: True)
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    if marker:
        monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")

    assert workspace.local_operator(False) is expected


def test_a_tty_stdin_with_a_piped_stdout_is_not_a_local_operator(monkeypatch):
    from localharness.cli import workspace

    monkeypatch.setattr("sys.stdin", _Stdin(True))
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: False)
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    assert workspace.local_operator(False) is False


def test_a_stdin_that_cannot_say_is_not_a_local_operator(monkeypatch):
    from localharness.cli import workspace

    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: True)

    class _Broken:
        def isatty(self):
            raise ValueError("I/O operation on closed file")

    monkeypatch.setattr("sys.stdin", _Broken())
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    assert workspace.local_operator(False) is False
    monkeypatch.setattr("sys.stdin", None)
    assert workspace.local_operator(False) is False


@pytest.mark.parametrize("operator", [True, False])
def test_model_switch_hands_the_operator_signal_to_persist(components_home, monkeypatch, operator):
    from localharness.cli import model_cmd

    _seed_config(components_home)
    monkeypatch.setattr(model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False)
    monkeypatch.setattr(model_cmd, "local_operator", lambda no_input: operator)
    seen: list[dict] = []
    real = model_ops.persist_default_model

    async def _recorder(harness, model, **kw):
        seen.append(kw)
        return await real(harness, model, **kw)

    monkeypatch.setattr(model_ops, "persist_default_model", _recorder)

    result = runner.invoke(app, ["model", "model-b"])

    assert result.exit_code == 0, result.output
    assert [kw["local_operator"] for kw in seen] == [operator]


def test_model_switch_under_a_runner_without_a_tty_is_not_a_local_operator(components_home, monkeypatch):
    _seed_config(components_home)
    monkeypatch.setattr(model_ops, "list_live_models", _fake_live(["model-a", "model-b"]), raising=False)
    monkeypatch.delenv("LOCALHARNESS_COMMIT", raising=False)
    seen: list[dict] = []
    real = model_ops.persist_default_model

    async def _recorder(harness, model, **kw):
        seen.append(kw)
        return await real(harness, model, **kw)

    monkeypatch.setattr(model_ops, "persist_default_model", _recorder)

    assert runner.invoke(app, ["model", "model-b"]).exit_code == 0
    assert seen[0]["local_operator"] is False  # CliRunner's stdin is not a tty


def _entry(kind, url=None):
    return model_ops.PlanEntry(name="m", kind=kind, runtime=None, endpoint=NS(base_url=url) if url else None)


@pytest.mark.parametrize("entry, current, want", [
    (_entry("live"), "http://p:8000/v1/", "hot"),
    (_entry("live", "http://q:8001/v1"), "http://q:8001/v1", "hot"),
    (_entry("live", "http://q:8001/v1"), "http://p:8000/v1", "cross"),
    (_entry("cold"), "http://p:8000/v1", "cold"),
    (_entry("setup"), "http://p:8000/v1", "setup"),
])
def test_switch_kind_follows_the_endpoint_the_session_is_bound_to(entry, current, want):
    assert model_ops.switch_kind(entry, "http://p:8000/v1", current) == want


STATUS_UNIT = "Autostart: on — localharness-llm.service (enabled, active)"
STATUS_OFF = "Autostart: off — localharness model --autostart on serves the last choice at login"
STATUS_ALONE = "--status takes nothing else, bar --config-dir"
NO_LIST = "(not running, still loading, or it refused the request)"
EP = "http://127.0.0.1:9000/v1"


def _found(url="http://127.0.0.1:8081/v1", models=("m",), kind="vllm"):
    from localharness.provider.detector import DetectorResult
    return DetectorResult(True, kind, url, list(models), models[0] if models else "", 1.0)


def _nothing():
    from localharness.provider.detector import DetectorResult
    return DetectorResult(False, "unknown", "", [], "", 1.0)


class StatusWorld:
    def __init__(self, tmp_path, monkeypatch, *, detected, endpoint, base_url=EP, config=True, unit=(STATUS_OFF,), text=None):
        from localharness.cli import model_cmd
        self.dir, self.dialed, self.before = tmp_path / "cfg", [], None
        self.dir.mkdir()
        if config:
            (self.dir / "config.yaml").write_text(
                text or f"provider:\n  provider_type: vllm\n  base_url: {base_url}\n  default_model: x\n", encoding="utf-8")
        self.before = sorted(p.name for p in self.dir.iterdir())

        async def detect(**kw):
            return await detected() if callable(detected) else detected

        async def ready(url, *a, **kw):
            self.dialed.append(url)
            if isinstance(endpoint, BaseException):
                raise endpoint
            return await endpoint() if callable(endpoint) else endpoint

        monkeypatch.setattr(model_cmd, "detect_provider", detect)
        monkeypatch.setattr(model_cmd.server, "wait_ready", ready)

        def lines(cfg):
            if isinstance(unit, BaseException):
                raise unit
            return list(unit)

        monkeypatch.setattr(model_cmd.autostart, "status_lines", lines)

    def run(self, *args):
        res = runner.invoke(app, ["model", "--status", "--config-dir", str(self.dir), *args])
        return res.exit_code, res.stdout.splitlines()


def _status(tmp_path, monkeypatch, **kw):
    w = StatusWorld(tmp_path, monkeypatch, **kw)
    return w, *w.run()


def test_status_config_endpoint_serves(tmp_path, monkeypatch):
    from localharness.cli import library
    w, code, out = _status(tmp_path, monkeypatch, detected=_found(), endpoint=["m"])
    assert out == [library.server_line(_found()), "model: m", f"endpoint: answering at {EP} (vllm), serving m",
                   f"served: yes, m at {EP}", STATUS_OFF]
    assert code == 0 and w.dialed == [EP]


def test_status_only_the_configured_endpoint_answers(tmp_path, monkeypatch):
    from localharness.cli import library
    _, code, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=["m"])
    assert out == [library.server_line(_nothing()), f"endpoint: answering at {EP} (vllm), serving m",
                   f"served: yes, m at {EP}", STATUS_OFF]
    assert code == 0


def test_status_default_port_model_while_config_is_silent_exits_1(tmp_path, monkeypatch):
    from localharness.cli import library
    _, code, out = _status(tmp_path, monkeypatch, detected=_found(), endpoint=ConnectionError())
    assert out == [library.server_line(_found()), "model: m", f"endpoint: no model list from {EP} {NO_LIST}",
                   f"served: no, but a server on a default port lists m; your config points at {EP}", STATUS_OFF]
    assert code == 1


def test_status_no_readable_config_default_ports_decide(tmp_path, monkeypatch):
    from localharness.cli import library
    w, code, out = _status(tmp_path, monkeypatch, detected=_found(), endpoint=["never"], config=False)
    assert out == [library.server_line(_found()), "model: m", "endpoint: not checked, there is no readable config",
                   "served: yes, m at http://127.0.0.1:8081/v1", STATUS_OFF]
    assert code == 0 and w.dialed == []


def test_status_unit_present_and_nothing_answers(tmp_path, monkeypatch):
    from localharness.cli import library
    _, code, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=TimeoutError(), unit=(STATUS_UNIT, "serves: x"))
    assert out == [library.server_line(_nothing()), f"endpoint: no model list from {EP} {NO_LIST}", "served: no",
                   "Check the unit below, or run: localharness doctor", STATUS_UNIT, "serves: x"]
    assert code == 1


def test_status_nothing_at_all_with_no_unit(tmp_path, monkeypatch):
    from localharness.cli import library
    _, code, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=ConnectionError(), config=False)
    assert out == [library.server_line(_nothing()), "endpoint: not checked, there is no readable config", "served: no", STATUS_OFF]
    assert code == 1


def test_status_server_answers_with_no_models(tmp_path, monkeypatch):
    from localharness.cli import library
    d = _found(models=())
    _, code, out = _status(tmp_path, monkeypatch, detected=d, endpoint=[])
    assert out == [library.server_line(d), f"endpoint: answering at {EP} (vllm), no model listed", "served: no", STATUS_OFF]
    assert "0 models" in out[0] and code == 1


@pytest.mark.parametrize("extra", [["x"], ["--download", "a/b"], ["--file", "f"], ["--autostart", "on"], ["--yes"],
                                   ["--script"], ["--all"], ["--setup"], ["--yes", "--autostart", "on"]])
def test_status_with_another_option_is_refused(tmp_path, monkeypatch, extra):
    w = StatusWorld(tmp_path, monkeypatch, detected=_nothing(), endpoint=[])
    res = runner.invoke(app, ["model", "--status", *extra])
    assert res.exit_code == 2 and STATUS_ALONE in res.stderr and w.dialed == []


def test_status_yes_alone_gets_the_status_refusal(tmp_path, monkeypatch):
    StatusWorld(tmp_path, monkeypatch, detected=_nothing(), endpoint=[])
    res = runner.invoke(app, ["model", "--yes", "--status"])
    assert res.exit_code == 2 and STATUS_ALONE in res.stderr


def test_status_hides_credentials_and_cuts_and_escapes_ids(tmp_path, monkeypatch):
    long_id, esc = "a" * 300, "x\x1b[31mred"
    w, code, out = _status(tmp_path, monkeypatch, detected=_found(models=(esc, long_id)), endpoint=[long_id, 7, None],
                           base_url="http://sam:hunter2@127.0.0.1:9/v1")
    text = "\n".join(out)
    assert "sam" not in text and "hunter2" not in text and "\x1b" not in text
    assert "model: x\\x1b[31mred" in text
    assert f"serving {'a' * 80}..." in text and "a" * 81 not in text
    assert w.dialed == ["http://sam:hunter2@127.0.0.1:9/v1"] and code == 0


def test_status_a_non_string_id_is_dropped(tmp_path, monkeypatch):
    _, code, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=[7, {"id": "p"}])
    assert f"endpoint: answering at {EP} (vllm), no model listed" in out and code == 1


def test_status_prints_nothing_else_of_a_reply(tmp_path, monkeypatch):
    d = _found(models=("m",))
    d.raw_response = {"data": [{"id": "m", "owned_by": "SECRETOWNER", "root": "/srv/weights"}]}
    _, _, out = _status(tmp_path, monkeypatch, detected=d, endpoint=["m"])
    assert "SECRETOWNER" not in "\n".join(out) and "/srv/weights" not in "\n".join(out)


def test_status_a_hanging_probe_ends_in_two_seconds(tmp_path, monkeypatch):
    import asyncio
    import time

    async def hang():
        await asyncio.sleep(30)
    began = time.monotonic()
    _, code, out = _status(tmp_path, monkeypatch, detected=hang, endpoint=hang)
    assert time.monotonic() - began < 4 and code == 1 and "served: no" in out


def test_status_changes_nothing_and_dials_only_the_config_endpoint(tmp_path, monkeypatch):
    w, _, _ = _status(tmp_path, monkeypatch, detected=_found(), endpoint=["m"])
    assert sorted(p.name for p in w.dir.iterdir()) == w.before and w.dialed == [EP]


def test_status_config_that_does_not_load_says_so(tmp_path, monkeypatch):
    from localharness.cli import library
    w, code, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=["m"], text="provider: [unclosed\n  : :\n")
    assert out == [library.server_line(_nothing()), "endpoint: not checked, the config could not be loaded; localharness doctor says why", "served: no", STATUS_OFF]
    assert code == 1 and w.dialed == []


def test_status_config_that_fails_validation_says_so(tmp_path, monkeypatch):
    w, code, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=["m"], text="provider:\n  base_url: 7\nnot_a_section: {}\n")
    assert "endpoint: not checked, the config could not be loaded; localharness doctor says why" in out and code == 1 and w.dialed == []


def test_status_default_port_server_with_an_empty_list_while_nothing_else_answers(tmp_path, monkeypatch):
    d = _found(models=())
    _, code, out = _status(tmp_path, monkeypatch, detected=d, endpoint=ConnectionError())
    assert out[1:] == [f"endpoint: no model list from {EP} {NO_LIST}", "served: no", STATUS_OFF] and code == 1


def test_status_still_says_served_when_the_unit_cannot_be_read(tmp_path, monkeypatch):
    _, code, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=["m"], unit=OSError("denied"))
    assert f"served: yes, m at {EP}" in out and out[-1] == "Autostart: not read" and code == 0


def test_status_unit_unreadable_and_nothing_answers_points_at_the_unit(tmp_path, monkeypatch):
    _, code, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=ConnectionError(), unit=OSError("denied"))
    assert out[-3:] == ["served: no", "Check the unit below, or run: localharness doctor", "Autostart: not read"] and code == 1


def test_status_prints_an_id_without_emoji_replacement(tmp_path, monkeypatch):
    _, _, out = _status(tmp_path, monkeypatch, detected=_nothing(), endpoint=["a:heart:b"])
    assert "serving a:heart:b" in "\n".join(out)
