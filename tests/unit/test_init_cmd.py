"""Tests for localharness init command."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from localharness.cli.app import app
# Bound at import time, BEFORE the autouse fixture stubs the module attribute — the direct
# identification tests below exercise the real function, everything else gets the hermetic stub.
from localharness.cli.init_cmd import _identify_endpoint_provider as _real_identify_provider
from localharness.provider.client import CapabilityResult
from localharness.provider.detector import DetectorResult

runner = CliRunner()


@pytest.fixture(autouse=True)
def _no_window_probe(monkeypatch):
    """Keep init tests hermetic — the live-window and runtime-identification probes both make
    real HTTP calls. Tests that exercise identification patch httpx or override this stub."""
    import localharness.cli.init_cmd as init_cmd
    monkeypatch.setattr(init_cmd, "_detect_max_model_len", lambda *_: None)
    monkeypatch.setattr(init_cmd, "_identify_endpoint_provider", lambda *_: "unknown")


def test_init_help_probe_order_matches_detector():
    """#52: `init --help` must list the real probe order derived from the detector's
    DEFAULT_PORTS — so it can never again omit :8000 (vLLM's stock port) or drift."""
    from localharness.provider.detector import DEFAULT_PORTS

    result = runner.invoke(app, ["init", "--help"])
    assert result.exit_code == 0, result.output
    for port in DEFAULT_PORTS:
        assert f":{port}" in result.output, (port, result.output)
    assert ":8000" in result.output  # the specific omission #52 flags


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_writes_the_full_served_window(mock_client_cls, mock_detect, tmp_path, monkeypatch):
    """#145: init writes the served window VERBATIM. It used to write window − 4,096 while the
    harness ALSO reserved 4,096 at runtime — the same room reserved twice, which pushed the
    emergency floor below the 0.95 full-compact trigger on small windows.

    The budget the harness actually spends is still window − response_reserve(window); that
    subtraction now happens in exactly one place, and it is not this one."""
    import httpx

    from localharness.agent.context import response_reserve

    mock_detect.return_value = DetectorResult(
        found=True, provider_type="llamacpp", base_url="http://localhost:8080/v1",
        models=["qwen"], suggested_model="qwen", probe_duration_ms=1.0,
    )
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    class _Resp:
        def json(self):
            return {"default_generation_settings": {"n_ctx": 32_768}}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    assert "max_context_tokens: 32768" in (tmp_path / "config.yaml").read_text()
    assert "4,096 output reservation" not in result.output, "the double-reserve claim is gone"
    assert response_reserve(32_768) == 4_096  # …and the reserve still happens, once, at runtime


@pytest.mark.parametrize(
    "n_ctx, writes_budget", [(1_024, False), (1_025, True)]
)
@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_skips_a_window_too_small_to_hold_a_reply(
    mock_client_cls, mock_detect, tmp_path, monkeypatch, n_ctx, writes_budget
):
    """#145 boundary: a window at or below 1_024 reserves nothing for the reply, so `start`
    refuses it — writing it here would only persist a budget the next command rejects. 1_025 is
    the first runnable window and is written verbatim. The skip must say WHY, not go quiet."""
    import httpx

    from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS

    mock_detect.return_value = DetectorResult(
        found=True, provider_type="llamacpp", base_url="http://localhost:8080/v1",
        models=["qwen"], suggested_model="qwen", probe_duration_ms=1.0,
    )
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    class _Resp:
        def json(self):
            return {"default_generation_settings": {"n_ctx": n_ctx}}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    content = (tmp_path / "config.yaml").read_text()
    if writes_budget:
        assert f"max_context_tokens: {n_ctx}" in content
    else:
        # The schema always serializes a context block, so the check is that the UNRUNNABLE
        # window was not adopted as the budget — the untouched default stands and `start`
        # refuses the server itself.
        assert f"max_context_tokens: {n_ctx}" not in content, content
        assert f"max_context_tokens: {DEFAULT_MAX_CONTEXT_TOKENS}" in content, content
        assert "too small" in _flat(result), _flat(result)


def _result(ptype: str, model: str = "qwen") -> DetectorResult:
    return DetectorResult(
        found=True, provider_type=ptype, base_url="http://localhost:8080/v1",
        models=[model], suggested_model=model, probe_duration_ms=1.0,
    )


def test_served_window_probes_and_records_the_triple(tmp_path, monkeypatch):
    """D-33: the llama.cpp branch calls probe_window (served AND trained) and records the triple
    under the config dir being initialised, so the first `start` has a record to compare against."""
    from localharness.agent.context import WindowProbe
    from localharness.cli import init_cmd
    from localharness.provider.speed_stats import (
        WindowRecord, default_speed_stats_path, last_window_report,
    )

    seen = {}

    def _probe(base_url, model, provider_type=None, **kw):
        seen["args"] = (base_url, model, provider_type)
        return WindowProbe(65536, 262144)

    monkeypatch.setattr("localharness.agent.context.probe_window", _probe)
    assert init_cmd._served_window(_result("llamacpp"), cfg_dir=tmp_path) == 65536
    assert seen["args"] == ("http://localhost:8080/v1", "qwen", "llamacpp")
    rec = last_window_report(default_speed_stats_path(tmp_path), "llamacpp", "qwen")
    assert rec == WindowRecord(65536, 262144, None, rec.recorded_at)
    assert rec.recorded_at.startswith("20")  # an ISO timestamp


def test_served_window_probes_and_records_the_model_it_is_given(tmp_path, monkeypatch):
    """WR-05: `model` (the one the config will name) overrides the detector's suggestion."""
    from localharness.agent.context import WindowProbe
    from localharness.cli import init_cmd
    from localharness.provider.speed_stats import default_speed_stats_path, last_window_report

    seen = []
    monkeypatch.setattr("localharness.agent.context.probe_window",
                        lambda base_url, model, ptype=None, **kw: seen.append(model) or WindowProbe(65536, 262144))
    result = DetectorResult(found=True, provider_type="llamacpp", base_url="http://localhost:8080/v1",
                            models=["first", "second"], suggested_model="first", probe_duration_ms=1.0)
    assert init_cmd._served_window(result, cfg_dir=tmp_path, model="second") == 65536
    assert seen == ["second"]
    path = default_speed_stats_path(tmp_path)
    assert last_window_report(path, "llamacpp", "second").served == 65536
    assert last_window_report(path, "llamacpp", "first") is None


def test_served_window_defers_the_record_to_the_caller(tmp_path, monkeypatch):
    from localharness.agent.context import WindowProbe
    from localharness.cli import init_cmd
    from localharness.provider.speed_stats import default_speed_stats_path, last_window_report

    monkeypatch.setattr("localharness.agent.context.probe_window", lambda *a, **k: WindowProbe(65536, 262144))
    deferred = []
    assert init_cmd._served_window(_result("llamacpp"), cfg_dir=tmp_path, deferred=deferred) == 65536
    assert len(deferred) == 1 and not default_speed_stats_path(tmp_path).exists()
    deferred[0]()
    assert last_window_report(default_speed_stats_path(tmp_path), "llamacpp", "qwen").trained == 262144


def test_a_llamacpp_endpoint_that_lists_nothing_still_probes_props_and_records_nothing(tmp_path, monkeypatch):
    """WR-05: an empty model id made probe_window answer (None, None); `-` reaches the model-free /props."""
    from localharness.agent.context import WindowProbe
    from localharness.cli import init_cmd
    from localharness.provider.speed_stats import default_speed_stats_path

    seen = []
    monkeypatch.setattr("localharness.agent.context.probe_window",
                        lambda base_url, model, ptype=None, **kw: seen.append(model) or WindowProbe(8192, None))
    assert init_cmd._served_window(_result("llamacpp", ""), cfg_dir=tmp_path) == 8192
    assert seen == ["-"]
    assert not default_speed_stats_path(tmp_path).exists()  # no model id to key the record on


def test_served_window_keeps_the_lmstudio_and_vllm_routes(tmp_path, monkeypatch):
    """D-33: LM Studio reads _detect_lmstudio_ctx (probe_window is never called), vLLM reads the
    _detect_max_model_len seam and serves its trained window."""
    from localharness.cli import init_cmd
    from localharness.provider.speed_stats import default_speed_stats_path, last_window_report

    def _no_probe(*a, **k):
        raise AssertionError("probe_window must not be called for this runtime")

    monkeypatch.setattr("localharness.agent.context.probe_window", _no_probe)
    monkeypatch.setattr(init_cmd, "_detect_lmstudio_ctx", lambda *_: 16384)
    assert init_cmd._served_window(_result("lmstudio", "lm"), cfg_dir=tmp_path) == 16384
    monkeypatch.setattr(init_cmd, "_detect_max_model_len", lambda *_: 32768)
    assert init_cmd._served_window(_result("vllm", "vl"), cfg_dir=tmp_path) == 32768
    path = default_speed_stats_path(tmp_path)
    lm, vl = last_window_report(path, "lmstudio", "lm"), last_window_report(path, "vllm", "vl")
    assert (lm.served, lm.trained, lm.fits) == (16384, None, None)
    assert (vl.served, vl.trained, vl.fits) == (32768, 32768, None)


def test_served_window_records_nothing_when_nothing_was_probed(tmp_path):
    """D-33: the fixtures stub _detect_max_model_len with None; no ledger file appears, and a call
    without a config dir records nowhere."""
    from localharness.cli import init_cmd
    from localharness.provider.speed_stats import default_speed_stats_path

    assert init_cmd._served_window(_result("ollama", "o"), cfg_dir=tmp_path) is None
    assert not default_speed_stats_path(tmp_path).exists()
    assert init_cmd._served_window(_result("ollama", "o")) is None


def test_served_window_survives_a_read_only_config_dir(tmp_path, monkeypatch):
    """A ledger that cannot be written must not break init."""
    from localharness.cli import init_cmd

    def _deny(*a, **k):
        raise PermissionError("read-only")

    monkeypatch.setattr(init_cmd, "_detect_max_model_len", lambda *_: 32768)
    monkeypatch.setattr("localharness.provider.speed_stats.record_window_report", _deny)
    assert init_cmd._served_window(_result("vllm", "vl"), cfg_dir=tmp_path) == 32768


def test_init_has_no_llamacpp_nctx_and_keeps_the_other_two_seams():
    """D-33: only the llama.cpp /props detector is gone; the identification route and the fixtures' seam stay."""
    from localharness.cli import init_cmd

    assert not hasattr(init_cmd, "_detect_llamacpp_" + "nctx")
    assert callable(init_cmd._detect_lmstudio_ctx)
    assert callable(init_cmd._detect_max_model_len)


def test_detect_lmstudio_ctx_prefers_loaded(monkeypatch):
    """Issue #13a: the loaded model's loaded_context_length is the served window."""
    import httpx
    from localharness.cli import init_cmd

    class _Resp:
        def json(self):
            return {"object": "list", "data": [
                {"id": "a", "state": "not-loaded", "max_context_length": 131072},
                {"id": "b", "state": "loaded", "max_context_length": 32768, "loaded_context_length": 16384},
            ]}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())
    # base_url carries /v1; /api/v0 lives at the server root
    assert init_cmd._detect_lmstudio_ctx("http://localhost:1234/v1") == 16384


def test_detect_lmstudio_ctx_falls_back_to_max(monkeypatch):
    """Issue #13a: with no loaded model reporting loaded_context_length, fall back to
    the largest max_context_length."""
    import httpx
    from localharness.cli import init_cmd

    class _Resp:
        def json(self):
            return {"object": "list", "data": [
                {"id": "a", "state": "not-loaded", "max_context_length": 32768},
                {"id": "b", "state": "not-loaded", "max_context_length": 131072},
            ]}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())
    assert init_cmd._detect_lmstudio_ctx("http://localhost:1234/v1") == 131072


def test_detect_lmstudio_ctx_returns_none_on_error(monkeypatch):
    """An LM Studio probe failure falls back to None (→ safe context default)."""
    import httpx
    from localharness.cli import init_cmd

    def _boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", _boom)
    assert init_cmd._detect_lmstudio_ctx("http://localhost:1234/v1") is None


def _make_detector_result(found: bool = True, models: list[str] | None = None) -> DetectorResult:
    models = models or ["test-model:7b"]
    return DetectorResult(
        found=found,
        provider_type="ollama",
        base_url="http://localhost:11434",
        models=models,
        suggested_model=models[0] if models else "",
        probe_duration_ms=42.0,
    )


def _make_capability_result(
    mode: str = "native", *, server_reached: bool = True, probe_error: str | None = None
) -> CapabilityResult:
    # server_reached defaults True: these fixtures stand in for a probe the server ANSWERED.
    # A probe that never reached the endpoint is an explicit opt-out (init must refuse to write).
    return CapabilityResult(
        tool_call_mode=mode,
        context_window=128_000,
        supports_streaming=True,
        probe_duration_ms=10.0,
        probe_error=probe_error,
        server_reached=server_reached,
    )


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_writes_config(mock_client_cls, mock_detect, tmp_path):
    """detect_provider returning found=True -> config.yaml written."""
    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    config_file = tmp_path / "config.yaml"
    assert config_file.exists(), "config.yaml should be written"
    content = config_file.read_text()
    assert "test-model" in content
    assert "base_url" in content


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_creates_agents_directory(mock_client_cls, mock_detect, tmp_path):
    """#53: a fresh init must create the agents directory. doctor points a user at `init`
    as the remedy for a missing agents dir, so init has to actually create one."""
    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    agents_dir = tmp_path / "agents"
    assert agents_dir.exists() and agents_dir.is_dir(), "init should create the agents directory"


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_scaffolds_a_plugins_folder_with_a_readme(mock_client_cls, mock_detect, tmp_path):
    """ENAB-05: the README names the two ways a plugin arrives (an installed package's entry point,
    a folder here), that turning one on is the user vouching for it, and where the example is."""
    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    text = (tmp_path / "plugins" / "README.md").read_text(encoding="utf-8")
    for phrase in ("`localharness.plugins` entry point", "plugins/<name>/",
                   "localharness plugins enable <name>", "examples/plugin-template", "vouching"):
        assert phrase in text, phrase


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_the_plugins_readme_names_both_install_forms(mock_client_cls, mock_detect, tmp_path):
    """QA-04: a `uv tool` install has no virtual environment, so `uv pip install <package>` fails
    there ("No virtual environment found"). Measured: `uv tool install --with <package>` adds a
    plugin to an existing install too, and each run replaces the install's plugins and extras with
    the ones it names (a re-run without `[web]` uninstalled the mobile extra's packages; one without a
    `--with` uninstalled that plugin) — so the README says to name them all again."""
    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    text = (tmp_path / "plugins" / "README.md").read_text(encoding="utf-8")
    for phrase in ("`uv tool install --with <package> localharness`", "`uv pip install <package>`",
                   "`'localharness[mobile]'`", "every plugin you keep"):
        assert phrase in text, phrase


@pytest.mark.parametrize("flags, rewritten", [(["--force"], True), ([], False)], ids=["force", "kept"])
@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_reinit_keeps_an_edited_plugins_readme(mock_client_cls, mock_detect, flags, rewritten, tmp_path):
    """A --force re-init rewrites config.yaml and a plain one keeps it — neither touches a plugins
    README the user edited."""
    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client
    assert runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"]).exit_code == 0
    readme, config = tmp_path / "plugins" / "README.md", tmp_path / "config.yaml"
    readme.write_text("# my own notes\n", encoding="utf-8")
    config.write_text("version: '1'\nprovider:\n  provider_type: ollama\n  base_url: http://original/v1\n"
                      "  default_model: old-model\n", encoding="utf-8")

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), *flags])

    assert result.exit_code == 0, result.output
    assert ("old-model" not in config.read_text()) is rewritten
    assert readme.read_text(encoding="utf-8") == "# my own notes\n"


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_stamps_current_defaults_revision(mock_client_cls, mock_detect, tmp_path):
    """A freshly-init'd config is born stamped at the current defaults revision, so the first
    `start` never spuriously migrates AND a later deliberate removal of a default is respected
    (removal-respect only holds for configs stamped current at birth)."""
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION
    from localharness.config.migrate import plan

    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    import yaml

    data = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert data["org"]["permissions"]["defaults_revision"] == CURRENT_DEFAULTS_REVISION
    # already current → auto-migration is a no-op on a fresh install
    assert plan(data) is None


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_stamps_current_init_nulls_revision(mock_client_cls, mock_detect, tmp_path):
    """A fresh config is born at the current init-nulls stamp, so the one-shot step that nulls
    init's old numbers never runs on it, and the two context sizes dump as null."""
    from localharness.config.defaults import CURRENT_INIT_NULLS_REVISION
    from localharness.config.migrate import plan

    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    import yaml

    data = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert data["org"]["permissions"]["init_nulls_revision"] == CURRENT_INIT_NULLS_REVISION
    assert data["org"]["context"]["max_tool_output_chars"] is None
    assert data["org"]["context"]["tool_result_evict_threshold_chars"] is None
    assert plan(data) is None


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_writes_local_decode_timeout(mock_client_cls, mock_detect, tmp_path):
    """Written config uses the 600s local-decode timeout, not the old too-tight 300s
    (a 4096-token completion at ~10 tok/s is ~410s)."""
    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    content = (tmp_path / "config.yaml").read_text()
    assert "timeout_seconds: 600" in content


@patch("localharness.cli.init_cmd.detect_provider")
def test_init_no_server(mock_detect, tmp_path):
    """detect_provider returning found=False -> exit code 1, error message."""
    mock_detect.return_value = _make_detector_result(found=False, models=[])

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 1
    combined = (result.output or "") + (result.stderr or "")
    assert "No local LLM detected" in combined


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_existing_config_no_force(mock_client_cls, mock_detect, tmp_path):
    """config.yaml exists, --force not set, no terminal -> kept as it is (exit 0), never probed."""
    # Create existing config
    config_file = tmp_path / "config.yaml"
    original_content = "version: '1'\nprovider:\n  base_url: http://original\n  provider_type: ollama\n  default_model: old-model\n"
    config_file.write_text(original_content)

    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "Kept" in result.output
    assert config_file.read_text() == original_content
    mock_detect.assert_not_called()  # a kept config is not probed


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_force_flag(mock_client_cls, mock_detect, tmp_path):
    """config.yaml exists, --force set -> config overwritten without prompt."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("version: '1'\nold: true\n")

    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    content = config_file.read_text()
    assert "old: true" not in content
    assert "test-model" in content


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_shows_tool_call_mode(mock_client_cls, mock_detect, tmp_path):
    """detect_capabilities returning native -> output contains 'Tool calling: native'."""
    mock_detect.return_value = _make_detector_result()
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result("native"))
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    assert "Tool calling: native" in result.output


@patch("localharness.cli.init_cmd.LLMClient")
def test_init_endpoint_override(mock_client_cls, tmp_path):
    """--endpoint and --model set -> skips probe, writes endpoint directly."""
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(
        app,
        ["init", "--config-dir", str(tmp_path), "--force",
         "--endpoint", "http://localhost:9999/v1", "--model", "custom-model"],
    )
    assert result.exit_code == 0, result.output
    config_file = tmp_path / "config.yaml"
    content = config_file.read_text()
    assert "9999" in content
    assert "custom-model" in content


# ---------------------------------------------------------------------------
# --endpoint: an unreachable endpoint must NOT report success or write a config
# ---------------------------------------------------------------------------

@patch("localharness.cli.init_cmd.LLMClient")
def test_init_endpoint_unreachable_errors_and_writes_nothing(mock_client_cls, tmp_path):
    """A probe that never reached the server proves nothing about tool calling: init used to print
    '⚠ XML fallback' + '✓ LocalHarness configured' and persist supports_function_calling: false for
    a dead port. It must fail non-zero, name the cause, and leave no config behind."""
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result(
        "xml",
        server_reached=False,
        probe_error="inference endpoint 127.0.0.1:1 unreachable (TCP connect failed)",
    ))
    mock_client_cls.return_value = mock_client

    result = runner.invoke(
        app,
        ["init", "--config-dir", str(tmp_path), "--force",
         "--endpoint", "http://127.0.0.1:1/v1", "--model", "fake-model"],
    )
    assert result.exit_code != 0, result.output
    assert "LocalHarness configured" not in result.output
    assert "TCP connect failed" in result.output, "the message must name the concrete cause"
    assert not (tmp_path / "config.yaml").exists(), "no config may be written for a dead endpoint"


@patch("localharness.cli.init_cmd.LLMClient")
def test_init_endpoint_persists_detected_runtime(mock_client_cls, tmp_path, monkeypatch):
    """--endpoint used to hardcode provider_type: unknown, which skips exact GGUF token counting
    for Ollama/LM Studio. The identified runtime must reach config.yaml."""
    import localharness.cli.init_cmd as init_cmd
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client
    monkeypatch.setattr(init_cmd, "_identify_endpoint_provider", lambda *_: "ollama")

    result = runner.invoke(
        app,
        ["init", "--config-dir", str(tmp_path), "--force",
         "--endpoint", "http://ollama-host:11434/v1", "--model", "llama3"],
    )
    assert result.exit_code == 0, result.output
    assert "provider_type: ollama" in (tmp_path / "config.yaml").read_text()


@patch("localharness.cli.init_cmd.LLMClient")
def test_init_endpoint_says_so_when_runtime_unidentified(mock_client_cls, tmp_path):
    """"unknown" is a real degradation (approximate token counting) — init must say it out loud
    instead of recording it silently. The autouse fixture stubs identification to 'unknown'."""
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(
        app,
        ["init", "--config-dir", str(tmp_path), "--force",
         "--endpoint", "http://somewhere:9000/v1", "--model", "m"],
    )
    assert result.exit_code == 0, result.output
    assert "Could not identify the runtime" in result.output
    assert "provider_type: unknown" in (tmp_path / "config.yaml").read_text()


# --- _identify_endpoint_provider: the detector's shape rules, reused ------------------------

class _IdResp:
    def __init__(self, payload, headers=None):
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload


def test_identify_endpoint_provider_ollama_native_api(monkeypatch):
    """Ollama's /v1/models is a plain OpenAI list (indistinguishable from vLLM) — its native
    /api/tags is what identifies it, so a non-standard port still classifies correctly."""
    import httpx

    def _get(url, **kw):
        if url.endswith("/api/tags"):
            return _IdResp({"models": [{"name": "llama3"}]})
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", _get)
    assert _real_identify_provider("http://ollama-host:12345/v1") == "ollama"


def test_identify_endpoint_provider_llamacpp_owned_by(monkeypatch):
    """llama.cpp self-identifies via owned_by in /v1/models (detector shape rule, reused)."""
    import httpx

    def _get(url, **kw):
        if url.endswith("/models"):
            return _IdResp({"data": [{"id": "q", "owned_by": "llamacpp"}]})
        raise httpx.ConnectError("no native api here")

    monkeypatch.setattr(httpx, "get", _get)
    assert _real_identify_provider("http://host:9999/v1") == "llamacpp"


def test_identify_endpoint_provider_unknown_when_probes_fail(monkeypatch):
    """A silent/unreachable endpoint falls back to 'unknown' — never a guess."""
    import httpx

    def _boom(*a, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", _boom)
    assert _real_identify_provider("http://host:9999/v1") == "unknown"


# ---------------------------------------------------------------------------
# #118: --endpoint without --model asks the server before refusing
# ---------------------------------------------------------------------------

def _models_payload(*ids: str):
    return {"object": "list", "data": [{"id": i, "object": "model"} for i in ids]}


def _flat(result) -> str:
    """Rich wraps at 80 cols — normalize whitespace so a phrase assertion survives the wrap."""
    return " ".join(((result.output or "") + (result.stderr or "")).split())


def test_list_endpoint_models_parses_ids(monkeypatch):
    """#118: the /v1/models listing is the source for auto-selection — parse its ids."""
    import httpx
    from localharness.cli import init_cmd

    class _Resp:
        def json(self):
            return _models_payload("a/b-awq", "c/d-fp8")

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())
    assert init_cmd._list_endpoint_models("http://host:9999/v1") == ["a/b-awq", "c/d-fp8"]


def test_list_endpoint_models_none_when_unreachable(monkeypatch):
    """An unreadable listing is None ("couldn't ask"), NOT [] ("serves nothing")."""
    import httpx
    from localharness.cli import init_cmd

    def _boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", _boom)
    assert init_cmd._list_endpoint_models("http://host:9999/v1") is None


@patch("localharness.cli.init_cmd.LLMClient")
def test_init_endpoint_auto_selects_sole_served_model(mock_client_cls, tmp_path, monkeypatch):
    """#118: exactly one model served -> nothing to disambiguate. init selects it, says so,
    and writes it to config instead of erroring out with '--model is required'."""
    import httpx
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    class _Resp:
        def json(self):
            return _models_payload("solo-model")

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())

    result = runner.invoke(
        app,
        ["init", "--config-dir", str(tmp_path), "--force", "--endpoint", "http://h:9/v1"],
    )
    assert result.exit_code == 0, result.output
    assert "the only model served" in _flat(result)
    content = (tmp_path / "config.yaml").read_text()
    assert "solo-model" in content, "the auto-selected model must reach config.yaml"


@patch("localharness.cli.init_cmd.LLMClient")
def test_init_endpoint_lists_served_ids_when_ambiguous(mock_client_cls, tmp_path, monkeypatch):
    """#118: several models -> keep the error, but name the ids and where they came from,
    so the user knows what to pass to --model."""
    import httpx
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    class _Resp:
        def json(self):
            return _models_payload("model-a", "model-b")

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())

    result = runner.invoke(
        app,
        ["init", "--config-dir", str(tmp_path), "--force", "--endpoint", "http://h:9/v1"],
    )
    assert result.exit_code == 1, result.output
    flat = _flat(result)
    assert "--model is required" in flat
    assert "model-a" in flat and "model-b" in flat, "the served ids must be listed"
    assert "/models" in flat, "the message must say where the list came from"
    assert not (tmp_path / "config.yaml").exists()


@patch("localharness.cli.init_cmd.LLMClient")
def test_init_endpoint_no_models_served_says_so(mock_client_cls, tmp_path, monkeypatch):
    """#118: a reachable endpoint serving NOTHING is a different failure from an unreadable
    one — say the listing is empty rather than claiming we couldn't read it."""
    import httpx
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    class _Resp:
        def json(self):
            return _models_payload()

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())

    result = runner.invoke(
        app,
        ["init", "--config-dir", str(tmp_path), "--force", "--endpoint", "http://h:9/v1"],
    )
    assert result.exit_code == 1, result.output
    assert "lists no models" in _flat(result)
    assert not (tmp_path / "config.yaml").exists()


@patch("localharness.cli.init_cmd.LLMClient")
def test_init_endpoint_no_model_unreachable_keeps_honest_failure(mock_client_cls, tmp_path, monkeypatch):
    """#118 must not paper over a dead endpoint: an unreadable listing still errors,
    says it couldn't be read, and writes no config."""
    import httpx
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    def _boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", _boom)

    result = runner.invoke(
        app,
        ["init", "--config-dir", str(tmp_path), "--force", "--endpoint", "http://127.0.0.1:1/v1"],
    )
    assert result.exit_code == 1, result.output
    flat = _flat(result)
    assert "--model is required" in flat and "could not be read" in flat
    assert not (tmp_path / "config.yaml").exists()


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_lmstudio_fits_loaded_context(mock_client_cls, mock_detect, tmp_path, monkeypatch):
    """Issue #13a: LM Studio init fits the budget to the loaded model's loaded_context_length
    (16384), not its max_context_length (32768). #145: the window is written verbatim — the
    reply reserve is taken at runtime, so subtracting it here too would reserve it twice."""
    import httpx
    mock_detect.return_value = DetectorResult(
        found=True, provider_type="lmstudio", base_url="http://localhost:1234/v1",
        models=["qwen"], suggested_model="qwen", probe_duration_ms=1.0,
    )
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    class _Resp:
        def json(self):
            return {"object": "list", "data": [
                {"id": "qwen", "state": "loaded", "max_context_length": 32768, "loaded_context_length": 16384},
            ]}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp())

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    content = (tmp_path / "config.yaml").read_text()
    assert "max_context_tokens: 16384" in content


@patch("localharness.cli.init_cmd.detect_provider")
@patch("localharness.cli.init_cmd.LLMClient")
def test_init_ollama_prints_window_guidance(mock_client_cls, mock_detect, tmp_path):
    """Issue #13b: Ollama's served window isn't discoverable — init surfaces
    OLLAMA_CONTEXT_LENGTH guidance instead of silently keeping the default budget."""
    mock_detect.return_value = _make_detector_result()  # provider_type="ollama"
    mock_client = MagicMock()
    mock_client.detect_capabilities = AsyncMock(return_value=_make_capability_result())
    mock_client_cls.return_value = mock_client

    result = runner.invoke(app, ["init", "--config-dir", str(tmp_path), "--force"])
    assert result.exit_code == 0, result.output
    assert "OLLAMA_CONTEXT_LENGTH" in result.output


# WR-06: init writes the phase-8 defaults only where they differ, so they keep following the
# shipped defaults instead of reading as the operator's choice.

_WR06_PROVIDER = {"provider_type": "ollama", "base_url": "http://localhost:11434",
                  "default_model": "m"}


def test_init_does_not_write_the_child_ceilings_shares_or_knob_as_chosen(tmp_path):
    import yaml

    from localharness.cli.init_cmd import _write_harness
    from localharness.config.loader import ConfigLoader
    from localharness.config.models import ChildrenBudgetConfig, HarnessConfig

    _write_harness(tmp_path, HarnessConfig.model_validate(
        {"version": "1", "provider": _WR06_PROVIDER}), True)

    data = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert "children_budget" not in data["org"]
    assert "unattended_max_actions" not in (data.get("channels") or {})
    loaded = ConfigLoader(config_dir=tmp_path).load_harness()
    assert loaded.org.children_budget == ChildrenBudgetConfig()
    assert loaded.channels.unattended_max_actions == 100


def test_init_keeps_a_child_ceiling_share_or_knob_that_differs(tmp_path):
    import yaml

    from localharness.cli.init_cmd import _write_harness
    from localharness.config.models import HarnessConfig

    _write_harness(tmp_path, HarnessConfig.model_validate({
        "version": "1", "provider": _WR06_PROVIDER,
        "org": {"children_budget": {"explore": {"actions": 4}, "review_share": 0.4}},
        "channels": {"unattended_max_actions": 40}}), True)

    data = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert data["org"]["children_budget"] == {"explore": {"actions": 4, "minutes": 3.0},
                                              "review_share": 0.4}
    assert data["channels"]["unattended_max_actions"] == 40


def test_init_rewrites_a_config_that_is_itself_a_link_through_the_link(tmp_path):
    from localharness.cli.init_cmd import _write_harness
    from localharness.config.models import HarnessConfig

    kept = tmp_path / "dotfiles" / "config.yaml"
    kept.parent.mkdir()
    kept.write_text("old: 1\n")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.yaml").symlink_to(kept)

    _write_harness(tmp_path / "config", HarnessConfig.model_validate(
        {"version": "1", "provider": _WR06_PROVIDER}), True)

    assert (tmp_path / "config" / "config.yaml").is_symlink()
    assert "provider_type: ollama" in kept.read_text(encoding="utf-8")


# IN-04: a re-init before the first upgraded start still clears init's values from old agent files.


def _old_agent(config_dir):
    import yaml

    path = config_dir / "agents" / "scout.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"name": "scout", "role": "r", "permissions": {
        "budget": {"max_actions": 100}, "allow_patterns": []}}), encoding="utf-8")
    return path


def _old_config(config_dir, stamp):
    import yaml

    perms = {} if stamp is None else {"init_nulls_revision": stamp}
    (config_dir / "config.yaml").write_text(yaml.safe_dump({
        "version": "1", "provider": _WR06_PROVIDER, "org": {"permissions": perms}}), encoding="utf-8")


def test_a_reinit_over_an_unmigrated_install_clears_inits_values_in_old_agent_files(tmp_path):
    import yaml

    from localharness.cli.init_cmd import _write_harness
    from localharness.config.defaults import CURRENT_INIT_NULLS_REVISION
    from localharness.config.migrate import BACKUP_INFIX
    from localharness.config.models import HarnessConfig, OrgConfig, PermissionConfig

    _old_config(tmp_path, None)
    agent = _old_agent(tmp_path)
    _write_harness(tmp_path, HarnessConfig.model_validate({
        "version": "1", "provider": _WR06_PROVIDER,
        "org": OrgConfig(permissions=PermissionConfig(
            init_nulls_revision=CURRENT_INIT_NULLS_REVISION)).model_dump()}), True, force=True)

    data = yaml.safe_load(agent.read_text(encoding="utf-8"))
    assert data["permissions"]["budget"]["max_actions"] is None
    assert data["permissions"]["allow_patterns"] == []  # only init's values: migrate owns the rest
    assert len(list(agent.parent.glob(f"scout.yaml{BACKUP_INFIX}*"))) == 1


def test_a_reinit_over_a_migrated_install_leaves_agent_files_alone(tmp_path):
    from localharness.cli.init_cmd import _write_harness
    from localharness.config.defaults import CURRENT_INIT_NULLS_REVISION
    from localharness.config.models import HarnessConfig

    _old_config(tmp_path, CURRENT_INIT_NULLS_REVISION)
    agent = _old_agent(tmp_path)
    before = agent.read_bytes()
    _write_harness(tmp_path, HarnessConfig.model_validate(
        {"version": "1", "provider": _WR06_PROVIDER}), True, force=True)
    assert agent.read_bytes() == before  # a hand-set 100 after the step ran is the person's


# WR-21: an agent file init cannot write is passed over with a notice, never a traceback.


@pytest.mark.skipif(hasattr(__import__("os"), "geteuid") and __import__("os").geteuid() == 0,
                    reason="root writes a read-only file")
def test_a_reinit_over_a_read_only_agent_file_warns_and_records_it_as_owed(tmp_path):
    import io

    import yaml
    from rich.console import Console

    from localharness.cli import init_cmd
    from localharness.config import migrate
    from localharness.config.defaults import CURRENT_INIT_NULLS_REVISION
    from localharness.config.models import HarnessConfig, OrgConfig, PermissionConfig

    _old_config(tmp_path, None)
    agent = _old_agent(tmp_path)
    agent.chmod(0o444)
    before = agent.read_bytes()
    out = io.StringIO()
    original_console = init_cmd.console
    init_cmd.console = Console(file=out, width=400)
    try:
        init_cmd._write_harness(tmp_path, HarnessConfig.model_validate({
            "version": "1", "provider": _WR06_PROVIDER,
            "org": OrgConfig(permissions=PermissionConfig(
                init_nulls_revision=CURRENT_INIT_NULLS_REVISION)).model_dump()}), True, force=True)
    finally:
        init_cmd.console = original_console

    text = " ".join(out.getvalue().split())
    assert f"Could not update {agent}" in text and "config migrate" in text
    assert agent.read_bytes() == before
    assert list(agent.parent.glob(f"scout.yaml{migrate.BACKUP_INFIX}*")) == []
    written = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    # CR-30 changed this pin (it was `0`, "the step stays due", which re-armed the match over
    # config.yaml): init writes the stamp as current (D-25) and records the file as owed.
    assert written["org"]["permissions"]["init_nulls_revision"] == CURRENT_INIT_NULLS_REVISION
    assert migrate.read_init_nulls_pending(tmp_path) == ("agents/scout.yaml",)

    # A 100 the owner then sets in config.yaml is never matched, while the file stays locked...
    written["org"]["permissions"]["budget"]["max_actions"] = 100
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(written), encoding="utf-8")
    original, plan = migrate.load_plan(tmp_path / "config.yaml")
    assert plan is not None and plan.nulled == () and not plan.init_nulls_due

    # ...and the start-time migration retries the file once it can be written.
    agent.chmod(0o644)
    original, plan = migrate.load_plan(tmp_path / "config.yaml")
    assert plan is not None and [s.path for s in plan.sidecars] == [agent]
    migrate.apply(tmp_path / "config.yaml", original, plan)
    assert yaml.safe_load(agent.read_text(encoding="utf-8"))["permissions"]["budget"]["max_actions"] is None
    on_disk = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert on_disk["org"]["permissions"]["budget"]["max_actions"] == 100
    assert migrate.read_init_nulls_pending(tmp_path) == ()
