"""A remembered halving never applies to a record whose window its engine's own config fixes."""
from __future__ import annotations

from localharness.config.models import AutosenseConfig
from localharness.provider import lifecycle, speed_stats
from tests.unit.strata_fixture import private_group  # noqa: F401 — an autouse fixture
from tests.unit.test_launch_plan import SWIFT, _gguf_spec
from tests.unit.test_launch_remembered import _plan, _record, _remembered, _sense, box  # noqa: F401
from tests.unit.test_plan_launch_floor import _world
from tests.unit.test_strata_price import _spec as _strata_spec

AUTO = AutosenseConfig()


def _ledger(tmp_path):
    return speed_stats.default_speed_stats_path(tmp_path)


def _stale(spec, tmp_path) -> lifecycle.Sensed:
    rec = _record(spec, tmp_path, full_fit=65536, kv_cache_type=AUTO.kv_cache_type, draft_p_min=AUTO.draft_p_min)
    speed_stats.record_retry(_ledger(tmp_path), lifecycle.record_key(spec), full_fit=rec.full_fit, free_bytes=None,
                             dropped=(), binary=rec.binary, kv_cache_type=rec.kv_cache_type, draft_p_min=rec.draft_p_min)
    return lifecycle.sense_launch(spec, tmp_path, AUTO)


def _confirm(spec, tmp_path, plan) -> None:
    lifecycle.confirm_launch(tmp_path, lifecycle.record_key(spec), plan=plan)


def _recorded(spec, tmp_path):
    return speed_stats.last_retry(_ledger(tmp_path), lifecycle.record_key(spec))


def test_a_strata_record_with_a_stale_retry_plans_the_full_window_and_a_served_launch_clears_the_record(tmp_path, monkeypatch):
    _world(monkeypatch)
    spec = _strata_spec(tmp_path)
    sensed = _stale(spec, tmp_path)
    assert sensed.remembered is not None
    plan = _plan(spec, sensed, AUTO)
    assert plan.shape == "full" and plan.serve_kwargs["context"] == 65536
    _confirm(spec, tmp_path, plan)
    assert _recorded(spec, tmp_path) is None


def test_a_strata_load_death_retries_once_at_half_and_writes_no_record(tmp_path, monkeypatch):
    _world(monkeypatch)
    spec = _strata_spec(tmp_path)
    retry = _plan(spec, lifecycle.sense_launch(spec, tmp_path, AUTO), AUTO).retry()
    assert retry.shape == "retry" and retry.serve_kwargs["context"] == 32768 and retry.report.retried
    _confirm(spec, tmp_path, retry)
    assert _recorded(spec, tmp_path) is None


def test_a_llamacpp_record_with_the_same_stale_retry_still_plans_the_remembered_shape(tmp_path, box):  # noqa: F811
    spec = _gguf_spec(tmp_path, SWIFT)
    full = _plan(spec, _sense(spec, tmp_path))
    plan = _plan(spec, _remembered(spec, tmp_path, full_fit=full.full_fit))
    assert (plan.shape, plan.cause) == ("retry", "remembered")
