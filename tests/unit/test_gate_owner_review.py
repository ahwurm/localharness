"""A tool that declares gate family `review` waits for the owner's own answer, in every mode, and is never parked."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from localharness.agent.card import CLASS_REASONS
from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import (
    AUTO_ASK_CLASSES,
    OWNER_REVIEW,
    OWNER_REVIEW_WAIT_S,
    review_wait_s,
    UNGRANTABLE_CLASSES,
    CardNotSent,
    Decision,
    GateSettings,
    PermissionRequest,
    ToolMeta,
    Verdict,
)
from localharness.agent.verdict import ASK_SEVERITY_ORDER, GateContext, evaluate
from localharness.config.grants import GrantStore
from localharness.core.bus import EventBus
from localharness.tools.base import GATE_FAMILIES

MODES = ("read-only", "guarded", "auto", "trusted", "unattended")
REVIEW = ToolMeta(gate_family="review", destructive=True)
CALL = "reader asks to move mail [3] to Done"
NO_ASKER = "This call needs the owner's approval and this session cannot ask."


def _gate(tmp_path: Path, mode: str, asker=None, **kw) -> PermissionGate:
    workspace = tmp_path / "project"
    workspace.mkdir(exist_ok=True)
    gate = PermissionGate(boundary=workspace, workspace=workspace, grants=GrantStore(tmp_path / "g.yaml"),
                          mode=mode, asker=asker, bus=EventBus(), **kw)
    gate._owner_answers = lambda: True
    return gate


async def _check(gate: PermissionGate, session: str = "s", **kw):
    return await gate.check("move_mail", {"n": 3}, REVIEW, agent_id="a", session_id=session,
                            review_line=CALL, **kw)


def _answering(kind: str, seen: list | None = None):
    async def asker(request: PermissionRequest) -> Decision:
        if seen is not None:
            seen.append(request)
        return Decision(kind=kind)
    return asker


def _ctx(tmp_path: Path, mode: str, **kw) -> GateContext:
    return GateContext(boundary=tmp_path, workspace=tmp_path, grants=lambda *_: None, mode=mode, **kw)


def test_review_is_a_declarable_family_and_its_class_is_in_every_table():
    assert "review" in GATE_FAMILIES
    assert OWNER_REVIEW in AUTO_ASK_CLASSES and OWNER_REVIEW in UNGRANTABLE_CLASSES
    assert OWNER_REVIEW in ASK_SEVERITY_ORDER and OWNER_REVIEW in CLASS_REASONS
    assert OWNER_REVIEW_WAIT_S == 1800


async def test_the_class_is_never_parked(tmp_path):
    gate = _gate(tmp_path, "unattended", _answering("allow_once"))
    assert (await _check(gate)).allowed
    assert not gate.pending


def test_the_wait_is_the_ask_timeout_when_positive_else_the_default():
    assert [review_wait_s(t) for t in (None, 0, -5, 90, 0.5)] == [OWNER_REVIEW_WAIT_S, OWNER_REVIEW_WAIT_S, OWNER_REVIEW_WAIT_S, 90, 1]


async def test_an_empty_session_id_shares_no_stop_between_runs(tmp_path):
    seen: list = []
    gate = _gate(tmp_path, "auto", _answering("reject_once", seen))
    await _check(gate, session="")
    assert (await _check(gate, session="")).reason.startswith("The owner did not approve")
    assert len(seen) == 2


@pytest.mark.parametrize("mode", [m for m in MODES if m != "read-only"])
@pytest.mark.parametrize("disposable", [False, True])
def test_a_review_call_is_an_ungrantable_ask_in_each_mode(tmp_path, mode, disposable):
    result = evaluate("move_mail", {"n": 3}, REVIEW, _ctx(tmp_path, mode, disposable=disposable), GateSettings())
    assert result.verdict is Verdict.ASK
    assert (result.request.klass, result.request.grantable) == (OWNER_REVIEW, False)


def test_a_stored_grant_for_the_class_covers_nothing(tmp_path):
    ctx = _ctx(tmp_path, "guarded")
    ctx = GateContext(**{**ctx.__dict__, "grants": lambda *_: object()})
    assert evaluate("move_mail", {"n": 3}, REVIEW, ctx, GateSettings()).verdict is Verdict.ASK


def test_read_only_denies_it(tmp_path):
    for meta in (REVIEW, ToolMeta(gate_family="review")):
        assert evaluate("move_mail", {}, meta, _ctx(tmp_path, "read-only"), GateSettings()).verdict is Verdict.DENY


@pytest.mark.parametrize("mode", [m for m in MODES if m != "read-only"])
async def test_with_an_asker_it_waits_for_the_answer_in_each_mode(tmp_path, mode):
    seen: list[PermissionRequest] = []
    gate = _gate(tmp_path, mode, _answering("allow_once", seen))
    outcome = await _check(gate)
    assert outcome.allowed and outcome.pending is None and gate.pending == {}
    assert seen[0].klass == OWNER_REVIEW and seen[0].grantable is False
    assert seen[0].card.call_line.endswith(f"{CALL} No answer within 30 minutes: not run, and no more are asked in this run.") and seen[0].card.held == CLASS_REASONS[OWNER_REVIEW][0]


@pytest.mark.parametrize("mode", [m for m in MODES if m != "read-only"])
async def test_with_no_asker_it_is_refused_at_once_with_the_tools_hint(tmp_path, mode):
    outcome = await _check(_gate(tmp_path, mode), review_hint="Turn the review off.")
    assert not outcome.allowed and outcome.reason == f"{NO_ASKER} Turn the review off."
    assert (await _check(_gate(tmp_path, mode))).reason == NO_ASKER


async def test_a_disposable_run_with_no_asker_refuses(tmp_path):
    assert (await _check(_gate(tmp_path, "unattended", disposable=True))).reason == NO_ASKER


async def test_a_channel_with_no_owner_for_the_class_is_refused_as_with_no_asker(tmp_path):
    seen: list = []
    gate = _gate(tmp_path, "guarded", _answering("allow_once", seen))
    gate._owner_answers = lambda: False
    assert (await _check(gate)).reason == NO_ASKER and seen == []


async def test_a_call_with_no_card_line_is_refused_unasked(tmp_path):
    seen: list = []
    gate = _gate(tmp_path, "auto", _answering("allow_once", seen))
    outcome = await gate.check("move_mail", {}, REVIEW, agent_id="a", session_id="s")
    assert not outcome.allowed and seen == []


async def test_an_allow_always_answer_writes_no_grant(tmp_path):
    gate = _gate(tmp_path, "guarded", _answering("allow_always"))
    assert (await _check(gate)).allowed
    assert not (tmp_path / "g.yaml").exists()


async def test_a_denial_is_told_and_stops_every_later_card_of_that_run(tmp_path):
    seen: list = []
    gate = _gate(tmp_path, "unattended", _answering("reject_once", seen))
    first = await _check(gate)
    assert first.reason == (f"The owner did not approve this call: {CALL}. It was not run. "
                            "Do not ask again for it; say in your reply that you proposed it.")
    again = await _check(gate)
    assert again.reason == "No more calls of this kind are asked of the owner in this run."
    assert len(seen) == 1
    await _check(gate, session="other")
    assert len(seen) == 2


async def test_an_unanswered_card_is_told_in_minutes_and_stops_the_run(tmp_path):
    async def silent(request):
        await asyncio.sleep(60)

    gate = _gate(tmp_path, "auto", silent, settings=GateSettings(ask_timeout_s=0.05))
    first = await _check(gate)
    assert first.reason == (f"The owner did not answer within 1 minutes, so this call was not run: {CALL}. "
                            "Do not ask again; say in your reply that it waits for the owner.")
    assert (await _check(gate)).reason == "No more calls of this kind are asked of the owner in this run."


async def test_the_wait_is_the_configured_timeout_else_thirty_minutes(tmp_path):
    waits: list[float | None] = []
    real = asyncio.wait_for

    async def spy(coro, timeout):
        waits.append(timeout)
        return await real(coro, timeout)

    import localharness.agent.gate as gate_mod
    gate_mod.asyncio.wait_for, saved = spy, gate_mod.asyncio.wait_for
    try:
        await _check(_gate(tmp_path, "auto", _answering("allow_once")))
        await _check(_gate(tmp_path, "auto", _answering("allow_once"), settings=GateSettings(ask_timeout_s=90)))
        await _check(_gate(tmp_path, "guarded", _answering("allow_once"), ask_holds_dialog=True))
    finally:
        gate_mod.asyncio.wait_for = saved
    assert waits == [OWNER_REVIEW_WAIT_S, 90, OWNER_REVIEW_WAIT_S]


async def test_a_card_that_cannot_be_sent_is_a_refusal_in_every_mode_and_stops_nothing(tmp_path):
    async def broken(request):
        raise CardNotSent

    for mode in ("guarded", "auto", "trusted", "unattended"):
        gate = _gate(tmp_path, mode, broken)
        outcome = await _check(gate)
        assert outcome.reason == (f"The owner could not be sent the card for this call, so it was not run: {CALL}. "
                                  "Do not ask again; say in your reply that it waits for the owner.")
        assert (await _check(gate)).reason == outcome.reason


async def test_a_call_line_with_braces_is_told_as_it_is(tmp_path):
    gate = _gate(tmp_path, "auto", _answering("reject_once"))
    outcome = await gate.check("move_mail", {}, REVIEW, agent_id="a", session_id="s", review_line="a {b} {minutes}")
    assert "a {b} {minutes}" in outcome.reason
