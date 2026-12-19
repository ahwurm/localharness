"""The critic harness's table: the limits, the review levels and the line."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from localharness.config.models import ChildBudget
from localharness.orchestrator.task_flow.limits import (
    CRITICS_AT_FLOOR, FLOORS, LIMITS, REVIEW_LEVELS, Limit, Limits, at_max, limited, panel_critics, pass_line,
    printed_bound, review_label, review_level)


def within(low, value, high) -> bool:
    if isinstance(value, ChildBudget):
        return all(getattr(low, f) <= getattr(value, f) <= getattr(high, f) for f in ("actions", "minutes"))
    return low <= value <= high


def test_every_limit_row_orders_floor_default_ceiling():
    assert all(within(row.floor, row.default, row.ceiling) for row in LIMITS.values())
    assert set(LIMITS) == {"critic", "additions", "revisions.reply"}


def test_floors_are_jtbd_big_picture_and_spec_compliance():
    assert FLOORS == {"reply": ("jtbd",), "open": ("big-picture",), "check": ("spec-compliance",)}
    assert LIMITS["revisions.reply"] == Limit(0, 1, 10)


def test_limit_budgets_are_the_shipped_numbers():
    limits, _ = limited()
    assert (LIMITS["critic"].floor.actions, LIMITS["critic"].floor.minutes) == (3, 1)
    assert (LIMITS["critic"].default, LIMITS["critic"].ceiling) == (ChildBudget(actions=24, minutes=10),) * 2
    assert CRITICS_AT_FLOOR == frozenset()
    assert all(limits.critic(n) == LIMITS["critic"].default for n in ("jtbd", "answer", "factual"))
    assert (LIMITS["additions"].floor, LIMITS["additions"].ceiling) == (0, 3)


def test_review_labels_and_levels_derive_from_the_row_and_round_trip():
    row = LIMITS["revisions.reply"]
    assert REVIEW_LEVELS == ("off", "1", "2", "3", "max")
    assert [review_label(n) for n in (row.floor, 1, 2, 3, row.ceiling)] == list(REVIEW_LEVELS)
    assert [review_level(t) for t in REVIEW_LEVELS] == [row.floor, 1, 2, 3, row.ceiling]
    assert [review_level(t) for t in ("", "bogus", "-1", "11", "1.5", "²")] == [None] * 6


def test_the_line_is_seven_and_eight_at_max_and_review_label_asks_the_same_definition():
    row = LIMITS["revisions.reply"]
    assert [pass_line(n) for n in (row.floor, 1, 2, 3, row.ceiling - 1, row.ceiling)] == [7] * 5 + [8]
    assert [at_max(n) for n in (row.floor, 1, row.ceiling - 1, row.ceiling)] == [False, False, False, True]
    assert all((review_label(n) == "max") == at_max(n) for n in range(row.floor, row.ceiling + 1))


def test_printed_bound_rounds_down_and_never_promises_more_than_the_remainder():
    assert printed_bound(25, 600) == 10
    assert printed_bound(13, 13 * 60) == 13
    assert printed_bound(25, 9.9 * 60) == 9
    assert printed_bound(25) == 25
    assert printed_bound(1.5) == 1
    assert isinstance(printed_bound(25, 600), int)


def test_limited_without_a_config_or_with_every_field_unset_gives_the_defaults():
    unset = SimpleNamespace(panels=None, revisions=None, critics=None)
    for cfg in (None, unset):
        limits, notes = limited(cfg)
        assert notes == ()
        assert limits.review_level == 1
        assert limits.additions == {} and limits.critics == {}


def test_limits_is_frozen_and_holds_no_revisions_dict():
    limits = limited()[0]
    assert not hasattr(limits, "revisions")
    with pytest.raises(dataclasses.FrozenInstanceError):
        limits.review_level = 2
    assert [f.name for f in dataclasses.fields(Limits)] == ["additions", "critics", "review_level"]


def test_limited_raises_a_critic_budget_below_the_floor_and_cannot_lower_it():
    limits, notes = limited(SimpleNamespace(critics={"answer": ChildBudget(actions=1, minutes=0.5)}))
    assert (limits.critic("answer").actions, limits.critic("answer").minutes) == (3, 1)
    assert len(notes) == 1


def test_limited_reply_revisions_clamp_to_the_ceiling_and_a_boundary_with_none_is_dropped():
    limits, notes = limited(SimpleNamespace(revisions={"plan": 2, "reply": 11}))
    assert limits.review_level == LIMITS["revisions.reply"].ceiling == 10
    assert len(notes) == 2 and "task_flow.revisions.plan: has no revisions to configure; dropped" in notes


def test_limited_reply_revisions_one_past_the_ceiling_and_one_below_the_floor_clamp():
    assert limited(SimpleNamespace(revisions={"reply": 11}))[0].review_level == 10
    assert limited(SimpleNamespace(revisions={"reply": 10}))[1] == ()
    assert limited(SimpleNamespace(revisions={"reply": -1}))[0].review_level == 0
    assert limited(SimpleNamespace(revisions={"reply": 0}))[0].review_level == 0


def test_limited_keeps_three_panel_additions_and_names_the_fourth():
    limits, notes = limited(SimpleNamespace(panels={"reply": ["security", "spec-compliance", "factual", "parsimony"]}))
    assert limits.additions["reply"] == ("security", "spec-compliance", "factual")
    assert len(notes) == 1 and "parsimony" in notes[0]


def test_limited_drops_an_addition_in_the_floor_or_with_a_bad_name_and_notes_each():
    limits, notes = limited(SimpleNamespace(panels={"check": ["spec-compliance", "Bad Name", "security"], "nowhere": ["x"]}))
    assert limits.additions == {"check": ("security",)}
    assert len(notes) == 3 and "task_flow.panels.nowhere: is not a boundary; dropped" in notes


def test_limited_keeps_an_addition_on_a_boundary_of_the_floors_and_drops_a_name_for_none():
    limits, notes = limited(SimpleNamespace(panels={"check": ["security"], "plan": ["security"]}))
    assert limits.additions == {"check": ("security",)}
    assert notes == ("task_flow.panels.plan: is not a boundary; dropped",)


def test_limited_known_names_drop_an_addition_and_a_critic_budget_outside_them():
    cfg = SimpleNamespace(panels={"check": ["security", "ghost"]}, critics={"ghost": ChildBudget(actions=5, minutes=2)})
    limits, notes = limited(cfg, known=frozenset({"security"}))
    assert limits.additions["check"] == ("security",) and limits.critics == {}
    assert len(notes) == 2


def test_panel_critics_are_the_floor_then_the_sensed_then_the_additions_without_duplicates():
    limits, _ = limited(SimpleNamespace(panels={"reply": ["security", "factual"]}))
    assert panel_critics("reply", limits, sensed=("factual",)) == ("jtbd", "factual", "security")
    assert panel_critics("reply", limited()[0]) == ("jtbd",)


def test_panel_critics_with_an_empty_configured_panel_still_yield_the_floor():
    limits, _ = limited(SimpleNamespace(panels={"reply": [], "check": []}))
    assert panel_critics("reply", limits) == ("jtbd",)
    assert panel_critics("check", limits) == FLOORS["check"]


def test_panel_critics_give_the_open_and_the_check_floors_and_a_check_addition():
    limits, _ = limited(SimpleNamespace(panels={"check": ["security"]}))
    assert panel_critics("open", limits) == ("big-picture",)
    assert panel_critics("check", limited()[0]) == ("spec-compliance",)
    assert panel_critics("check", limits) == ("spec-compliance", "security")
