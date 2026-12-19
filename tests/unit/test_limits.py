"""The critic harness's table: the limits, the review levels and the line."""
from __future__ import annotations

from types import SimpleNamespace

from localharness.config.models import ChildBudget
from localharness.orchestrator.task_flow.limits import (
    CRITICS_AT_FLOOR, LIMITS, REVIEW_LEVELS, STAGES, Limit, at_max, limited, panel_critics, pass_line, printed_bound,
    review_label, review_level)


def within(low, value, high) -> bool:
    if isinstance(value, ChildBudget):
        return all(getattr(low, f) <= getattr(value, f) <= getattr(high, f) for f in ("actions", "minutes"))
    return low <= value <= high


def test_every_limit_row_orders_floor_default_ceiling():
    assert all(within(row.floor, row.default, row.ceiling) for row in LIMITS.values())
    assert {"critic", "executor", "explorer", "additions", "flow_cap_minutes"} <= set(LIMITS)


def test_revisions_limit_rows_derive_from_the_stage_table_with_the_ceiling_two_past_the_default():
    rows = {k.removeprefix("revisions."): v for k, v in LIMITS.items() if k.startswith("revisions.")}
    assert set(rows) == {b for b, row in STAGES.items() if row.revisions}
    assert all(r.floor == 0 and r.default == STAGES[b].revisions and r.ceiling == r.default + 2
               for b, r in rows.items() if b != "reply")
    assert LIMITS["revisions.reply"] == Limit(0, 1, 10)


def test_limit_budgets_are_the_shipped_numbers():
    limits, _ = limited()
    assert (LIMITS["critic"].floor.actions, LIMITS["critic"].floor.minutes) == (3, 1)
    assert (LIMITS["critic"].default, LIMITS["critic"].ceiling) == (ChildBudget(actions=24, minutes=10),) * 2
    assert CRITICS_AT_FLOOR == frozenset()
    assert all(limits.critic(n) == LIMITS["critic"].default for n in ("jtbd", "answer", "factual"))
    assert (limits.executor.actions, limits.executor.minutes) == (24, 25)
    assert (limits.explorer.actions, limits.explorer.minutes) == (12, 6)
    assert (LIMITS["executor"].ceiling.actions, LIMITS["executor"].ceiling.minutes) == (48, 40)
    assert (LIMITS["explorer"].ceiling.actions, LIMITS["explorer"].ceiling.minutes) == (24, 10)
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
    unset = SimpleNamespace(panels=None, revisions=None, critics=None, executor=None, explorer=None,
                            flow_cap_minutes=None)
    for cfg in (None, unset):
        limits, notes = limited(cfg)
        assert notes == ()
        assert limits.revisions == {b: row.revisions for b, row in STAGES.items() if row.revisions}
        assert limits.flow_cap_minutes == 180
        assert limits.additions == {} and limits.critics == {}


def test_limited_clamps_an_executor_budget_to_its_ceiling_with_one_note():
    limits, notes = limited(SimpleNamespace(executor=ChildBudget(actions=100, minutes=100)))
    assert (limits.executor.actions, limits.executor.minutes) == (48, 40)
    assert len(notes) == 1 and notes[0].startswith("task_flow.executor: ")


def test_limited_raises_a_critic_budget_below_the_floor_and_cannot_lower_it():
    limits, notes = limited(SimpleNamespace(critics={"answer": ChildBudget(actions=1, minutes=0.5)}))
    assert (limits.critic("answer").actions, limits.critic("answer").minutes) == (3, 1)
    assert len(notes) == 1


def test_limited_revisions_clamp_to_the_ceiling_and_drop_a_boundary_with_none():
    limits, notes = limited(SimpleNamespace(revisions={"plan": 9, "reply": 11, "research": 1}))
    assert all(limits.revisions[b] == LIMITS[f"revisions.{b}"].ceiling for b in ("plan", "reply"))
    assert len(notes) == 3 and any("research" in n and "dropped" in n for n in notes)


def test_limited_revisions_one_past_the_ceiling_and_one_below_the_floor_clamp():
    assert limited(SimpleNamespace(revisions={"plan": 6}))[0].revisions["plan"] == 5
    assert limited(SimpleNamespace(revisions={"plan": 5}))[1] == ()
    assert limited(SimpleNamespace(revisions={"plan": -1}))[0].revisions["plan"] == 0


def test_limited_keeps_three_panel_additions_and_names_the_fourth():
    limits, notes = limited(SimpleNamespace(panels={"reply": ["security", "spec-compliance", "factual", "parsimony"]}))
    assert limits.additions["reply"] == ("security", "spec-compliance", "factual")
    assert len(notes) == 1 and "parsimony" in notes[0]


def test_limited_drops_an_addition_in_the_floor_or_with_a_bad_name_and_notes_each():
    limits, notes = limited(SimpleNamespace(panels={"plan": ["jtbd", "Bad Name", "security"], "nowhere": ["x"]}))
    assert limits.additions == {"plan": ("security",)}
    assert len(notes) == 3


def test_limited_flow_cap_clamps_into_one_to_three_hundred_sixty():
    assert limited(SimpleNamespace(flow_cap_minutes=1000))[0].flow_cap_minutes == 360
    assert limited(SimpleNamespace(flow_cap_minutes=0))[0].flow_cap_minutes == 1
    assert limited(SimpleNamespace(flow_cap_minutes=90))[1] == ()


def test_limited_known_names_drop_an_addition_and_a_critic_budget_outside_them():
    cfg = SimpleNamespace(panels={"plan": ["security", "ghost"]}, critics={"ghost": ChildBudget(actions=5, minutes=2)})
    limits, notes = limited(cfg, known=frozenset({"security"}))
    assert limits.additions["plan"] == ("security",) and limits.critics == {}
    assert len(notes) == 2


def test_panel_critics_are_the_floor_then_the_sensed_then_the_additions_without_duplicates():
    limits, _ = limited(SimpleNamespace(panels={"reply": ["security", "factual"]}))
    assert panel_critics("reply", limits, sensed=("factual",)) == ("jtbd", "factual", "security")
    assert panel_critics("reply", limited()[0]) == ("jtbd",)


def test_panel_critics_with_an_empty_configured_panel_still_yield_the_floor():
    limits, _ = limited(SimpleNamespace(panels={"reply": [], "plan": []}))
    assert panel_critics("reply", limits) == ("jtbd",)
    assert panel_critics("plan", limits) == STAGES["plan"].floor
