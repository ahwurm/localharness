"""The readers of a task's spine: their roles, their briefs and their rows."""
from __future__ import annotations

from localharness.config.skills import SkillSet
from localharness.orchestrator.task_flow.limits import FLOORS
from localharness.orchestrator.task_flow.panel import critic_names, load_critic


def role(name):
    return load_critic(name).role


def test_spine_readers_big_picture_scores_what_the_spine_says_will_show_each_ask():
    text = role("big-picture")
    for sentence in (
        "You are the architect, reading the plan of a job: the spine in your brief and the person's typed turns.",
        "10 a result that would fail if the ask were not met, early in the work · 8 a real check, late · "
        "5 a check that could not fail, or none named · 2 the ask restated as something easier · 0 the ask is missing",
        "Three more items: what the person can try first, what this machine cannot check, and the likeliest way the whole plan fails.",
        "How jobs here have failed: written and never run; the first thing a person could try coming last; a check that could not "
        "fail; nobody who could see it looking; a bar lowered to get a pass; looking long after it stopped paying.",
        "Where the spine and the person's words differ, the person's win; say so.",
    ):
        assert sentence in text


def test_spine_readers_spec_compliance_scores_the_claim_and_the_spines_asks():
    text = role("spec-compliance")
    assert ("10 shown by a result that would have failed otherwise · 8 run once and it worked · "
            "5 written, never run, or the check could not have failed · 2 attempted, broken · 0 missing") in text
    assert "the claim, and the spine's asks" in text
    assert "the claim's own report" in text and "A file the spine named" in text and "nothing outside them changed" in text
    assert "the step's spec" not in text and "the step's own report" not in text and "the plan named" not in text


def test_spine_readers_jtbd_has_the_new_anchors_the_not_done_yet_line_and_the_spine_paragraph():
    text = role("jtbd")
    assert ("10 done and shown by a result that would have failed otherwise · 8 done and shown, small gaps · "
            "5 done but only said, or shown by a check that could not have failed, or half done · "
            "2 claimed against the results · 0 dropped without a word") in text
    assert "An ask the reply says is not done yet scores ? with what is left." in text
    assert ("When your brief holds a spine, it is the author's note of the job, and the person's typed turns outrank it; "
            "an ask they typed counts whether the spine holds it or not. An ask from the spine is an item when the reply says "
            "something about it. When the reply says the job is done, every ask in the spine is an item, and one the reply is "
            "silent about scores 0.") in text


def test_spine_readers_parsimony_is_in_no_floor_and_a_skill_can_still_name_it(tmp_path, monkeypatch):
    assert "parsimony" in critic_names() and not any("parsimony" in names for names in FLOORS.values())
    monkeypatch.setattr("localharness.config.skills.PACKAGE_DIR", tmp_path / "pkg")
    skill = tmp_path / "cfg" / "skills" / "a" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: a\ndescription: d\nreview: {critics: [parsimony, big-picture, spec-compliance]}\n---\nbody\n")
    found = SkillSet.discover(tmp_path / "cfg", None)
    assert found.skipped == () and [s.critics for s in found.skills] == [("parsimony", "big-picture", "spec-compliance")]
