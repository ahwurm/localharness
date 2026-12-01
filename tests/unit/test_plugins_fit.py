"""The one walk's conversion and fit report over a plugin written for another host."""
from __future__ import annotations

from pathlib import Path

import pytest

from localharness.config.skills import Skill, Skipped, check_text, read_skill
from localharness.plugins.external import Context, walk
from tests.external_plugin import make_plugin, skill_md

CTX = Context(skills={}, commands=frozenset(), servers=frozenset(), environ={})


def derive(found, tmp: Path) -> Path:
    for rel, data in found.converted:
        target = tmp / "derived" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return tmp / "derived"


def tree(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


def test_plugin_skill_with_other_folder_or_no_name_loads(tmp_path):
    root = make_plugin(tmp_path / "p", manifest={"skills": ["./a/b/foo"]}, files={
        "a/b/foo/SKILL.md": skill_md("bar"), "a/b/foo/run.sh": "echo",
        "skills/nameless/SKILL.md": skill_md(None)})
    before = tree(tmp_path)
    w = walk(root, CTX)
    assert tree(tmp_path) == before
    assert w.skills == ("nameless", "bar")
    assert w.skill_sources == (("nameless", "skills/nameless"), ("bar", "a/b/foo"))
    assert sorted(rel for rel, _ in w.converted) == ["skills/bar/SKILL.md", "skills/nameless/SKILL.md"]
    derived = derive(w, tmp_path)
    assert all(isinstance(read_skill(derived / "skills" / name, "plugin"), Skill) for name in ("bar", "nameless"))
    assert "name: nameless" in (derived / "skills/nameless/SKILL.md").read_text().splitlines()
    assert "name:" not in (root / "skills/nameless/SKILL.md").read_text()
    assert "skills (2): works." in w.lines


def test_a_folder_named_like_a_yaml_word_still_loads(tmp_path):
    root = make_plugin(tmp_path / "p", files={"skills/no/SKILL.md": skill_md(None)})
    w = walk(root, CTX)
    assert w.skills == ("no",)
    assert isinstance(read_skill(derive(w, tmp_path) / "skills" / "no", "plugin"), Skill)


def test_duplicate_or_invalid_skill_name_reported_once(tmp_path):
    root = make_plugin(tmp_path / "p", files={
        "skills/a/SKILL.md": skill_md("dup"), "skills/b/SKILL.md": skill_md("dup"),
        "skills/c/SKILL.md": skill_md("dup"), "skills/d/SKILL.md": skill_md("Bad_Name")})
    w = walk(root, CTX)
    assert [rel for rel, _ in w.converted] == ["skills/dup/SKILL.md"]
    assert w.skill_sources == (("dup", "skills/a"),)
    assert [line for line in w.lines if line.startswith("skill dup:")] == [
        "skill dup: will not run: another skill of this plugin has that name; the one in skills/a loads."]
    bad = [line for line in w.lines if line.startswith("skill Bad_Name: will not run: ")]
    assert len(bad) == 1
    assert "is not lowercase letters and digits joined by single hyphens" in bad[0] and "rename it" in bad[0]
    assert "skills (1): works." in w.lines


def test_no_skill_passing_says_so_and_a_later_dropped_copy_of_a_manifest_folder_is_not_a_duplicate(tmp_path):
    root = make_plugin(tmp_path / "p", manifest={"skills": ["./skills/x"]}, files={"skills/x/SKILL.md": skill_md("Nope")})
    w = walk(root, CTX)
    assert w.lines[0] == "skills (0): none will load; the lines below say why."
    assert len([line for line in w.lines if line.startswith("skill ")]) == 1
    both = make_plugin(tmp_path / "q", manifest={"skills": ["./skills/x"]}, files={"skills/x/SKILL.md": skill_md("x")})
    assert walk(both, CTX).lines == ("skills (1): works.",)


@pytest.mark.parametrize("text", [
    skill_md("good"), "no frontmatter", skill_md("good", "|\n  one\n  two"), skill_md("Bad"),
    "---\nname: &a good\ndescription: &a d\n---\n",
])
def test_check_text_is_the_loaders_own_check(tmp_path, text):
    folder = tmp_path / "good"
    folder.mkdir()
    (folder / "SKILL.md").write_text(text, encoding="utf-8")
    disk = read_skill(folder, "machine")
    pure = check_text("machine", "good", text, folder / "SKILL.md", frozenset())
    if isinstance(disk, Skipped):
        assert (pure.reason, pure.fix) == (disk.reason, disk.fix)
    else:
        assert pure == disk
