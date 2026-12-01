"""An external plugin's skills: a last origin of their own, outside the caps, never shadowing an existing skill."""
from __future__ import annotations

from pathlib import Path

import pytest

from localharness.config import skills
from localharness.config.skills import BUNDLED_NAME, CAP_PLUGIN, CAP_TOTAL, SHADOWED, SkillSet, skip_line


@pytest.fixture(autouse=True)
def _bundled(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PACKAGE_DIR", tmp_path / "pkg")


@pytest.fixture
def cfg(tmp_path):
    return tmp_path / "cfg"


@pytest.fixture
def proj(tmp_path):
    root = tmp_path / "proj"
    (root / ".localharness").mkdir(parents=True)
    return root


def _skill(origin_dir, entry):
    path = origin_dir / entry / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {entry}\ndescription: Use {entry} when asked.\n---\nBody of {entry}.\n")
    return path


def _plugin(tmp_path: Path, name: str, names) -> tuple[Path, dict[str, Path]]:
    """A plugin's derived skills folder and its installed copy's skill folders."""
    derived, installed = tmp_path / f"{name}.derived" / "skills", tmp_path / "installed" / name
    sources = {}
    for entry in names:
        _skill(derived, entry)
        sources[entry] = installed / "skills" / entry
        sources[entry].mkdir(parents=True)
    return derived, sources


def _reasons(found: SkillSet) -> list[str]:
    return [skip_line(s) for s in found.skipped]


def test_plugin_skill_never_shadows_project_or_core(tmp_path, cfg, proj):
    _skill(proj / ".localharness" / "skills", "review")
    _skill(cfg / "skills", "notes")
    _skill(tmp_path / "pkg" / "assets" / "skills", "core-one")
    names = ["review", "notes", "core-one", "fresh"]
    plugins = {"demo": _plugin(tmp_path, "demo", names), "zeta": _plugin(tmp_path, "zeta", ["fresh"])}

    found = SkillSet.discover(cfg, proj, plugins=plugins)

    assert found.find("review").origin == "project"
    assert found.find("notes").origin == "machine"
    assert found.find("core-one").origin == "bundled"
    assert found.find("fresh").plugin == "demo"
    shadowed = [s for s in found.skipped if s.reason.startswith("'") and "is shadowed by" in s.reason]
    assert sorted(s.path.parts[-3:] for s in shadowed) == sorted(
        [("demo.derived", "skills", "review"), ("demo.derived", "skills", "notes"), ("zeta.derived", "skills", "fresh")])
    assert all(s.fix == SHADOWED[1] for s in shadowed)
    (bundled,) = [s for s in found.skipped if s.fix == BUNDLED_NAME[1]]
    assert bundled.path.parts[-3:] == ("demo.derived", "skills", "core-one")


def test_plugin_skills_sit_outside_the_caps(tmp_path, cfg):
    for i in range(64):
        _skill(cfg / "skills", f"own-{i:02d}")
    over = _plugin(tmp_path, "big", [f"b{i:03d}" for i in range(401)])
    found = SkillSet.discover(cfg, None, plugins={"gsd": _plugin(tmp_path, "gsd", [f"g{i:02d}" for i in range(72)]), "big": over})

    assert sum(s.plugin == "gsd" for s in found.skills) == 72 and len(found.skills) == 64 + 72 + 400
    assert not any(CAP_TOTAL[1] in line for line in _reasons(found))
    (capped,) = [s for s in found.skipped if s.fix == CAP_PLUGIN[1]]
    assert capped.reason.endswith("is past the 400 skills kept for one plugin") and capped.path.name == "b400"

    wide = SkillSet.discover(cfg, None, plugins={"wide": _plugin(tmp_path, "wide", [f"w{i:03d}" for i in range(314)])})
    assert sum(s.plugin == "wide" for s in wide.skills) == 314

    d, sources = _plugin(tmp_path, "late", [])
    late = SkillSet.discover(cfg, None, plugins={"late": (d, sources)})
    _skill(d, "later")
    sources["later"] = tmp_path / "installed" / "late" / "skills" / "later"
    sources["later"].mkdir(parents=True)
    assert late.find("later").plugin == "late" and len(late.skills) == 65


def test_plugin_skill_records_are_untrusted_and_name_their_plugin(tmp_path, cfg):
    d, sources = _plugin(tmp_path, "demo", ["alpha", "beta"])
    found = SkillSet.discover(cfg, None, plugins={"demo": (d, sources)})

    assert [(s.origin, s.untrusted, s.plugin, s.source_dir) for s in found.skills] == [
        ("plugin", True, "demo", sources["alpha"]), ("plugin", True, "demo", sources["beta"])]

    bare = SkillSet.discover(cfg, None)
    bare.loaded.append("kept")
    bare.add_plugins(cfg, None, {"demo": (d, sources)})
    assert bare.skills == found.skills and bare.skipped == found.skipped and bare.origins == found.origins
    assert bare.loaded == ["kept"]


def test_a_plugin_skill_without_a_folder_in_the_installed_copy_is_skipped(tmp_path, cfg):
    d, sources = _plugin(tmp_path, "demo", ["real", "planted", "linked"])
    del sources["planted"]
    sources["linked"].rmdir()
    sources["linked"].symlink_to(tmp_path)

    found = SkillSet.discover(cfg, None, plugins={"demo": (d, sources)})

    assert [s.name for s in found.skills] == ["real"]
    assert sorted(s.path.name for s in found.skipped) == ["linked", "planted"]
    assert all(s.fix == "reinstall the plugin" for s in found.skipped)
    assert found.find("planted").fix == "reinstall the plugin"
