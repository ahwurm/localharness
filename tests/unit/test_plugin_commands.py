"""A plugin's commands load as skills with its folders filled in at conversion."""
from __future__ import annotations

import re

import pytest

from localharness.agent.context import ContentStore
from localharness.cli.skill_session import SkillSession
from localharness.config import skills
from localharness.config.skills import Skill, SkillSet, read_skill
from localharness.core.fence import TAG
from localharness.plugins.external import Context, walk
from localharness.tools.builtin.skill_tool import SkillTool
from tests.external_plugin import make_plugin, skill_md
from tests.unit.test_plugins_fit import CTX, derive


@pytest.fixture(autouse=True)
def _bundled(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "PACKAGE_DIR", tmp_path / "pkg")


def command_md(description: str = "Use when asked.", body: str = "Steps.") -> str:
    return f"---\ndescription: {description}\n---\n{body}\n"


def loaded(tmp_path, root, found):
    """The skills the way start loads them: the derived folder, and the installed folder each is tied to."""
    sources = {name: root / folder for name, folder in found.skill_sources}
    return SkillSet.discover(tmp_path / "cfg", None, plugins={"demo": (derive(found, tmp_path) / "skills", sources)})


def tool(found):
    return SkillTool(found, ContentStore(), result_cap=lambda: 12_288)


async def test_arguments_substituted_in_body_inside_fence(tmp_path):
    root = make_plugin(tmp_path / "p", files={"commands/plan.md": (
        "---\ndescription: Plan a phase.\n---\n"
        "Plan phase $ARGUMENTS with ${CLAUDE_PLUGIN_ROOT}/bin/tool and ${CLAUDE_SKILL_DIR}/notes.md.\n"
        "Keep $1, $ARGUMENTS[0] and !`git status` as written.\n@docs/guide.md\n")})
    found = loaded(tmp_path, root, walk(root, CTX))
    SkillSession(found).invoke(found.find("plan"), "2 --auto")

    result = await tool(found)._execute("plan")

    assert result.success
    opening, closing = f"<plugin-text {TAG}>", f"</plugin-text {TAG}>"
    inside = result.output.split(opening)[1].split(closing)[0]
    assert inside.splitlines()[1:] == [
        f"Plan phase 2 --auto with {root}/bin/tool and {root}/commands/notes.md.",
        "Keep $1, $ARGUMENTS[0] and !`git status` as written.", "@docs/guide.md"]
    assert "2 --auto" not in result.output.replace(inside, "")


async def test_skill_dir_and_the_skill_header_name_one_folder(tmp_path):
    root = make_plugin(tmp_path / "p", files={
        "skills/tool/SKILL.md": skill_md("tool").replace("Steps.", "Run ${CLAUDE_SKILL_DIR}/x."),
        "commands/go.md": command_md(body="Run ${CLAUDE_SKILL_DIR}/x.")})
    found = loaded(tmp_path, root, walk(root, CTX))
    for name, folder in (("tool", root / "skills" / "tool"), ("go", root / "commands")):
        output = (await tool(found)._execute(name)).output
        assert re.search(r"directory '([^']*)'", output)[1] == str(folder)
        assert f"Run {folder}/x." in output
        assert str(tmp_path / "derived") not in output


def test_commands_load_as_skills(tmp_path):
    ctx = Context(skills={}, commands=frozenset({"help"}), servers=frozenset(), environ={})
    root = make_plugin(tmp_path / "p", files={
        "skills/plan/SKILL.md": skill_md("plan"), "commands/plan.md": command_md(),
        "commands/review.md": "# Review the diff\nLook.\n", "commands/Bad.md": command_md(), "commands/help.md": command_md()})
    w = walk(root, ctx)

    assert w.commands == ("help", "review")
    assert "skills (1): works." in w.lines and "commands (2): works." in w.lines
    assert "command plan: will not run: another skill of this plugin has that name; the one in skills/plan loads." in w.lines
    assert "command help: /help is a harness command, so it loads only as skill('help')." in w.lines
    bad = [line for line in w.lines if line.startswith("command Bad: will not run: ")]
    assert len(bad) == 1 and "is not lowercase letters and digits joined by single hyphens" in bad[0] and "rename it" in bad[0]
    review = read_skill(derive(w, tmp_path) / "skills" / "review", "plugin")
    assert isinstance(review, Skill) and review.description == "Review the diff"

    mapped = make_plugin(tmp_path / "q", manifest={"commands": {
        "ship": {"content": command_md("Ship it.", "Ship.")}, "gone": {"source": "./nope.md"}, "odd": {}}}, files={})
    w = walk(mapped, CTX)
    assert w.commands == ("ship",)
    assert "command gone: will not run: its source is not in the plugin." in w.lines
    assert "command odd: will not run: its manifest entry has neither content nor source." in w.lines
    assert "commands (1): works." in w.lines


def test_a_command_file_name_follows_the_identifier_rule(tmp_path):
    root = make_plugin(tmp_path / "p", files={"commands/my cmd.md": command_md(), "commands/ok.md": command_md()})
    w = walk(root, CTX)
    assert w.commands == ("ok",)
    assert any(line.startswith("command file commands/my cmd.md: will not run: a file or folder name is ") for line in w.lines)


def test_path_variables_are_filled_at_conversion(tmp_path):
    root = make_plugin(tmp_path / "p", files={"skills/tool/SKILL.md": (
        "---\ndescription: d\n---\nrun ${CLAUDE_PLUGIN_ROOT}/bin/x and ${CLAUDE_SKILL_DIR}/ref.md; $ARGUMENTS\n")})
    before = (root / "skills/tool/SKILL.md").read_bytes()
    there = tmp_path / "installed" / "demo"

    w = walk(root, CTX, plugin_root=there)

    text = dict(w.converted)["skills/tool/SKILL.md"].decode()
    assert f"run {there}/bin/x and {there}/skills/tool/ref.md; $ARGUMENTS" in text
    assert "name: tool" in text.splitlines()
    assert (root / "skills/tool/SKILL.md").read_bytes() == before
    assert w.hash == walk(root).hash
