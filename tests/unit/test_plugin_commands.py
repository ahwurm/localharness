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


def test_a_plugin_loads_at_most_400_commands_and_says_how_many_did_not(tmp_path):
    root = make_plugin(tmp_path / "p", files={f"commands/c{i:03}.md": command_md() for i in range(402)})
    w = walk(root, CTX)

    assert len(w.commands) == 400 and w.commands[-1] == "c399"
    assert [line for line in w.lines if "only the first" in line] == ["commands: only the first 400 load; 2 more will not run."]
    assert "commands (400): works." in w.lines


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


def test_unmapped_tool_name_does_not_block_skill(tmp_path):
    def skill(name, tools):
        return f"---\nname: {name}\ndescription: Use {name}.\ntools: {tools}\n---\nSteps.\n"

    root = make_plugin(tmp_path / "p", files={
        "skills/a/SKILL.md": skill("a", "Read, TodoWrite, mcp__gh__x, Bash(git add:*)"),
        "skills/b/SKILL.md": skill("b", "[Read, SlashCommand]"),
        "commands/c.md": "---\ndescription: Do c.\ntools: [Grep, AskUserQuestion]\n---\nSteps.\n"})
    w = walk(root, CTX)

    assert "skills (2): works." in w.lines and "commands (1): works." in w.lines
    assert [line for line in w.lines if "dropped" in line] == [
        "skills: TodoWrite, mcp__gh__x, Bash(git add:*), SlashCommand, AskUserQuestion dropped from tool lists (no local tool)."]
    found = loaded(tmp_path, root, w)
    assert {s.name: s.tools for s in found.skills} == {"a": ("read",), "b": ("read",), "c": ("grep",)}

    def tool_holding(*held):
        return SkillTool(found, ContentStore(), result_cap=lambda: 12_288, held=lambda: set(held))

    assert all(tool_holding("read", "grep").refusal(s) is None for s in found.skills)
    refused = tool_holding("grep").refusal(found.find("a"))
    assert refused is not None and "needs tools this agent lacks: read" in refused[0] and "TodoWrite" not in refused[0]


def test_fit_report_names_arguments_left_in_read_files_and_unrun_lines(tmp_path):
    def skill(name, body):
        return f"---\nname: {name}\ndescription: Use {name}.\n---\n{body}\n"

    root = make_plugin(tmp_path / "p", files={
        "core/workflows/plan.md": "Plan $ARGUMENTS and again $ARGUMENTS.\n",
        "core/workflows/other.md": "Other $ARGUMENTS.\n",
        "skills/plan-phase/SKILL.md": skill("plan-phase", "Follow @~/.claude/core/workflows/plan.md exactly.\nAlso read refs/a.md."),
        "skills/plan-phase/refs/a.md": "Phase $ARGUMENTS.\n",
        "skills/self/SKILL.md": skill("self", "Do $ARGUMENTS and see core/workflows/plan.mdx."),
        "skills/solo/SKILL.md": skill("solo", "Read `core/workflows/plan.md`, then stop."),
        "commands/commit.md": command_md(body="Run !`git diff` for $1.")})

    w = walk(root, CTX)

    assert [line for line in w.lines if "appears" in line or "differently" in line] == [
        "skill plan-phase: $ARGUMENTS also appears in 2 files it reads, where nothing substitutes it.",
        "skill solo: $ARGUMENTS also appears in 1 file it reads, where nothing substitutes it.",
        "command commit: runs differently: its !`…` lines are not run; "
        "positional arguments such as $1 and $ARGUMENTS[0] are left as written."]
    assert not any("other.md" in line for line in w.lines)
