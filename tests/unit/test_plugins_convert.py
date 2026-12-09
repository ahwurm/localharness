"""A plugin's agent and command files convert to what a hand-written file could hold, and no more."""
from __future__ import annotations

from itertools import chain, combinations
from pathlib import Path

import pytest
import yaml

from localharness.agent.subagent import CONFIG_CHILD_DEFAULT_TOOLS, _config_child_allowed
from localharness.config.models import AgentConfig
from localharness.config.skills import Skill, check_text
from localharness.plugins.convert import resolve_includes
from localharness.plugins.convert import (
    CLAUDE_TOOLS,
    PluginAgent,
    convert_agent,
    convert_command,
    fill,
    map_tools,
    with_keys,
)
from localharness.tools.capabilities import CoResidenceError
from localharness.tools.mcp import MCPToolWrapper
from localharness.tools.registry import ToolRegistry
from tests.unit.test_capabilities import _builtin_registry

COLORFUL = (
    "---\nname: plan-writer\ndescription: Writes plans.\ntools: Read, Write, Bash, Glob, Grep, WebFetch, mcp__docs__lookup\n"
    "color: green\neffort: xhigh\nmodel: opus\nmaxTurns: 20\ndisallowedTools: [Edit]\n---\nYou write plans.\n"
)


def test_agent_with_color_and_effort_converts():
    got = convert_agent("plan-writer", COLORFUL, {})
    assert isinstance(got, PluginAgent)
    assert got.config == {"name": "plan-writer", "role": "You write plans.", "purpose": "Writes plans.", "color": "green",
                          "tools": {"add": ["read", "write", "bash_exec", "glob", "grep"]}}
    assert got.ignored == ("disallowedTools", "effort", "maxTurns", "model")
    assert got.dropped == ("mcp__docs__lookup",)
    assert got.lost_web is True and got.delegates is False
    AgentConfig.model_validate(got.config)


@pytest.mark.parametrize("color", ["mauve", "Green", "#00ff00", "[red]", "[1, 2]"])
def test_a_colour_outside_the_eight_names_is_ignored_and_named(color):
    got = convert_agent("a", f"---\nname: a\ncolor: {color!r}\n---\nDo it.\n", {})
    assert "color" not in got.config and got.ignored == ("color",)
    AgentConfig.model_validate(got.config)


def test_agent_without_tools_holds_the_read_only_set():
    got = convert_agent("a", "---\nname: a\n---\nDo it.\n", {})
    assert "tools" not in got.config
    assert _config_child_allowed(AgentConfig.model_validate(got.config)) == [*CONFIG_CHILD_DEFAULT_TOOLS, "skill"]


def test_agent_without_frontmatter_takes_the_stem_and_the_text():
    got = convert_agent("helper", "Just do it.\n", {})
    assert got.name == "helper" and got.config == {"name": "helper", "role": "Just do it."}


def test_agent_body_has_the_plugin_variables_filled():
    got = convert_agent("a", "---\nname: a\n---\nrun ${CLAUDE_PLUGIN_ROOT}/bin/x\n", {"CLAUDE_PLUGIN_ROOT": "/p"})
    assert got.config["role"] == "run /p/bin/x"


def test_agent_that_cannot_convert_says_why():
    assert convert_agent("a", "---\nname: Bad_Name\n---\nbody\n", {}) == (
        "its name must be lower-case letters, digits and hyphens, at most 64 characters")
    assert convert_agent("a", "---\nname: a\n---\n", {}) == "it has no text after its frontmatter to be its role"
    assert convert_agent("a", "---\n- x\n---\nbody\n", {}) == "its frontmatter is not a YAML mapping"
    assert convert_agent("a", "---\nname: [\n---\nbody\n", {}) == (
        "its frontmatter is not valid YAML; fix the YAML between the --- lines, and quote a value that has ': ' in it")
    assert convert_agent("a", "---\ndescription: Use when: asked\n---\nbody\n", {}).startswith("its frontmatter is not valid YAML")
    assert convert_agent("a", "---\nx: &r 1\ny: *r\n---\nbody\n", {}) == (
        "its frontmatter uses YAML anchors or aliases; write each value out in full")


def test_map_tools_only_narrows():
    names = "Read, bash, Bash(git add:*), TodoWrite, mcp__gh__x, Task, Read"
    want = (["read", "bash_exec", "agent"], ["Bash(git add:*)", "TodoWrite", "mcp__gh__x"])
    assert map_tools(names) == want
    assert map_tools(names.split(", ")) == want
    assert map_tools("Bash(git add:*, git log:*), Read") == (["read"], ["Bash(git add:*, git log:*)"])
    assert map_tools(5) == ([], ["5"])
    assert map_tools("") == ([], [])
    assert map_tools("AskUserQuestion, Agent, MultiEdit") == ([], ["AskUserQuestion", "Agent", "MultiEdit"])
    assert "\x1b" not in map_tools("Evil\x1b[31m")[1][0]
    assert convert_agent("a", "---\ntools: Task, Read\n---\nbody\n", {}).delegates is True


def _subsets(names):
    return chain.from_iterable(combinations(names, n) for n in range(len(names) + 1))


async def test_converted_agent_never_exceeds_hand_written():
    base = await _builtin_registry()
    await base.register(MCPToolWrapper("lookup", "d", {}, session=None, server_name="docs"), scope="mcp")
    base.own("mcp-docs", "mcp/docs")
    extras = ["TodoWrite", "mcp__docs__lookup", "Bash(git add:*)", "${CLAUDE_PLUGIN_ROOT}"]
    table = set(CLAUDE_TOOLS.values())
    for subset in _subsets(list(CLAUDE_TOOLS)):
        for names in (", ".join(subset), ", ".join([*subset, *extras])):
            got = convert_agent("a", f"---\nname: a\ntools: {names}\n---\nbody\n", {"CLAUDE_PLUGIN_ROOT": "/p"})
            cfg = AgentConfig.model_validate(got.config)
            assert type(cfg) is AgentConfig and set(cfg.tools.add) <= table
            allowed = _config_child_allowed(cfg)
            held = ToolRegistry.from_allowed(allowed, base_registry=base)
            assert not any(s.group.startswith("mcp/") for s in map(lambda t: t.info(), held._tools["global"].values()))
            for entry in allowed:
                base.refuse_mcp_entry(entry, "a")

    hand = AgentConfig(name="a", role="r", tools={"add": ["web_fetch", "bash_exec"]})
    with pytest.raises(CoResidenceError):
        ToolRegistry.from_allowed(_config_child_allowed(hand), base_registry=base)


def test_fill_substitutes_once_and_leaves_positional():
    values = {"CLAUDE_PLUGIN_ROOT": "/p", "CLAUDE_SKILL_DIR": "/p/skills/s",
              "ARGUMENTS": "1 --auto ${CLAUDE_PLUGIN_ROOT} $ARGUMENTS"}
    text = ("a $ARGUMENTS b ${CLAUDE_PLUGIN_ROOT}/x ${CLAUDE_SKILL_DIR}/y $ARGUMENTS[0] $1 !`git status` "
            "@docs/g.md $ARGUMENTSX ${CLAUDE_PLUGIN_DATA}")
    assert fill(text, values) == (
        "a 1 --auto ${CLAUDE_PLUGIN_ROOT} $ARGUMENTS b /p/x /p/skills/s/y $ARGUMENTS[0] $1 !`git status` "
        "@docs/g.md $ARGUMENTSX ${CLAUDE_PLUGIN_DATA}")
    assert fill(text, {}) == text


def test_command_converts_to_a_skill_the_loader_accepts():
    path = Path("commands/plan.md")
    name, text = convert_command("plan", "---\ndescription: Plan a phase.\nargument-hint: <n>\n---\nPlan $ARGUMENTS.\n", {})
    loaded = check_text("plugin", "plan", text, path, frozenset())
    assert name == "plan" and isinstance(loaded, Skill) and (loaded.name, loaded.description) == ("plan", "Plan a phase.")
    loaded = check_text("plugin", "review", convert_command("review", "# Review the diff\nLook at it.\n", {})[1], path, frozenset())
    assert isinstance(loaded, Skill) and loaded.description == "Review the diff"
    assert convert_command("x", "---\n---\n", {}) == "it has no description and no text"
    for given, shown in (("'a: b'", "a: b"), ("|\n  one\n  two", "one two")):
        loaded = check_text("plugin", "x", convert_command("x", f"---\ndescription: {given}\n---\nbody\n", {})[1], path, frozenset())
        assert isinstance(loaded, Skill) and loaded.description == shown

    keyed = with_keys("---\nname: x\n---\nbody", {"name": "y", "tools": ["read"]})
    assert yaml.safe_load(keyed.split("---\n")[1]) == {"name": "y", "tools": ["read"]} and keyed.endswith("---\nbody")
    assert with_keys("body", {"name": "y"}) == "---\nname: y\n---\nbody"


INSTALLED = Path("/cfg/external-plugins/demo")
HELD = {"demo-core/workflows/fast.md": b"", "demo-core/references/brand.md": b"", "skills/fast/SKILL.md": b"", "README.md": b""}


@pytest.mark.parametrize("written, read", [
    ("@~/.claude/demo-core/workflows/fast.md", f"@{INSTALLED}/demo-core/workflows/fast.md"),
    ("See @~/.claude/demo-core/references/brand.md.", f"See @{INSTALLED}/demo-core/references/brand.md."),
    (f"@{INSTALLED}/demo-core/workflows/fast.md", f"@{INSTALLED}/demo-core/workflows/fast.md"),
    ("@demo-core/workflows/fast.md, then go on", f"@{INSTALLED}/demo-core/workflows/fast.md, then go on"),
])
def test_an_include_that_ends_in_a_file_of_the_plugin_points_at_its_installed_copy(written, read):
    assert resolve_includes(written, HELD, INSTALLED) == read


@pytest.mark.parametrize("written", [
    "@~/.claude/elsewhere/workflows/slow.md", "@README.md", "@fast.md", "mail me at dev@demo-core/workflows/fast.md",
    "ask @planner", "@@demo-core/workflows/fast.md", "~/.claude/demo-core/workflows/fast.md",
])
def test_any_other_at_word_is_left_as_written(written):
    assert resolve_includes(written, HELD, INSTALLED) == written

