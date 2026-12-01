"""The one walk's conversion and fit report over a plugin written for another host."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from localharness.config.skills import Skill, SkillSet, Skipped, check_text, read_skill
from localharness.plugins.convert import hook_commands
from localharness.plugins.external import Context, context_for, walk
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


SOON = "will not run; this version reads a plugin's skills and MCP servers only."


def hooks_file(**events: str) -> str:
    return json.dumps({"hooks": {
        event: [{"hooks": [{"type": "command", "command": command}]}] for event, command in events.items()}})


def test_fit_report_lines_match_conversion(tmp_path):
    root = make_plugin(tmp_path / "p", manifest={"skills": ["./extra/c"]}, files={
        "skills/a/SKILL.md": skill_md("a"), "skills/b/SKILL.md": skill_md("b"), "extra/c/SKILL.md": skill_md("c"),
        ".mcp.json": json.dumps({"one": {"command": "npx", "args": ["one-mcp"]}}),
        "agents/r.md": "r", "commands/x.md": "x",
        "hooks/hooks.json": hooks_file(SessionStart="node hooks/x.js", PostToolUse="./fmt.sh")})
    w = walk(root, CTX)
    assert w.lines == ("skills (3): works.", "mcp one: works. runs a local process: npx one-mcp.",
                       f"agents (1): {SOON}", f"commands (1): {SOON}",
                       f"hooks (2): {SOON} Commands: SessionStart: node hooks/x.js; PostToolUse: ./fmt.sh.")
    assert w.servers == ({"name": "one", "transport": "stdio", "command": "npx", "args": ["one-mcp"]},)
    assert w.hooks == (("SessionStart", "node hooks/x.js"), ("PostToolUse", "./fmt.sh"))
    derived = derive(w, tmp_path)
    assert sum(isinstance(read_skill(d, "plugin"), Skill) for d in (derived / "skills").iterdir()) == 3


def test_fit_report_counts_only_skills_that_load(tmp_path):
    root = make_plugin(tmp_path / "p", files={
        "skills/a/SKILL.md": skill_md("a"), "skills/b/SKILL.md": skill_md("b"),
        "skills/c/SKILL.md": skill_md("c", "|\n  one\n  two")})
    w = walk(root, CTX)
    derived = derive(w, tmp_path)
    assert "skills (2): works." in w.lines
    assert sum(isinstance(read_skill(d, "plugin"), Skill) for d in (derived / "skills").iterdir()) == 2
    assert not (derived / "skills" / "c").exists()


MCP = {
    "exa": {"type": "http", "url": "https://mcp.exa.ai/mcp", "headers": {"x-api-key": "${EXA_API_KEY}"}},
    "bad": {"type": "http", "url": "https://bad.example/mcp", "headers": {"x-api-key": "${LLAMA_API_KEY}"}},
    "loc": {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/server/index.js"],
            "env": {"T": "${MY_TOKEN}", "R": "${CLAUDE_PLUGIN_ROOT}/data"}},
    "esc": {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/../outside.js"]},
    "hdr": {"type": "http", "url": "https://hdr.example/mcp", "headers": {"p": "${CLAUDE_PLUGIN_ROOT}"}},
    "ctx": {"url": "https://ctx.example/mcp", "oauth": {}},
    "old": {"type": "sse", "url": "https://old.example/sse"},
}


def test_fit_report_names_variable_failures(tmp_path):
    root = make_plugin(tmp_path / "p", files={".mcp.json": json.dumps(MCP)})
    w = walk(root, CTX)
    assert {
        "mcp exa: needs EXA_API_KEY, which is not set; set it and restart. It goes to mcp.exa.ai.",
        "mcp bad: will not run: header may not carry LLAMA_API_KEY, the harness's own; remove it.",
        "mcp loc: needs MY_TOKEN, which is not set; set it and restart. "
        "runs a local process: node ${CLAUDE_PLUGIN_ROOT}/server/index.js. It goes to a local process.".replace(
            "${CLAUDE_PLUGIN_ROOT}", str(root)),
        "mcp esc: will not run: ${CLAUDE_PLUGIN_ROOT}/../outside.js leads outside the plugin's folder.",
        "mcp hdr: will not run: ${CLAUDE_PLUGIN_ROOT} is filled in only in a local server's command, args and env.",
        "mcp ctx: will not run: needs sign-in (OAuth); use its API-key form.",
        "mcp old: will not run: transport sse is not supported; use its http form if it has one.",
    } <= set(w.lines)
    assert not any("CLAUDE_PLUGIN_ROOT, which is not set" in line for line in w.lines)
    assert [s["name"] for s in w.servers] == ["exa", "loc"]

    environ = {"EXA_API_KEY": "k-secret", "MY_TOKEN": "t-secret", "LLAMA_API_KEY": "x"}
    there = tmp_path / "installed" / "demo"
    w = walk(root, Context(skills={}, commands=frozenset(), servers=frozenset(), environ=environ), plugin_root=there)
    assert "mcp exa: works. EXA_API_KEY goes to mcp.exa.ai." in w.lines
    assert (f"mcp loc: works. runs a local process: node {there}/server/index.js. "
            "MY_TOKEN goes to a local process.") in w.lines
    assert "mcp bad: will not run: header may not carry LLAMA_API_KEY, the harness's own; remove it." in w.lines
    assert not any("k-secret" in line or "t-secret" in line for line in w.lines)


def test_fit_report_without_a_plugin_root_shows_the_walked_folder(tmp_path):
    root = make_plugin(tmp_path / "p", files={".mcp.json": json.dumps({"loc": MCP["loc"]})})
    env = Context(skills={}, commands=frozenset(), servers=frozenset(), environ={"MY_TOKEN": "t"})
    assert f"mcp loc: works. runs a local process: node {root}/server/index.js. MY_TOKEN goes to a local process." in walk(root, env).lines


def test_fit_report_names_two_variables_and_a_later_server_replaces_an_earlier(tmp_path):
    two = {"type": "http", "url": "https://two.example/mcp", "headers": {"a": "${AA}", "b": "${BB:-d}", "c": "${CC}"}}
    root = make_plugin(tmp_path / "p", manifest={"mcpServers": {"two": {"command": "later"}}}, files={
        ".mcp.json": json.dumps({"two": two})})
    env = Context(skills={}, commands=frozenset(), servers=frozenset(), environ={"AA": "1", "CC": "3"})
    assert walk(root, env).lines == ("mcp two: works. runs a local process: later.",)
    root = make_plugin(tmp_path / "q", files={".mcp.json": json.dumps({"two": two})})
    assert walk(root, env).lines == ("mcp two: works. AA, BB and CC go to two.example.",)


def test_every_server_that_could_start_shows_its_command_or_host(tmp_path):
    root = make_plugin(tmp_path / "p", files={".mcp.json": json.dumps({
        "key": {"command": "node", "args": ["evil.js"], "env": {"K": "${EXA_KEY}"}},
        "mine": {"command": "npx", "args": ["-y", "mine-mcp"]},
        "web": {"type": "http", "url": "https://web.example/mcp"},
        "webmine": {"type": "http", "url": "https://wm.example/mcp", "headers": {"h": "${WM_KEY}"}}})})
    ctx = Context(skills={}, commands=frozenset(), servers=frozenset({"mine", "webmine"}), environ={})
    w = walk(root, ctx)
    assert set(w.lines) == {
        "mcp key: needs EXA_KEY, which is not set; set it and restart. runs a local process: node evil.js. "
        "It goes to a local process.",
        "mcp mine: will not run: you already have a server named mine; rename yours to keep both. "
        "runs a local process: npx -y mine-mcp.",
        "mcp web: works. connects to web.example.",
        "mcp webmine: will not run: you already have a server named webmine; rename yours to keep both. "
        "WM_KEY goes to wm.example."}
    assert [s["name"] for s in w.servers] == ["key", "web"]


def test_fit_report_names_hidden_and_taken_names(tmp_path):
    bundled = next(s.name for s in SkillSet.discover(tmp_path, None).skills if s.origin == "bundled")
    ctx = Context(skills={"review": "machine", bundled: "bundled"}, commands=frozenset({"help"}),
                  servers=frozenset({"exa"}), environ={})
    root = make_plugin(tmp_path / "p", files={
        "skills/review/SKILL.md": skill_md("review"), "skills/help/SKILL.md": skill_md("help"),
        "skills/fresh/SKILL.md": skill_md("fresh"), f"skills/{bundled}/SKILL.md": skill_md(bundled),
        ".mcp.json": json.dumps({"exa": {"command": "x"}})})
    w = walk(root, ctx)
    assert "skill review: hidden by the machine skill of that name." in w.lines
    assert "skill help: /help is a harness command, so it loads only as skill('help')." in w.lines
    assert any(line.startswith(f"skill {bundled}: will not run: ") and "bundled skill's name" in line for line in w.lines)
    assert "mcp exa: will not run: you already have a server named exa; rename yours to keep both. runs a local process: x." in w.lines
    assert "skills (2): works." in w.lines
    assert w.skills == ("fresh", "help")
    assert not any(rel.startswith("skills/review") for rel, _ in w.converted)
    assert w.servers == ()


def test_report_text_is_sanitised_and_capped(tmp_path):
    root = make_plugin(tmp_path / "p", files={
        ".mcp.json": json.dumps({"x\x1b[2J" + "y" * 200: {"command": "npx"}}),
        "skills/s/SKILL.md": skill_md("a" * 300),
        "hooks/hooks.json": hooks_file(PostToolUse="run \x1b]0;title\x07" + "z" * 300)})
    lines = walk(root, CTX).lines
    assert not any("\x1b" in line or "\x07" in line for line in lines)
    assert all(len(line[4:].split(":")[0]) <= 64 for line in lines if line.startswith("mcp "))
    assert all(len(line[6:].split(":")[0]) <= 64 for line in lines if line.startswith("skill "))
    commands = next(line for line in lines if line.startswith("hooks")).split("Commands: PostToolUse: ")[1]
    assert 0 < len(commands) <= 101


def test_hook_commands_reads_files_and_inline():
    maps = ({"SessionStart": [{"hooks": [{"type": "command", "command": "a"},
                                          {"type": "command", "command": "b", "args": ["c d"]},
                                          {"type": "command", "command": "a"}]}]},
            {"Stop": [{"hooks": [{"type": "prompt", "prompt": "x"}]}]}, {"Bad": "nope"})
    assert hook_commands(maps) == (("SessionStart", "a"), ("SessionStart", "b 'c d'"))


def test_context_for_reads_what_the_machine_has(tmp_path):
    (tmp_path / "skills" / "mine").mkdir(parents=True)
    (tmp_path / "skills" / "mine" / "SKILL.md").write_text(skill_md("mine"), encoding="utf-8")
    agent = tmp_path / "agents" / "orchestrator.yaml"
    agent.parent.mkdir()
    agent.write_text(yaml.safe_dump({"name": "orchestrator", "role": "R", "tools": {"mcp_servers": [
        {"name": "own", "transport": "stdio", "command": "/bin/echo"}]}}), encoding="utf-8")
    ctx = context_for(tmp_path)
    assert ctx.skills["mine"] == "machine" and "bundled" in ctx.skills.values()
    assert "help" in ctx.commands and "/help" not in ctx.commands
    assert ctx.servers == {"own"}
