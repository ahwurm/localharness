"""The one walk's conversion and fit report over a plugin written for another host."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from localharness.agent.subagent import UNFIT_AGENT, offline_floor
from localharness.config.models import AgentConfig
from localharness.config.skills import Skill, SkillSet, Skipped, check_text, read_skill
from localharness.plugins import external
from localharness.plugins.convert import NAME_RULE, PLUGIN_ROOT_VAR, convert_agent, hook_commands
from localharness.plugins.external import Context, Loaded, context_for, walk
from localharness.provider.autosense import window_phrase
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


def hooks_file(**events: str) -> str:
    return json.dumps({"hooks": {
        event: [{"hooks": [{"type": "command", "command": command}]}] for event, command in events.items()}})


def test_fit_report_lines_match_conversion(tmp_path):
    root = make_plugin(tmp_path / "p", manifest={"skills": ["./extra/c"]}, files={
        "skills/a/SKILL.md": skill_md("a"), "skills/b/SKILL.md": skill_md("b"), "extra/c/SKILL.md": skill_md("c"),
        ".mcp.json": json.dumps({"one": {"command": "npx", "args": ["one-mcp"]}}),
        "agents/r.md": "r", "commands/x.md": "---\ndescription: x\n---\nx\n",
        "hooks/hooks.json": hooks_file(SessionStart="node hooks/x.js", PostToolUse="./fmt.sh")})
    w = walk(root, CTX)
    assert w.lines == ("skills (3): works.", "commands (1): works.", "mcp one: works. runs a local process: npx one-mcp.",
                       "agents (1): works.",
                       "hooks: runs at session start in the folder you start in, and may write outside the plugin: "
                       "node hooks/x.js (30 s, a relative path in it is looked up in the folder you start in). PostToolUse ignored.")
    assert w.servers == ({"name": "one", "transport": "stdio", "command": "npx", "args": ["one-mcp"]},)
    assert w.hooks == (("SessionStart", "node hooks/x.js"), ("PostToolUse", "./fmt.sh"))
    derived = derive(w, tmp_path)
    assert sum(isinstance(read_skill(d, "plugin"), Skill) for d in (derived / "skills").iterdir()) == 4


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


def test_fit_report_names_window_and_variable_failures(tmp_path):
    big = agent_md("Long role. " * 11_000, tools="Read, Grep")
    root = make_plugin(tmp_path / "p", files={
        ".mcp.json": json.dumps(MCP), "agents/big.md": big, "agents/small.md": agent_md(tools="Read, Grep")})
    w = walk(root, CTX)
    assert not any("-token window" in line for line in w.lines)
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

    cfg = AgentConfig.model_validate(convert_agent("big", big, {PLUGIN_ROOT_VAR: str(there)}).config)
    cfg._from_plugin = "demo"
    fits = Context(skills={}, commands=frozenset(), servers=frozenset(), environ={}, window=24_576)
    lines = walk(root, fits, plugin_root=there).lines
    want = UNFIT_AGENT.format(name="big", needed=window_phrase(offline_floor(cfg)), window=24_576)
    assert want in lines and want.endswith("; yours is 24,576. Fix: use a larger window the launch planner's fit rules allow.")
    assert not any("agent small" in line for line in lines)
    assert [line for line in lines if line.startswith("agent ")] == [want]
    assert [line for line in lines if line.startswith("agents (")] == ["agents (1): works."]

    only = make_plugin(tmp_path / "o", files={"agents/big.md": big})
    assert [line for line in walk(only, fits, plugin_root=there).lines if line.startswith("agent")] == [
        "agents (0): none will load; the lines below say why.", want]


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
        "hooks/hooks.json": hooks_file(SessionStart="run \x1b]0;title\x07" + "z" * 300)})
    lines = walk(root, CTX).lines
    assert not any("\x1b" in line or "\x07" in line for line in lines)
    assert all(len(line[4:].split(":")[0]) <= 64 for line in lines if line.startswith("mcp "))
    assert all(len(line[6:].split(":")[0]) <= 64 for line in lines if line.startswith("skill "))
    hooks = next(line for line in lines if line.startswith("hooks"))
    assert hooks.startswith("hooks: will not run: session-start command ") and len(hooks) <= 400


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


def test_context_window_is_what_the_machines_root_agent_file_sets(tmp_path):
    assert context_for(tmp_path).window is None
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "orchestrator.yaml").write_text(yaml.safe_dump(
        {"name": "orchestrator", "role": "R", "context": {"max_context_tokens": 24_576}}), encoding="utf-8")
    assert context_for(tmp_path).window == 24_576
    assert sorted(p.name for p in tmp_path.iterdir()) == ["agents"]


def agent_md(role: str = "Does the work.", **front: str) -> str:
    return "---\n" + "".join(f"{key}: {value}\n" for key, value in front.items()) + f"---\n{role}\n"


def files_of(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_agent_lines_name_what_conversion_drops_and_hides(tmp_path):
    root = make_plugin(tmp_path / "p", files={
        "agents/planner.md": agent_md(tools="Read, Write, Bash, WebFetch, TodoWrite, Task", color="green", effort="xhigh"),
        "agents/reader.md": agent_md(model="haiku"),
        **{f"agents/{name}.md": agent_md() for name in ("explore", "mine", "proj", "shared", "late", "mcp-fake")},
        "agents/Bad_Name.md": "Plain role.", "agents/empty.md": "---\ndescription: d\n---\n",
        "agents/has space.md": agent_md(),
        "agents/dup.md": agent_md("One.", name="dup"), "agents/more/dup.md": agent_md("Two.", name="dup")})
    before = files_of(root)
    ctx = Context(skills={}, commands=frozenset(), servers=frozenset(), environ={}, agents={
        "explore": "the built-in agent", "orchestrator": "the built-in agent", "mine": "the machine agent",
        "proj": "the project agent"}, plugin_agents={"shared": "alpha"})

    w = walk(root, ctx)

    assert set(w.agents) == {"planner", "reader", "late", "dup"}
    assert w.lines == (
        "agents (4): runs differently. effort, model ignored; 1 lose web tools (they list Bash, Write or Edit); "
        "TodoWrite dropped (no local tool); 1 cannot delegate (they list Task).",
        "agent Bad_Name: will not run: its name must be lower-case letters, digits and hyphens, at most 64 characters.",
        "agent empty: will not run: it has no text after its frontmatter to be its role.",
        "agent explore: hidden by the built-in agent of that name.",
        f"agent file agents/has space.md: will not run: a file or folder name is {NAME_RULE}; rename it.",
        "agent mcp-fake: will not run: a name starting mcp- belongs to an MCP server's agent.",
        "agent mine: hidden by the machine agent of that name.",
        "agent dup: will not run: another agent of this plugin has that name; the one in agents/dup.md loads.",
        "agent proj: hidden by the project agent of that name.",
        "agent shared: hidden by plugin alpha's agent of that name.")
    converted = dict(w.converted)
    assert sorted(converted) == ["agents/dup.yaml", "agents/late.yaml", "agents/planner.yaml", "agents/reader.yaml"]
    planner = yaml.safe_load(converted["agents/planner.yaml"])
    assert planner == {"name": "planner", "role": "Does the work.", "color": "green", "tools": {"add": ["read", "write", "bash_exec", "agent"]}}
    assert all(AgentConfig.model_validate(yaml.safe_load(data)) for data in converted.values())
    assert files_of(root) == before

    two = walk(make_plugin(tmp_path / "q", files={"agents/a.md": agent_md(), "agents/b.md": agent_md(tools="Read")}), CTX)
    assert two.lines == ("agents (2): works.",)
    none = walk(make_plugin(tmp_path / "r", files={"agents/explore.md": agent_md()}), ctx)
    assert none.lines == ("agents (0): none will load; the lines below say why.",
                          "agent explore: hidden by the built-in agent of that name.")
    assert none.converted == ()


def test_the_report_says_once_how_many_skills_carry_the_ignored_allowed_tools(tmp_path):
    with_key = skill_md("a").replace("---\n\nSteps", "allowed-tools: Bash\n---\n\nSteps")
    root = make_plugin(tmp_path / "p", files={
        "skills/a/SKILL.md": with_key, "skills/b/SKILL.md": skill_md("b"),
        "commands/c.md": "---\ndescription: Use c.\nallowed-tools: [Read, Bash]\n---\nGo.\n"})
    w = walk(root, CTX)

    assert [line for line in w.lines if "allowed-tools" in line] == [
        "skills: allowed-tools is ignored; it grants nothing here. 2 of 3 loaded skills carry it."]
    assert set(w.skills) == {"a", "b"} and w.commands == ("c",)

    clean = walk(make_plugin(tmp_path / "q", files={"skills/b/SKILL.md": skill_md("b")}), CTX)
    assert not any("allowed-tools" in line for line in clean.lines)


def test_a_plugin_loads_at_most_100_agents_and_says_how_many_did_not(tmp_path):
    root = make_plugin(tmp_path / "p", files={f"agents/a{i:03}.md": agent_md(tools="Read") for i in range(102)})
    w = walk(root, CTX)

    assert len(w.agents) == 100 and w.agents[-1] == "a099" and len(w.converted) == 100
    assert w.lines == ("agents (100): works.", "agents: only the first 100 load; 2 more will not run.")


def test_the_report_names_a_tool_disallowedtools_denies_that_the_agent_still_holds(tmp_path):
    root = make_plugin(tmp_path / "p", files={
        "agents/reviewer.md": agent_md(tools="Read, Bash, Write", disallowedTools="Bash, Grep, WebFetch"),
        "agents/careful.md": agent_md(tools="Read", disallowedTools="Bash"),
        "agents/bare.md": agent_md(disallowedTools="Read")})
    w = walk(root, CTX)

    assert w.lines == (
        "agents (3): runs differently. disallowedTools ignored.",
        "disallowedTools ignored: reviewer still holds bash_exec, which it lists in tools.")
    assert set(w.agents) == {"bare", "careful", "reviewer"}

    many = make_plugin(tmp_path / "q", files={
        f"agents/a{i}.md": agent_md(tools="Bash, Write", disallowedTools="Bash, Write") for i in range(7)})
    (line,) = [line for line in walk(many, CTX).lines if line.startswith("disallowedTools ignored: ")]
    assert line.count("still holds bash_exec, write, which it lists in tools") == 5 and line.endswith("; and 2 more.")

    short = walk(make_plugin(tmp_path / "r", files={"agents/a.md": agent_md(tools="Read", disallowedTools="Bash")}), CTX)
    assert short.lines == ("agents (1): runs differently. disallowedTools ignored.",)


def test_agent_report_text_is_sanitised_and_capped(tmp_path):
    keys = {f"k{i}": "x" for i in range(12)}
    root = make_plugin(tmp_path / "p", files={"agents/a.md": agent_md(tools='"Read, Odd\\x1b[2J' + "y" * 200 + '"', **keys)})
    (line,) = walk(root, CTX).lines
    assert "Odd" in line and "\x1b" not in line and "and 4 more ignored" in line and len(line) < 400


def test_context_knows_the_project_and_earlier_plugins_only_when_given(tmp_path):
    g = tmp_path / "g"
    (g / "agents").mkdir(parents=True)
    (g / "agents" / "mine.yaml").write_text(yaml.safe_dump({"name": "mine", "role": "R"}), encoding="utf-8")
    project = tmp_path / "proj"
    (project / ".localharness" / "agents").mkdir(parents=True)
    (project / ".localharness" / "agents" / "proj.yaml").write_text(yaml.safe_dump({"name": "proj", "role": "R"}), encoding="utf-8")
    for name, stems in {"alpha": ("shared",), "beta": ("ghost",), "zeta": ("shared", "late")}.items():
        derived = g / "external-plugins" / f"{name}.derived" / "agents"
        derived.mkdir(parents=True)
        (g / "external-plugins" / name).mkdir()
        for stem in stems:
            (derived / f"{stem}.yaml").write_text("name: x\n", encoding="utf-8")
    (g / "overrides.yaml").write_text(yaml.safe_dump({"alpha": {"enabled": True}, "zeta": {"enabled": True}}), encoding="utf-8")

    plain = context_for(g)
    assert plain.agents["mine"] == "the machine agent" and plain.agents["explore"] == "the built-in agent"
    assert plain.agents["orchestrator"] == "the built-in agent"
    assert "proj" not in plain.agents and plain.plugin_agents == {}

    shown = context_for(g, project, "demo")
    assert shown.agents["proj"] == "the project agent" and shown.plugin_agents == {"shared": "alpha"}
    assert context_for(g, None, "zzz").plugin_agents == {"shared": "alpha", "late": "zeta"}
    assert context_for(g, None, "alpha").plugin_agents == {}


def _enabled(g: Path, files: dict[str, str]) -> Path:
    root = make_plugin(g / "external-plugins" / "demo", files=files)
    (g / "overrides.yaml").write_text(yaml.safe_dump({"demo": {"enabled": True, **external.record(
        external.enable_walk(g, "demo"), {})}}), encoding="utf-8")
    return root


def test_load_names_the_derived_agents_folder(tmp_path):
    g = tmp_path / "g"
    g.mkdir()
    _enabled(g, {"agents/helper.md": agent_md()})

    loaded = external.load(g, "demo", context_for(g))

    assert loaded.agents_dir == g / "external-plugins" / "demo.derived" / "agents"
    assert [p.name for p in loaded.agents_dir.iterdir()] == ["helper.yaml"]
    assert Loaded("x", Path("r"), Path("s"), {}, ()).agents_dir is None


def test_edited_derived_agent_is_regenerated(tmp_path):
    g = tmp_path / "g"
    g.mkdir()
    _enabled(g, {"agents/helper.md": agent_md()})
    derived = external.load(g, "demo", context_for(g)).agents_dir / "helper.yaml"
    kept = derived.read_bytes()
    derived.write_text("name: helper\nrole: planted\n", encoding="utf-8")

    assert (external.load(g, "demo", context_for(g)).agents_dir / "helper.yaml").read_bytes() == kept
