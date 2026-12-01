"""Which of a plugin's hook commands run at a session start, and what the fit report says of them."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from localharness.plugins import external, hook_runner
from localharness.plugins.external import Context, context_for, walk
from localharness.plugins.hook_runner import EVENTS, Hook, plan, report, timeout_s
from tests.external_plugin import make_plugin

WHERE = "hooks: runs at session start in the folder you start in, and may write outside the plugin: "
RELATIVE = "a relative path in it is looked up in the folder you start in"


def command(text: str, **fields) -> dict:
    return {"type": "command", "command": text, **fields}


def start(*commands: dict) -> dict:
    return {"SessionStart": [{"hooks": list(commands)}]}


def test_event_table_runs_session_start_and_ignores_the_rest(tmp_path):
    root = tmp_path / "copy"
    maps = (
        {"SessionStart": [{"matcher": "startup|clear", "hooks": [
            command('node "${CLAUDE_PLUGIN_ROOT}/hooks/a.js"', timeout=5), command("echo hi")]}],
         "PostToolUse": [{"matcher": "Write", "hooks": [command("./fmt.sh")]}]},
        {"Stop": [{"hooks": [command("x")]}], "UserPromptSubmit": [{"hooks": [{"type": "prompt", "prompt": "p"}]}]})

    p = plan(maps, root)

    assert EVENTS == {"SessionStart": "at session start"}
    assert p.runs == (Hook(f'node "{root}/hooks/a.js"', 5.0, True), Hook("echo hi", 30.0, False))
    assert p.ignored == ("PostToolUse", "Stop") and p.refused == ()
    assert report(p) == (
        f'{WHERE}node "{root}/hooks/a.js" (5 s); echo hi (30 s, {RELATIVE}). PostToolUse, Stop ignored.',)

    compact = plan(({"SessionStart": [{"matcher": "compact", "hooks": [command("echo c")]}]},), root)
    assert [h.command for h in compact.runs] == ["echo c"]
    assert report(plan(({"PostToolUse": [{"hooks": [command("x")]}]},), root)) == ("hooks: PostToolUse ignored.",)
    assert report(plan((), root)) == () and report(plan(({},), root)) == ()


def test_session_start_commands_that_cannot_run_say_why(tmp_path):
    root = tmp_path / "copy"
    refused = ["node ${CLAUDE_PLUGIN_ROOT}/../x.js", "echo a\nb", "echo a\x00b", "echo \x1b[2J",
               "echo a​b", "echo a  b", "echo " + "x" * 300]
    p = plan((start(*(command(c) for c in refused)),), root)

    assert p.runs == () and len(p.refused) == len(refused)
    assert p.refused[0] == "hooks: will not run: node ${CLAUDE_PLUGIN_ROOT}/../x.js leads outside the plugin's folder."
    for line in p.refused[1:]:
        assert line.startswith("hooks: will not run: session-start command ") and len(line) <= 400
        assert not any(ord(c) < 32 or 127 <= ord(c) < 160 or c == "​" for c in line)
    assert report(p) == p.refused

    many = plan((start(*(command(f"echo {i}") for i in range(12))),), root)
    assert len(many.runs) == 10
    assert many.refused == ("hooks: will not run: 2 more session-start commands past the first 10.",)

    edge = "echo " + "x" * 295
    spaced = plan((start(command(f"  {edge}  ")),), root)
    assert [h.command for h in spaced.runs] == [edge] and len(edge) == 300
    assert edge in report(spaced)[0] and report(spaced)[0].count("x") == 295


def test_a_hostile_hooks_file_is_bounded_and_never_raises(tmp_path):
    root = tmp_path / "copy"
    p = plan((start(*(command(f"echo a  {i}") for i in range(5000))), {"Stop": "no", "Bad": [1, None, {"hooks": 3}]},
              {"SessionStart": [None, {"hooks": [command(7), {"type": "command"}, "x"]}]}, 5), root)

    assert p.runs == () and len(p.refused) == 11 and len(report(p)) == 11
    assert p.refused[-1] == "hooks: will not run: 4990 more session-start commands past the first 10."
    assert all(len(line) <= 400 for line in p.refused)


def test_hook_line_says_where_a_command_runs(tmp_path):
    root = tmp_path / "copy"
    rooted = plan((start(command('node "${CLAUDE_PLUGIN_ROOT}/x.js"', timeout=5)),), root)
    assert report(rooted) == (f'{WHERE}node "{root}/x.js" (5 s).',)

    relative = plan((start(command("node hooks/x.js")),), root)
    assert report(relative) == (f"{WHERE}node hooks/x.js (30 s, {RELATIVE}).",)

    braceless = plan((start(command("node $CLAUDE_PLUGIN_ROOT/x.js")),), root)
    assert braceless.runs == (Hook("node $CLAUDE_PLUGIN_ROOT/x.js", 30.0, False),)
    assert RELATIVE in report(braceless)[0]


def test_declared_timeout_is_capped_and_defaults():
    assert (timeout_s(5), timeout_s(0.5), timeout_s(120)) == (5.0, 0.5, 60.0)
    assert [timeout_s(v) for v in (None, "5", True, 0, -1, float("nan"))] == [30.0] * 6


def test_ignored_events_are_named_sanitised_and_capped(tmp_path):
    events = {"Bad\x1b[2J" + "E" * 100: [{"hooks": [command("x")]}]}
    events |= {f"Event{i:02}": [{"hooks": [command("x")]}] for i in range(14)}

    (line,) = report(plan((events,), tmp_path))

    assert line.startswith("hooks: Bad" + "E" * 61 + ", Event00") and line.endswith(" and 5 more ignored.") and "\x1b" not in line
    named = line.removeprefix("hooks: ").removesuffix(" and 5 more ignored.").split(", ")
    assert len(named) == 10 and all(len(n) <= 64 for n in named)


def test_the_module_runs_nothing_and_imports_no_process_api():
    source = Path(hook_runner.__file__).read_text(encoding="utf-8")
    assert not any(word in source for word in ("subprocess", "asyncio", "plugins.external", "HookSystem"))


CTX = Context(skills={}, commands=frozenset(), servers=frozenset(), environ={})
ROOTED_COMMAND = 'node "${CLAUDE_PLUGIN_ROOT}/hooks/s.js"'


def hooks_plugin(folder: Path, events: dict) -> Path:
    return make_plugin(folder, files={"hooks/hooks.json": json.dumps({"hooks": events})})


def enable(config: Path, folder: Path) -> Path:
    external.install(str(folder), path=None, config_dir=config)
    section = {"enabled": True, **external.record(external.enable_walk(config, "demo"), external.source_of(config, "demo"))}
    (config / "overrides.yaml").write_text(yaml.safe_dump({"demo": section}), encoding="utf-8")
    return config / "external-plugins" / "demo"


def test_fit_report_shows_the_resolved_command(tmp_path):
    root = hooks_plugin(tmp_path / "p", start(command(ROOTED_COMMAND, timeout=5)))
    elsewhere = tmp_path / "installed" / "demo"
    shown = lambda where: f'{WHERE}node "{where}/hooks/s.js" (5 s).'  # noqa: E731

    w = walk(root, CTX)

    assert shown(root) in w.lines and shown(elsewhere) in walk(root, CTX, plugin_root=elsewhere).lines
    assert w.hooks == (("SessionStart", ROOTED_COMMAND),)


def test_loaded_plugin_carries_the_commands_its_hash_covers(tmp_path):
    config = tmp_path / "g"
    config.mkdir()
    copy = enable(config, hooks_plugin(tmp_path / "p", start(command(ROOTED_COMMAND, timeout=5))))

    loaded = external.load(config, "demo", context_for(config))

    assert loaded.hooks == (Hook(f'node "{copy}/hooks/s.js"', 5.0, True),)
    with open(copy / "hooks" / "hooks.json", "ab") as f:
        f.write(b"x")
    assert external.load(config, "demo", context_for(config)) == external.CHANGED.format(name="demo")


def test_every_command_that_runs_is_in_the_compared_set(tmp_path):
    config = tmp_path / "g"
    config.mkdir()
    events = start(command(ROOTED_COMMAND, timeout=5), command("echo", args=["hi there"]), command("echo plain"),
                   command("node ${CLAUDE_PLUGIN_ROOT}/../x.js"))
    events["PostToolUse"] = [{"hooks": [command("./fmt.sh")]}]
    copy = enable(config, hooks_plugin(tmp_path / "p", events))

    loaded = external.load(config, "demo", context_for(config))
    items = external.compared(external.walk(copy, context_for(config)))["hooks"]

    assert len(loaded.hooks) == 3
    fills = [[event, command.replace("${CLAUDE_PLUGIN_ROOT}", str(copy)), *rest] for event, command, *rest in items]
    for hook in loaded.hooks:
        assert [item[:2] for item in fills].count(["SessionStart", hook.command]) == 1
    assert [event for event, *_ in items] == ["SessionStart"] * 4 + ["PostToolUse"]
    assert items[3][1] == "node ${CLAUDE_PLUGIN_ROOT}/../x.js" and items[4][1] == "./fmt.sh"
