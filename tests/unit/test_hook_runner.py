"""Which of a plugin's hook commands run at a session start, and what the fit report says of them."""
from __future__ import annotations

from pathlib import Path

from localharness.plugins import hook_runner
from localharness.plugins.hook_runner import EVENTS, Hook, plan, report, timeout_s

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
