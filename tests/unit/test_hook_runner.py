"""Which of a plugin's hook commands run at a session start, and what the fit report says of them."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from localharness.core.sanitize import one_line
from localharness.plugins import external, hook_runner
from localharness.plugins.external import Context, context_for, walk
from localharness.plugins.hook_runner import EVENTS, Hook, plan, report, timeout_s
from tests.external_plugin import make_plugin, skill_md
from tests.unit.test_plugins_external import QUESTION, _enabled, _forget, _overrides, _plugins, g, isolated, terminal  # noqa: F401 -- fixtures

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
    assert p.runs == (Hook('node "${CLAUDE_PLUGIN_ROOT}/hooks/a.js"', 5.0, True, f'node "{root}/hooks/a.js"', "startup|clear"),
                      Hook("echo hi", 30.0, False, "echo hi", "startup|clear"))
    assert p.ignored == ("PostToolUse", "Stop") and p.refused == ()
    assert report(p) == (
        f'{WHERE}node "{root}/hooks/a.js" (5 s, matcher startup|clear); echo hi (30 s, matcher startup|clear, {RELATIVE}). '
        "PostToolUse, Stop ignored.",)

    assert report(plan(({"PostToolUse": [{"hooks": [command("x")]}]},), root)) == ("hooks: PostToolUse ignored.",)
    assert report(plan((), root)) == () and report(plan(({},), root)) == ()


def matched(matcher) -> hook_runner.Plan:
    return plan(({"SessionStart": [{"matcher": matcher, "hooks": [command("echo m")]}]},), Path("/r"))


@pytest.mark.parametrize("matcher", ["", "*", "startup", "startup|clear", "start.*", " startup ", "clear|startup|compact"])
def test_a_matcher_that_names_startup_runs_at_a_start(matcher):
    p = matched(matcher)

    assert [h.command for h in p.runs] == ["echo m"] and p.not_at_start == ()
    assert p.runs[0].matcher == ("" if matcher in ("", "*") else matcher.strip())


def test_an_absent_matcher_runs_at_a_start():
    p = plan((start(command("echo m")),), Path("/r"))

    assert [h.command for h in p.runs] == ["echo m"] and p.runs[0].matcher == ""


@pytest.mark.parametrize("matcher", ["resume", "clear", "compact", "resume|clear|compact", "[", 5, ["startup"]])
def test_a_matcher_that_names_no_start_does_not_run_and_is_named(matcher):
    p = matched(matcher)

    assert p.runs == () and p.refused == () and p.not_at_start == (str(matcher),)
    assert report(p) == (f"hooks: SessionStart matcher {matcher} not run at start.",)


def test_commands_of_other_matchers_are_named_once_and_capped():
    maps = ({"SessionStart": [{"matcher": "resume", "hooks": [command("a"), command("b")]},
                              {"matcher": "x\x1b[2J" + "y" * 100, "hooks": [command("c")]},
                              {"hooks": [command("d")]}]},)

    (line,) = report(plan(maps, Path("/r")))

    assert line.startswith(f"hooks: runs {EVENTS['SessionStart']}") and line.count("matcher resume") == 1 and "\x1b" not in line
    assert line.endswith(f"SessionStart matcher resume, x{'y' * 63} not run at start.")


def test_the_matcher_is_part_of_the_compared_set_and_a_change_asks_again():
    def maps(matcher):
        return ({"SessionStart": [{"matcher": matcher, "hooks": [command("echo m", timeout=5)]}]},)

    assert hook_runner.compared_hooks(maps("compact")) == [["SessionStart", "echo m", 5.0, "compact"]]
    assert hook_runner.compared_hooks(maps("")) == hook_runner.compared_hooks(maps(None)) == [["SessionStart", "echo m", 5.0]]
    source = {"source": "/a", "path": None}

    def record(matcher):
        return {"hash": "sha256:x", "compared": {"hooks": hook_runner.compared_hooks(maps(matcher)), "servers": []}, "source": source}

    assert external.diff_line("demo", record(""), record("compact")["compared"], source) == (
        "demo: new hook command echo m with matcher compact; hook command echo m removed")
    assert external.diff_line("demo", record("compact"), record("compact")["compared"], source) is None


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


LEAVING = ["node ${CLAUDE_PLUGIN_ROOT}/../x.js", 'cd "${CLAUDE_PLUGIN_ROOT}/.." && ls', 'node "${CLAUDE_PLUGIN_ROOT}/a/../../x"',
           "node ${CLAUDE_PLUGIN_ROOT}-other/x", "node ${CLAUDE_PLUGIN_ROOT:-x}/y", "node $CLAUDE_PLUGIN_ROOT/../x",
           'ls "$CLAUDE_PLUGIN_ROOT"/..', "ls ${CLAUDE_PLUGIN_ROOT}\\x", "ls ${CLAUDE_PLUGIN_ROOT}.old", "ls ${CLAUDE_PLUGIN_ROOT}${X}",
           "node ${CLAUDE_PLUGIN_ROOT}/a/b/../c.js"]
STAYING = ['cd "${CLAUDE_PLUGIN_ROOT}" && ./run.sh', 'node "${CLAUDE_PLUGIN_ROOT}/x.js"', "ls ${CLAUDE_PLUGIN_ROOT}",
           "ls ${CLAUDE_PLUGIN_ROOT};ls", "(cd ${CLAUDE_PLUGIN_ROOT})", "cat ${CLAUDE_PLUGIN_ROOT}|wc", "echo ${CLAUDE_PLUGIN_ROOT}&",
           "echo '${CLAUDE_PLUGIN_ROOT}'", "node ${CLAUDE_PLUGIN_ROOT}/a/b/c.js", "echo ${CLAUDE_PLUGIN_ROOTX}/../x"]


@pytest.mark.parametrize("text", LEAVING)
def test_a_root_reference_that_leads_out_of_the_folder_is_refused(tmp_path, text):
    p = plan((start(command(text)),), tmp_path / "copy")

    assert p.runs == () and p.refused == (f"hooks: will not run: {one_line(text)[:100]} leads outside the plugin's folder.",)


@pytest.mark.parametrize("text", STAYING)
def test_a_root_reference_followed_by_a_word_end_runs_as_written(tmp_path, text):
    p = plan((start(command(text)),), tmp_path / "copy")

    assert [h.command for h in p.runs] == [text] and p.refused == ()


def test_a_command_is_shown_resolved_and_run_as_written(tmp_path):
    root = tmp_path / "my copy"
    p = plan((start(command('cd "${CLAUDE_PLUGIN_ROOT}" && ./run.sh'), command("${CLAUDE_PLUGIN_ROOT}/bin/x", args=["a b", "${CLAUDE_PLUGIN_ROOT}/c d"])),), root)

    assert [h.command for h in p.runs] == ['cd "${CLAUDE_PLUGIN_ROOT}" && ./run.sh',
                                          '"${CLAUDE_PLUGIN_ROOT}"/bin/x \'a b\' "${CLAUDE_PLUGIN_ROOT}"\'/c d\'']
    assert [h.shown for h in p.runs] == [f'cd "{root}" && ./run.sh', f'"{root}"/bin/x \'a b\' "{root}"\'/c d\'']
    assert report(p) == (f"{WHERE}cd \"{root}\" && ./run.sh (30 s); \"{root}\"/bin/x 'a b' \"{root}\"'/c d' (30 s).",)


HIDDEN = ["\u3164", "\u2800", "\u00ad", "\u034f", "\ufe0f", "\u180b", "\u200b", "\u2063", "\u3000", "\u202f", "\u0301",
          "\uffa0", "\u115f", "\u2028", "\u2029", "\u1680"]


@pytest.mark.parametrize("char", HIDDEN)
def test_a_command_with_a_character_that_hides_does_not_run_and_the_line_shows_none(tmp_path, char):
    p = plan((start(command(f"echo a{char}b")),), tmp_path)

    assert p.runs == () and len(p.refused) == 1 and p.refused[0].startswith("hooks: will not run: session-start command ")
    assert char not in p.refused[0]


def test_text_and_plain_spaces_are_not_hidden(tmp_path):
    p = plan((start(command("echo café ünï 日本 ✓ -- 'a b'")),), tmp_path)

    assert [h.command for h in p.runs] == ["echo café ünï 日本 ✓ -- 'a b'"] and p.refused == ()


def test_a_timeout_too_large_for_a_float_is_refused_with_a_line(tmp_path):
    big = 10**400
    p = plan((start(command("echo hi", timeout=big), command("echo ok", timeout=120)),), tmp_path)

    assert [h.command for h in p.runs] == ["echo ok"] and p.runs[0].timeout == 60.0
    assert p.refused == ("hooks: will not run: echo hi: its timeout is too large a number to read; use at most 60 seconds.",)
    assert timeout_s(big) == 60.0 and timeout_s(-big) == 30.0
    assert hook_runner.compared_hooks((start(command("echo hi", timeout=big)),)) == [["SessionStart", "echo hi", 60.0]]
    root = hooks_plugin(tmp_path / "p", start(command("echo hi", timeout=big)))
    assert "hooks: will not run: echo hi: its timeout is too large a number to read; use at most 60 seconds." in walk(root, CTX).lines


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
    assert braceless.runs == (Hook("node $CLAUDE_PLUGIN_ROOT/x.js", 30.0, True, f"node {root}/x.js"),)
    assert report(braceless) == (f"{WHERE}node {root}/x.js (30 s).",)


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


def test_the_module_starts_no_shell_string_and_imports_no_plugin_loader():
    source = Path(hook_runner.__file__).read_text(encoding="utf-8")
    assert not any(word in source for word in ("create_subprocess_shell", "shell=True", "os.system", "plugins.external", "HookSystem"))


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

    assert loaded.hooks == (Hook(ROOTED_COMMAND, 5.0, True, f'node "{copy}/hooks/s.js"'),)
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
    for hook in loaded.hooks:
        assert items.count(["SessionStart", hook.command, hook.timeout]) == 1
    assert [event for event, *_ in items] == ["SessionStart"] * 4 + ["PostToolUse"]
    assert items[3][1] == "node ${CLAUDE_PLUGIN_ROOT}/../x.js" and items[4][1] == "./fmt.sh"


def timed(timeout, other=None) -> tuple[dict, ...]:
    return ({**start(command("node hooks/x.js", timeout=timeout)),
             "PostToolUse": [{"hooks": [command("./fmt.sh", timeout=other)]}]},)


def write_hooks(src: Path, timeout: float) -> None:
    (src / "hooks").mkdir(exist_ok=True)
    (src / "hooks" / "hooks.json").write_text(json.dumps({"hooks": timed(timeout)[0]}), encoding="utf-8")


def test_a_changed_timeout_asks_again(g, tmp_path, terminal):  # noqa: F811
    assert hook_runner.compared_hooks(timed(5)) == [["SessionStart", "node hooks/x.js", 5.0], ["PostToolUse", "./fmt.sh", None]]
    assert hook_runner.compared_hooks(timed(5, 7)) == hook_runner.compared_hooks(timed(5, 99))
    source = {"source": "/a", "path": None}

    def record(maps):
        return {"hash": "sha256:x", "compared": {"hooks": hook_runner.compared_hooks(maps), "servers": []}, "source": source}

    assert external.diff_line("demo", record(timed(5)), record(timed(60))["compared"], source) == (
        "demo: hook command node hooks/x.js timeout 5 s -> 60 s")
    assert external.diff_line("demo", record(timed(5, 7)), record(timed(5, 99))["compared"], source) is None

    src, copy = _enabled(g, tmp_path, terminal)
    write_hooks(src, 5)
    assert _plugins(g, "install", str(src)).exit_code == 0 and terminal.asked == [QUESTION]
    assert _overrides(g)["demo"]["compared"]["hooks"] == hook_runner.compared_hooks(timed(5))
    _forget(terminal)

    assert _plugins(g, "install", str(src)).exit_code == 0 and terminal.asked == []

    write_hooks(src, 60)
    assert _plugins(g, "install", str(src)).exit_code == 0

    assert terminal.asked == [QUESTION]
    assert "demo: hook command node hooks/x.js timeout 5 s -> 60 s" in terminal.screen[0]
    assert _overrides(g)["demo"]["compared"]["hooks"] == hook_runner.compared_hooks(timed(60))


def test_a_hooks_file_that_is_not_json_leaves_out_only_the_hooks(tmp_path):
    config = tmp_path / "g"
    config.mkdir()
    folder = make_plugin(tmp_path / "p", files={"skills/works/SKILL.md": skill_md("works"), "hooks/hooks.json": "{not json"})
    (folder / "hooks" / "hooks.json").write_bytes(b'{"hooks": \xff}')
    line = "hooks/hooks.json is not valid JSON (not UTF-8 text), so its hooks are not read."

    w = walk(folder, CTX)

    assert [x for x in w.lines if "hooks/hooks.json" in x] == [line] and w.hooks == ()
    (folder / "hooks" / "hooks.json").write_text("{not json", encoding="utf-8")
    assert [x for x in walk(folder, CTX).lines if "hooks/hooks.json" in x] == [
        "hooks/hooks.json is not valid JSON (Expecting property name enclosed in double quotes, line 1), so its hooks are not read."]

    enable(config, folder)
    loaded = external.load(config, "demo", context_for(config))
    assert not isinstance(loaded, str) and loaded.hooks == () and "works" in loaded.skill_sources
