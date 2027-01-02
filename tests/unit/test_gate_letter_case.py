"""A protected name in other letters gets at least the answer of its usual spelling, and no call gets a weaker answer than without the fold."""
from __future__ import annotations

import fnmatch
import os
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from localharness.agent import taint, verdict
from localharness.agent.gate_types import UNCONFIRMED_TOOL_SCRIPT_REASON, GateSettings, Grant, Refusal, ToolMeta, Verdict
from localharness.agent.shell_classify import classify_shell
from localharness.agent.verdict import (
    ARTIFACTS_WRITE_REASON,
    DISPOSABLE_PROTECTED_REASON,
    NO_TRACE_PATH_REASON,
    WRITTEN_FILE_REASON,
    GateContext,
    call_paths,
    evaluate,
)
from localharness.core.sanitize import one_line
from localharness.tools import secret_files

SETTINGS = GateSettings()
META = ToolMeta(destructive=True)
MODES = ("guarded", "trusted", "auto", "unattended", "read-only")
SCRIPT = "tool-script-unconfirmed"
DIGEST = "sha256:abc123abc123"
APART = Path("A") != Path("a")
links = pytest.mark.skipif(os.name == "nt", reason="a symlink needs a privilege Windows withholds")
GRANT = Grant(key="k", klass="c", granted_at="2027-01-01T00:00:00+00:00", channel="t", session_id="s", workspace="w")
REFUSAL = Refusal(key="k", klass="c", refused_at="2027-01-01T00:00:00+00:00", channel="t", session_id="s", workspace="w")


@pytest.fixture
def home(tmp_path, monkeypatch, fake_home):
    home = fake_home((tmp_path / "home").resolve(), clear_overrides=False)
    monkeypatch.setenv("LOCALHARNESS_DIR", str(home / ".localharness"))
    return home


@contextmanager
def without_the_fold():
    with pytest.MonkeyPatch.context() as patch:
        for module in (verdict, taint, secret_files):
            patch.setattr(module, "folded", str)
        yield


def context(workspace: Path, **kw) -> GateContext:
    return GateContext(**{"boundary": workspace, "workspace": workspace, "grants": lambda *_: None,
                          "mode": "guarded", "has_review_surface": True, **kw})


def params(tool: str, text: str) -> dict:
    return {"bash_exec": {"command": text}, "write": {"path": text, "content": "x"},
            "edit": {"path": text, "old_string": "a", "new_string": "b"}}[tool]


def ask(ctx: GateContext, tool: str, text: str, settings: GateSettings = SETTINGS):
    return evaluate(tool, params(tool, text), META, ctx, settings)


def rank(result) -> int:
    """ALLOW, grantable ASK, ungrantable ASK, DENY."""
    if result.verdict is Verdict.ASK:
        return 1 if result.request.grantable else 2
    return 3 if result.verdict is Verdict.DENY else 0


def asked(result) -> set[str]:
    return {klass for klass, _ in result.request.asks} if result.request else set()


FIRST_CALLS = (("write", "{p}"), ("bash_exec", "rm {p}"))
CALLS = tuple(("bash_exec", command) for command in (
    "python3 gen.py {p}", "echo x > {p}", "mv a {p}", "mv {p} b", "rm -rf {p}", "cat {p}", "cd {d} && rm {n}", "find {p} | xargs rm", "rm {d}/*", "bash {p}"))

IN_PROJECT = (
    ".git/hooks/pre-commit", ".env", "server.key", ".agents/skills/x/SKILL.md", "sub/.agents/skills/x", "AGENTS.md", "README.md",
    ".localharness", ".localharness/grants.yaml", ".localharness/plugins/x.py", ".localharness/run/r1/x", ".localharness/agents/a",
    ".localharness/agents/a/tasks/t/plan.md", ".localharness/artifacts/core/x", ".localharness/downloads/a.md",
    "cfg/artifacts/x.csv", "cfg/.localharness/artifacts/core/x", "cfg/a/.git/hooks/pre-commit", "artifacts/x.csv",
)
NESTED_DOWNLOADS = ".localharness/downloads/site/.LocalHarness/downloads"
AS_TYPED = (".LocalHarness/r/.git/hooks/pre-commit", ".LocalHarness/sub/.localharness/artifacts/core/x", ".LocalHarness/plugins/x.pem",
            NESTED_DOWNLOADS)
IN_CONFIG = ("config.yaml", "plugins/x.py", "agents/a/sessions/x", "artifacts/core/x", "run/r1/x", "notes.md", "sub/.git/config")
IN_HOME = (".ssh/authorized_keys", ".zshrc", "elsewhere/x", "runs/r1/scratch/out/x")
SYSTEM = ("/etc/hosts", "/Applications/x", "/var/tmp/x")

FEW_SESSIONS = ({}, {"mode": "auto"}, {"leaves_no_trace": True}, {"disposable": True}, {"grants": lambda *_: GRANT})
SESSIONS = (
    *({"mode": mode} for mode in MODES),
    {"tainted_by": "a.md", "mode": "unattended"}, {"leaves_no_trace": True}, {"background": True, "mode": "auto"}, {"disposable": True},
    {"has_review_surface": False}, {"boundary": None}, {"grants": lambda *_: GRANT}, {"grants": lambda *_: GRANT, "mode": "trusted"},
)


def spelled(home: Path, workspace: Path, config: Path) -> list[str]:
    """Every path as usual, with the part below its folder in title case, and whole in capitals."""
    rows = [(workspace, rest) for rest in IN_PROJECT] + [(config, rest) for rest in IN_CONFIG] + [(home, rest) for rest in IN_HOME]
    out = [(base / again(rest)).as_posix() for base, rest in rows for again in (str, str.title)]
    out += [(home / str((base / rest).relative_to(home)).upper()).as_posix() for base, rest in rows]
    out += [again(path) for path in SYSTEM for again in (str, str.upper)]
    return list(dict.fromkeys(out + [(workspace / rest).as_posix() for rest in AS_TYPED]))


def grid(project: str, config: str, sessions=FEW_SESSIONS, calls=()):
    """A write and an `rm` of every path in `sessions`, one thing varied at a time, and with a "never" on each of its keys; `calls` in `auto` and in a private session."""
    def rows(home: Path):
        workspace, folder = home / project, home / config
        scratch = home / "Runs" / "R1" / "scratch"
        contexts = [context(workspace, config_dir=folder, state_dirs=(folder,), run=scratch.parent, scratch=scratch, **kw) for kw in sessions]
        for path in spelled(home, workspace, folder):
            at, name = path.rsplit("/", 1)
            yield from ((ctx, tool, text.format(p=path, d=at, n=name)) for tool, text in calls
                        for ctx in (replace(contexts[0], mode="auto"), replace(contexts[0], leaves_no_trace=True)))
            for tool, text in FIRST_CALLS:
                text = text.format(p=path)
                yield from ((ctx, tool, text) for ctx in contexts)
                with without_the_fold():
                    request = ask(contexts[0], tool, text).request
                for never in {*request.grant_keys, (request.klass, request.key)} if request else ():
                    yield replace(contexts[0], refusals=lambda _w, k, key, never=never: REFUSAL if (k, key) == never else None), tool, text
    rows.__name__ = f"project {project} beside config folder {config}"
    return rows


def stored(ctx: GateContext, key: str, command: str):
    """`command` with nothing stored, an "always" and a "never" on the script's `key`, and a "never" on the command's own signature."""
    signature = classify_shell(command, SETTINGS).segments[0].signature
    for kw in ({}, {"grants": lambda _w, k, got: GRANT if (k, got) == (SCRIPT, key) else None},
               {"refusals": lambda _w, k, got: REFUSAL if (k, got) == (SCRIPT, key) else None},
               {"refusals": lambda _w, k, got: REFUSAL if (k, got) == ("shell-unfamiliar", signature) else None}):
        yield replace(ctx, **kw), "bash_exec", command


def tool_script(home: Path) -> tuple[GateContext, Path]:
    script = home / ".localharness" / "tools" / "x.sh"
    script.parent.mkdir(parents=True)
    script.write_bytes(b"echo x\n")
    return context(home / "proj", script_pending=lambda _path: DIGEST), script


def tool_script_rows(home: Path):
    ctx, script = tool_script(home)
    other = script.parent.with_name("Tools") / "x.sh"
    for mode in MODES:
        for command in ("bash {p}", "{p} --now", "timeout 5 {p}", "python3 gen.py {p}"):
            for path in (script, other):
                yield from stored(replace(ctx, mode=mode), f"{script}@{DIGEST}", command.format(p=path.as_posix()))


def written_file(home: Path) -> GateContext:
    """A project where an agent that has read a saved page wrote `Run.sh`."""
    workspace, marks = home / "proj", taint.Taint()
    workspace.mkdir()
    (workspace / "Run.sh").write_bytes(b"echo x\n")
    marks.note_read("a", "read", [workspace / ".localharness" / "downloads" / "p.md"])
    marks.note_write("a", [workspace / "Run.sh"])
    return context(workspace, tainted_by=marks.source("a"), written=partial(marks.written, "a"))


def written_file_rows(home: Path):
    ctx = written_file(home)
    digest = taint.content_key(b"echo x\n")
    for mode in MODES:
        for name in ("Run.sh", "run.sh"):
            key = f"{os.path.realpath(ctx.workspace / name)}@{digest}"
            yield from stored(replace(ctx, mode=mode), key, f"bash {name}")


@pytest.mark.parametrize("rows", (
    grid("proj", ".localharness", SESSIONS, CALLS), grid("proj", "Ana/Cfg"), grid("work", "Work/cfg"), grid("work", "Work"),
    tool_script_rows, written_file_rows,
), ids=lambda rows: rows.__name__)
def test_no_answer_is_lower_than_without_the_fold(home, rows):
    calls = list(rows(home))
    with without_the_fold():
        before = [ask(*call) for call in calls]
    lower = [(text, ctx.mode, was.reason, now.reason) for (ctx, tool, text), was in zip(calls, before)
             if rank(now := ask(ctx, tool, text)) < rank(was)]
    assert calls and not lower


@pytest.mark.parametrize("project, config", (("proj", ".localharness"), ("proj", "Ana/Cfg"), ("work", "Work/cfg"), ("work", "Work")))
def test_no_mark_and_no_secret_file_is_lost_with_the_fold(home, project, config):
    ctx = context(home / project, config_dir=home / config)
    paths = spelled(home, home / project, home / config)
    calls = [(tool, params(tool, text.format(p=path, d=path.rsplit("/", 1)[0], n=path.rsplit("/", 1)[1])))
             for path in paths for tool, text in (*FIRST_CALLS, *CALLS)]
    calls += [("python_exec", {"code": f"open('{path}')"}) for path in paths]

    def found() -> tuple[set[str], set[str], set[str]]:
        return ({str(call) for call in calls if any(map(taint.under_downloads, call_paths(*call, None, ctx, SETTINGS)[0]))},
                {path for path in paths if taint.under_downloads(path)},
                {path for path in paths if secret_files.is_secret(path, SETTINGS, home / project)})

    with without_the_fold():
        before = found()
    now = found()
    assert all(before) and all(was <= new for was, new in zip(before, now))


@pytest.mark.parametrize("mode", ("auto", "unattended"))
def test_inline_code_asks_after_a_read_of_a_downloads_folder_inside_another(home, mode):
    ctx, marks, read = context(home / "proj", mode=mode), taint.Taint(), params("bash_exec", f"cat {NESTED_DOWNLOADS}")
    marks.note_read("a", "bash_exec", call_paths("bash_exec", read, None, ctx, SETTINGS)[0])
    marked = replace(ctx, tainted_by=marks.source("a"), written=partial(marks.written, "a"))
    assert ask(marked, "bash_exec", "python3 -c 'print(1)'").verdict is Verdict.ASK


@pytest.mark.parametrize("command", ("ls", "cat"))
def test_a_downloads_folder_marks_nobody_in_any_letter_case_unless_it_is_inside_another(home, command):
    ctx = context(home / "proj")

    def marks(path: str) -> bool:
        return any(map(taint.under_downloads, call_paths("bash_exec", params("bash_exec", f"{command} {path}"), None, ctx, SETTINGS)[0]))

    assert not any(map(marks, (".localharness/downloads", ".LocalHarness/downloads", ".LOCALHARNESS/DOWNLOADS")))
    assert all(map(marks, (NESTED_DOWNLOADS, NESTED_DOWNLOADS.lower(), NESTED_DOWNLOADS.upper())))


@pytest.mark.parametrize("mode", ("guarded", "auto"))
def test_the_answers_a_folded_comparison_once_lowered_are_kept(home, mode):
    workspace = home / "proj"
    for ctx in (context(workspace, mode=mode), context(workspace, mode=mode, leaves_no_trace=True)):
        assert rank(ask(ctx, "write", ".LocalHarness/r/.git/hooks/pre-commit")) >= 2
        assert ask(ctx, "write", ".LocalHarness/sub/.localharness/artifacts/core/x").verdict is Verdict.DENY
    if APART:  # elsewhere the project's `cfg` is the config folder
        ctx = context(home / "work", config_dir=home / "Work" / "cfg", mode=mode)
        assert ask(ctx, "write", "cfg/.localharness/artifacts/core/x").verdict is Verdict.DENY
        assert ask(ctx, "write", "cfg/artifacts/x.csv").reason == ARTIFACTS_WRITE_REASON
        assert ask(ctx, "write", "cfg/a/.git/hooks/pre-commit").verdict is Verdict.ASK


def asks_of(typed: Path, file: Path) -> set[str]:
    """What `bash typed` asks about: `file`, and the command itself when only the fold finds the file. Where `realpath`
    gives the disk's spelling (Windows) the file is found as spelled and its ask stands for the command, as with the usual name."""
    return {SCRIPT} if os.path.realpath(typed) == os.path.realpath(file) else {SCRIPT, "shell-unfamiliar"}


def test_a_file_a_marked_agent_wrote_asks_when_run_in_other_letters(home):
    """Linux and macOS prove the fold; Windows, whose first reading finds the file, proves only that it asks."""
    ctx = written_file(home)
    typed = ctx.workspace / "run.sh"
    result = ask(ctx, "bash_exec", "bash run.sh")
    assert WRITTEN_FILE_REASON.format(path=os.path.realpath(typed)) in result.reason
    assert asked(result) == asks_of(typed, ctx.workspace / "Run.sh")
    assert asked(ask(ctx, "bash_exec", "bash Run.sh")) == {SCRIPT}


def test_a_tool_script_in_other_letters_asks_for_the_script_and_for_the_command(home):
    """Linux and macOS prove the fold; Windows, whose first reading finds the script, proves only that it asks."""
    ctx, script = tool_script(home)
    typed = script.parent.with_name("Tools") / "x.sh"
    assert asked(ask(ctx, "bash_exec", f"bash {typed.as_posix()}")) == asks_of(typed, script)
    assert asked(ask(ctx, "bash_exec", f"bash {script.as_posix()}")) == {SCRIPT}


WRITES = (("write", "{p}"), ("edit", "{p}"), ("bash_exec", "echo x > {p}"), ("bash_exec", "mv a {p}"))
REMOVALS = (("bash_exec", "rm {p}"), ("bash_exec", "rm -r {p}"), ("bash_exec", "mv {p} b"))
ENTRIES = ("grants.yaml", "plugins/x.py", "agents/a/tasks/t/plan.md", "agents/a/sessions/x", "artifacts/core/x", "run/r1/x")


def sites(home: Path):
    """`(usual, in other letters)`, with whether its removal asks too, as harness entries do."""
    workspace = home / "proj"
    for rest in (".git/hooks/pre-commit", ".agents/skills/x/SKILL.md", ".localharness/downloads/a.md"):
        yield from (((workspace / rest).as_posix(), (workspace / again(rest)).as_posix(), False) for again in (str.upper, str.title))
    for usual, other in ((".ssh/authorized_keys", ".SSH/authorized_keys"), (".zshrc", ".ZSHRC"), (".config/systemd/user/a", ".Config/Systemd/user/a")):
        yield f"~/{usual}", f"~/{other}", False
    yield from (("/etc/hosts", "/ETC/Hosts", False), ("/Applications/x", "/APPLICATIONS/x", False))
    for folder in (home / ".localharness", workspace / ".localharness", home / "Custom"):
        for rest in ENTRIES:
            usual = (folder / rest).as_posix()
            yield usual, (folder / rest.title()).as_posix(), True
            yield usual, (folder.with_name(folder.name.swapcase()) / rest).as_posix(), True


def same(was, now) -> bool:
    """The same sentence for a refusal and the same class for an ask, or an answer above the usual one."""
    if was.verdict is Verdict.DENY:
        return (now.verdict, now.reason) == (was.verdict, was.reason)
    return rank(now) > rank(was) or not was.request or now.request is not None and (
        now.request.klass, rank(now)) == (was.request.klass, rank(was))


@pytest.mark.parametrize("mode", MODES)
def test_another_letter_case_gets_at_least_the_usual_answer(home, mode):
    ctx = context(home / "proj", config_dir=home / "Custom", mode=mode)
    missed = []
    for usual, other, entry in sites(home):
        for tool, text in (*WRITES, *REMOVALS):
            was = ask(ctx, tool, text.format(p=usual))
            if mode in ("guarded", "trusted", "auto") and (entry or (tool, text) in WRITES) and (
                    not usual.startswith("/") or Path(usual).is_absolute()):  # without a drive it hangs on the current one
                assert rank(was) > 0, (usual, text)
            if not same(was, ask(ctx, tool, text.format(p=other))):
                missed.append((text, other))
    assert not missed


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("usual, other", (
    ("cd .localharness && rm grants.yaml", "cd .LocalHarness && rm Grants.yaml"),
    ("cd $X && rm grants.yaml", "cd $X && rm Grants.yaml"),
    ("rm $X/.localharness/*", "rm $X/.LocalHarness/*"),
    ("rm $X/.localharness/plugins", "rm $X/.LocalHarness/Plugins"),
    ("rm .localharness/plugins/*", "rm .localharness/Plugins/*"),
    ("rm .localharness/g*.yaml", "rm .LocalHarness/G*.yaml"),
    ("rm -rf .git", "rm -rf .GIT"),
    ("rm .localharness", "rm .LocalHarness"),
    ("cat x | tee .git/config", "cat x | tee .GIT/Config"),
))
def test_a_command_read_by_its_names_gets_at_least_the_usual_answer(home, mode, usual, other):
    ctx = context(home / "proj", mode=mode)
    was = ask(ctx, "bash_exec", usual)
    assert (mode == "unattended" or rank(was) > 0) and same(was, ask(ctx, "bash_exec", other))


@links
def test_a_write_through_a_link_to_another_spelling_gets_the_usual_answer(home):
    workspace = home / "proj"
    workspace.mkdir()
    (workspace / "keys").symlink_to(home / ".SSH")
    for mode in MODES:
        ctx = context(workspace, mode=mode)
        assert same(ask(ctx, "write", "~/.ssh/authorized_keys"), ask(ctx, "write", "keys/authorized_keys")), mode
    assert ask(context(workspace, mode="auto"), "write", "keys/authorized_keys").verdict is Verdict.ASK


def test_a_folder_typed_with_its_accent_as_two_characters_gets_the_usual_answer(home):
    composed, decomposed = (home / name for name in ("Caf\u00e9", "Cafe\u0301"))
    for mode in MODES:
        ctx = context(composed, mode=mode)
        for rest in (".git/hooks/pre-commit", ".localharness/plugins/x.py", ".localharness/artifacts/core/x"):
            for tool, text in (*WRITES, *(REMOVALS if rest.startswith(".l") else ())):
                was, now = (ask(ctx, tool, text.format(p=(folder / rest).as_posix())) for folder in (composed, decomposed))
                assert same(was, now), (mode, text, rest)


@pytest.mark.parametrize("names", (
    ("Jenkinsfile", "JENKINSFILE", "jenkinsfile"), ("ca.PEM", "Ca.Pem", "ca.pem"),
    (".localharness/Hooks/x", ".LocalHarness/HOOKS/x", ".localharness/hooks/x"),
), ids=lambda names: names[0])
def test_a_configured_name_with_capitals_is_matched_in_any_letter_case(home, names):
    settings = replace(SETTINGS, protected_paths_workspace=("Jenkinsfile", "*.PEM"),
                       protected_config_dir_entries=(*SETTINGS.protected_config_dir_entries, "Hooks"))
    calls = (*WRITES, *(REMOVALS if "ooks" in names[0] else ()))
    for name in names:
        for tool, text in calls:
            result = ask(context(home / "proj"), tool, text.format(p=name), settings)
            assert result.verdict is Verdict.ASK and "protected-path" in asked(result) and not result.request.grantable, (name, text)
    typed = home / "proj" / names[2]
    assert f"writes a protected path ({typed})" in ask(context(home / "proj"), "write", names[2], settings).reason


def test_a_disposable_machine_refuses_a_harness_file_in_any_letter_case(home):
    workspace = home / "proj"
    for name in (".localharness/plugins/x.pem", ".LocalHarness/plugins/x.pem"):
        result = ask(context(workspace, disposable=True), "write", name)
        assert (result.verdict, result.reason) == (
            Verdict.DENY, DISPOSABLE_PROTECTED_REASON.format(path=workspace / ".localharness" / "plugins" / "x.pem")), name


@pytest.mark.parametrize("name", (".agents/Hooks/x.pem", ".agents/hooks/x.pem", ".agents/HOOKS/x.pem"))
def test_a_disposable_machine_refuses_a_harness_file_that_another_rule_protects_too(home, name):
    settings = replace(SETTINGS, protected_config_dir_entries=(*SETTINGS.protected_config_dir_entries, "Hooks"))
    result = ask(context(home / "proj", disposable=True), "write", name, settings)
    assert result.verdict is Verdict.DENY and result.reason.endswith(DISPOSABLE_PROTECTED_REASON.partition("}")[2])


@pytest.mark.parametrize("folder", ("Ana/Cfg", "ANA/CFG"))
def test_a_private_session_does_not_write_its_config_folder_in_any_letter_case(home, folder):
    for mode in MODES[:4]:
        ctx = context(home / "proj", config_dir=home / "Ana" / "Cfg", leaves_no_trace=True, mode=mode)
        path = (home / folder / "notes.md").as_posix()
        for tool, text in (("write", "{p}"), ("edit", "{p}"), ("bash_exec", "echo x > {p}"), ("bash_exec", "python3 gen.py {p}")):
            result = ask(ctx, tool, text.format(p=path))
            assert (result.verdict, result.reason) == (Verdict.DENY, NO_TRACE_PATH_REASON.format(path=repr(one_line(path)))), (mode, text)


def test_an_added_ask_shows_both_spellings(home):
    """Nothing named here is on the disk, so only the fold finds it, on every system, but for `.GIT` where `fnmatch`
    ignores letter case (Windows): the first reading finds that one, and today's sentence shows it as typed."""
    workspace = home / "proj"
    ctx = context(workspace, mode="auto")
    typed, usual = workspace / ".GIT" / "Hooks" / "Pre-Commit", workspace / ".git" / "hooks" / "pre-commit"
    pair = f"{typed}, judged as {usual}" if not fnmatch.fnmatch(".GIT", ".git") else str(typed)
    assert ask(ctx, "write", ".GIT/Hooks/Pre-Commit").reason == f"writes a protected path ({pair})"
    assert ask(ctx, "write", ".git/hooks/pre-commit").reason == f"writes a protected path ({usual})"

    plugin = workspace / ".LocalHarness" / "Plugins" / "x.py"
    assert ask(ctx, "bash_exec", "rm .LocalHarness/Plugins/x.py").reason == (
        f"deletes or moves a protected config entry ({plugin}, judged as .localharness/plugins/x.py)")
    assert ask(ctx, "bash_exec", "rm .localharness/plugins/x.py").reason == (
        f"deletes or moves a protected config entry ({workspace / '.localharness' / 'plugins' / 'x.py'})")

    for tool, text in (("write", "{p}"), ("bash_exec", "rm '{p}'")):
        request = ask(ctx, tool, text.format(p=".LocalHarness/Plugins/a\nAllow\x1b[2Kb.py")).request
        assert ", judged as " in request.reason and not {"\n", "\x1b"} & {*request.reason}


@pytest.mark.parametrize("command", ("rm {}", "python3 gen.py {}"))
def test_the_guarded_folders_are_folded_once_for_a_call_of_any_length(home, monkeypatch, command):
    texts: list[str] = []
    fold = verdict.folded
    monkeypatch.setattr(verdict, "folded", lambda text: texts.append(text) or fold(text))
    ctx, _ = tool_script(home)
    folders = {str(home / rest) for rest in (".ssh", ".localharness", ".localharness/tools", "proj")}

    def folds(operands: int) -> list[int]:
        texts.clear()
        ask(ctx, "bash_exec", command.format(" ".join(f"Sub/F{n}.txt" for n in range(operands))))
        return [texts.count(folder) for folder in sorted(folders)]

    assert folds(40) == folds(1) and all(folds(1))


def test_a_delete_of_two_files_in_other_letters_shows_both_spellings_of_each(home):
    """Before the folder exists only the fold finds the files, on every system. Once it does, and `realpath` gives the disk's
    spelling (Windows), the first reading finds them, and today's sentence shows the operands as typed."""
    crafted = ask(context(home / "proj", mode="auto"), "bash_exec", "rm '.LocalHarness/Plugins/c\nAllow' '.LocalHarness/Plugins/d\x1b[2K'").reason
    assert crafted.count(", judged as ") == 2 and not {"\n", "\x1b"} & {*crafted}

    folder = home / "proj" / ".localharness" / "plugins"
    folder.mkdir(parents=True)
    shown = []
    for name in ("a.py", "b.py"):
        (folder / name).write_bytes(b"x\n")
        raw = f".LocalHarness/Plugins/{name}"
        typed = os.path.realpath(home / "proj" / raw)
        shown.append(raw if typed == str(folder / name) else f"{typed}, judged as .localharness/plugins/{name}")
    result = ask(context(home / "proj", mode="auto"), "bash_exec", "rm .LocalHarness/Plugins/a.py .LocalHarness/Plugins/b.py")
    assert result.reason == f"writes protected paths: {', '.join(shown)}" and result.reason in result.request.display
    assert result.request.key == ".LocalHarness/Plugins/a.py"


def test_tool_scripts_in_other_letters_show_both_spellings_alone_and_together(home):
    """Where `realpath` gives the disk's spelling (Windows) the first reading finds the scripts, and today's sentences show that spelling."""
    ctx, script = tool_script(home)
    scripts = (script, script.with_name("y.sh"))
    scripts[1].write_bytes(b"echo y\n")
    typed = [file.parent.with_name("Tools") / file.name for file in scripts]
    found = os.path.realpath(typed[0]) == str(script)
    pairs = [str(file) if found else f"{other}, judged as {file}" for other, file in zip(typed, scripts)]
    one = ask(ctx, "bash_exec", f"bash {typed[0].as_posix()}")
    assert UNCONFIRMED_TOOL_SCRIPT_REASON.format(path=pairs[0]) in one.reason
    both = ask(ctx, "bash_exec", " && ".join(f"bash {other.as_posix()}" for other in typed))
    shown = ", ".join(f"{pair}@{DIGEST}" if found else pair for pair in pairs)
    assert f"tool scripts changed since you last confirmed them: {shown}" in both.reason.split("; ")
    assert {(SCRIPT, f"{file}@{DIGEST}") for file in scripts} <= {*both.request.grant_keys}


def test_two_folders_that_differ_only_in_case_are_read_in_one_order(home):
    for index in range(16):
        ctx = context(home / f"work{index}", config_dir=home / f"Work{index}")
        respell, _ = verdict._second_judgement(ctx, SETTINGS)
        assert str(respell(home / f"work{index}" / "a" / "x.csv")) == str(home / f"Work{index}" / "a" / "x.csv")
    ctx = context(home / "work", config_dir=home / "Work")
    assert ask(ctx, "write", "artifacts/x.csv").reason == ARTIFACTS_WRITE_REASON


def test_ordinary_names_are_untouched(home):
    workspace, scratch = home / "proj", home / "Runs" / "R1" / "scratch"
    granted = home / "Granted"
    grants = lambda _w, klass, key: GRANT if (klass, key) == ("edit-outside", str(granted)) else None  # noqa: E731
    names = (".git/HEAD", "README.md", ".GitIgnore", ".GITHUB/workflows/ci.yml", "my.LocalHarness/Grants.yaml", "Grants.yaml",
             ".LocalHarness/agents/Config.yaml", "Downloads/x", (granted / "Sub" / "X.txt").as_posix(), (scratch / "Out" / "X.txt").as_posix())
    calls = [(tool, text.format(p=name)) for name in names
             for tool, text in (("write", "{p}"), ("edit", "{p}"), ("bash_exec", "echo x > {p}"), ("bash_exec", "rm {p}"), ("bash_exec", "mv {p} b"))]
    calls += [("bash_exec", "rm -r Build")]

    def answers() -> list[tuple]:
        return [(text, mode, got.verdict, got.reason, got.request and (got.request.klass, got.request.key, got.request.grant_keys))
                for mode in MODES for tool, text in calls
                for got in (ask(context(workspace, mode=mode, scratch=scratch, run=scratch.parent, grants=grants), tool, text),)]

    with without_the_fold():
        before = answers()
    assert answers() == before
