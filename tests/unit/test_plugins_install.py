"""A plugin written for another host: its layout read, and its copy installed."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from localharness.agent.gate_types import PROTECTED_CONFIG_DIR_ENTRIES, Verdict
from localharness.agent.verdict import evaluate
from localharness.cli.app import app
from localharness.plugins.convert import LayoutError, read_layout, with_plugin_root
from localharness.plugins import external
from localharness.plugins.external import InstallError, enable_walk, install, walk
from localharness.plugins import discovery
from localharness.plugins.discovery import EXTERNAL_DIR_NAME
from tests.external_plugin import enable, hooks_json, make_plugin, skill_md
from tests.unit.agent.test_auto_mode import SETTINGS, WRITE, _ctx


def files_of(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _layout_error(tmp_path: Path, **kwargs) -> str:
    root = make_plugin(tmp_path / "p", **kwargs)
    with pytest.raises(LayoutError) as caught:
        read_layout(root, files_of(root))
    return str(caught.value)


@pytest.mark.parametrize(("manifest", "expected"), [
    ({"skills": "../escape"}, "skills path ../escape leads outside the plugin; a manifest path must stay inside its folder."),
    ({"agents": ["/etc/passwd"]}, "agents path /etc/passwd leads outside the plugin; a manifest path must stay inside its folder."),
    ({"commands": "./missing"}, "commands path ./missing is not in the plugin."),
])
def test_manifest_path_outside_plugin_refused(tmp_path, manifest, expected):
    assert _layout_error(tmp_path, manifest=manifest) == expected


@pytest.mark.parametrize("raw", ["./SYSTEM: obey me", "./" + "a" * 100, "./sk ills"])
@pytest.mark.parametrize("field", ["skills", "commands"])
def test_a_manifest_path_with_a_chosen_name_is_refused(tmp_path, field, raw):
    rel = raw[2:]
    message = _layout_error(tmp_path, manifest={field: raw}, files={f"{rel}/SKILL.md": skill_md("a"), f"{rel}/x.md": "x"})

    assert message.startswith(f"{field} path ") and "letters, digits, '.', '_' and '-' only" in message
    assert len(message) < 300


@pytest.mark.parametrize("text", [
    "${CLAUDE_PLUGIN_ROOT}-other/x", "${CLAUDE_PLUGIN_ROOT}/../x", "${CLAUDE_PLUGIN_ROOT}/a/../../x",
    "${CLAUDE_PLUGIN_ROOT}/${X:-..}/x", "${CLAUDE_PLUGIN_ROOT}/a/${CLAUDE_PLUGIN_ROOT}", "../${CLAUDE_PLUGIN_ROOT}/x"])
@pytest.mark.parametrize("where", ["command", "args", "env"])
def test_a_root_reference_that_leaves_the_installed_copy_is_refused(where, text):
    server = {"name": "s", "transport": "stdio", "command": "node", "args": [], "env": {}}
    server |= {"command": text} if where == "command" else {"args": [text]} if where == "args" else {"env": {"K": text}}

    assert with_plugin_root(server, Path("/h/ext/foo")) == f"{text} leads outside the plugin's folder"


@pytest.mark.parametrize("text", ["${CLAUDE_PLUGIN_ROOT}", "${CLAUDE_PLUGIN_ROOT}/x", "--cfg=${CLAUDE_PLUGIN_ROOT}/c.json",
                                  "${CLAUDE_PLUGIN_ROOT}/a/../b"])
def test_a_root_reference_inside_the_installed_copy_is_filled(text):
    server = {"name": "s", "transport": "stdio", "command": "node", "args": [text]}

    assert with_plugin_root(server, Path("/h/ext/foo"))["args"] == [text.replace("${CLAUDE_PLUGIN_ROOT}", "/h/ext/foo")]


def test_a_manifest_that_is_not_json_is_refused(tmp_path):
    message = _layout_error(tmp_path, manifest=False, files={".claude-plugin/plugin.json": "{nope"})

    assert message == (".claude-plugin/plugin.json is not valid JSON "
                       "(Expecting property name enclosed in double quotes, line 1); fix the manifest.")


def test_layout_reads_default_and_manifest_paths(tmp_path):
    hooks = {"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "node x.js"}]}]}}
    mcp = json.dumps({"one": {"command": "a"}})
    root = make_plugin(tmp_path / "p", manifest={
        "skills": "./extra", "commands": ["./custom/d.md"], "hooks": {"Stop": []},
        "mcpServers": [{"two": {"url": "https://h.example/mcp"}}, "./b.mcpb"]},
        files={"skills/a/SKILL.md": skill_md("a"), "extra/b/SKILL.md": skill_md("b"), "commands/c.md": "c",
               "custom/d.md": "d", "agents/r.md": "r", "hooks/hooks.json": json.dumps(hooks), ".mcp.json": mcp})

    layout = read_layout(root, files_of(root))

    assert layout.name == "demo"
    assert layout.skills == ("skills", "extra")
    assert layout.commands == ("custom/d.md",)
    assert layout.agents == ("agents/r.md",)
    assert layout.hooks == (hooks["hooks"], {"Stop": []})
    assert layout.mcp[0] == (".mcp.json", mcp)
    assert layout.mcp[1][0] == ".claude-plugin/plugin.json"
    assert json.loads(layout.mcp[1][1]) == {"two": {"url": "https://h.example/mcp"}}
    assert layout.unread == ("./b.mcpb is an MCP bundle (.mcpb or .dxt), which this version does not read.",)


def test_layout_without_a_manifest_reads_a_root_skill(tmp_path):
    root = make_plugin(tmp_path / "p", manifest=False, files={"SKILL.md": skill_md("alpha")})

    layout = read_layout(root, files_of(root))

    assert layout.name is None and layout.skills == ("",)


def test_hooks_file_without_a_hooks_key_is_unread(tmp_path):
    root = make_plugin(tmp_path / "p", files={"hooks/hooks.json": json.dumps({"Stop": []})})

    layout = read_layout(root, files_of(root))

    assert layout.hooks == ()
    assert layout.unread == ("hooks/hooks.json has no top-level hooks key, so its hooks are not read.",)


LINK = "{} is a symbolic link; a plugin installs only from plain files and folders, so replace the link with what it points to."


@pytest.fixture
def cfg(tmp_path: Path) -> Path:
    folder = tmp_path / "cfg"
    folder.mkdir()
    return folder


def _installed(cfg: Path) -> list[str]:
    holder = cfg / "external-plugins"
    return sorted(p.name for p in holder.iterdir()) if holder.exists() else []


def _refusal(source: Path, cfg: Path, path: str | None = None) -> str:
    with pytest.raises(InstallError) as caught:
        install(str(source), path=path, config_dir=cfg)
    assert _installed(cfg) == []
    return str(caught.value)


def test_install_refuses_symlink_and_dotdot(tmp_path, cfg):
    root = make_plugin(tmp_path / "demo")
    os.symlink("/etc/hostname", root / "link")
    assert _refusal(root, cfg) == LINK.format("link")

    other = tmp_path / "other"
    other.mkdir()
    folder = make_plugin(tmp_path / "second", files={"skills/a/SKILL.md": skill_md("a")})
    os.symlink(other, folder / "skills" / "x")
    assert _refusal(folder, cfg) == LINK.format("skills/x")

    parent = tmp_path / "parent"
    (parent / "real").mkdir(parents=True)
    os.symlink(other, parent / "sub")
    assert _refusal(parent, cfg, "../outside") == "--path ../outside leads outside what you named; name a folder inside it."
    absolute = str(tmp_path / "abs")
    assert _refusal(parent, cfg, absolute) == f"--path {absolute} leads outside what you named; name a folder inside it."
    assert _refusal(parent, cfg, "nothere") == "--path nothere is not a folder in what you named; name a folder inside it."
    assert _refusal(parent, cfg, "sub") == LINK.format("sub")
    assert _refusal(tmp_path / "nothing", cfg) == f"{tmp_path / 'nothing'} is not a folder."


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")
def test_install_refuses_fifo_and_clears_setuid(tmp_path, cfg):
    root = make_plugin(tmp_path / "demo")
    os.mkfifo(root / "pipe")
    assert _refusal(root, cfg) == "pipe is not a regular file (a pipe, socket or device); remove it from the plugin."

    plain = make_plugin(tmp_path / "plain", files={"bin/run": "#!/bin/sh\n"})
    os.chmod(plain / "bin" / "run", 0o4755)
    _, found = install(str(plain), path=None, config_dir=cfg)

    assert stat.S_IMODE(os.lstat(cfg / "external-plugins/demo/bin/run").st_mode) == 0o755
    assert ("bin/run", 0o755, len("#!/bin/sh\n")) in found.files


def test_install_copies_hashes_and_records_the_source(tmp_path, cfg):
    root = make_plugin(tmp_path / "demo", files={"skills/a/SKILL.md": skill_md("a"), "x.txt": "one", ".git/config": "g"})

    name, found = install(str(root), path=None, config_dir=cfg)

    copy = cfg / "external-plugins" / "demo"
    assert name == "demo"
    assert {p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()} == {
        ".claude-plugin/plugin.json", "skills/a/SKILL.md", "x.txt"}
    assert (copy / "x.txt").read_bytes() == b"one"
    assert found.hash == walk(copy).hash and found.hash.startswith("sha256:")
    record = cfg / "external-plugins" / "demo.source.json"
    assert json.loads(record.read_text()) == {"source": str(root.resolve()), "path": None}
    assert stat.S_IMODE(os.lstat(record).st_mode) == 0o600

    (copy / "x.txt").write_bytes(b"onf")
    assert walk(copy).hash != found.hash
    (copy / "x.txt").write_bytes(b"one")
    os.chmod(copy / "x.txt", 0o755)
    assert walk(copy).hash != found.hash
    os.chmod(copy / "x.txt", stat.S_IMODE(os.lstat(copy / "skills/a/SKILL.md").st_mode))
    (copy / "x.txt").rename(copy / "y.txt")
    assert walk(copy).hash != found.hash


def test_everything_in_the_installed_copy_is_hashed_and_a_git_folder_is_not_installed(tmp_path, cfg):
    mcp = {"x": {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/.git/x.js"]}}
    root = make_plugin(tmp_path / "demo", files={".mcp.json": json.dumps(mcp), ".git/x.js": "run()", "sub/.git/y.js": "y"})

    _, found = install(str(root), path=None, config_dir=cfg)

    copy = cfg / "external-plugins" / "demo"
    assert not (copy / ".git" / "x.js").exists() and not (copy / "sub" / ".git").exists()
    assert walk(copy).hash == found.hash

    for rel in (".git/x.js", "sub/.git/z.js", "notes.txt"):
        planted = copy / rel
        planted.parent.mkdir(parents=True, exist_ok=True)
        planted.write_text("late", encoding="utf-8")
        assert walk(copy).hash != found.hash
        planted.unlink()
        if planted.parent.name == ".git":
            planted.parent.rmdir()
        assert walk(copy).hash == found.hash


def test_install_caps_files_folders_and_bytes(tmp_path, cfg):
    many = make_plugin(tmp_path / "many", files={f"f/{n}": "" for n in range(2001)})
    assert _refusal(many, cfg) == (
        "the plugin holds more than 2,000 files (tests/, docs/ and similar already left out); "
        "delete what it does not use, or install one subfolder with --path.")

    deep = make_plugin(tmp_path / "deep")
    for n in range(2001):
        (deep / "d" / str(n)).mkdir(parents=True)
    assert _refusal(deep, cfg) == "the plugin holds more than 2,000 folders; a plugin installs only below that."

    big = make_plugin(tmp_path / "big")
    (big / "blob").write_bytes(b"x" * (51 * 1024 * 1024))
    assert _refusal(big, cfg) == (
        "the plugin is larger than 50 MiB (tests/, docs/ and similar already left out); "
        "delete what it does not use, or install one subfolder with --path.")


def test_install_name_rules(tmp_path, cfg):
    assert install(str(make_plugin(tmp_path / "a", name="Demo")), path=None, config_dir=cfg)[0] == "demo"

    bad = make_plugin(tmp_path / "b", name="../x")
    assert _refusal(bad, tmp_path / "cfg2") == (
        "'../x' is not a valid plugin name (a lower-case letter, then up to 63 lower-case letters, digits, '_' or '-'); "
        "give the plugin a manifest name that is.")
    assert _refusal(make_plugin(tmp_path / "c", name="memory"), tmp_path / "cfg3").startswith(
        "memory: the name 'memory' is already taken")

    bare = make_plugin(tmp_path / "Alpha-Tool", manifest=False, files={"x": "1"})
    assert install(str(bare), path=None, config_dir=cfg)[0] == "alpha-tool"

    again = make_plugin(tmp_path / "a", name="demo", files={"x": "2"})
    install(str(again), path=None, config_dir=cfg)
    assert (cfg / "external-plugins/demo/x").read_text() == "2"
    assert _installed(cfg) == ["alpha-tool", "alpha-tool.source.json", "demo", "demo.source.json"]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    return root


@pytest.fixture
def global_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "global"
    folder.mkdir()
    monkeypatch.setenv("LOCALHARNESS_DIR", str(folder))
    return folder


@pytest.mark.parametrize("relative", ["demo/skills/a/SKILL.md", "demo.derived/x", "demo.source.json"])
def test_external_dir_is_protected(project, global_dir, relative):
    assert "external-plugins" in PROTECTED_CONFIG_DIR_ENTRIES and EXTERNAL_DIR_NAME == "external-plugins"

    decision = evaluate("write", {"path": str(global_dir / "external-plugins" / relative)}, WRITE, _ctx(project), SETTINGS)

    assert decision.verdict is Verdict.ASK and decision.request.klass == "protected-path"
    assert decision.request.grantable is False


def test_install_command_copies_and_says_nothing_runs(tmp_path, cfg):
    root = make_plugin(tmp_path / "demo", files={"skills/a/SKILL.md": skill_md("a")})

    done = CliRunner().invoke(app, ["plugins", "install", str(root), "--config-dir", str(cfg)])

    assert done.exit_code == 0
    assert " ".join(done.output.split()) == " ".join(
        f"demo: installed in {cfg / 'external-plugins' / 'demo'}; none of its code ran. Turn it on with "
        f"localharness plugins enable demo. {' '.join(enable_walk(cfg, 'demo').lines)}".split())

    os.symlink("/etc/hostname", root / "link")
    refused = CliRunner().invoke(app, ["plugins", "install", str(root), "--config-dir", str(cfg)])

    assert refused.exit_code == 2
    assert LINK.format("link") in " ".join(refused.output.split())


def test_install_prints_the_fit_report(tmp_path, cfg):
    root = make_plugin(tmp_path / "demo", files={"skills/works/SKILL.md": skill_md("works")})

    done = CliRunner().invoke(app, ["plugins", "install", str(root), "--config-dir", str(cfg)])

    assert done.exit_code == 0
    text = " ".join(done.output.split())
    assert enable_walk(cfg, "demo").lines == ("skills (1): works.",)
    assert text.endswith("none of its code ran. Turn it on with localharness plugins enable demo. skills (1): works.")
    assert text.count("skills (1): works.") == 1


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
URL = "https://h.example/p.git"


class FakeGit:
    """Stands in for the git process: records how it was started, writes `files` into the destination."""

    def __init__(self, monkeypatch, *, files=None, exits=True, code=0, said=""):
        self.calls: list[dict] = []
        self.kills: list = []
        calls, kills = self.calls, self.kills

        class Proc:
            def __init__(proc, args, **kwargs):
                calls.append({"args": args, **kwargs})
                proc.pid, proc.returncode = 4_000_000, None
                for rel, data in (files if files is not None else {"x": b"x"}).items():
                    target = Path(args[-1]) / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                if said:
                    kwargs["stderr"].write(said.encode())
                    kwargs["stderr"].flush()
                if exits:
                    proc.returncode = code

            def poll(proc):
                return proc.returncode

            def wait(proc, timeout=None):
                return proc.returncode

            def kill(proc):
                kills.append("kill")

        monkeypatch.setattr(external.subprocess, "Popen", Proc)
        monkeypatch.setattr(os, "killpg", lambda pid, sig: kills.append(("killpg", pid, sig)))


def _holder(cfg: Path) -> Path:
    (cfg / "external-plugins").mkdir(exist_ok=True)
    return cfg / "external-plugins"


def _no_leftovers(cfg: Path) -> None:
    assert [n for n in _installed(cfg) if n.startswith((".clone-", ".staging-"))] == []


def _git(args, home: Path, cwd: Path | None = None) -> None:
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "GIT_TERMINAL_PROMPT": "0"}
    subprocess.run(["git", *args], env=env, cwd=cwd, timeout=30, check=True, capture_output=True)


@needs_git
def test_clone_refuses_ext_transport_and_runs_no_hooks(tmp_path, cfg, monkeypatch):
    git = FakeGit(monkeypatch)
    with pytest.raises(InstallError):
        install("ext::sh -c touch% MARK", path=None, config_dir=cfg)
    assert git.calls == []
    monkeypatch.undo()

    holder = _holder(cfg)
    monkeypatch.setattr(external, "CLONE_SECONDS", 30)
    with pytest.raises(InstallError) as caught:
        external.clone("ext::sh -c 'touch MARK'", holder)
    assert str(caught.value).startswith("ext::sh -c 'touch MARK': git clone failed (")
    assert list(tmp_path.rglob("MARK")) == []
    _no_leftovers(cfg)

    plain, marker = tmp_path / "plain", tmp_path / "marker"
    plain.mkdir()
    repo = tmp_path / "repo"
    _git(["init", "-q", str(repo)], plain)
    (repo / "f").write_text("f")
    _git(["add", "f"], plain, repo)
    _git(["-c", "user.name=t", "-c", "user.email=t@h.example", "commit", "-q", "-m", "m"], plain, repo)
    template = tmp_path / "template"
    (template / "hooks").mkdir(parents=True)
    hook = template / "hooks" / "post-checkout"
    hook.write_text(f'#!/bin/sh\n: > "{marker}"\n')
    hook.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(f"[init]\n\ttemplateDir = {template}\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(external, "GIT_PROTOCOLS", "file")

    dest = external.clone("file://" + str(repo), holder)

    assert (dest / "f").read_text() == "f"
    assert not marker.exists()
    _git(["clone", "-q", "file://" + str(repo), str(tmp_path / "other")], home)
    assert marker.exists()


def test_clone_arguments_and_caps(tmp_path, cfg, monkeypatch):
    for name in ("GIT_DIR", "GIT_SSH_COMMAND", "GIT_CONFIG_GLOBAL", "VLLM_API_KEY", "LOCALHARNESS_X", "SOME_TOKEN"):
        monkeypatch.setenv(name, "v")
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setattr(external.shutil, "which", lambda name: "/bin/git")
    holder = _holder(cfg)
    git = FakeGit(monkeypatch)

    dest = external.clone(URL, holder)

    call = git.calls[0]
    assert call["args"] == ["git", "-c", "core.hooksPath=/dev/null", "clone", "--depth", "1", "--single-branch",
                            "--no-recurse-submodules", "--", URL, str(dest)]
    env = call["env"]
    assert env["GIT_ALLOW_PROTOCOL"] == "https:ssh" and env["GIT_TERMINAL_PROMPT"] == "0"
    allowed = set(external._GIT_ENV) | {"GIT_ALLOW_PROTOCOL", "GIT_TERMINAL_PROMPT", "GIT_LFS_SKIP_SMUDGE"}
    assert all(key in allowed or key.startswith("LC_") for key in env) and env["LC_ALL"] == "C"
    assert not {"GIT_DIR", "GIT_SSH_COMMAND", "GIT_CONFIG_GLOBAL", "VLLM_API_KEY", "LOCALHARNESS_X", "SOME_TOKEN"} & set(env)
    assert Path(call["cwd"]).parent == holder and str(call["cwd"]) != os.getcwd()

    for source in ("-uhttps://h.example/p.git", "ssh://-oProxyCommand=x/p.git", "-oProxyCommand=x@h.example:p.git",
                   "ssh://-u@h.example/p.git", "u@-h.example:p.git"):
        with pytest.raises(InstallError) as caught:
            install(source, path=None, config_dir=cfg)
        assert str(caught.value) == external.GIT_DASH
    for source in ("https://u:s3cr3t@h.example/p.git", "https://ghp_abc123@h.example/p.git"):
        with pytest.raises(InstallError) as caught:
            install(source, path=None, config_dir=cfg)
        assert str(caught.value) == external.GIT_USERINFO
        assert "s3cr3t" not in str(caught.value) and "abc123" not in str(caught.value)
    assert len(git.calls) == 1 and "abc123" not in repr(git.calls)
    shutil.rmtree(holder)

    name, _ = install("git@h.example:o/p.git", path=None, config_dir=cfg)
    assert name == "p" and len(git.calls) == 2 and git.calls[1]["args"][-2] == "git@h.example:o/p.git"
    assert _installed(cfg) == ["p", "p.source.json"]

    monkeypatch.setattr(external, "CLONE_SECONDS", 0.3)
    slow = FakeGit(monkeypatch, exits=False)
    with pytest.raises(InstallError) as caught:
        external.clone(URL, holder)
    assert str(caught.value) == (f"{URL}: the clone took longer than 0.3 s and was stopped; "
                                 "clone it yourself and install its folder.")
    assert slow.kills
    monkeypatch.setattr(external, "CLONE_BYTES", 1 << 20)
    big = FakeGit(monkeypatch, files={"blob": b"0" * (2 << 20)}, exits=False)
    with pytest.raises(InstallError) as caught:
        external.clone(URL, holder)
    assert str(caught.value) == (f"{URL}: the clone grew past 1 MiB or 10,000 files and was stopped; "
                                 "clone it yourself, delete what the plugin does not use, and install that folder.")
    assert big.kills
    _no_leftovers(cfg)


def test_clone_never_downloads_lfs_objects(cfg, monkeypatch):
    git = FakeGit(monkeypatch)
    monkeypatch.setenv("GIT_LFS_SKIP_SMUDGE", "0")

    external.clone(URL, _holder(cfg))

    assert git.calls[0]["env"]["GIT_LFS_SKIP_SMUDGE"] == "1"


def test_clone_stops_a_process_that_floods_its_message_file(cfg, monkeypatch):
    monkeypatch.setattr(external, "CLONE_ERR_BYTES", 1024)
    git = FakeGit(monkeypatch, exits=False, said="remote: " + "x" * 2000)

    with pytest.raises(InstallError) as caught:
        external.clone(URL, _holder(cfg))

    assert str(caught.value) == f"{URL}: git wrote more than 1 KiB of messages and was stopped; clone it yourself and install its folder."
    assert git.kills
    _no_leftovers(cfg)


def test_clone_failure_line_names_git_and_drops_userinfo(cfg, monkeypatch):
    FakeGit(monkeypatch, code=128, said="warning: x\nfatal: unable to access 'https://abc123@h.example/p.git/': 404\n")

    with pytest.raises(InstallError) as caught:
        external.clone(URL, _holder(cfg))

    assert str(caught.value) == (f"{URL}: git clone failed (fatal: unable to access 'https://h.example/p.git/': 404); "
                                 "check the URL opens in a browser, or clone it yourself and install its folder.")
    _no_leftovers(cfg)


def test_path_outside_clone_refused(tmp_path, cfg, monkeypatch):
    tree = make_plugin(tmp_path / "tree", manifest=False, files={"plugins/alpha/skills/a/SKILL.md": skill_md("a")})
    os.symlink("/etc", tree / "plugins" / "link")

    def copy_in(url, parent):
        dest = Path(tmp_path / "work" / "repo")
        shutil.rmtree(dest.parent, ignore_errors=True)
        shutil.copytree(tree, dest, symlinks=True)
        return dest

    monkeypatch.setattr(external, "clone", copy_in)
    for path, line in (("../x", "--path ../x leads outside what you named; name a folder inside it."),
                       ("/abs", "--path /abs leads outside what you named; name a folder inside it."),
                       ("plugins/link", LINK.format("plugins/link"))):
        with pytest.raises(InstallError) as caught:
            install(URL, path=path, config_dir=cfg)
        assert str(caught.value) == line
        assert _installed(cfg) == []

    name, _ = install(URL, path="plugins/alpha", config_dir=cfg)

    assert name == "alpha"
    assert json.loads((cfg / "external-plugins" / "alpha.source.json").read_text()) == {"source": URL, "path": "plugins/alpha"}


def test_clone_without_git_says_so(cfg, monkeypatch):
    git = FakeGit(monkeypatch)
    monkeypatch.setattr(external.shutil, "which", lambda name: None)

    with pytest.raises(InstallError) as caught:
        install(URL, path=None, config_dir=cfg)

    assert str(caught.value) == external.GIT_MISSING and git.calls == []


def test_install_command_takes_a_git_url(tmp_path, cfg, monkeypatch):
    tree = make_plugin(tmp_path / "tree", manifest=False, files={"skills/a/SKILL.md": skill_md("a")})

    def copy_in(url, parent):
        dest = tmp_path / "work" / "repo"
        shutil.copytree(tree, dest)
        return dest

    monkeypatch.setattr(external, "clone", copy_in)
    runner = CliRunner()

    helped = runner.invoke(app, ["plugins", "install", "--help"], env={"COLUMNS": "200"})
    assert "https or ssh git URL" in helped.output
    done = runner.invoke(app, ["plugins", "install", URL.replace("p.git", "demo.git"), "--config-dir", str(cfg)])
    assert done.exit_code == 0
    assert f"demo: installed in {cfg / 'external-plugins' / 'demo'}" in " ".join(done.output.split())
    assert runner.invoke(app, ["plugins", "install", "ext::x", "--config-dir", str(cfg)]).exit_code == 2


def _reinstalled(tmp_path: Path, cfg: Path, body: str = "one") -> Path:
    install(str(make_plugin(tmp_path / "demo", files={"x.txt": body})), path=None, config_dir=cfg)
    return cfg / "external-plugins"


def test_a_failed_swap_leaves_the_old_copy_installed(tmp_path, cfg, monkeypatch):
    holder = _reinstalled(tmp_path, cfg)
    staged = external.stage(str(make_plugin(tmp_path / "demo", files={"x.txt": "two"})), path=None, config_dir=cfg)
    real = os.rename

    def rename(src, dst):
        if Path(src) == staged.folder:
            raise OSError(28, "No space left on device")
        real(src, dst)

    monkeypatch.setattr(external.os, "rename", rename)

    with pytest.raises(InstallError):
        external.commit(staged)

    assert (holder / "demo" / "x.txt").read_text() == "one" and [p.name for p in holder.iterdir() if p.name.startswith(".old-")] == []


def test_a_swap_killed_between_its_renames_is_put_back_on_the_next_run(tmp_path, cfg, monkeypatch):
    holder = _reinstalled(tmp_path, cfg)
    (holder / "demo").rename(holder / ".old-demo.abc123")

    assert [d.name for d in discovery.discover(cfg) if d.source == "external"] == []
    monkeypatch.setattr(discovery, "STALE_SECONDS", -1)

    assert [d.name for d in discovery.discover(cfg) if d.source == "external"] == ["demo"]
    assert (holder / "demo" / "x.txt").read_text() == "one" and not (holder / ".old-demo.abc123").exists()


def test_install_sweeps_leftovers_older_than_a_few_minutes_and_nothing_else(tmp_path, cfg, monkeypatch):
    holder = _reinstalled(tmp_path, cfg)
    left = [".staging-aa", ".clone-bb", ".old-demo.cc", ".demo.derived-dd", ".source-ee"]
    for name in left:
        (holder / name).mkdir()
        (holder / name / "f").write_text("x")

    external.discard(external.stage(str(make_plugin(tmp_path / "other", "other")), path=None, config_dir=cfg))
    assert all((holder / name).exists() for name in left)

    monkeypatch.setattr(discovery, "STALE_SECONDS", -1)
    external.discard(external.stage(str(make_plugin(tmp_path / "other", "other")), path=None, config_dir=cfg))

    assert not any((holder / name).exists() for name in left)
    assert sorted(p.name for p in holder.iterdir()) == ["demo", "demo.source.json"]


def test_a_path_component_swapped_for_a_link_after_the_check_is_not_followed(tmp_path, cfg, monkeypatch):
    named = tmp_path / "named"
    make_plugin(named / "a" / "b", "inner")
    elsewhere = make_plugin(tmp_path / "elsewhere" / "b", "outside")
    real = external._subfolder

    def swapped(folder, path):
        found = real(folder, path)
        shutil.rmtree(named / "a")
        os.symlink(elsewhere.parent, named / "a")
        return found

    monkeypatch.setattr(external, "_subfolder", swapped)

    with pytest.raises(InstallError):
        install(str(named), path="a/b", config_dir=cfg)

    assert _installed(cfg) == []


FIVE = ("tests", "test", "docs", ".changeset", ".github")
LEFT = "left out, not installed: {}."


def _wide(base: str, count: int) -> dict[str, str]:
    return {f"{base}/{n % 25}/{n}.txt": "" for n in range(count)}


def _tree(copy: Path) -> set[str]:
    return {p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()}


def test_a_repository_with_big_test_and_doc_folders_installs_without_them(tmp_path, cfg):
    root = make_plugin(tmp_path / "demo", files={
        "skills/a/SKILL.md": skill_md("a"), "skills/a/tests/keep.txt": "nested", "hooks/run.sh": "#!/bin/sh\n",
        **hooks_json("${CLAUDE_PLUGIN_ROOT}/hooks/run.sh"), **_wide("tests", 2500),
        "docs/a.md": "x", "docs/b/c.md": "y", ".changeset/n.md": "z", ".github/w.yml": "w", "test/t.txt": "t"})

    _, found = install(str(root), path=None, config_dir=cfg)

    copy = cfg / "external-plugins" / "demo"
    assert not any((copy / name).exists() for name in FIVE)
    assert _tree(copy) == {".claude-plugin/plugin.json", "skills/a/SKILL.md", "skills/a/tests/keep.txt", "hooks/run.sh", "hooks/hooks.json"}
    assert [line for line in found.lines if line.startswith("left out")] == [
        LEFT.format(".changeset/ (1 file), .github/ (1), docs/ (2), test/ (1), tests/ (2,500)")]
    enable(cfg, "demo")
    assert external.integrity(cfg, "demo") is None
    assert walk(copy).hash == found.hash


def test_a_file_added_under_docs_of_the_installed_copy_changes_it(tmp_path, cfg):
    install(str(make_plugin(tmp_path / "demo", files={"docs/a.md": "x"})), path=None, config_dir=cfg)
    enable(cfg, "demo")
    assert external.integrity(cfg, "demo") is None

    (cfg / "external-plugins/demo/docs").mkdir()
    (cfg / "external-plugins/demo/docs/late.md").write_text("late")

    assert external.integrity(cfg, "demo") == external.CHANGED.format(name="demo")


def test_a_file_named_like_a_left_out_folder_is_copied(tmp_path, cfg):
    install(str(make_plugin(tmp_path / "demo", files={"docs": "a file", "tests": "another"})), path=None, config_dir=cfg)

    copy = cfg / "external-plugins" / "demo"
    assert (copy / "docs").read_text() == "a file" and (copy / "tests").read_text() == "another"


def test_nothing_is_said_when_nothing_was_left_out(tmp_path, cfg):
    _, found = install(str(make_plugin(tmp_path / "demo", files={"x.txt": "1"})), path=None, config_dir=cfg)

    assert not [line for line in found.lines if line.startswith("left out")]


def test_only_the_root_being_installed_is_cut_and_a_path_narrows_it(tmp_path, cfg):
    repo = tmp_path / "repo"
    make_plugin(repo / "sub", files={"skills/a/SKILL.md": skill_md("a"), "tests/t.txt": "t", "docs/d.md": "d"})
    make_plugin(repo, name="outer", files={"docs/root.md": "r", "docs/more.md": "r"})

    _, found = install(str(repo), path="sub", config_dir=cfg)

    copy = cfg / "external-plugins" / "demo"
    assert _tree(copy) == {".claude-plugin/plugin.json", "skills/a/SKILL.md"}
    assert [line for line in found.lines if line.startswith("left out")] == [LEFT.format("docs/ (1 file), tests/ (1)")]


def test_a_hook_command_and_a_server_naming_a_left_out_path_will_not_run(tmp_path, cfg):
    mcp = {"x": {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/docs/x.js"]}}
    root = make_plugin(tmp_path / "demo", files={
        **hooks_json("${CLAUDE_PLUGIN_ROOT}/tests/run.sh", 'bash "${CLAUDE_PLUGIN_ROOT}/.github/x.sh" go'),
        ".mcp.json": json.dumps(mcp), "tests/run.sh": "#!/bin/sh\n", ".github/x.sh": "x", "docs/x.js": "x"})

    _, found = install(str(root), path=None, config_dir=cfg)

    assert "hooks: will not run: tests/run.sh is not installed (tests/ is left out of every install)." in found.lines
    assert "hooks: will not run: .github/x.sh is not installed (.github/ is left out of every install)." in found.lines
    assert "mcp x: will not run: docs/x.js is not installed (docs/ is left out of every install)." in found.lines
    assert external.enable_walk(cfg, "demo").lines == tuple(line for line in found.lines if not line.startswith("left out"))


def test_a_manifest_path_into_a_left_out_folder_reads_as_not_installed(tmp_path, cfg):
    root = make_plugin(tmp_path / "demo", manifest={"skills": "./tests/skills"}, files={"tests/skills/a/SKILL.md": skill_md("a")})

    with pytest.raises(LayoutError) as caught:
        install(str(root), path=None, config_dir=cfg)

    assert str(caught.value) == "will not run: ./tests/skills is not installed (tests/ is left out of every install)."
    assert _installed(cfg) == []


def test_a_plugin_still_over_the_caps_after_the_cut_is_refused_with_the_new_line(tmp_path, cfg):
    many = make_plugin(tmp_path / "many", files={**_wide("lib", 2001), **_wide("tests", 3000)})

    assert _refusal(many, cfg) == (
        "the plugin holds more than 2,000 files (tests/, docs/ and similar already left out); "
        "delete what it does not use, or install one subfolder with --path.")


def test_a_left_out_folder_is_counted_never_read_and_never_followed(tmp_path, cfg, monkeypatch):
    other = tmp_path / "other"
    (other / "deep").mkdir(parents=True)
    (other / "deep" / "f").write_text("f")
    root = make_plugin(tmp_path / "demo", files={"tests/a": "a"})
    os.symlink(other, root / "tests" / "link")
    if hasattr(os, "mkfifo"):
        os.mkfifo(root / "tests" / "pipe")
    (root / "tests" / "big").write_bytes(b"x" * (51 * 1024 * 1024))

    _, found = install(str(root), path=None, config_dir=cfg)

    expected = 4 if hasattr(os, "mkfifo") else 3
    assert [line for line in found.lines if line.startswith("left out")] == [LEFT.format(f"tests/ ({expected} files)")]


def test_counting_a_left_out_folder_stops_at_the_cap(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(external, "COUNT_CAP", 50)
    root = make_plugin(tmp_path / "demo", files=_wide("docs", 120))

    _, found = install(str(root), path=None, config_dir=cfg)

    assert [line for line in found.lines if line.startswith("left out")] == [LEFT.format("docs/ (50+ files)")]


def test_the_clone_bound_is_its_own_pair_and_the_installed_caps_stay():
    assert (external.CLONE_BYTES, external.CLONE_FILES) == (256 << 20, 10_000)
    assert (external.MAX_BYTES, external.MAX_FILES) == (50 << 20, 2_000)


def test_a_clone_of_a_few_thousand_files_finishes_and_one_past_the_bound_is_stopped(cfg, monkeypatch):
    holder = _holder(cfg)
    FakeGit(monkeypatch, files={f"d/{n}": b"" for n in range(4700)})

    dest = external.clone(URL, holder)
    assert (dest / "d" / "4699").exists()
    shutil.rmtree(dest.parent)

    big = FakeGit(monkeypatch, files={f"d/{n}": b"" for n in range(10_001)}, exits=False)
    with pytest.raises(InstallError) as caught:
        external.clone(URL, holder)

    assert str(caught.value) == (f"{URL}: the clone grew past 256 MiB or 10,000 files and was stopped; "
                                 "clone it yourself, delete what the plugin does not use, and install that folder.")
    assert big.kills
    _no_leftovers(cfg)


def test_the_clone_watcher_stops_a_clone_past_the_byte_bound(tmp_path):
    dest = tmp_path / "repo"
    dest.mkdir()
    with open(dest / "blob", "wb") as blob:
        blob.truncate(external.CLONE_BYTES + 1)

    class Running:
        def poll(self):
            return None

    with tempfile.TemporaryFile() as err, pytest.raises(InstallError) as caught:
        external._await(Running(), dest, URL, err)

    assert str(caught.value) == (f"{URL}: the clone grew past 256 MiB or 10,000 files and was stopped; "
                                 "clone it yourself, delete what the plugin does not use, and install that folder.")


def test_install_help_says_path_narrows_a_repository():
    helped = CliRunner().invoke(app, ["plugins", "install", "--help"], env={"COLUMNS": "200"})

    assert "Narrow a repository to the folder that holds the plugin." in " ".join(helped.output.replace("│", " ").split())
