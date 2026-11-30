"""A plugin written for another host: its layout read, and its copy installed."""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from localharness.agent.gate_types import PROTECTED_CONFIG_DIR_ENTRIES, Verdict
from localharness.agent.verdict import evaluate
from localharness.cli.app import app
from localharness.plugins.convert import LayoutError, read_layout
from localharness.plugins.external import InstallError, install, walk
from localharness.plugins.discovery import EXTERNAL_DIR_NAME
from tests.external_plugin import make_plugin, skill_md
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


def test_install_caps_files_folders_and_bytes(tmp_path, cfg):
    many = make_plugin(tmp_path / "many", files={f"f/{n}": "" for n in range(2001)})
    assert _refusal(many, cfg) == "the plugin holds more than 2,000 files; a plugin installs only below that."

    deep = make_plugin(tmp_path / "deep")
    for n in range(2001):
        (deep / "d" / str(n)).mkdir(parents=True)
    assert _refusal(deep, cfg) == "the plugin holds more than 2,000 folders; a plugin installs only below that."

    big = make_plugin(tmp_path / "big")
    (big / "blob").write_bytes(b"x" * (51 * 1024 * 1024))
    assert _refusal(big, cfg) == "the plugin is larger than 50 MiB; a plugin installs only below that."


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
        f"demo: installed in {cfg / 'external-plugins' / 'demo'}; none of its code ran, and none of it loads.".split())

    os.symlink("/etc/hostname", root / "link")
    refused = CliRunner().invoke(app, ["plugins", "install", str(root), "--config-dir", str(cfg)])

    assert refused.exit_code == 2
    assert LINK.format("link") in " ".join(refused.output.split())
