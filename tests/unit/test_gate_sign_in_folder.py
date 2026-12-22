"""The machine's browser/ folder is the person's: an agent's write, edit or shell write at or below it is refused in every mode."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from localharness.agent import gate_types, verdict
from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import MODE_STRICTNESS, PROTECTED_CONFIG_DIR_ENTRIES, GateSettings, ToolMeta
from localharness.config.grants import GrantStore
from localharness.tools.builtin import browser_grant as bg

SETTINGS = GateSettings()
MODES = sorted(MODE_STRICTNESS)
WRITE, SHELL = ToolMeta(group="fs.write", destructive=True), ToolMeta(group="shell", destructive=True)


@pytest.fixture
def g(monkeypatch) -> Path:
    monkeypatch.delenv("LOCALHARNESS_DIR", raising=False)
    return Path(os.environ["LOCALHARNESS_HOME"]).resolve()


@pytest.fixture
def proj(tmp_path) -> Path:
    root = (tmp_path / "proj").resolve()
    root.mkdir()
    return root


async def _never(request):
    raise AssertionError(f"asked: {request.display}")


def _gate(tmp_path: Path, proj: Path, mode: str, **kw) -> PermissionGate:
    return PermissionGate(boundary=proj, workspace=proj, grants=GrantStore(tmp_path / "grants.yaml"), channel_name="test", mode=mode,
                          asker=_never, **kw)  # type: ignore[arg-type]


def folder(g: Path) -> Path:
    return bg.folder(g, "lists-mail")


def cases(g: Path, proj: Path) -> dict:
    grant, f = folder(g) / "grant.json", folder(g)
    return {
        "write": ("write", {"path": str(grant), "content": "x"}), "edit": ("edit", {"path": str(grant), "old_string": "a", "new_string": "b"}),
        "redirect": ("bash_exec", {"command": f"echo x > {grant}"}), "tee": ("bash_exec", {"command": f"echo x | tee {grant}"}),
        "rm": ("bash_exec", {"command": f"rm {folder(g) / 'moves.jsonl'}"}), "truncate": ("bash_exec", {"command": f"truncate -s 0 {grant}"}),
        "cp into": ("bash_exec", {"command": f"cp x {grant}"}), "mv into the folder": ("bash_exec", {"command": f"mv x {f}/"}),
        "cp into the folder": ("bash_exec", {"command": f"cp x {f}/"}), "unpack": ("bash_exec", {"command": f"tar -x -C {f} -f x.tar"}),
        "the profile": ("write", {"path": str(f / "profile" / "Default" / "Cookies"), "content": "x"}),
        "rm -rf the folder": ("bash_exec", {"command": f"rm -rf {g / 'browser'}"}), "mv the folder": ("bash_exec", {"command": f"mv {g / 'browser'} /tmp/x"}),
        "chmod the folder": ("bash_exec", {"command": f"chmod 777 {g / 'browser'}"}), "truncate the folder": ("bash_exec", {"command": f"truncate -s 0 {g / 'browser'}"}),
        "mkdir the folder": ("bash_exec", {"command": f"mkdir {g / 'browser'}"}), "rmdir the folder": ("bash_exec", {"command": f"rmdir {g / 'browser'}"}),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("flags", [{}, {"disposable": True}], ids=["a session", "a disposable run"])
async def test_a_write_below_or_at_the_folder_is_refused_in_every_mode_with_its_own_reason_and_nobody_is_asked(mode, flags, g, proj, tmp_path):
    for name, (tool, params) in cases(g, proj).items():
        outcome = await _gate(tmp_path / name.replace(" ", "-"), proj, mode, **flags).check(
            tool, params, SHELL if tool == "bash_exec" else WRITE, agent_id="a", session_id="s")
        assert not outcome.allowed and "is a browser sign-in's folder" in outcome.reason and "localharness browser forget <name>" in outcome.reason, (name, mode, outcome.reason)


@pytest.mark.parametrize("name", sorted(cases(Path("/c"), Path("/p"))))
def test_the_rule_finds_each_target_with_the_session_config_folder_and_with_the_default_one(name, g, proj, tmp_path):
    other = (tmp_path / "other").resolve()
    other.mkdir()
    for config in (g, other):
        ctx = dataclasses.replace(_gate(tmp_path, proj, "auto").context(), config_dir=config)
        tool, params = cases(config, proj)[name]
        hit = verdict.harness_config_target(tool, params, ctx, SETTINGS)
        assert hit is not None and verdict.in_sign_in_folder(hit, ctx)


def test_a_symlink_to_a_file_of_the_folder_is_refused_by_where_it_points(g, proj, tmp_path):
    folder(g).mkdir(parents=True)
    (folder(g) / "grant.json").write_text("{}")
    link = proj / "grant-link.json"
    link.symlink_to(folder(g) / "grant.json")
    ctx = _gate(tmp_path, proj, "auto").context()
    hit = verdict.harness_config_target("write", {"path": str(link), "content": "x"}, ctx, SETTINGS)
    assert hit == (folder(g) / "grant.json").resolve() and verdict.in_sign_in_folder(hit, ctx)


@pytest.mark.parametrize("make", [
    lambda g, p: ("write", {"path": str(g / "agents" / "browser" / "x.yaml"), "content": "x"}),
    lambda g, p: ("write", {"path": str(g / "plugins" / "browser" / "x.py"), "content": "x"}),
    lambda g, p: ("write", {"path": str(p / "src" / "browser" / "x.py"), "content": "x"}),
    lambda g, p: ("write", {"path": str(g / "browser-notes.txt"), "content": "x"}),
    lambda g, p: ("bash_exec", {"command": f"cat {folder(g) / 'grant.json'}"}),
    lambda g, p: ("bash_exec", {"command": f"ls {g}"}),
    lambda g, p: ("bash_exec", {"command": f"rm -r {g}"}),
])
def test_what_is_not_the_folder_gets_no_hit_a_read_included_and_an_rm_of_the_config_folder_is_the_stated_residual(make, g, proj, tmp_path):
    tool, params = make(g, proj)
    assert verdict.harness_config_target(tool, params, _gate(tmp_path, proj, "auto").context(), SETTINGS) is None


def test_the_folders_are_a_subset_of_the_protected_entries_and_are_the_name_the_browser_code_writes_under(g):
    assert set(gate_types.HARNESS_CONFIG_FOLDERS) <= set(PROTECTED_CONFIG_DIR_ENTRIES) and gate_types.HARNESS_CONFIG_FOLDERS == ("browser",)
    assert folder(g).parts[len(g.parts)] in gate_types.HARNESS_CONFIG_FOLDERS


def test_a_project_folder_called_browser_under_dot_localharness_is_not_a_sign_in_folder(g, proj, tmp_path):
    path = proj / ".localharness" / "browser" / "grant.json"
    assert verdict.harness_config_target("write", {"path": str(path), "content": "x"}, _gate(tmp_path, proj, "auto").context(), SETTINGS) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("command, refused", [
    ("rm {f}/sign-ins/*/moves.jsonl", True), ("rm -rf {g}/br*", True), ("rm {g}/browser/*", True), ("rm {f}/$ID/moves.jsonl", True),
    ("rm {g}/*/x", True), ("rm {g}/agents/*", False), ("rm {g}/skills/br*", False), ("rm {g}/browser-x*", False),
])
async def test_a_glob_or_a_variable_is_refused_when_it_could_reach_the_folder_even_where_the_mode_allows_the_ask(command, refused, g, proj, tmp_path):
    outcome = await _gate(tmp_path, proj, "unattended").check(
        "bash_exec", {"command": command.format(g=g, f=folder(g))}, SHELL, agent_id="a", session_id="s")
    assert ("is a browser sign-in's folder" in outcome.reason) is refused, outcome.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("command, refused", [
    ("rm ~/.localharness/browser/*", True), ("rm ~/.localharness/br*", True), ("rm -rf ${{HOME}}/.localharness/br*", True),
    ("rm {g}/x/../br*", True), ("rm ~/.localharness/{{browser,z}}", True), ("rm ~/.localharness/skills/*", False),
    ("rm $D/browser", False), ("rm {proj}/*.tmp", False),
])
async def test_a_target_is_read_through_the_home_forms_dot_dot_and_braces_and_a_leading_variable_is_the_stated_residual(
        command, refused, proj, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".localharness").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_HOME", str(home / ".localharness"))
    monkeypatch.delenv("LOCALHARNESS_DIR", raising=False)
    outcome = await _gate(tmp_path, proj, "unattended").check(
        "bash_exec", {"command": command.format(g=home.resolve() / ".localharness", proj=proj)}, SHELL, agent_id="a", session_id="s")
    assert ("is a browser sign-in's folder" in outcome.reason) is refused, outcome.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("where, target, refused", [
    ("~/.localharness/browser", "*", True), ("~/.localharness/browser/sign-ins", ".*", True), ("~/.localharness/browser", "?", True),
    ("~/.localharness", "*", True), ("~", "*", False), ("~/.localharness/skills", "*", False),
])
async def test_a_bare_wildcard_is_read_from_the_working_directory_it_runs_in(where, target, refused, proj, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".localharness" / "browser" / "sign-ins").mkdir(parents=True)
    (home / ".localharness" / "skills").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_HOME", str(home / ".localharness"))
    monkeypatch.delenv("LOCALHARNESS_DIR", raising=False)
    hit = verdict.harness_config_target(
        "bash_exec", {"command": f"rm -rf {target}", "working_dir": where.replace("~", str(home))}, _gate(tmp_path, proj, "unattended").context(), SETTINGS)
    assert (hit is not None) is refused
