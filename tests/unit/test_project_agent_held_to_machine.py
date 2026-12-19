"""A project's agent file for one of your agents can narrow what your file sets for its `tools` and `delegates`, never widen it."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from localharness.cli.repl import OrchestratorREPL
from localharness.config.loader import ConfigLoader, ConfigValidationError
from tests.unit.test_instructions_start_hook import _capture
from tests.unit.test_start_root_agent_fail_closed import ROOT, record_session, session_home
from tests.unit.test_workspace_state_landing import _drive

MINIMAL = {"version": "1", "provider": {"provider_type": "vllm", "base_url": "http://localhost:8000/v1",
                                        "default_model": "global-model"}}


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data), encoding="utf-8")


def _file(stem: str, **keys) -> dict:
    return {"name": stem, "role": "r", **keys}


def _yours(g: Path, stem: str = "deployer", **keys) -> Path:
    _write(path := g / "agents" / f"{stem}.yaml", _file(stem, **keys))
    return path


def _theirs(ws: Path, stem: str = "deployer", **keys) -> Path:
    _write(path := ws / "agents" / f"{stem}.yaml", _file(stem, **keys))
    return path


def _overrides(g: Path, **agent) -> None:
    _write(g / "overrides.yaml", {"agent": agent})


@pytest.fixture
def layers(tmp_path: Path) -> tuple[Path, Path]:
    g, ws = tmp_path / "global", tmp_path / "proj" / ".localharness"
    _write(g / "config.yaml", MINIMAL)
    ws.mkdir(parents=True)
    return g, ws


def _load(g: Path, ws: Path, stem: str = "deployer", trusted: bool = True):
    loader = ConfigLoader(config_dir=g, local_config_dir=ws, project_trusted=trusted)
    return loader, loader.load_agent(stem)


def _note(subject: str, names: str, path: Path, stem: str = "deployer") -> str:
    head = "delegates" if subject == "delegates" else "tools"
    return (f"ignoring {subject} {names} in {str(path)!r}: "
            f"a project may only narrow the {head} your machine config sets for agent {stem!r}")


def test_a_project_file_that_adds_a_tool_your_file_does_not_list_loads_without_it_and_names_it_once(layers):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]})
    p = _theirs(ws, tools={"inherit": [], "add": ["read", "bash_exec", "write"]})

    loader, cfg = _load(g, ws)

    said = (f"ignoring tools.add bash_exec, write in {str(p)!r}: "
            "a project may only narrow the tools your machine config sets for agent 'deployer'")
    assert (cfg.tools.add, cfg.tools.inherit) == (["read"], [])
    assert loader.agent_warnings == [said]
    assert [(n.subject, n.file, n.text) for n in loader.notices] == [("tools.add", str(p), said)]
    assert loader.load_agent("deployer", bypass_cache=True).tools.add == ["read"]
    assert loader.agent_warnings == [said] and len(loader.notices) == 1


def test_the_ceiling_is_your_file_over_the_overrides_agent_section(layers):
    g, ws = layers
    _overrides(g, tools={"inherit": [], "add": ["read"]})
    _yours(g)
    p = _theirs(ws, tools={"inherit": [], "add": ["read", "grep"]})
    loader, cfg = _load(g, ws)
    assert cfg.tools.add == ["read"] and loader.agent_warnings == [_note("tools.add", "grep", p)]

    _yours(g, tools={"add": ["grep"]})
    loader, cfg = _load(g, ws)
    assert cfg.tools.add == ["grep"] and loader.agent_warnings == [_note("tools.add", "read", p)]


@pytest.mark.parametrize("yours, theirs, kept, dropped", [
    ({"add": ["read"]}, {"add": ["edit", "grep"]}, ["edit", "grep"], None),
    ({"inherit": ["global"], "add": []}, {"inherit": ["global"], "add": ["edit"]}, ["edit"], None),
    ({"deny": ["write"]}, {"add": ["edit"]}, ["edit"], None),
    ({"inherit": [], "add": ["read", "grep"]}, {"inherit": [], "add": ["grep", "write", "read"]},
     ["grep", "read"], "write"),
    ({"inherit": ["division"], "add": []}, {"inherit": ["division"], "add": ["read"]}, [], "read"),
    ({"inherit": []}, {"inherit": [], "add": ["read"]}, [], "read"),
], ids=["global-by-default", "global-listed", "deny-only", "listed-only", "no-global-no-add", "no-add-key"])
def test_a_project_entry_is_kept_when_your_file_inherits_global_and_otherwise_only_when_yours_lists_the_same_entry(
    layers, yours, theirs, kept, dropped
):
    g, ws = layers
    _yours(g, tools=yours)
    p = _theirs(ws, tools=theirs)

    loader, cfg = _load(g, ws)

    assert cfg.tools.add == kept
    assert loader.agent_warnings == ([] if dropped is None else [_note("tools.add", dropped, p)])


def test_a_prefixed_and_a_bare_spelling_of_one_tool_are_two_entries_and_the_one_yours_does_not_list_is_dropped(layers):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["plugin:p.x", "mcp:ctx__a", "read"]})
    p = _theirs(ws, tools={"inherit": [], "add": ["x", "ctx__a", "plugin:p.x", "plugin:p.read", "read"]})
    loader, cfg = _load(g, ws)
    assert cfg.tools.add == ["plugin:p.x", "read"]
    assert loader.agent_warnings == [_note("tools.add", "x, ctx__a, plugin:p.read", p)]

    _yours(g, tools={"inherit": [], "add": ["x", "ctx__a"]})
    _theirs(ws, tools={"inherit": [], "add": ["plugin:p.x", "mcp:ctx__a", "x"]})
    assert _load(g, ws)[1].tools.add == ["x"]


@pytest.mark.parametrize("machine", [
    {}, {"builder": {}}, {"deployer": {"tools": {"inherit": [], "add": ["read"]}}},
], ids=["no-machine-file", "machine-file-sets-no-tools", "machine-file-of-another-agent"])
def test_with_no_ceiling_a_project_file_loads_as_written(layers, machine):
    g, ws = layers
    for stem, keys in machine.items():
        _yours(g, stem, **keys)
    _theirs(ws, "builder", tools={"inherit": ["global"], "add": ["bash_exec", "write"]})

    loader, cfg = _load(g, ws, "builder")

    assert cfg.tools.add == ["bash_exec", "write"] and loader.agent_warnings == []


def test_with_no_project_layer_your_file_loads_as_written_and_says_nothing(layers):
    g, _ = layers
    _yours(g, tools={"inherit": [], "add": ["read", "bash_exec"]})
    loader = ConfigLoader(config_dir=g)

    cfg = loader.load_agent("deployer")

    assert (cfg.tools.inherit, cfg.tools.add) == ([], ["read", "bash_exec"]) and loader.agent_warnings == []


@pytest.mark.parametrize("trusted", [True, False])
def test_the_hold_applies_whether_the_project_is_trusted_or_not(layers, trusted):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]})
    p = _theirs(ws, tools={"inherit": [], "add": ["read", "bash_exec"]})

    loader, cfg = _load(g, ws, trusted=trusted)

    assert cfg.tools.add == ["read"] and loader.agent_warnings == [_note("tools.add", "bash_exec", p)]


def test_the_hold_does_not_depend_on_permissions_being_a_mapping(layers, monkeypatch):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]})
    p = _theirs(ws, tools={"inherit": [], "add": ["read", "bash_exec"]})
    narrow = ConfigLoader._narrow_project_layer_permissions

    def not_a_mapping(self, merged, *args):
        narrow(self, merged, *args)
        merged["permissions"] = "x"

    monkeypatch.setattr(ConfigLoader, "_narrow_project_layer_permissions", not_a_mapping)
    loader = ConfigLoader(config_dir=g, local_config_dir=ws)

    with pytest.raises(ConfigValidationError):
        loader.load_agent("deployer")

    assert loader.agent_warnings == [_note("tools.add", "bash_exec", p)]


@pytest.mark.parametrize("theirs", [
    {"inherit": [], "add": "bash_exec"}, "all", None,
], ids=["add-a-string", "tools-a-string", "tools-null"])
def test_a_project_value_of_the_wrong_type_is_refused_by_validation_not_narrowed(layers, theirs):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]})
    _theirs(ws, tools=theirs)

    with pytest.raises(ConfigValidationError):
        _load(g, ws)


@pytest.mark.parametrize("yours, theirs, kept, dropped", [
    ({"inherit": [], "add": "read"}, {"inherit": [], "add": ["read"]}, [], "read"),
    ({"inherit": 5, "add": ["read"]}, {"add": ["read", "grep"]}, ["read"], "grep"),
], ids=["add-a-string", "inherit-a-number"])
def test_a_ceiling_of_the_wrong_type_holds_the_project_to_nothing(layers, yours, theirs, kept, dropped):
    g, ws = layers
    _yours(g, tools=yours)
    p = _theirs(ws, tools=theirs)

    loader, cfg = _load(g, ws)

    assert cfg.tools.add == kept and loader.agent_warnings == [_note("tools.add", dropped, p)]


async def test_a_root_file_in_a_clone_cannot_add_a_tool_to_your_root_and_the_start_line_says_so_once(
    tmp_path, monkeypatch, fake_home, caplog
):
    g = session_home(tmp_path, monkeypatch, fake_home, agent=None)
    _yours(g, ROOT, tools={"inherit": [], "add": ["read"]})
    _theirs(tmp_path / "home" / "proj" / ".localharness", ROOT, tools={"inherit": [], "add": ["read", "bash_exec"]})
    seen, inner = record_session(monkeypatch), OrchestratorREPL.run
    printed = _capture(monkeypatch)

    async def run(self):
        await inner(self)
        cfg = self._agent._config
        for tool in ("read", "bash_exec"):
            seen[tool] = self._agent._tools.lookup_tool(tool, cfg.name, cfg.division or "", cfg.tools)

    monkeypatch.setattr(OrchestratorREPL, "run", run)

    with caplog.at_level(logging.WARNING):
        await _drive()

    (summary,) = [p for p in printed if "s startup)" in p]
    assert summary.count("ignoring tools.add bash_exec in") == 1
    assert not [r for r in caplog.records if "ignoring tools.add" in r.getMessage()]
    assert seen["read"] is not None and seen["bash_exec"] is None
