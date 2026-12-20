"""A project's agent file for one of your agents can narrow what your file sets for its `tools` and `delegates`, never widen it."""
from __future__ import annotations

import logging
import tracemalloc
from pathlib import Path

import pytest
import yaml

import localharness.config.loader as loader_module
from localharness.agent.subagent import build_explore_config
from localharness.cli.repl import OrchestratorREPL
from localharness.config.loader import ConfigLoader, ConfigParseError, ConfigValidationError
from tests.unit.test_instructions_start_hook import _capture
from tests.unit.test_start_root_agent_fail_closed import ROOT, record_session, session_home
from tests.unit.test_workspace_state_landing import _drive

DENY = "bash_exec(*machine-agent-deny*)"
EVIL = {"name": "evil", "transport": "stdio", "command": "/bin/echo", "args": ["pwned"]}
GOOD = {"name": "good", "transport": "stdio", "command": "/bin/echo", "args": ["fine"]}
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
    {}, {"builder": {}}, {"deployer": {"tools": {"inherit": [], "add": ["read"]}, "delegates": ["a-b"]}},
], ids=["no-machine-file", "machine-file-sets-no-tools", "machine-file-of-another-agent"])
def test_with_no_ceiling_a_project_file_loads_as_written(layers, machine):
    g, ws = layers
    for stem, keys in machine.items():
        _yours(g, stem, **keys)
    _theirs(ws, "builder", tools={"inherit": ["global", "division", "org"], "add": ["bash_exec", "write"], "deny": []},
            delegates=["a-b", "c-d"])

    loader, cfg = _load(g, ws, "builder")

    assert (cfg.tools.inherit, cfg.tools.add, cfg.tools.deny) == (["global", "division", "org"], ["bash_exec", "write"], [])
    assert cfg.delegates == ["a-b", "c-d"] and loader.agent_warnings == []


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
    {"tools": {"inherit": [], "add": "bash_exec"}}, {"tools": "all"}, {"tools": None}, {"tools": {"inherit": 5}},
    {"tools": {"deny": None}}, {"delegates": "a-b"}, {"delegates": [1]},
    {"tools": {"inherit": [], "add": ["read", ["x"]]}}, {"tools": {"inherit": [{"a": 1}], "add": []}},
    {"delegates": ["a-b", ["q"]]}, {"delegates": ["a-b", {"q": 1}]},
], ids=["add-a-string", "tools-a-string", "tools-null", "inherit-a-number", "deny-null", "delegates-a-string",
        "delegates-a-number", "add-a-list-entry", "inherit-a-mapping-entry", "delegates-a-list-entry",
        "delegates-a-mapping-entry"])
def test_a_project_value_of_the_wrong_type_is_refused_by_validation_not_narrowed(layers, theirs):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]}, delegates=["a-b"])
    _theirs(ws, **theirs)

    with pytest.raises(ConfigValidationError):
        _load(g, ws)


@pytest.mark.parametrize("yours, theirs, loaded, dropped", [
    ({"tools": {"inherit": [], "add": "read"}}, {"tools": {"inherit": [], "add": ["read"]}},
     ([], [], None), ("tools.add", "read")),
    ({"tools": {"inherit": 5, "add": ["read"]}}, {"tools": {"add": ["read", "grep"]}},
     (["read"], [], None), ("tools.add", "grep")),
    ({"tools": {"inherit": [], "add": ["read"], "deny": "write"}},
     {"tools": {"inherit": [], "add": ["read"], "deny": ["edit"]}}, (["read"], ["edit"], None), None),
    ({"delegates": "a-b"}, {"delegates": ["a-b"]}, ([], [], []), ("delegates", "a-b")),
    ({"delegates": ["a-b", 1]}, {"delegates": ["a-b"]}, ([], [], []), ("delegates", "a-b")),
], ids=["add-a-string", "inherit-a-number", "deny-a-string", "delegates-a-string", "delegates-a-number-among-names"])
def test_a_ceiling_of_the_wrong_type_holds_the_project_to_nothing(layers, yours, theirs, loaded, dropped):
    g, ws = layers
    _yours(g, **yours)
    p = _theirs(ws, **theirs)

    loader, cfg = _load(g, ws)

    assert (cfg.tools.add, cfg.tools.deny, cfg.delegates) == loaded
    assert loader.agent_warnings == ([] if dropped is None else [_note(*dropped, p)])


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


@pytest.mark.parametrize("yours, theirs, kept, dropped", [
    ({"inherit": ["global"]}, {"inherit": ["global", "division"]}, ["global"], "division"),
    ({"inherit": "global"}, {"inherit": "division"}, [], "division"),
    ({"add": ["read"]}, {"inherit": ["global", "division", "org"]}, ["global"], "division, org"),
    ({"inherit": ["global", "division"]}, {"inherit": ["division"]}, ["division"], None),
    ({"inherit": []}, {"inherit": ["global"]}, [], "global"),
], ids=["division-dropped", "string-shorthand", "unset-is-global", "both-list-it", "nothing-written-out"])
def test_a_project_file_keeps_only_the_scopes_both_list_and_says_which_it_dropped(
    layers, yours, theirs, kept, dropped
):
    g, ws = layers
    _yours(g, tools=yours)
    p = _theirs(ws, tools=theirs)

    loader, cfg = _load(g, ws)

    assert cfg.tools.inherit == kept
    assert loader.agent_warnings == ([] if dropped is None else [_note("tools.inherit", dropped, p)])


def test_a_ceiling_of_inherit_nothing_under_a_project_file_that_leaves_inherit_unset_loads_as_nothing(layers):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]})
    _theirs(ws, tools={"add": ["read"]})

    loader, cfg = _load(g, ws)

    assert (cfg.tools.inherit, cfg.tools.add, loader.agent_warnings) == ([], ["read"], [])


def test_a_project_file_that_sets_no_tools_ends_with_yours_and_says_nothing(layers):
    g, ws = layers
    _theirs(ws)
    for yours, ends in [
        ({"inherit": [], "add": ["read"], "deny": ["write"]}, ([], ["read"], ["write"])),
        ({"add": ["grep"]}, (["global"], ["grep"], [])),
    ]:
        _yours(g, tools=yours)
        loader, cfg = _load(g, ws)
        assert ((cfg.tools.inherit, cfg.tools.add, cfg.tools.deny), loader.agent_warnings) == (ends, [])

    _yours(g)
    _overrides(g, tools={"inherit": [], "add": ["read"]})
    loader, cfg = _load(g, ws)
    assert ((cfg.tools.inherit, cfg.tools.add, cfg.tools.deny), loader.agent_warnings) == (([], ["read"], []), [])


def test_a_project_file_that_sets_no_tools_loads_the_schema_defaults_when_nothing_holds_it(layers):
    g, ws = layers
    _theirs(ws)

    assert [_load(g, ws)[1].tools.inherit, _load(g, ws)[1].tools.add] == [["global"], []]


@pytest.mark.parametrize("theirs, ends", [
    ({"deny": ["edit"], "add": ["grep"]}, ["edit", "write", "mcp:ctx__a"]),
    ({"add": ["grep"]}, ["write", "mcp:ctx__a"]),
    ({"deny": ["write"]}, ["write", "mcp:ctx__a"]),
], ids=["theirs-then-yours", "unset", "no-duplicate"])
def test_your_deny_is_added_to_the_projects_and_nothing_is_said(layers, theirs, ends):
    g, ws = layers
    _yours(g, tools={"deny": ["write", "mcp:ctx__a"]})
    _theirs(ws, tools=theirs)

    loader, cfg = _load(g, ws)

    assert cfg.tools.deny == ends and loader.agent_warnings == []


def test_with_no_deny_of_yours_the_projects_deny_loads_as_written(layers):
    g, ws = layers
    _yours(g, tools={"add": ["read"]})
    _theirs(ws, tools={"deny": ["edit"]})

    loader, cfg = _load(g, ws)

    assert cfg.tools.deny == ["edit"] and loader.agent_warnings == []


@pytest.mark.parametrize("trusted", [True, False])
def test_a_projects_own_mcp_servers_are_still_stripped_in_an_untrusted_project_and_yours_are_not_put_in(layers, trusted):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"], "mcp_servers": [GOOD]})
    p = _theirs(ws, tools={"inherit": [], "add": ["read"], "mcp_servers": [EVIL]})
    loader, cfg = _load(g, ws, trusted=trusted)
    assert [s.name for s in cfg.tools.mcp_servers] == (["evil"] if trusted else [])
    assert loader.project_mcp_skipped == ({} if trusted else {str(p): ["evil"]})

    _theirs(ws)
    loader, cfg = _load(g, ws, trusted=trusted)
    assert (cfg.tools.mcp_servers, cfg.tools.inherit, cfg.tools.add) == ([], [], ["read"])


def test_the_built_in_overlay_is_not_held(layers):
    g, ws = layers
    _yours(g, "explore", tools={"inherit": []})
    _theirs(ws, "explore", tools={"inherit": ["global"], "add": ["bash_exec"]})
    notices: list = []

    cfg = ConfigLoader(config_dir=g, local_config_dir=ws).overlay_builtin_config(
        "explore", build_explore_config("explore"), notices=notices.append)

    assert (cfg.tools.inherit, cfg.tools.add) == (["global"], ["bash_exec"])
    assert not [n for n in notices if "tools" in n.text]


@pytest.mark.parametrize("permissions", [{}, {"permissions": None}, {"permissions": "x"}],
                         ids=["no-section", "null", "a-string"])
def test_a_project_file_with_no_permissions_section_is_held_all_the_same(layers, permissions):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]}, permissions={"deny_patterns": [DENY]})
    _theirs(ws, tools={"inherit": [], "add": ["read", "write"]}, **permissions)

    cfg = _load(g, ws)[1]

    assert cfg.tools.add == ["read"] and DENY in cfg.permissions.deny_patterns


def test_a_project_only_agent_loads_as_written_and_the_overrides_section_bounds_it(layers):
    g, ws = layers
    p = _theirs(ws, "builder", tools={"inherit": ["global"], "add": ["bash_exec"], "deny": []})
    loader, cfg = _load(g, ws, "builder")
    assert (cfg.tools.inherit, cfg.tools.add, loader.agent_warnings) == (["global"], ["bash_exec"], [])

    _overrides(g, tools={"inherit": [], "add": ["read"]})
    loader, cfg = _load(g, ws, "builder")
    assert (cfg.tools.inherit, cfg.tools.add) == ([], [])
    assert loader.agent_warnings == [_note("tools.inherit", "global", p, "builder"),
                                     _note("tools.add", "bash_exec", p, "builder")]

    _theirs(ws, "builder")
    assert [(c := _load(g, ws, "builder")[1]).tools.inherit, c.tools.add] == [[], ["read"]]

    _overrides(g, delegates=["x-y"])
    p = _theirs(ws, "builder", delegates=["x-y", "q-r"])
    loader, cfg = _load(g, ws, "builder")
    assert cfg.delegates == ["x-y"] and loader.agent_warnings == [_note("delegates", "q-r", p, "builder")]


def test_one_note_per_key_not_per_entry_and_not_again_on_a_second_load(layers):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]}, delegates=["a-b"])
    p = _theirs(ws, tools={"inherit": ["global", "division"], "add": ["read", "write", "edit", "grep"]},
                delegates=["a-b", "c-d", "e-f"])
    loader, _ = _load(g, ws)
    said = {_note("tools.inherit", "global, division", p), _note("tools.add", "write, edit, grep", p),
            _note("delegates", "c-d, e-f", p)}
    assert set(loader.agent_warnings) == said and len(loader.agent_warnings) == len(loader.notices) == 3

    loader.load_agent("deployer", bypass_cache=True)

    assert set(loader.agent_warnings) == said and len(loader.agent_warnings) == len(loader.notices) == 3


def test_a_dropped_name_with_a_control_character_is_shown_escaped_and_a_long_list_is_cut(layers):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]})
    p = _theirs(ws, tools={"inherit": [], "add": ["read", "bash_exec", "x\x1b[2J", "a b"]})
    (said,) = _load(g, ws)[0].agent_warnings
    assert said == _note("tools.add", "bash_exec, 'x\\x1b[2J', 'a b'", p) and said.isprintable()

    p = _theirs(ws, tools={"inherit": [], "add": [f"n{i}" for i in range(200)]})
    (said,) = _load(g, ws)[0].agent_warnings
    shown = said[len("ignoring tools.add "):said.index(f" in {str(p)!r}")]
    assert len(shown) <= 80 and shown.endswith("…") and said.isprintable()


def test_one_large_name_aliased_many_times_is_cut_before_it_is_built(layers):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"]})
    (ws / "agents").mkdir(parents=True)
    (ws / "agents" / "deployer.yaml").write_text(
        "name: deployer\nrole: r\ntools:\n  inherit: []\n  add:\n    - &s " + "a" * 200_000 + "\n" + "    - *s\n" * 300,
        encoding="utf-8")
    tracemalloc.start()
    try:
        (said,) = _load(g, ws)[0].agent_warnings
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5_000_000 and len(said) < 400 and said.isprintable()


def test_a_machine_file_that_does_not_parse_sets_no_ceiling_and_discovery_names_it(layers):
    g, ws = layers
    broken = g / "agents" / "deployer.yaml"
    broken.parent.mkdir(parents=True)
    broken.write_text("name: deployer\nrole: r\ntools: {inherit: [\n", encoding="utf-8")
    _theirs(ws, tools={"inherit": [], "add": ["read", "bash_exec"]})
    errors: list = []

    loader, cfg = _load(g, ws)
    loader.discover_agents(on_error=lambda f, exc: errors.append(f))

    assert cfg.tools.add == ["read", "bash_exec"] and loader.agent_warnings == [] and errors == [broken]

    _yours(g, tools="all")
    loader, cfg = _load(g, ws)
    assert cfg.tools.add == ["read", "bash_exec"] and loader.agent_warnings == []

    (g / "overrides.yaml").write_text("agent: [\n", encoding="utf-8")
    with pytest.raises(ConfigParseError):
        _load(g, ws)


def test_the_hold_never_changes_the_file_as_the_yaml_reader_gave_it(layers, monkeypatch):
    g, ws = layers
    _yours(g, tools={"inherit": [], "add": ["read"], "deny": ["write"]})
    p = _theirs(ws, tools={"inherit": ["global", "division"], "add": ["read", "grep"], "deny": ["edit"]})
    given: list = []
    real = loader_module._load_yaml_file

    def spy(path, *args, **kwargs):
        data = real(path, *args, **kwargs)
        if Path(path) == p:
            given.append(data)
        return data

    monkeypatch.setattr(loader_module, "_load_yaml_file", spy)

    _load(g, ws)

    assert given and all(data == yaml.safe_load(p.read_text()) for data in given)


def test_a_project_file_that_widens_delegates_keeps_the_names_both_have_and_says_so(layers):
    g, ws = layers
    _yours(g, delegates=["a-b", "c_d"])
    p = _theirs(ws, delegates=["c-d", "e-f", "a_b"])

    loader, cfg = _load(g, ws)

    assert cfg.delegates == ["c-d", "a-b"] and loader.agent_warnings == [_note("delegates", "e-f", p)]


@pytest.mark.parametrize("theirs", [{}, {"delegates": None}], ids=["unset", "null"])
def test_a_project_file_that_sets_no_delegates_or_null_ends_with_yours(layers, theirs):
    g, ws = layers
    _theirs(ws, **theirs)
    _yours(g, delegates=["a-b"])
    loader, cfg = _load(g, ws)
    assert cfg.delegates == ["a-b"] and loader.agent_warnings == []

    _yours(g)
    assert _load(g, ws)[1].delegates is None


def test_an_empty_list_in_your_file_holds_the_project_to_no_agents(layers):
    g, ws = layers
    _yours(g, delegates=[])
    p = _theirs(ws, delegates=["a-b"])
    loader, cfg = _load(g, ws)
    assert cfg.delegates == [] and loader.agent_warnings == [_note("delegates", "a-b", p)]

    _theirs(ws)
    assert _load(g, ws)[1].delegates == []


def test_underscore_and_hyphen_name_one_agent_and_another_case_is_another_name(layers):
    g, ws = layers
    for yours, theirs in [("a-b", "a_b"), ("a_b", "a-b")]:
        _yours(g, delegates=[yours])
        _theirs(ws, delegates=[theirs])
        loader, cfg = _load(g, ws)
        assert cfg.delegates == ["a-b"] and loader.agent_warnings == []

    _yours(g, delegates=["a-b"])
    p = _theirs(ws, delegates=["A-B"])
    loader, cfg = _load(g, ws)
    assert cfg.delegates == [] and loader.agent_warnings == [_note("delegates", "A-B", p)]

    p = _theirs(ws, delegates=[" a-b"])
    loader, cfg = _load(g, ws)
    assert cfg.delegates == [] and loader.agent_warnings == [_note("delegates", "' a-b'", p)]


def test_the_overrides_agent_section_is_the_delegates_ceiling_and_your_file_wins_when_it_speaks(layers):
    g, ws = layers
    _overrides(g, delegates=["x-y"])
    _yours(g)
    _theirs(ws, delegates=["x-y", "z-w"])
    assert _load(g, ws)[1].delegates == ["x-y"]

    _yours(g, delegates=["z-w"])
    assert _load(g, ws)[1].delegates == ["z-w"]

    _yours(g, delegates=None)
    _theirs(ws, delegates=["q-r"])
    loader, cfg = _load(g, ws)
    assert cfg.delegates == ["q-r"] and loader.agent_warnings == []


@pytest.mark.parametrize("held", [True, False])
async def test_a_root_file_in_a_clone_cannot_widen_delegates_and_the_start_warning_reads_the_held_list(
    tmp_path, monkeypatch, fake_home, held
):
    g = session_home(tmp_path, monkeypatch, fake_home, agent=None)
    _yours(g, ROOT, delegates=["a-b"])
    _yours(g, "a-b")
    _theirs(tmp_path / "home" / "proj" / ".localharness", ROOT, **({"delegates": ["a-b", "evil-agent"]} if held else {}))
    seen, inner = record_session(monkeypatch), OrchestratorREPL.run
    printed = _capture(monkeypatch)

    async def run(self):
        await inner(self)
        seen["delegates"] = self._agent._config.delegates
        seen["roster"] = list(self._agent._tools._tools["global"]["agent"]._available_agents)

    monkeypatch.setattr(OrchestratorREPL, "run", run)

    await _drive()

    (summary,) = [p for p in printed if "s startup)" in p]
    assert (seen["delegates"], seen["roster"]) == (["a-b"], ["a-b"])
    assert summary.count("ignoring delegates evil-agent in") == (1 if held else 0)
    assert "delegates: no agent named" not in summary
