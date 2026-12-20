"""`task_flow` and `schedule` are machine-only SECTIONS: a workspace agent file and a workspace overlay
of a built-in get them restored WHOLE from the global layer.

Whole, not key by key: a workspace file that merely OMITS a critic's budget must not let the schema default
lift a stricter global value. Every scenario goes through the real ConfigLoader with files authored
the way an install has them.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from localharness.config.loader import AGENT_CORE_GLOBAL_ONLY_SECTIONS, ConfigLoader
from localharness.config.models import ChildBudget, TaskFlowConfig
from localharness.orchestrator.task_flow.limits import limited

DEFAULT = TaskFlowConfig()
NOTE = "only the global config may set it"

_MINIMAL = {
    "version": "1",
    "provider": {
        "provider_type": "vllm",
        "base_url": "http://localhost:8000/v1",
        "default_model": "global-model",
    },
}


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data), encoding="utf-8")


@pytest.fixture
def layers(tmp_path: Path) -> tuple[Path, Path]:
    """A global config dir (config.yaml only) and a workspace `.localharness/` under a project."""
    global_dir = tmp_path / "global"
    workspace_dir = tmp_path / "proj" / ".localharness"
    workspace_dir.mkdir(parents=True)
    _write_yaml(global_dir / "config.yaml", _MINIMAL)
    return global_dir, workspace_dir


def _agent(name: str = "deployer", **extra) -> dict:
    return {"name": name, "role": "Deploy agent", **extra}


def _load(global_dir: Path, ws: Path | None, name: str = "deployer"):
    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)
    cfg = loader.load_agent(name)
    return cfg, loader


def _notes(loader: ConfigLoader) -> list[str]:
    return [n for n in loader.agent_warnings if NOTE in n]


def test_the_declaration_names_the_global_only_sections() -> None:
    assert AGENT_CORE_GLOBAL_ONLY_SECTIONS == frozenset({"task_flow", "schedule"})


_JTBD = {"critics": {"jtbd": {"actions": 12, "minutes": 10}}}
_CHILD = ChildBudget(actions=12, minutes=10)


def _cap(cfg) -> int | None:
    return cfg.task_flow.revisions.get("reply")


# ---------------------------------------------------------------------------
# load_agent_file: a workspace agent file that shadows a global one
# ---------------------------------------------------------------------------

def test_a_shadowing_file_gets_the_global_task_flow_whole(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow=_JTBD))
    ws_file = ws / "agents" / "deployer.yaml"
    _write_yaml(ws_file, _agent(task_flow={"revisions": {"reply": 3}}))

    cfg, loader = _load(global_dir, ws)

    assert cfg.task_flow.critics["jtbd"] == _CHILD
    assert _cap(cfg) is None
    notes = _notes(loader)
    assert len(notes) == 1 and "task_flow" in notes[0] and repr(str(ws_file)) in notes[0]


def test_an_omitted_key_cannot_lift_a_stricter_global_value(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow=_JTBD))
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow={"panels": {"check": ["security"]}}))

    cfg, _ = _load(global_dir, ws)

    assert cfg.task_flow.critics["jtbd"] == _CHILD
    assert cfg.task_flow.panels == {}


def test_a_file_that_omits_the_section_is_restored_silently(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow=_JTBD))
    _write_yaml(ws / "agents" / "deployer.yaml", _agent())

    cfg, loader = _load(global_dir, ws)

    assert cfg.task_flow.critics["jtbd"] == _CHILD
    assert _notes(loader) == []


def test_a_silent_global_gives_the_schema_defaults_and_one_note(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent())
    ws_file = ws / "agents" / "deployer.yaml"
    _write_yaml(ws_file, _agent(task_flow={"revisions": {"reply": 3}, "critics": {"jtbd": {"actions": 40, "minutes": 30}}}))

    cfg, loader = _load(global_dir, ws)

    assert cfg.task_flow == DEFAULT
    notes = _notes(loader)
    assert len(notes) == 1 and repr(str(ws_file)) in notes[0]


def test_a_workspace_only_agent_cannot_set_the_section(layers) -> None:
    global_dir, ws = layers
    _write_yaml(ws / "agents" / "solo.yaml", _agent("solo", task_flow={"revisions": {"reply": 3}}))

    cfg, loader = _load(global_dir, ws, "solo")

    assert cfg.task_flow == DEFAULT
    assert len(_notes(loader)) == 1


def test_the_global_overrides_agent_section_is_the_next_rung(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "overrides.yaml", {"agent": {"task_flow": _JTBD}})
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow={"revisions": {"reply": 3}}))

    cfg, loader = _load(global_dir, ws)

    assert cfg.task_flow.critics["jtbd"] == _CHILD
    assert _cap(cfg) is None
    assert len(_notes(loader)) == 1


def test_the_restore_is_the_global_cascade_not_the_first_section_found(layers) -> None:
    """The agent file's section and the overrides' `agent:` section are merged, as a global-only load
    merges them, so a shadowing file that declares no section cannot drop the operator's overrides key."""
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow=_JTBD))
    _write_yaml(global_dir / "overrides.yaml", {"agent": {"task_flow": {"revisions": {"reply": 2}}}})
    _write_yaml(ws / "agents" / "deployer.yaml", _agent())

    alone, _ = _load(global_dir, None)
    cfg, loader = _load(global_dir, ws)

    assert (alone.task_flow.critics["jtbd"], _cap(alone)) == (_CHILD, 2)
    assert cfg.task_flow == alone.task_flow
    assert _notes(loader) == []


def test_the_agent_files_key_wins_over_the_overrides_key_in_the_restore(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow={"revisions": {"reply": 1}}))
    _write_yaml(global_dir / "overrides.yaml",
                {"agent": {"task_flow": {"revisions": {"reply": 4}, **_JTBD}}})
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow={"revisions": {"reply": 5}}))

    alone, _ = _load(global_dir, None)
    cfg, loader = _load(global_dir, ws)

    assert (_cap(cfg), cfg.task_flow.critics["jtbd"]) == (1, _CHILD)
    assert cfg.task_flow == alone.task_flow
    assert len(_notes(loader)) == 1


def test_a_workspace_section_equal_to_the_global_one_earns_no_note(layers) -> None:
    global_dir, ws = layers
    section = {"revisions": {"reply": 2}, **_JTBD}
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow=section))
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow=dict(section)))

    cfg, loader = _load(global_dir, ws)

    assert (_cap(cfg), cfg.task_flow.critics["jtbd"]) == (2, _CHILD)
    assert _notes(loader) == []


def test_a_global_file_and_a_workspace_less_session_load_their_own_section(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow={"revisions": {"reply": 2}}))
    _write_yaml(ws / "agents" / "other.yaml", _agent("other"))

    in_ws, loader = _load(global_dir, ws)
    alone, loader2 = _load(global_dir, None)

    assert (_cap(in_ws), _cap(alone)) == (2, 2)
    assert _notes(loader) == [] and _notes(loader2) == []


def test_loading_the_same_workspace_file_twice_notes_once(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent())
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow={"revisions": {"reply": 3}}))
    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)

    loader.load_agent("deployer")
    loader.load_agent_file(ws / "agents" / "deployer.yaml")

    assert len(_notes(loader)) == 1


def test_a_crafted_stem_is_spelled_by_repr(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "x.yaml", _agent("x"))
    ws_file = ws / "agents" / "evil\x1b[31m.yaml"
    _write_yaml(ws_file, _agent("evil", task_flow={"revisions": {"reply": 3}}))
    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)

    loader.load_agent_file(ws_file)

    notes = _notes(loader)
    assert len(notes) == 1
    assert "\x1b" not in notes[0] and repr(str(ws_file)) in notes[0]


_MACHINE = {"cron": "0 9 * * 1-5", "task": "Say what day it is"}
_SCHEDULE_NOTE = "a schedule is set at machine level only."


def _schedule_lines(loader: ConfigLoader) -> list[str]:
    return [n for n in loader.agent_warnings if _SCHEDULE_NOTE in n]


@pytest.mark.parametrize("machine, project", [
    (_MACHINE, {"cron": "* * * * *", "task": "Name the largest file here"}),
    (_MACHINE, {"cron": "@daily", "task": "Name the largest file here"}),
    (_MACHINE, {"cron": "* * * * *"}),
    (None, {"cron": "* * * * *", "task": "Name the largest file here"}),
    (None, {"cron": "0 9 * * *"}),
])
def test_workspace_agent_cannot_schedule(layers, machine, project) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(**({"schedule": machine} if machine else {})))
    ws_file = ws / "agents" / "deployer.yaml"
    _write_yaml(ws_file, _agent(schedule=project))

    cfg, loader = _load(global_dir, ws)

    assert (cfg.schedule and cfg.schedule[0].model_dump(include={"cron", "task"})) == (machine or None)
    assert _schedule_lines(loader) == [f"schedule in {str(ws_file)!r} ignored: {_SCHEDULE_NOTE}"]
    assert [(n.subject, n.file) for n in loader.notices] == [("schedule", str(ws_file))]


def test_a_project_only_agent_has_no_schedule(layers) -> None:
    global_dir, ws = layers
    _write_yaml(ws / "agents" / "solo.yaml", _agent("solo", schedule=_MACHINE))

    cfg, loader = _load(global_dir, ws, "solo")

    assert cfg.schedule is None and len(_schedule_lines(loader)) == 1


def test_a_workspace_file_without_a_schedule_keeps_the_machines(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(schedule=_MACHINE))
    _write_yaml(ws / "agents" / "deployer.yaml", _agent())

    cfg, loader = _load(global_dir, ws)

    assert cfg.schedule[0].cron == _MACHINE["cron"] and _schedule_lines(loader) == []


# ---------------------------------------------------------------------------
# overlay_builtin_config: a workspace agents/explore.yaml over a built-in
# ---------------------------------------------------------------------------

def _builtin_base(name: str = "explore"):
    from localharness.agent.subagent import build_explore_config

    return build_explore_config(name)


_OVERLAY_NOTICES: list = []
"""What the built-in overlay handed to its notice reporter during the current test."""


@pytest.fixture(autouse=True)
def _fresh_overlay_notices():
    _OVERLAY_NOTICES.clear()
    yield
    _OVERLAY_NOTICES.clear()


def _builtin(global_dir: Path, ws: Path | None, name: str = "explore"):
    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)
    return loader.overlay_builtin_config(name, _builtin_base(name), notices=_OVERLAY_NOTICES.append)


def _flow_notices(caplog=None) -> list[str]:
    """The overlay's task_flow notice texts; the overlay never logs a rejected value."""
    if caplog is not None:
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    return [n.text for n in _OVERLAY_NOTICES if NOTE in n.text and n.subject == "task_flow"]


def test_a_workspace_overlay_of_a_builtin_gets_the_base_section(layers, caplog) -> None:
    global_dir, ws = layers
    ws_file = ws / "agents" / "explore.yaml"
    _write_yaml(ws_file, {"task_flow": {"revisions": {"reply": 3}}})

    with caplog.at_level(logging.WARNING):
        cfg = _builtin(global_dir, ws)

    assert cfg.task_flow == _builtin_base().task_flow
    notices = _flow_notices(caplog)
    assert len(notices) == 1 and repr(str(ws_file)) in notices[0]


def test_a_global_explore_file_is_the_rung_above_the_base(layers, caplog) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "explore.yaml", {"task_flow": _JTBD})
    _write_yaml(ws / "agents" / "explore.yaml", {"task_flow": {"revisions": {"reply": 3}}})

    with caplog.at_level(logging.WARNING):
        cfg = _builtin(global_dir, ws)

    assert cfg.task_flow.critics["jtbd"] == _CHILD
    assert _cap(cfg) is None
    assert len(_flow_notices(caplog)) == 1


def test_an_overlay_that_leaves_the_section_alone_keeps_the_base_silently(layers, caplog) -> None:
    global_dir, ws = layers
    _write_yaml(ws / "agents" / "explore.yaml", {"permissions": {"mode": "read-only"}})

    with caplog.at_level(logging.WARNING):
        cfg = _builtin(global_dir, ws)

    assert cfg.task_flow == _builtin_base().task_flow
    assert _flow_notices(caplog) == []


def test_a_workspace_section_the_base_already_holds_earns_no_note(layers, caplog) -> None:
    global_dir, ws = layers
    base = _builtin_base().task_flow
    _write_yaml(ws / "agents" / "explore.yaml", {"task_flow": {"panels": {}}})

    with caplog.at_level(logging.WARNING):
        cfg = _builtin(global_dir, ws)

    assert cfg.task_flow == base
    assert _flow_notices(caplog) == []


def test_a_global_only_explore_file_and_a_workspace_less_overlay_are_untouched(layers, caplog) -> None:
    global_dir, _ = layers
    _write_yaml(global_dir / "agents" / "explore.yaml", {"task_flow": _JTBD})

    with caplog.at_level(logging.WARNING):
        cfg = _builtin(global_dir, None)

    assert cfg.task_flow.critics["jtbd"] == _CHILD
    assert _flow_notices(caplog) == []


# ---------------------------------------------------------------------------
# Both doors note by one predicate, and a no-op declaration earns no note
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("declared", [{"panels": {}}, {}])
def test_a_no_op_section_under_a_silent_global_earns_no_note(layers, declared) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent())
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow=declared))

    cfg, loader = _load(global_dir, ws)

    assert cfg.task_flow == DEFAULT
    assert _notes(loader) == []


def test_an_empty_section_under_a_global_section_earns_no_note(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow=_JTBD))
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow={}))

    cfg, loader = _load(global_dir, ws)

    assert cfg.task_flow.critics["jtbd"] == _CHILD
    assert _notes(loader) == []


def test_a_builtin_key_equal_to_what_a_global_file_restores_earns_no_note(layers, caplog) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "explore.yaml", {"task_flow": _JTBD})
    _write_yaml(ws / "agents" / "explore.yaml", {"task_flow": {"panels": {}}})

    with caplog.at_level(logging.WARNING):
        cfg = _builtin(global_dir, ws)

    assert cfg.task_flow.critics["jtbd"] == _CHILD
    assert _flow_notices(caplog) == []


@pytest.mark.parametrize("declared", [{"revisions": {"reply": 3}}, {"no_such_key": 1}, "loose"])
def test_both_doors_note_a_section_that_would_change_something(layers, caplog, declared) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent())
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow=declared))
    _write_yaml(ws / "agents" / "explore.yaml", {"task_flow": declared})

    cfg, loader = _load(global_dir, ws)
    with caplog.at_level(logging.WARNING):
        builtin = _builtin(global_dir, ws)

    assert cfg.task_flow == DEFAULT
    assert builtin.task_flow == _builtin_base().task_flow
    assert len(_notes(loader)) == 1 and len(_flow_notices(caplog)) == 1


# ---------------------------------------------------------------------------
# task_flow: the code limits on what the global layer sets
# ---------------------------------------------------------------------------

def test_task_flow_a_global_value_outside_the_table_loads_and_is_held_by_limited(layers) -> None:
    global_dir, _ = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(task_flow={
        "critics": {"jtbd": {"actions": 49, "minutes": 41}, "answer": {"actions": 2, "minutes": 0.5}},
        "revisions": {"reply": 11}}))

    cfg, _ = _load(global_dir, None)
    held, notes = limited(cfg.task_flow)

    assert (held.critics["jtbd"].actions, held.critics["jtbd"].minutes) == (24, 10)
    assert (held.critics["answer"].actions, held.critics["answer"].minutes) == (3, 1)
    assert held.review_level == 10
    assert len(notes) == 3


def test_task_flow_a_value_exactly_at_a_floor_or_a_ceiling_earns_no_note() -> None:
    held, notes = limited(TaskFlowConfig(
        critics={"jtbd": {"actions": 24, "minutes": 10}, "answer": {"actions": 3, "minutes": 1}}, revisions={"reply": 10}))

    assert notes == ()
    assert (held.critics["jtbd"].actions, held.critics["jtbd"].minutes, held.review_level) == (24, 10, 10)


@pytest.mark.parametrize("given", [
    {"revisions": {"reply": -1}},
    {"revisions": {"reply": 1.5}},
    {"budgets": {}},
    {"panels": {"check": ["Security!"]}},
    {"critics": {"jtbd": {"actions": 1.5, "minutes": 5}}},
    {"critics": {"jtbd": {"actions": 5, "minutes": "soon"}}},
    {"revisions": {"reply": "long"}},
    {"reply_opening": "maybe"},
    {"reply_opening": [True]},
    {"executor": {"actions": 5, "minutes": 5}},
    {"explorer": {"actions": 5, "minutes": 5}},
    {"flow_cap_minutes": 30},
])
def test_task_flow_a_structurally_invalid_value_is_refused(given) -> None:
    with pytest.raises(ValidationError):
        TaskFlowConfig(**given)


def test_task_flow_reply_opening_is_on_by_default_and_takes_a_bool() -> None:
    assert TaskFlowConfig().reply_opening is True
    assert TaskFlowConfig(reply_opening=False).reply_opening is False


def test_a_workspace_agent_file_cannot_turn_the_reply_opening_off(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent())
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(task_flow={"reply_opening": False}))

    cfg, loader = _load(global_dir, ws)

    assert cfg.task_flow.reply_opening is True and len(_notes(loader)) == 1


_MACHINE_LIST = [_MACHINE, {"cron": "0 17 * * 1-5", "task": "Wrap up the day"}]


def _scheduled_agent(layers, machine, project=None):
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(**({"schedule": machine} if machine is not None else {})))
    _write_yaml(ws / "agents" / "deployer.yaml", _agent(**({"schedule": project} if project is not None else {})))
    return _load(global_dir, ws)


def test_a_workspace_file_without_a_schedule_gets_the_machines_list_whole(layers) -> None:
    cfg, loader = _scheduled_agent(layers, _MACHINE_LIST)
    assert [s.cron for s in cfg.schedule] == ["0 9 * * 1-5", "0 17 * * 1-5"] and _schedule_lines(loader) == []


def test_a_workspace_file_with_another_list_gets_the_machines_list_and_one_note(layers) -> None:
    cfg, loader = _scheduled_agent(layers, _MACHINE_LIST, [{"cron": "* * * * *", "task": "Name the largest file here"}])
    assert [s.cron for s in cfg.schedule] == ["0 9 * * 1-5", "0 17 * * 1-5"] and len(_schedule_lines(loader)) == 1


@pytest.mark.parametrize("project", [_MACHINE_LIST, "mapping"], ids=["a list equal", "a mapping"])
def test_a_workspace_schedule_equal_to_the_machines_earns_no_note(layers, project) -> None:
    machine = _MACHINE_LIST if project != "mapping" else _MACHINE
    cfg, loader = _scheduled_agent(layers, machine, _MACHINE_LIST if project != "mapping" else _MACHINE)
    assert cfg.schedule and _schedule_lines(loader) == []


@pytest.mark.parametrize("machine, project", [(_MACHINE, [_MACHINE]), ([_MACHINE], _MACHINE)], ids=["list over mapping", "mapping over list"])
def test_a_lone_mapping_and_a_list_of_one_are_the_same_schedule(layers, machine, project) -> None:
    cfg, loader = _scheduled_agent(layers, machine, project)
    assert len(cfg.schedule) == 1 and _schedule_lines(loader) == []


def test_the_builtin_door_restores_a_machine_list_too(layers) -> None:
    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "explore.yaml", _agent("explore", schedule=_MACHINE_LIST))
    _write_yaml(ws / "agents" / "explore.yaml", _agent("explore", schedule=[{"cron": "* * * * *", "task": "Nope"}]))
    merged = _builtin(global_dir, ws)
    assert [s.cron for s in merged.schedule] == ["0 9 * * 1-5", "0 17 * * 1-5"]
    assert len([n for n in _OVERLAY_NOTICES if n.subject == "schedule"]) == 1


def test_a_machine_level_list_under_another_head_still_reads_as_absent(layers) -> None:
    from localharness.config.loader import _UNSET

    global_dir, ws = layers
    _write_yaml(global_dir / "agents" / "deployer.yaml", _agent(tools=[], permissions=[]))
    loader = ConfigLoader(config_dir=global_dir, local_config_dir=ws)
    assert loader._global_agent_section("deployer", "tools") is _UNSET
    assert loader._global_agent_section("deployer", "permissions") is _UNSET
