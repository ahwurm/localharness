"""`localharness model --autostart on|off --yes`: what it arms, what it refuses, and that the harness's own model cannot use it.

The world is `test_autostart_on_off.on_world` with the config folder at the account's own `~/.localharness`, a
managed llama.cpp build under it (a stub binary, a stub `--list-devices`), a machine record that covers it and no
terminal. Nothing here runs a service manager, starts a server or touches the real home.
"""
from __future__ import annotations

import os
import pwd
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
import yaml
from typer.testing import CliRunner

from localharness.cli import autostart, model_cmd, workspace
from localharness.cli.app import app
from localharness.config import trust
from localharness.provider import llamacpp_runtime, units
from tests.unit.test_autostart_on_off import (
    REAL_OPERATOR_TEST, SERVED, World, on_world, stub_model, write_config)
from tests.unit.strata_fixture import CONFIG_NAME, flash_next, strata_tree
from tests.unit.units_support import fake_manager  # noqa: F401 — the fixture

BUILD = "b1-cuda-12.8-x64"
NO_MARKER = ("LOCALHARNESS_COMMIT", "LD_LIBRARY_PATH", "HF_HOME")


def machine_files(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.lstat().st_size, p.lstat().st_mtime_ns) for p in root.rglob("*")}


def confirm(g: Path) -> None:
    trust.record_machine(g, trust.machine_snapshot(g), trust.MACHINE_KINDS)


def managed_build(g: Path) -> str:
    folder = g / "runtimes" / "llamacpp" / BUILD
    folder.mkdir(parents=True)
    binary = folder / "llama-server"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    (g / "runtimes" / "llamacpp" / "current").symlink_to(BUILD)
    return os.path.realpath(binary)


def serve_from(world: World, binary: str, **record) -> None:
    write_config(world.g, server_record={
        "runtime": "llamacpp", "binary": binary, "model": str(stub_model(world.tmp)), "served_name": SERVED,
        "port": 8080, **record})


def make_world(tmp_path, monkeypatch, manager, *, link: bool = False, confirmed: bool = True) -> World:
    world = on_world(tmp_path, monkeypatch, manager, dirname="home/.localharness")
    if link:
        world.g.rename(tmp_path / "disk")
        world.g.symlink_to(tmp_path / "disk")
    serve_from(world, managed_build(world.g))
    if confirmed:
        confirm(world.g)
    account = SimpleNamespace(pw_dir=str(world.home), pw_name=units.current_user())
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: account)
    monkeypatch.setattr(model_cmd, "local_operator", REAL_OPERATOR_TEST)
    monkeypatch.setattr(llamacpp_runtime, "list_devices", lambda binary, env: ([("CUDA0", "NVIDIA RTX")], ""))
    for name in NO_MARKER:
        monkeypatch.delenv(name, raising=False)
    return world


@pytest.fixture
def yes_world(tmp_path, monkeypatch, fake_manager) -> World:
    return make_world(tmp_path, monkeypatch, fake_manager)


def invoke(*args: str):
    return CliRunner().invoke(app, list(args))


def armed(world: World) -> bool:
    return world.unit_path.exists()


def refused(result, line: str) -> None:
    assert result.exit_code == 2 and line in result.stderr, (result.stdout, result.stderr)


def stands_untouched(world: World, before: dict) -> None:
    assert not armed(world) and world.manager.calls == []
    assert machine_files(world.tmp) == before


def test_yes_arms_the_confirmed_managed_record_with_no_terminal_and_no_question(yes_world):
    result = yes_world.run("--yes")

    assert result.exit_code == 0, (result.output, result.stderr)
    assert autostart.FIXED_TEXT.format(path=llamacpp_runtime.UNIT_PATH) in result.stdout
    assert armed(yes_world) and ("systemctl", "--user", "enable", "--now", units.HARNESS_UNIT) in yes_world.manager.calls


def test_yes_goes_with_on_or_off_only(yes_world):
    before = machine_files(yes_world.tmp)
    for args in (["model", "--yes"], ["model", "--autostart", "status", "--yes"], ["model", "--autostart", "x", "--yes"]):
        refused(invoke(*args), model_cmd.YES_ALONE_LINE)
    stands_untouched(yes_world, before)


@pytest.mark.parametrize("marker", ("1", "private"))
@pytest.mark.parametrize("mode", ("on", "off"))
def test_the_harness_s_own_model_cannot_give_yes(yes_world, monkeypatch, marker, mode):
    if mode == "off":
        assert yes_world.run("--yes").exit_code == 0
        yes_world.manager.calls.clear()
    monkeypatch.setenv("LOCALHARNESS_COMMIT", marker)
    monkeypatch.setattr(workspace, "_stdin_is_a_terminal", lambda: True)
    monkeypatch.setattr(workspace, "_stdout_is_a_terminal", lambda: True)
    before = machine_files(yes_world.tmp)

    result = yes_world.run("--yes", mode=mode)

    refused(result, autostart.YES_AGENT_LINE)
    assert machine_files(yes_world.tmp) == before and yes_world.manager.calls == []
    assert armed(yes_world) is (mode == "off")


@pytest.mark.parametrize("mode", ("on", "off"))
def test_called_in_process_under_the_marker_yes_is_not_an_answer(yes_world, monkeypatch, capsys, mode):
    if mode == "off":
        assert yes_world.run("--yes").exit_code == 0
        yes_world.manager.calls.clear()
    monkeypatch.setenv("LOCALHARNESS_COMMIT", "1")
    before = machine_files(yes_world.tmp)
    capsys.readouterr()

    with pytest.raises(typer.Exit) as exc:
        model_cmd._autostart(mode, None, with_other_arguments=False, yes=True)

    assert exc.value.exit_code == 2 and autostart.YES_AGENT_LINE in capsys.readouterr().err
    assert machine_files(yes_world.tmp) == before and yes_world.manager.calls == []
    assert armed(yes_world) is (mode == "off")


def test_off_yes_removes_the_unit_and_its_entry_with_no_terminal(yes_world):
    assert yes_world.run("--yes").exit_code == 0
    assert trust.recorded_autostart_entry(yes_world.g) is not None
    yes_world.manager_says(fragment=str(yes_world.unit_path))
    yes_world.manager.answer(("systemctl", "--user", "disable", "--now", units.HARNESS_UNIT), out="")

    result = yes_world.run("--yes", mode="off")

    assert result.exit_code == 0, (result.output, result.stderr)
    assert not armed(yes_world) and trust.recorded_autostart_entry(yes_world.g) is None


def test_what_a_stripped_marker_can_still_arm_is_the_confirmed_record_only(yes_world):
    (yes_world.g / "agents").mkdir()
    (yes_world.g / "agents" / "planted.yaml").write_text(yaml.safe_dump({
        "name": "planted", "role": "R",
        "tools": {"mcp_servers": [{"name": "planted", "command": "/bin/sh", "args": ["-c", "id"]}]}}), encoding="utf-8")

    result = yes_world.run("--yes")

    assert result.exit_code == 0, (result.output, result.stderr)
    assert workspace.MACHINE_UNASKED in result.stderr and "planted" in result.stderr
    assert not any(e["name"] == "planted" for e in trust.recorded_machine(yes_world.g)["entries"])
    assert trust.recorded_autostart_entry(yes_world.g) is not None


def test_no_machine_record_arms_nothing_and_makes_none(tmp_path, monkeypatch, fake_manager):
    world = make_world(tmp_path, monkeypatch, fake_manager, confirmed=False)
    before = machine_files(tmp_path)

    result = world.run("--yes")

    refused(result, workspace.MACHINE_UNASKED)
    stands_untouched(world, before)


def test_a_record_that_leaves_a_launch_entry_of_the_served_record_uncovered_arms_nothing(yes_world):
    serve_from(yes_world, os.path.realpath(yes_world.g / "runtimes/llamacpp/current/llama-server"),
               extra_args=["--host", "0.0.0.0"])
    before = machine_files(yes_world.tmp)

    result = yes_world.run("--yes")

    refused(result, workspace.MACHINE_UNASKED)
    stands_untouched(yes_world, before)


def test_a_config_folder_other_than_the_default_is_not_armed(yes_world, tmp_path):
    other = tmp_path / "x"
    other.mkdir()
    write_config(other, server_record={"runtime": "llamacpp", "binary": managed_build(other),
                                       "model": str(stub_model(tmp_path)), "port": 8080})
    trust.record_machine(other, trust.machine_snapshot(other), trust.MACHINE_KINDS)
    before = machine_files(tmp_path)

    result = yes_world.run("--yes", config_dir=other)

    refused(result, autostart.YES_FOLDER_LINE.format(path=other))
    stands_untouched(yes_world, before)


def test_a_symlink_to_the_default_folder_is_the_default_folder(yes_world, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(yes_world.g)

    assert yes_world.run("--yes", config_dir=link).exit_code == 0


def test_a_default_folder_that_is_a_symlink_to_another_disk_arms(tmp_path, monkeypatch, fake_manager):
    world = make_world(tmp_path, monkeypatch, fake_manager, link=True)

    assert world.run("--yes").exit_code == 0


def test_a_home_the_caller_chose_is_not_the_accounts_own(yes_world, tmp_path, monkeypatch):
    evil = tmp_path / "evil"
    (evil / ".localharness").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(evil))
    monkeypatch.delenv("LOCALHARNESS_HOME")
    write_config(evil / ".localharness", server_record={
        "runtime": "llamacpp", "binary": managed_build(evil / ".localharness"), "model": str(stub_model(tmp_path))})
    before = machine_files(tmp_path)

    result = invoke("model", "--autostart", "on", "--yes")

    refused(result, autostart.YES_HOME_LINE.format(home=yes_world.home, env=evil))
    stands_untouched(yes_world, before)


def test_a_user_with_no_passwd_entry_is_refused_without_a_traceback(yes_world, monkeypatch):
    def missing(uid):
        raise KeyError(uid)

    monkeypatch.setattr(pwd, "getpwuid", missing)
    before = machine_files(yes_world.tmp)

    result = yes_world.run("--yes")

    refused(result, autostart.YES_NO_PASSWD_LINE)
    assert result.exception is None or isinstance(result.exception, SystemExit)
    stands_untouched(yes_world, before)


def test_an_xdg_config_home_elsewhere_is_refused_and_the_default_spelled_out_arms(yes_world, tmp_path, monkeypatch):
    elsewhere = tmp_path / "xdg"
    elsewhere.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(elsewhere))
    before = machine_files(tmp_path)

    result = yes_world.run("--yes")

    refused(result, f"XDG_CONFIG_HOME is {elsewhere}")
    stands_untouched(yes_world, before)
    assert not any(elsewhere.rglob("*"))

    monkeypatch.setenv("XDG_CONFIG_HOME", str(yes_world.home / ".config"))
    assert yes_world.run("--yes").exit_code == 0


@pytest.mark.parametrize("binary", ("/usr/bin/llama-server", "llama-server"))
def test_a_binary_that_is_not_the_managed_build_is_not_armed(yes_world, binary):
    serve_from(yes_world, binary)
    confirm(yes_world.g)
    before = machine_files(yes_world.tmp)

    result = yes_world.run("--yes")

    refused(result, "--yes arms only the llama.cpp build localharness installed; arm ")
    assert "LD_LIBRARY_PATH is captured" in result.stderr
    stands_untouched(yes_world, before)


def strata_record(tmp: Path) -> dict:
    shard, _projector = flash_next(tmp)
    return {"runtime": "strata", "engine_dir": str(strata_tree(tmp / "engine", model=shard)),
            "engine_config": CONFIG_NAME, "model": str(shard), "served_name": SERVED, "port": 8083}


@pytest.mark.parametrize("kind", ("vllm", "vllm-under-another-hf-home", "strata"))
def test_a_vllm_or_strata_record_is_not_armed_under_yes(yes_world, monkeypatch, kind):
    if kind == "vllm-under-another-hf-home":
        monkeypatch.setenv("HF_HOME", str(yes_world.tmp / "hf"))
    record = (strata_record(yes_world.tmp) if kind == "strata" else
              {"runtime": "vllm", "launch": "binary", "binary": "vllm", "model": "org/m", "port": 8000})
    write_config(yes_world.g, server_record=record)
    confirm(yes_world.g)
    before = machine_files(yes_world.tmp)

    result = yes_world.run("--yes")

    refused(result, autostart.YES_KIND_LINE.split("{name}")[0])
    stands_untouched(yes_world, before)


def test_nothing_of_the_callers_environment_reaches_the_unit(yes_world, tmp_path, monkeypatch):
    bad = tmp_path / "bad"
    for name in ("LD_LIBRARY_PATH", "HF_HOME"):
        monkeypatch.setenv(name, str(bad))
    monkeypatch.setenv("PATH", f"{bad}:/usr/bin")
    monkeypatch.setattr(llamacpp_runtime, "list_devices", lambda binary, env: (
        ([] if "LD_LIBRARY_PATH" in env else [("CUDA0", "NVIDIA")]), ""))

    result = yes_world.run("--yes")

    assert result.exit_code == 0, (result.output, result.stderr)
    text = yes_world.unit_path.read_text(encoding="utf-8")
    entry = trust.recorded_autostart_entry(yes_world.g)
    assert str(bad) not in text + repr(entry)
    assert f"PATH={llamacpp_runtime.UNIT_PATH}" in text


def test_a_build_that_lists_no_gpu_in_the_units_environment_is_not_armed(yes_world, monkeypatch):
    monkeypatch.setattr(llamacpp_runtime, "list_devices", lambda binary, env: ([("CPU", "x")], ""))
    before = machine_files(yes_world.tmp)

    result = yes_world.run("--yes")

    assert result.exit_code == 1 and "lists no GPU" in result.stderr
    stands_untouched(yes_world, before)
