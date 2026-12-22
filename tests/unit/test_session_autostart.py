"""Turning the Discord session's user unit off and asking what it is doing."""
from __future__ import annotations

import os
import shutil
import stat
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from localharness.cli import autostart, schedule, session_autostart as sa, start_cmd
from localharness.cli.app import app
from localharness.config import trust
from localharness.config.loader import ConfigLoader
from localharness.core.filelock import try_lock
from localharness.plugins import resolve
from localharness.provider import units
from tests.unit.trust_support import never_asked
from tests.unit.units_support import FakeManager, fake_manager  # noqa: F401 — the fixture

INTERPRETER = "/opt/lh/bin/python"
SHELL_PATH = "/usr/local/bin:/usr/bin:/bin"
RELOAD = ("systemctl", "--user", "daemon-reload")
ENABLE_SESSION = ("systemctl", "--user", "enable", units.SESSION_UNIT)
ENABLE_NOW_SESSION = ("systemctl", "--user", "enable", "--now", units.SESSION_UNIT)
RESTART_SESSION = ("systemctl", "--user", "restart", units.SESSION_UNIT)
SHOW = ("systemctl", "--user", "show", "-p", units._STATE_PROPS, "--", units.SESSION_UNIT)


@dataclass
class World:
    tmp: Path
    home: Path
    cfg: Path
    folder: Path
    lingering: Path
    manager: FakeManager
    monkeypatch: pytest.MonkeyPatch

    @property
    def verbs(self) -> list[tuple[str, ...]]:
        return [c for c in self.manager.calls if c[2] not in ("show", "list-unit-files")]


REAL_PROBE = schedule.probe_for


def session_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manager: FakeManager, *,
                  linger: bool = True) -> World:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / ".local" / "state"))
    monkeypatch.setenv("PATH", SHELL_PATH)
    monkeypatch.setattr(sys, "executable", INTERPRETER)
    for name in ("LOCALHARNESS_DIR", "LOCALHARNESS_HOME", "LOCALHARNESS_COMMIT", "HF_HOME", "LD_LIBRARY_PATH"):
        monkeypatch.delenv(name, raising=False)
    cfg = home / ".localharness"
    (cfg / "agents").mkdir(parents=True)
    (cfg / "config.yaml").write_text(yaml.safe_dump({
        "version": "1",
        "provider": {"provider_type": "llamacpp", "base_url": "http://127.0.0.1:8080/v1",
                     "default_model": "m", "available_models": ["m"]},
        "org": {"default_model": "m", "audit_log_path": str(cfg / "audit.jsonl")},
        "dispatch": {"enabled": True, "discord": {"token": "tok-SENTINEL-session", "allow": ["42"],
                                                  "channels": ["7"]}},
    }), encoding="utf-8")
    (cfg / "agents" / "orchestrator.yaml").write_text("name: orchestrator\n", encoding="utf-8")
    lingering = tmp_path / "linger"
    lingering.mkdir()
    if linger:
        (lingering / units.current_user()).write_text("", encoding="utf-8")
    monkeypatch.setattr(units, "LINGER_DIR", str(lingering))
    monkeypatch.setattr(units, "systemctl_path", lambda: "/usr/bin/systemctl")
    never_asked(monkeypatch)

    async def answering() -> bool:
        return True

    monkeypatch.setattr(schedule, "probe_for", lambda config: answering)
    monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda name: True)
    manager.answer(RELOAD, out="")
    for verb in ("enable", "disable", "reset-failed", "restart"):
        manager.answer_prefix("systemctl", "--user", verb, out="")
    return World(tmp_path, home, cfg, home / ".local" / "state" / "localharness" / "background" / "discord",
                 lingering, manager, monkeypatch)


@pytest.fixture
def world(tmp_path, monkeypatch, fake_manager) -> World:
    return session_world(tmp_path, monkeypatch, fake_manager)


def written(world: World, *, agent: str = "orchestrator", folder: Path | None = None) -> Path:
    body = units.render_session_unit(INTERPRETER, world.cfg, agent, str(folder or world.folder), SHELL_PATH,
                                     home=str(world.home))
    return units.write_session_unit(body)


def says(world: World, *, active="active", file_state="enabled", restarts=0, exit_status=0, pid=4242) -> None:
    world.manager.answer(SHOW, out="\n".join([
        f"FragmentPath={units.session_unit_path()}", "DropInPaths=", f"ActiveState={active}",
        f"UnitFileState={file_state}", f"NRestarts={restarts}", f"ExecMainStatus={exit_status}",
        f"MainPID={pid}", "InvocationID=abc", "Result=success", ""]))


def tree(root: Path) -> dict[str, tuple[bytes, int]]:
    return {str(p): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))
            if p.is_file() and not p.is_symlink()}


def shown() -> str:
    return autostart.display_path(units.session_unit_path())


def test_status_is_off_with_no_unit_and_no_answer(world):
    assert sa.status_lines() == [sa.STATUS_OFF_LINE]
    assert sa.doctor_row() == sa.STATUS_OFF_LINE


def test_status_reads_the_written_unit_and_the_managers_state(world):
    written(world)
    says(world)

    assert sa.status_lines()[0] == sa.STATUS_ON_LINE.format(
        path=shown(), file_state="enabled", active_state="active", restarts=0, pid=4242)


def test_status_of_a_file_without_the_mark_is_foreign(world):
    path = units.session_unit_path()
    path.parent.mkdir(parents=True)
    path.write_text("[Unit]\n", encoding="utf-8")

    assert sa.status_lines() == [sa.STATUS_FOREIGN_LINE.format(path=shown())]


def test_status_writes_nothing_and_asks_only_show(world):
    written(world)
    says(world)
    world.manager.calls.clear()
    before = tree(world.home), tree(world.tmp)

    sa.status_lines()
    sa.doctor_row()

    assert (tree(world.home), tree(world.tmp)) == before
    assert world.manager.calls and set(world.manager.calls) == {SHOW}


def on_lines(world: World, *, agent: str = "orchestrator", folder: Path | None = None, **state) -> list[str]:
    seen = folder or world.folder
    return [
        sa.STATUS_ON_LINE.format(path=shown(), file_state="enabled", active_state="active", restarts=0, pid=4242),
        sa.AGENT_LINE.format(agent=agent), sa.FOLDER_LINE.format(folder=autostart.display_path(seen)),
        autostart.LINGER_ON_LINE if state.get("linger", True) else
        autostart.LINGER_OFF_LINE.format(user=units.current_user()),
        sa.LOG_LINE]


@pytest.mark.parametrize("linger", [True, False])
def test_status_names_the_agent_the_folder_and_linger(tmp_path, monkeypatch, fake_manager, linger):
    world = session_world(tmp_path, monkeypatch, fake_manager, linger=linger)
    world.folder.mkdir(parents=True)
    written(world, agent="helper")
    says(world)

    assert sa.status_lines() == on_lines(world, agent="helper", linger=linger)


def test_a_missing_folder_is_shown_missing(world):
    written(world)
    says(world)

    lines = sa.status_lines()

    assert lines[2] == sa.FOLDER_MISSING_LINE.format(folder=autostart.display_path(world.folder))


def hand_edit(world: World) -> None:
    units.write_session_unit(written(world).read_text(encoding="utf-8").replace("Restart=always", "Restart=no"))


def older_harness(world: World) -> None:
    units.write_session_unit(units.render_session_unit(
        INTERPRETER, world.cfg, "orchestrator", str(world.folder), SHELL_PATH, home=str(world.home),
        version="0.0.1"))


def test_status_says_when_the_file_is_not_what_on_writes_now(world):
    hand_edit(world)
    says(world)

    lines = sa.status_lines()

    assert lines[0].startswith("Session: on")
    assert lines[1] == sa.UNIT_STALE_LINE


@pytest.mark.parametrize("write", [written, older_harness], ids=["written-now", "older-version-header"])
def test_a_unit_on_wrote_is_not_called_stale(world, write):
    write(world)
    says(world)

    assert sa.UNIT_STALE_LINE not in sa.status_lines()


@pytest.mark.parametrize("code,active,line", [
    (78, "failed", sa.EXIT_REFUSED_LINE), (200, "failed", sa.EXIT_NO_FOLDER_LINE),
    (203, "failed", sa.EXIT_NO_PROGRAM_LINE), (1, "activating", sa.EXIT_OTHER_LINE.format(code=1)),
    (2, "inactive", sa.EXIT_STOPPED_LINE.format(code=2)), (1, "failed", sa.EXIT_STOPPED_LINE.format(code=1)),
    (0, "active", None)], ids=["78", "200", "203", "restarting", "inactive", "failed", "0"])
def test_the_last_exit_is_given_in_words(world, code, active, line):
    world.folder.mkdir(parents=True)
    written(world)
    says(world, active=active, exit_status=code)

    expected = [sa.STATUS_ON_LINE.format(path=shown(), file_state="enabled", active_state=active, restarts=0, pid=4242),
                *on_lines(world)[1:]]
    if line is not None:
        expected.insert(-1, line)
    assert sa.status_lines() == expected


def test_the_log_line_is_printed_never_run(world):
    written(world)
    says(world)

    assert sa.status_lines()[-1] == sa.LOG_LINE == "log: journalctl --user -u localharness-session-discord.service"
    assert not [c for c in world.manager.calls if c[0] == "journalctl"]


def test_doctor_row_joins_the_session_lines(world):
    written(world)
    says(world, exit_status=78)

    assert sa.doctor_row() == "; ".join(sa.status_lines())
    assert sa.EXIT_REFUSED_LINE in sa.doctor_row()


def off(world: World) -> tuple[int, list[str], list[str]]:
    out, err = [], []
    return sa.turn_off(out=out.append, err=err.append), out, err


def test_off_with_nothing_there_says_so(world):
    code, out, err = off(world)

    assert (code, out, err) == (0, [autostart.OFF_NOTHING.format(path=shown())], [])
    assert world.verbs == []


def test_off_leaves_a_unit_without_the_mark(world):
    path = units.session_unit_path()
    path.parent.mkdir(parents=True)
    path.write_text("[Unit]\n", encoding="utf-8")

    code, out, err = off(world)

    assert (code, out) == (1, [])
    assert err == [autostart.OFF_FOREIGN.format(path=shown(), why="it has no localharness mark")]
    assert path.read_bytes() == b"[Unit]\n"
    assert world.verbs == []


def test_off_stops_disables_removes_and_reloads(world):
    path = written(world)
    says(world)

    code, out, err = off(world)

    assert (code, err) == (0, [])
    assert world.verbs == [("systemctl", "--user", "reset-failed", units.SESSION_UNIT),
                           ("systemctl", "--user", "disable", "--now", units.SESSION_UNIT), RELOAD]
    assert not path.exists()
    assert out == [sa.OFF_RECEIPT.format(path=shown(), folder=autostart.display_path(world.folder))]


def test_off_keeps_the_folder_and_its_trust_record(world):
    world.folder.mkdir(parents=True)
    trust.record_trust(world.folder, True)
    trust.record_executables(world.folder, [])
    written(world)
    says(world)
    store = trust.trust_store_path()
    before = store.read_bytes()

    assert off(world)[0] == 0

    assert world.folder.is_dir()
    assert trust.is_trusted(world.folder) is True
    assert trust.recorded_executables(world.folder)["servers"] == []
    assert store.read_bytes() == before


def test_a_failing_disable_removes_nothing(world):
    path = written(world)
    says(world)
    world.manager.answer_prefix("systemctl", "--user", "disable", out="", code=1, err="boom")

    code, out, err = off(world)

    assert (code, out) == (1, [])
    assert err == [sa.verb_failed("off", "disable", units.ManagerResult(1, "", "boom"), sa.OFF_AGAIN)]
    assert err[0].startswith("autostart off: disable failed (exit 1): boom; nothing was removed")
    assert path.exists()
    assert RELOAD not in world.verbs


def test_a_failing_reload_after_removal_says_what_to_run(world):
    path = written(world)
    says(world)
    world.manager.answer(RELOAD, out="", code=1, err="no bus")

    code, out, err = off(world)

    assert (code, out) == (1, [])
    assert err == [sa.verb_failed("off", "daemon-reload", units.ManagerResult(1, "", "no bus"), sa.RELOAD_AGAIN)]
    assert not path.exists()


def test_off_that_cannot_remove_the_file_refuses_in_one_line(world):
    path = written(world)
    says(world)

    def read_only():
        raise PermissionError(13, "Operation not permitted")

    world.monkeypatch.setattr(units, "remove_session_unit", read_only)

    code, out, err = off(world)

    assert (code, out) == (1, [])
    assert err == [autostart.REFUSED_LINE.format(mode="off", why="[Errno 13] Operation not permitted")]
    assert path.exists() and RELOAD not in world.verbs


def unloaded(world: World) -> None:
    world.manager.answer(SHOW, out="FragmentPath=\nDropInPaths=\nActiveState=inactive\nUnitFileState=\n"
                                   "NRestarts=0\nExecMainStatus=0\nMainPID=0\n")


def test_off_removes_a_file_the_manager_never_loaded(world):
    path = written(world)
    unloaded(world)

    code, out, err = off(world)

    assert (code, err) == (0, [])
    assert world.verbs == [("systemctl", "--user", "disable", units.SESSION_UNIT), RELOAD]
    assert not path.exists()
    assert out == [sa.OFF_RECEIPT.format(path=shown(), folder=autostart.display_path(world.folder))]


def test_off_for_a_loaded_unit_whose_file_is_gone_says_what_to_run(world):
    says(world)

    code, out, err = off(world)

    assert (code, out, err) == (1, [], [sa.GONE_LINE.format(path=shown())])
    assert "daemon-reload" in err[0] and units.SESSION_UNIT in err[0]
    assert world.verbs == []


def test_a_failing_enable_on_says_what_to_run_again(world):
    world.manager.answer_prefix("systemctl", "--user", "enable", out="", code=1, err="boom")

    code, out, err = on(world)

    assert (code, out) == (1, [])
    assert err == [sa.verb_failed("on", "enable", units.ManagerResult(1, "", "boom"), sa.ON_AGAIN)]


def test_off_without_the_service_manager_says_so(world):
    written(world)
    world.monkeypatch.setattr(units, "systemctl_path", lambda: None)

    code, out, err = off(world)

    assert (code, out, err) == (1, [], [autostart.NO_MANAGER_LINE])


def on(world: World, agent: str | None = None, *, environ=None, config_dir: Path | None = None, ask=None):
    out, err = [], []
    code = sa.turn_on(config_dir or world.cfg, agent, environ=os.environ if environ is None else environ,
                      cwd=str(world.home), out=out.append, err=err.append, ask=ask)
    return code, out, err


def receipt_for(world: World, *, agent: str = "orchestrator", folder: Path | None = None) -> str:
    shown_paths = dict(path=shown(), agent=agent, folder=autostart.display_path(folder or world.folder))
    if units.linger_on():
        return sa.RECEIPT_BOOT.format(**shown_paths)
    return sa.RECEIPT_LOGIN.format(user=units.current_user(), **shown_paths)


def test_folder_made_trusted_and_empty_of_servers(world):
    code, out, err = on(world)

    assert code == 0
    assert world.folder.is_dir()
    assert stat.S_IMODE(world.folder.stat().st_mode) & 0o077 == 0
    assert trust.is_trusted(world.folder) is True
    assert trust.recorded_executables(world.folder) == {"fingerprint": trust.fingerprint([]), "servers": []}
    assert units.session_unit_path().read_text(encoding="utf-8") == units.render_session_unit(
        INTERPRETER, world.cfg, "orchestrator", str(world.folder), SHELL_PATH, home=str(world.home))
    assert world.verbs == [RELOAD, ENABLE_NOW_SESSION]


@pytest.mark.parametrize("linger", [True, False])
def test_the_receipt_says_boot_or_login_by_linger(tmp_path, monkeypatch, fake_manager, linger):
    world = session_world(tmp_path, monkeypatch, fake_manager, linger=linger)

    code, out, err = on(world)

    assert (code, err) == (0, [])
    assert out == [receipt_for(world)]
    assert ("linger on" in out[0]) is linger


def test_on_names_the_agent_given(world):
    (world.cfg / "agents" / "helper.yaml").write_text("name: helper\n", encoding="utf-8")

    code, out, err = on(world, "helper")

    assert (code, err) == (0, [])
    assert units.session_unit_fields(units.session_unit_path().read_text(encoding="utf-8")) == (
        "helper", str(world.folder))
    assert out == [receipt_for(world, agent="helper")]


TOKEN = "tok-SENTINEL-session"


def set_dispatch(world: World, **changes) -> None:
    path = world.cfg / "config.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = data["dispatch"]
    block["enabled"] = changes.pop("enabled", True)
    block["discord"].update(changes)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def elsewhere(world: World) -> Path:
    other = world.tmp / "other"
    shutil.copytree(world.cfg, other)
    return other


def ghost_line(world: World, name: str) -> str:
    return sa.NOT_MACHINE_AGENT_LINE.format(agent=name, config_dir=autostart.display_path(world.cfg))


def nothing_written(world: World) -> bool:
    return (not units.session_unit_path().exists() and not world.folder.exists()
            and not trust.trust_store_path().exists() and world.manager.calls == [])


def refused(world: World, line: str, **kw) -> None:
    code, out, err = on(world, **kw)
    assert (code, out, err) == (2, [], [line])
    assert nothing_written(world)


def case_no_config(world):
    (world.cfg / "config.yaml").unlink()
    return {}, sa.NO_CONFIG_LINE


def case_dispatch_off(world):
    set_dispatch(world, enabled=False)
    return {}, sa.DISPATCH_OFF_LINE


def case_no_token(world):
    set_dispatch(world, token="")
    return {}, sa.NO_ACCOUNT_LINE


def case_no_allow(world):
    set_dispatch(world, allow=[])
    return {}, sa.NO_ALLOW_LINE


def case_owner_less(world):
    set_dispatch(world, allow=["42", "43"])
    return {}, sa.OWNER_LESS_LINE


def case_ghost_agent(world):
    return {"agent": "ghost"}, ghost_line(world, "ghost")


def case_no_agents(world):
    (world.cfg / "agents" / "orchestrator.yaml").unlink()
    return {}, ghost_line(world, "orchestrator")


def case_dir_variable(world):
    other = elsewhere(world)
    world.monkeypatch.setenv("LOCALHARNESS_DIR", str(other))
    return {"config_dir": other}, sa.CONFIG_ELSEWHERE_LINE.format(
        source="LOCALHARNESS_DIR", config_dir=autostart.display_path(other))


def case_home_variable(world):
    other = elsewhere(world)
    world.monkeypatch.setenv("LOCALHARNESS_HOME", str(other))
    return {"config_dir": other}, sa.CONFIG_ELSEWHERE_LINE.format(
        source="LOCALHARNESS_HOME", config_dir=autostart.display_path(other))


def case_config_dir_flag(world):
    other = elsewhere(world)
    return {"config_dir": other}, sa.CONFIG_ELSEWHERE_LINE.format(
        source="--config-dir", config_dir=autostart.display_path(other))


UNMET = [case_no_config, case_dispatch_off, case_no_token, case_no_allow, case_owner_less, case_ghost_agent,
         case_no_agents, case_dir_variable, case_home_variable, case_config_dir_flag]


@pytest.mark.parametrize("case", UNMET, ids=lambda f: f.__name__.removeprefix("case_"))
def test_each_unmet_condition_is_one_line_and_nothing_is_written(world, case):
    kw, line = case(world)

    refused(world, line, **kw)
    assert not trust.trust_store_path().exists()


def test_every_unmet_condition_is_listed_in_one_run(world):
    set_dispatch(world, enabled=False, allow=[])

    code, out, err = on(world, "ghost")

    assert (code, out, err) == (2, [], [sa.DISPATCH_OFF_LINE, sa.NO_ALLOW_LINE, ghost_line(world, "ghost")])
    assert nothing_written(world)


def test_the_config_directory_line_stands_alone_and_says_what_to_type(world):
    other = elsewhere(world)
    data = yaml.safe_load((other / "config.yaml").read_text(encoding="utf-8"))
    data["dispatch"].update(enabled=False, discord={"token": TOKEN, "allow": []})
    (other / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

    code, out, err = on(world, "ghost", config_dir=other)

    assert (code, out) == (2, [])
    assert err == [f"--config-dir makes the config directory {autostart.display_path(other)}; a background session "
                   "reads ~/.localharness only: run this again without --config-dir "
                   "and with LOCALHARNESS_DIR and LOCALHARNESS_HOME unset"]


@pytest.mark.parametrize("case", [case_dir_variable, case_home_variable])
def test_a_variable_source_is_named_in_the_config_directory_line(world, case):
    kw, line = case(world)

    assert line.startswith(("LOCALHARNESS_DIR makes", "LOCALHARNESS_HOME makes"))
    assert line.endswith("without --config-dir and with LOCALHARNESS_DIR and LOCALHARNESS_HOME unset")


def test_the_owner_less_line_is_dispatchs_own():
    from localharness.dispatch import plugin

    assert sa.OWNER_LESS_LINE == plugin.OWNER_LESS_LINE


def test_no_account_line_ends_with_the_not_configured_hint():
    from localharness.dispatch import plugin

    assert sa.NO_ACCOUNT_LINE.endswith(plugin.NOT_CONFIGURED_HINT)
    assert sa.NO_ALLOW_LINE.endswith(plugin.PAIR_STEP)


def test_a_dispatch_plugin_waiting_for_its_extra_is_not_on(world):
    world.monkeypatch.setitem(resolve.resolve.__kwdefaults__, "extra_installed", lambda name: False)

    code, out, err = on(world)

    assert (code, out) == (2, [])
    assert len(err) == 1 and err[0].startswith("plugin dispatch:") and sa.DISPATCH_OFF_LINE not in err
    assert nothing_written(world)


def plant_file(path: Path) -> None:
    path.parent.mkdir(parents=True)
    path.write_text("[Unit]\n", encoding="utf-8")


def plant_fifo(path: Path) -> None:
    path.parent.mkdir(parents=True)
    os.mkfifo(path)


@pytest.mark.parametrize("plant", [plant_file, plant_fifo], ids=["file", "fifo"])
def test_on_refuses_to_replace_a_unit_without_the_mark(world, plant):
    path = units.session_unit_path()
    plant(path)

    code, out, err = on(world)

    assert (code, out, err) == (1, [], [sa.FOREIGN_ON_LINE.format(path=shown())])
    assert path.is_fifo() if plant is plant_fifo else path.read_bytes() == b"[Unit]\n"
    assert not world.folder.exists() and world.verbs == []


def test_a_folder_the_unit_cannot_carry_is_refused_before_anything_is_made(world):
    world.monkeypatch.setenv("XDG_STATE_HOME", str(world.home / "has space"))

    code, out, err = on(world)

    assert (code, out) == (2, [])
    assert len(err) == 1 and err[0].startswith("autostart on:")
    assert not (world.home / "has space").exists() and not units.session_unit_path().exists()
    assert world.verbs == []


def test_no_line_carries_the_token(world):
    seen = []
    code, out, err = on(world)
    seen += out + err
    set_dispatch(world, enabled=False, allow=[])
    seen += on(world, "ghost")[2]
    set_dispatch(world, allow=["42", "43"])
    seen += on(world)[2]

    assert code == 0 and len(seen) > 3 and not [line for line in seen if TOKEN in line]


def test_existing_folder_is_not_trusted_again(world):
    world.folder.mkdir(parents=True)

    code, out, err = on(world)

    assert (code, err) == (0, [])
    assert trust.is_trusted(world.folder) is None
    assert trust.recorded_executables(world.folder) is None
    assert units.session_unit_fields(units.session_unit_path().read_text(encoding="utf-8"))[1] == str(world.folder)


def test_the_units_folder_wins_over_the_shell(world):
    first, second = world.home / "state-a", world.home / "state-b"
    world.monkeypatch.setenv("XDG_STATE_HOME", str(first))
    assert on(world)[0] == 0
    world.monkeypatch.setenv("XDG_STATE_HOME", str(second))

    code, out, err = on(world)

    kept = first / "localharness" / "background" / "discord"
    assert (code, err) == (0, [])
    assert units.session_unit_fields(units.session_unit_path().read_text(encoding="utf-8"))[1] == str(kept)
    assert not second.exists()
    assert trust.is_trusted(kept) is True
    assert out[-1] == receipt_for(world, folder=kept)


def test_a_relative_state_home_is_ignored(world):
    world.monkeypatch.setenv("XDG_STATE_HOME", "rel/state")

    code, out, err = on(world)

    assert (code, err) == (0, [])
    assert world.folder.is_dir()
    assert not (Path("rel") / "state").exists()


def test_on_again_restarts_a_running_session_and_says_so(world):
    written(world)
    says(world)

    code, out, err = on(world)

    assert (code, err) == (0, [])
    assert world.verbs == [RELOAD, ENABLE_SESSION, RESTART_SESSION]
    assert out == [receipt_for(world) + sa.RESTARTED_CLAUSE]


def test_on_again_starts_a_stopped_session(world):
    written(world)
    says(world, active="failed", exit_status=78)

    code, out, err = on(world)

    assert (code, err) == (0, [])
    assert world.verbs == [RELOAD, ENABLE_NOW_SESSION]
    assert out == [receipt_for(world)]


def test_on_without_agent_keeps_the_agent_the_unit_names(world):
    helper = world.cfg / "agents" / "helper.yaml"
    helper.write_text("name: helper\n", encoding="utf-8")
    assert on(world, "helper")[0] == 0

    code, out, err = on(world)

    path = units.session_unit_path()
    assert (code, err) == (0, [])
    assert units.session_unit_fields(path.read_text(encoding="utf-8"))[0] == "helper"
    assert out == [receipt_for(world, agent="helper")]

    helper.unlink()
    before = path.read_bytes()
    world.manager.calls.clear()
    code, out, err = on(world)

    assert (code, out, err) == (2, [], [sa.NOT_MACHINE_AGENT_LINE.format(
        agent="helper", config_dir=autostart.display_path(world.cfg))])
    assert path.read_bytes() == before and world.verbs == []


def test_a_trust_record_that_cannot_be_written_leaves_no_folder(world):
    def full(*args, **kwargs):
        raise OSError("disk full")

    world.monkeypatch.setattr(trust, "record_trust", full)

    code, out, err = on(world)

    assert (code, out) == (1, [])
    assert len(err) == 1 and err[0].startswith("autostart on:")
    assert not world.folder.exists() and not units.session_unit_path().exists() and world.verbs == []


def test_variables_the_unit_does_not_carry_neither_refuse_nor_are_reported(world):
    environ = {**os.environ, "HF_HOME": "/mnt/my disk/hf", "LD_LIBRARY_PATH": "lib:/usr/lib"}

    code, out, err = on(world, environ=environ)

    assert (code, err) == (0, [])


def test_a_dropped_path_element_is_reported(world):
    environ = {**os.environ, "PATH": "bin:/usr/bin:/bin"}

    code, out, err = on(world, environ=environ)

    assert code == 0
    assert err == [autostart.captured_text(units.capture_shell_env({"PATH": environ["PATH"]}, str(world.home)))]
    assert "\nEnvironment=PATH=/usr/bin:/bin\n" in units.session_unit_path().read_text(encoding="utf-8")

TASK = "Say what day it is"


def schedule_agent(world: World, *, task: str = TASK, cron: str = "0 9 * * *", zone: str | None = "Europe/Berlin",
                   name: str = "orchestrator", quiet: str | None = None, **more) -> None:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    try:
        ZoneInfo("Europe/Berlin")
    except ZoneInfoNotFoundError:
        pytest.skip("Europe/Berlin is not in the system zone database")
    block = {"cron": cron, "task": task, **({"timezone": zone} if zone else {}), **({"quiet": quiet} if quiet else {})}
    (world.cfg / "agents" / f"{name}.yaml").write_text(
        yaml.safe_dump({"name": name, "role": "keeps a diary", "schedule": block, **more}), encoding="utf-8")


def loaded_schedule(world: World, name: str = "orchestrator"):
    return ConfigLoader(config_dir=world.cfg, local_config_dir=None).load_agent(name).schedule[0]


def asking(*replies: bool):
    asked: list[str] = []

    def ask(question: str) -> bool:
        asked.append(question)
        return replies[min(len(asked), len(replies)) - 1]

    return ask, asked


def test_on_writes_approved(world):
    import asyncio
    from localharness.cli.schedule import Keeper, keeper_for
    schedule_agent(world)
    ask, asked = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, [])
    assert asked == [sa.APPROVE_QUESTION] == ["Approve this schedule? It will run with nobody watching. [y/N] (N starts the session without it)"]
    assert out[:5] == ["cron: 0 9 * * *", "zone: Europe/Berlin", "task:", TASK, sa.MODE_AUTO_LINE]
    assert out[5] == receipt_for(world)
    assert re.fullmatch(r"next: \d{4}-\d\d-\d\d 09:00 Europe/Berlin", out[-1]) and len(out) == 7
    assert schedule.read_approvals(world.cfg, "orchestrator") == {schedule.approval_digest(loaded_schedule(world))}
    assert not (world.cfg / "schedule" / "orchestrator.json").exists()

    said = []

    async def tell(line: str) -> None:
        said.append(line)

    async def up() -> bool:
        return True

    async def no_wait(seconds: float) -> None:
        return None

    keeper = keeper_for(world.cfg, ConfigLoader(config_dir=world.cfg, local_config_dir=None).load_agent("orchestrator"),
                        say=tell, reachable=up)
    assert isinstance(keeper, Keeper)
    keeper._sleep = no_wait
    asyncio.run(keeper.tick())
    assert schedule.CHANGED_LINE not in said and keeper._slots
    keeper._lock.close()


def test_on_asks_again_only_when_the_schedule_changed(world):
    schedule_agent(world)
    ask, asked = asking(True)
    assert on(world, ask=ask)[0] == 0 and len(asked) == 1

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and len(asked) == 1
    assert out[:5] == ["cron: 0 9 * * *", "zone: Europe/Berlin", "task:", TASK, sa.MODE_AUTO_LINE]
    assert out[-1].startswith("next: ")
    schedule_agent(world, task="Say what time it is")
    assert on(world, ask=ask)[0] == 0 and len(asked) == 2


def test_on_declined_leaves_the_approval_and_says_how_to_approve_later(world):
    schedule_agent(world)
    ask, asked = asking(False)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and len(asked) == 1
    assert schedule.read_approvals(world.cfg, "orchestrator") == set()
    assert out[-1] == sa.NOT_APPROVED_LINE == ("schedule not approved; the session runs without it. "
                                                "Approve later with: localharness start --channel discord --autostart on")
    assert units.session_unit_path().exists() and world.verbs == [RELOAD, ENABLE_NOW_SESSION]

    ask, asked = asking(True, False)
    assert on(world, ask=ask)[0] == 0
    old = (world.cfg / "schedule" / "orchestrator.approved").read_bytes()
    schedule_agent(world, task="Say what time it is")
    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and out[-1] == sa.NOT_APPROVED_LINE and len(asked) == 2
    assert (world.cfg / "schedule" / "orchestrator.approved").read_bytes() == old


def test_on_with_no_schedule_asks_nothing(world):
    ask, asked = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, out, err) == (0, [receipt_for(world)], []) and asked == []
    assert not (world.cfg / "schedule").exists()


def test_the_default_question_has_no_as_its_default(world):
    schedule_agent(world)
    seen = []
    world.monkeypatch.setattr(sa.typer, "confirm", lambda *a, **k: seen.append((a, k)) or False)

    assert on(world)[0] == 0

    assert seen == [((sa.APPROVE_QUESTION,), {"default": False, "show_default": False, "prompt_suffix": " "})]
    assert schedule.read_approvals(world.cfg, "orchestrator") == set()


def test_a_refused_on_asks_nothing_and_writes_no_approval(world):
    schedule_agent(world)
    set_dispatch(world, enabled=False)
    ask, asked = asking(True)

    assert on(world, ask=ask)[0] == 2

    assert asked == [] and not (world.cfg / "schedule").exists()


def no_server(world: World, *, answers: bool = False, base_url: str | None = None, unit: bool = False) -> None:
    async def reachable() -> bool:
        return answers

    world.monkeypatch.setattr(sa.schedule, "probe_for", lambda config: reachable)
    if base_url:
        path = world.cfg / "config.yaml"
        body = yaml.safe_load(path.read_text(encoding="utf-8"))
        body["provider"]["base_url"] = base_url
        path.write_text(yaml.safe_dump(body), encoding="utf-8")
    if unit:
        units.harness_unit_path().parent.mkdir(parents=True)
        units.harness_unit_path().write_text("[Unit]\n", encoding="utf-8")


def test_on_warns_when_a_schedule_is_approved_and_no_model_server_answers_here(world):
    schedule_agent(world)
    no_server(world)

    code, out, err = on(world, ask=asking(True)[0])

    assert (code, err) == (0, []) and out[-1] == sa.NO_SERVER_LINE == (
        "No model server answers and model autostart is off, so a scheduled run will wait. "
        "Run: localharness model --autostart on")


@pytest.mark.parametrize("case", ["remote", "unit", "answers", "refused"])
def test_on_gives_no_warning_when_the_advice_would_be_wrong(world, case):
    schedule_agent(world)
    no_server(world, answers=case == "answers", unit=case == "unit",
              base_url="http://models.example.com:8000/v1" if case == "remote" else None)

    code, out, err = on(world, ask=asking(case != "refused")[0])

    assert (code, err) == (0, []) and sa.NO_SERVER_LINE not in out


def test_on_warns_when_the_probe_itself_fails(world):
    from localharness.provider import server

    async def refused(*args, **kwargs):
        raise OSError("refused")

    schedule_agent(world)
    world.monkeypatch.setattr(sa.schedule, "probe_for", REAL_PROBE)
    world.monkeypatch.setattr(server, "wait_ready", refused)

    assert on(world, ask=asking(True)[0])[1][-1] == sa.NO_SERVER_LINE


def test_a_dangling_unit_link_counts_as_a_unit(world):
    schedule_agent(world)
    no_server(world)
    units.harness_unit_path().parent.mkdir(parents=True)
    units.harness_unit_path().symlink_to(world.home / "gone.service")

    assert sa.NO_SERVER_LINE not in on(world, ask=asking(True)[0])[1]


def test_a_config_that_cannot_be_read_gives_no_warning(world):
    no_server(world)

    assert sa.no_server_line(world.home / "missing") is None


def test_on_with_no_schedule_gives_no_warning(world):
    no_server(world)

    code, out, err = on(world)

    assert (code, err) == (0, []) and sa.NO_SERVER_LINE not in out


def invalid_line(world: World, field: str, why: str) -> str:
    return (f"schedule: {autostart.display_path(world.cfg / 'agents' / 'orchestrator.yaml')} "
            f"does not load: {field}: {why}")


@pytest.mark.parametrize(("block", "field", "why"), [
    ({"cron": "@daily", "task": TASK}, "schedule.cron",
     "Value error, names and @ aliases are not supported: write five numeric fields, for example 0 0 * * *"),
    ({"cron": "0 9 * * *"}, "schedule", "Value error, task is missing: a schedule needs both cron and task"),
], ids=["alias", "no-task"])
def test_an_agent_whose_schedule_does_not_load_is_refused_by_on_and_named_by_status(world, block, field, why):
    (world.cfg / "agents" / "orchestrator.yaml").write_text(
        yaml.safe_dump({"name": "orchestrator", "role": "keeps a diary", "schedule": block}), encoding="utf-8")
    line = invalid_line(world, field, why)
    ask, asked = asking(True)

    refused(world, line, ask=ask)

    assert asked == [] and not (world.cfg / "schedule").exists()
    assert line in stdout_lines(invoke(world, *DISCORD, "--autostart", "status"))


def test_an_agent_that_fails_to_load_for_another_reason_says_nothing_of_a_schedule(world):
    (world.cfg / "agents" / "orchestrator.yaml").write_text(
        yaml.safe_dump({"name": "orchestrator", "schedule": {"cron": "0 9 * * *", "task": TASK}}), encoding="utf-8")
    ask, asked = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, out, err) == (0, [receipt_for(world)], []) and asked == []
    assert shown_lines(world) == []


def test_a_name_that_is_not_a_file_name_is_not_asked_about(world):
    (world.cfg / "agents" / "orchestrator.yaml").write_text(
        yaml.safe_dump({"name": "orchestrator", "role": "keeps a diary", "schedule": {"cron": "0 9 * * *", "task": TASK}}),
        encoding="utf-8")
    world.monkeypatch.setattr(sa.schedule, "plain_name", lambda name: False)
    ask, asked = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and asked == [] and out[-1] == schedule.BAD_NAME_LINE
    assert not (world.cfg / "schedule").exists()


def test_on_names_a_hand_run_session_that_keeps_the_schedule(world):
    schedule_agent(world)
    ask, _ = asking(True)
    held = try_lock(world.cfg / "schedule" / "orchestrator.lock")
    try:
        code, out, err = on(world, ask=ask)
        assert (code, err) == (0, []) and schedule.HELD_LINE.format(pid=os.getpid()) in out
        assert out[-1].startswith("next: ")

        written(world)
        says(world, pid=os.getpid())
        assert schedule.HELD_LINE.format(pid=os.getpid()) not in on(world, ask=ask)[1]
    finally:
        held.close()

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and not [line for line in out if line.endswith("keeps the schedule")]
    try_lock(world.cfg / "schedule" / "orchestrator.lock").close()


def test_a_guarded_agent_is_told_what_its_mode_does(world):
    schedule_agent(world, permissions={"mode": "guarded"})
    ask, _ = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and out[4] == "Mode guarded: a call that needs an answer is put to you, and refused if you do not answer."
    assert sa.MODE_AUTO_LINE == "Mode auto: shell commands run unasked. A risky one is held and sent to you."


@pytest.mark.parametrize("mode, line", [
    ("unattended", "Mode unattended: every call runs unasked, except one after a saved page was read, which is held and sent to you."),
    ("read-only", "Mode read-only: writes, non-read-only shell and code execution are refused."),
])
def test_an_agent_that_never_asks_is_told_what_its_mode_does(world, mode, line):
    schedule_agent(world, permissions={"mode": mode})
    ask, _ = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and out[4] == line


def test_the_task_is_shown_as_written_through_visible_text(world):
    schedule_agent(world, task="Say what day it is\x1b[2J")
    ask, _ = asking(False)

    code, out, err = on(world, ask=ask)

    assert "\x1b" not in "".join(out) and "Say what day it is\\x1b[2J" in out


DISCORD = ["start", "--channel", "discord"]


def invoke(world: World, *args: str, terminal: bool = True):
    world.monkeypatch.setattr(sa, "local_operator", lambda no_input: terminal)
    return CliRunner().invoke(app, [*args])


def stdout_lines(result) -> list[str]:
    return [line for line in result.stdout.splitlines() if line.strip()]


def raiser(*_a, **_k):
    raise AssertionError("a session was started")


def test_status_through_the_cli_prints_the_session_then_the_model_unit(world):
    result = invoke(world, *DISCORD, "--autostart", "status", terminal=False)

    assert result.exit_code == 0, (result.output, result.exception)
    assert stdout_lines(result) == [sa.STATUS_OFF_LINE, autostart.STATUS_OFF_LINE]


@pytest.mark.parametrize("mode", ["on", "off", "status"])
def test_autostart_starts_no_session(world, mode):
    from localharness.cli import init_cmd
    world.monkeypatch.setattr(start_cmd, "_start_async", raiser)
    world.monkeypatch.setattr(start_cmd.run_folder, "begin", raiser)
    world.monkeypatch.setattr(init_cmd, "core_setup", raiser)

    result = invoke(world, *DISCORD, "--autostart", mode)

    assert result.exit_code == 0, (result.output, result.exception)


def test_status_with_no_config_sets_nothing_up(world):
    (world.cfg / "config.yaml").unlink()
    world.monkeypatch.setattr(start_cmd, "_start_async", raiser)

    result = invoke(world, *DISCORD, "--autostart", "status")

    assert result.exit_code == 0, (result.output, result.exception)
    assert not (world.cfg / "config.yaml").exists()


@pytest.mark.parametrize("args", [["--autostart", "status"], ["--channel", "mobile", "--autostart", "status"]],
                         ids=["no-channel", "mobile"])
def test_another_channel_is_refused(world, args):
    result = invoke(world, "start", *args)

    assert (result.exit_code, result.stderr.strip(), result.stdout) == (2, sa.CHANNEL_LINE, "")


@pytest.mark.parametrize("option", [
    ["--model", "m"], ["--preset", "p"], ["--list-models"], ["--no-input"], ["--private"], ["--trust-project"],
    ["--subagents"], ["--verbose"], ["--debug"], ["--show-reasoning"]],
    ids=lambda o: o[0].removeprefix("--"))
@pytest.mark.parametrize("mode", ["on", "off", "status"])
def test_session_options_are_refused_with_autostart(world, option, mode):
    result = invoke(world, *DISCORD, "--autostart", mode, *option)

    assert (result.exit_code, result.stderr.strip()) == (2, sa.ALONE_LINE)
    assert world.manager.calls == []


def test_an_unknown_mode_is_refused(world):
    result = invoke(world, *DISCORD, "--autostart", "maybe")

    assert (result.exit_code, result.stderr.strip()) == (2, autostart.AUTOSTART_MODE_LINE)


@pytest.mark.parametrize("mode", ["on", "off"])
def test_on_and_off_need_a_terminal(world, mode):
    result = invoke(world, *DISCORD, "--autostart", mode, terminal=False)

    assert (result.exit_code, result.stderr.strip()) == (2, sa.TERMINAL_LINE.format(mode=mode))
    assert world.manager.calls == []
    assert not units.session_unit_path().exists()
    assert not world.folder.exists()


def test_on_and_off_at_a_terminal_reach_the_unit(world):
    result = invoke(world, *DISCORD, "--autostart", "on")

    assert result.exit_code == 0, (result.output, result.exception)
    assert stdout_lines(result) == [receipt_for(world)]
    assert units.session_unit_path().exists()

    result = invoke(world, *DISCORD, "--autostart", "off")

    assert result.exit_code == 0, (result.output, result.exception)
    assert stdout_lines(result) == [sa.OFF_RECEIPT.format(path=shown(), folder=autostart.display_path(world.folder))]
    assert not units.session_unit_path().exists()

NOW = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)
HEAD = "schedule: 0 9 * * * in Europe/Berlin"


def approve_now(world: World, *, fired: datetime | None = None, ran: bool | None = None) -> None:
    schedule.write_approvals(world.cfg, "orchestrator", [schedule.approval_digest(loaded_schedule(world))])
    if fired is not None:
        schedule.write_records(world.cfg, "orchestrator", [schedule.Record(
            schedule.record_key("0 9 * * *", "Europe/Berlin"), NOW - timedelta(days=1), fired, fired, ran)])


def shown_lines(world: World, *, unit: bool = True, running: bool = True) -> list[str]:
    return schedule.schedule_lines(world.cfg, "orchestrator", unit=unit, running=running, now=NOW)


def test_status_shows_an_approved_schedule_with_its_next_and_last_run(world):
    schedule_agent(world)
    approve_now(world, fired=datetime(2026, 12, 3, 8, 0, tzinfo=UTC))

    assert shown_lines(world) == [HEAD + ", approved", "next: 2026-12-04 09:00 Europe/Berlin",
                                  "last fired: 2026-12-03 09:00 Europe/Berlin"]
    approve_now(world)
    (world.cfg / "schedule" / "orchestrator.json").unlink()
    assert shown_lines(world) == [HEAD + ", approved", "next: 2026-12-04 09:00 Europe/Berlin"]


@pytest.mark.parametrize("ran, line", [(True, "last run: stayed quiet"), (False, "last run: was sent to you")])
def test_status_says_how_the_last_run_of_a_quiet_entry_ended(world, ran, line):
    schedule_agent(world, quiet="nothing")
    approve_now(world, fired=datetime(2026, 12, 3, 8, 0, tzinfo=UTC), ran=ran)
    assert shown_lines(world) == [HEAD + ", approved", "next: 2026-12-04 09:00 Europe/Berlin",
                                  "last fired: 2026-12-03 09:00 Europe/Berlin", line]


def test_status_says_nothing_of_the_outcome_before_it_is_known_or_for_an_entry_without_quiet(world):
    base = [HEAD + ", approved", "next: 2026-12-04 09:00 Europe/Berlin", "last fired: 2026-12-03 09:00 Europe/Berlin"]
    schedule_agent(world, quiet="nothing")
    approve_now(world, fired=datetime(2026, 12, 3, 8, 0, tzinfo=UTC), ran=None)
    assert shown_lines(world) == base
    schedule_agent(world)
    approve_now(world, fired=datetime(2026, 12, 3, 8, 0, tzinfo=UTC), ran=True)
    assert shown_lines(world) == base


def test_on_prints_what_the_quiet_word_means(world):
    schedule_agent(world, quiet="nothing")
    _, out, _ = on(world, ask=asking(True)[0])
    assert out[:6] == ["cron: 0 9 * * *", "zone: Europe/Berlin", "task:", TASK,
                       "quiet: nothing (the model is told to reply with exactly this when there is nothing to tell you; "
                       "such a run sends you nothing)", sa.MODE_AUTO_LINE]


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize("approval", ["none", "another task"])
def test_status_of_an_unapproved_schedule_is_the_changed_line_only(world, approval, running):
    schedule_agent(world)
    if approval != "none":
        approve_now(world, fired=NOW)
        schedule_agent(world, task="Say what time it is")

    assert shown_lines(world, running=running) == [
        HEAD, schedule.CHANGED_LINE, *([schedule.STILL_FIRES_LINE] if running else [])]
    assert (world.cfg / "schedule").exists() is (approval != "none")
    assert schedule.STILL_FIRES_LINE == "the running session still fires what was approved when it started."


@pytest.mark.parametrize("approved", [False, True])
def test_status_with_no_session_unit_names_the_schedule_and_that_no_session_is_on(world, approved):
    schedule_agent(world)
    if approved:
        approve_now(world, fired=NOW)

    assert shown_lines(world, unit=False, running=False) == [HEAD, schedule.NO_SESSION_LINE]


def test_status_with_no_schedule_adds_nothing(world):
    (world.cfg / "agents" / "orchestrator.yaml").write_text(
        yaml.safe_dump({"name": "orchestrator", "role": "keeps a diary"}), encoding="utf-8")
    assert shown_lines(world) == []
    assert shown_lines(world, unit=False, running=False) == []


def test_status_prints_the_schedule_between_the_session_and_the_model(world):
    schedule_agent(world)
    world.folder.mkdir(parents=True)
    written(world)
    says(world)
    approve_now(world, fired=datetime(2026, 12, 3, 8, 0, tzinfo=UTC))
    world.manager.calls.clear()
    before = tree(world.home), tree(world.tmp)

    result = invoke(world, *DISCORD, "--autostart", "status", terminal=False)

    assert result.exit_code == 0, (result.output, result.exception)
    lines = stdout_lines(result)
    mid = len(on_lines(world))
    assert lines[:mid] == on_lines(world) and lines[-1] == autostart.STATUS_OFF_LINE
    assert lines[mid:-1][0] == HEAD + ", approved"
    assert re.fullmatch(r"next: \d{4}-\d\d-\d\d 09:00 Europe/Berlin", lines[mid + 1])
    assert lines[mid + 2:-1] == ["last fired: 2026-12-03 09:00 Europe/Berlin"]
    assert (tree(world.home), tree(world.tmp)) == before
    assert not (world.cfg / "schedule" / "orchestrator.lock").exists()
    assert {call[2] for call in world.manager.calls} == {"show"} and world.manager.calls.count(SHOW) == 1


def test_agent_is_read_by_on_only(world):
    ghost = [*DISCORD, "--agent", "ghost", "--autostart"]

    result = invoke(world, *ghost, "status", terminal=False)

    assert result.exit_code == 0 and stdout_lines(result) == [sa.STATUS_OFF_LINE, autostart.STATUS_OFF_LINE]
    written(world)
    result = invoke(world, *ghost, "off")
    assert result.exit_code == 0 and not units.session_unit_path().exists()


def test_the_lock_line_names_this_command(world):
    from localharness.dispatch.channel import LOCK_HELD_LINE
    command = "localharness start --channel discord --autostart off"
    assert command in LOCK_HELD_LINE.format(channel="discord", pid=1)

    written(world)
    result = invoke(world, *command.split()[1:])

    assert result.exit_code == 0 and not units.session_unit_path().exists()


MORNING = {"cron": "0 7 * * *", "timezone": "Europe/Berlin", "task": "Give the morning brief."}
EVENING = {"cron": "0 17 * * *", "timezone": "Europe/Berlin", "task": "Wrap up the day's mail."}
CLASH = {"cron": "0 7 * * *", "task": "Another thing at the same time."}
ANSWER_LATER = "Approve later with: localharness start --channel discord --autostart on"


def schedule_entries(world: World, *blocks: dict, name: str = "orchestrator") -> None:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    try:
        ZoneInfo("Europe/Berlin")
    except ZoneInfoNotFoundError:
        pytest.skip("Europe/Berlin is not in the system zone database")
    world.monkeypatch.setattr(sa.schedule, "resolve_zone", lambda configured: (ZoneInfo(configured or "Europe/Berlin"), configured or "Europe/Berlin"))
    (world.cfg / "agents" / f"{name}.yaml").write_text(
        yaml.safe_dump({"name": name, "role": "keeps a diary", "schedule": list(blocks)}), encoding="utf-8")


def digest_of(block: dict) -> str:
    from localharness.config.models import ScheduleConfig
    return schedule.approval_digest(ScheduleConfig(**block))


def approved_file(world: World) -> list[str]:
    path = world.cfg / "schedule" / "orchestrator.approved"
    return path.read_text().split("\n") if path.exists() else []


def test_two_entries_not_approved_are_shown_and_asked_about_once(world):
    schedule_entries(world, MORNING, EVENING)
    ask, asked = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, [])
    assert asked == ["Approve schedules 1 and 2 of 2? They will run with nobody watching. [y/N] (N starts the session without them)"]
    assert out[:10] == ["schedule 1 of 2: not approved", "cron: 0 7 * * *", "zone: Europe/Berlin", "task:", "Give the morning brief.",
                        "schedule 2 of 2: not approved", "cron: 0 17 * * *", "zone: Europe/Berlin", "task:", "Wrap up the day's mail."]
    assert out[10] == sa.MODE_AUTO_LINE and out[11] == receipt_for(world)
    assert re.fullmatch(r"schedule 1 of 2 next: \d{4}-\d\d-\d\d 07:00 Europe/Berlin", out[12])
    assert re.fullmatch(r"schedule 2 of 2 next: \d{4}-\d\d-\d\d 17:00 Europe/Berlin", out[13]) and len(out) == 14
    assert approved_file(world) == [digest_of(MORNING), digest_of(EVENING)]


def test_a_no_to_two_entries_writes_nothing_and_says_each_is_not_approved(world):
    schedule_entries(world, MORNING, EVENING)
    ask, asked = asking(False)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and len(asked) == 1 and approved_file(world) == []
    assert out[-2:] == [f"schedule 1 of 2 not approved; the session runs without it. {ANSWER_LATER}",
                        f"schedule 2 of 2 not approved; the session runs without it. {ANSWER_LATER}"]


def test_one_approved_and_one_new_entry_asks_about_the_new_one_only(world):
    first = {**MORNING, "task": "Give the morning brief.\nThen list the open pull requests."}
    schedule_entries(world, first, EVENING)
    schedule.write_approvals(world.cfg, "orchestrator", [digest_of(first)])
    ask, asked = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, [])
    assert asked == ["Approve schedule 2 of 2? It will run with nobody watching. [y/N] (N starts the session without it)"]
    assert out[:5] == ["schedule 1 of 2: approved", "cron: 0 7 * * *", "zone: Europe/Berlin", "task:", "Give the morning brief. ..."]
    assert out[5:10] == ["schedule 2 of 2: not approved", "cron: 0 17 * * *", "zone: Europe/Berlin", "task:", "Wrap up the day's mail."]
    assert approved_file(world) == [digest_of(first), digest_of(EVENING)]


def test_an_entry_at_the_time_of_an_earlier_one_is_shown_skipped_and_never_asked_about(world):
    schedule_entries(world, MORNING, CLASH)
    schedule.write_approvals(world.cfg, "orchestrator", [digest_of(MORNING)])
    ask, asked = asking(True)

    code, out, err = on(world, ask=ask)

    assert (code, err) == (0, []) and asked == []
    assert out[5:8] == ["schedule 2 of 2: skipped, it runs at the same time as schedule 1", "cron: 0 7 * * *", "zone: Europe/Berlin"]
    assert "task:" not in out[6:8] and out[8] == sa.MODE_AUTO_LINE
    assert out[-2].startswith("schedule 1 of 2 next: ")
    assert out[-1] == "schedule 2 of 2 skipped: it runs at the same time as schedule 1; change one time, or put both tasks in one"
    assert approved_file(world) == [digest_of(MORNING)]


def test_a_yes_adds_no_digest_for_a_skipped_entry_and_keeps_one_the_file_has(world):
    schedule_entries(world, MORNING, CLASH, EVENING)
    ask, asked = asking(True)
    assert on(world, ask=ask)[0] == 0
    assert asked[0].startswith("Approve schedules 1 and 3 of 3?")
    assert approved_file(world) == [digest_of(MORNING), digest_of(EVENING)]

    schedule.write_approvals(world.cfg, "orchestrator", [digest_of(CLASH), digest_of(MORNING)])
    other = {**EVENING, "cron": "0 18 * * *"}
    schedule_entries(world, MORNING, CLASH, other)
    assert on(world, ask=ask)[0] == 0
    assert approved_file(world) == [digest_of(MORNING), digest_of(CLASH), digest_of(other)]


def test_the_cron_is_printed_without_a_control_character_and_an_approved_task_line_is_escaped(world):
    odd = {"cron": "*/5\r0 7 * *", "timezone": "Europe/Berlin", "task": "Say it\x1b[2J\nThen more."}
    schedule_entries(world, odd, EVENING)
    schedule.write_approvals(world.cfg, "orchestrator", [digest_of(odd)])
    ask, _ = asking(False)

    _code, out, _err = on(world, ask=ask)

    assert "\r" not in "".join(out) and "\x1b" not in "".join(out)
    assert out[1] == "cron: */5\\x0d0 7 * *"
    assert out[4] == "Say it\\x1b[2J ..."


@pytest.mark.parametrize(("blocks", "field", "why"), [
    ([MORNING, {"cron": "@daily", "task": TASK}], "schedule entry 2 cron",
     "Value error, names and @ aliases are not supported: write five numeric fields, for example 0 0 * * *"),
    ([{"cron": "@daily", "task": TASK}], "schedule entry 1 cron",
     "Value error, names and @ aliases are not supported: write five numeric fields, for example 0 0 * * *"),
    ([MORNING, {"cron": "0 9 * * *"}], "schedule entry 2", "Value error, task is missing: a schedule needs both cron and task"),
], ids=["second entry", "one-item list", "no task"])
def test_a_bad_entry_of_a_list_is_named_by_its_number(world, blocks, field, why):
    schedule_entries(world, *blocks)
    line = invalid_line(world, field, why)

    refused(world, line)

    assert not line.endswith(" ")


def test_a_schedule_list_with_seven_entries_is_refused_with_its_message(world):
    schedule_entries(world, *({**MORNING, "cron": f"{m} 7 * * *"} for m in range(7)))

    refused(world, invalid_line(world, "schedule", "Value error, a schedule list has 7 entries; the limit is 6"))


def entry_head(k: int, n: int, cron: str, state: str) -> str:
    return f"schedule {k} of {n}: {cron} in Europe/Berlin, {state}"


def test_status_shows_each_entry_with_its_next_and_last_run(world):
    schedule_entries(world, MORNING, EVENING)
    schedule.write_approvals(world.cfg, "orchestrator", [digest_of(MORNING)])
    fired = datetime(2026, 12, 3, 6, 0, tzinfo=UTC)
    schedule.write_records(world.cfg, "orchestrator", [schedule.Record(
        schedule.record_key("0 7 * * *", "Europe/Berlin"), NOW - timedelta(days=1), fired, fired)])

    assert shown_lines(world) == [
        entry_head(1, 2, "0 7 * * *", "approved"), "next: 2026-12-04 07:00 Europe/Berlin", "last fired: 2026-12-03 07:00 Europe/Berlin",
        entry_head(2, 2, "0 17 * * *", "not approved"), schedule.SEVERAL_CHANGED_LINE, schedule.STILL_FIRES_LINE]
    assert shown_lines(world, running=False)[-1] == schedule.SEVERAL_CHANGED_LINE


def test_status_prints_the_fix_line_once_under_the_last_entry_not_approved(world):
    third = {**EVENING, "cron": "0 20 * * *"}
    schedule_entries(world, MORNING, EVENING, third)
    schedule.write_approvals(world.cfg, "orchestrator", [digest_of(EVENING)])

    lines = shown_lines(world, running=False)

    assert lines[:2] == [entry_head(1, 3, "0 7 * * *", "not approved"), entry_head(2, 3, "0 17 * * *", "approved")]
    assert lines.count(schedule.SEVERAL_CHANGED_LINE) == 1 and lines[-1] == schedule.SEVERAL_CHANGED_LINE
    assert lines[lines.index(schedule.SEVERAL_CHANGED_LINE) - 1] == entry_head(3, 3, "0 20 * * *", "not approved")


def test_status_says_a_skipped_entry_is_skipped_and_does_not_count_it_as_not_approved(world):
    schedule_entries(world, MORNING, CLASH)
    schedule.write_approvals(world.cfg, "orchestrator", [digest_of(MORNING)])

    lines = shown_lines(world, running=False)

    assert lines[-2:] == ["schedule 2 of 2: 0 7 * * * in Europe/Berlin",
                          "skipped: it runs at the same time as schedule 1; change one time, or put both tasks in one"]
    assert schedule.SEVERAL_CHANGED_LINE not in lines and not any("last fired" in line for line in lines)


def test_status_with_no_unit_gives_each_header_and_one_closing_line_and_writes_nothing(world):
    schedule_entries(world, MORNING, EVENING)
    before = tree(world.cfg)

    assert shown_lines(world, unit=False, running=False) == [
        "schedule 1 of 2: 0 7 * * * in Europe/Berlin", "schedule 2 of 2: 0 17 * * * in Europe/Berlin", schedule.NO_SESSION_LINE]
    shown_lines(world)
    assert tree(world.cfg) == before


def test_status_shows_a_cron_without_its_control_character(world):
    schedule_entries(world, MORNING, {**EVENING, "cron": "*/5\r0 7 * *"})

    assert entry_head(2, 2, "*/5\\x0d0 7 * *", "not approved") in shown_lines(world)


def test_moving_one_entry_onto_the_time_of_another_keeps_the_others_approval(world):
    schedule_entries(world, MORNING, EVENING)
    ask, asked = asking(True)
    assert on(world, ask=ask)[0] == 0 and len(asked) == 1
    onto = {**MORNING, "cron": "0 17 * * *"}
    schedule_entries(world, onto, EVENING)

    assert on(world, ask=ask)[0] == 0
    assert asked[-1].startswith("Approve schedule 1 of 2?") and approved_file(world) == [digest_of(onto), digest_of(EVENING)]

    away = {**MORNING, "cron": "0 9 * * *"}
    schedule_entries(world, away, EVENING)
    assert on(world, ask=ask)[0] == 0
    assert asked[-1].startswith("Approve schedule 1 of 2?") and len(asked) == 3
    assert digest_of(EVENING) in approved_file(world)
    assert on(world, ask=ask)[0] == 0 and len(asked) == 3
