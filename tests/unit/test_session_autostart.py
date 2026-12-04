"""Turning the Discord session's user unit off and asking what it is doing."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from localharness.cli import autostart, session_autostart as sa
from localharness.plugins import resolve
from localharness.provider import units
from tests.unit.trust_support import never_asked
from tests.unit.units_support import FakeManager, fake_manager  # noqa: F401 — the fixture

INTERPRETER = "/opt/lh/bin/python"
SHELL_PATH = "/usr/local/bin:/usr/bin:/bin"
RELOAD = ("systemctl", "--user", "daemon-reload")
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
