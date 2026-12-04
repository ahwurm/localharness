"""The Discord session's user unit: its text, its file beside the model unit's, its state and its fields."""
from __future__ import annotations

import os
import threading

import pytest

from localharness.provider import units as u
from tests.unit.units_support import FakeManager, fake_manager  # noqa: F401

INTERPRETER = "/opt/lh/bin/python"
CONFIG_DIR = "/home/u/.localharness"
HOME = "/home/u"
FOLDER = "/home/u/.local/state/localharness/background/discord"
PATH_VALUE = "/usr/local/bin:/usr/bin:/bin"

GOLDEN = (
    "# written by localharness 0.30.0 — `localharness start --channel discord --autostart off` removes it\n"
    "[Unit]\n"
    "Description=LocalHarness Discord session\n"
    "After=localharness-llm.service\n"
    "StartLimitIntervalSec=0\n"
    "\n"
    "[Service]\n"
    f"WorkingDirectory={FOLDER}\n"
    f"Environment=HOME={HOME}\n"
    f"Environment=PATH={PATH_VALUE}\n"
    f"ExecStart={INTERPRETER} -I -m localharness start --channel discord --agent orchestrator --no-input "
    f"--config-dir {CONFIG_DIR}\n"
    "UnsetEnvironment=LOCALHARNESS_DIR LOCALHARNESS_HOME LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH GCONV_PATH "
    "PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE\n"
    "Restart=always\n"
    "RestartSec=30\n"
    "RestartPreventExitStatus=78 200\n"
    "KillSignal=SIGINT\n"
    "\n"
    "[Install]\n"
    "WantedBy=default.target\n"
)


@pytest.fixture(autouse=True)
def _redirected(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def render(**over):
    kw = dict(interpreter=INTERPRETER, config_dir=CONFIG_DIR, agent="orchestrator", folder=FOLDER,
              path=PATH_VALUE, home=HOME, version="0.30.0")
    kw.update(over)
    return u.render_session_unit(kw.pop("interpreter"), kw.pop("config_dir"), kw.pop("agent"),
                                 kw.pop("folder"), kw.pop("path"), **kw)


def test_the_render_is_the_golden_text():
    assert render() == GOLDEN


def test_the_config_dir_is_expanded_and_made_absolute():
    body = render(config_dir="~/.localharness")
    assert f"--config-dir {u.unit_config_dir('~/.localharness')}\n" in body


@pytest.mark.parametrize("over", [
    {"folder": "/home/u/a b"}, {"folder": "relative/dir"}, {"agent": "a b"}, {"agent": ""},
    {"path": "/usr/bin:bin"}, {"path": "/usr/bin:$HOME"}, {"interpreter": "python"}, {"home": "/home/u%"},
    {"version": "0.30.0 x"},
], ids=["folder-space", "folder-relative", "agent-space", "agent-empty", "path-relative", "path-dollar",
        "interpreter-relative", "home-percent", "version"])
def test_a_value_the_unit_cannot_carry_is_refused(over):
    with pytest.raises(ValueError):
        render(**over)


def test_the_environment_lines_survive_the_unset_list():
    lines = render().split("\n")
    service = lines[lines.index("[Service]"):lines.index("[Install]")]
    assert service.count(f"Environment=HOME={HOME}") == 1
    assert sum(line.startswith("Environment=PATH=") for line in service) == 1
    unset = next(line for line in lines if line.startswith("UnsetEnvironment="))
    names = unset[len("UnsetEnvironment="):].split()
    assert tuple(names) == u._UNSET_ENVIRONMENT and not {"HOME", "PATH"} & set(names)
    assert not next(line for line in lines if line.startswith("WorkingDirectory=")).split("=", 1)[1].startswith("-")


def test_the_header_is_the_harness_mark_and_names_off():
    first = render().split("\n", 1)[0]
    assert first.startswith(u.UNIT_HEADER_PREFIX)
    assert "localharness start --channel discord --autostart off" in first


def test_the_unit_sits_beside_the_model_unit():
    assert u.SESSION_UNIT == "localharness-session-discord.service"
    assert u.session_unit_path() == u.harness_unit_path().parent / u.SESSION_UNIT


def test_written_read_and_removed():
    model = u.write_harness_unit("model\n")
    before = model.read_bytes()
    path = u.write_session_unit(GOLDEN)
    assert path == u.session_unit_path() and path.stat().st_mode & 0o777 == 0o600
    assert u.read_session_unit() == GOLDEN
    assert u.remove_session_unit() is True and u.remove_session_unit() is False
    assert u.read_session_unit() is None
    assert model.read_bytes() == before


def _unit_dir(tmp_path):
    d = tmp_path / "cfg" / "systemd" / "user"
    d.mkdir(parents=True)
    return d


def test_a_link_at_the_name_is_replaced_and_removed_never_followed(tmp_path):
    d = _unit_dir(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("untouched\n")
    (d / u.SESSION_UNIT).symlink_to(elsewhere)
    assert u.read_session_unit() is None
    u.write_session_unit(GOLDEN)
    assert not (d / u.SESSION_UNIT).is_symlink() and u.read_session_unit() == GOLDEN
    assert elsewhere.read_text() == "untouched\n"
    (d / u.SESSION_UNIT).unlink()
    (d / u.SESSION_UNIT).symlink_to(elsewhere)
    assert u.remove_session_unit() is True
    assert not os.path.lexists(d / u.SESSION_UNIT) and elsewhere.read_text() == "untouched\n"


def test_a_symlinked_unit_directory_is_never_followed(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    parent = tmp_path / "cfg" / "systemd"
    parent.mkdir(parents=True)
    (parent / "user").symlink_to(real)
    with pytest.raises(OSError):
        u.write_session_unit(GOLDEN)
    assert list(real.iterdir()) == [] and u.read_session_unit() is None and u.remove_session_unit() is False


def test_unreadable_files_read_as_none(tmp_path):
    assert u.read_session_unit() is None
    d = _unit_dir(tmp_path)
    (d / u.SESSION_UNIT).write_bytes(b"#" * (u.UNIT_FILE_CAP + 1))
    assert u.read_session_unit() is None
    (d / u.SESSION_UNIT).unlink()
    if hasattr(os, "mkfifo"):
        os.mkfifo(d / u.SESSION_UNIT)
        result = []
        t = threading.Thread(target=lambda: result.append(u.read_session_unit()), daemon=True)
        t.start()
        t.join(5)
        assert not t.is_alive() and result == [None]


SHOW_ARGV = ("systemctl", "--user", "show", "-p", u._STATE_PROPS, "--", u.SESSION_UNIT)


def show(**over):
    fields = {"FragmentPath": str(u.session_unit_path()), "DropInPaths": "", "ActiveState": "active",
              "UnitFileState": "enabled", "NRestarts": "2", "ExecMainStatus": "0", "MainPID": "4242",
              "InvocationID": "abc", "Result": "success"}
    fields.update(over)
    return "".join(f"{k}={v}\n" for k, v in fields.items() if v is not None)


def test_the_state_is_the_managers_show_of_the_session_unit(fake_manager):
    fake_manager.answer(SHOW_ARGV, show())
    state = u.session_unit_state()
    assert state == u.UnitRuntimeState(
        "abc", 2, main_pid=4242, active_state="active", unit_file_state="enabled",
        fragment_path=str(u.session_unit_path()), drop_in_paths="", exec_main_status=0, result="success")
    assert fake_manager.calls == [SHOW_ARGV]


@pytest.mark.parametrize("answer", [
    {"out": None}, {"out": show(), "code": 1}, {"out": show(NRestarts="x")}, {"out": show(MainPID=None)},
], ids=["unanswered", "code-1", "unreadable-number", "no-main-pid"])
def test_no_answer_or_an_unreadable_number_is_none(fake_manager, answer):
    fake_manager.answer(SHOW_ARGV, **answer)
    assert u.session_unit_state() is None


def test_the_fields_are_the_agent_and_the_folder():
    assert u.session_unit_fields(GOLDEN) == ("orchestrator", FOLDER)
    twice = GOLDEN.replace("ExecStart=", "ExecStart=/bin/true\nExecStart=", 1)
    assert u.session_unit_fields(twice) == (None, FOLDER)
    without = GOLDEN.replace(f"WorkingDirectory={FOLDER}\n", "")
    assert u.session_unit_fields(without) == ("orchestrator", None)
    in_unit = without.replace("[Unit]\n", f"[Unit]\nWorkingDirectory={FOLDER}\n")
    assert u.session_unit_fields(in_unit) == ("orchestrator", None)


@pytest.mark.parametrize("body, current", [
    (render(version=None), True),
    (render(version="0.0.1"), True),
    (GOLDEN.replace("0.30.0", "0.30.0 x", 1), False),
    (GOLDEN.replace(" — `localharness", " `localharness", 1), False),
    (GOLDEN.replace("RestartSec=30", "RestartSec=5"), False),
    (GOLDEN.replace("RestartSec=30\n", "RestartSec=30\nEnvironment=FOO=1\n"), False),
    (GOLDEN.replace(f"Environment=HOME={HOME}\n", ""), False),
], ids=["as-written-now", "older-header", "bad-version", "no-version-separator", "hand-edit", "extra-environment", "home-missing"])
def test_a_unit_is_current_only_as_on_writes_it_now(body, current):
    assert u.session_unit_current(body) is current


def test_the_session_unit_is_not_another_launcher(fake_manager):
    path = u.write_session_unit(GOLDEN)
    fake_manager.answer(("systemctl", "--user", "list-unit-files", "--type=service", "--plain", "--no-legend",
                         "--no-pager"), f"{u.SESSION_UNIT} enabled\n")
    fake_manager.answer(("systemctl", "--user", "show", "-p", "Id,FragmentPath,UnitFileState,ActiveState", "--",
                         u.SESSION_UNIT),
                        f"Id={u.SESSION_UNIT}\nFragmentPath={path}\nUnitFileState=enabled\nActiveState=active\n")
    assert u.other_launchers({8080}) == []
