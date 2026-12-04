"""The Discord session's user unit: its text, its file beside the model unit's, its state and its fields."""
from __future__ import annotations

import os
import threading

import pytest

from localharness.provider import units as u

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
