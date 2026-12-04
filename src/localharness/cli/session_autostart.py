"""`localharness start --channel discord --autostart on|off|status` — the Discord session's user unit."""
from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

from localharness.cli import autostart
from localharness.cli.workspace import visible_text
from localharness.config import trust
from localharness.config.loader import ConfigLoader
from localharness.core.private_files import PRIVATE_DIR_MODE
from localharness.provider import units

STATUS_OFF_LINE = "Session: off — localharness start --channel discord --autostart on runs the discord session at login"
STATUS_ON_LINE = "Session: on — {path} ({file_state}, {active_state}, NRestarts {restarts}, MainPID {pid})"
STATUS_FOREIGN_LINE = "Session: foreign — {path} is not the unit localharness wrote"
UNIT_STALE_LINE = ("the unit file is not what on writes now (edited by hand, or written by an older localharness): "
                   "run localharness start --channel discord --autostart on to rewrite it")
AGENT_LINE = "agent: {agent}"
FOLDER_LINE = "folder: {folder}"
FOLDER_MISSING_LINE = "folder: {folder} (missing)"
LOG_LINE = "log: journalctl --user -u " + units.SESSION_UNIT
EXIT_REFUSED_LINE = ("stopped (exit 78): only you can fix it — no config, dispatch off, not installed or not started, "
                     "no bot token or no allowed account, a token Discord rejected, the Message Content intent off, "
                     "or a session lock it cannot take; the log says which. "
                     "Then run: localharness start --channel discord --autostart on")
EXIT_NO_FOLDER_LINE = ("stopped (exit 200): the folder is missing; "
                       "localharness start --channel discord --autostart on makes it again")
EXIT_NO_PROGRAM_LINE = ("could not start (exit 203): the harness was moved or upgraded since on; "
                        "run localharness start --channel discord --autostart on again")
EXIT_OTHER_LINE = "last exit {code}; it starts again within 30 seconds"
OFF_RECEIPT = ("autostart off: removed {path}; the discord session no longer starts at login. "
               "Its folder {folder} and trust record stay")
RECEIPT_BOOT = "autostart on: {path} runs {agent} on discord at login and boot (linger on); folder {folder}"
RECEIPT_LOGIN = ("autostart on: {path} runs {agent} on discord at login "
                 "(at boot too after: loginctl enable-linger {user}); folder {folder}")
EXIT_LINES = {78: EXIT_REFUSED_LINE, 200: EXIT_NO_FOLDER_LINE, 203: EXIT_NO_PROGRAM_LINE}


def status_lines() -> list[str]:
    """The session unit's lines, read from its file and one `show`; nothing is written."""
    path = units.session_unit_path()
    state = units.session_unit_state()
    if not os.path.lexists(path) and not getattr(state, "fragment_path", ""):
        return [STATUS_OFF_LINE]
    shown = autostart.display_path(path)
    body = units.read_session_unit()
    if body is None or not body.startswith(units.UNIT_HEADER_PREFIX):
        return [STATUS_FOREIGN_LINE.format(path=shown)]
    lines = [STATUS_ON_LINE.format(
        path=shown, file_state=visible_text(getattr(state, "unit_file_state", "") or "-"),
        active_state=visible_text(getattr(state, "active_state", "") or "-"),
        restarts=getattr(state, "n_restarts", "-"),
        pid=getattr(state, "main_pid", None) or "-")]
    if not units.session_unit_current(body):
        lines.append(UNIT_STALE_LINE)
    agent, folder = units.session_unit_fields(body)
    lines.append(AGENT_LINE.format(agent=visible_text(agent or "-")))
    if folder is None:
        lines.append(FOLDER_LINE.format(folder="-"))
    else:
        line = FOLDER_LINE if os.path.isdir(folder) else FOLDER_MISSING_LINE
        lines.append(line.format(folder=autostart.display_path(folder)))
    lines.append(autostart.LINGER_ON_LINE if units.linger_on() else autostart.LINGER_OFF_LINE.format(
        user=visible_text(units.current_user())))
    code = getattr(state, "exec_main_status", 0)
    if code:
        lines.append(EXIT_LINES.get(code) or EXIT_OTHER_LINE.format(code=code))
    return [*lines, LOG_LINE]


def doctor_row() -> str:
    return "; ".join(status_lines())


def turn_off(*, out: autostart.Say, err: autostart.Say) -> int:
    """Stop, disable and remove the harness's own session unit; its folder and trust record stay."""
    if units.systemctl_path() is None:
        err(autostart.NO_MANAGER_LINE)
        return 1
    path = units.session_unit_path()
    shown = autostart.display_path(path)
    if not os.path.lexists(path) and not getattr(units.session_unit_state(), "fragment_path", ""):
        out(autostart.OFF_NOTHING.format(path=shown))
        return 0
    body = units.read_session_unit()
    if body is None or not body.startswith(units.UNIT_HEADER_PREFIX):
        err(autostart.OFF_FOREIGN.format(path=shown, why="it has no localharness mark"))
        return 1
    folder = units.session_unit_fields(body)[1]
    units.systemctl_user("reset-failed", units.SESSION_UNIT)
    disabled = units.systemctl_user("disable", "--now", units.SESSION_UNIT)
    if disabled is None or disabled.code != 0:
        err(autostart._verb_error("off", "disable", disabled, None))
        return 1
    units.remove_session_unit()
    reloaded = units.systemctl_user("daemon-reload")
    if reloaded is None or reloaded.code != 0:
        err(autostart._verb_error("off", "daemon-reload", reloaded, None))
        return 1
    out(OFF_RECEIPT.format(path=shown, folder=autostart.display_path(folder) if folder else "-"))
    return 0


def state_folder() -> Path:
    xdg = os.environ.get("XDG_STATE_HOME", "")
    base = Path(xdg) if xdg and os.path.isabs(xdg) else Path.home() / ".local" / "state"
    return base / "localharness" / "background" / "discord"


def preconditions(cfg: Path, agent: str | None) -> tuple[list[str], str]:
    """The unmet conditions of turning the session on, and the agent it would run."""
    from localharness.cli.start_cmd import default_root_agent
    agents = ConfigLoader(config_dir=cfg, local_config_dir=None).discover_agents()
    name = agent or (default_root_agent(agents)["name"] if agents else "orchestrator")
    return [], name


def make_folder(folder: Path) -> None:
    """Make the folder and trust it with no servers, only when this call made it."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(folder, PRIVATE_DIR_MODE)
    except FileExistsError:
        return
    try:
        trust.record_trust(folder, True)
        trust.record_executables(folder, [])
    except OSError:
        os.rmdir(folder)
        raise


def receipt(path: Path, agent: str, folder: Path) -> str:
    shown = dict(path=autostart.display_path(path), agent=visible_text(agent), folder=autostart.display_path(folder))
    if units.linger_on():
        return RECEIPT_BOOT.format(**shown)
    return RECEIPT_LOGIN.format(user=visible_text(units.current_user()), **shown)


def turn_on(config_dir: Path, agent: str | None, *, environ: Mapping[str, str], cwd: str,
            out: autostart.Say, err: autostart.Say) -> int:
    """Write and enable the session's unit for `agent`; every unmet condition is listed and nothing is written."""
    if units.systemctl_path() is None:
        err(autostart.NO_MANAGER_LINE)
        return 1
    lines, name = preconditions(config_dir, agent)
    if lines:
        for line in lines:
            err(line)
        return 2
    folder = state_folder()
    try:
        captured = units.capture_shell_env(environ, cwd)
        body = units.render_session_unit(sys.executable, config_dir, name, str(folder), captured.env["PATH"],
                                         home=units.harness_home())
    except ValueError as exc:
        err(autostart.REFUSED_LINE.format(mode="on", why=visible_text(exc)))
        return 2
    try:
        make_folder(folder)
    except OSError as exc:
        err(autostart.REFUSED_LINE.format(mode="on", why=visible_text(exc)))
        return 1
    try:
        path = units.write_session_unit(body)
    except OSError as exc:
        err(autostart.WRITE_FAILED_LINE.format(mode="on", path=autostart.display_path(units.session_unit_path()),
                                               why=visible_text(exc)))
        return 1
    for verb, args in (("daemon-reload", ()), ("enable", ("--now", units.SESSION_UNIT))):
        result = units.systemctl_user(verb, *args)
        if result is None or result.code != 0:
            err(autostart._verb_error("on", verb, result, None))
            return 1
    out(receipt(path, name, folder))
    return 0
