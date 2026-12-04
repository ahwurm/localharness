"""`localharness start --channel discord --autostart on|off|status` — the Discord session's user unit."""
from __future__ import annotations

import os

from localharness.cli import autostart
from localharness.cli.workspace import visible_text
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
