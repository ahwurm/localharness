"""`localharness start --channel discord --autostart on|off|status` — the Discord session's user unit."""
from __future__ import annotations

import os

from localharness.cli import autostart
from localharness.cli.workspace import visible_text
from localharness.provider import units

STATUS_OFF_LINE = "Session: off — localharness start --channel discord --autostart on runs the discord session at login"
STATUS_ON_LINE = "Session: on — {path} ({file_state}, {active_state}, NRestarts {restarts}, MainPID {pid})"
STATUS_FOREIGN_LINE = "Session: foreign — {path} is not the unit localharness wrote"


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
    return [STATUS_ON_LINE.format(
        path=shown, file_state=visible_text(getattr(state, "unit_file_state", "") or "-"),
        active_state=visible_text(getattr(state, "active_state", "") or "-"),
        restarts=getattr(state, "n_restarts", "-"),
        pid=getattr(state, "main_pid", None) or "-")]


def doctor_row() -> str:
    return "; ".join(status_lines())
