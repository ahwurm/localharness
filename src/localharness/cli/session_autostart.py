"""`localharness start --channel discord --autostart on|off|status` — the Discord session's user unit."""
from __future__ import annotations

import asyncio
import os
import re
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

import typer
from rich.console import Console

from localharness.cli import autostart, model_ops, schedule
from localharness.cli.workspace import local_operator, visible_text
from localharness.config import trust
from localharness.config.loader import ConfigLoader, ConfigValidationError
from localharness.config.paths import WORKSPACE_DIR_NAME, global_config_dir, resolve_config_dir
from localharness.core.filelock import LockHeld, try_lock
from localharness.core.private_files import PRIVATE_DIR_MODE
from localharness.plugins.resolve import resolve
from localharness.provider import units

console = Console()
err_console = Console(stderr=True)

CHANNEL_LINE = "--autostart is for --channel discord only"
ALONE_LINE = "--autostart takes only --channel, --agent and --config-dir"
TERMINAL_LINE = "autostart is set from a terminal: localharness start --channel discord --autostart {mode}"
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
EXIT_STOPPED_LINE = ("last exit {code}; it is stopped: "
                     "run localharness start --channel discord --autostart on to start it")
OFF_RECEIPT = ("autostart off: removed {path}; the discord session no longer starts at login. "
               "Its folder {folder} and trust record stay")
RECEIPT_BOOT = "autostart on: {path} runs {agent} on discord at login and boot (linger on); folder {folder}"
RECEIPT_LOGIN = ("autostart on: {path} runs {agent} on discord at login "
                 "(at boot too after: loginctl enable-linger {user}); folder {folder}")
NO_CONFIG_LINE = "no config yet: run localharness start once at a terminal"
DISPATCH_OFF_LINE = "dispatch is not on: localharness plugins enable dispatch"
NO_ACCOUNT_LINE = "discord has no token: localharness plugins enable dispatch --set discord.token=…"
NO_ALLOW_LINE = "discord has no allowed account: localharness plugins pair dispatch"
OWNER_LESS_LINE = ("discord: several accounts are allowed and none is the owner, so nothing is sent first: "
                   "localharness plugins enable dispatch --set discord.owner=<id>")
NOT_MACHINE_AGENT_LINE = "{agent} is not a machine-level agent: put its file in {config_dir}/agents/"
CONFIG_ELSEWHERE_LINE = ("{source} makes the config directory {config_dir}; a background session reads "
                         "~/.localharness only: run this again without --config-dir "
                         "and with LOCALHARNESS_DIR and LOCALHARNESS_HOME unset")
SCHEDULE_INVALID_LINE = "schedule: {file} does not load: {field}: {why}"
CONFIG_UNREADABLE_LINE = "the config cannot be loaded: {why}"
FOREIGN_ON_LINE = "autostart on: {path} is not the unit localharness wrote: remove it and run this again"
RESTARTED_CLAUSE = " — session restarted"
GONE_LINE = ("autostart off: {path} is gone but the manager still has the unit: run "
             "systemctl --user disable --now " + units.SESSION_UNIT + ", then systemctl --user daemon-reload")
ON_AGAIN = "once that is fixed, run localharness start --channel discord --autostart on again"
OFF_AGAIN = "nothing was removed; once that is fixed, run localharness start --channel discord --autostart off again"
RELOAD_AGAIN = "the file is removed; run systemctl --user daemon-reload"
APPROVE_QUESTION = "Approve this schedule? It will run with nobody watching. [y/N] (N starts the session without it)"
APPROVE_ONE = "Approve schedule {names} of {total}? It will run with nobody watching. [y/N] (N starts the session without it)"
APPROVE_SEVERAL = "Approve schedules {names} of {total}? They will run with nobody watching. [y/N] (N starts the session without them)"
LATER = "Approve later with: localharness start --channel discord --autostart on"
NOT_APPROVED_LINE = f"schedule not approved; the session runs without it. {LATER}"
NOT_APPROVED_ENTRY = "schedule {k} of {n} not approved; the session runs without it. " + LATER
ENTRY_SKIPPED_LINE = "schedule {k} of {n} " + schedule.SKIPPED_ROW
ENTRY_NEXT_LINE = "schedule {k} of {n} {next}"
ENTRY_HEAD = "schedule {k} of {n}: {state}"
CRON_LINE = "cron: {cron}"
ZONE_LINE = "zone: {zone}"
TASK_LINE = "task:"
QUIET_LINE = ("quiet: {quiet} (the model is told to reply with exactly this when there is nothing to tell you; "
              "such a run sends you nothing)")
MODE_AUTO_LINE = "Mode auto: shell commands run unasked. A risky one is held and sent to you."
NO_SERVER_LINE = ("No model server answers and model autostart is off, so a scheduled run will wait. "
                  "Run: localharness model --autostart on")
MODE_OTHER_LINE = "Mode {mode}: a call that needs an answer is put to you, and refused if you do not answer."
MODE_LINES = {
    "auto": MODE_AUTO_LINE,
    "unattended": "Mode unattended: every call runs unasked, except one after a saved page was read, which is held and sent to you.",
    "read-only": "Mode read-only: writes, non-read-only shell and code execution are refused.",
}
EXIT_LINES = {78: EXIT_REFUSED_LINE, 200: EXIT_NO_FOLDER_LINE, 203: EXIT_NO_PROGRAM_LINE}


def verb_failed(mode: str, verb: str, result: "units.ManagerResult | None", then: str) -> str:
    return f"{autostart._verb_error(mode, verb, result, None)}; {then}"


def is_running(state: object) -> bool:
    return state is not None and state.active_state in ("active", "activating", "reloading")


def unit_lines(state: object) -> list[str]:
    path = units.session_unit_path()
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
    active = getattr(state, "active_state", "")
    if code and (code in EXIT_LINES or active in ("activating", "inactive", "failed")):
        other = EXIT_OTHER_LINE if active == "activating" else EXIT_STOPPED_LINE
        lines.append(EXIT_LINES.get(code) or other.format(code=code))
    return [*lines, LOG_LINE]


def status_lines() -> list[str]:
    """The session unit's lines, read from its file and one `show`; nothing is written."""
    return unit_lines(units.session_unit_state())


def schedule_invalid_line(cfg: Path, agent: str) -> str | None:
    """The line naming the agent file and the schedule's own load error; None when the agent loads or fails for another reason."""
    try:
        ConfigLoader(config_dir=cfg, local_config_dir=None).load_agent(agent)
    except ConfigValidationError as exc:
        bad = next((e for e in exc.errors if e.field_path.split(".")[0] == "schedule"), None)
        if bad is not None:
            found = re.fullmatch(r"schedule\.(\d+)(?:\.(.+))?", bad.field_path)
            field = bad.field_path if found is None else " ".join(filter(None, ("schedule entry", str(int(found[1]) + 1), found[2])))
            return SCHEDULE_INVALID_LINE.format(file=autostart.display_path(exc.path), field=field,
                                                why=visible_text(bad.message))
    except Exception:  # noqa: BLE001
        pass
    return None


def schedule_status(cfg: Path, state: object) -> list[str]:
    """The agent's schedule lines for `status`: the agent the unit file names, else the one `on` would pick."""
    body = units.read_session_unit()
    marked = body is not None and body.startswith(units.UNIT_HEADER_PREFIX)
    agent = units.session_unit_fields(body)[0] if marked else None
    if agent is None:
        from localharness.cli.start_cmd import default_root_agent
        try:
            agents = ConfigLoader(config_dir=cfg, local_config_dir=None).discover_agents()
        except Exception:  # noqa: BLE001
            return []
        agent = default_root_agent(agents)["name"] if agents else "orchestrator"
    invalid = schedule_invalid_line(cfg, agent)
    return [invalid] if invalid else schedule.schedule_lines(cfg, agent, unit=marked, running=is_running(state))


def doctor_row() -> str:
    return "; ".join(status_lines())


def turn_off(*, out: autostart.Say, err: autostart.Say) -> int:
    """Stop, disable and remove the harness's own session unit; its folder and trust record stay."""
    if units.systemctl_path() is None:
        err(autostart.NO_MANAGER_LINE)
        return 1
    path = units.session_unit_path()
    shown = autostart.display_path(path)
    state = units.session_unit_state()
    loaded = bool(getattr(state, "fragment_path", ""))
    if not os.path.lexists(path):
        if loaded:
            err(GONE_LINE.format(path=shown))
            return 1
        out(autostart.OFF_NOTHING.format(path=shown))
        return 0
    body = units.read_session_unit()
    if body is None or not body.startswith(units.UNIT_HEADER_PREFIX):
        err(autostart.OFF_FOREIGN.format(path=shown, why="it has no localharness mark"))
        return 1
    folder = units.session_unit_fields(body)[1]
    try:
        if state is not None and not loaded:
            units.systemctl_user("disable", units.SESSION_UNIT)
        else:
            units.systemctl_user("reset-failed", units.SESSION_UNIT)
            disabled = units.systemctl_user("disable", "--now", units.SESSION_UNIT)
            if disabled is None or disabled.code != 0:
                err(verb_failed("off", "disable", disabled, OFF_AGAIN))
                return 1
        units.remove_session_unit()
    except OSError as exc:
        err(autostart.REFUSED_LINE.format(mode="off", why=visible_text(exc)))
        return 1
    reloaded = units.systemctl_user("daemon-reload")
    if reloaded is None or reloaded.code != 0:
        err(verb_failed("off", "daemon-reload", reloaded, RELOAD_AGAIN))
        return 1
    out(OFF_RECEIPT.format(path=shown, folder=autostart.display_path(folder) if folder else "-"))
    return 0


def state_folder() -> Path:
    xdg = os.environ.get("XDG_STATE_HOME", "")
    base = Path(xdg) if xdg and os.path.isabs(xdg) else Path.home() / ".local" / "state"
    return base / "localharness" / "background" / "discord"


def preconditions(cfg: Path, agent: str | None, environ: Mapping[str, str]) -> tuple[list[str], str]:
    """Every unmet condition of turning the session on, in a fixed order, and the agent it would run."""
    from localharness.cli.start_cmd import default_root_agent
    lines: list[str] = []
    home_config = os.path.realpath(Path.home() / WORKSPACE_DIR_NAME)
    off = next((p for p in (cfg, global_config_dir()) if os.path.realpath(p) != home_config), None)
    if off is not None:
        source = next((n for n in ("LOCALHARNESS_DIR", "LOCALHARNESS_HOME") if environ.get(n)), "--config-dir")
        return [CONFIG_ELSEWHERE_LINE.format(source=source, config_dir=autostart.display_path(off))], agent or ""
    if not (cfg / "config.yaml").exists():
        return [NO_CONFIG_LINE], agent or ""
    try:
        loader = ConfigLoader(config_dir=cfg, local_config_dir=None)
        resolution = resolve(loader)
        agents = loader.discover_agents()
    except Exception as exc:  # noqa: BLE001
        return [CONFIG_UNREADABLE_LINE.format(why=visible_text(exc))], agent or ""
    entry = resolution.plan.entry("dispatch")
    if entry is None or entry.state != "on":
        lines += resolution.problems(include=lambda e: e.name == "dispatch") or [DISPATCH_OFF_LINE]
    discord = getattr(getattr(resolution.settings.get("dispatch"), "config", None), "discord", None)
    if discord is not None and not discord.token.get_secret_value():
        lines.append(NO_ACCOUNT_LINE)
    elif discord is not None and not discord.allow:
        lines.append(NO_ALLOW_LINE)
    elif discord is not None and not discord.resolved_owner():
        lines.append(OWNER_LESS_LINE)
    name = agent or (default_root_agent(agents)["name"] if agents else "orchestrator")
    if name not in {a.get("name") for a in agents}:
        lines.append(NOT_MACHINE_AGENT_LINE.format(agent=visible_text(name), config_dir=autostart.display_path(cfg)))
    elif invalid := schedule_invalid_line(cfg, name):
        lines.append(invalid)
    return lines, name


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


def confirm(question: str) -> bool:
    return typer.confirm(question, default=False, show_default=False, prompt_suffix=" ")


def hand_run_holder(cfg: Path, agent: str, state: object) -> list[str]:
    """The line naming a session started by hand that keeps the schedule; the unit's own session is not named."""
    try:
        try_lock(cfg / "schedule" / f"{agent}.lock").close()
    except LockHeld as held:
        if held.pid != str(getattr(state, "main_pid", None)):
            return [schedule.HELD_LINE.format(pid=held.pid)]
    except OSError:
        pass
    return []


def approve_question(places: list[int], total: int) -> str:
    """The one question, naming by place the entries it is about."""
    if total == 1:
        return APPROVE_QUESTION
    names = str(places[0]) if len(places) == 1 else f"{', '.join(map(str, places[:-1]))} and {places[-1]}"
    return (APPROVE_ONE if len(places) == 1 else APPROVE_SEVERAL).format(names=names, total=total)


def entry_lines(found: list[schedule.Entry], approved: set[str]) -> list[str]:
    """What `on` prints of each entry: a block headed by its place when there are several."""
    out: list[str] = []
    for e in found:
        if len(found) > 1:
            state = (f"skipped, it runs at the same time as schedule {e.skipped_by}" if e.skipped_by is not None
                     else "approved" if e.digest in approved else "not approved")
            out.append(ENTRY_HEAD.format(k=e.k, n=len(found), state=state))
        out += [CRON_LINE.format(cron=e.cron_shown), ZONE_LINE.format(zone=e.where)]
        if e.skipped_by is None:
            first, *more = e.schedule.task.splitlines()
            known = len(found) > 1 and e.digest in approved
            out += [TASK_LINE, visible_text(first) + (" ..." if more else "") if known else visible_text(e.schedule.task)]
            if e.schedule.quiet is not None:
                out.append(QUIET_LINE.format(quiet=visible_text(e.schedule.quiet)))
    return out


def receipt_lines(found: list[schedule.Entry], approved: set[str]) -> list[str]:
    out: list[str] = []
    for e in found:
        n = len(found)
        if e.skipped_by is not None:
            out.append(ENTRY_SKIPPED_LINE.format(k=e.k, n=n, j=e.skipped_by))
        elif e.digest not in approved:
            out.append(NOT_APPROVED_ENTRY.format(k=e.k, n=n) if n > 1 else NOT_APPROVED_LINE)
        elif (line := schedule.next_line(e.schedule, datetime.now(UTC))) is not None:
            out.append(ENTRY_NEXT_LINE.format(k=e.k, n=n, next=line) if n > 1 else line)
    return out


def no_server_line(cfg: Path) -> str | None:
    """The warning when the model server is on this machine, has no unit and does not answer."""
    try:
        provider = ConfigLoader(config_dir=cfg, local_config_dir=None).load_harness().provider
    except Exception:  # noqa: BLE001
        return None
    if not model_ops.is_loopback(provider.base_url) or os.path.lexists(units.harness_unit_path()):
        return None
    return None if asyncio.run(schedule.probe_for(lambda: provider)()) else NO_SERVER_LINE


def approve_schedule(cfg: Path, agent: str, state: object, *, out: autostart.Say,
                     ask: Callable[[str], bool] | None) -> list[str]:
    """Show the agent's schedule, ask once for the entries not approved, write the approvals on yes; the lines the receipt adds."""
    try:
        config = ConfigLoader(config_dir=cfg, local_config_dir=None).load_agent(agent)
    except Exception:  # noqa: BLE001
        return []
    found = schedule.entries(config.schedule)
    if not found:
        return []
    if not schedule.plain_name(agent):
        return [schedule.BAD_NAME_LINE]
    mode = config.permissions.mode
    approved = schedule.read_approvals(cfg, agent)
    for line in (*entry_lines(found, approved), MODE_LINES.get(mode) or MODE_OTHER_LINE.format(mode=visible_text(mode))):
        out(line)
    fresh = [e.k for e in found if e.skipped_by is None and e.digest not in approved]
    if fresh and (ask or confirm)(approve_question(fresh, len(found))):
        schedule.write_approvals(cfg, agent, list(dict.fromkeys(
            e.digest for e in found if e.skipped_by is None or e.digest in approved)))
        approved = schedule.read_approvals(cfg, agent)
    warn = no_server_line(cfg) if any(e.digest in approved for e in found) else None
    return [*hand_run_holder(cfg, agent, state), *receipt_lines(found, approved), *([warn] if warn else [])]


def turn_on(config_dir: Path, agent: str | None, *, environ: Mapping[str, str], cwd: str,
            out: autostart.Say, err: autostart.Say, ask: Callable[[str], bool] | None = None) -> int:
    """Write and enable the session's unit for `agent`; every unmet condition is listed and nothing is written."""
    if units.systemctl_path() is None:
        err(autostart.NO_MANAGER_LINE)
        return 1
    path = units.session_unit_path()
    present = os.path.lexists(path)
    current = units.read_session_unit() if present else None
    marked = current is not None and current.startswith(units.UNIT_HEADER_PREFIX)
    kept_agent, kept_folder = units.session_unit_fields(current) if marked else (None, None)
    lines, name = preconditions(config_dir, agent or kept_agent, environ)
    if lines:
        for line in lines:
            err(line)
        return 2
    if present and not marked:
        err(FOREIGN_ON_LINE.format(path=autostart.display_path(path)))
        return 1
    folder = Path(kept_folder) if kept_folder else state_folder()
    try:
        captured = units.capture_shell_env({"PATH": environ.get("PATH", "")}, cwd)
        body = units.render_session_unit(sys.executable, config_dir, name, str(folder), captured.env["PATH"],
                                         home=units.harness_home())
    except ValueError as exc:
        err(autostart.REFUSED_LINE.format(mode="on", why=visible_text(exc)))
        return 2
    state = units.session_unit_state()
    running = is_running(state)
    try:
        added = approve_schedule(config_dir, name, state, out=out, ask=ask)
    except OSError as exc:
        err(autostart.REFUSED_LINE.format(mode="on", why=visible_text(exc)))
        return 1
    try:
        make_folder(folder)
    except OSError as exc:
        err(autostart.REFUSED_LINE.format(mode="on", why=visible_text(exc)))
        return 1
    try:
        units.write_session_unit(body)
    except OSError as exc:
        err(autostart.WRITE_FAILED_LINE.format(mode="on", path=autostart.display_path(path), why=visible_text(exc)))
        return 1
    steps = ([("enable", units.SESSION_UNIT), ("restart", units.SESSION_UNIT)] if running
             else [("enable", "--now", units.SESSION_UNIT)])
    for verb, *args in [("daemon-reload",), *steps]:
        result = units.systemctl_user(verb, *args)
        if result is None or result.code != 0:
            err(verb_failed("on", verb, result, ON_AGAIN))
            return 1
    if captured.dropped:
        err(autostart.captured_text(captured))
    out(receipt(path, name, folder) + (RESTARTED_CLAUSE if running else ""))
    for line in added:
        out(line)
    return 0


def _refuse(line: str) -> NoReturn:
    err_console.print(line, markup=False, soft_wrap=True)
    raise typer.Exit(2)


def run(mode: str, channel: str, agent: str | None, config_dir: str | None, *, no_input: bool,
        with_other_arguments: bool) -> NoReturn:
    """`start --channel discord --autostart <mode>`: always exits, never starts a session."""
    if channel != "discord":
        _refuse(CHANNEL_LINE)
    if with_other_arguments or no_input:
        _refuse(ALONE_LINE)
    if mode not in ("on", "off", "status"):
        _refuse(autostart.AUTOSTART_MODE_LINE)
    cfg = resolve_config_dir(config_dir)

    def out(line: str) -> None:
        console.print(line, markup=False, soft_wrap=True)

    def err(line: str) -> None:
        err_console.print(line, markup=False, soft_wrap=True)

    if mode == "status":
        state = units.session_unit_state()
        for line in (*unit_lines(state), *schedule_status(cfg, state), *autostart.status_lines(cfg)):
            out(line)
        raise typer.Exit(0)
    if not local_operator(False):
        _refuse(TERMINAL_LINE.format(mode=mode))
    if mode == "off":
        raise typer.Exit(turn_off(out=out, err=err))
    raise typer.Exit(turn_on(cfg, agent, environ=os.environ, cwd=os.getcwd(), out=out, err=err))
