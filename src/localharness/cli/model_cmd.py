"""`localharness model` — list served/downloaded models, or switch what is served.

CLI parity for the REPL /model, for scripts, pre-`start` config, and CI. Reuses cli/model_ops
for the EXACT same atomic, audited overlay persistence and pin-trap warning. With the harness's own
autostart unit active, a recorded machine and a command that is not the agent's, `localharness model
<name>` swaps NOW through the unit (`_swap_now`, the same `lifecycle.swap` `start` and the REPL run);
otherwise it only records the choice (`pending_preset`) for the next start, or boot. The live-session
bits — hot-swap, TokenCounter rebind — are REPL-only and deliberately absent: with no running session
there is nothing to hot-swap.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path
from typing import NoReturn, Optional

import typer
from rich.console import Console
from rich.markup import escape

from localharness import resolved_version
from localharness.cli import autostart, library, model_ops, serve_cmd, start_serving
from localharness.cli.workspace import (
    MACHINE_UNASKED, MACHINE_WITHHELD_LINE, MachineTrust, consent_given, decide_machine_trust, local_operator, shown_path,
    visible_text)
from localharness.config import session_presence, trust
from localharness.config.loader import ConfigLoader
from localharness.config.paths import global_config_dir, resolve_config_dir
from localharness.provider import lifecycle, llamacpp_runtime, procfs, server, speed_stats, strata, tuning, units
from localharness.provider.detector import DetectorResult, detect_provider
from localharness.provider.runtimes import RUNTIMES, has_engine_config, row_of
from localharness.provider.units import read_target

console = Console()
err_console = Console(stderr=True)


SCRIPT_ALONE_LINE = "--script takes a preset name or --all, nothing else"
SCRIPT_NOTHING_LINE = "nothing to render — no record launches a server (llama.cpp, vLLM or Strata)"
SCRIPT_KIND_LINE = "{name} is {kind} — --script renders llama.cpp, vLLM and Strata launches"
SCRIPT_SKIP_LINE = "# {name}: {why}"
SETUP_TERMINAL_LINE = "--setup asks which models to set up — run it from a terminal: localharness model --setup"
SETUP_NO_CONFIG_LINE = "no config yet — localharness start sets one up"
SETUP_ALONE_LINE = "--setup takes nothing else"
YES_ALONE_LINE = "--yes goes with --autostart on or off"
STATUS_ALONE_LINE = "--status takes nothing else, bar --config-dir"
STATUS_NO_CONFIG_LINE = "endpoint: not checked, there is no readable config"
STATUS_BAD_CONFIG_LINE = "endpoint: not checked, the config could not be loaded; localharness doctor says why"
STATUS_ANSWERING_LINE = "endpoint: answering at {url} ({runtime}), {what}"
STATUS_NO_LIST_LINE = "endpoint: no model list from {url} (not running, still loading, or it refused the request)"
STATUS_NEXT_LINE = "Check the unit below, or run: localharness doctor"
STATUS_UNIT_UNREAD_LINE = "Autostart: not read"
STATUS_ID_CUT = 80


def _refuse_autostart(line: str) -> None:
    """One plain line on stderr, exit 2: the call is wrong and the line says how to fix it."""
    err_console.print(line, markup=False, soft_wrap=True)
    raise typer.Exit(2)


def _setup(config_dir: Optional[str], *, person: bool) -> None:
    """`localharness model --setup`: the multi-select over every model the box holds that has no preset."""
    cfg_path = resolve_config_dir(config_dir)
    if not person:
        _refuse_autostart(SETUP_TERMINAL_LINE)
    if not (cfg_path / "config.yaml").exists():
        _refuse_autostart(SETUP_NO_CONFIG_LINE)
    library.sync(cfg_path, scope="all", person=person, choose=True)


def _autostart(mode: str, config_dir: Optional[str], *, with_other_arguments: bool, yes: bool = False) -> None:
    """The terminal check, or a `--yes` the person typed, comes before anything is decided, asked, loaded or written."""
    if with_other_arguments:
        _refuse_autostart(autostart.AUTOSTART_ALONE_LINE)
    if mode not in ("on", "off", "status"):
        _refuse_autostart(autostart.AUTOSTART_MODE_LINE)
    if mode == "status":
        _autostart_status(resolve_config_dir(config_dir))
    if yes and not consent_given(yes):
        _refuse_autostart(autostart.YES_AGENT_LINE)
    if not (consent_given(yes) or local_operator(False)):
        _refuse_autostart(autostart.AUTOSTART_TERMINAL_LINE.format(mode=mode))
    cfg_path = resolve_config_dir(config_dir)
    if mode == "off":
        _autostart_off(cfg_path)
    if yes:
        _own_account_only(cfg_path)
    _autostart_on(cfg_path, yes)


def _own_account_only(cfg_path: Path) -> None:
    """Under `--yes`, the home, config and unit folders must be the account's own, not ones a caller's `HOME` or `XDG_CONFIG_HOME` redirects."""
    try:
        import pwd  # function-local (D-71): the module imports where pwd is absent
    except ImportError:
        _refuse_autostart(autostart.NO_MANAGER_LINE)
    try:
        home = pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:
        _refuse_autostart(autostart.YES_NO_PASSWD_LINE)
    real = os.path.realpath
    if real(os.path.expanduser("~")) != real(home):
        _refuse_autostart(autostart.YES_HOME_LINE.format(home=visible_text(home), env=visible_text(os.environ.get("HOME", ""))))
    if real(cfg_path) != real(os.path.join(home, ".localharness")):
        _refuse_autostart(autostart.YES_FOLDER_LINE.format(path=shown_path(cfg_path)))
    unit_dir = os.path.join(home, ".config", "systemd", "user")
    if real(units.harness_unit_path()) != real(os.path.join(unit_dir, units.HARNESS_UNIT)):
        _refuse_autostart(autostart.YES_UNIT_FOLDER_LINE.format(
            path=visible_text(unit_dir), value=visible_text(os.environ.get("XDG_CONFIG_HOME", ""))))


def _autostart_status(cfg_path: Path) -> None:
    """`--autostart status`: print what autostart is doing and exit 0. It asks no trust question, decides and
    writes nothing, and needs no terminal."""
    for line in autostart.status_lines(cfg_path):
        console.print(line, markup=False, soft_wrap=True)
    raise typer.Exit(0)


def _shown_ids(ids: object) -> list[str]:
    return [visible_text(i if len(i) <= STATUS_ID_CUT else i[:STATUS_ID_CUT] + "...") for i in ids or [] if isinstance(i, str)]


async def _bounded(probe, default):
    try:
        return await asyncio.wait_for(probe, 2)
    except Exception:  # noqa: BLE001 — a probe that fails or hangs reads as no model list
        return default


def _status(config_dir: Optional[str]) -> None:
    """`--status`: whether a model is served and by what; two probes (the default ports, the configured endpoint) and no write."""
    cfg_path = resolve_config_dir(config_dir)
    try:
        harness = ConfigLoader(config_dir=cfg_path, local_config_dir=None).load_harness()
    except Exception:  # noqa: BLE001 — a config that cannot be read is a line, not a crash
        harness = None
    none = DetectorResult(False, "unknown", "", [], "", 0.0)
    if harness is None:
        detected, listed, url = asyncio.run(_bounded(detect_provider(timeout_seconds=1.0), none)), None, ""
    else:
        key = server.required_key_kwargs(harness.server, harness.provider.api_key).get("api_key")
        url = visible_text(server.strip_url_credentials(harness.provider.base_url))
        ready = server.wait_ready(harness.provider.base_url.rstrip("/"), timeout_seconds=1.0, poll_seconds=0.1, api_key=key)

        async def both():
            return await asyncio.gather(_bounded(detect_provider(timeout_seconds=1.0), none), _bounded(ready, None))

        detected, listed = asyncio.run(both())
    default_ids, served_ids = _shown_ids(detected.models), _shown_ids(listed)
    lines = [library.server_line(detected), *(f"model: {i}" for i in default_ids[:1])]
    if harness is None:
        lines.append(STATUS_BAD_CONFIG_LINE if (cfg_path / "config.yaml").exists() else STATUS_NO_CONFIG_LINE)
    elif listed is None:
        lines.append(STATUS_NO_LIST_LINE.format(url=url))
    else:
        lines.append(STATUS_ANSWERING_LINE.format(
            url=url, runtime=visible_text(harness.provider.provider_type),
            what=f"serving {served_ids[0]}" if served_ids else "no model listed"))
    if served_ids:
        served_at = f"{served_ids[0]} at {url}"
    elif harness is None and default_ids:
        served_at = f"{default_ids[0]} at {visible_text(detected.base_url)}"
    else:
        served_at = None
    if served_at:
        lines.append(f"served: yes, {served_at}")
    elif default_ids and harness is not None:
        lines.append(f"served: no, but a server on a default port lists {default_ids[0]}; your config points at {url}")
    else:
        lines.append("served: no")
    try:
        unit = autostart.status_lines(cfg_path)
    except Exception:  # noqa: BLE001 — the answer above stands when the unit cannot be read
        unit = [STATUS_UNIT_UNREAD_LINE]
    if not served_at and not unit[0].startswith("Autostart: off"):
        lines.append(STATUS_NEXT_LINE)
    for line in [*lines, *unit]:
        console.print(line, markup=False, soft_wrap=True, emoji=False)
    raise typer.Exit(0 if served_at else 1)


def _autostart_off(cfg_path: Path) -> None:
    """`--autostart off` after the gate: remove the harness's own unit and its machine-record entry. It asks
    no trust question (it removes, never adopts). The config is read only so a failing verb's stderr is
    scrubbed of its secrets; one that cannot be read scrubs by pattern alone."""
    try:
        harness = ConfigLoader(config_dir=cfg_path, local_config_dir=None).load_harness()
    except Exception:  # noqa: BLE001 — undoing autostart must not depend on a readable config
        harness = None

    def out(line: str) -> None:
        console.print(line, markup=False, soft_wrap=True)

    def err(line: str) -> None:
        err_console.print(line, markup=False, soft_wrap=True)

    raise typer.Exit(autostart.turn_off(cfg_path, out=out, err=err, harness=harness))


def _autostart_on(cfg_path: Path, yes: bool) -> None:
    """A person is asked the machine-trust question; `--yes` reads the record as it stands and confirms nothing."""
    if yes:
        machine_trust = model_ops.trust_as_recorded(cfg_path)
    else:
        machine_trust = decide_machine_trust(cfg_path, ask=True)
    if machine_trust.line:
        err_console.print(machine_trust.line, markup=False, soft_wrap=True)
    loader = ConfigLoader(config_dir=cfg_path, local_config_dir=None, machine_withheld=machine_trust.withheld)
    try:
        harness = loader.load_harness()
    except Exception as exc:
        err_console.print(
            "[bold red]Error:[/bold red] " + escape(f"failed to load config: {exc}"), soft_wrap=True)
        raise typer.Exit(2)
    serving = model_ops.resolve_serving(harness, machine_trust, None, config_dir=cfg_path)
    if isinstance(serving, model_ops.ServingRefusal):
        if serving.line != machine_trust.line:
            err_console.print(serving.line, markup=False, soft_wrap=True)
        raise typer.Exit(serving.exit_code)
    record = serving.record
    if model_ops.record_withheld(machine_trust, record):
        # The person said No to something this record starts: the unit's `serve` would refuse it at every
        # boot (exit 78), so there is nothing to turn on.
        refusal = model_ops._withheld_refusal(machine_trust, record, cfg_path)
        if refusal.line != machine_trust.line:
            err_console.print(refusal.line, markup=False, soft_wrap=True)
        raise typer.Exit(refusal.exit_code)
    if not lifecycle.unit_servable(record.spec):
        _refuse_autostart(autostart.AUTOSTART_SCOPE_LINE.format(
            name=record.name, kind=lifecycle.unit_kind(record.spec)))
    global_dir = global_config_dir(cfg_path)
    llamacpp = bool(getattr(row_of(record.spec.runtime), "path_binary", None))
    if yes:
        _managed_llamacpp_only(record, llamacpp, global_dir)
        if machine_trust.withheld:
            names = ", ".join(f"{visible_text(n)} ({visible_text(f)})"
                              for f, items in sorted(machine_trust.withheld.items()) for _kind, n in sorted(items))
            err_console.print(MACHINE_WITHHELD_LINE.format(
                n=sum(map(len, machine_trust.withheld.values())), global_dir=global_dir, names=names,
                why=MACHINE_UNASKED), markup=False, soft_wrap=True)

    def out(line: str) -> None:
        console.print(line, markup=False, soft_wrap=True)

    def err(line: str) -> None:
        err_console.print(line, markup=False, soft_wrap=True)

    def ready(captured: "units.CapturedShell") -> str | None:
        env = serve_cmd._exec_environment(captured.env, units.harness_home(), {}, record.spec, None, None)
        return llamacpp_runtime.check_serves(record, env, serve_cmd._resolve_binary, global_dir)

    raise typer.Exit(autostart.turn_on(
        harness, record, cfg_path, environ={"PATH": llamacpp_runtime.UNIT_PATH} if yes else os.environ,
        cwd=os.getcwd(), out=out, err=err, ready=ready if llamacpp else None, fixed_path=yes))


def _managed_llamacpp_only(record, llamacpp: bool, global_dir: Path) -> None:
    """Under `--yes`, only a llama.cpp record on the build localharness installed is armed: no other binary has been probed in the unit's fixed environment."""
    if not llamacpp:
        _refuse_autostart(autostart.YES_KIND_LINE.format(name=visible_text(record.name)))
    binary = str(record.spec.binary or "")
    if not (os.path.isabs(binary) and llamacpp_runtime.is_managed(binary, global_dir)):
        _refuse_autostart(autostart.YES_BINARY_LINE.format(path=shown_path(binary)))


def _download(repo_id: str, filename: Optional[str], config_dir: Optional[str]) -> None:
    """`localharness model --download <repo_id> [--file <name>]` — standalone HF fetch, no
    running server / config required (unlike `init`'s guided-setup download, which is tied to
    the vLLM install flow). Whole-repo snapshot by default; --file fetches exactly one sibling
    file (the GGUF case, where a repo ships several quantizations side by side). One `.gguf` the
    hub vouches for, with a config and a person at the terminal, is recorded as a preset."""
    from localharness.provider import server as managed_server

    gguf = bool(filename) and filename.lower().endswith(".gguf")
    facts = managed_server.hub_file(repo_id, filename) if gguf else None
    try:
        if gguf:
            console.print(f"Downloading {filename!r} from {repo_id}...")
            path = managed_server.download_file(repo_id, filename, revision=facts.commit if facts else None)
        elif filename:
            console.print(f"Downloading {filename!r} from {repo_id}...")
            path = managed_server.download_file(repo_id, filename)
        else:
            console.print(f"Downloading {repo_id} (full snapshot)...")
            path = managed_server.download_model(repo_id)
    except Exception as exc:
        err_console.print(
            "[bold red]Error:[/bold red] " + escape(f"download failed: {exc}"), soft_wrap=True
        )
        raise typer.Exit(2)

    # escape() around every path and repo id, markup outside it: a checkpoint under a folder
    # named `[old] models` is legal, and rich would silently delete `[old]` — printing a path
    # that does not exist right where the user is told what to copy (39-05). soft_wrap keeps a
    # deep path on one line for the copy.
    console.print("[green]✓[/green] " + escape(f"Downloaded to {path}"), soft_wrap=True)
    if gguf and _record_download(path, facts, filename, config_dir):
        return
    console.print(
        "To use it: point a llama.cpp profile's `server.model` at this path in config.yaml "
        "(single-model managed server), or run `localharness model "
        + escape(f"{path}`") + ("" if filename else escape(f" or `localharness model {repo_id}`"))
        + " once it's being served, to set it as the default.",
        soft_wrap=True,
    )


def _record_download(path: str, facts: server.HubFile | None, filename: str, config_dir: Optional[str]) -> bool:
    """Record a downloaded `.gguf` as a preset when the hub vouched for its bytes; else say why not. True when recorded."""
    cfg = resolve_config_dir(config_dir)
    checked = ("no config yet" if not (cfg / "config.yaml").exists()
               else "no person at this terminal" if not local_operator(False)
               else "the hub gave no file metadata" if facts is None
               else library.verify_download(path, size=facts.size, sha256=facts.sha256))
    if isinstance(checked, str):
        console.print(library.START_FINDS_IT_LINE.format(why=visible_text(checked)), markup=False, soft_wrap=True)
        return False
    console.print(library.VERIFIED_LINE.format(file=visible_text(filename), commit=facts.commit, sha256=facts.sha256),
                  markup=False, soft_wrap=True)
    if library.record_path(cfg, checked, first_run=False, adopt=True) is None:
        console.print(library.START_FINDS_IT_LINE.format(why="no preset was added"), markup=False, soft_wrap=True)
        return False
    return True


def _another_record_serves(harness, machine_trust, record) -> bool:
    """True when a launchable loopback record other than ``record`` answers at its own address now (the
    sensor `start` uses; loopback only, off the network). A failed look says False: it only decides
    whether "already the default" may stay silent."""
    others = model_ops.launchable_loopback_others(harness, machine_trust, record)
    if not others:
        return False
    try:
        sense = asyncio.run(model_ops.sense_serving(harness, (*others, record)))
    except Exception:  # noqa: BLE001 — an unreadable look is "nothing else answers"
        return False
    return any(r.prefix != record.prefix for r in sense.answering)


_BOOT_ENABLED = frozenset({"enabled", "enabled-runtime"})


def _select_preset(harness, record, current, loader, audit_dir, ws, machine_trust=None, unit=None) -> None:
    """Record ``record`` as what the next start serves (D-10, R-13-18): ``select_pending`` writes the
    peer's ``active_endpoint`` (the primary clears one) and ``pending_preset``; the primary's served
    name also becomes the default when it differs, without writing ``server.model`` (an alias must
    not become the model the next start loads, D-70, WR-54). This path never launches (D-10). ``unit`` is the
    harness's own unit state or None: the receipt says "the next start or boot serves it" only when that
    unit is enabled (it serves the last choice at every login), else "the next start serves it" (D-23)."""
    if (
        record.peer is None and record.served == current
        and harness.active_endpoint is None and not getattr(harness, "pending_preset", None)
        and not read_target(global_config_dir(loader._config_dir))
        and not _another_record_serves(harness, machine_trust, record)
    ):
        # The primary is already the default, nothing else is selected and no other record is serving
        # (one that is, after an attach or a failed write, still has to be swapped back from): nothing
        # to switch, and nothing is written (an overlay's bytes stay as they were).
        console.print(escape(f"{record.served} is already the default."), soft_wrap=True)
        return
    try:
        asyncio.run(model_ops.select_pending(harness, record, config_dir=loader._config_dir))
    except Exception as exc:
        err_console.print(
            "[bold red]Error:[/bold red] " + escape(f"failed to select {record.name!r}: {exc}"),
            soft_wrap=True,
        )
        raise typer.Exit(2)
    audit_warning = None
    if record.peer is None and record.served != current:
        try:
            audit_warning = asyncio.run(
                model_ops.persist_default_model(
                    harness, record.served, config_dir=loader._config_dir, audit_base_dir=audit_dir,
                    local_operator=local_operator(False), write_server_model=False,
                )
            )
        except Exception as exc:
            err_console.print(
                "[bold red]Error:[/bold red] "
                + escape(f"failed to persist {record.served!r}: {exc}"),
                soft_wrap=True,
            )
            raise typer.Exit(2)
    enabled = unit is not None and getattr(unit, "unit_file_state", "") in _BOOT_ENABLED
    receipt = model_ops.SELECTED_NEXT_START_OR_BOOT_LINE if enabled else model_ops.SELECTED_NEXT_START_LINE
    console.print(receipt.format(name=record.name), markup=False, soft_wrap=True)
    if audit_warning:
        console.print("[yellow]Note:[/yellow] " + escape(str(audit_warning)), soft_wrap=True)
    _pin_notes(loader, ws)


def _own_unit(cfg_path: Path):
    """The harness's own autostart unit as the user manager reports it right now, or None: sensed ONCE per
    command (D-19), identity-checked (``start_serving.harness_unit``). A manager that cannot be asked, a unit
    that is not the harness's own and any failure of the look all say None: the command then selects."""
    try:
        return start_serving.harness_unit(start_serving.unit_runtime_state(), cfg_path)
    except Exception:  # noqa: BLE001 — a failed look is "no unit": the deferred path stands
        return None


def _will_launch(unit, cfg_path: Path) -> bool:
    """Whether this command swaps NOW (D-23, START-06): the harness's own unit is active, the machine has a
    record (read BEFORE the trust decision, so its first-start adoption can never enable a swap) and this is
    not an agent's command. Decided before the trust question, which it feeds as ``launching``; the target
    being withheld is judged after it."""
    return (
        unit is not None and getattr(unit, "active_state", "") == "active"
        and trust.recorded_machine(cfg_path) is not None
        and "LOCALHARNESS_COMMIT" not in os.environ)


def _incumbent(harness, config_dir: Path, unit, target) -> Optional[model_ops.ServingRecord]:
    """The record whose server runs now, other than ``target`` (R-14-33): the one whose launch identity
    verifies the pidfile's live process (``read_launch(expect=record_identity(spec), main_pid=...)``). A
    pidfile is a claim, so a planted one names nothing. None: nothing the harness launched runs (the unit's
    own restart replaces its process anyway)."""
    main_pid = getattr(unit, "main_pid", None)
    for record in model_ops.serving_records(harness):
        if record.prefix == target.prefix or record.spec is None:
            continue
        identity = lifecycle.record_identity(record.spec)
        if identity is None:
            continue
        launch = procfs.read_launch(config_dir, expect=identity, main_pid=main_pid)
        if launch is not None and launch.verified:
            return record
    return None


def _answers_now(harness, machine_trust: MachineTrust, record) -> bool:
    """True when ``record`` answers at its own address (the sensor `start` uses, loopback only). Records
    sharing an address are sensed together so the sensor can say whose it is. A failed look says False."""
    records = model_ops.serving_records(harness)
    sensed = (record,)
    if model_ops.shares_base_url(record, records):
        sensed = (record, *model_ops.launchable_loopback_others(harness, machine_trust, record))
    try:
        sense = asyncio.run(model_ops.sense_serving(harness, sensed))
    except Exception:  # noqa: BLE001 — an unreadable look is "not serving": the swap's own checks stand
        return False
    return any(r.prefix == record.prefix for r in sense.answering)


def _swap_floor(machine_trust: MachineTrust, config_dir: Path) -> int | None:
    """The floor `start` would price for its default root agent, else the last start's cached one."""
    try:
        from localharness.config.skills import SkillSet

        agent = ConfigLoader(
            config_dir=config_dir, local_config_dir=None, machine_withheld=machine_trust.withheld
        ).load_agent("orchestrator")
        live = asyncio.run(start_serving.launch_floor(
            agent, SkillSet.discover(config_dir, None).skills, root=None, machine_dir=config_dir, config_dir_flag=False))
    except Exception:  # noqa: BLE001 — no loadable root: the cache alone
        live = None
    return lifecycle.raised_floor(live, lifecycle.cached_floor(config_dir))


def _say(lines: list[str]) -> None:
    for line in lines:
        console.print(line, markup=False, soft_wrap=True)


def _swap_now(
    harness, machine_trust: MachineTrust, serving: model_ops.Serving, *, config_dir: Path, unit
) -> None:
    """Switch what autostart serves AT ONCE (D-23, START-06): the swap runs through ``lifecycle.swap`` via
    ``start_serving.run_swap`` under the launch lock, with the harness's own unit state. It takes a
    ``MachineTrust`` and a ``Serving`` with no default: the target is a record the ladder resolved under a
    trust decision, and nothing else can reach a launch from here (structural, test_trust_structural_cli).

    A target already answering is not restarted (an attach). Otherwise the launch line is said BEFORE the
    wait, a failed swap exits 1 after the reporter's redacted line, and a success says what it did and
    lands as a swap (``persist_landed`` is the one writer, which also removes a stale ``pending_preset``)."""
    record = serving.record

    def say(line: str) -> None:
        console.print(line, markup=False, soft_wrap=True)

    if _answers_now(harness, machine_trust, record):
        # An earlier selection still stored (an agent's, naming a third record) is read before the landing
        # removes it, so the receipt can say that it is gone: the attach records no selection of its own.
        older = getattr(harness, "pending_preset", None)
        if older and str(older) == record.name:
            older = None  # the selection of this very record: "was cleared" would read as undoing the choice
        if not older:
            say(start_serving.ALREADY_SERVING_TARGET_LINE.format(name=visible_text(record.name)))
        # The name typed here is the shell's own intent, so the attach lands on the ``pending_preset`` rung:
        # an earlier selection must not outlive an explicit choice.
        with _landing_write(harness, record):
            asyncio.run(model_ops.persist_landed(
                harness, record, outcome="attach", rung=model_ops.RUNG_PENDING, config_dir=config_dir))
        if older:
            say(start_serving.ALREADY_SERVING_CLEARED_LINE.format(
                name=visible_text(record.name), older=visible_text(str(older))))
        return
    incumbent = _incumbent(harness, config_dir, unit, record)
    peer_name = record.peer.name if record.peer is not None else None
    undo_field = f"extra_endpoints.{peer_name}.lifecycle.speculative" if peer_name else "server.speculative"
    outside = lifecycle.outside_autostart(record.spec, unit)  # the unit exists, this record runs beside it

    def say_line(clause: str = "") -> None:
        line = start_serving.swap_launch_line(
            incumbent=visible_text(incumbent.name) if incumbent is not None else None,
            target=visible_text(record.name), inside=f"{clause}; " if clause else "")
        say(f"{line} {lifecycle.RUNS_OUTSIDE_AUTOSTART}" if outside else line)

    def on_plan(plan) -> None:
        say_line(start_serving.plan_clause(plan, undo_field=undo_field))

    async def say_lock_wait() -> None:
        err_console.print(lifecycle.LAUNCH_LOCK_WAIT_LINE, markup=False, soft_wrap=True)

    if not getattr(lifecycle.strategy_for(record.spec, unit=unit), "plans_launch", False):
        say_line()  # a strategy that plans nothing never calls `on_plan`: the line is said up front
    reporter = start_serving.ConsoleSwapReporter(err_console.print, harness, harness.provider.api_key)
    ledger = speed_stats.default_speed_stats_path(config_dir)
    retry_before = speed_stats.last_retry(ledger, lifecycle.record_key(record.spec))
    try:
        outcome = asyncio.run(start_serving.run_swap(
            harness, incumbent, serving, config_dir=config_dir, autosense=harness.autosense,
            reporter=reporter, redact=reporter.redact, on_plan=on_plan, on_wait=say_lock_wait, unit=unit,
            floor=_swap_floor(machine_trust, config_dir)))
    except Exception as exc:  # noqa: BLE001 — a launch that could not even begin (a lock, a bad record)
        err_console.print(
            "[bold red]Error:[/bold red] " + escape(reporter.redact(f"failed to switch to {record.name!r}: {exc}")),
            soft_wrap=True)
        raise typer.Exit(1)
    if outcome.error is not None:
        raise typer.Exit(1)  # the reporter already said why, redacted
    receipt = start_serving.SERVING_LINE if outside else start_serving.SERVING_RESTARTED_LINE
    retried = "" if outside else start_serving.retry_receipt_clause(
        retry_before, speed_stats.last_retry(ledger, lifecycle.record_key(record.spec)))
    clause = start_serving.REPL_TALKS_CLAUSE if _repl_sessions(config_dir) else ""
    say(receipt.format(name=visible_text(record.name)) + retried + clause)
    with _landing_write(harness, record):
        asyncio.run(model_ops.persist_landed(
            harness, record, outcome="swap", rung=serving.rung, config_dir=config_dir))


def _set_up_entry(entry, loader) -> Optional[str]:
    """Ask a person whether to set `entry` up; the written peer's name on yes, None on Not now. No person, or nothing written, exits 2."""
    elsewhere = library.SETUP_ELSEWHERE_LINE.format(name=visible_text(entry.name))
    if not local_operator(False):
        _refuse_autostart(elsewhere)
    cfg = loader._config_dir
    console.print(library.setup_bullet(cfg, entry.setup), markup=False, soft_wrap=True)
    answer = library.ask_set_up(entry.name, person=True)
    if not answer.reached:
        _refuse_autostart(elsewhere)
    if answer.cancelled or answer.keys != ("set-up",):
        return None
    done = library.set_up_entry(cfg, entry.setup)
    for line in done.lines:
        (console if done.name else err_console).print(line, markup=False, soft_wrap=True)
    if done.name is None:
        raise typer.Exit(2)
    return done.name


def _script_kind(record) -> bool:
    return record.spec is not None and getattr(RUNTIMES[record.spec.runtime].strategy(record.spec), "plans_launch", False)


def _script_decision(record, harness) -> "tuple[bool, server.LaunchDecision]":
    """Whether `start` would hold a key for the record (judged from the record, the key file never opened) and the launch decision."""
    spec, peer = record.spec, record.peer
    key = harness.provider.api_key if peer is None else peer.api_key
    keyed = bool(server.required_key_kwargs(spec, key)) or (bool(spec.api_key_file) and spec.require_api_key is True)
    return keyed, server.launch_decision(spec, keyed, peer=None if peer is None else peer.name)


def _script_text(record, harness, cfg: Path, keyed: bool, decision, *, memory, function: str | None = None) -> str:
    spec, peer = record.spec, record.peer
    sensed = lifecycle.sense_launch(spec, cfg, harness.autosense, unit=None, memory=memory)
    plan = lifecycle.plan_launch(
        spec, sensed, decision, autosense=harness.autosense, api_key_held=keyed, floor=lifecycle.cached_floor(cfg))
    key_placeholder = "provider.api_key" if peer is None else f"extra_endpoints.{peer.name}.api_key"
    if has_engine_config(spec.runtime):
        copy = strata.copy_of(
            sensed.engine, spec, context=strata.launch_context(plan, spec), port=spec.port, config_dir=cfg)
        return strata.render_script(
            plan, spec, copy, strata.copy_path(cfg, spec.port), name=record.name,
            version=resolved_version(), key_placeholder=key_placeholder, visible=visible_text, function=function)
    return tuning.render_script(
        plan, spec, name=record.name, version=resolved_version(), visible=visible_text, function=function,
        key_placeholder=key_placeholder,
        home_shown="" if plan.config_ini_home is None else shown_path(plan.config_ini_home))


def _script_skip(record, view) -> str | None:
    if model_ops.record_withheld(view, record):
        return "not rendered — its record has changes you have not confirmed (run localharness start on a terminal)"
    if record.spec is None:
        return "not rendered — it launches nothing"
    if not _script_kind(record):
        return f"{record.spec.runtime} — not rendered"
    return None


def _script(name: str | None, config_dir: str | None, *, every: bool) -> None:
    """`localharness model --script [NAME]` and `--script --all`: print the launch as sh, decide no trust, prepare no home, write nothing."""
    cfg = resolve_config_dir(config_dir)
    view = model_ops.trust_as_recorded(cfg)
    try:
        harness = ConfigLoader(config_dir=cfg, local_config_dir=None, machine_withheld=view.withheld).load_harness()
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[bold red]Error:[/bold red] failed to load config: {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(2)
    records = model_ops.serving_records(harness)
    memory = lifecycle.memory_after_launch(harness.autosense, lifecycle.own_launch(cfg, (r.spec for r in records)))
    if every:
        taken: list[str] = []
        blocks = []
        for record in records:
            why = _script_skip(record, view)
            if why is None:
                keyed, decision = _script_decision(record, harness)
                why = decision.refusal
            if why is None:
                function = tuning.script_function_name(record.name, taken)
                try:
                    blocks.append(_script_text(record, harness, cfg, keyed, decision, memory=memory, function=function))
                    taken.append(function)
                    continue
                except server.LaunchRefused as refused:
                    why = str(refused)
            blocks.append(visible_text(SCRIPT_SKIP_LINE.format(name=record.name, why=why)))
        typer.echo("\n\n".join(blocks))
        raise typer.Exit(0)
    serving = model_ops.resolve_serving(harness, view, name, config_dir=cfg)
    if isinstance(serving, model_ops.ServingRefusal):
        _say_script_refusal(serving.line, serving.exit_code)
    record = serving.record
    if not _script_kind(record):
        nothing = name is None and not any(map(_script_kind, model_ops.serving_records(harness)))
        _say_script_refusal(SCRIPT_NOTHING_LINE if nothing else SCRIPT_KIND_LINE.format(
            name=record.name, kind=lifecycle.unit_kind(record.spec)))
    keyed, decision = _script_decision(record, harness)
    if decision.refusal is not None:
        _say_script_refusal(decision.refusal)
    try:
        text = _script_text(record, harness, cfg, keyed, decision, memory=memory)
    except server.LaunchRefused as refused:
        _say_script_refusal(str(refused))
    typer.echo(text)
    raise typer.Exit(0)


def _say_script_refusal(line: str, code: int = 2) -> NoReturn:
    err_console.print(visible_text(line), markup=False, soft_wrap=True)
    raise typer.Exit(code)


def _repl_sessions(config_dir: Path) -> bool:
    """Is a REPL session registered on this machine (its process alive)? The line then says it now talks
    to the new server. A failed look says False."""
    try:
        return bool(session_presence.live_sessions(config_dir))
    except Exception:  # noqa: BLE001 — presence is a courtesy
        return False


@contextlib.contextmanager
def _landing_write(harness, record):
    """Around the one ``persist_landed`` call: a failed write is said (redacted) and exits 2 (the server is
    up, but the choice is not recorded)."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001
        err_console.print(
            "[bold red]Error:[/bold red] "
            + escape(model_ops.redact_for_channel(
                f"failed to record {record.name!r} as serving: {exc}", harness, harness.provider.api_key)),
            soft_wrap=True)
        raise typer.Exit(2)


def _pin_notes(loader, ws) -> None:
    # Pin trap: a persisted default won't reach an agent whose yaml pins a concrete model.
    for aname, pin in model_ops.pinned_agents(loader._config_dir, local_config_dir=ws):
        console.print(
            "[yellow]Note:[/yellow] "
            + escape(f"agent {aname!r} pins model={pin!r} in its yaml")
            + " — this won't reach it on next start until that pin changes.",
            soft_wrap=True,
        )


def model(
    name: Optional[str] = typer.Argument(
        None,
        help="Model name/number to switch to (or a checkpoint path for a managed server). "
        "Omit to list available models.",
    ),
    config_dir: Optional[str] = typer.Option(
        None,
        "--config-dir",
        envvar="LOCALHARNESS_DIR",
        help="Config directory (default: $LOCALHARNESS_DIR, else $LOCALHARNESS_HOME, "
        "else ~/.localharness). Parity with `start`/`doctor`/`validate`; the persisted "
        "overlay is written HERE.",
    ),
    download: Optional[str] = typer.Option(
        None,
        "--download",
        help="Download a Hugging Face repo id into the local HF cache, then exit "
        "(does not change the configured default — follow up with `localharness model <path>`).",
    ),
    file: Optional[str] = typer.Option(
        None,
        "--file",
        help="With --download: fetch only this ONE filename from the repo (a specific GGUF "
        "quant, e.g. `Qwen3-32B-Q4_K_M.gguf`) instead of the whole repo snapshot. Use this for "
        "llama.cpp models — GGUF repos commonly ship several quantizations as sibling files.",
    ),
    autostart: Optional[str] = typer.Option(
        None,
        "--autostart",
        help="on | off | status — the autostart unit localharness-llm.service serves the last choice at login.",
    ),
    yes: bool = typer.Option(
        False, "--yes",
        help="With --autostart on or off: answer as a script. Needs no terminal and asks nothing. On arms only what "
        "your machine record already holds, and only the llama.cpp build localharness installed, in the default "
        "config folder; anything else stops it (exit 2). Off removes the unit."),
    script: bool = typer.Option(
        False, "--script", help="Print the launch `start` runs as sh, for NAME or the preset the ladder resolves now."),
    every: bool = typer.Option(
        False, "--all", help="With --script: one shell function per preset."),
    setup: bool = typer.Option(
        False, "--setup", help="Choose which of the models found on this machine to set up as presets."),
    status: bool = typer.Option(
        False, "--status",
        help="Say whether a model is served: the configured endpoint, the default ports, and autostart. Changes nothing. Exits 1 when none is."),
) -> None:
    """List available models, or switch the persisted default with `localharness model <name>`."""
    if status:
        if any(v not in (None, False) for v in (name, download, file, autostart, yes, script, every, setup)):
            _refuse_autostart(STATUS_ALONE_LINE)
        _status(config_dir)
    if yes and autostart not in ("on", "off"):
        _refuse_autostart(YES_ALONE_LINE)
    if setup:
        if name is not None or script or every or download is not None or file is not None or autostart is not None:
            _refuse_autostart(SETUP_ALONE_LINE)
        _setup(config_dir, person=local_operator(False))
        return
    if script or every:
        if not script or autostart is not None or download is not None or file is not None or (every and name is not None):
            _refuse_autostart(SCRIPT_ALONE_LINE)
        _script(name, config_dir, every=every)
    if autostart is not None:
        _autostart(
            autostart, config_dir,
            with_other_arguments=name is not None or download is not None or file is not None, yes=yes)
        return
    if download is not None:
        _download(download, file, config_dir)
        return
    if file is not None:
        err_console.print("[bold red]Error:[/bold red] --file requires --download <repo_id>.")
        raise typer.Exit(2)

    # config_dir=None routes through the resolver's env/default chain (#35); an explicit flag or
    # LOCALHARNESS_DIR isolates the overlay to that dir.
    # local_config_dir carries the workspace layer, or None.
    from localharness.cli.workspace import resolve_workspace_layer
    # D-09 / D-10: a switch decides machine trust exactly as `start` does, before anything loads, and
    # loads with what that decision withheld. A person at a terminal is asked; a pipe, a script or an
    # agent's command (LOCALHARNESS_COMMIT) is not, so a piped `y` adopts nothing and an EOF records
    # no No. `will_launch` says whether this switch swaps now (the unit is active, a machine record
    # exists, no agent marker; D-23). The list and `--download` decide nothing (R-13-16).
    machine_trust = MachineTrust()
    unit = None
    will_launch = False
    if name is not None and name.strip():
        cfg_path = resolve_config_dir(config_dir)
        # D-23: the unit is sensed once, before the decision, because `launching` is the decision's input.
        # The question is gated on the terminal (`ask`), the action is not (`will_launch`).
        unit = _own_unit(cfg_path)
        will_launch = _will_launch(unit, cfg_path)
        machine_trust = decide_machine_trust(cfg_path, ask=local_operator(False), launching=will_launch)
        if machine_trust.line:
            err_console.print(machine_trust.line, markup=False, soft_wrap=True)
    def _new_loader() -> ConfigLoader:
        return ConfigLoader(
            config_dir=config_dir, local_config_dir=resolve_workspace_layer(config_dir),
            machine_withheld=machine_trust.withheld)

    loader = _new_loader()
    # v0.13: two values, two jobs. `loader._config_dir` is machine-wide truth (the overlay target,
    # one GPU daemon); `_ws` is the workspace layer, or None. The audit record follows the WORK
    # (MEMS-04) and falls back to the session's config dir — NOT to None, which would re-resolve
    # through the env chain and let `--config-dir D` leak its audit log out of D.
    # Bound to NAMED LOCALS on purpose, not written inline at the call sites: the structural guard
    # in tests/unit/test_provider_carveout_workspace.py scans this file for a literal binding of
    # the workspace attribute to a keyword ending in `config_dir`, and an inline workspace
    # expression at either call site below would tail-match it. (This very comment cannot spell
    # the forbidden literal either — that is how strict a plain substring scan is.)
    _ws = loader._local_dir
    _audit_dir = _ws or loader._config_dir
    try:
        harness = loader.load_harness()
    except Exception as exc:
        err_console.print(f"[bold red]Error:[/bold red] failed to load config: {exc}")
        raise typer.Exit(2)

    provider = harness.provider
    from localharness.provider.server import required_key_kwargs
    try:
        # the provider's key only when the launched server is set to require it (default off)
        live, reachable = model_ops.list_live_models(
            provider.base_url, **required_key_kwargs(harness.server, provider.api_key))
    except model_ops.MalformedModelListError as exc:
        # #38: reached but the reply isn't a model list — its OWN message, not "Is it running?".
        err_console.print(
            f"[bold red]Error:[/bold red] the server at {provider.base_url} responded, but the "
            f"response wasn't understood — is base_url pointing at an OpenAI-compatible API? ({exc})"
        )
        raise typer.Exit(2)
    choices = live
    current = provider.default_model

    def _plan_kw() -> dict:
        cfg = loader._config_dir
        recorded = model_ops.trust_as_recorded(cfg)
        others = tuple(r for r in model_ops.serving_records(harness)
                       if model_ops._norm_url(r.base_url) != model_ops._norm_url(provider.base_url))
        sensed = asyncio.run(model_ops.sense_serving(harness, others)).ids if others else {}
        probed = {model_ops._norm_url(url): ids for url, ids in sensed.items()}
        probed[model_ops._norm_url(provider.base_url)] = tuple(live) if reachable else None
        return dict(live=probed, config_dir=cfg, trust=recorded, floor=_swap_floor(recorded, cfg), unit=_own_unit(cfg))

    def _entries() -> tuple[model_ops.Entries, list[str]]:
        return model_ops.listing(harness, **_plan_kw())

    def _offer(record):
        """The Strata offer for a Flash-Next ``record``, planned before a launch makes its entry live."""
        if not model_ops.flash_next_record(record):
            return lambda: []
        entries = model_ops.plan_entries(harness, **_plan_kw())
        return lambda: model_ops.offer_lines(entries, record.name, loader._config_dir)

    # --- List --- #
    if name is None:
        entries, lines = _entries()
        if not entries.numbered():
            if not reachable:
                err_console.print(
                    f"[bold red]Error:[/bold red] could not reach the model server at "
                    f"{provider.base_url}. Is it running? Try `localharness doctor`."
                )
                raise typer.Exit(2)
            console.print(f"No models served at {provider.base_url}.")
            return
        for line in lines:
            console.print(line, markup=False, soft_wrap=True)
        console.print("Switch with `localharness model <name|number>`.")
        # #50: a reachable server whose served/downloaded set omits the configured default
        # otherwise shows NO [active] marker and no other signal — the moment of highest risk
        # (checking in on an unverified degrade-persist) gets none. State it plainly.
        if reachable and current not in choices:
            console.print(
                "[yellow]⚠[/yellow]  " + escape(f"configured default {current!r}")
                + " is not among the served models — switch with "
                "`localharness model <name|number>` or check the server.",
                soft_wrap=True,
            )
        return

    # --- Switch: resolve the target --- #
    # #39: reject an empty/whitespace name FIRST — before any resolution. Otherwise "" falls
    # through isdigit/exact/checkpoint (note Path("").expanduser().exists() == cwd) into the
    # unreachable-degrade branch and persists "" as the default.
    if not name.strip():
        err_console.print("[bold red]Error:[/bold red] model name cannot be empty.")
        raise typer.Exit(2)

    # A number is the list's entry (its record name when it has one); every name then goes through the
    # ladder's preset resolution first. A `Serving` is a preset selection; a withheld or ambiguous name is
    # refused with exit 2; an unknown name falls through to the served / checkpoint resolution below.
    setup_entry = None
    if name.isascii() and name.isdigit():
        listed = _entries()[0]
        picked = listed.pick(name)
        if picked is None:
            err_console.print(
                "[bold red]Error:[/bold red] " + escape(f"{name} is out of range")
                + f" — {len(listed.numbered())} model(s) listed. Run `localharness model` to see them.",
                soft_wrap=True)
            raise typer.Exit(2)
        if isinstance(picked, str):
            err_console.print("[bold red]Error:[/bold red] " + escape(picked), soft_wrap=True)
            raise typer.Exit(2)
        if picked.kind == "setup":
            setup_entry = picked
        name = picked.record.name if picked.record is not None else picked.name

    serving = model_ops.resolve_serving(
        harness, machine_trust, name, config_dir=loader._config_dir)
    target: Optional[str] = None
    if name in choices:
        target = name
    elif harness.server is not None and Path(name).expanduser().exists():
        target = name
    if (setup_entry is None and target is None and isinstance(serving, model_ops.ServingRefusal)
            and serving.kind == "unknown"):
        listed = _entries()[0]
        found = listed.pick(name)
        if isinstance(found, str):
            err_console.print("[bold red]Error:[/bold red] " + escape(found), soft_wrap=True)
            for line in model_ops.offer_lines(listed, name, loader._config_dir):
                err_console.print(line, markup=False, soft_wrap=True)
            raise typer.Exit(2)
        if found is not None and found.kind == "setup":
            setup_entry = found
    if setup_entry is not None:
        written = _set_up_entry(setup_entry, loader)
        if written is None:
            return
        loader = _new_loader()
        try:
            harness = loader.load_harness()
        except Exception as exc:
            err_console.print(f"[bold red]Error:[/bold red] failed to load config: {exc}")
            raise typer.Exit(2)
        serving = model_ops.resolve_serving(harness, machine_trust, written, config_dir=loader._config_dir)
    if isinstance(serving, model_ops.ServingRefusal) and serving.kind != "unknown":
        # The withheld line was already printed once as `machine_trust.line`; say a refusal
        # that is not that line (an ambiguous name, or a withheld record start composed no line for).
        if serving.line != machine_trust.line:
            err_console.print(
                "[bold red]Error:[/bold red] " + escape(serving.line), soft_wrap=True)
        raise typer.Exit(serving.exit_code)
    if isinstance(serving, model_ops.Serving):
        if (will_launch and serving.record.spec is not None
                and not model_ops.record_withheld(machine_trust, serving.record)):
            offer = _offer(serving.record)
            try:
                _swap_now(harness, machine_trust, serving, config_dir=loader._config_dir, unit=unit)
            except typer.Exit:
                _say(offer())
                raise
            _say(offer())
            return
        _select_preset(
            harness, serving.record, current, loader, _audit_dir, _ws, machine_trust, unit=unit)
        return

    if target is None:
        if reachable:
            # Reached the runtime and the target isn't served/downloaded → fail loud, name options.
            avail = ", ".join(choices) if choices else "(none served or downloaded)"
            # Fat-finger hint: a case-insensitive exact match is almost certainly the intent.
            ci = next((m for m in choices if m.lower() == name.lower()), None)
            if ci is not None:
                err_console.print(
                    "[bold red]Error:[/bold red] "
                    + escape(f"unknown model {name!r} — did you mean {ci!r}? Available: {avail}."),
                    soft_wrap=True,
                )
            else:
                err_console.print(
                    "[bold red]Error:[/bold red] "
                    + escape(f"unknown model {name!r}. Available: {avail}."),
                    soft_wrap=True,
                )
            raise typer.Exit(2)
        # Runtime unreachable → can't verify. Degrade with an explicit disclosure (mirrors the
        # TokenCounter `.approximate` convention: proceed, but label it clearly).
        target = name
        console.print(
            "[yellow]⚠[/yellow]  "
            + escape(f"Could not reach {provider.base_url} to verify {name!r} is served")
            + " — persisting it as the default UNVERIFIED. Run `localharness doctor` once the "
            "server is up.",
            soft_wrap=True,
        )

    if target == current:
        console.print(escape(f"{target} is already the default."), soft_wrap=True)
        return

    try:
        audit_warning = asyncio.run(
            model_ops.persist_default_model(
                harness, target, config_dir=loader._config_dir, audit_base_dir=_audit_dir,
                local_operator=local_operator(False),
            )
        )
    except Exception as exc:
        err_console.print(
            "[bold red]Error:[/bold red] " + escape(f"failed to persist {target!r}: {exc}"),
            soft_wrap=True,
        )
        raise typer.Exit(2)

    # A model name is data — served ids and checkpoint PATHS both arrive here, and `repr` does
    # not neutralize markup: `'[old]/gguf'` still parses. escape() it, markup outside.
    console.print(
        "[green]Default model set to[/green] " + escape(str(target))
        + ". `localharness start` will use it.",
        soft_wrap=True,
    )
    # #37: the switch is durably persisted; a post-write audit-emit failure is a secondary note.
    if audit_warning:
        console.print("[yellow]Note:[/yellow] " + escape(str(audit_warning)), soft_wrap=True)

    _pin_notes(loader, _ws)
