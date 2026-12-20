"""localharness doctor command — prerequisite checks."""
from __future__ import annotations

import contextlib
import functools
import io
import json
import os
import shlex
import stat
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated

import httpx
from httpx import TransportError
import typer
from rich.console import Console
from rich.markup import escape
from rich.rule import Rule

from localharness.channels.base import sanitize_for_display
from localharness.cli.workspace import NO_INPUT_HELP, run_home
from localharness.config.loader import ConfigLoader
from localharness.config.migrate import BACKUP_PREFIX, BACKUP_STAMP_FORMAT
from localharness.config.models import HarnessConfig
from localharness.config.paths import RUN_DIR_NAME, resolve_config_dir
from localharness.core.run_folder import fallback_cause, foreign_count
from localharness.core.sanitize import visible_text
from localharness.provider.runtimes import RUNTIMES, has_engine_config
from localharness.provider.server import strip_url_credentials

console = Console()


def _safe(value: object) -> str:
    return escape(visible_text(strip_url_credentials(str(value))))

_PASS = "[green]✓[/green]"
_FAIL = "[bold red]✗[/bold red]"
_INFO = "[cyan]i[/cyan]"
_WARN = "[yellow]⚠[/yellow]"


def _has_amd_gpu() -> bool:
    """An AMD/ATI GPU is present, via sysfs PCI vendor IDs (no rocm-smi or lspci needed); False off Linux."""
    from localharness.provider.autosense import pci_vendors

    return "0x1002" in pci_vendors()


def _llama_server_linked_backends(binary: str) -> "set[str] | None":
    """Which GPU backend(s) `binary` is linked against — a subset of {'hip', 'vulkan'} (both
    empty means CPU-only/unknown backend libs). None means UNDETERMINABLE (not Linux, `ldd`
    missing, binary missing/unreadable) — callers must treat that as "can't tell", never as
    "CPU-only", or a missing `ldd` would falsely read as a healthy CPU build.

    Recognizes both the current llama.cpp/ggml library names (`libggml-hip`/`libggml-vulkan`)
    and the underlying vendor libs they link against (`libamdhip64`/`libvulkan`) so this works
    across the `LLAMA_HIPBLAS`/`GGML_HIPBLAS` -> `GGML_HIP` build-flag rename too (issue #144).
    """
    if not sys.platform.startswith("linux"):
        return None
    if not Path(binary).is_file():
        return None
    try:
        proc = subprocess.run(
            ["ldd", binary], capture_output=True, text=True, timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout.lower()
    backends: set[str] = set()
    if "libamdhip64" in text or "libggml-hip" in text:
        backends.add("hip")
    if "libvulkan" in text or "libggml-vulkan" in text:
        backends.add("vulkan")
    return backends


def _strip_v1(base_url: str) -> str:
    """Return the server root: base_url minus a trailing slash and /v1 suffix.

    ProviderConfig.base_url is always written WITH a /v1 suffix (config/models.py;
    detector._build_base_url — "Always includes /v1"). Native endpoints — Ollama's
    /api/tags, llama.cpp/vLLM's /tokenize, LM Studio's /api/v0 — live at the server root,
    so probes must strip /v1 first (mirrors init_cmd's removesuffix("/v1")).
    """
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root


def _doctor_fit(
    harness: HarnessConfig, served: int | None, trained: int | None,
) -> tuple[int | None, int | None]:
    """`(fits, trained)` for doctor's Window row. `fits` is the attached form of the fit (what the
    free memory adds to the window the running server already serves) and only for a llama.cpp
    `server:` record whose GGUF header can be read; anything else is None, never a guess. `trained`
    falls back to the header's `context_length` when the probe did not report it. Reads one header
    and the memory probe; writes nothing (doctor never records the ledger, D-09, D-26)."""
    server = harness.server
    if server is None or not RUNTIMES[server.runtime].gguf or has_engine_config(server.runtime) or not server.model:
        return None, trained
    from localharness.provider import autosense as _auto

    # No served window to add to means no memory probe: only the header (for `trained`) is read.
    fi = _auto.compute_fit(server, harness.autosense, attached_served=served, size=bool(served),
                           as_launched=True)  # priced as the launch is (WR-06)
    trained = trained or fi.header.get("context_length")
    return (fi.fits if served else None), trained


def _print_overridden_keys(cfg_path: Path, workspace: Path, loader) -> None:
    """Name the winning layer for every key this workspace actually CHANGES.

    Two catalogue builds — this session's layering, and the same machine with the workspace
    switched off — diffed by resolved VALUE. A workspace that restates a key with the value the
    global layer already had has overridden nothing, and listing it would make this section noise
    on exactly the configs people copy between projects.

    Value-diffed rather than presence-filtered on purpose; `registry.provenance.overridden_paths`
    owns that definition and `config show` reads the same function, so the two commands can never
    disagree about what "overridden" means.

    Kept out of doctor's command body: that function is already ~420 lines, and a section which
    prints nothing at all outside a workspace should be readable as one unit.
    """
    from localharness.registry.provenance import layered_catalogue, overridden_paths

    try:
        # `loader` is doctor's own — the SAME layering, already parsed. Handing it over makes this
        # section free instead of a second full read of every config file. The workspace-off view
        # below is a genuinely different layering and needs its own loader; two reads is the floor,
        # and it used to be three.
        effective, _ = layered_catalogue(cfg_path, workspace, loader=loader)
        global_only, _ = layered_catalogue(cfg_path, None)
    except Exception as exc:  # noqa: BLE001
        # A broken config already fails loudly two lines below; this section must never be the
        # thing that crashes doctor, the one command people run when things are already wrong.
        # ONE line, and only the reason's first line: the full message (owning file, line number)
        # is what the config-invalid branch prints, and printing the whole multi-line error inside
        # this parenthetical printed it twice and cropped the copy.
        reason = str(exc).splitlines()[0] if str(exc).strip() else type(exc).__name__
        console.print(escape(f"       (layer report unavailable: {reason})"), soft_wrap=True)
        return

    rows = overridden_paths(effective, global_only)
    if not rows:
        console.print("       No overrides — the global config governs every key.")
        return
    console.print(f"       {len(rows)} key(s) overridden by this workspace:")
    for path, entry, before in rows:
        # The whole row goes through escape(): a band renders as `[workspace-config]`, which rich
        # would otherwise parse as a style tag and fail on, and a config VALUE can be any string
        # a user typed. (41-06's `[old] proj` lesson, applied to values as well as paths.)
        console.print(
            escape(f"         {path} = {entry.current_value!r}  [{entry.winning_layer}"
                   f"{f' (plugin: {entry.plugin})' if entry.plugin else ''}]  (global: {before!r})"),
            # soft_wrap so a long value is handed to the TERMINAL whole instead of arriving with
            # a newline folded into it — it still looks wrapped on screen, and it is one line in
            # the data. 43-04's measured lesson from the real binary, same wave, same class.
            soft_wrap=True,
        )


def _print_migration_state(cfg_path: Path, harness: HarnessConfig) -> None:
    """Say which shipped-defaults revision this config carries, and when it was last migrated.

    `localharness start` folds new shipped deny-defaults into config.yaml on the first start after
    an upgrade — announced, additive, lossless, with a timestamped backup — but that announcement
    prints once and scrolls away in a long or failing session, so the only durable trace was a
    .bak file nobody was told to look for (v0.13 dogfood F6). No new state is written to support
    this: the backup FILE is the record, and its own filename carries the timestamp.

    This is the one v0.13 output change that is NOT gated on a workspace, and that is deliberate —
    it is a product decision, not layering behavior. If the owner vetoes F6 before release, delete
    this function and its single call site; nothing else in doctor depends on it.
    """
    from localharness.config.defaults import CURRENT_DEFAULTS_REVISION

    stamped = harness.org.permissions.defaults_revision
    if stamped >= CURRENT_DEFAULTS_REVISION:
        console.print(f"{_INFO} Security defaults: revision {stamped} (current)")
    else:
        console.print(
            f"{_INFO} Security defaults: revision {stamped}, shipped revision is "
            f"{CURRENT_DEFAULTS_REVISION}. `localharness start` will fold the missing defaults in "
            f"on its next run, or run `localharness config migrate` now."
        )

    # Sorted lexicographically, which for BACKUP_STAMP_FORMAT is also CHRONOLOGICAL — do not
    # "fix" this into an mtime sort: a hand-copied backup keeps its name and loses its mtime.
    backups = sorted(cfg_path.glob(f"{BACKUP_PREFIX}*"))
    if not backups:
        return
    latest = backups[-1]
    stamp = latest.name.split(BACKUP_PREFIX, 1)[-1]
    try:
        when = datetime.strptime(stamp, BACKUP_STAMP_FORMAT).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        when = stamp
    # soft_wrap: a backup path folded across two lines is a path the user cannot copy (43-04).
    console.print(escape(f"       Last migrated {when}; backup at {latest}"), soft_wrap=True)


def _is_regular_file(path: str | None) -> bool:
    """Is `path` a regular file? A `stat` and nothing else: the key file is never opened here, because
    the agent can run doctor, so a key file's content must never be read, echoed or waited on (a FIFO
    would block an open). Unset, missing, unreadable or any other kind of file is False."""
    if not path:
        return False
    try:
        return stat.S_ISREG(os.stat(os.path.expanduser(path)).st_mode)
    except (OSError, ValueError):
        return False


def _print_exposure(harness: HarnessConfig) -> None:
    """One info row per way a server the harness launches is open beyond this machine's own use,
    each naming the setting that closes it: a launched vLLM or llama.cpp server listening on every
    interface (`bind_all`), and one launched without requiring the API key the harness holds for it
    (`require_api_key`, opt-in). The rows are computed from the argv the launch would use, not from
    the flags; a regular-file `api_key_file` counts as keyed and is never opened. The key itself is
    never printed — only whether one is set.

    For the primary server the rows read:
      i Model server: reachable from other machines on port 8081 (server.bind_all: true) — set
        server.bind_all: false to keep it on this machine [— every interface, no key]
      i Model server: launched without requiring your API key (provider.api_key is set) —
        set server.require_api_key: true to make it refuse requests without the key
    and a launched peer's name `extra_endpoints[i] (<name>)`, `extra_endpoints[i].lifecycle.*` and
    its own `extra_endpoints[i].api_key` instead."""
    from localharness.config.cleartext import sends_key
    from localharness.provider.server import effective_posture, launch_decision

    launched = [("Model server", "server", harness.server, "your", "provider.api_key",
                 harness.provider.api_key, None)]
    launched += [(f"extra_endpoints[{i}] ({ep.name})", f"extra_endpoints[{i}].lifecycle", ep.lifecycle,
                  "its", f"extra_endpoints[{i}].api_key", ep.api_key, ep.name)
                 for i, ep in enumerate(harness.extra_endpoints)]
    for label, setting, spec, whose, key_path, key, peer in launched:
        # Ollama and LM Studio argv hard-code loopback; only these two honour bind_all/require_api_key.
        if spec is None or RUNTIMES[spec.runtime].key_env is None:
            continue
        keyed = getattr(spec, "require_api_key", False) is True and (
            sends_key(key) or _is_regular_file(getattr(spec, "api_key_file", None)))
        decision = launch_decision(spec, keyed, peer=peer)
        if decision.refusal is not None:
            continue  # a declared-only record has no launch to report
        exposed, line = effective_posture(spec, keyed=keyed, decision=decision)
        if exposed:
            text = (f"{label}: reachable from other machines on port {spec.port} ({setting}.bind_all: true) "
                    f"— set {setting}.bind_all: false to keep it on this machine")
            if line:
                text += f" — {line}"
            console.print(_INFO + " " + escape(text), soft_wrap=True)
        if not spec.require_api_key and sends_key(key):
            console.print(_INFO + " " + escape(
                f"{label}: launched without requiring {whose} API key ({key_path} is set) — set "
                f"{setting}.require_api_key: true to make it refuse requests without the key"),
                soft_wrap=True)


def _print_git_read(workspace: Path | None, workspace_root: str | None) -> None:
    """The `git_read` row (D-13): why the read-only git tool is absent, or that it is available.

    `start` prints nothing when `git_read` is not registered (spec 17 section 7.3), so the reason
    lives here. The boundary is the one `start` computes (the same two helpers, with the root
    agent's `workspace_root`). No boundary, or no `.git` entry anywhere from it upward (a lexical
    walk; no git runs), prints nothing. Otherwise the registration's own pin function decides, so
    doctor and registration cannot disagree; a failure is an info row in fixed wording (never git's
    stderr) and never a doctor failure.
    """
    from localharness.agent.gate import derive_session_boundary
    from localharness.agent.verdict import narrow_boundary
    from localharness.tools.builtin import git_read_tool

    try:
        boundary, _warning = narrow_boundary(
            derive_session_boundary(cwd=Path.cwd(), local_dir=workspace), workspace_root
        )
        if boundary is None or not git_read_tool.git_read_repository_present(boundary):
            return
        failure = git_read_tool.git_read_pin_failure(boundary)
    except Exception:  # noqa: BLE001 - WR-04 / IN-51: a diagnostic row never aborts doctor
        console.print(_INFO + " " + escape("git_read: could not be checked"), soft_wrap=True)
        return
    if failure is not None:
        console.print(_INFO + " " + escape(failure.message()), soft_wrap=True)
    else:
        console.print(_PASS + " " + escape("git_read: available"), soft_wrap=True)


def _read_only(path: Path) -> bool:
    try:
        return bool(os.statvfs(path).f_flag & os.ST_RDONLY)
    except (AttributeError, OSError):
        return False


def _print_run_folder(cfg_path: Path, home: Path | None = None) -> None:
    """Info rows: why sessions keep their run folder in the config or temp folder, and run folders another machine left."""
    import tempfile

    cfg = cfg_path.resolve()
    project_cause = home is not None and fallback_cause(home)
    if project_cause:
        console.print(_INFO + " " + escape(
            f"{home / RUN_DIR_NAME} is {project_cause}: sessions here keep their run folder in {cfg / RUN_DIR_NAME}"),
            soft_wrap=True)
    if (home is None or project_cause) and (cause := fallback_cause(cfg)):
        console.print(_INFO + " " + escape(
            f"{cfg / RUN_DIR_NAME} is {cause}: sessions use {tempfile.gettempdir()} and remove it at exit; "
            "use --config-dir <local folder>"), soft_wrap=True)
    for place in dict.fromkeys(p for p in (home, cfg) if p is not None):
        if n := foreign_count(place):
            console.print(_INFO + " " + escape(
                f"{n} run folders of another machine in {place / RUN_DIR_NAME}: left alone; "
                "exclude it from the sync"), soft_wrap=True)


def _print_private_files(cfg_path: Path) -> None:
    """One warn row when the config folder is not owner-only, worded by why `start` has not made it
    so: a folder of this account's it has not tightened yet, one another account owns, or one on a
    read-only filesystem. Else, the folder being private, one info row counting the files inside
    that other accounts could read if it were ever opened up. Doctor changes no mode itself.
    POSIX only: Windows guards a folder with its access list, not these bits."""
    import shlex

    from localharness.core.private_files import OPEN_TO_OTHERS, readable_by_others

    if not hasattr(os, "geteuid"):
        return
    try:
        st = os.stat(cfg_path)
    except OSError:
        return
    quoted = shlex.quote(str(cfg_path))
    if st.st_mode & OPEN_TO_OTHERS:
        if st.st_uid != os.geteuid():
            text = (f"{cfg_path} is readable by other accounts and is owned by another account, so it "
                    "cannot be made owner-only from here — ask its owner, or move your config to a "
                    "folder you own")
        elif _read_only(cfg_path):
            text = (f"{cfg_path} is readable by other accounts and is on a read-only filesystem, so "
                    f"start could not make it owner-only — make it writable and run `chmod 700 "
                    f"{quoted}`, or move your config to a folder you own")
        else:
            text = (f"{cfg_path} is readable by other accounts on this machine — `localharness start` "
                    f"makes it owner-only (0700), or run `chmod 700 {quoted}`")
        console.print(_WARN + " " + escape(text), soft_wrap=True)
        return
    found = readable_by_others(cfg_path)
    if found:
        console.print(_INFO + " " + escape(
            f"{len(found)} file(s) in {cfg_path} are readable by other accounts if the folder is ever "
            f"opened up (e.g. {found[0]}) — `chmod -R go-rwx {quoted}` makes each private"),
            soft_wrap=True)


def _print_remote_lock(loader: ConfigLoader, resolution, on: list[str]) -> None:
    """One info row when a remote channel plugin is on while the remote lock is off
    (`channels.remote_unattended`, true by default): a paired phone or an allowlisted chat account
    can then do what this terminal can. Channel plugins are read from their manifests, by kind."""
    channels = [e.name for e in resolution.plan.entries
                if e.name in on and e.manifest is not None and e.manifest.kind == "channel"]
    if not channels:
        return
    try:
        unlocked = loader.load_harness().channels.remote_unattended
    except Exception:  # noqa: BLE001 — an unreadable config is already reported above
        return
    if unlocked:
        console.print(_INFO + " " + escape(
            f"Remote channels on ({', '.join(channels)}): a paired phone or an allowlisted chat "
            'account can switch a session to unattended and answer "always" — '
            "set channels.remote_unattended: false to keep both to this terminal"), soft_wrap=True)


_CHECK_GLYPH = {"pass": _PASS + " ", "fail": _FAIL + " ", "skip": _INFO + "  ", "warn": _WARN + " "}
# A plugin that is not on: off and available are a choice, not a fault; skipped, needs-extra and
# unconfigured cannot run as things stand; anything else (failed, refused) is a fault. A BUNDLED
# plugin waiting on its install extra is information, not a warning: nobody opted in (46, ruling 5,
# the same ruling the start banner applies).
_ROW_GLYPH = {"off": _INFO + "  ", "available": _INFO + "  ", "skipped": _WARN + " ",
              "needs-extra": _WARN + " ", "unconfigured": _WARN + " "}


def _affordance_check(model, memory_state, embedding_status, cached: bool, skill_tool_held: bool, other: str | None,
                      unusable: Path | None, state: tuple, date):
    """Whether the skill cue would run at the next start, and when not, the first reason why."""
    from localharness.agent.calibration import TESTED_MODEL
    from localharness.plugins.api import Check

    def off(detail):
        return Check(name="affordance-cue", status="skip", detail=detail)

    if other is not None:
        return off(f"cue measured anew in each session if {other}, the memory plugin in use, offers an embedder "
                   "(another plugin's measurement is never stored)")
    if memory_state != "on":
        return off("cue off: the memory plugin is not on (the cue uses memory's embedder)")
    if embedding_status != "pass" or not cached:
        return off("cue off: waits on memory-embedding")
    if not skill_tool_held:
        return off("cue off: the skill tool is not enabled for the root")
    if unusable is not None:
        return off(f"the cue is measured anew each sitting because {unusable} is not a usable directory")
    kind, detail = state
    if kind == "ready":
        tested = "" if model == TESTED_MODEL else " (not release-tested)"
        return Check(name="affordance-cue", status="pass",
                     detail=f"ready — {model}, calibrated {date.isoformat()}{tested}")
    if kind == "failed":
        return off(f"cue off: {detail}")
    done = f"{detail} done; " if kind == "partial" else ""
    return off(f"cue off until an open session has measured it in the background ({done}a few minutes of CPU, "
               "yielding to your turns); this shows ready when it is done")


def _print_plugins(cfg_path: Path, workspace: Path | None, loader: ConfigLoader,
                   failures: list[str], root_agent=None) -> None:
    """PAPI-08: core checks first, then each plugin; off is off, not failed.

    `✓ Plugins: <on names>` (or `i  Plugins: none on`), the resolver's warnings, then per plugin:
    an on plugin's own checks (a failing one is a failure, its hint on the next line); an off or
    available plugin with the exact command that turns it on; a skipped, needs-extra or
    unconfigured one as a warning; a failed or refused one named with its reason, a failure.

    The rows come from the lifecycle (plugins/lifecycle.doctor_rows), which creates and configures
    each on plugin against a throwaway context and contains every call into plugin code; resolving
    is contained here, so doctor never crashes on a plugin. Doctor has no JSON output today and this
    adds none.
    """
    import asyncio  # lazy, like the imports below: `localharness --help` never pays for them

    from localharness.plugins.api import PluginPaths
    from localharness.plugins.lifecycle import doctor_rows
    from localharness.plugins.resolve import resolve

    try:
        resolution = resolve(loader)
        # One asyncio.run and no fallback loop: doctor is a synchronous CLI command, and the one
        # case asyncio.run refuses (a loop already running) fails a fresh loop too (measured).
        rows = asyncio.run(doctor_rows(resolution, paths=PluginPaths(
            global_config_dir=cfg_path, workspace=workspace,
            state_dir=workspace if workspace is not None else cfg_path)))
    except Exception as exc:  # noqa: BLE001 — the command people run when things are already wrong
        if "config-invalid" in failures:
            # An unreadable config fails the resolver too, and it is already reported above in
            # full: counting it again is doctor telling you two things are wrong when one is (D1).
            console.print(f"{_INFO}  Plugins: not checked — the config above could not be read")
            return
        reason = f"{type(exc).__name__}: {exc}".splitlines()[0].rstrip(": ")  # one line, as above
        console.print(_FAIL + " " + escape(f"Plugins: could not be resolved — {reason}"),
                      soft_wrap=True)
        failures.append("plugins-unresolved")
        return
    on = [row.name for row in rows if row.state == "on"]
    console.print(_PASS + " " + escape("Plugins: " + ", ".join(on)) if on
                  else f"{_INFO}  Plugins: none on", soft_wrap=True)
    _print_remote_lock(loader, resolution, on)
    for warning in resolution.warnings:
        console.print(_WARN + " " + escape(warning), soft_wrap=True)
    for row in rows:
        print_plugin_row(row, failures)
    if root_agent is not None:
        print_plugin_row(_affordance_row(cfg_path, rows, root_agent, resolution.plan), failures)


def _affordance_row(cfg_path: Path, rows, root_agent, plan):
    from localharness.agent.calibration import entry_state, labelled, read_entry, shipped_pins, writable_dir
    from localharness.config.paths import local_folder
    from localharness.plugins.lifecycle import DoctorRow
    from localharness.tools.registry import allowed_by_config

    # Without the memory plugin's settings there is no model; the memory row is then not on and wins.
    model = getattr(getattr(root_agent, "memory", None), "embedding_model", None)
    memory = next((r for r in rows if r.name == "memory"), None)
    embedding = next((c.status for c in memory.checks if c.name == "memory-embedding"), None) if memory else None
    occupant, memory_entry = plan.memory_occupant, plan.entry("memory")
    bundled = occupant == "memory" and memory_entry is not None and memory_entry.bundled
    other = occupant if occupant is not None and not bundled else None
    record_dir, folder, entry, state = cfg_path / "affordance", None, None, ("stale", "")
    usable = writable_dir(record_dir)
    try:
        folder = local_folder(model, cfg_path)
        if folder is not None and other is None and usable:
            entry = read_entry(record_dir, model)
            state = entry_state(entry, shipped_pins(model, folder), labelled()[1])
    except Exception:  # noqa: BLE001 — an unreadable cache is a skip row, never a doctor crash
        pass
    check = _affordance_check(model, memory.state if memory else "off", embedding, folder is not None,
                              allowed_by_config(root_agent.tools, "skill", "global"), other,
                              None if usable else record_dir, state, entry.get("date") if entry else None)
    return DoctorRow("affordance-cue", "on", "", checks=(check,))


def _one_line(text: str) -> str:
    return escape("\\n".join(sanitize_for_display(text).splitlines()))


def print_plugin_row(row, failures: list[str]) -> None:
    """One plugin's doctor lines — its checks (hint on the next line) or its state row. Shared with
    `plugins enable`, so the check it runs after setup prints exactly as doctor prints it."""
    for check in row.checks:
        console.print(_CHECK_GLYPH[check.status] + _one_line(
            check.name + (f": {check.detail}" if check.detail else "")), soft_wrap=True)
        if check.hint:
            console.print(_one_line(f"       {check.hint}"), soft_wrap=True)
        if check.status == "fail":
            failures.append(f"plugin-{row.name}")
    if row.state == "on":
        return
    glyph = _ROW_GLYPH.get(row.state, _FAIL + " ")
    if row.state == "needs-extra" and row.bundled:
        glyph = _INFO + "  "
    console.print(glyph + _one_line(f"{row.name}: {row.detail}"), soft_wrap=True)
    if row.state not in _ROW_GLYPH:
        failures.append(f"plugin-{row.name}")


def _tuning_plan(spec, config_dir: Path, autosense, *, keyed: bool, peer: str | None, **sensing):
    """The `LaunchPlan` the next launch of ``spec`` would run, sensed and planned and nothing prepared; None for a runtime that plans none or a refused decision, the planner's refusal sentence when it refuses."""
    from localharness.provider import lifecycle, server

    if not getattr(RUNTIMES[spec.runtime].strategy(spec), "plans_launch", False):
        return None
    decision = server.launch_decision(spec, keyed, peer=peer)
    if decision.refusal is not None:
        return None
    sensed = lifecycle.sense_launch(spec, config_dir, autosense, unit=None, **sensing)
    try:
        return lifecycle.plan_launch(spec, sensed, decision, autosense=autosense, api_key_held=keyed,
                                     floor=lifecycle.cached_floor(config_dir))
    except server.LaunchRefused as refused:
        return str(refused)


def _window_part(plan) -> str | None:
    report = plan.report
    if report is None:
        return None
    row = RUNTIMES[report.runtime]
    if report.mode == "fit":
        flag = "--max-model-len" if row.checkpoint else "--max-context" if has_engine_config(report.runtime) else "-c"
        return f"{flag} {report.asked} (fit)"
    if report.mode == "not-computed":
        return "-c not computed"
    if report.mode == "fit-by-server":
        return "-c left to llama-server --fit"
    if report.mode == "record":
        return f"{'--max-context' if has_engine_config(report.runtime) else '-c'} {report.asked} (the record)"
    return "-c from extra_args"


def _figures(plan) -> str | None:
    """The per-tensor and RAM figures behind the plan's window: the ones the sensed machine knows, in reading order."""
    from localharness.provider.autosense import gib

    sensed, ratios, placed = plan.inputs[1], plan.inputs[3], plan.report.placement if plan.report else None
    parts = []
    if RUNTIMES[sensed.runtime].checkpoint:
        if sensed.weights:
            parts.append(f"weights {gib(sensed.weights)} GiB")
        if placed is not None and placed.budget_bytes:
            parts.append(f"vLLM budget {gib(placed.budget_bytes)} GiB")
        return " · ".join(parts) or None
    split = sensed.split
    if split is None:
        if sensed.weights:
            parts.append(f"weights {gib(sensed.weights)} GiB (tensor table not read)")
    else:
        parts.append(f"dense {gib(split.gpu)} GiB")
        if split.experts:
            where = {"experts in RAM": " in RAM", "strata": " in RAM", "gpu": " on the GPU"}.get(placed.where if placed else None, "")
            parts.append(f"experts {gib(split.experts)} GiB{where}")
        if split.input:
            parts.append(f"token tables {gib(split.input)} GiB read through mmap")
    cache = plan.serve_kwargs.get("cache_ram")
    if cache:
        parts.append(f"prompt cache {cache:,} MiB")
    if sensed.meminfo is not None:
        parts.append(f"RAM reserve {gib(ratios.unified_reserve_ratio * sensed.meminfo['MemTotal'])} GiB")
    return " · ".join(parts) or None


LIVE_MTP_ON = "serving now: mtp on"
LIVE_MTP_OFF = "serving now: mtp off"


def _live_mtp(cfg_path: Path, spec) -> str | None:
    """Whether the record's verified live process drafts, from its own argv; None when none is live or readable."""
    from localharness.provider import autosense, lifecycle, procfs

    if not RUNTIMES[spec.runtime].gguf or has_engine_config(spec.runtime):
        return None
    if (launch := lifecycle.own_launch(cfg_path, [spec])) is None:
        return None
    rec = procfs.read_process(launch.pid)
    if not isinstance(rec, procfs.ProcRecord):
        return None
    return LIVE_MTP_ON if autosense.spec_type_flag(list(rec.argv), {}) == "draft-mtp" else LIVE_MTP_OFF


def _tuning_rows(cfg_path: Path, harness: HarnessConfig) -> list[str]:
    """One `Tuning:` row per llama.cpp or vLLM record: what its next launch derives, judged against the machine record as it stands. Decides no trust, prepares nothing, starts nothing, writes nothing."""
    from localharness.cli import model_ops
    from localharness.cli.model_cmd import _script_decision
    from localharness.cli.workspace import visible_text
    from localharness.provider import lifecycle, tuning

    view = model_ops.trust_as_recorded(cfg_path)
    records = model_ops.serving_records(harness)
    budget = functools.cache(lambda: lifecycle.memory_after_launch(
        harness.autosense, lifecycle.own_launch(cfg_path, (r.spec for r in records))))
    rows = []
    for record in records:
        spec = record.spec
        if spec is None or not getattr(RUNTIMES[spec.runtime].strategy(spec), "plans_launch", False):
            continue
        head = f"Tuning: {visible_text(record.name)} — "
        if model_ops.record_withheld(view, record):
            rows.append(head + "not planned: its record has changes you have not confirmed")
            continue
        keyed, decision = _script_decision(record, harness)
        if decision.refusal is not None:
            rows.append(head + visible_text(decision.refusal))
            continue
        plan = _tuning_plan(spec, cfg_path, harness.autosense, keyed=keyed,
                            peer=None if record.peer is None else record.peer.name, memory=budget())
        if isinstance(plan, str):
            rows.append(head + visible_text(plan))
            continue
        derived = tuning.derived_clause(
            plan.tuned, shape=plan.shape, cause=plan.cause, dropped=plan.dropped,
            remembered_at=plan.remembered_at) or "nothing derived"
        parts = (derived, _window_part(plan), _figures(plan), _live_mtp(cfg_path, spec))
        rows.append(head + " · ".join(part for part in parts if part))
    return rows


STRATA_COMMAND = ("git clone https://github.com/Niko1221/Strata ~/src/Strata; cd ~/src/Strata && git checkout --detach {commit} && "
                  "./setup.sh --yes --no-start --family swift --model {quant} --gguf-dir {gguf_dir} --context 65536 --vision no")
STRATA_ABSENT_ROW = "Strata: not installed — no git clone at {where}. Validated at v0.2.24: {command}"
STRATA_FOUND_ROW = "Strata: {engine_dir} · {configs}"
STRATA_PICK = " — /model names the entry to pick"
STRATA_UNUSABLE_ROW = "Strata: {engine_dir} is not usable — {first}{more}"


def _strata_row(cfg_path: Path, harness: HarnessConfig) -> str | None:
    """The `Strata:` row: the install's configs, why it is refused, or the command to run when a Flash-Next file is known and none is sensed. Runs nothing."""
    from localharness.cli import library, model_ops
    from localharness.cli.workspace import shown_path, visible_text
    from localharness.provider import strata
    from localharness.provider.model_library import STRATA_COMMIT, flash_next_quant, strata_install, strata_problems, strata_roots

    real = os.path.realpath
    known = tuple(dict.fromkeys(
        [real(os.path.expanduser(str(r.spec.model))) for r in model_ops.serving_records(harness) if r.spec is not None and r.spec.model]
        + [s.real for s in library.listing(cfg_path).shown if s.model is not None]))
    roots = strata_roots(harness.autosense)
    if install := strata_install(roots, known):
        refusals = [strata.sense(strata.probe_spec(install.engine_dir, name, file))[1] for name, file in install.configs]
        configs = "; ".join(
            f"{visible_text(name)}: {visible_text(refusal)}" if refusal else f"{visible_text(name)} serves {visible_text(os.path.basename(file))}"
            for (name, file), refusal in zip(install.configs, refusals))
        return STRATA_FOUND_ROW.format(engine_dir=shown_path(install.engine_dir), configs=configs) + (STRATA_PICK if None in refusals else "")
    file = next((f for f in known if flash_next_quant(f)), None)
    if file is None:
        return None
    if problems := strata_problems(roots, known):
        more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
        return STRATA_UNUSABLE_ROW.format(
            engine_dir=shown_path(next(r for r in roots if os.path.lexists(r.parent))), first=problems[0], more=more)
    shown = shown_path(os.path.dirname(file))
    gguf_dir = "~/" + shlex.quote(shown[2:]) if shown.startswith("~/") else shlex.quote(shown)
    named = harness.autosense.strata_dir
    where = f"{shown_path(named)} (named by autosense.strata_dir)" if named else "~/Strata or ~/src/Strata (autosense.strata_dir names another place)"
    return STRATA_ABSENT_ROW.format(
        where=where, command=STRATA_COMMAND.format(commit=STRATA_COMMIT, quant=flash_next_quant(file), gguf_dir=gguf_dir))


SAMPLING_SET_ROW = "Sampling: temperature {temp} from {rung} (the model's own is {own} — unset {rung} to use it)"
SAMPLING_SET_PLAIN_ROW = "Sampling: temperature {temp} from {rung}"
SAMPLING_OWN_ROW = "Sampling: the model's own (temperature {own})"
SAMPLING_UNSAID_ROW = "Sampling: the model's own — no temperature is sent"
MODELS_ROW = "Models: {clauses} — localharness model --setup lists them"
MODELS_NONE_ROW = "Models: none set up or found — localharness model --setup lists them"


def _sampling_row(harness: HarnessConfig, loader: ConfigLoader, root_agent, server_default: float | None) -> str:
    from localharness.cli.start_cmd import _fmt_temp
    if root_agent is not None:
        temperature, rung = root_agent.temperature, loader.temperature_rung(root_agent.name)
    else:
        temperature, rung = harness.org.default_temperature, "org.default_temperature"
    if temperature is not None and rung:
        if server_default is None or abs(temperature - server_default) <= 1e-3:
            return SAMPLING_SET_PLAIN_ROW.format(temp=_fmt_temp(temperature), rung=rung)
        return SAMPLING_SET_ROW.format(temp=_fmt_temp(temperature), rung=rung, own=_fmt_temp(server_default))
    if server_default is not None:
        return SAMPLING_OWN_ROW.format(own=_fmt_temp(server_default))
    return SAMPLING_UNSAID_ROW


def _models_row(cfg_path: Path) -> str:
    from localharness.cli import library
    held = library.counts(cfg_path)
    clauses = [f"{n} {what}" for n, what in (
        (held.set_up, "set up"), (held.found, "found, not set up"), (held.declined, "declined")) if n]
    return MODELS_ROW.format(clauses=" · ".join(clauses)) if clauses else MODELS_NONE_ROW


def doctor(
    config_dir: Annotated[
        str | None,
        typer.Option(
            "--config-dir",
            envvar="LOCALHARNESS_DIR",
            show_default=False,
            help="Config directory. Default: $LOCALHARNESS_DIR, else $LOCALHARNESS_HOME, else ~/.localharness.",
        ),
    ] = None,
    fix: Annotated[
        bool,
        typer.Option(
            "--fix",
            help="Create a missing agents directory (doctor's only auto-fix today).",
        ),
    ] = False,
    no_input: Annotated[
        bool,
        typer.Option("--no-input", help=NO_INPUT_HELP),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print the checks as one JSON document on stdout and nothing else. Asks nothing. "
            "The exit code is the one without it.",
        ),
    ] = False,
    wait: Annotated[
        int,
        typer.Option(
            "--wait",
            min=0,
            max=600,
            metavar="SECONDS",
            help="Keep asking the model server for up to this many seconds before calling it "
            "unreachable. For a script that has just started one.",
        ),
    ] = 0,
) -> None:
    """Run prerequisite checks and report system health.

    Checks Python version, config, LLM endpoint reachability,
    model availability, and directory structure.

    Exit code 0 if all pass, 1 if any fail.
    """
    global console
    if not as_json:
        console.print()
        console.print(Rule("LocalHarness Doctor"))
        _summarize_and_exit(_run(config_dir, fix, no_input, wait))
        return
    shown, console = console, Console(file=io.StringIO(), width=100_000, no_color=True)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            failures = _run(config_dir, fix, True, wait)
        text = console.file.getvalue()
    finally:
        console = shown
    document = {"schema": 1, "ok": not failures, "failures": failures, "rows": _rows(text)}
    sys.stdout.buffer.write((json.dumps(document, ensure_ascii=False) + "\n").encode("utf-8", "replace"))
    sys.stdout.flush()
    raise typer.Exit(code=1 if failures else 0)


def _rows(text: str) -> list[dict]:
    """The printed lines as rows: a line starting with a glyph and a space opens one, any other line is detail of the row above."""
    glyphs = {"✓": "pass", "✗": "fail", "⚠": "warn", "i": "info"}
    rows: list[dict] = []
    for line in text.splitlines():
        if line[:1] in glyphs and line[1:2] == " ":
            rows.append({"status": glyphs[line[0]], "text": line[2:].strip()})
        elif rows and line.strip():
            rows[-1].setdefault("detail", []).append(line.strip())
    return rows


def _models_reply(url: str, headers: dict, wait: int) -> "httpx.Response":
    """The model list's reply; with `wait`, asked again every 2 seconds until a 2xx, then the last reply or error stands."""
    deadline = time.monotonic() + wait
    while True:
        try:
            resp = httpx.get(url, timeout=5.0, headers=headers)
            status = getattr(resp, "status_code", None)
            if not isinstance(status, int) or 200 <= status < 300:
                return resp
        except TransportError:
            if time.monotonic() >= deadline:
                raise
        else:
            if time.monotonic() >= deadline:
                return resp
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))


def _run(config_dir: str | None, fix: bool, no_input: bool, wait: int) -> list[str]:
    """Run every check and return the failure ids; a row printed here starts with one of the four glyphs, or --json merges it into the row above."""
    cfg_path = resolve_config_dir(config_dir)
    failures: list[str] = []

    # 1. Python version
    py_ver = sys.version_info
    py_str = f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}"
    if py_ver >= (3, 12):
        console.print(f"{_PASS} Python {py_str} (required: >=3.12)")
    else:
        console.print(f"{_FAIL} Python {py_str} (required: >=3.12)")
        failures.append("python-version")

    # 2. Config file exists
    config_file = cfg_path / "config.yaml"
    configured = config_file.exists()
    if configured:
        # Glyph outside escape(), path inside — the same split 39-05's layer lines use, and for
        # the same measured reason: rich silently DELETES `[old]` from a folder named `[old] proj`,
        # so an unescaped path here names a file that does not exist.
        console.print(_PASS + " " + escape(f"Config file: {config_file}"), soft_wrap=True)
    else:
        console.print(
            _FAIL + " " + escape(f"Config file not found: {config_file}"), soft_wrap=True
        )
        console.print("       This machine is not configured — run 'localharness init'.")
        failures.append("config-missing")

    # 3. Config file valid
    harness: HarnessConfig | None = None
    root_agent = None
    from localharness.cli.workspace import resolve_workspace_layer
    workspace = resolve_workspace_layer(config_dir, interactive=False if no_input else None)
    if not configured and workspace is None:
        # Nothing to report and nothing that can be checked without a config: stop exactly where
        # doctor always stopped (LAYR-03 — a machine with no workspace sees v0.12 behavior).
        return failures
    loader = ConfigLoader(config_dir=cfg_path, local_config_dir=workspace)
    # Success criterion 2: the chosen layer is stated, never silently applied. Printed only when
    # a layer applies — with none, doctor's output stays byte-identical to v0.12 (LAYR-03).
    # Phase 43 (CLI-02) is where doctor grows the full both-layers/per-key provenance report.
    if workspace is not None:
        # escape() around the path halves, glyph outside it: `_PASS` needs markup, a filesystem
        # path must not have it. Measured, not theoretical — a folder named `[old] proj` printed
        # as `/tmp/ proj/...` here, i.e. doctor reporting a path that does not exist, in the one
        # command people run to find out where their config comes from. (`[/]` raises outright.)
        console.print(_PASS + " " + escape(f"Workspace layer: {workspace}"), soft_wrap=True)
        console.print(escape(f"       Global layer:    {cfg_path}"), soft_wrap=True)
        if not (workspace / ".gitignore").exists():
            console.print(_INFO + "  " + escape(
                "No .gitignore in this workspace — git may pick up its memory and pictures. Add one "
                "listing: agents/*/ artifacts/ autoresearch/ audit.jsonl .repl_history *.db* *.log"),
                soft_wrap=True)
        # The override diff needs a global layer to diff AGAINST. With none, every workspace key
        # would report as an override of nothing, so the honest report is that there is nothing to
        # compare — one line, and the layer rows above already say where the files are (D1).
        if configured:
            _print_overridden_keys(cfg_path, workspace, loader)
        else:
            console.print(
                "       No machine config to compare against — this project's layer is all "
                "there is."
            )
    if configured:
        try:
            harness = loader.load_harness()
            # QA-16: `start` refuses a root agent whose file will not load, so "valid" must cover
            # the agent it would run (none discovered is a fresh install: `start` mints one).
            if agents := loader.discover_agents():
                from localharness.cli.start_cmd import default_root_agent
                root_agent = loader.load_agent(default_root_agent(agents).get("name", "orchestrator"))
            console.print(f"{_PASS} Config valid")
        except Exception as exc:
            # The message is 43-01's ConfigValidationError and CARRIES THE OWNING FILE'S PATH —
            # the whole point of that plan. Passing it through unescaped is how the right
            # attribution still reaches the user as a path they cannot open. escape() only, no
            # string surgery: if the attribution itself is ever wrong, the bug is in
            # config/loader.py.
            console.print(_FAIL + " " + _safe(f"Config invalid: {exc}"))
            failures.append("config-invalid")
    # No `else`: an absent machine config is ONE failure, already recorded above. Loading anyway
    # would raise ConfigNotFoundError and report the same fact a second time as "config invalid",
    # which is doctor telling you two things are wrong when one is (D1).

    # F6, and the one v0.13 output change that is NOT workspace-gated (see the function's
    # docstring). ONE call site on purpose: an owner veto before release is a two-line revert.
    if harness is not None:
        _print_migration_state(cfg_path, harness)
        _print_exposure(harness)
        _print_private_files(cfg_path)
        _print_run_folder(cfg_path, run_home(config_dir))
    # D-59: computed independently of `harness`; boundary None or no repository prints nothing.
    _print_git_read(workspace, getattr(getattr(root_agent, "permissions", None), "workspace_root", None))

    # 4. LLM endpoint reachable
    server_default: float | None = None
    if harness is not None:
        base_url = harness.provider.base_url
        # base_url always carries a /v1 suffix — build probes from the stripped root so we
        # hit <root>/v1/models (not /v1/v1/models) and Ollama's native <root>/api/tags.
        root = _strip_v1(base_url)
        if "11434" in base_url:
            models_url = root + "/api/tags"
        else:
            models_url = root + "/v1/models"
        from localharness.provider.server import auth_headers, required_key_kwargs
        # The provider's key only when the launched server is set to require it
        # (server.require_api_key, default off); otherwise keyless, as this probe always was.
        key = required_key_kwargs(harness.server, harness.provider.api_key).get("api_key")
        try:
            resp = _models_reply(models_url, auth_headers(key), wait)
            console.print(f"{_PASS} LLM endpoint reachable: {_safe(base_url)}")

            # 5. Model available
            default_model = harness.provider.default_model
            model_ids: list[str] = []
            data: dict = {}
            try:
                data = resp.json()
                if "data" in data:
                    model_ids = [m["id"] for m in data.get("data", [])]
                elif "models" in data:
                    model_ids = [m["name"] for m in data.get("models", [])]
            except Exception:
                pass

            status = getattr(resp, "status_code", None)
            if isinstance(status, int) and not (200 <= status < 300):
                # A real error status means the model list can't be trusted — an empty/404
                # body must NOT sail through the benefit-of-doubt pass below. (A live
                # httpx.Response always exposes an int status; the isinstance guard keeps
                # under-specified test mocks on the benefit-of-doubt path.)
                console.print(f"{_FAIL} Model check failed: {_safe(models_url)} returned HTTP {status}")
                failures.append("model-not-found")
            elif not model_ids or default_model in model_ids:
                console.print(f"{_PASS} Model available: {_safe(default_model)}")
            else:
                console.print(f"{_FAIL} Model not found: {_safe(default_model)}")
                console.print(f"       Available: {_safe(', '.join(model_ids[:5]))}")
                failures.append("model-not-found")

            # 5b. Window reconciliation: configured budget vs served max_model_len.
            # #137 (critic fix): the budget below is resolved for the ROOT AGENT's model, so
            # the served window must be matched against that SAME model. Keying it to
            # provider.default_model paired one model's pin with another model's window on
            # multi-model endpoints — a specifically-attributed, backwards verdict.
            cfg_ctx = None
            pinned_for: str | None = None
            budget_model = default_model
            for _root_name in ("orchestrator", "default"):  # Phase 33.1: new root name, then pre-migration fallback
                try:
                    _root = loader.load_agent(_root_name)
                    budget_model = _root.model if _root.model != "inherit" else default_model
                    cfg_ctx, _is_pinned = _root.context.resolve_budget(budget_model)
                    pinned_for = budget_model if _is_pinned else None
                    break
                except Exception:
                    continue

            # ONE probe owns the served and trained window for every runtime (D-03, D-26): the
            # /v1/models read (with its llama.cpp-shaped meta fallback, D-39), Ollama's /api/ps and
            # LM Studio's native model list all live in `probe_window`, so doctor and `start` read a
            # window the same way. The key rides only when the launched server requires it.
            from localharness.agent.context import probe_window, response_reserve
            from localharness.provider.autosense import fmt_count
            _key = (required_key_kwargs(harness.server, harness.provider.api_key)
                    if harness.server is not None else {})
            probe = probe_window(
                harness.provider.base_url, budget_model, harness.provider.provider_type, **_key)
            served, trained = probe.served, probe.trained
            server_default = probe.sampling
            fits, trained = _doctor_fit(harness, served, trained)
            console.print(
                f"{_INFO}  Window: served {fmt_count(served)} \u00b7 trained {fmt_count(trained)} \u00b7 fits {fmt_count(fits)}")

            # The effective budget (#137) was resolved above, before the served-window lookup,
            # so both halves of this check speak about the SAME model.
            if served and cfg_ctx:
                reserve = response_reserve(served)
                # Name the value actually checked — a pinned number and the scalar are different
                # settings, and the fix for each lives in a different place.
                attr = f" (pinned for {_safe(pinned_for)})" if pinned_for else ""
                if cfg_ctx > served:
                    # The same three conditions under which `start` fits the budget to the
                    # served window for the session (#127) — and the window it fits to is the
                    # served window itself, not served-minus-reserve (#145). Doctor says what
                    # start will do; a different number here was a stale prediction.
                    from localharness.cli.start_cmd import MIN_CONFIGURABLE_CONTEXT_TOKENS
                    from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS
                    auto_fit = (cfg_ctx == DEFAULT_MAX_CONTEXT_TOKENS
                                and served >= MIN_CONFIGURABLE_CONTEXT_TOKENS
                                and response_reserve(served) > 0)
                    if auto_fit:
                        console.print(
                            f"{_INFO}  Context budget is the factory default ({cfg_ctx:,}), above "
                            f"the served window {served:,} — `start` fits it to {served:,} for the "
                            f"session. To pin it, set context.max_context_tokens: {served}."
                        )
                    else:
                        console.print(
                            f"{_FAIL} Context budget {cfg_ctx:,}{attr} EXCEEDS served window "
                            f"{served:,} — a long turn would 400 at the provider input cap, so "
                            f"`start` refuses to run. Set context.max_context_tokens ≤ {served:,}, "
                            f"or raise the window at the server."
                        )
                        failures.append("context-budget-too-high")
                elif cfg_ctx < (served - reserve) * (1 - harness.autosense.notify_ratio):
                    fix = (
                        f"Raise context.model_context_overrides['{pinned_for}']"
                        if pinned_for
                        else "Run 'localharness init' to refit"
                    )
                    console.print(
                        f"{_FAIL} Context budget {cfg_ctx:,}{attr} is far BELOW served window "
                        f"{served:,} — wasting more than {harness.autosense.notify_ratio:.0%} of the window. {fix} "
                        f"(e.g. {served - reserve:,})."
                    )
                    failures.append("context-budget-too-low")
                else:
                    console.print(
                        f"{_PASS} Context budget {cfg_ctx:,}{attr} fits served window {served:,}"
                    )
            elif served is None:
                console.print(
                    f"{_INFO}  Served max_model_len not reported — can't reconcile context budget"
                )

            # 5c. Token-counting capability — ASK THE COUNTER, don't re-derive it.
            #
            # This block used to branch on `harness.provider.provider_type` and run its own
            # probe per runtime. That forked the truth: `TokenCounter` treats provider_type as a
            # HINT and probes both exact shapes, so it self-heals when the config has drifted
            # from the running server — doctor did not, and on a box whose config said
            # "llamacpp" while the server spoke vLLM it sent a llama.cpp-shaped body, got a
            # rejection, and reported "token accounting falls back to tiktoken cl100k" while the
            # counts were in fact EXACT. The tool people run for reassurance was the wrong one.
            #
            # So doctor now constructs the SAME counter the runtime uses and reports its
            # RESOLVED mode. One resolver, one answer, and the two can no longer disagree.
            if "model-not-found" in failures:
                # Cascade guard: the counter needs a served model name. With a stale one, every
                # downstream probe fails FOR THAT REASON and doctor invents a second, phantom
                # problem — a user then chases two issues that are one.
                console.print(
                    f"{_INFO}  Token counting: not checked — fix the model above first "
                    f"(the tokenizer probe needs a served model name)."
                )
            else:
                from localharness.agent.context import TokenCounter

                try:
                    _tc = TokenCounter(
                        base_url=harness.provider.base_url,
                        model=default_model,
                        provider_type=harness.provider.provider_type,
                        api_key=harness.provider.api_key,
                    )
                    _mode = _tc.mode
                except Exception as exc:
                    _mode = "off"
                    console.print(f"{_INFO}  Token counting: probe failed ({_safe(exc)})")

                if _mode in ("vllm", "llamacpp"):
                    console.print(
                        f"{_PASS} Token counting: exact — server-side /tokenize "
                        f"({_mode} contract)."
                    )
                    if _mode != harness.provider.provider_type:
                        # Not a failure: the counter already adapted. But the config is stale and
                        # anything else reading it (including a future doctor check) will be wrong.
                        console.print(
                            f"{_INFO}  config says provider_type={harness.provider.provider_type!r} "
                            f"but the server speaks {_mode!r} — counting adapted automatically; "
                            f"run `localharness init` to persist the real one."
                        )
                elif _mode == "exact_local":
                    console.print(
                        f"{_PASS} Token counting: exact — from the served model's own GGUF vocab "
                        f"(this runtime serves no /tokenize)."
                    )
                elif _mode == "approximate":
                    # Approximate is EXPECTED on runtimes that serve no tokenizer (Ollama, LM
                    # Studio) and a real FAULT on ones that should (vLLM, llama.cpp). That
                    # expectation is a property of the RUNNING server, so ask the endpoint
                    # resolver — never `harness.provider.provider_type`, which is the stale
                    # value this whole rewrite exists to stop trusting.
                    from localharness.cli.init_cmd import _identify_endpoint_provider

                    try:
                        _actual = _identify_endpoint_provider(harness.provider.base_url)
                    except Exception:
                        _actual = None
                    # #6: quantify it. "approximate" alone is not actionable; measured against a
                    # real Qwen tokenizer the cl100k estimator is ~0% off on English and JSON,
                    # -3.5% on code, and +141% on CJK. The error is content-shaped, not uniform.
                    _caveat = (
                        "Error is content-dependent: ~0% on English/JSON, ~4% on code, "
                        "but >100% on CJK, so context budgets can be badly wrong on non-Latin text."
                    )
                    if _actual in ("vllm", "llamacpp"):
                        console.print(
                            f"{_FAIL} Token counting: approximate (inflated cl100k) — this "
                            f"server should serve /tokenize but none answered. {_caveat}"
                        )
                        failures.append("tokenize-unreachable")
                    else:
                        console.print(
                            f"{_INFO}  Token counting: approximate (inflated cl100k) — this "
                            f"runtime serves no /tokenize and no local GGUF was usable. {_caveat}"
                        )
                else:
                    console.print(
                        f"{_FAIL} Token counting: no tokenizer resolved (mode={_mode!r})."
                    )
                    failures.append("tokenize-unreachable")

                # MESSAGE-LEVEL exactness. Content-level exact (above) is not the same as
                # whole-message exact: only a server that applies its own chat template makes
                # count_messages == usage.prompt_tokens. Each runtime exposes that differently —
                # vLLM via /tokenize messages-mode, llama.cpp via /apply-template — so the probe
                # stays runtime-specific. It is gated on the RESOLVED mode, never the configured
                # provider_type, which is the whole point of this rewrite.
                if _mode == "vllm":
                    try:
                        mt = httpx.post(
                            f"{root}/tokenize",
                            json={"model": default_model,
                                  "messages": [{"role": "user", "content": "x"}],
                                  "add_generation_prompt": True},
                            timeout=5.0,
                        )
                        msg_exact = mt.status_code == 200 and "count" in mt.json()
                    except Exception:
                        msg_exact = False
                    if msg_exact:
                        console.print(
                            f"{_PASS} Tokenizer endpoint reachable (/tokenize) — exact counts, "
                            f"message-level (chat template applied server-side)"
                        )
                    else:
                        console.print(
                            f"{_INFO}  /tokenize has no messages mode — whole-message counts use "
                            f"a summed estimate; upgrade vLLM for template-exact message counts."
                        )
                elif _mode == "llamacpp":
                    try:
                        at = httpx.post(
                            f"{root}/apply-template",
                            json={"messages": [{"role": "user", "content": "x"}],
                                  "model": default_model},
                            timeout=5.0,
                        )
                        msg_exact = at.status_code == 200 and isinstance(at.json().get("prompt"), str)
                    except Exception:
                        msg_exact = False
                    if msg_exact:
                        console.print(
                            f"{_PASS} Tokenizer endpoint reachable (/tokenize) — exact counts, "
                            f"message-level via /apply-template (llama.cpp)"
                        )
                    else:
                        console.print(
                            f"{_INFO}  /apply-template not served — whole-message counts use a "
                            f"summed estimate; upgrade llama.cpp for template-exact message counts."
                        )

            if harness.provider.provider_type == "llamacpp":
                # Slot-window check. llama-server may run several slots, but slot COUNT alone
                # proves nothing: with a unified KV cache (modern llama.cpp default) the slots
                # SHARE one cache and --ctx-size is not divided, so every request still sees the
                # full window. Keying on `total_slots > 1` therefore false-fired on healthy
                # servers — and contradicted the very number it printed ("~1/4 ... (131072
                # tokens/slot)" for a 131072 launch). /props reports the true per-request window,
                # so compare THAT to the budget and speak up only when a request genuinely
                # cannot hold it. Warn, never fail — a shared server may be deliberate.
                try:
                    props = httpx.get(f"{root}/props", timeout=5.0).json()
                    n_slots = int(props.get("total_slots") or 1)
                    slot_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
                    if n_slots > 1 and slot_ctx and cfg_ctx and int(slot_ctx) < cfg_ctx:
                        console.print(
                            f"{_INFO}  llama.cpp gives each request {int(slot_ctx):,} tokens "
                            f"across {n_slots} parallel slots — below the {cfg_ctx:,} context "
                            f"budget, so this server is dividing --ctx-size among its slots. "
                            f"LocalHarness is single-stream: relaunch llama-server with "
                            f"--parallel 1 so one slot owns the full window, then re-run "
                            f"'localharness init --force'."
                        )
                except Exception:
                    pass  # /props absent on older builds — the check is advisory only

                # AMD backend check (#144): llama.cpp's cmake quietly PREFERS Vulkan over
                # HIP/ROCm unless the build explicitly disables it, and -ngl offloads onto the
                # GPU either way — so a Vulkan build looks perfectly healthy while running the
                # slower, less-tested backend. Only checkable for a harness-MANAGED llama.cpp
                # server: we need the actual binary path, which an attach-only endpoint never
                # gives us. Advisory only (never fails) — a Vulkan build still works.
                if (
                    harness.server is not None
                    and RUNTIMES[harness.server.runtime].path_binary
                    and harness.server.binary
                ):
                    backends = _llama_server_linked_backends(harness.server.binary)
                    if (
                        backends is not None
                        and "vulkan" in backends
                        and "hip" not in backends
                        and _has_amd_gpu()
                    ):
                        console.print(
                            f"{_WARN} AMD GPU detected, but {_safe(harness.server.binary)} is linked "
                            f"against Vulkan, not HIP/ROCm — it will run, but on the slower, "
                            f"less-tested backend. Rebuild with -DGGML_HIP=ON -DGGML_VULKAN=OFF "
                            f"-DAMDGPU_TARGETS=<your gfx> (see docs/runtimes/llamacpp.md)."
                        )
        except TransportError as exc:
            console.print(f"{_FAIL} LLM endpoint unreachable: {_safe(base_url)}")
            console.print(f"       {_safe(exc)}")
            failures.append("llm-unreachable")
    else:
        console.print(f"  (skipped: no valid config)")

    if harness is not None:
        for row in (*_tuning_rows(cfg_path, harness), _strata_row(cfg_path, harness)):
            if row is not None:
                console.print(f"{_INFO}  " + escape(row), soft_wrap=True)
        from localharness.cli import autostart, session_autostart
        for row in (_sampling_row(harness, loader, root_agent, server_default), session_autostart.doctor_row(),
                    autostart.doctor_row(cfg_path), _models_row(cfg_path)):
            console.print(f"{_INFO}  " + escape(row), soft_wrap=True)

    # 6. Config directory writable
    if os.access(cfg_path, os.W_OK):
        console.print(f"{_PASS} Config directory writable")
    elif not cfg_path.exists():
        # A directory that does not exist is not an unwritable one, and `init` is what creates it.
        # Reported as a failure, this was doctor naming the SAME problem twice on an unconfigured
        # machine — "2 issue(s) found" for one missing install (D1).
        console.print(
            _INFO + "  " + escape(f"Config directory does not exist yet: {cfg_path}"),
            soft_wrap=True,
        )
    else:
        console.print(_FAIL + " " + escape(f"Config directory not writable: {cfg_path}"))
        failures.append("config-dir-not-writable")

    # 7. Agents directory
    agents_dir = cfg_path / "agents"
    # is_dir(), not exists() (E-M3): a FILE named `agents` passed the old check and reported
    # "exists" — and then every agent read through it fails with NotADirectoryError somewhere
    # else entirely. Doctor is the command that is supposed to find that.
    if agents_dir.is_dir():
        console.print(f"{_PASS} Agents directory exists")
        if fix and not os.access(agents_dir, os.W_OK):
            agents_dir.mkdir(parents=True, exist_ok=True)
    elif agents_dir.exists():
        console.print(
            _FAIL + " " + escape(f"Agents directory is not a directory: {agents_dir}"),
            soft_wrap=True,
        )
        console.print("       Move or delete that file — agents are read from a folder here.")
        failures.append("agents-dir-not-a-directory")
    else:
        if fix:
            agents_dir.mkdir(parents=True, exist_ok=True)
            console.print(f"{_PASS} Agents directory created")
        else:
            console.print(f"{_INFO}  Agents directory not found (run --fix or 'localharness init')")

    # 7b. This project's agents, when a workspace layer applies. Without it a workspace-only
    # project — scaffolded by `init --workspace`, filled by `agent create --project` — showed no
    # trace of the agents a session in this directory would actually load (D1).
    if workspace is not None:
        ws_agents = workspace / "agents"
        if ws_agents.is_dir():
            # Filtered off the ONE roster source, never re-globbed: a second discovery
            # implementation here is exactly the drift `agent list` was consolidated to remove
            # (#150 phase 38, and its invariant test).
            names = sorted(
                {p.stem for p in loader.agent_yaml_paths() if p.parent == ws_agents}
            )
            console.print(
                _PASS + " " + escape(f"Workspace agents: {ws_agents}")
                + f" ({len(names)} found)",
                soft_wrap=True,
            )
            if names:
                console.print(escape("       " + ", ".join(names)), soft_wrap=True)
        else:
            console.print(
                _INFO + "  " + escape(f"Workspace agents directory not found: {ws_agents}"),
                soft_wrap=True,
            )

    # 8. Tool call mode info
    if harness is not None:
        sfn = harness.provider.supports_function_calling
        if sfn is True:
            console.print(f"{_INFO}  Tool calling: native")
        elif sfn is False:
            console.print(f"{_INFO}  Tool calling: XML fallback")
        else:
            console.print(f"{_INFO}  Tool calling: unknown (run 'localharness init' to probe)")

    # 9. Web search dependency (builtin web_search tool needs ddgs)
    try:
        import ddgs  # noqa: F401
        console.print(f"{_PASS} Web search ready (ddgs installed)")
    except ImportError:
        console.print(f"{_FAIL} Web search unavailable: 'ddgs' not installed")
        console.print(f"       Run 'uv sync' to install it.")
        failures.append("ddgs-missing")

    _print_plugins(cfg_path, workspace, loader, failures, root_agent)
    return failures


def _summarize_and_exit(failures: list[str]) -> None:
    console.print()
    console.print(Rule())
    if failures:
        console.print(f"[bold red]{len(failures)} issue(s) found.[/bold red]")
        raise typer.Exit(code=1)
    else:
        console.print("[bold green]All checks passed.[/bold green]")
