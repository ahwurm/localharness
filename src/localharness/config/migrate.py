"""Additive, revision-stamped sync of shipped default deny patterns into an existing config.

The shared engine behind two surfaces:
  * `localharness config migrate` — explicit, with a `--dry-run` preview (cli/config_cmd.py).
  * `localharness start` — auto-applies on the first start after a package upgrade
    (cli/start_cmd.py._auto_migrate_deny_defaults).

Why a revision stamp instead of "add every missing default"? Because auto-apply on startup
must be SAFE. The stamp (`org.permissions.defaults_revision`) records which revision of the
shipped list the config was last synced to. The sync is gated on `stamped < current`, NOT on
"is any default missing" — so once a config reaches the current revision, a default the user
DELIBERATELY deleted is never re-added. Removal-respect is the whole reason it can run
unattended. `init` stamps fresh configs at the current revision, so a new install is never
touched and any later removal is respected from day one.

Additive only, with one deliberate exception: existing entries are never removed or reordered,
and no key other than `org.permissions.{deny_patterns,defaults_revision}` is touched — except
`org.permissions.allow_patterns`, which v0.14 REMOVED and which every pre-v0.14 `init` wrote as
`allow_patterns: []`. A config carrying it cannot load at all, so migrate deletes the key; this
is the documented repair path, and it has to be able to repair the thing that breaks. That
removal is also why the plan is not purely revision-gated: a config already stamped at the
current revision still gets a plan when the dead key is present.

The one other write is `server.bind_all` and `extra_endpoints[*].lifecycle.bind_all`: `true` into a
launched vLLM section that predates the setting (`_needs_bind_all`). Earlier releases launched
vLLM on every network interface and this one launches on 127.0.0.1 unless `bind_all`, so writing
`true` for an existing config is what keeps a server someone uses from another machine answering
after the upgrade (a stricter default reaches existing users only through a migration that
preserves their behaviour). It is not revision-gated and never moves the stamp: bumping the
revision would re-add deny defaults a user deleted. A plan that writes only this leaves `org`
exactly as it was.

The two halves stay separate, and that separation is load-bearing (review finding R10): when the
stamp is already current, the plan is the REMOVAL ALONE. Letting the dead key drag the "add every
missing shipped default" pass along with it would re-appear a default the user deliberately
deleted — the exact thing the revision gate exists to prevent — just because an unrelated key
happened to be in the same file.

The dead key is not only in config.yaml. Pre-v0.14 `write_agent` serialized `AgentConfig`
wholesale, so every `<config dir>/agents/<name>.yaml` (and every `divisions/<name>.yaml`) it ever
wrote carries `allow_patterns: []` too — files on the same permission cascade the merged config
reads (`loader._global_layer_permission`). Left alone, an empty one warns on EVERY load and a
populated one fails validation with no repair path at all, so migrate walks those files and
strips the same key, each with its own timestamped backup (:data:`SIDECAR_DIRS`).

The third write is the init-nulls step, under its OWN stamp (`org.permissions.init_nulls_revision`,
never `defaults_revision`): older `init` runs dumped three values as if the person had chosen them
(`max_actions: 100`, `max_tool_output_chars: 32000`, `tool_result_evict_threshold_chars: 8000`),
and those now default to "none, follow the window". While the stamp is below
`CURRENT_INIT_NULLS_REVISION` the step sets exactly those three values to null (an equality match
on a plain int: a hand-set 150 stays) in config.yaml and in every agent/division file, then moves
its own stamp. It never runs on content alone, never moves `defaults_revision` and never reads the
deny list, so a deny default the person deleted stays deleted, and it writes no key the machine
fingerprint covers. The stamp moves as soon as config.yaml is written, whether or not every agent
file could be: one that could not is recorded by name in :data:`INIT_NULLS_PENDING_FILE`, and only
the files listed there are retried (CR-30). Holding the stamp back instead would re-run the
equality match over config.yaml and every written file at every start, clearing a `100` the owner
had set by hand since. For the same reason, while config.yaml itself cannot be written (a read-only
file, a link into a read-only store) no agent file has init's values cleared either (SEC-01): the
stamp that would record it cannot land, so the next start would match that file again and clear a
`100` the owner had put back. The step runs whole on the first start that can write config.yaml.

Revision 2 of that step nulls the one more value `init` dumped: `org.default_temperature: 0.6`,
which was never applied and which the temperature rung would otherwise start applying. It is
keyed by revision and scope: a config stamped at N gets only the keys with a revision above N (so
nothing revision 1 cleared is cleared again, and a `max_actions: 100` the owner set after revision
1 stays), and the temperature key reaches only the `org:` section of config.yaml and of
`overrides.yaml` -- an agent or division file's own `temperature` is the person's.

The updated config is validated through the real HarnessConfig model before anything is
written — a migrate that writes an invalid config is worse than none.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from localharness.config.defaults import CURRENT_DEFAULTS_REVISION, CURRENT_INIT_NULLS_REVISION
from localharness.config.models import HarnessConfig, PermissionConfig
from localharness.config.overlay import atomic_write_text, refuse_unwritable, restrict_config_file
from localharness.config.plugin_sections import core_harness_view
from localharness.config.redact import secret_values, validation_text, yaml_problem, yaml_where
from localharness.core.private_files import touch_private

log = logging.getLogger(__name__)


# The backup file IS the durable record of a migration — no separate state is written, and its own
# filename carries the timestamp. Both halves are module-level constants because `doctor` reads
# them back (cli/doctor_cmd._print_migration_state): a name typed in two places is a name that
# drifts, and the drift would be SILENT — doctor's glob would simply stop matching and quietly
# print no backup line at all. Lexicographic order on this format is also chronological, which is
# what lets a reader sort the glob instead of stat-ing every file for its mtime.
BACKUP_STAMP_FORMAT = "%Y%m%d-%H%M%S"
BACKUP_INFIX = ".bak-"
"""What sits between a migrated file's name and its timestamp. One spelling for every file
migrate writes — config.yaml and the agent/division sidecars alike — so `BACKUP_PREFIX` below
and a sidecar's backup name cannot drift apart."""
BACKUP_PREFIX = "config.yaml" + BACKUP_INFIX

BACKUP_RETENTION = 5
"""How many timestamped backups of ONE file migrate keeps, newest first.

A backup is written on every migration and nothing ever removed one, so the count grew with the
number of releases a user had installed — eleven beside a single config.yaml on the machine this
was found on, each a full copy of a file that may carry `provider.api_key`. Unbounded copies of a
secret are their own exposure, and they bury the one backup a person actually wants to read.

Five, because a backup's whole job is the undo for a migration you have just noticed went wrong,
and the horizon for noticing is a session or two — not eleven releases. Deliberately generous
against that: it keeps every intermediate state of a user who upgrades several versions at once,
which is the case where the oldest copy is the one worth having.
"""


class MigrationError(Exception):
    """Config could not be read, parsed, or (post-merge) validated."""


class PartialMigrationError(MigrationError):
    """Some files could not be written; every other file was (WR-02, CR-20, CR-30).

    `failures` is each file not written with its error, in the order tried, and `failed` the first
    of them. `written` is every file rewritten, in order, and `backups` their backups. Every sidecar
    is attempted, and config.yaml is written with all its changes (the shipped deny defaults and
    the init-nulls stamp included) after them. A file migrate could read but not write, that the
    init-nulls step clears, is recorded in :data:`INIT_NULLS_PENDING_FILE`, so the next start or
    `config migrate` retries that file, and only that file: such a file is never skipped for good.
    A file migrate cannot read or parse is never in the plan at all (:func:`scan_sidecars`), so it
    is neither tried nor recorded (IN-32). An unwritable agent file never holds back config.yaml,
    and never re-arms the step for the files that were written. An unwritable config.yaml holds
    back the step's clearing of every agent file (SEC-01): its stamp cannot move, so no file is
    cleared that the next start would match again. `nulls_held` says so: a sidecar in `written`
    then had at most the dead key removed, none of init's values."""

    def __init__(self, failures: list[tuple[Path, OSError]], written: list[Path],
                 backups: list[Path], *, nulls_held: bool = False) -> None:
        self.nulls_held = nulls_held
        self.failures = tuple(failures)
        self.failed = failures[0][0]
        self.written = tuple(written)
        self.backups = tuple(backups)
        reasons = "; ".join(
            f"could not write {path}: {cause.strerror or str(cause) or type(cause).__name__}"
            for path, cause in failures)
        super().__init__(f"{reasons}; the files not written are tried again next time")


DEAD_KEY = "allow_patterns"
"""`org.permissions.allow_patterns`, removed in v0.14 (PRD §3.3). Named here because migrate is
the only writer allowed to delete a user's key, and the name it deletes should be readable at
the top of the file rather than quoted inline three times."""


SELF_CHECK_DROPPED = "agent.self_check dropped from config; the critics replace it"
"""The receipt line when a dropped `self_check` setting had `enabled: true`."""

TASK_FLOW_DROPPED = "task_flow.executor, explorer, flow_cap_minutes and revisions or panels entries for a removed stage dropped from config; the stage pipeline is gone"
"""The receipt line when a global file's retired task_flow entries were dropped."""
RETIRED_TASK_FLOW_KEYS = ("executor", "explorer", "flow_cap_minutes")


SIDECAR_DIRS: tuple[str, ...] = ("agents", "divisions")
"""The global config dir's per-agent and per-division files, which sit on the SAME permission
cascade as `org.permissions` (`loader._global_layer_permission`) and were written by the same
model serializer — so they carry the same dead key and need the same repair (review finding
R10). Named as a tuple rather than globbed from the dir because migrate must only ever rewrite
files whose shape it knows; a future sibling directory is opted in here, deliberately."""


INIT_NULL_KEYS: tuple[tuple[int, str, tuple[str, ...], "int | float"], ...] = (
    (1, "any", ("permissions", "budget", "max_actions"), 100),
    (1, "any", ("context", "max_tool_output_chars"), 32000),
    (1, "any", ("context", "tool_result_evict_threshold_chars"), 8000),
    (2, "org", ("default_temperature",), 0.6),
)
"""The values older `init` dumped as if chosen, each as (the revision that clears it, its scope,
the path relative to a section, the value init wrote). The scope is "org" (only the `org:` section
of config.yaml or overrides.yaml), "sidecar" (only an agent/division file's root) or "any" (both).
Constant keys and constant values: a typed equality match, so nothing a file contains can steer
which key the step touches."""

OVERRIDES_FILE = "overrides.yaml"
"""The global overlay beside config.yaml. A migration target for revision 2's key alone; its line in
:data:`INIT_NULLS_PENDING_FILE` is this bare name."""

INIT_NULLS_STAMP_CLAUSE = "; recorded org.permissions.init_nulls_revision in config.yaml (nothing of init's to clear there)"  # noqa: E501
"""The receipt clause when config.yaml is rewritten only to record the init-nulls stamp (IN-03): a
rewrite (one backup, one YAML round-trip) never goes unexplained."""

INIT_NULLS_CLAUSE = "; cleared init's max_actions: 100 and tool-output sizes — no action limit on a terminal, sizes follow the window"  # noqa: E501
"""The receipt clause for one rewritten file, verbatim; the caller appends the file's name."""

INIT_NULLS_TEMPERATURE_CLAUSE = "; org.default_temperature nulled (it was never applied; the model's own sampling now governs — set org.default_temperature: 0.6 to restore)"  # noqa: E501
"""The receipt clause when revision 2 nulls `org.default_temperature` in a file, verbatim; the
caller appends the file's name."""

_TEMPERATURE_PATHS = frozenset({"org.default_temperature", "default_temperature"})


def init_nulls_clauses(nulled: "tuple[str, ...]") -> str:
    """The receipt clause(s) for one rewritten file whose init-nulls step nulled `nulled`: revision
    1's :data:`INIT_NULLS_CLAUSE` when any of its keys is among them, then
    :data:`INIT_NULLS_TEMPERATURE_CLAUSE` when the temperature is. Empty when nothing was nulled."""
    out = ""
    if any(p not in _TEMPERATURE_PATHS for p in nulled):
        out += INIT_NULLS_CLAUSE
    if any(p in _TEMPERATURE_PATHS for p in nulled):
        out += INIT_NULLS_TEMPERATURE_CLAUSE
    return out


INIT_NULLS_PENDING_FILE = "init-nulls-pending.txt"
"""Beside config.yaml: the agent/division files the init-nulls step still owes, one
`<dir>/<name>.yaml` per line (CR-30), and the bare `overrides.yaml` for the overlay. Written when such a file could be read but not written (a
read-only file, a root-owned one, a read-only store link), removed once none is owed. The step's
stamp has moved by then, so config.yaml and every file written are never matched again: a `100`
the owner sets afterwards stays. Only a file listed here, under :data:`SIDECAR_DIRS`, is retried,
and only for exactly init's values."""


def _sidecar_name(path: Path) -> str:
    """`agents/<name>.yaml` — how a sidecar is named in :data:`INIT_NULLS_PENDING_FILE`; the global
    overlay is the bare :data:`OVERRIDES_FILE`."""
    if path.name == OVERRIDES_FILE and path.parent.name not in SIDECAR_DIRS:
        return OVERRIDES_FILE
    return f"{path.parent.name}/{path.name}"


def sidecar_label(path: Path) -> str:
    """How a receipt names a rewritten sidecar: `agents/x.yaml`, or `overrides.yaml`."""
    return _sidecar_name(path)


def read_init_nulls_pending(config_dir: Path) -> tuple[str, ...]:
    """The sidecars :data:`INIT_NULLS_PENDING_FILE` lists, sorted; empty when it is absent or
    unreadable (the files it named then keep init's values, the stricter direction)."""
    try:
        text = (Path(config_dir) / INIT_NULLS_PENDING_FILE).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ()
    return tuple(sorted({line.strip() for line in text.splitlines() if line.strip()}))


def write_init_nulls_pending(config_dir: Path, owed: "list[str] | tuple[str, ...]") -> None:
    """Record `owed` in :data:`INIT_NULLS_PENDING_FILE`, or remove the file when nothing is owed.
    Raises OSError when it cannot be written."""
    marker = Path(config_dir) / INIT_NULLS_PENDING_FILE
    names = sorted(set(owed))
    if names:
        atomic_write_text(marker, "".join(f"{n}\n" for n in names))
    else:
        marker.unlink(missing_ok=True)


def _init_nulls(section: dict, *, scope: str, since: int) -> tuple[dict, tuple[str, ...]]:
    """`section` with each :data:`INIT_NULL_KEYS` value that equals what init wrote set to None.

    `scope` is "org" (an `org:` section) or "sidecar" (an agent/division root); `since` is the
    revision the file's stamp already records, so only a key with a higher revision is considered
    and nothing an earlier revision cleared is cleared twice. Returns (the copy, the dotted paths
    nulled). Pure: the input is never mutated and no section is created. A match is
    `type(leaf) is type(value) and leaf == value`, so a bool is never an int, an int is never 0.6,
    a string is never a number, and a different number is the person's: left as it is."""
    out = dict(section)
    nulled: list[str] = []
    for revision, key_scope, path, value in INIT_NULL_KEYS:
        if revision <= since or key_scope not in ("any", scope):
            continue
        node: object = out
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        leaf = node.get(path[-1]) if isinstance(node, dict) else None
        if type(leaf) is not type(value) or leaf != value:
            continue
        parent = out
        for key in path[:-1]:  # copy down the path so the original nested mappings stay untouched
            parent[key] = dict(parent[key])
            parent = parent[key]
        parent[path[-1]] = None
        nulled.append(".".join(path))
    return out, tuple(nulled)


def _init_nulls_stamp(data: dict) -> int:
    """`org.permissions.init_nulls_revision` as a plain int, else 0: the revisions already run."""
    org = data.get("org") if isinstance(data.get("org"), dict) else {}
    perms = org.get("permissions") if isinstance(org.get("permissions"), dict) else {}
    stamped = perms.get("init_nulls_revision")
    return stamped if type(stamped) is int else 0


def _init_nulls_due(data: dict) -> bool:
    """True while `org.permissions.init_nulls_revision` (a plain int, else 0) is below the current
    revision. The only trigger for the step: content alone never runs it."""
    return _init_nulls_stamp(data) < CURRENT_INIT_NULLS_REVISION


@dataclass(frozen=True)
class SidecarPlan:
    """One agent/division file needing the dead key stripped, init's values nulled, or both.

    `removed` is the entries deleted (`[]` for the empty value pre-v0.14 `write_agent` wrote), or
    None when the file carries no dead key. `nulled` names the init values set to null, at the
    file's own paths. `updated` is the file's whole mapping with both applied, ready to write:
    ONE plan, one write and one backup per file, because the backup name is stamped to the second
    and a second write would overwrite the first backup with already-rewritten bytes.

    `stripped` is the mapping with the dead key, `self_check` and the retired `task_flow` entries
    removed and nothing else (None when the file has none of them): what is written when the
    init-nulls step is held back (SEC-01, :func:`apply`). `self_check` is None when the file had no
    such setting, else whether it was enabled. `task_flow` names the retired `task_flow` entries
    dropped, empty when there were none."""

    path: Path
    removed: Optional[list]
    updated: dict
    nulled: tuple[str, ...] = ()
    stripped: Optional[dict] = None
    self_check: Optional[bool] = None
    task_flow: tuple[str, ...] = ()


@dataclass(frozen=True)
class MigrationPlan:
    """A pending sync. `added` may be empty (config already has every default but is below the
    current revision — the stamp still advances). `removed_allow_patterns` is None when the dead
    `allow_patterns` key is absent, and otherwise the entries deleted (`[]` for the empty value
    every pre-v0.14 `init` wrote). `updated` is the full config dict with the deny list, the
    stamp and the removal applied, ready to validate and write. `sidecars` are the agent/division
    files needing the same key removed — they can be the ONLY reason a plan exists, which is why
    `config_unchanged` is asked before config.yaml is rewritten."""

    added: list[str]
    from_revision: int
    to_revision: int
    updated: dict
    removed_allow_patterns: Optional[list] = None
    sidecars: tuple[SidecarPlan, ...] = ()
    bind_all_paths: tuple[str, ...] = ()
    """Each launched vLLM section given `bind_all: true` (`"server"`,
    `"extra_endpoints[0].lifecycle"`, …) — see `_needs_bind_all`."""
    nulled: tuple[str, ...] = ()
    """The `org.` paths the init-nulls step set to null in config.yaml (may be empty)."""
    init_nulls_due: bool = False
    """The init-nulls stamp is below current, so config.yaml is rewritten (at least the stamp)."""
    init_nulls_owed: tuple[str, ...] = ()
    """With the stamp current: the sidecars :data:`INIT_NULLS_PENDING_FILE` still lists. Only these
    are matched for init's values, and the list is rewritten after the attempt (CR-30)."""

    @property
    def defaults_unchanged(self) -> bool:
        """True when the deny-defaults half needs nothing: no pattern added, no dead key, the stamp
        already current."""
        return (
            not self.added
            and self.removed_allow_patterns is None
            and self.from_revision >= self.to_revision
        )

    @property
    def config_unchanged(self) -> bool:
        """True when config.yaml itself needs nothing — the plan exists only for the sidecars.

        Rewriting an untouched file would still cost the user a backup and a YAML round-trip
        (comments and key order are not preserved), so the writer skips it."""
        return self.defaults_unchanged and not self.bind_all_paths and not self.init_nulls_due


def _drop_self_check(section: object) -> tuple[object, Optional[bool]]:
    """`section` without its `self_check` key, and whether that setting was enabled (None: it had none)."""
    if not isinstance(section, dict) or "self_check" not in section:
        return section, None
    old = section["self_check"]
    kept = {k: v for k, v in section.items() if k != "self_check"}
    return kept, isinstance(old, dict) and old.get("enabled") is True


def _drop_retired_task_flow(section: object) -> tuple[object, tuple[str, ...]]:
    """`section` without the `task_flow` entries the stage pipeline used, and their dotted names."""
    from localharness.orchestrator.task_flow.limits import FLOORS, LIMITS

    flow = section.get("task_flow") if isinstance(section, dict) else None
    if not isinstance(flow, dict):
        return section, ()
    live = {"revisions": lambda k: f"revisions.{k}" in LIMITS, "panels": lambda k: k in FLOORS}
    kept: dict = {}
    dropped: list[str] = []
    for key, value in flow.items():
        if key in RETIRED_TASK_FLOW_KEYS:
            dropped.append(f"task_flow.{key}")
        elif key in live and isinstance(value, dict):
            kept[key] = {k: v for k, v in value.items() if live[key](k)}
            dropped += [f"task_flow.{key}.{k}" for k in value if not live[key](k)]
        else:
            kept[key] = value
    return ({**section, "task_flow": kept}, tuple(dropped)) if dropped else (section, ())


def scan_sidecars(config_dir: Path, *, init_nulls_due: bool = False,
                  init_nulls_owed: "tuple[str, ...]" = (),
                  init_nulls_since: int = 0) -> list[SidecarPlan]:
    """Every `agents/*.yaml` and `divisions/*.yaml` under `config_dir` still carrying the dead key,
    and, when `init_nulls_due` (or for a file named in `init_nulls_owed`), carrying any of init's
    three values.

    Read-only and forgiving: a file that will not parse, or that is not a mapping, is left alone
    rather than rewritten — migrate edits keys it understands, and a file it cannot read is
    not a file it can safely edit. Such a file is not recorded as owed either (IN-32): once the
    step's stamp has moved, a file that later becomes readable keeps init's values, the stricter
    direction (a cap stays), until the owner clears them. Sorted so the CLI's listing (and its
    backups) are in a stable order. Nothing outside the global config dir is ever considered
    (review finding R10). `init_nulls_since` is the revision config.yaml's stamp already records:
    a due file is matched only for keys above it; a file named in `init_nulls_owed` (a write that
    failed earlier, listed in the pending file, whether or not a newer revision is due now) is
    matched from 0, because a sidecar only ever carries revision 1's keys."""
    found: list[SidecarPlan] = []
    for name in SIDECAR_DIRS:
        for path in sorted((config_dir / name).glob("*.yaml")):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, yaml.YAMLError):
                continue
            if not isinstance(data, dict):
                continue
            perms = data.get("permissions")
            updated = dict(data)
            removed: Optional[list] = None
            if isinstance(perms, dict) and DEAD_KEY in perms:
                updated_perms = dict(perms)
                dead = updated_perms.pop(DEAD_KEY)
                updated["permissions"] = updated_perms
                removed = list(dead) if isinstance(dead, list) else []
            self_check = None
            retired: tuple[str, ...] = ()
            if name == "agents":
                updated, self_check = _drop_self_check(updated)
                updated, retired = _drop_retired_task_flow(updated)
            stripped = updated if removed is not None or self_check is not None or retired else None  # _init_nulls never mutates it
            nulled: tuple[str, ...] = ()
            if init_nulls_due or _sidecar_name(path) in init_nulls_owed:
                owed_file = _sidecar_name(path) in init_nulls_owed
                updated, nulled = _init_nulls(
                    updated, scope="sidecar", since=0 if owed_file else init_nulls_since)
            if removed is None and not nulled and self_check is None and not retired:
                continue
            found.append(SidecarPlan(path, removed, updated, nulled, stripped, self_check, retired))
    return found


def scan_overrides(config_dir: Path, *, since: int, owed: bool) -> Optional[SidecarPlan]:
    """The global `overrides.yaml` as a plan when its `org:` section carries revision 2's dumped
    `default_temperature: 0.6` or its `agent:` section carries `self_check` or its `task_flow`
    carries a retired entry, else None (absent,
    unparsable, not a mapping, neither).

    `since` is the revision config.yaml's stamp records; `owed` says the file is listed in
    :data:`INIT_NULLS_PENDING_FILE` (the stamp is current and a previous write failed), when it is
    matched from 0. Either way the overlay was never a target of revision 1, so a hand-set
    `max_actions: 100` in it is not touched: only keys of revision 2 or later are considered.
    Read-only; the write is `apply`'s, with the same backup recipe as every sidecar."""
    path = Path(config_dir) / OVERRIDES_FILE
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    agent, self_check = _drop_self_check(data.get("agent") if isinstance(data, dict) else None)
    agent, retired = _drop_retired_task_flow(agent)
    if self_check is not None or retired:
        data = {**data, "agent": agent}
    updated, paths = null_overlay_org(data, since=0 if owed else since)
    if not paths and self_check is None and not retired:
        return None
    return SidecarPlan(path, None, updated, paths, data if self_check is not None or retired else None,
                       self_check, retired)


def null_overlay_org(data: object, *, since: int) -> tuple[object, tuple[str, ...]]:
    """An overrides.yaml mapping with the init values of revision 2 or later in its `org:` section set
    to None (`_init_nulls`, scope "org", above `since` and never revision 1's keys: the overlay was
    never their target). Returns (the copy, the `org.` paths nulled); `data` itself, and `()`, when
    nothing matched or it is not a mapping with an `org:` mapping. Pure."""
    org = data.get("org") if isinstance(data, dict) else None
    if not isinstance(org, dict):
        return data, ()
    new_org, paths = _init_nulls(org, scope="org", since=max(since, 1))
    if not paths:
        return data, ()
    return {**data, "org": new_org}, tuple(f"org.{p}" for p in paths)


def clear_sidecars_before_restamp(
        config_dir: Path) -> tuple[list[tuple[Path, Path]], list[tuple[Path, OSError]]]:
    """Run the init-nulls step over the agent/division files ahead of a re-init (IN-04).

    `init` writes config.yaml with `init_nulls_revision` current, and that one stamp also gates the
    sidecar walk. Re-initialising a directory whose config.yaml is still below it (or is missing,
    or does not parse) would therefore leave older `agents/*.yaml` carrying init's values for good.
    So, before the re-init writes its stamp, each such file has exactly init's values cleared
    (`_init_nulls`; nothing else, the dead key included, is touched), with its own backup and the
    same atomic write as the migration.

    Returns `(rewritten, unwritten)`: `(file, backup)` for each file rewritten, and `(file, error)`
    for each file that could not be written (a read-only, root-owned or read-only-store file). A
    file that fails is passed over, never a crash of `init` (WR-21), and is recorded in
    :data:`INIT_NULLS_PENDING_FILE`, so `init` still writes its stamp as current (D-25) and the
    start-time migration retries that file alone (CR-30). Both are empty, and the pending file is
    left as it is, when config.yaml's stamp is already current, because the step has run.

    The global `overrides.yaml` gets the same pass for the revisions above config.yaml's old stamp
    (WR-07): after the re-init its stamp is current, so no later migration would null the
    `org.default_temperature: 0.6` an older harness dumped there. Same backup, same receipt, and a
    file that cannot be written is owed as the bare `overrides.yaml`, as `apply` records it."""
    config_file = config_dir / "config.yaml"
    data = None
    if config_file.exists():
        try:
            data = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            data = None
        if isinstance(data, dict) and not _init_nulls_due(data):
            return [], []
    since = _init_nulls_stamp(data) if isinstance(data, dict) else 0
    written: list[tuple[Path, Path]] = []
    unwritten: list[tuple[Path, OSError]] = []
    for sidecar in scan_sidecars(config_dir, init_nulls_due=True):
        if not sidecar.nulled:
            continue
        try:
            original = sidecar.path.read_bytes()
            updated, _ = _init_nulls(
                yaml.safe_load(original.decode("utf-8")), scope="sidecar", since=0)
            written.append((sidecar.path, _write_with_backup(sidecar.path, original, updated)))
        except OSError as exc:
            unwritten.append((sidecar.path, exc))
    if scan_overrides(config_dir, since=since, owed=False) is not None:
        overlay = Path(config_dir) / OVERRIDES_FILE
        try:
            original = overlay.read_bytes()
            updated, _ = null_overlay_org(yaml.safe_load(original.decode("utf-8")), since=since)
            written.append((overlay, _write_with_backup(overlay, original, updated)))
        except OSError as exc:
            unwritten.append((overlay, exc))
    try:
        write_init_nulls_pending(config_dir, [_sidecar_name(p) for p, _ in unwritten])
    except OSError:  # the files then keep init's values: the stricter direction, never a crash
        log.warning("could not record the files still owed in %s",
                    config_dir / INIT_NULLS_PENDING_FILE, exc_info=True)
    return written, unwritten


def _needs_bind_all(data: dict) -> tuple[str, ...]:
    """Where a config written before `server.bind_all` existed launches a vLLM server: the server
    section and each extra endpoint's lifecycle with runtime vllm (the default) and no bind_all key.
    0.16 launched those on every interface; the migration writes bind_all: true so an upgrade never
    takes a server off the network someone relies on. A key already present (true or false) is the
    user's and is never touched. A section written by hand after the upgrade without the key looks
    exactly like a 0.16 one and is migrated the same way — accepted (orchestrator ruling R19): the
    receipt and doctor's row say how to keep the server on this machine."""
    from localharness.provider.runtimes import row_of

    def binds_every_interface(spec: object) -> bool:
        row = row_of(spec.get("runtime", "vllm")) if isinstance(spec, dict) else None
        return row is not None and row.exposed_by_default and "bind_all" not in spec

    endpoints = data.get("extra_endpoints") if isinstance(data.get("extra_endpoints"), list) else []
    return (*(("server",) if binds_every_interface(data.get("server")) else ()),
            *(f"extra_endpoints[{i}].lifecycle" for i, ep in enumerate(endpoints)
              if isinstance(ep, dict) and binds_every_interface(ep.get("lifecycle"))))


def plan(data: dict, sidecars: tuple[SidecarPlan, ...] = (), *,
         init_nulls_owed: tuple[str, ...] = ()) -> Optional[MigrationPlan]:
    """Return a MigrationPlan if `data` (or any sidecar file) needs work, else None.

    Work means below the current defaults revision, still carrying the removed
    `org.permissions.allow_patterns` key, or an agent/division file carrying that key. The
    second and third clauses are not decoration: a file with that key fails validation outright
    (or warns on every load when empty), so the repair has to reach it even when the revision
    stamp is already current. Independently of all three, a launched vLLM section with no
    `bind_all` gets `bind_all: true` (`_needs_bind_all`); on its own that leaves `org` untouched.

    When the stamp IS current the plan is the removal alone — `added` stays empty. That is the
    removal-respect path: a stamped-current config is never inspected for missing defaults, so
    anything the user deleted stays deleted, and repairing the dead key never smuggles it back
    (review finding R10).

    The init-nulls step is a third, separate reason for a plan: while
    `org.permissions.init_nulls_revision` is below the current value, the three values init
    dumped are nulled (`_init_nulls`) and that stamp is written, even when none matched. It reads
    neither `defaults_revision` nor the deny list, so it can never re-add a deleted default. With
    the stamp current, `init_nulls_owed` (the sidecars :data:`INIT_NULLS_PENDING_FILE` lists) is a
    plan on its own, so the list is rewritten; config.yaml is never matched again (CR-30).

    None = nothing to do.
    """
    org = data.get("org") if isinstance(data.get("org"), dict) else {}
    perms = org.get("permissions") if isinstance(org.get("permissions"), dict) else {}
    stamped = perms.get("defaults_revision")
    stamped = stamped if isinstance(stamped, int) else 0
    has_dead_key = DEAD_KEY in perms
    at_current = stamped >= CURRENT_DEFAULTS_REVISION
    bind_all_paths = _needs_bind_all(data)
    nulls_due = _init_nulls_due(data)
    owed = () if nulls_due else tuple(init_nulls_owed)
    if (at_current and not has_dead_key and not sidecars and not bind_all_paths and not nulls_due
            and not owed):
        return None

    user_deny = perms.get("deny_patterns")
    user_deny = list(user_deny) if isinstance(user_deny, list) else []
    added = [] if at_current else [
        p for p in PermissionConfig().deny_patterns if p not in user_deny
    ]

    updated = dict(data)
    removed = None
    if not at_current or has_dead_key:  # the deny half; a stamped config is otherwise not rewritten
        updated_org = dict(org)
        updated_perms = dict(perms)
        if has_dead_key:
            dead = updated_perms.pop(DEAD_KEY)
            removed = list(dead) if isinstance(dead, list) else []
        updated_perms["deny_patterns"] = [*user_deny, *added]
        updated_perms["defaults_revision"] = CURRENT_DEFAULTS_REVISION
        updated_org["permissions"] = updated_perms
        updated["org"] = updated_org
    nulled: tuple[str, ...] = ()
    if nulls_due:  # its own stamp; the deny half above and `defaults_revision` are never consulted
        current_org = updated["org"] if isinstance(updated.get("org"), dict) else org
        new_org, paths = _init_nulls(current_org, scope="org", since=_init_nulls_stamp(data))
        new_perms = dict(new_org["permissions"]) if isinstance(new_org.get("permissions"), dict) else {}
        new_perms["init_nulls_revision"] = CURRENT_INIT_NULLS_REVISION
        new_org["permissions"] = new_perms
        updated["org"] = new_org
        nulled = tuple(f"org.{p}" for p in paths)
    if "server" in bind_all_paths:
        updated["server"] = {**data["server"], "bind_all": True}
    if any(p != "server" for p in bind_all_paths):
        updated["extra_endpoints"] = [
            {**ep, "lifecycle": {**ep["lifecycle"], "bind_all": True}}
            if f"extra_endpoints[{i}].lifecycle" in bind_all_paths else ep
            for i, ep in enumerate(data["extra_endpoints"])
        ]
    return MigrationPlan(
        added, stamped, CURRENT_DEFAULTS_REVISION, updated, removed, tuple(sidecars),
        bind_all_paths=bind_all_paths, nulled=nulled, init_nulls_due=nulls_due,
        init_nulls_owed=owed,
    )


def load_plan(config_file: Path) -> tuple[bytes, Optional[MigrationPlan]]:
    """Read + parse config_file and compute its migration plan, sidecar files included.

    Returns (original_bytes, plan). Raises MigrationError on a missing/unparseable/non-mapping
    config so callers can present a clear failure.
    """
    if not config_file.exists():
        raise MigrationError(
            f"No config found at {config_file} — run 'localharness init' first."
        )
    original = config_file.read_bytes()
    try:
        data = yaml.safe_load(original.decode("utf-8"))
    except yaml.YAMLError as exc:
        # file, line and column, never the parser's snippet of the line (R16); not chained either
        line, column = yaml_where(exc)
        raise MigrationError(f"Could not parse {config_file}:{line}:{column}: {yaml_problem(exc)}") from None
    if not isinstance(data, dict):
        raise MigrationError(f"{config_file} is not a valid config mapping.")
    due = _init_nulls_due(data)
    listed = read_init_nulls_pending(config_file.parent)
    owed = () if due else listed
    since = _init_nulls_stamp(data)
    sidecars = scan_sidecars(config_file.parent, init_nulls_due=due, init_nulls_owed=listed,
                             init_nulls_since=since)
    overrides = scan_overrides(config_file.parent, since=since, owed=OVERRIDES_FILE in listed)
    if overrides is not None:
        sidecars.append(overrides)
    return original, plan(data, tuple(sidecars), init_nulls_owed=owed)


def apply(config_file: Path, original: bytes, migration: MigrationPlan) -> list[Path]:
    """Write the plan: every sidecar file, then config.yaml (when it changed), each backed up
    first.

    Returns the backup paths in write order. Raises MigrationError if the updated config fails
    validation (nothing is written in that case), and PartialMigrationError, after every file has
    been tried, when any could not be written.

    A file that cannot be written holds back nothing (CR-20, CR-30). Every sidecar is attempted.
    Each one the init-nulls step clears that failed is then recorded in
    :data:`INIT_NULLS_PENDING_FILE` (removed once none is owed), and config.yaml goes last with all
    its changes — the shipped deny defaults, the dead key's removal, `bind_all`, its own init
    values and `init_nulls_revision` moved to current. The stamp is never held back: while it is
    due the step matches on content, so holding it would clear a `100` the owner set by hand in
    config.yaml or a written file at every later start. A recorded file is retried alone, and a
    file that keeps failing costs config.yaml no rewrite and no backup per start. The other
    sidecar repair, the dead key, is found on content alone and needs no record.

    The one exception runs the other way (SEC-01): while the stamp is due and config.yaml itself
    cannot be written, no sidecar has init's values cleared. The stamp could not move, so a cleared
    file would be matched again at the next start and a `100` the owner put back would be cleared a
    second time. Such a file gets the dead key's removal alone, or is not written at all; config.yaml
    is still tried (and its failure raised), and the step runs whole once config.yaml is writable.

    The sidecars are NOT model-validated: migrate is the only repair path for a file that cannot
    load, so refusing to delete the fatal key because something ELSE in the file is invalid would
    leave the user with no way out at all. The one key removed is fatal by definition, and the
    original bytes are kept in the backup beside it.
    """
    backups: list[Path] = []
    if not migration.config_unchanged:
        try:
            # plugin sections are validated by their plugins (ENAB-01); unknown keys are rejected at load
            HarnessConfig.model_validate(core_harness_view(migration.updated))
        except Exception as exc:
            # Location and message only, scrubbed: pydantic's own text carries the input, the whole
            # config with any key in it (R16); `from None` keeps it out of a traceback too.
            why = validation_text(exc, secret_values(HarnessConfig, migration.updated))
            raise MigrationError(f"migrated config fails validation: {why}") from None
    written: list[Path] = []
    failures: list[tuple[Path, OSError]] = []
    owed: list[str] = []
    hold_nulls = False  # SEC-01: no sidecar is cleared while the stamp recording it cannot land
    if migration.init_nulls_due:
        try:
            refuse_unwritable(config_file)
        except OSError:
            hold_nulls = True
    for sidecar in migration.sidecars:
        updated = sidecar.updated
        if hold_nulls and sidecar.nulled:
            if sidecar.stripped is None:
                continue  # nothing but init's values to write: the run that can stamp clears them
            updated = sidecar.stripped
        try:
            backups.append(
                _write_with_backup(sidecar.path, sidecar.path.read_bytes(), updated)
            )
        except OSError as exc:
            failures.append((sidecar.path, exc))
            if sidecar.nulled and not hold_nulls:
                owed.append(_sidecar_name(sidecar.path))
            continue
        written.append(sidecar.path)
    if (migration.init_nulls_due and not hold_nulls) or migration.init_nulls_owed:
        # Before config.yaml: its stamp is only ever current with the files owed on record.
        try:
            write_init_nulls_pending(config_file.parent, owed)
        except OSError as exc:  # those files then keep init's values (the stricter direction)
            failures.append((config_file.parent / INIT_NULLS_PENDING_FILE, exc))
    if not migration.config_unchanged:
        try:
            backups.append(_write_with_backup(config_file, original, migration.updated))
            written.append(config_file)
        except OSError as exc:
            failures.append((config_file, exc))
    if failures:
        raise PartialMigrationError(failures, written, backups, nulls_held=hold_nulls)
    return backups


class _TextDumper(yaml.SafeDumper):
    pass


_TextDumper.add_representer(str, lambda dumper, text: dumper.represent_scalar(
    "tag:yaml.org,2002:str", text, style="|" if "\n" in text else None))


def _dump(data: dict) -> str:
    """`data` with its text as written and multi-line text as a block, if that loads back to `data`."""
    escaped = yaml.safe_dump(data, default_flow_style=False, sort_keys=False)
    try:
        kind = yaml.dump(data, Dumper=_TextDumper, default_flow_style=False, sort_keys=False, allow_unicode=True)
        back = yaml.safe_load(kind)
        return kind if back == data and repr(back) == repr(data) else escaped  # == ignores key order
    except Exception:
        return escaped


def _write_with_backup(path: Path, original: bytes, updated: dict) -> Path:
    """Timestamped backup of `original` beside `path`, then `updated` dumped over `path`.

    Both files get `CONFIG_FILE_MODE`: the backup is a byte-for-byte copy of a config.yaml that
    may carry `provider.api_key`, so leaving IT at the umask default would hand out the secret the
    rewritten file no longer exposes. Older backups of this same file are pruned afterwards
    (:data:`BACKUP_RETENTION`). The rewrite is atomic (`overlay.atomic_write_text`): a crash,
    Ctrl-C or a full disk leaves the old file or the new one, never a truncated one (WR-01).

    A file that will be refused is refused BEFORE its backup exists, and a backup made for a write
    that then fails is removed again: the atomic write left the original whole, so that copy is no
    undo for anything, and a file that keeps failing (a read-only agent file is retried on every
    start) would otherwise gain one stray copy per attempt, which pruning never reaches (WR-20).
    """
    refuse_unwritable(path)
    stamp = datetime.now().strftime(BACKUP_STAMP_FORMAT)
    backup = path.with_name(f"{path.name}{BACKUP_INFIX}{stamp}")
    made = not backup.exists()  # a backup of the same second from an earlier write is never removed
    try:
        touch_private(backup)
        backup.write_bytes(original)
        restrict_config_file(backup)
        atomic_write_text(path, _dump(updated), refuse_read_only=True, follow_links=True)
    except BaseException:
        if made:
            backup.unlink(missing_ok=True)
        raise
    restrict_config_file(path)
    _prune_backups(path, keep=backup)
    return backup


def _prune_backups(path: Path, *, keep: Path) -> None:
    """Delete all but the newest :data:`BACKUP_RETENTION` backups of `path`. Best effort.

    Scoped as tightly as deleting files in a user's config directory deserves. A candidate must
    be a FILE, sit in the same directory, and be named exactly `<path.name>.bak-<stamp>` where
    `<stamp>` parses under :data:`BACKUP_STAMP_FORMAT` — so a hand-kept `config.yaml.bak-before-
    the-upgrade` is not one of ours and is never touched, and neither is a backup of a DIFFERENT
    file in the same folder. The backup just written is excluded explicitly as well as by age:
    the undo for the migration that is happening right now is the one copy that must survive
    whatever the retention number says.

    Lexicographic order on `BACKUP_STAMP_FORMAT` is chronological (that is why the format is
    zero-padded and big-endian), so the name is the sort key and no file needs stat-ing.

    A failed unlink is logged and shrugged off: migrate's job is the config rewrite, which has
    already succeeded by the time this runs, and a read-only leftover must not turn a successful
    migration into a failed one.
    """
    prefix = f"{path.name}{BACKUP_INFIX}"
    ours: list[Path] = []
    for sibling in path.parent.glob(f"{prefix}*"):
        if not sibling.is_file():
            continue
        try:
            datetime.strptime(sibling.name[len(prefix):], BACKUP_STAMP_FORMAT)
        except ValueError:
            continue  # not a backup this module wrote — leave it alone
        ours.append(sibling)

    for stale in sorted(ours, key=lambda p: p.name)[:-BACKUP_RETENTION]:
        if stale == keep:
            continue
        try:
            stale.unlink()
        except OSError:
            log.debug("could not prune stale config backup %s", stale, exc_info=True)
