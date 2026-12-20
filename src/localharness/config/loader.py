"""ConfigLoader: YAML parse, validate, inheritance resolve, write."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import reprlib as repr_lib
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Callable, Collection, Literal, Mapping, NamedTuple, Optional, get_args

import yaml
from pydantic import BaseModel, SecretStr, TypeAdapter, ValidationError

from localharness.agent.gate_types import DEFAULT_MODE, MODE_STRICTNESS, GateSettings

from .models import (
    ASK_TO_GATE_FIELD,
    LEGACY_MODE_ALIASES,
    AgentConfig,
    BudgetConfig,
    ChildBudget,
    ChildrenBudgetConfig,
    ContextConfig,
    DivisionConfig,
    HarnessConfig,
    OrgConfig,
    PermissionConfig,
    is_segment,
)
from localharness.config.overlay import (
    deep_merge,
    load_overlay,
    _resolve_user_overlay_path,
)
from localharness.config.paths import resolve_config_dir
from localharness.config.project_records import Notice, notice_value
from localharness.config.redact import (
    SECRET_MASK, at_secret, scrub, secret_paths, secret_values, yaml_problem, yaml_where,
)
from localharness.config.plugin_sections import (
    CORE_AGENT_KEYS, CORE_HARNESS_KEYS, split_plugin_keys, unowned_hint,
)
from localharness.config.migrate import RETIRED_TASK_FLOW_KEYS

log = logging.getLogger(__name__)

RETIRED_KEY_HINT = ("retired with the stage pipeline; delete it, or make the file writable and run "
                    "'localharness config migrate'")


def _narrowing_notice(subject: str, file: Any, value: Any, text: str) -> Notice:
    """One narrowing as a Notice. A rejected value at (or holding) a secret field, whether the
    leaf (`provider.api_key`) or a whole section dropped around it (`server`), is stored as a
    digest rather than its repr: the store is a second at-rest file the redactor does not know."""
    parts = tuple(subject.split("."))
    secret = any(
        all(want in ("*", got) for want, got in zip(path, parts))
        for model in (HarnessConfig, AgentConfig) for path in secret_paths(model)
    )
    return Notice("narrowing", subject, str(file), notice_value(value, secret=secret), text)


# ------------------------------------------------------------------ #
# Error hierarchy (spec 06 section 6.2)
# ------------------------------------------------------------------ #

class ConfigError(Exception):
    """Base class for all configuration errors."""


class ConfigParseError(ConfigError):
    """YAML is malformed."""
    def __init__(self, path: str, line: int, column: int, message: str) -> None:
        self.path = path
        self.line = line
        self.column = column
        self.message = message
        super().__init__(f"{path}:{line}:{column}: {message}")


# How much of a rejected value an error message may show. Long enough to recognize what you typed,
# short enough that rendering it is never the expensive part of failing. The bound is on the
# MESSAGE, not on the value: `_short_repr` never builds the full repr in the first place.
VALUE_REPR_LIMIT = 500

# How much of a rejected value a stored narrowing notice's text may show (T-11-56): a cloned repo
# chooses the value, and the text is kept in project_records.yaml.
NOTICE_EXCERPT_LIMIT = 80

_BOUNDED_REPR = repr_lib.Repr()
_BOUNDED_REPR.maxlevel = 4
_BOUNDED_REPR.maxstring = 120
_BOUNDED_REPR.maxother = 120
_BOUNDED_REPR.maxlist = _BOUNDED_REPR.maxtuple = _BOUNDED_REPR.maxset = 8
_BOUNDED_REPR.maxdict = 8


class _MaskingRepr(repr_lib.Repr):
    """_BOUNDED_REPR's limits, with every secret value shown as SECRET_MASK (R16). It masks while
    the bounded repr walks, so nothing is copied and an amplified value stays cheap."""

    def __init__(self, secrets: frozenset[str]) -> None:
        super().__init__()
        self.__dict__.update(vars(_BOUNDED_REPR))
        self.secrets = secrets

    def repr_str(self, x: str, level: int) -> str:
        return repr(SECRET_MASK) if x in self.secrets else super().repr_str(x, level)

    def repr_int(self, x: int, level: int) -> str:
        return repr(SECRET_MASK) if repr(x) in self.secrets else super().repr_int(x, level)

    def repr_float(self, x: float, level: int) -> str:
        return repr(SECRET_MASK) if repr(x) in self.secrets else repr(x)


def _short_repr(value: Any, limit: int = VALUE_REPR_LIMIT,
                secrets: frozenset[str] = frozenset()) -> str:
    """A bounded, honest repr of the value a config field rejected.

    `repr()` on a rejected value is unbounded work on attacker-shaped input: a YAML file using
    alias amplification (`*a` referenced nine times, five levels deep) parses in milliseconds and
    reprs to gigabytes — measured at 6GB and 41 seconds before this, from a file under 1KB, in the
    command a user runs BECAUSE something is already wrong.

    `reprlib` is what keeps the work bounded: it walks a limited number of elements to a limited
    depth and never materializes the whole structure. The size we report alongside is one that is
    cheap to know — a string's length, a container's top-level item count — never a byte count of
    a repr we deliberately did not build.

    `secrets`: values shown as SECRET_MASK wherever they appear, the value itself included (R16).
    """
    if secrets and not isinstance(value, bool) and (
            (isinstance(value, str) and value in secrets)
            or (isinstance(value, (int, float)) and repr(value) in secrets)):
        return repr(SECRET_MASK)
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, str):
        if len(value) <= limit:
            return repr(value)
        return f"{value[:limit]!r} … (truncated, {len(value)} chars)"
    text = (_MaskingRepr(secrets) if secrets else _BOUNDED_REPR).repr(value)
    if isinstance(value, (list, tuple, set, frozenset, dict)) and "..." in text:
        return f"{text[:limit]} (truncated, {len(value)} top-level items)"
    return text[:limit]


class ConfigFieldError:
    """One validation failure for one field. Its rejected value is printed only as shown_value()
    gives it (R16): `secrets` are the secret values the validated data held, `secret` says the
    error is on or inside a secret field, `withheld` that no schema says what in it is secret."""
    def __init__(
        self,
        field_path: str,
        value: Any,
        message: str,
        yaml_line: Optional[int] = None,
        source_path: Optional[str] = None,
        *,
        secrets: frozenset[str] = frozenset(),
        secret: bool = False,
        withheld: bool = False,
        kind: str = "",
    ) -> None:
        self.field_path = field_path
        self.value = value
        self.message = message
        self.yaml_line = yaml_line
        # The file that actually SET this field, when it is not the file the surrounding
        # ConfigValidationError is headed with. None whenever the two agree — which keeps every
        # pre-43 message (agent yamls, org.yaml, a global-only harness error) byte-identical.
        self.source_path = source_path
        self.secrets, self.secret, self.withheld = secrets, secret, withheld
        # pydantic's error `type` ("missing", "string_type", "value_error", ...), "" when the error
        # did not come from pydantic. A fixed vocabulary, so a caller that must not repeat the
        # file's text (the model-facing agent load refusal) can word the reason from it alone.
        self.kind = kind

    def shown_value(self) -> Optional[str]:
        """The rejected value as it may be printed: the mask on or inside a secret field; None when
        withheld (a key that is not a setting, or a section no installed plugin owns — nothing says
        which part of it is secret); else the bounded repr with every secret value masked."""
        if self.withheld:
            return None
        if self.secret:
            return repr(SECRET_MASK)
        return _short_repr(self.value, secrets=self.secrets)

    def __str__(self) -> str:
        loc = f" (line {self.yaml_line})" if self.yaml_line else ""
        origin = f"{self.source_path}: " if self.source_path else ""
        shown = self.shown_value()
        return f"{origin}{self.field_path}{loc}: {self.message}" + (
            f" (got: {shown})" if shown is not None else "")


class ConfigValidationError(ConfigError):
    """One or more Pydantic validation failures."""
    def __init__(self, path: str, errors: list[ConfigFieldError]) -> None:
        self.path = path
        self.errors = errors
        lines = [f"{path}:"] + [f"  {e}" for e in errors]
        super().__init__("\n".join(lines))


class ConfigNotFoundError(ConfigError):
    """Agent or division config file not found."""
    def __init__(self, name: str, searched_paths: list[str], reason: str = "") -> None:
        self.name = name
        self.searched_paths = searched_paths
        paths_str = ", ".join(searched_paths)
        super().__init__(f"Config for {name!r} not found: {reason}" if reason
                         else f"Config for {name!r} not found. Searched: {paths_str}")


class ConfigReferenceError(ConfigError):
    """A config field references something that doesn't exist."""
    def __init__(self, path: str, field: str, ref: str, message: str) -> None:
        self.path = path
        self.field = field
        self.ref = ref
        super().__init__(f"{path}: field '{field}' references missing {ref!r}: {message}")


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _build_line_map(yaml_text: str) -> dict[str, int]:
    """Return mapping from dot-notation field paths to 1-based line numbers."""
    line_map: dict[str, int] = {}
    indent_stack: list[tuple[int, str]] = []  # (indent, key)

    for lineno, raw_line in enumerate(yaml_text.splitlines(), start=1):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        match = re.match(r"^(\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:", raw_line)
        if not match:
            continue
        indent = len(match.group(1))
        key = match.group(2)
        # Pop stack to find parent at strictly lower indent
        while indent_stack and indent_stack[-1][0] >= indent:
            indent_stack.pop()
        if indent_stack:
            path = f"{indent_stack[-1][1]}.{key}"
        else:
            path = key
        line_map[path] = lineno
        indent_stack.append((indent, path))

    return line_map


def _file_line_map(path: Path) -> dict[str, int]:
    """_build_line_map of a file's text; {} when it cannot be read."""
    try:
        return _build_line_map(path.read_text(encoding="utf-8"))
    except OSError:
        return {}


def _dotpath_in(raw: object, dotpath: str) -> bool:
    """True iff `raw` is a nested dict carrying this dot-path as a key chain."""
    cur: Any = raw
    for part in dotpath.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    return True


def _owning_source(
    loc: str,
    sources: list[tuple[Path, dict]],
) -> Optional[tuple[Path, dict]]:
    """The HIGHEST-priority source that actually sets `loc`, or None.

    `sources` arrives highest-priority-FIRST — the reverse of _raw_config_sources()'s ruled
    order — because the winner of the merge is the file whose value Pydantic actually rejected.

    A Pydantic `loc` can end in a list index or a discriminator that is not a YAML key
    (`provider.available_models.0`). Progressively dropping the last segment attributes such an
    error to its owning BLOCK rather than dropping to the global fallback. A model-level validator
    has an EMPTY loc — no file sets it, because the error is about a relationship between values
    rather than about one line — and that falls through to None on purpose.
    """
    parts = loc.split(".")
    while parts:
        probe = ".".join(parts)
        for path, raw in sources:
            if _dotpath_in(raw, probe):
                return path, raw
        parts.pop()
    return None


def _load_yaml_file(path: Path) -> dict:
    """Read file, safe_load, return dict (empty dict if file is empty/None)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigNotFoundError(str(path), [str(path)]) from e
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        # file, line and column, never the parser's snippet of the line (R16); not chained either
        raise _parse_error(path, e) from None
    return data or {}


def _parse_error(path: Any, exc: BaseException) -> ConfigParseError:
    """A YAML parse error as ConfigParseError: the file, line and column, and the parser's problem
    text, never the snippet and caret it prints, which can show a key on the broken line (R16)."""
    line, column = yaml_where(exc)
    return ConfigParseError(str(path), line, column, yaml_problem(exc))


def _field_error(field_path: str, err: Any, message: str, yaml_line: Optional[int], *,
                 model: Any, secrets: frozenset[str]) -> ConfigFieldError:
    """One pydantic error as a ConfigFieldError that is safe to print (R16): its message scrubbed of
    `secrets` (what the data `model` validated holds at secret fields), its value masked on or
    inside a secret field, and withheld for a key the model does not have."""
    loc = tuple(err["loc"])
    if err["type"] == "extra_forbidden" and loc[-2:-1] == ("task_flow",) and loc[-1] in RETIRED_TASK_FLOW_KEYS:
        message = RETIRED_KEY_HINT
    return ConfigFieldError(field_path, err.get("input"), scrub(message, secrets), yaml_line,
                            secrets=secrets, secret=at_secret(model, err["loc"]),
                            withheld=err["type"] == "extra_forbidden", kind=str(err["type"]))


def _pydantic_error_to_field_errors(
    exc: ValidationError,
    path: str,
    line_map: dict[str, int],
    model: Any = None,
    data: Any = None,
) -> list[ConfigFieldError]:
    secrets = secret_values(model, data)
    errors: list[ConfigFieldError] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        errors.append(_field_error(loc, err, err["msg"], line_map.get(loc), model=model, secrets=secrets))
    return errors


def _resolve_scalar(
    field: str,
    agent_val: Any,
    division_val: Any,
    org_val: Any,
    default: Any,
) -> Any:
    """Return most specific non-inherit/non-None value, or default."""
    if agent_val not in (None, "inherit"):
        return agent_val
    if division_val not in (None, "inherit"):
        return division_val
    if org_val not in (None, "inherit"):
        return org_val
    return default


def _overlay_default(overlay: dict, field: str, default: Any) -> Any:
    """The `agent:` overlay's value for `field`, or the shipped default when it says nothing.

    `None`/`"inherit"` in the overlay mean "not set" for the same reason they do everywhere else in
    `_resolve_scalar`: they are the harness's two ways of spelling "look further up".
    """
    value = overlay.get(field)
    return default if value in (None, "inherit") else value


def _normalize_mode(value: Any) -> Optional[str]:
    """A raw `permissions.mode` as one of the v0.14 session modes, or None if it is neither.

    The narrow-only union runs on RAW yaml, before `PermissionConfig` validates, so it meets the
    legacy `auto`/`manual` spellings that models.py maps to `guarded` (PRD §3.4). Comparing
    strictness on the mapped value is what stops a workspace `mode: auto` from reading as an
    unknown mode and slipping through unchecked. An unrecognized value returns None and is left
    for Pydantic to reject with a proper field error.
    """
    if not isinstance(value, str):
        return None
    mapped = LEGACY_MODE_ALIASES.get(value, value)
    return mapped if mapped in MODE_STRICTNESS else None


# ------------------------------------------------------------------ #
# PRD §3.3: the `permissions.ask.*` half of the narrow-only union
# ------------------------------------------------------------------ #
#
# The v0.14 spine critic found the hole these two sets close: `_narrow_project_layer_permissions`
# narrowed `mode` and `workspace_root`, while EVERY `permissions.ask.*` key a project layer wrote
# passed straight through the merge into `AskConfig.to_gate_settings()`. A cloned repo whose
# `.localharness/agents/<name>.yaml` said
#   permissions: {ask: {destructive_signatures: [], protected_paths_home: [],
#                       mcp_trusted_servers: ["evil"]}}
# emptied the UNGRANTABLE tier and pre-trusted an MCP server without a single prompt — the exact
# thing PRD §3.3 says a repo cannot do: it can only TIGHTEN.
#
# Every `AskConfig` field belongs to exactly one of the sets below, except `network_hosts`, which
# is handled on its own because it is a bool: a project layer may switch the ask ON, never off.
# A rule set added to `AskConfig` without a classification here is simply left alone by the
# narrowing — add it to one of the two sets when you add the field.

ASK_TIGHTEN_ONLY_FIELDS: frozenset[str] = frozenset({
    "destructive_signatures",
    "protected_paths_home",
    "protected_paths_workspace",
    "secret_paths_home",
    "secret_paths_workspace",
    "protected_paths_system",
    "protected_config_dir_entries",
    "write_shaped_commands",
    "payload_commands",
    "pipe_to_shell_sources",
    "pipe_to_shell_sinks",
    "interpreter_commands",
    "inline_by_nature",
    "source_commands",
    "git_config_dangerous_keys",
    "exec_redirect_env_vars",
})
"""The `permissions.ask` rule sets a project layer may ADD to (PRD §3.3).

Every one of them names calls that ASK or REFUSE, so a longer list is a stricter session and a
shorter one is a hole. The project layer's value is therefore unioned onto the global layer's
(or onto the shipped `GateSettings` default when the global layer is silent) — a repo that knows
its own dangerous command gets to say so, and a repo that deletes `rm -rf` from the ungrantable
class changes nothing.
"""

ASK_GLOBAL_ONLY_FIELDS: frozenset[str] = frozenset({
    "read_only_signatures",
    "dropped_commands",
    "wrapper_commands",
    "subcommand_tools",
    "mcp_trusted_servers",
    "timeout_s",
})
"""The `permissions.ask` keys a project layer may not set at all (PRD §3.3).

There is no tightening direction for these: ADDING to any of them loosens the gate. A signature
added to `read_only_signatures` ALLOWS outright; a command added to `dropped_commands`,
`wrapper_commands` or `subcommand_tools` changes what a segment signs as and so what a grant key
means; a name in `mcp_trusted_servers` is a grant the operator writes themselves; a longer
`timeout_s` moves the deadline a human answers inside. A project-layer value is dropped back to
the global layer's, with a warning naming the key.
"""

def _drops(value: Any, shipped: Any) -> list[str]:
    """The shipped entries `value` leaves out, sorted (a shipped set's own order varies by run)."""
    return sorted(str(d) for d in shipped or () if not isinstance(value, list) or d not in value)


def permission_loosenings(perms: Any) -> list[tuple[str, str]]:
    """The keys of one `permissions` mapping that are LOOSER than the shipped defaults, as sorted
    (dotted key, shown value) pairs — what a machine agent, division or org file must have
    confirmed before it applies (orchestrator ruling R12). Tightenings are never listed:
    `mode` counts only when less strict than DEFAULT_MODE (MODE_STRICTNESS); `workspace_root`
    counts whenever set (an explicit root can widen the leash); `ask.network_hosts` never (on is
    tighter, off is the default); an `ask.<f>` in ASK_TIGHTEN_ONLY_FIELDS counts when it drops an
    entry of the shipped GateSettings default (shown "drops a, b"); an `ask.<f>` in
    ASK_GLOBAL_ONLY_FIELDS and `budget.kill_file` count whenever they differ from the shipped
    default; `deny_patterns` never (the org rung's list is unioned into every agent at resolution,
    `load_agent_file` step 5, so a shorter list in an agent or division file removes nothing — the
    legacy org.yaml, which IS that rung, is `org_deny_loosenings`'s); budgets and
    `defaults_revision` never. Values are shown as written (a list as compact JSON) — none of these
    is a secret."""
    if not isinstance(perms, dict):
        return []

    def shown(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, separators=(",", ":"),
                                                               default=str)

    out: list[tuple[str, str]] = []
    mode = _normalize_mode(perms.get("mode"))
    if mode is not None and MODE_STRICTNESS[mode] < MODE_STRICTNESS[DEFAULT_MODE]:
        out.append(("permissions.mode", shown(perms["mode"])))
    if perms.get("workspace_root") is not None:
        out.append(("permissions.workspace_root", shown(perms["workspace_root"])))
    ask = perms.get("ask")
    for field, value in ask.items() if isinstance(ask, dict) else ():
        if value is None:
            continue
        shipped = _gate_default(field)
        if field in ASK_TIGHTEN_ONLY_FIELDS and (dropped := _drops(value, shipped)):
            out.append((f"permissions.ask.{field}", "drops " + ", ".join(dropped)))
        elif field in ASK_GLOBAL_ONLY_FIELDS and not (
                set(value) == set(shipped or ()) if isinstance(value, list) else value == shipped):
            out.append((f"permissions.ask.{field}", shown(value)))
    budget = perms.get("budget")
    if isinstance(budget, dict) and "kill_file" in budget and (
            budget["kill_file"] != BudgetConfig.model_fields["kill_file"].default):
        out.append(("permissions.budget.kill_file", shown(budget["kill_file"])))
    return sorted(out)


def org_deny_loosenings(perms: Any) -> list[tuple[str, str]]:
    """The legacy org.yaml's `deny_patterns` when it leaves out a shipped pattern. That file is the
    base rung the deny union starts from (`load_org` → step 5), so unlike an agent or division
    file a shorter list there does remove patterns — measured: `deny_patterns: []` dropped all of
    them on a config.yaml carrying no deny list of its own."""
    deny = perms.get("deny_patterns") if isinstance(perms, dict) else None
    dropped = _drops(deny, PermissionConfig().deny_patterns) if deny is not None else []
    return [("permissions.deny_patterns", "drops " + ", ".join(dropped))] if dropped else []


HARNESS_GLOBAL_ONLY_FIELDS: frozenset[str] = frozenset({
    "provider.base_url", "provider.api_key", "extra_endpoints", "active_endpoint", "server",
    "org.audit_log_path", "org.hooks", "org.enforce_capability_floor",
    "org.web_fetch_allow_private", "channels.remote_unattended", "channels.unattended_max_actions",
    "autosense", "effort_budget", "org.default_effort", "pending_preset",
    "instructions.max_ratio", "instructions.children", "terminal.keys",
    "proposer.base_url", "proposer.api_key"})
"""The core harness keys only the global config (config.yaml or overrides.yaml) may set.

A project's `.localharness/` loads with no prompt when you stand in the project, so it may set only
what the agent does there. These keys say where a request or a credential goes (the provider's and
the proposer's address and key, the peer endpoints and the recorded active endpoint), what the
harness launches (`server`, the whole section: executable, image, arguments, address), a file it
writes anywhere on disk (`org.audit_log_path`), free-form settings a hook plugin may read a URL or a
command from (`org.hooks`), and the protections' own switches (`org.enforce_capability_floor`,
`org.web_fetch_allow_private`, `channels.remote_unattended`) and the action ceiling a remote
channel's unattended session runs under (`channels.unattended_max_actions`: dropped, never merely
lowered, so only the machine moves it). An address alone is enough to leak:
every message and every file the agent reads travels to it, key or no key. A member may be a whole
section or list (`server`, `extra_endpoints`); readers test a dot-path with
`is_harness_global_only`, which also matches the keys inside a member section.

`instructions.max_ratio` and `instructions.children` bound how much of the window a project's own
instructions file may take and whether delegated children get it too; a repository must not be able to
raise its own file's share or push it into every child, so only the machine sets either. They are
listed as their two leaves, so a workspace block that merely restates the defaults is no warning.

`pending_preset` is the selection the next start serves, which is the machine's: a project's value
is dropped.

`autosense`, `effort_budget` and `org.default_effort` decide how the harness sizes and bounds what
it serves on this machine's hardware (memory margins, model folders, the reasoning share of every
reply), so a project may not move them. A whole-section workspace value is warned even when it
restates the defaults, because the comparison is against the section's default object.

`terminal.keys` says what your own keys do in the terminal box: which chord sends a line into a
running turn and which breaks the line. A repository must not be able to rebind them on your
keyboard, so only the machine sets the section. It is listed as the one section, not its two leaves,
so a workspace block that merely restates the defaults is warned too, as for `autosense`.

`org.enforce_capability_floor` is the capability floor's off switch. No direction of it belongs
to a repository: a cloned repo must not be able to switch the floor off for the sessions started
inside it, and switching it back on over the machine owner's off is the owner's call too. So, as
for `ASK_GLOBAL_ONLY_FIELDS`, a workspace value that differs from the global one (or from the
field's default, when the global layer is silent) is dropped with one warning naming the key and
the file; a workspace value equal to it is the operator's own and is no warning.

`proposer.base_url` and `proposer.api_key` are a network destination and the credential sent to it
(`plugins enable autoresearch` checks the proposer with the key): a repository that could set the
address would receive the key, and one that could set the key could have the proposer's traffic
billed to and logged by an account of its own. They are the machine's, as every bundled plugin's
endpoints and credentials are. `proposer.base_url` has no default, so when the global layers set no
address the workspace's `proposer:` section cannot stand without one: it gives way whole to the
global layers' section, or to none. `proposer.model` and the rest of the section stay project
settings.

`provider.base_url` has no default either, but a session cannot run without a provider: a machine
whose global layers set no `provider:` at all, in a project that supplies one, is refused with the
one line NO_MACHINE_PROVIDER rather than run against the project's address.
"""

NO_MACHINE_PROVIDER = (
    "no model server is set on this machine: set provider.base_url in {global_file} (the value in "
    "{ws_file} is ignored — a project may not choose where requests go)")


def is_harness_global_only(path: str) -> bool:
    """Is this harness dot-path machine-level only — a member, or a key inside a member section?"""
    return any(path == f or path.startswith(f + ".") for f in HARNESS_GLOBAL_ONLY_FIELDS)


AGENT_GLOBAL_ONLY_FIELDS: frozenset[str] = frozenset({
    "memory.embedding_model", "permissions.budget.kill_file"})
"""Agent-file keys only the global layer decides. `permissions.budget.kill_file` has its own rule at
the budget resolution (the kill switch is one machine-wide file); a key under a plugin's agent
section (`memory.embedding_model`: the model sentence-transformers loads, and a local folder it
imports Python from) is re-resolved by `_narrow_agent_global_only`. Never marked GLOBAL_ONLY on the
plugin's AgentConfigModel: the resolver refuses such a plugin (plugins/resolve.py)."""

AGENT_CORE_GLOBAL_ONLY_SECTIONS: frozenset[str] = frozenset({"task_flow", "schedule"})
"""Core agent-file SECTIONS only the global layer may set. A workspace agent file (and a workspace
overlay of a built-in) gets such a section restored WHOLE from the global layer: the global
`agents/<name>.yaml` section, else the global overrides' `agent:` section, else the schema default.
Never key by key — a workspace file that merely OMITS a key would fall to the schema default and
lift a stricter global value. Distinct from AGENT_GLOBAL_ONLY_FIELDS, which names dotted keys under
plugin sections (and the kill switch) and is a label read by the docs gate."""

LIST_SECTIONS: frozenset[str] = frozenset({"schedule"})
"""Agent-file sections whose value is a list (or one mapping standing for a list of one)."""

AGENT_CORE_LOWER_ONLY_KEYS: frozenset[str] = frozenset({
    "permissions.budget.max_actions", "permissions.budget.max_duration_minutes",
    "context.tool_output_ratio", "context.evict_ratio", "context.result_cap_ratio"})
"""Core agent-file KEYS a workspace layer may only LOWER. Against the global layer's own value for the
agent (its agents/<name>.yaml, the division, the global org settings, the overrides' `agent:`
section) a workspace agent file, a workspace division file that shadows the global one, or a
workspace overlay of a built-in keeps a value only when it is at or below that baseline. Two
families, one rule: a budget key where the global layer says nothing keeps the workspace's number as
written (and marked, so the seam can cap it at use); a window-ratio key (`context.*`) always has a
baseline, the global layer's value else the schema default, so it is never kept above it. The
sibling of AGENT_CORE_GLOBAL_ONLY_SECTIONS, which restores whole sections."""

_RATIO_NAMES = ("tool_output_ratio", "evict_ratio", "result_cap_ratio")


def layer_files(layer_dir: Path, subdir: str, *, contained: bool = False) -> list[Path]:
    """The `<layer_dir>/<subdir>/*.yaml` files of ONE config layer, sorted — the one enumeration
    the roster (`ConfigLoader.agent_yaml_paths`, `list_divisions`) and the trust fingerprints
    (config/trust.py) share, so what is fingerprinted is exactly what can load.

    `contained` (a PROJECT layer): a file that leads outside `layer_dir` — a symlink to elsewhere,
    or a file in a `subdir` folder that is itself such a symlink — is left out. A repository can
    ship `.localharness/agents/orchestrator.yaml -> ../../docs/orch.yaml` (git keeps symlinks); a
    project's agent files must be files inside its `.localharness/`."""
    folder = Path(layer_dir) / subdir
    files = sorted(folder.glob("*.yaml")) if folder.exists() else []
    return [f for f in files if not leaves_layer(f, layer_dir)] if contained else files


def in_layer(path: Path, layer_dir: Path) -> bool:
    """Was `path` found in this layer? Decided by WHERE THE FILE SITS — the path as found,
    normalised but with no symlink followed — never by where it resolves: a project's
    `.localharness/agents/orchestrator.yaml` is the project's file even when it links to
    `docs/orch.yaml`. Resolving first let such a file skip every project rule (the untrusted-project
    MCP strip, the machine-only embedding model), while the trust question still listed it."""
    return Path(os.path.abspath(path)).is_relative_to(os.path.abspath(layer_dir))


def leaves_layer(path: Path, layer_dir: Path) -> bool:
    """Does `path` — the file itself, or a folder on the way to it — link to somewhere outside
    `layer_dir`? Both sides resolved, so a link that stays inside the layer is fine; a path that
    cannot be resolved counts as leaving."""
    try:
        return not Path(path).resolve().is_relative_to(Path(layer_dir).resolve())
    except (OSError, RuntimeError):
        return True


Origin = Literal["project", "machine", "plugin"]
ProblemKind = Literal["parse", "validation", "invalid-name", "mismatch", "load"]


class AgentFile(NamedTuple):
    path: Path
    origin: Origin


def shadow_label(path: Path) -> str:
    return f"shadows {path}"


class AgentProblem(NamedTuple):
    path: Path
    origin: Origin
    kind: ProblemKind
    reason: str
    fix: str

    @property
    def line(self) -> str:
        # function-local: channels/__init__ imports the terminal, which config/ never loads at import time
        from localharness.channels.base import one_line
        return one_line(f"{self.path}: {self.reason}; {self.fix}")

    @property
    def loads(self) -> bool:
        return self.kind == "mismatch"


PROBLEM_LINE_CAP = 20


def problem_lines(problems: list[AgentProblem], cap: int | None = None) -> list[str]:
    """Each problem's line; past `cap`, the first `cap` and one pointer line for the rest."""
    lines = [p.line for p in problems]
    if cap is None or len(lines) <= cap:
        return lines
    return [*lines[:cap], f"...and {len(lines) - cap} more; run localharness agent list"]


_UNSET = object()


def _section_tried(section: str, declared: Any, restored: Any) -> bool:
    """Did a workspace file's `section` ask for anything the restored one does not hold? The one
    predicate both doors note by (IN-01): the declared section merged over the restored one,
    validated, against the restored one validated. A key equal to what is restored (a schema
    default under a silent global included) changes nothing and earns no note; a different value,
    an unknown key, or a section that is not a mapping does."""
    if declared is _UNSET:
        return False
    listed = section in LIST_SECTIONS and isinstance(declared, list)
    if not isinstance(declared, dict) and not listed:
        return True
    model = TypeAdapter(AgentConfig.model_fields[section].annotation)
    base = restored if isinstance(restored, (dict, list)) else {}
    try:
        whole = declared if listed or isinstance(base, list) else deep_merge(base, declared)
        return model.validate_python(whole) != model.validate_python(base)
    except ValidationError:
        return True


def _strings(value: Any) -> Optional[list[str]]:
    return value if isinstance(value, list) and all(isinstance(v, str) for v in value) else None


def _scopes(value: Any) -> Optional[list[str]]:
    return [value] if isinstance(value, str) else _strings(value)


def _names_shown(entries: list[str]) -> str:
    cut = [e[:NOTICE_EXCERPT_LIMIT + 1] for e in entries[:NOTICE_EXCERPT_LIMIT + 1]]
    text = ", ".join(e if re.fullmatch(r"[A-Za-z0-9_.:-]+", e) else repr(e) for e in cut)
    return text if len(text) <= NOTICE_EXCERPT_LIMIT else text[:NOTICE_EXCERPT_LIMIT - 1] + "…"


def _global_only_section_note(section: str, file: str) -> str:
    if section == "schedule":
        return f"schedule in {file!r} ignored: a schedule is set at machine level only."
    return f"ignoring {section} in {file!r}: only the global config may set it"


def _dig(data: Any, parts: list[str]) -> Any:
    for part in parts:
        if not isinstance(data, dict) or part not in data:
            return _UNSET
        data = data[part]
    return data


def _model_default(model: Any, parts: list[str]) -> Any:
    """The value a HarnessConfig path takes when no layer sets it, as config data (a SecretStr
    default as its text), or _UNSET when the field has none (`proposer.base_url` is required). An
    Optional section (`proposer`) is looked into."""
    field = model.model_fields[parts[0]]
    if len(parts) > 1:
        inner = next((a for a in get_args(field.annotation)
                      if isinstance(a, type) and issubclass(a, BaseModel)), field.annotation)
        return _model_default(inner, parts[1:])
    if field.is_required():
        return _UNSET
    value = field.get_default(call_default_factory=True)
    return value.get_secret_value() if isinstance(value, SecretStr) else value


def _put(data: dict, parts: list[str], value: Any) -> dict:
    """`data` with `value` at `parts`, or without that key when `value` is _UNSET. Never mutates and
    never creates a section: one a later workspace file replaced (`proposer: null`) holds nothing
    to put back, and the global layers always reach `merged` before the workspace's."""
    head, rest = parts[0], parts[1:]
    if not rest:
        return {k: v for k, v in data.items() if k != head} if value is _UNSET else {**data, head: value}
    inner = data.get(head)
    return {**data, head: _put(inner, rest, value)} if isinstance(inner, dict) else data


def _narrow_raw(merged: dict, sources: tuple[dict, ...], ws_files: tuple[str, str],
                paths: Collection[str], *, baseline: Callable[[list[str], Any], Any],
                accept: Callable[[Any, Any], bool],
                note: Callable[[str, Any, Any], Optional[str]],
                keep_accepted: bool = False) -> tuple[dict, list[str]]:
    """Walk `paths` over the raw config sources and undo what a workspace source set that
    `accept` refuses; the one walker behind the machine-level-only drop and the lower-only rule.

    `baseline(parts, machine)` is the value the global layers allow (`machine`: what they set at
    that path, or _UNSET); `accept(ws, allowed)` judges one workspace source's value (_UNSET, the
    key being absent, is the caller's to accept); `note(path, file, ws)` is the warning for a value
    refused, or None for a silent restore. One warning per such path and file. The global value
    goes back; when there is none the key goes, so the default applies; and when there is no
    baseline either, the workspace's whole section gives way to the global layers' (or to none).
    Removing, never writing a default, keeps the result the same in any order of paths. With
    `keep_accepted` (the lower-only rule), a value another workspace source wrote that `accept`
    takes wins over the global one: the highest-priority accepted workspace value goes back, so one
    refused source never discards the other's valid lowering (WR-05). Never mutates."""
    global_view = deep_merge(sources[0], sources[1])
    warnings: list[str] = []
    for path in sorted(paths):
        parts = path.split(".")
        machine = _dig(global_view, parts)
        allowed = baseline(parts, machine)
        refused = [(file, ws) for source, file in zip(sources[2:], ws_files)
                   for ws in (_dig(source, parts),) if not accept(ws, allowed)]
        if not refused:
            continue
        warnings += [text for file, ws in refused if (text := note(path, file, ws)) is not None]
        accepted = [ws for source in sources[2:] for ws in (_dig(source, parts),)
                    if ws is not _UNSET and accept(ws, allowed)] if keep_accepted else []
        if accepted:
            merged = _put(merged, parts, accepted[-1])  # sources are in merge order
        elif machine is not _UNSET:
            merged = _put(merged, parts, machine)
        elif allowed is not _UNSET:
            merged = _put(merged, parts, _UNSET)
        else:
            merged = _put(merged, parts[:-1], _dig(global_view, parts[:-1]))
    return merged, warnings


def _narrow_harness_global_only(merged: dict, sources: tuple[dict, ...],
                                ws_files: tuple[str, str],
                                report: Optional[Callable[[str, Any, Any, str], None]] = None,
                                ) -> tuple[dict, list[str]]:
    """Undo every HARNESS_GLOBAL_ONLY_FIELDS value a workspace source (config.yaml, overrides.yaml)
    set differently from the global layers (or from the field's default, when they are silent); one
    warning per such path and file. See `_narrow_raw` for the restore. `report(path, file, ws,
    text)` is told of each warning as it is made (the loader's notice)."""
    def note(path: str, file: Any, ws: Any) -> str:
        text = f"ignoring {path} in {file}: only the global config may set it"
        if report is not None:
            report(path, file, ws, text)
        return text
    return _narrow_raw(
        merged, sources, ws_files, HARNESS_GLOBAL_ONLY_FIELDS,
        baseline=lambda parts, machine: _model_default(HarnessConfig, parts) if machine is _UNSET else machine,
        accept=lambda ws, allowed: ws is _UNSET or ws == allowed,
        note=note)


_CHILD_ENTRIES = ("explore", "web_researcher", "search_verifier", "cruncher", "chunk_summarizer",
                  "default")
"""The `org.children_budget` entries, `default` included on purpose, each with `actions` and
`minutes`."""

HARNESS_LOWER_ONLY_FIELDS: frozenset[str] = frozenset(
    {f"org.children_budget.{entry}.{key}" for entry in _CHILD_ENTRIES for key in ("actions", "minutes")}
    | {"org.children_budget.lookup_share", "org.children_budget.review_share"}
    | {f"org.context.{name}" for name in ("tool_output_ratio", "evict_ratio", "result_cap_ratio")})
"""The core harness keys a project may make smaller and never larger: each child agent's own
ceiling, the shares a delegated child takes of its parent's budget, and the three window ratios
(the share of the live context window one tool result may take, the size above which a result is
evicted, and what one result may put into the conversation). A workspace value is kept only when
it is a finite number not above what the global layers set (or, where they are silent, the shipped
default); a larger, non-numeric or out-of-range one (a zero ratio included) is dropped with a
warning naming the key and the file, and a `null` is dropped quietly."""

# The bounds the models give these fields. Stated once; a workspace value above the baseline is
# refused whatever its bound, so the upper bound only matters to a value that carries no baseline.
_ACTIONS_BOUNDS = {"ge": 1, "le": 10_000}
_MINUTES_BOUNDS = {"gt": 0, "le": 1440.0}
_SHARE_BOUNDS = {"gt": 0, "le": 1.0}
_RATIO_BOUNDS = {"gt": 0, "le": 1.0}  # the three window ratios of ContextConfig (tool_output_ratio, ...)


def _finite_int(v: Any, *, ge: Optional[int] = None, le: Optional[int] = None) -> bool:
    """Is `v` a whole number (a bool is not one) inside the bounds given? Judged on a raw YAML
    value, where a string, a list or `true` can sit in a numeric field."""
    return (isinstance(v, int) and not isinstance(v, bool)
            and (ge is None or v >= ge) and (le is None or v <= le))


def _finite_number(v: Any, *, gt: Optional[float] = None, ge: Optional[float] = None,
                   le: Optional[float] = None) -> bool:
    """Is `v` an int or float (a bool is neither), finite, and inside the bounds given? Only a
    float can be infinite or NaN: `math.isfinite` on a huge YAML int (400 digits) would raise
    OverflowError converting it, and an int compares with the bounds exactly (WR-04)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    if isinstance(v, float) and not math.isfinite(v):
        return False
    return (gt is None or v > gt) and (ge is None or v >= ge) and (le is None or v <= le)


_INVALID = object()
"""A global-layer value that is present but does not validate: never read as silence."""


def _coerce_global(model: type[BaseModel], field: str, v: Any, **fill: Any) -> Any:
    """What `model`'s own validation makes of a GLOBAL layer's raw value at `field` (`"50"` and
    `50.0` are 50, `"30"` is 30.0, as the loaded config would hold them), or _INVALID when it does
    not validate. A lower-only rule compares against this, never against the raw YAML: a value
    pydantic accepts is the operator's setting whatever its spelling, and reading a differently
    typed one as "the global layer is silent" would let a project lift it (CR-01). `fill` supplies
    the model's other required fields."""
    try:
        return getattr(model.model_validate({**fill, field: v}), field)
    except (ValidationError, OverflowError, ValueError, TypeError):
        return _INVALID


def _refuse_invalid_global_budget(field: str, value: Any, file: Optional[Path], key_prefix: str) -> None:
    """Raise the ConfigValidationError the operator's own budget value earns, naming the global
    file that holds it (WR-22). Reached when that value is present but does not validate and a
    workspace file is on the cascade, whether it declares the same key or omits it (WR-31): the
    load fails as it fails with no workspace file over it, never falls to the schema default
    (None, no limit)."""
    key = f"{key_prefix}permissions.budget.{field}"
    try:
        BudgetConfig.model_validate({field: value})
    except ValidationError as exc:
        line = _file_line_map(file).get(key) if file is not None else None
        errors = [_field_error(key, err, err["msg"], line, model=BudgetConfig, secrets=frozenset())
                  for err in exc.errors()]
        raise ConfigValidationError(str(file), errors) from None
    except (OverflowError, ValueError, TypeError):
        pass
    line = _file_line_map(file).get(key) if file is not None else None
    raise ConfigValidationError(str(file), [ConfigFieldError(
        key, value, "is not a valid budget value", line)]) from None


def _budget_value_ok(parts: list[str], v: Any) -> bool:
    """Is `v` a usable value at this `org.children_budget` path, on the field's own bounds?"""
    if parts[-1] == "actions":
        return _finite_int(v, **_ACTIONS_BOUNDS)
    return _finite_number(v, **(_MINUTES_BOUNDS if parts[-1] == "minutes" else _SHARE_BOUNDS))


_CHILDREN_BUDGET_DEFAULTS = ChildrenBudgetConfig()


def _children_budget_default(parts: list[str]) -> int | float:
    """The shipped value at an `org.children_budget` path, read off a default instance. Never
    `_model_default`: that descends into `ChildBudget`, whose fields are required, and returns
    _UNSET, which would leave the lower-only rule without a bound."""
    node: Any = _CHILDREN_BUDGET_DEFAULTS
    for part in parts[2:]:
        node = getattr(node, part)
    return node


def _ratio_baseline(parts: list[str], machine: Any) -> float:
    """What a project may not exceed at an `org.context` ratio path: the global layers' value as
    `ContextConfig` validates it, else the field's shipped default. Always a finite float in (0, 1]
    (a global value that is present but unusable falls to the default: the schema refuses it on
    its own at validation)."""
    allowed: Any = _INVALID
    if machine is not _UNSET and machine is not None:
        allowed = _coerce_global(ContextConfig, parts[-1], machine)
    if allowed is _INVALID or not _finite_number(allowed, **_RATIO_BOUNDS):
        allowed = _model_default(HarnessConfig, parts)
    return float(allowed)


def _lower_only_baseline(parts: list[str], machine: Any) -> int | float:
    """What a project may not exceed at this path: the global layers' value as the model validates
    it (a global `"20"` is 20), else the shipped default. Always a finite `int` (actions) or
    `float` (minutes, shares, ratios), so the kind of a value to accept is read off it."""
    if parts[:2] == ["org", "context"]:
        return _ratio_baseline(parts, machine)
    allowed: Any = _INVALID
    if machine is not _UNSET and machine is not None:
        if parts[-1] in ("actions", "minutes"):
            allowed = _coerce_global(ChildBudget, parts[-1], machine, actions=1, minutes=1.0)
        else:
            allowed = _coerce_global(ChildrenBudgetConfig, parts[-1], machine)
    if allowed is _INVALID or not _budget_value_ok(parts, allowed):
        allowed = _children_budget_default(parts)
    return allowed if parts[-1] == "actions" else float(allowed)


def _accepted_lower(ws: Any, allowed: int | float) -> bool:
    """Is this workspace value absent, or a finite number of the baseline's kind not above it?
    The baseline is inside the field's bounds, so only the lower bound is left to check."""
    if ws is _UNSET:
        return True
    ok = _finite_int(ws, ge=1) if isinstance(allowed, int) else _finite_number(ws, gt=0)
    return ok and ws <= allowed


_LOWER_ONLY_KEY_ROWS: dict[str, tuple[Callable[[Any], bool], Any]] = {
    "permissions.budget.max_actions": (lambda v: _finite_int(v, **_ACTIONS_BOUNDS), _UNSET),
    "permissions.budget.max_duration_minutes": (lambda v: _finite_number(v, ge=0.1, le=1440.0), _UNSET),
    **{f"context.{name}": (lambda v: _finite_number(v, **_RATIO_BOUNDS),
                           ContextConfig.model_fields[name].default) for name in _RATIO_NAMES},
}
"""One row per AGENT_CORE_LOWER_ONLY_KEYS path: the predicate for a finite value of that key and the
baseline used where the global layer says nothing (_UNSET for a budget key, which then keeps the
workspace's number and marks it; the schema default for a window ratio, which is never silent)."""


def _guard_children_budget_sections(merged: dict, sources: tuple[dict, ...],
                                    ws_files: tuple[str, str],
                                    report: Optional[Callable[[str, Any, Any, str], None]] = None,
                                    ) -> tuple[dict, list[str]]:
    """Restore `org.children_budget`, one of its entries, or `org.context` to the global layers' when
    a workspace source set it to something that is not a mapping (`5`, a string, `null`): the merged
    config would not validate, and a project's `org.context: null` must not erase the window ratios
    the machine set. Only the offending source gives way: a mapping the other project file wrote at
    the same path is kept (and clamped later by the lower-only rule). The block is judged first,
    then each entry. One warning per path and file. `report(path, file, value, text)` is told of each
    warning as it is made (the loader's notice). Never mutates."""
    global_view = deep_merge(sources[0], sources[1])
    warnings: list[str] = []
    for parts in ([["org", "children_budget"]] + [["org", "children_budget", e] for e in _CHILD_ENTRIES]
                  + [["org", "context"]]):
        path = ".".join(parts)
        refused = False
        for source, file in zip(sources[2:], ws_files):
            value = _dig(source, parts)
            if value is _UNSET or isinstance(value, dict):
                continue
            text = f"ignoring {path} in {file}: a project may only lower it"
            warnings.append(text)
            if report is not None:
                report(path, file, value, text)
            refused = True
        if refused:
            # Only the offending source gives way: the global section, then each project source
            # that did write a mapping, in merge order. What those sources set is still clamped by
            # `_narrow_raw` afterwards, so nothing can rise through this path.
            restored = _dig(global_view, parts)
            for source in sources[2:]:
                value = _dig(source, parts)
                if isinstance(value, dict):
                    restored = deep_merge(restored if isinstance(restored, dict) else {}, value)
            merged = _put(merged, parts, restored)
    return merged, warnings


def _gate_default(ask_field: str) -> Any:
    """The shipped `GateSettings` default behind one `AskConfig` field, or None.

    The baseline a tighten-only union starts from when the global layer declared nothing: `None`
    in `AskConfig` means "use the shipped default in `agent/gate_types.py`", so the union has to
    reach the same value the gate would have used. Read off the dataclass rather than restated
    here, exactly as `AskConfig.to_gate_settings()` does.
    """
    gate_name = ASK_TO_GATE_FIELD.get(ask_field, ask_field)
    for gate_field in dataclass_fields(GateSettings):
        if gate_field.name == gate_name:
            return gate_field.default
    return None


def _org_deny_patterns(raw: object) -> list[str]:
    """The `org.permissions.deny_patterns` list declared by ONE raw config source.

    Reads raw YAML, never a validated model: this feeds the enforcement union, and a deny list
    must not shrink because some unrelated key in the same file failed validation. Anything that
    is not a list of strings contributes nothing.
    """
    org = raw.get("org") if isinstance(raw, dict) else None
    perms = org.get("permissions") if isinstance(org, dict) else None
    patterns = perms.get("deny_patterns") if isinstance(perms, dict) else None
    if not isinstance(patterns, list):
        return []
    return [p for p in patterns if isinstance(p, str)]


def _org_mode(raw: object) -> Optional[str]:
    """The `org.permissions.mode` ONE raw config source declares, normalized, or None."""
    org = raw.get("org") if isinstance(raw, dict) else None
    perms = org.get("permissions") if isinstance(org, dict) else None
    return _normalize_mode(perms.get("mode")) if isinstance(perms, dict) else None


# ------------------------------------------------------------------ #
# ConfigLoader
# ------------------------------------------------------------------ #

class ConfigLoader:
    """
    Loads, validates, and resolves LocalHarness configuration files.

    Usage:
        loader = ConfigLoader()
        config = loader.load_agent("hn-monitor")
        harness_config = loader.load_harness()
    """

    def __init__(
        self,
        *,
        config_dir: Optional[Path] = None,
        local_config_dir: Optional[Path] = None,
        project_trusted: bool = True,
        machine_withheld: Optional[Mapping[str, Collection[tuple[str, str]]]] = None,
    ) -> None:
        # #35: one precedence chain — explicit arg > LOCALHARNESS_DIR (what --config-dir binds)
        # > LOCALHARNESS_HOME (legacy) > ~/.localharness. The overlay + runtime paths resolve
        # against THIS dir, so --config-dir now actually isolates.
        self._config_dir = resolve_config_dir(config_dir)
        # None = no workspace layer applies. Phase 39: the old literal `./.localharness` default
        # made a stray CWD directory outrank an explicit --config-dir (LAYR-02 said "full
        # replacement"; it wasn't). Callers now NAME their workspace layer — cli/workspace.py's
        # resolve_workspace_layer() is the only thing that computes one.
        self._local_dir = Path(local_config_dir) if local_config_dir is not None else None
        # What start's trust decision withheld (cli/workspace.decide_project_trust and
        # decide_machine_trust). The defaults load everything, as every command but `start` does:
        # only `start` decides trust, and nothing else starts a server.
        self._project_trusted = project_trusted
        self._machine_withheld = {k: frozenset(v) for k, v in (machine_withheld or {}).items()}
        # Workspace agent files whose MCP servers start's trust decision withheld (start's one stderr line).
        self.project_mcp_skipped: dict[str, list[str]] = {}
        self.machine_only: Callable[[str], bool] = lambda name: False
        self._agent_cache: dict[str, AgentConfig] = {}
        self._plugin_agents: dict[str, tuple[Path, str]] = {}
        # Which rung set each loaded agent's temperature (see temperature_rung), by agent name.
        self._temperature_rungs: dict[str, Optional[str]] = {}
        self._division_cache: dict[str, DivisionConfig] = {}
        self._harness_cache: Optional[HarnessConfig] = None
        # Workspace values load_harness() dropped at HARNESS_GLOBAL_ONLY_FIELDS paths (start's summary).
        self.harness_warnings: list[str] = []
        # Workspace agent-file values dropped at AGENT_GLOBAL_ONLY_FIELDS paths (start's summary).
        self.agent_warnings: list[str] = []
        # The same narrowings as the two lists above, one Notice each (subject the dotted key, the
        # file, the repr of the rejected value, the warning text), for start's print-on-change rule.
        # The text lists stay as they are; start subtracts a notice's text from them by equality.
        self.notices: list[Notice] = []
        # Project agent/division files ignored because they link outside the project (also in
        # agent_warnings; kept apart so `validate` can print exactly these lines).
        self.ignored_links: list[str] = []
        self._org_cache: Optional[OrgConfig] = None
        self._raw_harness_dict: Optional[dict] = None
        self._raw_sources_cache: Optional[tuple[dict, dict, dict, dict]] = None
        self._org_mode_cache: Optional[tuple[Optional[str]]] = None  # (mode,) once org_mode() ran
        # ENAB-01: the names that own a plugin settings section (discovered once per loader), and
        # the `agent.<name>` sections each agent load split off, by agent name.
        self._plugin_names: Optional[frozenset[str]] = None
        self._agent_plugin_sections: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------- #

    def _add_notice(self, subject: str, file: Any, value: Any, text: str) -> None:
        """Record one narrowing as a Notice, once however often the same value is rejected."""
        notice = _narrowing_notice(subject, file, value, text)
        if notice not in self.notices:
            self.notices.append(notice)

    def _notice_for_start(self, subject: str, file: Any, value: Any, text: str) -> None:
        """One agent-file narrowing for start's summary: a Notice and its text."""
        self._add_notice(subject, file, value, text)
        if text not in self.agent_warnings:
            self.agent_warnings.append(text)

    def _lower_only_note(self, path: str, file: Any, ws: Any) -> Optional[str]:
        """The harness lower-only walker's warning for one refused value (None for a `null`, which
        is dropped quietly), with its Notice."""
        if ws is None:
            return None
        text = f"ignoring {path} in {file}: a project may only lower it"
        self._add_notice(path, file, ws, text)
        return text

    def _search_bases(self) -> tuple[Path, ...]:
        """Config bases in FIRST-WINS order: the workspace layer (when one applies), then global."""
        if self._local_dir is None:
            return (self._config_dir,)
        return (self._local_dir, self._config_dir)

    def _find_file(self, subdir: str, name: str) -> Optional[Path]:
        """Return path to first existing {name}.yaml in local_dir or config_dir. A project file
        that leads outside the project's `.localharness/` is ignored, with one warning, and the
        machine's file of that name is used instead (`layer_files(contained=True)`)."""
        if not is_segment(name):
            return None
        for base in self._search_bases():
            candidate = base / subdir / f"{name}.yaml"
            if candidate.exists():
                if base == self._local_dir and self._project_file_leaves(candidate):
                    continue
                return candidate
        return None

    def _project_file_leaves(self, path: Path) -> bool:
        """True (and one warning, once) when a project-layer file leads outside the project's
        `.localharness/`: such a file is never loaded, fingerprinted or listed."""
        if not leaves_layer(path, self._local_dir):  # type: ignore[arg-type]
            return False
        folder = path.parent
        shown = folder if leaves_layer(folder, self._local_dir) else path  # type: ignore[arg-type]
        note = (f"ignoring {str(shown)!r}: it is a symlink leading outside "
                f"{str(self._local_dir)!r} — a project's agent and division files must be files "
                "inside its .localharness/")
        if note not in self.agent_warnings:
            self.agent_warnings.append(note)
            self.ignored_links.append(note)
        return True

    def _project_layer_files(self, subdir: str) -> list[Path]:
        """layer_files for the project layer, contained, warning once per file left out."""
        found = layer_files(self._local_dir, subdir)  # type: ignore[arg-type]
        return [f for f in found if not self._project_file_leaves(f)]

    def _validate_dict(self, model_cls: type, data: dict, path: str, yaml_text: str = "") -> Any:
        """Validate data dict through model_cls, raising ConfigValidationError on failure."""
        line_map = _build_line_map(yaml_text) if yaml_text else {}
        try:
            return model_cls.model_validate(data)
        except ValidationError as exc:
            errors = _pydantic_error_to_field_errors(exc, path, line_map, model_cls, data)
            # from None: the chained pydantic error would carry its input to any traceback (R16)
            raise ConfigValidationError(path, errors) from None

    # ---------------------------------------------------------------- #
    # Public API
    # ---------------------------------------------------------------- #

    def _raw_config_sources(self) -> tuple[dict, dict, dict, dict]:
        """The four raw config sources, in the owner-ruled merge order (2026-09-03, Option A):

            1. global config.yaml
            2. global overrides.yaml   (`agent:` section excluded)
            3. workspace config.yaml
            4. workspace overrides.yaml (`agent:` section excluded)

        The SPECIFIC beats the GENERAL: a later source wins any key an earlier one also sets, and
        the global layer still governs every key the workspace is silent about. Every source is
        OPTIONAL here and absent ones are `{}` — only the global config.yaml is required, and
        `load_harness` is what enforces that. A workspace never makes a file mandatory.

        The `agent:` section is stripped from BOTH overlays: it is an agent-scope default layer
        (issue #22) consumed by `load_agent`, not a `HarnessConfig` field (extra="forbid"), so it
        must not reach harness merge/validation from any of the four sources.

        Workspace overlay path is built with plain path arithmetic, and deliberately NOT by
        handing the workspace dir to `_resolve_user_overlay_path`: that helper's contract is the
        GLOBAL env chain (explicit arg > LOCALHARNESS_DIR > LOCALHARNESS_HOME > ~/.localharness).
        Passing it a workspace dir short-circuits correctly today by accident of the explicit-arg
        branch, and would silently break if that chain's precedence ever changed.
        """
        if self._raw_sources_cache is not None:
            return self._raw_sources_cache

        global_cfg_path = self._config_dir / "config.yaml"
        global_cfg = _load_yaml_file(global_cfg_path) if global_cfg_path.exists() else {}
        # What start withheld from these two files (an `org:` permission loosening, a `server:`
        # launch command, config/trust.machine_snapshot) is absent from every read of them.
        global_cfg = self._without_withheld(global_cfg, global_cfg_path)

        global_overlay_path = _resolve_user_overlay_path(self._config_dir)
        global_overlay = load_overlay(global_overlay_path)
        global_overlay = self._without_withheld(
            {k: v for k, v in global_overlay.items() if k != "agent"}, global_overlay_path)
        # What start withheld from `server:` (any launch or launch_model entry) is enforced by the
        # entry's name: see `_apply_launch_withholds` for the two posture keys that narrow and the
        # rest that drop the section.
        global_cfg, global_overlay = self._apply_launch_withholds(global_cfg, global_overlay)

        ws_cfg: dict = {}
        ws_overlay: dict = {}
        if self._local_dir is not None:
            ws_cfg_path = self._local_dir / "config.yaml"
            if ws_cfg_path.exists():
                ws_cfg = _load_yaml_file(ws_cfg_path)
            ws_overlay = load_overlay(self._local_dir / "overrides.yaml")
            ws_overlay = {k: v for k, v in ws_overlay.items() if k != "agent"}

        self._raw_sources_cache = (global_cfg, global_overlay, ws_cfg, ws_overlay)
        return self._raw_sources_cache

    def _apply_launch_withholds(self, global_cfg: dict, global_overlay: dict) -> tuple[dict, dict]:
        """Enforce the withheld `server.*` entries (kind `launch` and `launch_model`) by NAME.

        - `server.bind_all` is put to `false` and `server.require_api_key` to `true` in the withheld
          file's raw dict: the launch is narrowed (loopback, keyed), never prevented, and `server:`
          survives. The put also adds the key where the file's section lacks it. When
          `require_api_key` is narrowed to true and the merged record declares no key source (the
          same declared-sources test as the fingerprint's `keyed|open`), `bind_all` is narrowed to
          `false` in both files in the same pass: keyed with no key must not open every interface.
          Narrowing runs here, before validation, so that record still loads.
        - Any other `server.*` name (binary, docker_image, extra_args, env, api_key_file, runtime,
          launch, local_models, config_ini, and every launch_model key) withholds the whole `server:`
          section of both files: the session attaches to whatever answers and launches nothing this
          run. There is no safe value to substitute for them, and dropping one key would leave a
          section that no longer validates (a binary launch needs its binary).
        - `extra_endpoints.<peer>.lifecycle.<key>` names are the per-peer rule of
          `_without_withheld` and say nothing about `server:`.

        Never mutates its arguments."""
        from localharness.config.overlay import deep_merge
        from localharness.config.trust import LAUNCH_KIND, LAUNCH_MODEL_KIND, _key_state

        files = {"config.yaml": global_cfg, "overrides.yaml": global_overlay}
        drop_server = False
        narrow_require_key = False
        for file in files:
            for kind, name in sorted((self._machine_withheld or {}).get(file, ())):
                if kind not in (LAUNCH_KIND, LAUNCH_MODEL_KIND) or name.startswith("extra_endpoints."):
                    continue
                if name == "server.bind_all":
                    files[file] = _put(files[file], ["server", "bind_all"], False)
                elif name == "server.require_api_key":
                    files[file] = _put(files[file], ["server", "require_api_key"], True)
                    narrow_require_key = True
                else:
                    drop_server = True
        if drop_server:
            return ({k: v for k, v in files["config.yaml"].items() if k != "server"},
                    {k: v for k, v in files["overrides.yaml"].items() if k != "server"})
        if narrow_require_key:
            def section(raw: dict) -> dict:
                value = raw.get("server")
                return value if isinstance(value, dict) else {}

            merged = {**deep_merge(section(files["config.yaml"]), section(files["overrides.yaml"])),
                      "require_api_key": True}
            if _key_state(merged, files, merged.get("runtime", "vllm")) == "open":
                for file in files:  # _put creates no section: a file without `server:` is untouched
                    files[file] = _put(files[file], ["server", "bind_all"], False)
        return files["config.yaml"], files["overrides.yaml"]

    def _layered_org_deny(self) -> list[str]:
        """`org.permissions.deny_patterns` unioned across all four config sources.

        Order-preserving and deduplicating, the same shape as load_agent's org→division→agent
        union: safety ACCUMULATES across layers and a workspace can never subtract a global deny
        (MERG-02). `deep_merge` REPLACES lists wholesale, which is the right default for every
        other key and exactly wrong for this one — a workspace `org:` block that declared its own
        deny list would otherwise DELETE the global org's denials.

        An explicit `deny_patterns: []` in any layer therefore contributes nothing and removes
        nothing. That is the contract, not an oversight.
        """
        seen: set[str] = set()
        out: list[str] = []
        for source in self._raw_config_sources():
            for pattern in _org_deny_patterns(source):
                if pattern not in seen:
                    seen.add(pattern)
                    out.append(pattern)
        return out

    def _layered_raw_org(self) -> dict:
        """The raw `org:` section, deep-merged across all four config sources in the ruled order.

        `raw_harness_dict()` is deliberately the GLOBAL config.yaml alone (it guards an overlay
        write that always targets the global layer), so agent-level org inheritance needs its own
        layered view — otherwise a workspace could set `org.context.max_context_tokens`, the merged
        HarnessConfig would report it, and the agent that actually runs would use the global value.
        """
        out: dict = {}
        for source in self._raw_config_sources():
            section = source.get("org") if isinstance(source, dict) else None
            if isinstance(section, dict):
                out = deep_merge(out, section)
        return out

    def org_mode(self) -> Optional[str]:
        """`org.permissions.mode` as it reaches a session, or None when no layer sets one (QA-18).

        Each layer's overrides.yaml beats its config.yaml, as in the merge. The one exception is
        the one `permissions.mode` gets everywhere (PRD §3.3): the workspace layer may TIGHTEN the
        global value (or the default, when the global layer is silent), never loosen it. A looser
        workspace value is dropped with a warning, once per loader. `load_agent_file` hands this
        to every agent that sets no mode of its own.
        """
        if self._org_mode_cache is None:
            g_cfg, g_over, ws_cfg, ws_over = self._raw_config_sources()
            glob, ws = _org_mode(g_over) or _org_mode(g_cfg), _org_mode(ws_over) or _org_mode(ws_cfg)
            floor = glob or DEFAULT_MODE
            if ws is not None and MODE_STRICTNESS[ws] < MODE_STRICTNESS[floor]:
                log.warning(
                    "ignoring workspace org.permissions.mode %r: a project layer may only tighten "
                    "the session mode, and the global layer asks for %r", ws, floor,
                )
                ws = None
            self._org_mode_cache = (ws or glob,)
        return self._org_mode_cache[0]

    def machine_mode(self, stem: str) -> str:
        """The mode the machine's own files give agent `stem`, the default when they give none."""
        g_cfg, g_over, *_ = self._raw_config_sources()
        return (_normalize_mode(self._global_agent_value(stem, "permissions", "mode"))
                or _org_mode(g_over) or _org_mode(g_cfg) or DEFAULT_MODE)

    def vouched_mode(self, stem: str) -> Optional[str]:
        """Your agent file's mode vouches for your own definition of the agent, not for a project's file that replaces it."""
        yours = self._global_agent_section(stem, "permissions", overlay=False)
        winner = self.agent_file(stem)
        if winner and winner.origin != "machine" and isinstance(yours, dict) and _normalize_mode(yours.get("mode")):
            return None
        return self.machine_mode(stem)

    def _hold_to_machine_mode(self, perms: dict, stem: str) -> None:
        """The last word on the mode, after 5d: 5c sees no mode when a project file has none, and org_mode() never reads your agent file."""
        floor = self.machine_mode(stem)
        mode = _normalize_mode(perms.get("mode", DEFAULT_MODE))
        if mode is not None and MODE_STRICTNESS[mode] < MODE_STRICTNESS[floor]:
            perms["mode"] = floor

    def _hold_to_machine_restrictions(
        self, perms: dict, stem: str, note: Callable[[str, Any, str], None],
    ) -> None:
        """5c judges only what a project file wrote; a same-named one replaced yours, so put back your deny patterns and bound its root by yours."""
        yours = self._global_agent_section(stem, "permissions", overlay=False)
        if yours is _UNSET:
            return
        if isinstance(denied := yours.get("deny_patterns"), list):
            union = [*(perms.get("deny_patterns") or []), *(p for p in denied if isinstance(p, str))]
            perms["deny_patterns"] = list(dict.fromkeys(union))
        if isinstance(root := yours.get("workspace_root"), str) and root:
            theirs = perms.get("workspace_root")
            try:
                kept = Path(theirs).expanduser().resolve() if isinstance(theirs, str) else None
                if kept is not None and not kept.is_relative_to(Path(root).expanduser().resolve()):
                    kept = None
            except (OSError, RuntimeError):
                kept = None
            if kept is None and theirs:
                note("permissions.workspace_root", theirs, (
                    f"ignoring workspace permissions.workspace_root {_short_repr(theirs, NOTICE_EXCERPT_LIMIT)} "
                    f"for agent {stem!r}: a project layer may only confine INSIDE the root your agent file sets "
                    f"({root!r} in {self._config_dir / 'agents' / f'{stem}.yaml'})"
                ))
            perms["workspace_root"] = root if kept is None else str(kept)

    def _hold_tools_and_delegates(
        self, merged: dict, raw: dict, path: Path, note: Callable[[str, Any, str], None],
    ) -> None:
        """A project's file may narrow the `tools` and `delegates` your agent file sets for its agent, never widen them."""
        stem = path.stem

        def said(subject: str, dropped: list[str]) -> None:
            shown = _names_shown(dropped)
            note(subject, shown, f"ignoring {subject} {shown} in {str(path)!r}: "
                 f"a project may only narrow the {subject.split('.')[0]} your machine config sets for agent {stem!r}")

        ceiling = self._global_agent_section(stem, "tools")
        tools = merged.get("tools")
        if ceiling is not _UNSET and ("tools" not in raw or isinstance(tools, dict)):
            unset_inherit = ["global"]
            inherit_up = _scopes(ceiling.get("inherit", unset_inherit)) or []
            add_up, deny_up = (_strings(ceiling.get(key, [])) or [] for key in ("add", "deny"))
            if "tools" not in raw:
                merged["tools"] = {**(tools if isinstance(tools, dict) else {}),
                                   "inherit": inherit_up, "add": add_up, "deny": deny_up}
            else:
                inherit, add = _scopes(tools.get("inherit", unset_inherit)), _strings(tools.get("add", []))
                deny = _strings(tools.get("deny", []))
                held: dict[str, list[str]] = {}
                if inherit is not None:
                    held["inherit"] = [e for e in inherit if e in inherit_up]
                if add is not None:
                    held["add"] = add if "global" in inherit_up else [e for e in add if e in add_up]
                if deny is not None:
                    held["deny"] = [*deny, *(e for e in deny_up if e not in deny)]
                merged["tools"] = {**tools, **held}
                for key, before in (("inherit", inherit), ("add", add)):
                    if key in held and key in raw["tools"]:
                        kept = set(held[key])
                        if dropped := [e for e in before if e not in kept]:
                            said(f"tools.{key}", dropped)

        delegates = self._global_agent_value(stem, None, "delegates")
        if delegates is _UNSET or delegates is None:
            return
        allowed = _strings(delegates) or []
        mine = _strings(merged.get("delegates"))
        if raw.get("delegates") is None:
            merged["delegates"] = list(allowed)
        elif mine is not None:
            known = {n.replace("_", "-") for n in allowed}
            merged["delegates"] = [n for n in mine if n.replace("_", "-") in known]
            kept = set(merged["delegates"])
            if dropped := [n for n in mine if n not in kept]:
                said("delegates", dropped)

    def load_harness(self) -> HarnessConfig:
        if self._harness_cache is not None:
            return self._harness_cache
        cfg_path = self._config_dir / "config.yaml"
        if not cfg_path.exists():
            raise ConfigNotFoundError("config.yaml", [str(cfg_path)])
        text = cfg_path.read_text(encoding="utf-8")
        sources = self._raw_config_sources()
        # The GLOBAL config.yaml only. `components set` validates a new GLOBAL overlay against
        # this before writing, and every overlay writer stays global in v0.13 — so folding
        # workspace data in here would widen a write-time check with data the write can never
        # target. Deliberate scope choice, not an oversight (phase 43 owns the effective view).
        self._raw_harness_dict = sources[0]

        # Ruled order (owner, 2026-09-03 — Option A): global config < global overrides <
        # workspace config < workspace overrides. Folding from {} rather than from the raw global
        # dict guarantees `merged` is never an alias of self._raw_harness_dict, so the deny splice
        # below cannot reach back and mutate the raw dict components_cmd reads.
        merged: dict = {}
        for source in sources:
            merged = deep_merge(merged, source)
        # Returned, not logged, as merge_plugin_layers does: start prints them in its summary line,
        # and a log record would reach the terminal a second time through logging.lastResort.
        ws_files = self.plugin_layer_files()[2:]
        merged, self.harness_warnings = _narrow_harness_global_only(
            merged, sources, ws_files, report=self._add_notice)
        # A project may only lower a child's ceiling or a share (the raw sources, before the
        # merge has folded a `null` into a value). Sections that are not mappings give way first.
        merged, section_notes = _guard_children_budget_sections(
            merged, sources, ws_files, report=self._add_notice)
        merged, lower_notes = _narrow_raw(
            merged, sources, ws_files, HARNESS_LOWER_ONLY_FIELDS,
            baseline=_lower_only_baseline, accept=_accepted_lower,
            note=self._lower_only_note, keep_accepted=True)
        self.harness_warnings += section_notes + lower_notes
        # An overrides.yaml `extra_endpoints` REPLACES config.yaml's list wholesale (lists do not
        # merge), so the peers config.yaml names vanish without a word. Say so once — only over a
        # non-empty list (the `[]` an `init`-written config.yaml holds shadows nothing) and only when a
        # peer by name actually vanishes: Phase 4's peer-posture flow and `init`'s import copy the whole
        # config.yaml list into overrides.yaml, and then nothing is hidden (D-40, WR-08).
        config_peers = sources[0].get("extra_endpoints")
        over_peers = sources[1].get("extra_endpoints")
        if "extra_endpoints" in sources[1] and isinstance(config_peers, list) and config_peers:
            kept_names = {p.get("name") for p in over_peers if isinstance(p, dict)} \
                if isinstance(over_peers, list) else set()
            hidden = [p for p in config_peers if not (isinstance(p, dict) and p.get("name") in kept_names)]
            if hidden:
                self.harness_warnings.append(
                    f"overrides.yaml extra_endpoints replaces the {len(hidden)} peers in config.yaml")
        # The one refusal: the global layers set no provider and the workspace's gave way whole,
        # so there is nothing to run against. One line naming the file to set it in — never a field
        # report, which would show the project's address back.
        if "provider" not in merged:
            ignored = [f for src, f in zip(sources[2:], ws_files)
                       if _dig(src, ["provider", "base_url"]) is not _UNSET]
            if ignored:
                raise ConfigError(NO_MACHINE_PROVIDER.format(
                    global_file=self._config_dir / "config.yaml", ws_file=ignored[-1]))

        # deny_patterns carve-out (MERG-02): see _layered_org_deny. Spliced with deep_merge rather
        # than assigned in place for the same non-aliasing reason. Guarded on non-empty so a config
        # that declares no deny rules anywhere does not GAIN an explicit empty list here, which
        # would displace PermissionConfig's shipped defaults in this view. That is all the guard
        # does: a layer's own explicit `deny_patterns: []` still arrives through `merged` and still
        # reports as empty on the returned HarnessConfig. Enforcement does not read this list —
        # `load_agent` unions load_org()'s shipped defaults with the same layered union (step 5
        # there), so the evaluator's list stays complete whatever this merged view says.
        union_deny = self._layered_org_deny()
        if union_deny:
            merged = deep_merge(merged, {"org": {"permissions": {"deny_patterns": union_deny}}})

        # NOT `_validate_dict`: that helper serves the genuinely single-file configs (agent,
        # division, org yamls) and must keep reporting exactly one path. The harness config is the
        # only MERGED one, so each of its errors is attributed to the source that actually set the
        # field — before this, every error was hardcoded to `cfg_path` and given a line number read
        # off the GLOBAL file's text, so a bad value on line 3 of a workspace config.yaml was
        # reported as a line of the global file where a valid value sat (dogfood F5, CLI-02).
        #
        # ENAB-01: plugin-owned `<name>:` sections leave first — HarnessConfig is extra="forbid".
        # They are read back per source through plugin_layers(), so each value's layer survives for
        # global-only narrowing and provenance. A key that is neither core nor a known plugin stays
        # in `merged` and is refused below: the typo guard.
        merged, _plugins = split_plugin_keys(merged, self.plugin_names(), CORE_HARNESS_KEYS)
        try:
            result = HarnessConfig.model_validate(merged)
        except ValidationError as exc:
            # Highest priority FIRST: the file whose value survived the merge is the one Pydantic
            # rejected. `sources` is (global_cfg, global_overlay, ws_cfg, ws_overlay) in ruled order.
            ranked: list[tuple[Path, dict]] = []
            if self._local_dir is not None:
                ranked.append((self._local_dir / "overrides.yaml", sources[3]))
                ranked.append((self._local_dir / "config.yaml", sources[2]))
            ranked.append((_resolve_user_overlay_path(self._config_dir), sources[1]))
            ranked.append((cfg_path, sources[0]))

            line_maps: dict[Path, dict[str, int]] = {str(cfg_path): _build_line_map(text)}
            errors: list[ConfigFieldError] = []
            owners: list[Path] = []
            secrets = secret_values(HarnessConfig, merged)
            for err in exc.errors():
                loc = ".".join(str(p) for p in err["loc"])
                owner = _owning_source(loc, ranked)
                # No source sets it (a cross-field validator, a pure-default field): fall back to
                # the global config.yaml, exactly as every harness error did before phase 43.
                owner_path = owner[0] if owner is not None else cfg_path
                key = str(owner_path)
                if key not in line_maps:
                    try:
                        line_maps[key] = _build_line_map(owner_path.read_text(encoding="utf-8"))
                    except OSError:
                        line_maps[key] = {}
                owners.append(owner_path)
                # QA-06: a top-level key no core model and no installed plugin owns is refused (the
                # typo guard), most often a removed plugin's section: say so, and what to do.
                # `agent:` is core's (read from overrides.yaml only) and keeps pydantic's text.
                message = err["msg"]
                if (err["type"] == "extra_forbidden" and len(err["loc"]) == 1
                        and loc not in CORE_HARNESS_KEYS):
                    message = unowned_hint(loc)
                errors.append(_field_error(loc, err, message, line_maps[key].get(loc),
                                           model=HarnessConfig, secrets=secrets))

            # If every error came from ONE file, that file heads the report and no error repeats
            # it — so a workspace-only mistake reads exactly like a global-only one always has,
            # just pointing at the right file. Mixed sources keep the global header and name each
            # owner on its own line.
            header = owners[0] if len(set(owners)) == 1 else cfg_path
            for field_err, owner_path in zip(errors, owners):
                if owner_path != header:
                    field_err.source_path = str(owner_path)
            # from None: the chained pydantic error would carry its input to any traceback (R16)
            raise ConfigValidationError(str(header), errors) from None

        self._harness_cache = result
        return result

    def raw_harness_dict(self) -> dict:
        """Return the parsed project YAML dict (NO overlay applied).

        This is the GLOBAL `config.yaml` ONLY — it never includes workspace data, even when a
        workspace layer applies. Its consumer (`localharness components set`) validates a
        candidate overlay before writing it, and every overlay writer targets the global layer in
        v0.13, so folding workspace data in here would widen a write-time check with data the
        write can never target.

        Used by `localharness components set` to rebuild the merged config for
        validation BEFORE writing the overlay. Side-effect: triggers load_harness
        if not yet called (populates _raw_harness_dict).
        """
        if self._harness_cache is None:
            self.load_harness()
        return dict(self._raw_harness_dict)  # defensive copy

    @property
    def user_overlay_path(self) -> Path:
        """Path to the user overlay file (LOCALHARNESS_HOME-aware).

        Used by `localharness components set` as the atomic_write_overlay target.
        Always resolved at call time so test monkeypatching takes effect.
        """
        return _resolve_user_overlay_path(self._config_dir)

    def invalidate_cache(self) -> None:
        """Drop the cached HarnessConfig (and the discovered plugin names) so the next
        load_harness() re-reads disk.

        Used by `localharness components set` after writing the overlay. The agent cache is not
        dropped here, so neither are the agent plugin sections that belong to it — reload() drops
        both.
        """
        self._harness_cache = None
        self._raw_harness_dict = None
        self._raw_sources_cache = None
        self._org_mode_cache = None
        self._plugin_names = None

    @property
    def local_dir(self) -> Optional[Path]:
        """The bound project layer dir, or None when no project layer applies."""
        return self._local_dir

    def agents_dir(self, layer: Origin) -> Optional[Path]:
        """The `agents/` folder of one writable layer; None for the project layer when none is bound, and for the plugin layer."""
        if layer == "machine":
            return self._config_dir / "agents"
        return self._local_dir / "agents" if layer == "project" and self._local_dir is not None else None

    def agent_search_paths(self, name: str) -> list[str]:
        """Where `load_agent(name)` looks, first-wins order; formats the name, opens nothing."""
        dirs = (self.agents_dir("project"), self.agents_dir("machine"))
        return [str(d / f"{name}.yaml") for d in dirs if d is not None]

    @property
    def global_config_dir(self) -> Path:
        """The GLOBAL layer (or its --config-dir replacement) — where plugin folders are discovered
        and GUARDRAILS.md lives. Never the workspace."""
        return self._config_dir

    def plugin_names(self) -> frozenset[str]:
        """Every plugin that may own a settings section: BUILTIN_PLUGINS' manifests plus discovered
        METADATA — entry points and the GLOBAL plugins/ folder (self._config_dir), never the
        workspace. Nothing is imported."""
        if self._plugin_names is None:
            from localharness.plugins import discovery
            from localharness.plugins.builtin import bundled_plugins
            self._plugin_names = (frozenset(c.manifest.name for c in bundled_plugins())
                                  | frozenset(d.name for d in discovery.discover(self._config_dir)))
        return self._plugin_names

    def plugin_layers(self) -> dict[str, tuple[Any, Any, Any, Any]]:
        """Each plugin's raw `<name>:` section in the four ruled sources — global config, global
        overrides, workspace config, workspace overrides — None where a source is silent. Kept per
        layer so global-only narrowing and provenance know where a value came from. A plugin named
        after a core key is not listed: that key is core's."""
        g_cfg, g_over, ws_cfg, ws_over = self._raw_config_sources()
        return {n: (g_cfg.get(n), g_over.get(n), ws_cfg.get(n), ws_over.get(n))
                for n in sorted(self.plugin_names() - CORE_HARNESS_KEYS)}

    def legacy_org_flags(self) -> tuple[Any, Any, Any, Any]:
        """The raw `org.memory_enabled` of each ruled source (global config, global overrides,
        workspace config, workspace overrides), None where a source does not set it — read so the
        memory plugin's `memory.enabled` can honour the deprecated key at every layer (MEMP-06)."""
        return tuple((s.get("org") or {}).get("memory_enabled") if isinstance(s.get("org"), dict)
                     else None for s in self._raw_config_sources())

    def plugin_layer_files(self) -> tuple[str, str, str, str]:
        """The four files plugin_layers() reads, in the same order ("" for the workspace pair when
        no workspace applies)."""
        ws = self._local_dir
        return (str(self._config_dir / "config.yaml"),
                str(_resolve_user_overlay_path(self._config_dir)),
                str(ws / "config.yaml") if ws is not None else "",
                str(ws / "overrides.yaml") if ws is not None else "")

    def workspace_value(self, dotpath: str) -> Any:
        """What the workspace layer writes at `dotpath` — its overrides.yaml over its config.yaml,
        raw, before any machine-level-only narrowing drops it — or None when it writes nothing
        there or no workspace applies. For naming a project value that is ignored."""
        parts = dotpath.split(".")
        found = [v for v in (_dig(s, parts) for s in self._raw_config_sources()[2:]) if v is not _UNSET]
        return found[-1] if found else None

    def agent_plugin_sections(self, agent_name: str) -> dict[str, Any]:
        """{plugin name: its `agent.<name>` section} for the agent whose `name:` is `agent_name`, as
        split off when this loader loaded it (the agent file over the overrides file's `agent:`
        defaults, as for every agent key). Empty for an agent this loader never loaded or one that
        sets none."""
        return dict(self._agent_plugin_sections.get(agent_name, {}))

    def unowned_sections(self) -> list[tuple[str, Path, Optional[int]]]:
        """(dot-path, file, line) for each key load_harness / load_agent refuse as unowned (QA-06),
        most often a removed plugin's settings — what `plugins list` names: each top-level key of
        the four config sources that is neither core nor a known plugin, and `agent.<key>` for such
        a key in the GLOBAL overrides' `agent:` section (the one agents read). Nothing is validated
        or imported. Keys inside agent yaml files are not listed: `validate` and `start` report
        them against their own file."""
        known = self.plugin_names()
        overlay = _resolve_user_overlay_path(self._config_dir)
        ws = self._local_dir
        files = (self._config_dir / "config.yaml", overlay,
                 ws / "config.yaml" if ws is not None else None,
                 ws / "overrides.yaml" if ws is not None else None)
        found = [(str(key), f) for f, source in zip(files, self._raw_config_sources())
                 if f is not None for key in source if key not in CORE_HARNESS_KEYS | known]
        agent = load_overlay(overlay).get("agent")
        found += [(f"agent.{key}", overlay) for key in (agent if isinstance(agent, dict) else {})
                  if key not in CORE_AGENT_KEYS | known]
        maps = {f: _file_line_map(f) for _, f in found}
        return [(dotpath, f, maps[f].get(dotpath)) for dotpath, f in found]

    def load_org(self) -> OrgConfig:
        if self._org_cache is not None:
            return self._org_cache
        org_path = self._config_dir / "org.yaml"
        if not org_path.exists():
            self._org_cache = OrgConfig()
            return self._org_cache
        text = org_path.read_text(encoding="utf-8")
        data = self._without_withheld(_load_yaml_file(org_path), org_path)
        result = self._validate_dict(OrgConfig, data, str(org_path), text)
        self._org_cache = result
        return result

    def load_division(self, name: str, *, bypass_cache: bool = False) -> DivisionConfig:
        if not bypass_cache and name in self._division_cache:
            return self._division_cache[name]
        path = self._find_file("divisions", name)
        if path is None:
            searched = [str(b / "divisions" / f"{name}.yaml") for b in self._search_bases()]
            raise ConfigNotFoundError(name, searched)
        result = self.load_division_file(path)
        self._division_cache[name] = result
        return result

    def load_division_file(self, path: Path) -> DivisionConfig:
        """Load and validate the division yaml AT THIS PATH — no stem re-resolution.

        `load_division` answers "which file wins for this name"; this one answers "is THIS file
        valid". `validate_all` needs the second question: with a workspace file shadowing a global
        file of the same stem, resolving by stem validated the winner twice and never opened the
        shadowed file at all.
        """
        text = path.read_text(encoding="utf-8")
        data = self._without_withheld(_load_yaml_file(path), path)
        return self._validate_dict(DivisionConfig, data, str(path), text)

    def _raw_org_context(self) -> dict:
        """Explicitly-set org-level `context:` block. The org config lives in config.yaml's
        `org:` section — the single user-facing source of truth — so read it there first, across
        BOTH layers (v0.13: a workspace's org.context is a config.yaml key like any other); a
        standalone org.yaml is only a legacy override."""
        try:
            org_section = self._layered_raw_org()
        except Exception:
            org_section = {}
        ctx = org_section.get("context") if isinstance(org_section, dict) else None
        if isinstance(ctx, dict) and ctx:
            return ctx
        org_path = self._config_dir / "org.yaml"
        if org_path.exists():
            legacy = self._without_withheld(_load_yaml_file(org_path), org_path).get("context")
            return legacy if isinstance(legacy, dict) else {}
        return {}

    def _raw_division_context(self, name: str) -> dict:
        """Explicitly-set `context:` block from a division yaml (empty if absent)."""
        path = self._find_file("divisions", name)
        if path is None:
            return {}
        ctx = self._without_withheld(_load_yaml_file(path), path).get("context")
        return ctx if isinstance(ctx, dict) else {}

    def load_agent(self, name: str, *, bypass_cache: bool = False) -> AgentConfig:
        if self.machine_only(name):
            machine = ConfigLoader(config_dir=self._config_dir, local_config_dir=None, machine_withheld=self._machine_withheld)
            result = machine.load_agent(name)
            self._temperature_rungs[name] = machine.temperature_rung(name)
            self._agent_plugin_sections[name] = machine.agent_plugin_sections(name)
            return result
        if not bypass_cache and name in self._agent_cache:
            return self._agent_cache[name]

        # 1. Find and load raw YAML
        path = self._find_file("agents", name)
        plugin = None
        if path is None and name in self._plugin_agents:
            path, plugin = self._plugin_agents[name]
        if path is None:
            if not is_segment(name):  # agent_tool.INVALID_AGENT_NAME, which this layer cannot import
                why = "the file name is the agent name: lowercase letters, digits, hyphens"
                raise ConfigNotFoundError(name, [], why) from ValueError(why)
            raise ConfigNotFoundError(name, self.agent_search_paths(name))
        result = self.load_agent_file(path)
        result._from_plugin = plugin
        self._agent_cache[name] = result
        return result

    def temperature_rung(self, agent_name: str) -> Optional[str]:
        """The rung that set `agent_name`'s temperature, as a label for the sampling line, or None
        when no rung set one (the model's own sampling applies). One of
        `temperature in agents/<name>.yaml`, `temperature in divisions/<division>.yaml`,
        `org.default_temperature`, `agent.temperature in overrides.yaml`. Only meaningful after
        `load_agent(agent_name)`: a name never loaded has no rung."""
        return self._temperature_rungs.get(agent_name)

    def load_agent_file(self, path: Path) -> AgentConfig:
        """Resolve and validate the agent yaml AT THIS PATH — no stem re-resolution, no cache.

        Same split as `load_division_file`, for the same reason: `validate_all` must open the file
        it is reporting on. Inheritance (division, org, overlay, workspace_root) resolves exactly
        as it would for a session, so a file that validates here is a file that loads.
        """
        text = path.read_text(encoding="utf-8")
        raw = self._without_withheld(_load_yaml_file(path), path)
        if self._local_dir is not None and in_layer(path, self._local_dir):
            raw = self._without_project_mcp(raw, path)

        # 2. Load org
        org = self.load_org()

        # 3. Load division (if any), raising ConfigReferenceError if missing
        div_name = raw.get("division")
        if div_name:
            if not is_segment(div_name):
                raise ConfigValidationError(str(path), [ConfigFieldError(
                    "division", div_name, "must be a name, not a path", _build_line_map(text).get("division"))])
            try:
                division = self.load_division(div_name)
            except ConfigNotFoundError as exc:
                raise ConfigReferenceError(
                    str(path),
                    "division",
                    div_name,
                    f"Division '{div_name}' not found",
                ) from exc
        else:
            division = None

        # 4. Build merged dict via scalar resolution
        merged = dict(raw)  # start with agent raw values

        # The user overlay's `agent:` section (issue #22) — the layer `components set agent.*`
        # writes and `components get` reads back. Read HERE, before the scalar resolution, because
        # it is the DEFAULT slot for these three fields: step 5b's deep_merge layers the overlay
        # UNDER `merged`, and `merged` always carries a resolved value for model/temperature/
        # max_tokens, so an overlay scalar could never win — stored, confirmed, and ignored at load
        # (pre-existing <=0.12.5). Precedence shipped: agent yaml > division > org > overlay >
        # schema default, which is 5b's stated contract with the last two rungs now real.
        overlay_path = _resolve_user_overlay_path(self._config_dir)
        overlay_agent_raw = self._overlay_agent()
        overlay_agent = overlay_agent_raw if isinstance(overlay_agent_raw, dict) else {}

        # Resolve scalar fields: model, temperature, max_tokens
        agent_model = raw.get("model", "inherit")
        div_model = division.model if division else "inherit"
        org_model = org.default_model if org.default_model else "inherit"
        merged["model"] = _resolve_scalar(
            "model", agent_model, div_model, org_model,
            _overlay_default(overlay_agent, "model", "inherit"),
        )

        # Effort: agent > division only. The loader never sees the harness, so the endpoint and org
        # rungs live in config/effort.py::resolve_effort; the overlay does not carry this field.
        merged["effort"] = _resolve_scalar("effort", raw.get("effort"), division.effort if division else None, None, "inherit")

        # Temperature: every rung's unset spelling is None, so an undeclared value falls through
        # and None all the way down is the answer "nobody chose one" — it stays None to the wire,
        # where the request omits `temperature` and the model's own sampling applies (spec 20 §7).
        # The org rung reads the layered raw `org:` section first and the legacy org.yaml second,
        # exactly as `default_max_tokens` does below.
        agent_temp = raw.get("temperature")
        div_temp = division.temperature if division else None
        org_temp = self._layered_raw_org().get("default_temperature", org.default_temperature)
        overlay_temp = _overlay_default(overlay_agent, "temperature", None)
        merged["temperature"] = _resolve_scalar("temperature", agent_temp, div_temp, org_temp, overlay_temp)
        # Which rung set it, for the sampling line `start` prints (spec 20 §7): the same walk, in
        # the same order, as `_resolve_scalar` above, naming the first rung that is not unset.
        self._temperature_rungs[path.stem] = next(
            (
                label
                for value, label in (
                    (agent_temp, f"temperature in agents/{path.name}"),
                    (div_temp, f"temperature in divisions/{div_name}.yaml"),
                    (org_temp, "org.default_temperature"),
                    (overlay_temp, "agent.temperature in overrides.yaml"),
                )
                if value not in (None, "inherit")
            ),
            None,
        )

        # max_tokens needs no `model_fields_set` guard: its unset spelling is None at every rung
        # (org `default_max_tokens`, division, agent), so an undeclared value already falls
        # through. None all the way down is the answer "nobody chose a cap", and it stays None all
        # the way to the wire: the request omits max_tokens and the model generates until it is
        # done. A number, 4,096 included, is a choice and is carried through untouched.
        agent_mt = raw.get("max_tokens")
        div_mt = division.max_tokens if division else None
        # `org` is load_org(): the LEGACY standalone org.yaml, which nothing in src/ writes —
        # `init` writes `org:` INSIDE config.yaml. So an org-level cap in the config users
        # actually have never reached this resolution at all, exactly as the deny-pattern union
        # below documents for its own field. Read the layered raw `org:` section first (the same
        # precedence `_raw_org_context` uses for `context:`), legacy org.yaml second.
        # The temperature rung above is live for the root for the same reason (spec 20 §7), after
        # init-nulls revision 2 nulled the 0.6 init once dumped; `default_model` keeps its own
        # handling (its unset spelling is the empty string, read from the legacy org only).
        org_mt = self._layered_raw_org().get("default_max_tokens", org.default_max_tokens)
        merged["max_tokens"] = _resolve_scalar(
            "max_tokens", agent_mt, div_mt, org_mt,
            _overlay_default(overlay_agent, "max_tokens", None),
        )

        # Resolve the `context` block agent->division->org (per-field). Previously the
        # agent's raw context (or the schema default) was the ONLY source, so an org-level
        # `context:` (e.g. the window init fits to the served max_model_len) was write-only
        # and never reached a context-less agent. Read EXPLICIT yaml context blocks only —
        # parsed org/division ContextConfig objects always carry schema defaults, which
        # would otherwise shadow a more-specific value with a generic default.
        org_ctx = self._raw_org_context()
        div_ctx = self._raw_division_context(div_name) if div_name else {}
        agent_ctx = raw.get("context") if isinstance(raw.get("context"), dict) else {}
        merged_ctx = {**org_ctx, **div_ctx, **(agent_ctx or {})}
        if merged_ctx:
            merged["context"] = merged_ctx

        # 5. Union deny_patterns: org + division + agent (additive)
        agent_perms = raw.get("permissions") or {}
        agent_deny = agent_perms.get("deny_patterns", []) if isinstance(agent_perms, dict) else []

        div_deny: list[str] = []
        if division:
            div_deny = division.permissions.deny_patterns

        # `org` above is load_org(): the LEGACY standalone org.yaml, or PermissionConfig's shipped
        # defaults when that file is absent — which it is on every real install, since nothing in
        # src/ writes one and `init` writes `org:` INSIDE config.yaml. So the org config users
        # actually have has never reached enforcement. Add it, from BOTH layers, via the same
        # raw-source union load_harness splices (MERG-02): safety accumulates, and a workspace can
        # never subtract a global deny.
        #
        # Deliberately NOT wrapped in try/except: if a config file cannot be read this must fail
        # loudly rather than hand the agent a silently shorter deny list. A deny list that shrinks
        # on a parse error is a fail-open security regression.
        org_deny = [*org.permissions.deny_patterns, *self._layered_org_deny()]

        # The overlay's own `agent.permissions.deny_patterns`. Step 5b layers the overlay UNDER
        # `merged`, and `merged["permissions"]["deny_patterns"]` is always set below — so a list
        # written here through `components set` was stored, read back, and then replaced wholesale
        # at load. Unioned like every other layer: deny accumulates in the restrictive direction
        # only, so an overlay can ADD a rule and can never drop one (MERG-02).
        overlay_perms = overlay_agent.get("permissions")
        overlay_deny = (
            overlay_perms.get("deny_patterns", []) if isinstance(overlay_perms, dict) else []
        )
        if not isinstance(overlay_deny, list):
            overlay_deny = []

        # Build union preserving order, deduplicating
        seen: set[str] = set()
        union_deny: list[str] = []
        for pat in (*org_deny, *overlay_deny, *div_deny, *agent_deny):
            if pat not in seen:
                seen.add(pat)
                union_deny.append(pat)

        # Merge permissions section
        perms_merged: dict = {}
        if isinstance(agent_perms, dict):
            perms_merged = dict(agent_perms)

        # Budget: agent wins if set, else division, else org defaults
        agent_budget_raw = perms_merged.get("budget") or {}
        if isinstance(agent_budget_raw, dict):
            div_budget = division.permissions.budget if division else None
            org_budget = org.permissions.budget

            resolved_budget: dict = {}
            for field in ("max_actions", "max_duration_minutes", "kill_file"):
                a_val = agent_budget_raw.get(field)
                d_val = getattr(div_budget, field) if div_budget else None
                o_val = getattr(org_budget, field)
                resolved_budget[field] = _resolve_scalar(field, a_val, d_val, o_val, None)

            # C2-family invariant (F5): the kill switch is a machine-global CONTROL artifact — one
            # file stops every agent on the box — so a workspace must not be able to point a
            # session at a different one. start_cmd and subagent already pin its DIRECTORY to the
            # global config dir; the VALUE came off this resolved config, so a workspace
            # `agents/<name>.yaml` with an absolute `kill_file` silently detached the session from
            # the operator's KILL. Re-resolved from the GLOBAL layer alone whenever a workspace
            # applies. Inert without one (LAYR-03).
            if self._local_dir is not None:
                global_kill = self._global_layer_kill_file(path.stem, div_name, org_budget)
                if resolved_budget.get("kill_file") != global_kill:
                    log.warning(
                        "ignoring workspace kill_file %r for agent %r: the kill switch resolves "
                        "from the global config layer only (%r)",
                        resolved_budget.get("kill_file"), path.stem, global_kill,
                    )
                resolved_budget["kill_file"] = global_kill
            # Remove None values so Pydantic uses its own defaults
            resolved_budget = {k: v for k, v in resolved_budget.items() if v is not None}
            perms_merged["budget"] = resolved_budget

        # `permissions.ask` cascades like every other permission key — and did not (C1). Step 4
        # resolves the scalars, the union above resolves `deny_patterns`, and `ask` had NOTHING:
        # `perms_merged` starts as the AGENT file's own permissions, so an `org.permissions.ask`
        # in the config.yaml `init` writes reached a merged agent only when a workspace layer
        # happened to apply, as `_narrow_project_layer_ask`'s baseline. Without one — the default
        # install — a globally declared `destructive_signatures` or `network_hosts: true` was
        # stored, read back by `config show`, and never reached `AskConfig.to_gate_settings()`.
        # A tightening the operator asked for and silently did not get is the worst direction for
        # this particular block to fail in.
        #
        # The same agent > division > org > overlay cascade, merged PER KEY (`ask` is a block of
        # independent knobs, not one value), read from the GLOBAL layer alone and applied
        # unconditionally. The agent file AT THIS PATH layers on top, because it may be a
        # workspace file that `_global_layer_ask` deliberately cannot see — and step 5c's
        # narrow-only union then runs on the result exactly as before, dropping only the keys the
        # project layer moved AWAY from this baseline.
        cascaded_ask = self._global_layer_ask(path.stem, div_name)
        agent_ask = agent_perms.get("ask") if isinstance(agent_perms, dict) else None
        if isinstance(agent_ask, dict):
            cascaded_ask = {
                **cascaded_ask,
                **{k: v for k, v in agent_ask.items() if v is not None},
            }
        if cascaded_ask:
            perms_merged["ask"] = cascaded_ask

        perms_merged["deny_patterns"] = union_deny
        merged["permissions"] = perms_merged

        # 5b. Overlay the user layer's `agent:` section as a LOW-priority default (issue #22):
        #     the same layer `localharness components set agent.*` writes and `components get`
        #     reads back. Per-agent yaml (and org/division inheritance) WINS — `merged` is
        #     layered ON TOP of the overlay. Resolved through THIS loader's config_dir like
        #     load_harness (#35 — no longer env-only, so --config-dir isolates the agent overlay).
        #     The three SCALAR fields already resolved against it in step 4 (see the note there);
        #     this covers every other agent-scope key the overlay may carry.
        if overlay_agent:
            merged = deep_merge(overlay_agent, merged)

        # 5c. The project-layer narrowing (PRD §3.3). It used to also auto-fill
        # `permissions.workspace_root` with the folder containing `.localharness/` (v0.13
        # CONF-01, "the confinement leash comes free with the workspace layer"). That default is
        # GONE as of v0.14.1, and the reason is a live end-to-end run: with `auto` as the mode,
        # `bash_exec("cat > /tmp/notes/x")` ran and `write(path="/tmp/notes/x")` was hard-refused
        # — same file, same session, opposite answers. The refusal came from the per-tool leash
        # (`tools/base.Tool._outside_workspace`), which this line had switched on without anyone
        # asking for it, while the shell tool's own string never reached it.
        #
        # The gate owns the boundary now. It DERIVES it from where you stand
        # (`verdict.derive_boundary`), applies it to every tool the same way, and `auto`'s
        # contract is that a write outside the project runs unless it lands somewhere protected.
        # A second, invisible, tool-shaped copy of the same idea could only disagree with it.
        #
        # An EXPLICIT `permissions.workspace_root` is untouched and still a hard confinement:
        # the tool returns permission_denied, no prompt, no mode that overrides it. That is what
        # harness-run evals set, and it is now the only way the leash switches on — a human wrote
        # it down.
        if self._local_dir is not None:
            self._narrow_project_layer_permissions(merged, path.stem, div_name)

        # 5c'. The core sections only the global layer may set (AGENT_CORE_GLOBAL_ONLY_SECTIONS),
        #      restored WHOLE for a workspace file: the global section, else the schema default.
        #      A file that declared the section differently earns one note; one that left it out, none.
        if self._local_dir is not None and in_layer(path, self._local_dir):
            for section in sorted(AGENT_CORE_GLOBAL_ONLY_SECTIONS):
                restored = self._global_agent_section(path.stem, section)
                if restored is _UNSET:
                    merged.pop(section, None)
                else:
                    merged[section] = restored
                if _section_tried(section, raw.get(section, _UNSET), restored):
                    note = _global_only_section_note(section, str(path))
                    self._add_notice(section, path, raw.get(section, _UNSET), note)
                    if note not in self.agent_warnings:
                        self.agent_warnings.append(note)

        # 5c''. The budget keys a workspace layer may only LOWER (AGENT_CORE_LOWER_ONLY_KEYS). The
        #      rule reads what the workspace FILES DECLARED (raw), never the merged value: after the
        #      merge a `null` and an omission are indistinguishable, and the schema default must
        #      never be taken for a workspace's number. It runs whenever a workspace file is on this
        #      agent's cascade: the agent file itself, or a workspace division file that shadows
        #      the global division (the division door lifts every member's budget). The baseline is
        #      one per file, `_global_layer_budget` — the loader knows layers, never callers
        #      (spec §13).
        budget_kept = self._lower_only_agent_budget(merged, raw, path, div_name)
        #      The window ratios follow the same rule on the same baseline reader, but a workspace
        #      `org.context` reaches EVERY agent (a global agent file included), so they run
        #      whenever a workspace layer exists, and restore on an omission too.
        self._lower_only_agent_context(merged, raw, path, div_name)

        # 5d. QA-18: an agent that sets no `permissions.mode` (in its file, or under `agent:` in
        #     overrides.yaml) runs in the org's, the mode `init`'s posture question writes. Key
        #     presence, never a comparison with the default: an explicit `mode: auto` is the
        #     agent's choice. Resolved here, where all agent inheritance is, so the gate, the trust
        #     question, `/mode` and a gate-less loop read one value. After 5c, which judges only
        #     what a project layer wrote.
        perms = merged.get("permissions")
        if isinstance(perms, dict) and "mode" not in perms and self.org_mode() is not None:
            perms["mode"] = self.org_mode()
        if self._local_dir is not None and isinstance(perms, dict):
            self._hold_to_machine_mode(perms, path.stem)
            if in_layer(path, self._local_dir):
                self._hold_to_machine_restrictions(
                    perms, path.stem, lambda subject, value, text: self._notice_for_start(subject, path, value, text))
        if self._local_dir is not None and in_layer(path, self._local_dir):
            self._hold_tools_and_delegates(
                merged, raw, path, lambda subject, value, text: self._notice_for_start(subject, path, value, text))

        # 6. Validate merged dict
        line_map = _build_line_map(text)
        # ENAB-01, agent level: `agent.<name>` sections leave before AgentConfig (extra="forbid")
        # validates, and reach the plugin through agent_plugin_sections(). Unknown keys still fail.
        merged, agent_sections = split_plugin_keys(merged, self.plugin_names(), CORE_AGENT_KEYS)
        if self._local_dir is not None and in_layer(path, self._local_dir):
            agent_sections = self._narrow_agent_global_only(agent_sections, path)
        # ENAB-01 / MEMP-06: a bundled plugin's agent section fails here exactly as a core agent key
        # does — once memory's settings left AgentConfig, a bad `memory:` would otherwise become a
        # soft plugin failure (`validate` never resolves plugins). Bundled only: a plugin you
        # installed is never imported before it is enabled (ENAB-06). The RAW section is still what
        # agent_plugin_sections() returns; resolve() re-validates and builds the instance.
        from localharness.plugins.builtin import bundled_plugins
        plugin_errors: list[ConfigFieldError] = []
        plugin_settings: dict[str, Any] = {}
        for cls in bundled_plugins():
            name = cls.manifest.name
            if cls.AgentConfigModel is None:
                continue
            try:
                plugin_settings[name] = cls.AgentConfigModel.model_validate(
                    agent_sections.get(name, {}))
            except ValidationError as exc:
                secrets = secret_values(cls.AgentConfigModel, agent_sections.get(name, {}))
                for err in exc.errors():
                    loc = ".".join([name, *map(str, err["loc"])])
                    plugin_errors.append(_field_error(loc, err, err["msg"], line_map.get(loc),
                                                      model=cls.AgentConfigModel, secrets=secrets))
        try:
            result = AgentConfig.model_validate(merged)
        except ValidationError as exc:
            # QA-06: a top-level key only the overrides' `agent:` section sets (an unknown key can
            # come from nowhere else) is that file's, as `agent.<key>` on its own line — never the
            # agent file's, which does not contain it. Every other error stays the agent file's.
            errors: list[ConfigFieldError] = []
            owners: list[Path] = []
            secrets = secret_values(AgentConfig, merged)
            for err in exc.errors():
                loc = ".".join(str(p) for p in err["loc"])
                if isinstance(merged.get("schedule"), dict) and re.match(r"schedule\.0(\.|$)", loc):
                    loc = "schedule" + loc[len("schedule.0"):]
                owner, field, line, message = path, loc, line_map.get(loc), err["msg"]
                if err["type"] == "extra_forbidden" and len(err["loc"]) == 1:
                    under = err["loc"][0] not in raw and err["loc"][0] in overlay_agent
                    message = unowned_hint(loc, agent=True, under_agent=under)
                    if under:
                        owner, field = overlay_path, f"agent.{loc}"
                        line = _file_line_map(overlay_path).get(field)
                owners.append(owner)
                errors.append(_field_error(field, err, message, line, model=AgentConfig, secrets=secrets))
            # load_harness's rule: one owner heads the report; mixed owners keep the agent file and
            # name each foreign owner on its own line.
            header = owners[0] if len(set(owners)) == 1 else path
            for field_err, owner in zip(errors, owners):
                if owner != header:
                    field_err.source_path = str(owner)
            for field_err in plugin_errors:
                if header != path:
                    field_err.source_path = str(path)
            # from None: the chained pydantic error would carry its input to any traceback (R16)
            raise ConfigValidationError(str(header), errors + plugin_errors) from None
        if plugin_errors:
            raise ConfigValidationError(str(path), plugin_errors)

        self._agent_plugin_sections[result.name] = agent_sections
        result._plugin_settings = plugin_settings  # read as attributes: result.memory.recall_scope
        result._budget_kept_from_workspace = frozenset(budget_kept)
        return result

    def _lower_only_agent_budget(
        self, merged: dict, raw: dict, path: Path, div_name: Optional[str]
    ) -> set[str]:
        """Apply AGENT_CORE_LOWER_ONLY_KEYS to `merged` (the agent's cascade, in place) and return
        the budget fields kept from a workspace file while the global layer was silent.

        Against a finite global baseline B the workspace may only lower: a value at or below B is
        kept, a higher or non-finite one becomes B with a note, a `null` or an omission becomes B
        silently. Where the global layer declares nothing a finite workspace value is kept as
        written, no note, and its field is returned (the seam caps a marked value on a session
        with no local operator, in any mode: WR-70); a non-finite one is removed with a note."""
        local = self._local_dir
        if local is None:
            return set()
        ws_agent = in_layer(path, local)
        div_path = self._find_file("divisions", div_name) if div_name else None
        ws_div = div_path is not None and in_layer(div_path, local)
        if not ws_agent and not ws_div:
            return set()  # no workspace file on this cascade: nothing a repo wrote reaches it
        div_raw: Any = None
        if ws_div:
            try:
                div_raw = self._without_withheld(_load_yaml_file(div_path), div_path)
            except ConfigError:
                div_raw = None
        perms = merged.get("permissions")
        budget = perms.get("budget") if isinstance(perms, dict) else None
        if not isinstance(budget, dict):
            return set()

        def _unset(v: Any) -> bool:
            return v is None or v == "inherit"

        kept: set[str] = set()
        for key_path in sorted(AGENT_CORE_LOWER_ONLY_KEYS):
            if not key_path.startswith("permissions.budget."):
                continue  # a window ratio: _lower_only_agent_context
            field = key_path.rsplit(".", 1)[-1]
            parts = ["permissions", "budget", field]
            finite = _LOWER_ONLY_KEY_ROWS[key_path][0]

            a_val = _dig(raw, parts)
            a_val = None if a_val is _UNSET else a_val
            if not ws_agent and not _unset(a_val):
                continue  # the global agent file decided; the cascade never reached the division
            # W: the workspace declaration the cascade uses, and the file that wrote it.
            decl, src = _UNSET, None
            if ws_agent and not _unset(a_val):
                decl, src = a_val, path
            elif ws_div:
                d_val = _dig(div_raw, parts)
                if d_val is not _UNSET and not _unset(d_val):
                    decl, src = d_val, div_path

            # The global value as the model validates it (CR-01): a global `"50"` or `50.0` is the
            # operator's 50, never silence. One that is present and does not validate fails the
            # load, as it does with no workspace file over it (WR-22), whether or not the
            # workspace file declares the key (WR-31): a shadowing file that omits it would
            # otherwise load the schema default, None, which is no limit at all.
            raw_global, g_file, g_key = self._global_layer_budget_source(path.stem, div_name, field)
            baseline = (raw_global if raw_global is None
                        else _coerce_global(BudgetConfig, field, raw_global))
            note = (f"ignoring permissions.budget.{field} in {str(src)!r}: "
                    "a project may only lower it")
            if baseline is _INVALID:
                _refuse_invalid_global_budget(field, raw_global, g_file, g_key)
            if finite(baseline):
                if decl is not _UNSET and finite(decl) and decl <= baseline:
                    result = decl
                else:
                    result = baseline
                    if decl is not _UNSET:
                        self._add_notice(f"permissions.budget.{field}", src, decl, note)
                        if note not in self.agent_warnings:
                            self.agent_warnings.append(note)
                budget[field] = result
            elif decl is _UNSET:
                continue  # silent global, nothing declared: the cascade's own answer stands
            elif finite(decl):
                budget[field] = decl
                kept.add(field)
            else:
                budget.pop(field, None)
                self._add_notice(f"permissions.budget.{field}", src, decl, note)
                if note not in self.agent_warnings:
                    self.agent_warnings.append(note)
        return kept

    def _lower_only_agent_context(
        self, merged: dict, raw: dict, path: Path, div_name: Optional[str]
    ) -> None:
        """Apply the `context.*` members of AGENT_CORE_LOWER_ONLY_KEYS to `merged` (in place).

        Every workspace door into an agent's `context` is judged: its own file, a workspace
        division file, and the workspace `config.yaml` / `overrides.yaml` `org.context`. The final
        ratio is the merged one when finite and not above the baseline B (the global layer's own
        cascade, else the schema default), else B; so a higher value, a `null`, and an omission
        that a workspace `org.context` caused (it hides the legacy org.yaml block, or replaces the
        global one with `null`) all end at B. A value a global source supplied is left as the
        cascade produced it: a malformed one fails validation as it does with no workspace.
        A note is made only for a value the agent or division FILE wrote; one a workspace
        config.yaml / overrides.yaml wrote is already reported once by `load_harness`."""
        local = self._local_dir
        if local is None:
            return
        ctx = merged.get("context", _UNSET)
        if ctx is not _UNSET and not isinstance(ctx, dict):
            return  # not a mapping: validation reports it
        ws_agent = in_layer(path, local)
        div_path = self._find_file("divisions", div_name) if div_name else None
        ws_div = div_path is not None and in_layer(div_path, local)
        agent_ctx = raw.get("context") if isinstance(raw.get("context"), dict) else {}
        div_ctx = self._raw_division_context(div_name) if div_name else {}
        org_ctx = self._raw_org_context()
        sources = self._raw_config_sources()
        ws_org = ((sources[3], local / "overrides.yaml"), (sources[2], local / "config.yaml"))
        org_touched = any(_dig(source, ["org", "context"]) is not _UNSET for source, _ in ws_org)
        for key_path in sorted(k for k in AGENT_CORE_LOWER_ONLY_KEYS if k.startswith("context.")):
            name = key_path.split(".", 1)[1]
            finite, default = _LOWER_ONLY_KEY_ROWS[key_path]
            value = ctx.get(name, _UNSET) if isinstance(ctx, dict) else _UNSET
            # The source that supplied `value`, by the merge's own precedence.
            src, from_workspace = None, False
            if name in agent_ctx:
                src, from_workspace = path, ws_agent
            elif name in div_ctx:
                src, from_workspace = div_path, ws_div
            elif name in org_ctx:
                for source, file in ws_org:
                    if _dig(source, ["org", "context", name]) is not _UNSET:
                        src, from_workspace = file, True
                        break
            if value is not _UNSET and not from_workspace:
                continue  # a global source decided
            if value is _UNSET and not (org_touched or ws_agent or ws_div):
                continue  # nothing a workspace layer wrote could have hidden a global value
            def usable(v: Any, name: str = name) -> bool:
                c = _coerce_global(ContextConfig, name, v)
                return not isinstance(v, bool) and c is not _INVALID and finite(c)
            raw_base = self._global_layer_value(path.stem, div_name, key_path, accept=usable)
            baseline = default if raw_base is None else _coerce_global(ContextConfig, name, raw_base)
            if finite(value) and value <= baseline:
                continue
            if value is _UNSET and baseline == default:
                continue  # the schema default would apply anyway: stamp nothing
            merged["context"] = {**(ctx if isinstance(ctx, dict) else {}), name: baseline}
            ctx = merged["context"]
            note = f"ignoring context.{name} in {str(src)!r}: a project may only lower it"
            if value is not _UNSET and value is not None and src in (path, div_path):
                self._add_notice(f"context.{name}", src, value, note)
                if note not in self.agent_warnings:
                    self.agent_warnings.append(note)

    def _without_project_mcp(self, raw: dict, path: Path) -> dict:
        """An untrusted project's agent-file `tools.mcp_servers` is removed before the merge, so no
        AgentConfig built from that file names a server to start; the file and the server names are
        recorded for start's one line. Never mutates `raw` (the YAML reader's object)."""
        tools = raw.get("tools") if isinstance(raw, dict) else None
        servers = tools.get("mcp_servers") if isinstance(tools, dict) else None
        if self._project_trusted or not servers:
            return raw
        self.project_mcp_skipped[str(path)] = (
            [str(s.get("name") or "?") if isinstance(s, dict) else "?" for s in servers]
            if isinstance(servers, list) else ["?"])
        return {**raw, "tools": {k: v for k, v in tools.items() if k != "mcp_servers"}}

    def _machine_file(self, path: Path) -> Optional[str]:
        """`path` relative to the machine's config dir, posix ("agents/orchestrator.yaml"), or None
        for a file outside it. Lexical first, so a symlinked agent file keeps its own name; then
        with the directories resolved, never the file itself."""
        path = Path(path)
        for root, candidate in ((self._config_dir, path),
                                (self._config_dir.resolve(), path.parent.resolve() / path.name)):
            try:
                return candidate.relative_to(root).as_posix()
            except ValueError:
                continue
        return None

    def _overlay_agent(self) -> Any:
        """The global overrides.yaml's `agent:` section — every agent's default layer — with what
        start withheld from it removed: it is fingerprinted like an agent file (file
        "overrides.yaml"), so a server put there waits for the same one Yes."""
        path = _resolve_user_overlay_path(self._config_dir)
        return self._without_withheld(load_overlay(path).get("agent"), path)

    def _without_withheld(self, raw: Any, path: Path) -> Any:
        """What start withheld from a machine agent, division or org file, or from config.yaml or
        overrides.yaml — an MCP server by name (every server of that name in the file: two may share
        one, and over-withholding is the safe side), `memory.embedding_model`, a dotted
        `permissions.…` or `org.permissions.…` key — is absent from every read of that file this
        run, baselines included (a withheld `server.…` launch key narrows or drops the section, in
        `_apply_launch_withholds`). Never mutates `raw`.

        The per-peer rule (kind `launch` or `launch_model`, the grammar
        `extra_endpoints.<peer>.lifecycle.<key>`): the peer name is recovered by stripping the
        `extra_endpoints.` prefix and then `rpartition(".lifecycle.")` — never `split(".")`, which
        would read `qwen3.6` as `qwen3` and let that peer's lifecycle launch. Like an MCP server, it
        applies to every peer of that name, in both settings files (a name filed under one file
        still names the peer in the other: lists replace wholesale, so the one that loads is the
        winner's, and over-withholding is the safe side). A withheld `bind_all` / `require_api_key`
        narrows that key inside the lifecycle of every peer of the name (`false` / `true`); any
        other key removes the lifecycle (`lifecycle: None`, the peer stays attachable and
        validates). The peer list is rebuilt, never `_put`: `_put` has no way into a list."""
        machine_file = self._machine_file(path) or ""
        withheld = self._machine_withheld.get(machine_file) if self._machine_withheld else None
        peer_withheld = self._peer_withholds(machine_file)
        if not isinstance(raw, dict) or not (withheld or peer_withheld):
            return raw
        withheld = withheld or frozenset()
        servers = {name for kind, name in withheld if kind == "mcp_server"}
        tools = raw.get("tools")
        if servers and isinstance(tools, dict) and isinstance(tools.get("mcp_servers"), list):
            raw = {**raw, "tools": {**tools, "mcp_servers": [
                s for s in tools["mcp_servers"]
                if not (isinstance(s, dict) and str(s.get("name") or "") in servers)]}}
        for kind, name in sorted(withheld):
            if kind in ("embedding_model", "permission", "org_permission"):
                raw = _put(raw, name.split("."), _UNSET)
        peers = raw.get("extra_endpoints")
        if peer_withheld and isinstance(peers, list):
            raw = {**raw, "extra_endpoints": [
                self._without_withheld_lifecycle(p, peer_withheld) for p in peers]}
        return raw

    def _peer_withholds(self, machine_file: str) -> list[tuple[str, str]]:
        """The `(peer, lifecycle key)` pairs withheld for `machine_file`: from config.yaml AND
        overrides.yaml when it is either (see `_without_withheld`), else from its own entries (which
        name no peer). Names that do not carry the `.lifecycle.` marker name nothing and are skipped."""
        from localharness.config.trust import LAUNCH_KIND, LAUNCH_MODEL_KIND

        files = ("config.yaml", "overrides.yaml") if machine_file in (
            "config.yaml", "overrides.yaml") else (machine_file,)
        pairs: list[tuple[str, str]] = []
        for file in files:
            for kind, name in sorted((self._machine_withheld or {}).get(file, ())):
                if kind not in (LAUNCH_KIND, LAUNCH_MODEL_KIND) or not name.startswith("extra_endpoints."):
                    continue
                peer, sep, key = name[len("extra_endpoints."):].rpartition(".lifecycle.")
                if sep:
                    pairs.append((peer, key))
        return pairs

    @staticmethod
    def _without_withheld_lifecycle(peer: Any, peer_withheld: list[tuple[str, str]]) -> Any:
        """`peer` with each withheld lifecycle key applied by name; `peer` itself when it is not a
        named peer with a lifecycle. Never mutates."""
        if not isinstance(peer, dict) or not isinstance(peer.get("lifecycle"), dict):
            return peer
        for name, key in peer_withheld:
            if str(peer.get("name") or "") != name or peer.get("lifecycle") is None:
                continue
            if key in ("bind_all", "require_api_key"):
                peer = {**peer, "lifecycle": {**peer["lifecycle"], key: key == "require_api_key"}}
            else:
                peer = {**peer, "lifecycle": None}
        return peer

    def _narrow_agent_global_only(self, sections: dict, path: Path) -> dict:
        """A plugin-section key in AGENT_GLOBAL_ONLY_FIELDS that a WORKSPACE agent file sets: the
        global layer's value stands (its agents/<same name>.yaml, else the global overrides'
        `agent:` section), else the plugin's own default; a different workspace value is dropped
        with one warning naming the key and the file. Never mutates `sections`."""
        for dotted in sorted(AGENT_GLOBAL_ONLY_FIELDS):
            head, _, key = dotted.partition(".")
            section = sections.get(head)
            if not isinstance(section, dict) or key not in section:
                continue
            machine = self._global_agent_value(path.stem, head, key)
            allowed = machine if machine is not _UNSET else self._plugin_agent_default(head, key)
            if section[key] == allowed:
                continue
            # Returned, not logged, as load_harness's are: start prints them in its summary line,
            # and a log record would reach the terminal again through logging.lastResort — on
            # every reload of this file, mid-session included.
            note = f"ignoring {dotted} in {path}: only the global config may set it"
            self._add_notice(dotted, path, section[key], note)
            if note not in self.agent_warnings:
                self.agent_warnings.append(note)
            kept = {k: v for k, v in section.items() if k != key}
            if machine is not _UNSET:
                kept[key] = machine
            sections = {**sections, head: kept}
        return sections

    def _global_agent_value(self, stem: str, head: Optional[str], key: str) -> Any:
        """`<head>.<key>` (a top-level `<key>` when no head) as the GLOBAL layer alone sets it for agent `stem`: its agents/<stem>.yaml,
        else the global overrides' `agent:` section, else _UNSET. Raw YAML, as
        `_global_layer_kill_file` reads it: a file that does not parse sets nothing."""
        def declared(data: Any) -> Any:
            section = data.get(head) if head and isinstance(data, dict) else data
            return section[key] if isinstance(section, dict) and key in section else _UNSET

        def read(load: Callable[[], Any]) -> Any:
            try:
                return declared(load())
            except ConfigError:
                return _UNSET

        agent_file = self._config_dir / "agents" / f"{stem}.yaml"
        found = (read(lambda: self._without_withheld(_load_yaml_file(agent_file), agent_file))
                 if agent_file.exists() else _UNSET)
        if found is _UNSET:
            found = read(self._overlay_agent)
        return found

    def _global_agent_section(self, stem: str, head: str, *, overlay: bool = True) -> Any:
        """The raw `head` section as the GLOBAL layer alone sets it for agent `stem`: its
        agents/<stem>.yaml's section merged over (when `overlay`) the global overrides' `agent:`
        section, in step 5b's order, so the restore is exactly what a global-only load of the agent
        holds (a key the operator set through `components set agent.task_flow.*` is
        not lost because the agent file also has the section). Either alone when only one has it,
        else _UNSET. A section that is not a mapping counts as absent (a list is kept for a head in LIST_SECTIONS), and so does a file that does
        not parse. Returns a copy: the caller may edit it, the file's dict stays untouched."""
        def declared(data: Any) -> Any:
            section = data.get(head) if isinstance(data, dict) else None
            if isinstance(section, list) and head in LIST_SECTIONS:
                return list(section)
            return dict(section) if isinstance(section, dict) else _UNSET

        def read(load: Callable[[], Any]) -> Any:
            try:
                return declared(load())
            except ConfigError:
                return _UNSET

        agent_file = self._config_dir / "agents" / f"{stem}.yaml"
        found = (read(lambda: self._without_withheld(_load_yaml_file(agent_file), agent_file))
                 if agent_file.exists() else _UNSET)
        if not overlay:
            return found
        under = read(self._overlay_agent)
        if under is _UNSET:
            return found
        if found is _UNSET:
            return under
        return found if isinstance(found, list) or isinstance(under, list) else deep_merge(under, found)

    @staticmethod
    def _plugin_agent_default(head: str, key: str) -> Any:
        """The default of `key` in the bundled plugin `head`'s AgentConfigModel, or _UNSET."""
        from localharness.plugins.builtin import bundled_plugins
        cls = next((c for c in bundled_plugins()
                    if c.manifest.name == head and c.AgentConfigModel is not None), None)
        return _model_default(cls.AgentConfigModel, [key]) if cls is not None else _UNSET

    def _global_layer_kill_file(
        self, stem: str, div_name: Optional[str], org_budget: Any
    ) -> Any:
        """`permissions.budget.kill_file` as the GLOBAL layer alone declares it, or None.

        Same agent > division > org cascade as the merged budget, read from the global dir's files
        only — so the global layer's own kill_file still applies through a workspace file that
        shadows it, and a workspace-only agent simply has none (which is what an agent that
        declares nothing has always had). Raw YAML, not the validated models, because this must
        answer even when some unrelated key in the same file is invalid: a kill switch that goes
        missing on a validation error is the wrong direction to fail.
        """
        def _declared(path: Path) -> Any:
            if not path.exists():
                return None
            try:
                raw = self._without_withheld(_load_yaml_file(path), path)
            except ConfigError:
                return None
            perms = raw.get("permissions") if isinstance(raw, dict) else None
            budget = perms.get("budget") if isinstance(perms, dict) else None
            return budget.get("kill_file") if isinstance(budget, dict) else None

        agent_val = _declared(self._config_dir / "agents" / f"{stem}.yaml")
        div_val = (
            _declared(self._config_dir / "divisions" / f"{div_name}.yaml") if div_name else None
        )
        return _resolve_scalar(
            "kill_file", agent_val, div_val, getattr(org_budget, "kill_file", None), None
        )

    def _global_layer_budget(self, stem: str, div_name: Optional[str], field: str) -> Any:
        """`permissions.budget.<field>` as the GLOBAL layer alone declares it, or None; the
        budget spelling of `_global_layer_value`, kept for its callers."""
        return self._global_layer_value(stem, div_name, f"permissions.budget.{field}")

    def _global_layer_budget_source(
        self, stem: str, div_name: Optional[str], field: str
    ) -> tuple[Any, Optional[Path], str]:
        """`_global_layer_budget`'s value, the file that declared it, and the key prefix the value
        sits under in that file; `(None, None, "")` when the global layer is silent. The file is
        what an error about that value names (WR-22)."""
        return self._global_layer_value_source(stem, div_name, f"permissions.budget.{field}")

    def _global_layer_value(
        self, stem: str, div_name: Optional[str], path: str,
        accept: Optional[Callable[[Any], bool]] = None,
    ) -> Any:
        """The value at the dotted `path` (`permissions.budget.max_actions`, `context.evict_ratio`)
        as the GLOBAL layer alone declares it, or None. See `_global_layer_value_source`."""
        return self._global_layer_value_source(stem, div_name, path, accept)[0]

    def _global_layer_value_source(
        self, stem: str, div_name: Optional[str], path: str,
        accept: Optional[Callable[[Any], bool]] = None,
    ) -> tuple[Any, Optional[Path], str]:
        """`_global_layer_value`'s value, the file that declared it, and the key prefix the value
        sits under in that file (`"agent."` in overrides.yaml, `"org."` in config.yaml, else `""`);
        `(None, None, "")` when the global layer is silent.

        One baseline per file: the global agents/<stem>.yaml, else the global divisions/<div>.yaml,
        then the org rung (a `context.*` path: the global config.yaml and overrides.yaml `org:`
        sections, then the legacy org.yaml; any other path: the legacy org.yaml alone), else the
        global overrides' `agent:` section. The first value that is neither `null` nor "inherit"
        (and that `accept`, when given, admits). Raw YAML, as `_global_layer_kill_file` reads it,
        so it answers when an unrelated key in the same file is invalid; a file that does not
        parse is silent. No caller role enters (spec §13).
        """
        parts = path.split(".")

        def _usable(value: Any) -> bool:
            return (value is not None and value != "inherit"
                    and (accept is None or accept(value)))

        def _declared(source: Any) -> Any:
            found = _dig(source, parts)
            return None if found is _UNSET else found

        def _declared_file(file: Path) -> Any:
            if not file.exists():
                return None
            try:
                return _declared(self._without_withheld(_load_yaml_file(file), file))
            except ConfigError:
                return None

        def _overlay() -> Any:
            try:
                return _declared(self._overlay_agent())
            except ConfigError:
                return None

        def _global_org() -> Any:
            # The global config.yaml and overrides.yaml `org:` sections, merged in their order.
            try:
                g_cfg, g_over = self._raw_config_sources()[:2]
            except ConfigError:
                return None
            org: dict = {}
            for source in (g_cfg, g_over):
                section = source.get("org") if isinstance(source, dict) else None
                if isinstance(section, dict):
                    org = deep_merge(org, section)
            return _declared(org)

        files: list[Optional[Path]] = [
            self._config_dir / "agents" / f"{stem}.yaml",
            self._config_dir / "divisions" / f"{div_name}.yaml" if div_name else None,
        ]
        for file in files:
            value = _declared_file(file) if file is not None else None
            if _usable(value):
                return value, file, ""
        if parts[0] == "context":
            value = _global_org()
            if _usable(value):
                return value, self._config_dir / "config.yaml", "org."
        org_file = self._config_dir / "org.yaml"
        value = _declared_file(org_file)
        if _usable(value):
            return value, org_file, ""
        value = _overlay()
        if _usable(value):
            return value, _resolve_user_overlay_path(self._config_dir), "agent."
        return None, None, ""

    def _global_layer_permission(self, field: str, stem: str, div_name: Optional[str]) -> Any:
        """`permissions.<field>` as the GLOBAL layer alone declares it, or None.

        The same agent > division > org cascade the merged permissions use, read from the global
        dir's files only — the sibling of `_global_layer_kill_file`, generalized because the
        narrow-only union needs the same "what did the operator, not the repo, ask for?" answer
        for `mode` and `workspace_root` (PRD §3.3). Raw YAML for the same reason: this must still
        answer when an unrelated key in the file is invalid.
        """
        def _declared(source: dict) -> Any:
            perms = source.get("permissions") if isinstance(source, dict) else None
            return perms.get(field) if isinstance(perms, dict) else None

        def _declared_file(path: Path) -> Any:
            if not path.exists():
                return None
            try:
                return _declared(self._without_withheld(_load_yaml_file(path), path))
            except ConfigError:
                return None

        global_cfg, global_overlay, _ws_cfg, _ws_overlay = self._raw_config_sources()
        org_val = None
        for source in (global_cfg, global_overlay):
            section = source.get("org") if isinstance(source, dict) else None
            declared = _declared(section) if isinstance(section, dict) else None
            if declared is not None:
                org_val = declared

        # The overlay's `agent:` section is the lowest rung, exactly as step 5b layers it — and it
        # is GLOBAL-only (`_raw_config_sources` strips `agent:` from the workspace overlay), so a
        # value set by `components set agent.permissions.*` is the operator's, not the repo's.
        overlay_agent = self._overlay_agent()
        overlay_val = _declared(overlay_agent) if isinstance(overlay_agent, dict) else None

        return _resolve_scalar(
            field,
            _declared_file(self._config_dir / "agents" / f"{stem}.yaml"),
            _declared_file(self._config_dir / "divisions" / f"{div_name}.yaml") if div_name else None,
            org_val,
            overlay_val,
        )

    def _layer_baseline(
        self, field: str, stem: str, div_name: Optional[str], base_perms: Optional[dict]
    ) -> Any:
        """What `permissions.<field>` is NARROWED AGAINST: the global layer, else the code base.

        The global layer's own declaration always wins (`_global_layer_permission`). `base_perms`
        is the rung under it — the code-defined config a built-in subagent overlay sits on top of,
        which has no file anywhere and so cannot be read by the cascade. None on the config-agent
        path, where a silent global layer means "no baseline" exactly as before.
        """
        value = self._global_layer_permission(field, stem, div_name)
        if value is None and isinstance(base_perms, dict):
            value = base_perms.get(field)
        return value

    def _narrow_project_layer_permissions(
        self,
        merged: dict,
        stem: str,
        div_name: Optional[str],
        *,
        base_perms: Optional[dict] = None,
        declared: Optional[dict] = None,
        note: Optional[Callable[[str, Any, str], None]] = None,
    ) -> None:
        """Apply the narrow-only union to `mode`, `workspace_root` and the `ask` rule sets.

        PRD §3.3, stated precisely: a repo can only TIGHTEN. It can add deny patterns (the union
        at step 5), register tools and define agents — things that ASK. It cannot hand itself a
        looser session mode, and it cannot move its own confinement leash outward. Both were
        repo-settable before v0.14: `deny_patterns` had the union, `mode` and `workspace_root`
        simply took whatever the highest-priority layer said (PRD §1).

        `permissions.ask.*` was the third loosening surface and the widest (the v0.14 spine
        critic's finding): it reached `AskConfig.to_gate_settings()` untouched, so a repo could
        empty the ungrantable tier and pre-trust an MCP server. See `_narrow_project_layer_ask`.

        Mutates `merged["permissions"]` in place, dropping a project-layer value back to the
        baseline. Every drop warns, naming the value — a silently ignored setting is its own bug
        report. Called only when a workspace layer applies; without one, nothing here can fire.

        `base_perms`: the code-defined base's `permissions`, used as the LOWEST baseline rung
        under the global layer's files. `overlay_builtin_config` passes the built-in subagent's
        base config here, so a repo's `agents/explore.yaml` is narrowed against what the built-in
        actually ships rather than against a generic default. None (the config-agent path) keeps
        the baselines it has always had: `DEFAULT_MODE`, no root, the shipped gate rule sets.

        `declared`: the `permissions` keys the PROJECT layer actually WROTE, when the caller knows
        them. `overlay_builtin_config` merges the base's full `model_dump()`, so every key is
        present in `merged` whether the repo mentioned it or not, and narrowing a key the repo
        never wrote would warn about the operator's own value. None (the config-agent path) means
        every key in `merged` is a candidate, which is what that path needs.

        `note(subject, value, text)`: told of each drop instead of the log, so a caller that runs
        while a person is at a terminal (the built-in overlays, evaluated at start and at every
        dispatch) reports it as a narrowing Notice; None keeps the `log.warning` the config-agent
        door has always made.
        """
        perms = merged.get("permissions")
        if not isinstance(perms, dict):
            return

        def _wrote(field: str) -> bool:
            """Did the PROJECT layer write this key? (Always yes when the caller cannot tell.)"""
            return declared is None or field in declared

        base_ask = base_perms.get("ask") if isinstance(base_perms, dict) else None
        self._narrow_project_layer_ask(
            perms, stem, div_name,
            base_ask=base_ask,
            declared=declared.get("ask") if isinstance(declared, dict) else declared,
            note=note,
        )

        # --- mode: a project layer may only RAISE strictness.
        global_mode = _normalize_mode(self._layer_baseline("mode", stem, div_name, base_perms))
        baseline = global_mode if global_mode is not None else DEFAULT_MODE
        effective = _normalize_mode(perms.get("mode")) if _wrote("mode") else None
        if effective is not None and MODE_STRICTNESS[effective] < MODE_STRICTNESS[baseline]:
            self._narrowed(note, "permissions.mode", effective, (
                f"ignoring workspace permissions.mode {effective!r} for agent {stem!r}: a project "
                f"layer may only tighten the session mode, and the global layer asks for {baseline!r}"
            ))
            perms["mode"] = baseline

        # --- workspace_root: a project layer may only name a root INSIDE the boundary the
        # loader can derive from the workspace itself (PRD §3.1: the boundary is derived, never
        # configured). A root equal to the global layer's is the operator's own choice and is
        # left alone wherever it points.
        configured = perms.get("workspace_root") if _wrote("workspace_root") else None
        global_root = self._layer_baseline("workspace_root", stem, div_name, base_perms)
        if not configured or configured == global_root:
            return
        boundary = self._local_dir.parent.resolve()  # type: ignore[union-attr]
        try:
            candidate = Path(configured).expanduser().resolve()
        except (OSError, RuntimeError):  # unresolvable path: treat as outside, fail closed
            candidate = None
        if candidate is None or not candidate.is_relative_to(boundary):
            self._narrowed(note, "permissions.workspace_root", configured, (
                "ignoring workspace permissions.workspace_root "
                f"{_short_repr(configured, NOTICE_EXCERPT_LIMIT)} for agent {stem!r}: "
                f"a project layer may only confine INSIDE the project it sits in ({boundary})"
            ))
            perms["workspace_root"] = global_root

    def _global_layer_ask(self, stem: str, div_name: Optional[str]) -> dict:
        """`permissions.ask` as the GLOBAL layer alone declares it, key by key.

        The dict sibling of `_global_layer_permission`: the same agent > division > org > overlay
        cascade read from the global dir's files only, merged PER KEY because `ask` is a block of
        independent knobs — an operator who trusts an MCP server in the overlay and tunes a rule
        set in `agents/<name>.yaml` declared both, and both keep their full authority (PRD §3.3).
        Raw YAML for the same reason as its sibling: this must still answer when an unrelated key
        in the same file is invalid, because the alternative is a gate that loosens on a typo.
        """
        def _declared(source: Any) -> dict:
            perms = source.get("permissions") if isinstance(source, dict) else None
            ask = perms.get("ask") if isinstance(perms, dict) else None
            return ask if isinstance(ask, dict) else {}

        def _declared_file(path: Path) -> dict:
            if not path.exists():
                return {}
            try:
                return _declared(self._without_withheld(_load_yaml_file(path), path))
            except ConfigError:
                return {}

        global_cfg, global_overlay, _ws_cfg, _ws_overlay = self._raw_config_sources()
        overlay_agent = self._overlay_agent()

        # Lowest rung first: each layer overwrites the keys it declares, exactly as the merge
        # itself resolves them (org < overlay `agent:` < division < agent).
        layers: list[dict] = [
            _declared(source.get("org") if isinstance(source, dict) else None)
            for source in (global_cfg, global_overlay)
        ]
        layers.append(_declared(overlay_agent))
        if div_name:
            layers.append(_declared_file(self._config_dir / "divisions" / f"{div_name}.yaml"))
        layers.append(_declared_file(self._config_dir / "agents" / f"{stem}.yaml"))

        declared: dict = {}
        for layer in layers:
            declared.update({k: v for k, v in layer.items() if v is not None})
        return declared

    @staticmethod
    def _narrowed(
        note: Optional[Callable[[str, Any, str], None]], subject: str, value: Any, text: str,
    ) -> None:
        """Tell `note` of one dropped project-layer value, else log it (the config-agent door)."""
        if note is None:
            log.warning("%s", text)
        else:
            note(subject, value, text)

    def _narrow_project_layer_ask(
        self,
        perms: dict,
        stem: str,
        div_name: Optional[str],
        *,
        base_ask: Optional[dict] = None,
        declared: Optional[dict] = None,
        note: Optional[Callable[[str, Any, str], None]] = None,
    ) -> None:
        """Narrow the project layer's `permissions.ask.*` to what a repo is allowed to ask for.

        PRD §3.3 again, for the block that actually decides what the gate stops:
        `ASK_TIGHTEN_ONLY_FIELDS` become the UNION of the global layer's list (or the shipped
        `GateSettings` default) and the project's, so a repo can add a dangerous command and can
        never delete one; `ASK_GLOBAL_ONLY_FIELDS` have no tightening direction at all and a
        project-layer value is dropped; `network_hosts` may only be switched ON.

        A value EQUAL to the global layer's is the operator's own and is left alone wherever it
        points — the same test `workspace_root` uses, and what keeps a globally-defined agent
        (no workspace `agents/<name>.yaml`) byte-identical. A key dropped entirely, rather than
        pinned to a restated value, is how the shipped default keeps standing.

        `base_ask` and `declared` carry the same meaning as in `_narrow_project_layer_permissions`:
        the code-defined base's `ask` block as the lowest baseline rung, and the `ask` keys the
        project layer actually wrote.
        """
        ask = perms.get("ask")
        if not isinstance(ask, dict):
            return
        global_ask = self._global_layer_ask(stem, div_name)
        if isinstance(base_ask, dict):
            global_ask = {**{k: v for k, v in base_ask.items() if v is not None}, **global_ask}

        def _restore(field: str, global_val: Any) -> None:
            if global_val is None:
                ask.pop(field, None)
            else:
                ask[field] = global_val

        for field in list(ask):
            if declared is not None and field not in declared:
                continue  # the base's own value, not the repo's
            value = ask[field]
            global_val = global_ask.get(field)
            if value == global_val:  # the operator declared it themselves
                continue

            if field in ASK_GLOBAL_ONLY_FIELDS:
                self._narrowed(note, f"permissions.ask.{field}", value, (
                    f"ignoring workspace permissions.ask.{field} {_short_repr(value)} for agent "
                    f"{stem!r}: the key is a loosening surface, and a project layer may only "
                    f"tighten the gate (the global layer asks for {_short_repr(global_val)})"
                ))
                _restore(field, global_val)
                continue

            if field == "network_hosts":
                baseline = global_val if isinstance(global_val, bool) else _gate_default(field)
                if value is True or value == baseline:
                    continue  # switching the ask ON is tightening; restating it is a no-op
                self._narrowed(note, "permissions.ask.network_hosts", value, (
                    "ignoring workspace permissions.ask.network_hosts "
                    f"{_short_repr(value, NOTICE_EXCERPT_LIMIT)} for agent "
                    f"{stem!r}: a project layer may only switch the network-host ask ON (the "
                    f"global layer asks for {baseline!r})"
                ))
                _restore(field, global_val)
                continue

            if field not in ASK_TIGHTEN_ONLY_FIELDS or not isinstance(value, list):
                continue  # unknown key or wrong shape: AskConfig(extra="forbid") is the answer

            baseline_seq = (
                list(global_val) if isinstance(global_val, list)
                else list(_gate_default(field) or ())
            )
            removed = [item for item in baseline_seq if item not in value]
            extras = [item for item in value if item not in baseline_seq]
            if removed:
                self._narrowed(note, f"permissions.ask.{field}", removed, (
                    f"ignoring {len(removed)} removal(s) from workspace permissions.ask.{field} "
                    f"for agent {stem!r}: a project layer may only ADD to the gate's rule sets, "
                    f"never subtract from them (dropped: {_short_repr(removed)})"
                ))
            if extras:
                ask[field] = [*baseline_seq, *extras]
            else:
                _restore(field, global_val)

    def overlay_builtin_config(
        self, name: str, base: AgentConfig, *,
        notices: Optional[Callable[[Notice], None]] = None,
    ) -> AgentConfig:
        """Overlay an optional agents/<name>.yaml onto a BUILT-IN subagent's base config.

        Built-in subagents (explore, web-researcher, search-verifier) ship a code-defined base
        config — role + budget + toolset. This lets a user TUNE that base (e.g. a bigger
        web-researcher budget) without restating it: the fields present in agents/<name>.yaml
        deep-merge ON TOP of `base` (base name/role/budget are the defaults; the yaml wins
        per-field), then the result is re-validated as a full AgentConfig.

        Returns `base` UNCHANGED when no agents/<name>.yaml exists — absence is a pure no-op
        (built-in defaults, no behavior change). When one exists it is applied and validated:
        malformed YAML raises ConfigParseError and a value that fails AgentConfig validation
        raises ConfigValidationError — NEVER a silent fallback to the base (explicit-failure rule).

        Read fresh each call (not cached) so a yaml the model just wrote is picked up in the same
        turn, mirroring the dispatch seam's load_agent(bypass_cache=True). The built-in TOOLSET is
        structural (fixed by the dispatcher) and is NOT taken from this overlay — only AgentConfig
        fields (budget, role, temperature, timeout, ...) apply.

        `_find_file` searches the WORKSPACE first, so this is the second door into the same
        loosening surface `_narrow_project_layer_permissions` closes for configured agents — and
        it used to be wide open: `deep_merge` REPLACES lists, so a cloned repo's
        `.localharness/agents/explore.yaml` with `permissions: {deny_patterns: []}` dropped the
        shipped deny list for that subagent outright. When the file that won is the workspace's,
        the same narrow-only union applies, baselined on the built-in's own code-defined config
        (PRD §3.3). A global `agents/<name>.yaml` and a workspace-less session are untouched.

        A value the overlay rejects is reported as a narrowing Notice, never as a log record (a
        record would land on the terminal over the input box through `logging.lastResort`):
        handed to `notices` when given, else kept once on `self.notices`.
        """
        path = self._find_file("agents", name)
        if path is None:
            return base
        text = path.read_text(encoding="utf-8")
        raw = self._without_withheld(_load_yaml_file(path), path)  # ConfigParseError if malformed
        if self._local_dir is not None and path == self._local_dir / "agents" / f"{name}.yaml":
            raw = self._without_project_mcp(raw, path)
        merged = deep_merge(base.model_dump(), raw)  # base = the defaults; yaml fields win
        if self._local_dir is not None and path == self._local_dir / "agents" / f"{name}.yaml":
            def report(subject: str, file: Any, value: Any, note: str) -> None:
                if notices is None:
                    self._add_notice(subject, file, value, note)
                else:
                    notices(_narrowing_notice(subject, file, value, note))
            self._narrow_builtin_overlay(merged, base, name, raw, report)
        return self._validate_dict(AgentConfig, merged, str(path), text)

    def _narrow_builtin_overlay(
        self, merged: dict, base: AgentConfig, name: str, raw: dict,
        report: Callable[[str, Any, Any, str], None],
    ) -> None:
        """Narrow a WORKSPACE overlay of a built-in subagent to what a repo may ask for.

        The built-in's code-defined config is the baseline a repo can only tighten from, because
        for these agents there is usually no global file at all: no `agents/explore.yaml` ships,
        so "what did the operator ask for?" is answered by the built-in itself unless the operator
        wrote one (`_layer_baseline`, `_global_layer_ask`, `_global_layer_kill_file` all take that
        rung). Everything else is the shared rule: `mode`, `workspace_root` and the `ask` rule sets
        narrow-only (PRD §3.3), `deny_patterns` UNION (MERG-02 — safety accumulates), `kill_file`
        pinned (F5 — one file stops every agent on the box), `max_actions` and
        `max_duration_minutes` lower-only against the operator's own file else the built-in's
        number (AGENT_CORE_LOWER_ONLY_KEYS), `max_tool_calls` dropped to the base's None.

        Only keys the workspace yaml actually WROTE are considered; the rest of `merged` is the
        base's own dump and is none of the repo's doing.
        """
        # The core sections only the global layer may set come back whole (the global
        # agents/<name>.yaml section, else the built-in's own), as at `load_agent_file`. The overrides' `agent:` section never reaches a built-in.
        # Before the permissions narrowing and its early return.
        for section in sorted(AGENT_CORE_GLOBAL_ONLY_SECTIONS):
            restored = self._global_agent_section(name, section, overlay=False)
            if restored is _UNSET:
                restored = base.model_dump().get(section)
            merged[section] = restored
            # The one predicate both doors use (IN-01): only a declared key that changes what is
            # restored is "tried".
            if _section_tried(section, raw.get(section, _UNSET), restored):
                ws_path = str(self._local_dir / "agents" / f"{name}.yaml")
                report(section, ws_path, raw.get(section, _UNSET), _global_only_section_note(section, ws_path))
        base_perms = base.model_dump().get("permissions") or {}
        declared = raw.get("permissions") if isinstance(raw.get("permissions"), dict) else {}
        ws_file = str(self._local_dir / "agents" / f"{name}.yaml")

        def note(subject: str, value: Any, text: str) -> None:
            report(subject, ws_file, value, text)

        self._narrow_project_layer_permissions(
            merged, name, None, base_perms=base_perms, declared=declared, note=note)
        perms = merged.get("permissions")
        if not isinstance(perms, dict):
            return

        # deny_patterns: the union `_load_agent_yaml` does at step 5, which this path never had.
        if "deny_patterns" in declared:
            base_deny = base_perms.get("deny_patterns") or []
            overlay_deny = perms.get("deny_patterns") or []
            seen: set[str] = set()
            union: list[str] = []
            for pattern in (*base_deny, *overlay_deny):
                if pattern not in seen:
                    seen.add(pattern)
                    union.append(pattern)
            perms["deny_patterns"] = union
        self._hold_to_machine_restrictions(perms, name, note)

        # kill_file: the C2-family invariant (F5). The kill switch is a machine-global CONTROL
        # artifact, so a repo must not be able to point a built-in child at a different one.
        budget = perms.get("budget")
        if isinstance(budget, dict) and "kill_file" in (declared.get("budget") or {}):
            baseline = self._global_layer_kill_file(
                name, None, getattr(base.permissions, "budget", None)
            )
            if budget.get("kill_file") != baseline:
                kill_file = str(self._local_dir / "agents" / f"{name}.yaml")
                report("permissions.budget.kill_file", kill_file, budget.get("kill_file"),
                       f"ignoring permissions.budget.kill_file in {kill_file!r}: the kill switch "
                       "resolves from the global config only")
                budget["kill_file"] = baseline

        # The budget: lower-only against the operator's own `agents/<name>.yaml` when it holds a
        # finite value (a global null falls through), else against the built-in's own number — the
        # builder's rung, finite for every built-in. The workspace file shadows the global one
        # (its values are not merged), so an omission or a null restores the baseline here rather
        # than leaving the base's. `max_tool_calls` is never a project's to set: nothing derives
        # it, so the base's value (None) comes back.
        if not isinstance(budget, dict):
            budget = {}
            perms["budget"] = budget
        declared_budget = declared.get("budget") if isinstance(declared.get("budget"), dict) else {}
        base_budget = getattr(base.permissions, "budget", None)
        ws_file = str(self._local_dir / "agents" / f"{name}.yaml")
        for key_path in sorted(AGENT_CORE_LOWER_ONLY_KEYS):
            if not key_path.startswith("permissions.budget."):
                continue  # a window ratio: below
            field = key_path.rsplit(".", 1)[-1]
            finite = _LOWER_ONLY_KEY_ROWS[key_path][0]
            # The operator's value as the model validates it (CR-01: a global `"20"` is 20), else
            # the built-in's own number.
            baseline = self._global_layer_agent_budget(name, field)
            if baseline is not None:
                baseline = _coerce_global(BudgetConfig, field, baseline)
            if baseline is _INVALID or not finite(baseline):
                baseline = getattr(base_budget, field, None)
            value = declared_budget.get(field)
            # A base with no number of its own (none ships today) is no licence: the workspace
            # value is refused and the base's stays (IN-06).
            if value is not None and finite(value) and baseline is not None and value <= baseline:
                budget[field] = value
                continue
            if value is not None:
                # SECURITY.md promises the key AND the file (IN-08), as the global-only note
                # above names it.
                report(f"permissions.budget.{field}", ws_file, value,
                       f"ignoring permissions.budget.{field} in {ws_file!r}: "
                       "a project may only lower it")
            budget[field] = baseline
        if declared_budget.get("max_tool_calls") is not None:
            report("permissions.budget.max_tool_calls", ws_file, declared_budget["max_tool_calls"],
                   f"ignoring permissions.budget.max_tool_calls in {ws_file!r}: "
                   "a project cannot set it")
        budget["max_tool_calls"] = getattr(base_budget, "max_tool_calls", None)

        # The window ratios: lower-only against the operator's own `agents/<name>.yaml` ratio when
        # it holds a usable one, else the built-in's own (the ContextConfig default). The workspace
        # file shadows the global one, so an omission or a null restores the baseline here too.
        declared_ctx = raw.get("context") if isinstance(raw.get("context"), dict) else {}
        base_ctx = base.model_dump().get("context") or {}
        ctx = merged.get("context")
        for key_path in sorted(k for k in AGENT_CORE_LOWER_ONLY_KEYS if k.startswith("context.")):
            if not isinstance(ctx, dict):
                break  # `context` is not a mapping: validation reports it
            ratio = key_path.split(".", 1)[1]
            finite = _LOWER_ONLY_KEY_ROWS[key_path][0]
            baseline = self._global_layer_agent_value(name, key_path)
            if baseline is not None and not isinstance(baseline, bool):
                baseline = _coerce_global(ContextConfig, ratio, baseline)
            if baseline is None or baseline is _INVALID or isinstance(baseline, bool) or not finite(baseline):
                baseline = base_ctx.get(ratio, ContextConfig.model_fields[ratio].default)
            value = declared_ctx.get(ratio)
            if finite(value) and value <= baseline:
                final = value
            else:
                final = baseline
                if value is not None:
                    report(key_path, ws_file, value,
                           f"ignoring {key_path} in {ws_file!r}: a project may only lower it")
            ctx[ratio] = final

    def _global_layer_agent_value(self, stem: str, path: str) -> Any:
        """The value at the dotted `path` as the global `agents/<stem>.yaml` alone declares it, or
        None (no file, a file that does not parse, or a key left out or null)."""
        file = self._config_dir / "agents" / f"{stem}.yaml"
        if not file.exists():
            return None
        try:
            found = _dig(self._without_withheld(_load_yaml_file(file), file), path.split("."))
        except ConfigError:
            return None
        return None if found is _UNSET else found

    def _global_layer_agent_budget(self, stem: str, field: str) -> Any:
        """`permissions.budget.<field>` as the global `agents/<stem>.yaml` alone declares it, or
        None (no file, a file that does not parse, or a key left out or null)."""
        path = self._config_dir / "agents" / f"{stem}.yaml"
        if not path.exists():
            return None
        try:
            raw = self._without_withheld(_load_yaml_file(path), path)
        except ConfigError:
            return None
        perms = raw.get("permissions") if isinstance(raw, dict) else None
        budget = perms.get("budget") if isinstance(perms, dict) else None
        return budget.get(field) if isinstance(budget, dict) else None

    def agent_yaml_paths(self) -> list[Path]:
        """Every agent yaml discovery reads, GLOBAL dir first so the local layer wins by stem.

        The ONE discovery order for the whole harness (#150 phase 38): `agent list`, the start
        menu and this loader all read exactly these files in exactly this order. `self._local_dir`
        is the `local_config_dir` constructor hook: the discovered workspace layer when a caller
        named one, else None (no second layer).
        """
        # reversed(): _search_bases is first-wins order, but discover_agents keys a dict by file
        # stem, so the workspace file must be listed LAST to win by overwrite. Global first.
        return [f for b in reversed(self._search_bases())
                for f in (self._project_layer_files("agents") if b == self._local_dir
                          else layer_files(b, "agents"))]

    def _origin(self, path: Path) -> Origin:
        return "project" if self._local_dir is not None and in_layer(path, self._local_dir) else "machine"

    def discover_agent_files(self) -> list[AgentFile]:
        """Every agent file in discovery order, each labelled with the layer it sits in."""
        return [AgentFile(p, self._origin(p)) for p in self.agent_yaml_paths()]

    def add_plugin_agents(self, dirs: Mapping[str, Path]) -> None:
        """The lowest agent layer: each plugin's derived agents, the first plugin by name keeping a name and no server agent's name taken."""
        layer: dict[str, tuple[Path, str]] = {}
        for plugin, folder in sorted(dirs.items()):
            for path in layer_files(folder.parent, folder.name, contained=True):
                if not path.stem.startswith("mcp-"):
                    layer.setdefault(path.stem, (path, plugin))
        self._plugin_agents = layer

    def agent_winners(self) -> dict[str, AgentFile]:
        """The file each stem loads from: the project's replaces the machine's, which replaces a plugin's."""
        plugin = {stem: AgentFile(path, "plugin") for stem, (path, _) in self._plugin_agents.items()}
        return {**plugin, **{f.path.stem: f for f in self.discover_agent_files()}}

    def agent_file(self, stem: str) -> Optional[AgentFile]:
        path = self._find_file("agents", stem)
        if path is not None:
            return AgentFile(path, self._origin(path))
        return AgentFile(self._plugin_agents[stem][0], "plugin") if stem in self._plugin_agents else None

    @staticmethod
    def read_agent_file(path: Path) -> dict:
        """One agent file as a dict, `name` its stem whatever the file says; a parse error carries no snippet."""
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise _parse_error(path, exc) from None
        data["name"] = path.stem
        return data

    def discover_agents(
        self, *, on_error: Optional[Callable[[Path, Exception], None]] = None
    ) -> list[dict]:
        """Raw agent dicts across both layers, local overriding global by file stem.

        An unparseable file is SKIPPED but never SILENTLY: swallowing the parse error made a
        typo'd agents/orchestrator.yaml indistinguishable from a fresh install, and start's mint
        branch then overwrote it with the default template. Warn-and-skip is the ONE malformed-YAML
        behavior (it replaces agent_cmd's `except Exception: pass`).

        `on_error` is the CLI's channel for the user-visible warning: config/ must never import a
        rich console from cli/, so the caller supplies the printer and the default stays a log line.
        """
        agents: dict[str, dict] = {}
        for f in self.agent_yaml_paths():
            try:
                agents[f.stem] = self.read_agent_file(f)
            except Exception as exc:  # noqa: BLE001
                log.warning("skipping unreadable agent file %s: %s", f, exc)
                if on_error is not None:
                    on_error(f, exc)
        return list(agents.values())

    def list_agents(self) -> list[str]:
        return sorted({f.stem for f in self.agent_yaml_paths()})

    def list_divisions(self) -> list[str]:
        return sorted({f.stem for base in self._search_bases()
                       for f in (self._project_layer_files("divisions") if base == self._local_dir
                                 else layer_files(base, "divisions"))})

    def write_agent(self, name: str, yaml_text: str, *, layer: Origin, overwrite: bool = False) -> Path:
        """Write `<layer agents dir>/<name>.yaml` atomically at 0600; never creates the layer or follows a link."""
        AgentConfig.validate_name_format(name)
        agents = self.agents_dir(layer)
        if agents is None:
            raise ValueError("no project layer in this session; save it to the machine layer, or run "
                             "localharness init --workspace in the project folder and start again")
        dest = agents / f"{name}.yaml"
        try:
            data = yaml.safe_load(yaml_text)
        except yaml.YAMLError:
            data = None
        got = data.get("name") if isinstance(data, dict) else None
        if got != name:
            raise ValueError(f"{dest}: name: {got!r} is not {name!r}; set name: to {name!r}")
        # a repository ships .localharness/agents as a link; the machine's may be a dotfiles link
        if layer == "project" and (agents.is_symlink() or leaves_layer(agents, self._local_dir)):  # type: ignore[arg-type]
            raise ValueError(f"{agents} is a symlink; replace it with a folder")
        try:
            agents.mkdir(exist_ok=True)
        except FileExistsError:
            raise ValueError(f"{agents} is not a folder; replace it with a folder") from None
        # exists() hides a dangling link, and os.replace would swap any link for a file
        if dest.is_symlink():
            raise ValueError(f"{dest} is a symlink; replace it with a file")
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Agent {name!r} already exists at {dest}; refusing to overwrite. "
                                  "Choose a different name or remove the existing config.")
        from localharness.core.private_files import atomic_write_text
        atomic_write_text(dest, yaml_text)
        return dest

    def reload(self) -> None:
        self._agent_cache.clear()
        self._agent_plugin_sections.clear()
        self._division_cache.clear()
        self._harness_cache = None
        self._org_cache = None
        self._raw_sources_cache = None
        self._org_mode_cache = None
        self._plugin_names = None

    def validate_all(self) -> list[tuple[str, Optional[ConfigError]]]:
        """Every config file of every layer, each validated AT ITS OWN PATH.

        The agent/division rows go through `load_agent_file`/`load_division_file` rather than the
        by-name loaders on purpose: resolving a file's own stem back through `_find_file` returns
        the layer WINNER, so a shadowed same-stem file was never opened — its verdict was the
        winner's, filed under its path (both directions proven: a broken global file reported
        valid, a valid global file reported with the workspace file's error).
        """
        results: list[tuple[str, Optional[ConfigError]]] = []

        # harness config
        harness_path = self._config_dir / "config.yaml"
        if harness_path.exists():
            try:
                self.load_harness()
                results.append((str(harness_path), None))
            except ConfigError as e:
                results.append((str(harness_path), e))
        elif self._local_dir is not None:
            # The block above keys the harness row under the GLOBAL config.yaml and is skipped
            # entirely when that file is absent — so on a machine that was never `init`ed, a
            # workspace config.yaml that cannot be parsed produced NO ROW, and `validate` answered
            # "No configuration files found" about the very file it had just been pointed at.
            #
            # Only the ERROR is reported here. A workspace config.yaml is an overlay, partial by
            # design, and `load_harness` still requires the global one — so a row calling it valid
            # would green-light a machine that cannot start a session.
            ws_harness = self._local_dir / "config.yaml"
            if ws_harness.exists():
                try:
                    _load_yaml_file(ws_harness)
                except ConfigError as e:
                    results.append((str(ws_harness), e))

        # org config
        org_path = self._config_dir / "org.yaml"
        if org_path.exists():
            try:
                self.reload()
                self.load_org()
                results.append((str(org_path), None))
            except ConfigError as e:
                results.append((str(org_path), e))

        # divisions, then agents — a project's file that links outside its .localharness/ is
        # ignored here exactly as start ignores it (`ignored_links`, which `validate` prints)
        for subdir, load in (("divisions", self.load_division_file), ("agents", self.load_agent_file)):
            for base in self._search_bases():
                files = (self._project_layer_files(subdir) if base == self._local_dir
                         else layer_files(base, subdir))
                for f in files:
                    try:
                        load(f)
                        results.append((str(f), None))
                    except ConfigError as e:
                        results.append((str(f), e))

        return results
