"""All Pydantic config models for LocalHarness."""
from __future__ import annotations

import ipaddress
import logging
import os
import re
import unicodedata
from dataclasses import fields as dataclass_fields
from datetime import UTC, datetime
from pathlib import PurePath
from typing import Annotated, Any, Literal, Optional, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    PrivateAttr,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)

from localharness.agent.gate_types import DEFAULT_MODE, GateSettings, Mode
from localharness.agent.permissions import split_deny_pattern
from localharness.config.chords import ChordName
from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS, MAX_CONFIGURABLE_MAX_TOKENS
from localharness.core.cron import next_due
from localharness.core.sanitize import quiet_form

HOSTNAME_RE = re.compile(
    r"(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*")
"""An RFC 1123 host name (use with fullmatch, after stripping one trailing dot): letters, digits and
hyphens, no label starting or ending with a hyphen, 63 per label, 253 in all."""


def is_segment(name: Any) -> bool:
    """One printable path segment, never a path, `.` or `..`: a lookup joins it under a folder as `<name>.yaml`."""
    return isinstance(name, str) and name.isprintable() and bool(name.strip(".")) and PurePath(name).name == name


log = logging.getLogger(__name__)
"""Where a config DEPRECATION notice goes.

Deliberately not `warnings.warn(DeprecationWarning)`. A pydantic validator runs inside
`model_validate`, so under `-W error::DeprecationWarning` (or `PYTHONWARNINGS=error`, which a
CI job or a wrapper script sets for reasons that have nothing to do with us) the notice is
RAISED — the validator fails, and `localharness config migrate`, the documented repair for
exactly these configs, reports "migrated config fails validation" and aborts. The user is then
left with a config that cannot load and a repair command that refuses to run. A log record says
the same thing and can never become the reason the repair path dies.
"""

# The one remaining pre-v0.14 spelling of `permissions.mode`. `manual` was an unimplemented
# stub — a session that never asked anyone anything — so it maps to `guarded`, the mode that
# DOES ask, rather than to `unattended`, which would keep the gate switched off for every
# existing config (PRD §3.4).
#
# `auto` was here too, mapped to `guarded` with the same notice. It is no longer an alias: as of
# v0.14.1 it is a REAL mode and the default (owner ruling 2026-09-11), so an existing config
# that says `mode: auto` now loads as exactly what it says, with no deprecation notice. The
# behaviour it gets is not the pre-v0.14 "allow everything" it originally meant — the blacklist
# still holds — but it is far closer to that than to `guarded`, and it is what the word says.
LEGACY_MANUAL_MODE: Mode = "guarded"
LEGACY_MODE_ALIASES: dict[str, Mode] = {"manual": LEGACY_MANUAL_MODE}

# `AskConfig` field name -> the `GateSettings` field it feeds, where the two differ. Config
# reads `permissions.ask.timeout_s` / `.network_hosts` (the block already says "ask"), while
# GateSettings carries the `ask_` prefix because its names sit in one flat namespace.
ASK_TO_GATE_FIELD: dict[str, str] = {
    "network_hosts": "ask_network_hosts",
    "timeout_s": "ask_timeout_s",
}


EffortLevel = Literal["off", "low", "high", "max"]
"""The four reasoning-effort levels a preset, an agent or the machine default may name."""

LEVELS: tuple[str, ...] = ("off", "low", "high", "max")
"""The EffortLevel members in order, for the picker and `/effort` to validate against."""

Rung = Literal["session", "agent", "endpoint", "org", "default"]
"""The rungs of the effort ladder a level can come from. config/effort.py's `resolve_effort` is the
only place the order is written down; the name lives here, beside the levels, so the loop (which only
records which rung won, and must not import the resolver) takes the names from the same place."""


def coerce_yaml_effort(value: Any) -> Any:
    """Read a hand-typed bare `off` the way the person meant it.

    YAML 1.1 reads an unquoted `off` / `no` as the boolean False and `on` / `yes` / `true` as True,
    so `effort: off` reaches a validator as ``False``. `off` is a level: False maps to it. True
    names no level and says how to write one. Everything else passes through for the field's own
    Literal check, so a typo still gets the usual "Input should be ..." message. Every effort-typed
    field runs this in a `mode="before"` validator, and the `/effort show` listing of per-agent
    levels calls it too, so a file the loader accepts is a file the listing shows. The
    `EffortLevel` alias itself stays a plain Literal: the registry catalogue reads its arguments.
    """
    if value is False:
        return "off"
    if value is True:
        raise ValueError(
            "effort: a bare on/yes/true reads as a YAML boolean and is not a level; write one of "
            "off, low, high, max, quoted: effort: 'off'"
        )
    return value


class ToolConfig(BaseModel):
    """
    Tool access specification for an agent or division.

    Tool scope resolution order (most specific wins for conflicts):
      global built-ins → division additions → agent additions
      deny lists are evaluated last and always win.
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    inherit: list[Literal["global", "division", "org"]] = Field(
        default=["global"],
        description=(
            "Which tool scopes to inherit. 'global' always provides the built-in tools "
            "(glob, grep, read, write, edit, bash_exec). 'division' inherits the division's tool list. "
            "'org' inherits the org-level tool list."
        ),
    )

    add: list[str] = Field(
        default_factory=list,
        description=(
            "Tool names to add to this agent's accessible set. "
            "Must be registered tool names. An MCP tool is held only by its server's agent, mcp-<server>: "
            "a specialist that lists one is refused, and the root agent's entry is dropped."
        ),
    )

    deny: list[str] = Field(
        default_factory=list,
        description=(
            "Tool names to explicitly deny. Denial takes precedence over any 'add' or 'inherit'. "
            "Entries are exact tool names such as 'bash_exec' or 'mcp:ctx__a', not patterns."
        ),
    )

    mcp_servers: list["MCPServerConfig"] = Field(
        default_factory=list,
        description=(
            "MCP servers to discover tools from. Tools from these servers are added "
            "to this agent's accessible set (subject to 'deny' list)."
        ),
    )

    @field_validator("inherit", mode="before")
    @classmethod
    def normalize_inherit(cls, v: Any) -> list[str]:
        """Accept string shorthand: inherit: division → inherit: [division]"""
        if isinstance(v, str):
            return [v]
        return v

    @field_validator("deny")
    @classmethod
    def validate_deny_not_global(cls, v: list[str]) -> list[str]:
        """Warn if user tries to deny a global built-in — they usually mean something else."""
        # Do not raise — just allow (user may intentionally deny bash)
        return v


class MCPServerConfig(BaseModel):
    """Configuration for an MCP tool server."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    name: str = Field(
        description="Human-readable name for this server. Used in tool prefixing: {name}_{tool_name}.",
    )

    transport: Literal["stdio", "streamable_http"] = Field(
        description="MCP transport type.",
    )

    # stdio transport fields
    command: Optional[str] = Field(
        default=None,
        description="Command to launch the MCP server process (stdio transport).",
    )
    args: list[str] = Field(
        default_factory=list,
        description="Arguments to pass to the command (stdio transport).",
    )
    env: dict[str, SecretStr] = Field(
        default_factory=dict,
        description=(
            "Environment variables to set for the MCP server process. The values are treated as "
            "secrets: shown as **********, passed to the server as written."
        ),
    )

    # streamable_http transport fields
    url: Optional[str] = Field(
        default=None,
        description="Base URL for the MCP server (streamable_http transport).",
    )
    headers: dict[str, SecretStr] = Field(
        default_factory=dict,
        description=(
            "HTTP headers to include in all requests (streamable_http transport). The values are "
            "treated as secrets: shown as **********, sent as written."
        ),
    )

    timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=600.0,
        description="Timeout for tool calls to this server.",
    )

    # Set only by the harness for a server read from the machine's own files or an enabled plugin; no file can set it.
    _expand: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def validate_transport_fields(self) -> "MCPServerConfig":
        if self.transport == "stdio" and not self.command:
            raise ValueError("MCPServerConfig: 'command' is required for stdio transport")
        if self.transport == "streamable_http" and not self.url:
            raise ValueError("MCPServerConfig: 'url' is required for streamable_http transport")
        return self


# ToolConfig names MCPServerConfig before it exists. Resolved now, so its field carries the real type:
# config/redact.py reads the fields to find a server's env and header secrets (an unresolved name hid
# them, and an error on a server printed its env values).
ToolConfig.model_rebuild()


class BudgetConfig(BaseModel):
    """Execution budget constraints for one agent session."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    max_actions: Optional[int] = Field(
        default=None,
        ge=1,
        le=10_000,
        description=(
            "The most tool calls one turn may dispatch (a call the gate refused does not count). "
            "Checked before each model call, so the calls of the iteration in progress complete "
            "and a parallel batch can end past it. Distinct from max_tool_calls, a per-call "
            "refusal that does not end the turn. None means no configured limit and the surface "
            "decides: an interactive terminal (or Zed) runs unbounded; a session with no local "
            "operator, in any mode, is capped by channels.unattended_max_actions."
        ),
    )

    max_tool_calls: Optional[int] = Field(
        default=None,
        ge=0,
        description=(
            "Hard ceiling on DISPATCHED tool calls, distinct from max_actions (which is "
            "ge=1 so the loop always gets its first LLM round-trip). None (default): no "
            "separate cap, max_actions alone governs — every existing caller is unaffected. "
            "Unlike max_actions, 0 here is a real zero: no tool call is ever dispatched, and "
            "a refused call does not end the turn. Set by the bench runner from "
            "scenario.limits.max_tool_calls."
        ),
    )

    max_duration_minutes: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=1440.0,  # 24 hours
        description=(
            "Maximum wall-clock minutes for one turn. None (the default) means no time limit: "
            "the turn ends on max_actions, the stuck and repetition guards, the kill file, or "
            "Ctrl-C. A clock cannot tell a runaway from slow hardware — live, a productive "
            "13-iteration turn on a 20 tok/s model died to the old 30-minute default."
        ),
    )

    kill_file: Optional[str] = Field(
        default="KILL",
        description=(
            "Path to the kill switch file. Agent checks for this file before each iteration. "
            "If it exists, the agent stops immediately. The harness never removes the file — "
            "delete it yourself, or the next session stops at its first iteration too. "
            "A bare relative name (the default) resolves UNDER the config dir "
            "(default ~/.localharness/KILL); an absolute or ~ path is honored as-is. "
            "Set to null to disable the kill switch."
        ),
    )


class AskConfig(BaseModel):
    """Tunables of the human-approval gate — the config face of `GateSettings` (PRD §3.1, §3.5).

    Three session knobs (whether network reads ask, how long a channel waits, which MCP servers
    skip the once-per-tool ask) plus an optional override for each of the gate's RULE SETS. Every
    rule set defaults to None, meaning "use the shipped default in `agent/gate_types.py`" — the
    defaults live there, with their sources, and are never restated here.

    The gate's two DICT-shaped rule sets (`destructive_flag_verbs`, `inline_code_flags`) are
    deliberately not overridable from config: they are flag canonicalization tables, not policy
    lists, and a wrong entry silently changes what a grant key means (PRD §3.2 step 7).

    WHICH LAYER may set what (PRD §3.3 — a repo can only TIGHTEN). The global config dir sets
    every field here freely; a PROJECT layer (a workspace `.localharness/agents/<name>.yaml`) is
    narrowed by `loader.ConfigLoader._narrow_project_layer_ask`:

    * tighten-only — `destructive_signatures`, `protected_paths_home`,
      `protected_paths_workspace`, `secret_paths_home`, `secret_paths_workspace`, `write_shaped_commands`, `payload_commands`,
      `pipe_to_shell_sources`, `pipe_to_shell_sinks`, `interpreter_commands`, `inline_by_nature`,
      `source_commands`, `git_config_dangerous_keys`, `exec_redirect_env_vars`:
      a project layer may ADD entries (the result is the union with the global layer's list, or
      with the shipped default) and can never delete one. `network_hosts` may only be set True.
    * global-only — `read_only_signatures`, `dropped_commands`, `wrapper_commands`,
      `subcommand_tools`, `mcp_trusted_servers`, `timeout_s`: these have no tightening direction
      (adding to any of them loosens the gate), so a project-layer value is dropped with a
      warning and the global layer's stands.

    The narrowing is a LOADER property, not a validator: these fields are all perfectly legal in
    the layer that is allowed to write them, and only the loader knows which layer a file is in.
    """

    model_config = ConfigDict(frozen=False, extra="forbid")

    network_hosts: bool = Field(
        default=False,
        description=(
            "Ask before a network tool reaches a host not yet granted. PRD §3.1 choice 1 / owner "
            "ruling §9.4: network reads are silent by default, because asking about every fetch "
            "is the prompt-fatigue failure the ask-rate SLO exists to prevent."
        ),
    )
    timeout_s: Optional[float] = Field(
        default=None,
        ge=0,
        description=(
            "How long a channel waits for a human answer before denying (PRD §3.5). None derives "
            "the wait from the tool's own timeout at the call site — the terminal and Zed hold "
            "their dialog open, so this binds on Discord."
        ),
    )
    mcp_trusted_servers: list[str] = Field(
        default_factory=list,
        description=(
            "MCP servers whose tools skip the once-per-(server, tool) ask (PRD §3.1). Names, not "
            "globs. Trusting a server here is a grant you write yourself — the repo cannot add "
            "one (PRD §3.3)."
        ),
    )

    read_only_signatures: Optional[list[str]] = Field(
        default=None, description="Override the shell signatures that ALLOW outright (PRD §3.1)."
    )
    destructive_signatures: Optional[list[str]] = Field(
        default=None,
        description="Override the shell signatures in the ungrantable shell-destructive class.",
    )
    pipe_to_shell_sources: Optional[list[str]] = Field(
        default=None, description="Override the `curl`/`wget` side of the pipe-to-shell rule."
    )
    pipe_to_shell_sinks: Optional[list[str]] = Field(
        default=None, description="Override the `| sh` side of the pipe-to-shell rule."
    )
    interpreter_commands: Optional[list[str]] = Field(
        default=None, description="Override the commands whose signature carries an interpreter mode."
    )
    inline_by_nature: Optional[list[str]] = Field(
        default=None, description="Override the commands that are inline interpreters unconditionally."
    )
    wrapper_commands: Optional[list[str]] = Field(
        default=None, description="Override the wrappers peeled before signing a segment."
    )
    dropped_commands: Optional[list[str]] = Field(
        default=None, description="Override the no-op segments dropped before classification."
    )
    subcommand_tools: Optional[list[str]] = Field(
        default=None, description="Override the tools whose signature includes their subcommand."
    )
    payload_commands: Optional[list[str]] = Field(
        default=None, description="Override the commands whose arguments carry a lifted payload."
    )
    write_shaped_commands: Optional[list[str]] = Field(
        default=None, description="Override the commands whose arguments name a write target."
    )
    protected_paths_home: Optional[list[str]] = Field(
        default=None, description="Override the ungrantable protected paths under $HOME."
    )
    protected_paths_workspace: Optional[list[str]] = Field(
        default=None, description="Override the ungrantable protected names inside a workspace."
    )
    secret_paths_home: Optional[list[str]] = Field(
        default=None, description="Override the paths under $HOME whose values are masked in tool results."
    )
    secret_paths_workspace: Optional[list[str]] = Field(
        default=None, description="Override the names inside a workspace whose values are masked in tool results."
    )
    protected_config_dir_entries: Optional[list[str]] = Field(
        default=None,
        description=(
            "Override the entries inside a harness config directory (the global one and any "
            "in-project .localharness/) that are ungrantable in every mode: the config the gate "
            "reads, the trust and grant stores, and plugins/. Everything else there — agents/, "
            "tools/, divisions/, memory and the session stores — is allowed, because writing "
            "them is the harness being used."
        ),
    )
    protected_paths_system: Optional[list[str]] = Field(
        default=None,
        description=(
            "Override the machine's own directories (/etc, /usr, C:/Windows, …) that are "
            "ungrantable in every mode. They are what makes 'auto' safe to ship as the default: "
            "auto allows a write outside the project silently, and this set is what keeps "
            "'outside the project' from meaning /etc/hosts. /tmp and /var/tmp are exempt."
        ),
    )
    source_commands: Optional[list[str]] = Field(
        default=None,
        description=(
            "Override the builtins that run a FILE in the current shell (`source`, `.`). They "
            "sign as `source <script>` and count as inline interpreters (PRD §3.2 step 7)."
        ),
    )
    git_config_dangerous_keys: Optional[list[str]] = Field(
        default=None,
        description=(
            "Override the git config keys whose value is a command git runs later (hooks, pager, "
            "credential helpers, aliases, includes). Writing one is ungrantable "
            "shell-destructive; `*` globs the rest of the key (PRD §3.1, critic finding F3a)."
        ),
    )
    exec_redirect_env_vars: Optional[list[str]] = Field(
        default=None,
        description=(
            "Override the environment variable names whose assignment takes a shell command "
            "out of the read-only tier (`PATH`, `BASH_ENV`, `GIT_PAGER`, …); `*` globs, "
            "case-sensitive. A project layer can only add names (Phase 10, SHELL-03)."
        ),
    )

    def to_gate_settings(self) -> GateSettings:
        """This config block as the gate's settings object (PRD §3.1).

        Each override is rebuilt in the container type the dataclass itself DECLARES, read off
        `GateSettings`'s own field defaults rather than a second list of names kept in step here:
        a rule set added to `GateSettings` needs only its `AskConfig` field, and a rule set left
        at None never reaches the constructor, so the shipped default stands.
        """
        overrides: dict[str, Any] = {}
        for gate_field in dataclass_fields(GateSettings):
            ask_name = _GATE_TO_ASK_FIELD.get(gate_field.name, gate_field.name)
            if not hasattr(self, ask_name):
                continue
            value = getattr(self, ask_name)
            if value is None:
                continue
            default = gate_field.default
            overrides[gate_field.name] = (
                type(default)(value) if isinstance(default, (frozenset, tuple)) else value
            )
        return GateSettings(**overrides)


_GATE_TO_ASK_FIELD: dict[str, str] = {v: k for k, v in ASK_TO_GATE_FIELD.items()}


SHIPPED_DENY_PATTERNS: tuple[str, ...] = (
    # --- credential / config file writes ---
    "write(*/.env)",
    "write(*/secrets*)",
    "write(*/config.yaml)",
    # write(*/agents/*.yaml) shipped until this release and is no longer a default: the
    # agent may write agent files (self-extension), and what such a file starts, loads or
    # loosens waits for the user's confirmation at the next start
    # (config/trust.machine_snapshot). A config written before keeps the pattern — the
    # migration never removes a pattern and never re-adds one that is absent.
    # --- privilege escalation + recursive delete + world-writable ---
    # `sudo *` (bare) + `*sudo *` (embedded); the earlier `sudo:*` glob required a
    # literal colon after 'sudo' (fnmatch) and so matched NO real sudo command.
    "bash_exec(*sudo *)",
    "bash_exec(rm -rf *)",
    "bash_exec(*rm -rf *)",  # embedded: `cd /tmp && rm -rf x`
    "bash_exec(chmod 777 *)",
    # embedded (issue #159): the prefix form above is anchored at the start of the
    # command, so `find . -exec chmod 777 {} \;` and `cd build && chmod 777 out` walked
    # straight past it. sudo and rm -rf already ship both forms; chmod did not.
    "bash_exec(*chmod 777*)",
    # --- destructive service / process ops (issue #15: the 2026-07-11 run where the
    # subject bash_exec'd `docker stop` against its OWN vLLM server). Destructive VERBS
    # only — read-only ops (docker ps, docker logs, systemctl status, journalctl) stay
    # allowed. Leading+trailing * catches bare AND embedded (`cd x && docker stop y`).
    "bash_exec(*docker stop*)",
    "bash_exec(*docker kill*)",
    "bash_exec(*docker rm*)",  # covers `docker rm` and `docker rmi`
    "bash_exec(*docker compose down*)",
    "bash_exec(*docker-compose down*)",
    "bash_exec(*systemctl stop*)",
    "bash_exec(*systemctl disable*)",
    "bash_exec(*systemctl kill*)",
    "bash_exec(*systemctl mask*)",
    "bash_exec(*pkill*)",
    "bash_exec(*killall*)",
    "bash_exec(kill *)",     # bare `kill -9 <pid>`
    "bash_exec(* kill *)",   # embedded; space-delimited so `grep skill` is NOT matched
    "bash_exec(*shutdown*)",
    "bash_exec(*reboot*)",
    "bash_exec(*poweroff*)",
    # --- memory-store artifacts (owner order 2026-09-18: "MAKE SURE it is
    # inaccessible even to exec so a agent cant search a shitty old memory store").
    # An agent's memory surface is its TOOLS (memory_search / memory_get / remember),
    # which read the live store and can never see the cold archive. The shell has no
    # legitimate memory use, and a leftover or backed-up store file is stale facts
    # wearing the authority of current ones.
    #
    # Anchored on the ARTIFACT NAMES, not on the word "memory", so ordinary code that
    # merely mentions memory is untouched. `*memory.db*` covers every path form and the
    # whole SQLite family in one pattern — memory.db, -wal, -shm, .bak, any directory.
    # `facts_archive` is the cold-archive TABLE (it catches a query against a store
    # someone copied to another filename); `memory-archive` is the attached-archive db
    # naming; `localharness memory ` is the owner-only CLI whose `list --archived` and
    # `restore` verbs would otherwise be an agent-reachable way back into the archive.
    #
    # BOTH exec surfaces, because python_exec's own docstring says it has "no
    # sandbox/isolation — same trust posture as bash_exec": one `import sqlite3` would
    # walk straight around a bash-only list.
    #
    # Case: fnmatch normcases both sides, so these lowercase patterns are
    # case-SENSITIVE on POSIX (where the filesystem is too, and the file is only ever
    # created lowercase) and case-INSENSITIVE on Windows (where the filesystem is).
    # The mechanism's behaviour matches the filesystem's on each platform.
    #
    # HONEST SCOPE: this is a guardrail against stumbling and casual access, not a
    # sandbox. It matches raw pre-expansion argument text, so it cannot see through a
    # shell glob (`sqlite3 *.db`), a renamed copy, or a string built at runtime. Real
    # containment is `permissions.workspace_root` or running the subject in a container.
    "bash_exec(*memory.db*)",
    "bash_exec(*facts_archive*)",
    "bash_exec(*memory-archive*)",
    "bash_exec(*localharness memory *)",
    "python_exec(*memory.db*)",
    "python_exec(*facts_archive*)",
    "python_exec(*memory-archive*)",
    "python_exec(*localharness memory *)",
    # --- autostart: what runs at the next login (spec 20 §12, owner-confirmed
    # 2026-10-13). The user manager's environment, link/edit/set-property/add-wants/
    # add-requires verbs and `enable` of a unit given by PATH are how an agent would
    # change what starts at login, so they are refused; `localharness model --autostart`
    # is the owner's switch. `restart` / `start` / `stop` / `status` of the harness's own
    # unit, `show-environment` and `enable` of a bare unit name stay allowed: the agent
    # gains nothing beyond what spec 20 §8.1 says it already has.
    #
    # The evaluator fnmatches the RAW command text (no shlex, no whitespace
    # collapsing), and `*` crosses newlines. So the word verbs are delimited on both
    # sides by the negated set `[!A-Za-z0-9_.@-]` — any character that cannot be part of
    # a unit name or a verb (space, tab, newline, a backslash-newline continuation, a
    # quote, `;`, `&`, `|`) — not by a literal space, which a tab or a quote would walk
    # past. A name that merely contains the letters (`credit.service`, `x-edit`) has a
    # name character next to them and is not matched. The environment verbs are not
    # words of ordinary text and need no delimiter. `enable`, `reenable` and `preset` are
    # refused only with a `/` after them (an honest over-match: the list errs closed for
    # what runs at login). `reenable PATH` and `preset PATH` install the same symlink under
    # `default.target.wants` that `enable PATH` does; `reenable` has a name character before
    # its `enable`, so the `enable` pattern alone never sees it.
    #
    # HONEST SCOPE: the gate covers the agent's tools only. A verb the shell assembles
    # at run time (quotes inside the word, a variable, an alias), python_exec and the
    # D-Bus route by other means are residuals the pattern text cannot see.
    "bash_exec(*systemctl*set-environment*)",
    "bash_exec(*systemctl*import-environment*)",
    "bash_exec(*systemctl*unset-environment*)",
    "bash_exec(*systemctl*[!A-Za-z0-9_.@-]link[!A-Za-z0-9_.@-]*)",
    "bash_exec(*systemctl*[!A-Za-z0-9_.@-]edit[!A-Za-z0-9_.@-]*)",
    "bash_exec(*systemctl*[!A-Za-z0-9_.@-]set-property[!A-Za-z0-9_.@-]*)",
    "bash_exec(*systemctl*[!A-Za-z0-9_.@-]add-wants[!A-Za-z0-9_.@-]*)",
    "bash_exec(*systemctl*[!A-Za-z0-9_.@-]add-requires[!A-Za-z0-9_.@-]*)",
    "bash_exec(*systemctl*[!A-Za-z0-9_.@-]enable[!A-Za-z0-9_.@-]*/*)",
    "bash_exec(*busctl*org.freedesktop.systemd1*)",
    "bash_exec(*gdbus*org.freedesktop.systemd1*)",
    "bash_exec(*dbus-send*org.freedesktop.systemd1*)",
    "bash_exec(*localharness*model*--autostart*)",
    # defaults revision 5: the two verbs beside `enable PATH` that revision 4 missed
    "bash_exec(*systemctl*[!A-Za-z0-9_.@-]reenable[!A-Za-z0-9_.@-]*/*)",
    "bash_exec(*systemctl*[!A-Za-z0-9_.@-]preset[!A-Za-z0-9_.@-]*/*)",
)


class PermissionConfig(BaseModel):
    """
    Permission policy for an agent.

    Default mode is 'guarded': the harness asks a human before a call crosses the workspace
    boundary or looks destructive, and remembers the answer (PRD §3.4). An agent can only narrow
    its inherited permission policy, never broaden it.
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    mode: Mode = Field(
        default=DEFAULT_MODE,
        description=(
            "Session permission mode. 'auto' (default, owner ruling 2026-09-11): deny patterns "
            "win, recorded refusals win, and then everything runs except a small curated "
            "blacklist — deletes pointing outside the project, sudo, pipe-to-shell, dd/mkfs/"
            "shred/format, git push --force/--delete, git reset --hard, git clean -f, and writes "
            "to protected paths. No grants are read or written, and (owner ruling 2026-09-12) a "
            "blacklisted call is parked as a pending decision for a human ('/pending', "
            "'/approve N', '/deny N') rather than put to one as a blocking prompt, so the agent "
            "loop never waits. 'guarded': the v0.14.0 default, "
            "which asks once per new shell signature, per write outside the project, per "
            "interpreter and per unfamiliar tool, and remembers the answer. 'trusted': like auto, "
            "but every destructive command asks even inside the project, and a session with no "
            "workspace boundary asks on every write. 'read-only': writes, non-read-only shell and "
            "code execution are refused with an observation the model can re-plan against. "
            "'unattended': every ask becomes allow (deny patterns unchanged) — set it for bench "
            "and scheduled jobs. The legacy 'manual' spelling loads as 'guarded' with a "
            "deprecation notice; 'auto' is no longer an alias, it is the real mode."
        ),
    )

    ask: "AskConfig" = Field(
        default_factory=lambda: AskConfig(),
        description="Tunables of the human-approval gate (PRD §3.1, §3.5).",
    )

    deny_patterns: list[str] = Field(
        default_factory=lambda: list(SHIPPED_DENY_PATTERNS),
        description=(
            "List of deny patterns. Each pattern is in the form: "
            "'{tool_name}({argument_glob})'. "
            "A tool call is denied if its name and any argument matches a pattern. "
            "Pattern matching uses fnmatch semantics over the RAW pre-expansion argument "
            "strings (no shell parsing). The shipped defaults block credential/config writes, "
            "privilege escalation (sudo), recursive delete, world-writable chmod, and "
            "destructive service/process ops (docker stop/kill/rm, systemctl "
            "stop/disable/kill/mask, pkill/killall/kill, shutdown/reboot/poweroff) — while "
            "leaving read-only ops (docker ps, systemctl status, journalctl) allowed. They "
            "also put the MEMORY STORE out of reach of both exec surfaces (memory.db and its "
            "-wal/-shm/backup siblings, the facts_archive table, memory-archive, and the "
            "owner-only `localharness memory` CLI): an agent reads memory through its memory "
            "tools, never through a shell, and a stale store file must not re-enter as fact. "
            "They also refuse what changes what runs at the next login: the user manager's "
            "environment, link, edit, set-property, add-wants/add-requires and enable/reenable/preset-with-a-path "
            "verbs, their D-Bus twins, and `localharness model --autostart`. "
            "The deny list is evaluated after inheritance resolution — "
            "an agent's deny list is the UNION of its own list and all inherited lists. "
            "Agents can add to the deny list but never remove inherited entries."
        ),
    )

    workspace_root: Optional[str] = Field(
        default=None,
        description=(
            "Opt-in filesystem confinement. When set, write/edit target paths and bash_exec "
            "working_dir must resolve (symlink-safe, expanduser'd) INSIDE this directory or the "
            "tool returns a permission_denied error. Default None = UNCONFINED: file-write "
            "capability is a core product feature and stays fully enabled by default. Harness-run "
            "evals set this to an isolated per-run scratch dir."
        ),
    )

    budget: "BudgetConfig" = Field(
        default_factory=lambda: BudgetConfig(),
        description="Execution budget for this agent.",
    )

    defaults_revision: int = Field(
        default=0,
        ge=0,
        description=(
            "Bookkeeping stamp: which revision of the SHIPPED default deny list "
            "(config/defaults.py CURRENT_DEFAULTS_REVISION) this config was last synced to. "
            "Absent/0 = a pre-sync config. `localharness config migrate` and the first "
            "`localharness start` after a package upgrade additively add any newer shipped "
            "defaults, then bump this to current. Gating the sync on this stamp — not on 'is "
            "any default missing' — is what lets a user permanently delete a shipped default: "
            "once stamped current, the sync adds nothing (deliberate removals are respected)."
        ),
    )

    init_nulls_revision: int = Field(
        default=0,
        ge=0,
        description=(
            "Bookkeeping stamp: whether the one-shot step that clears the three values `init` "
            "used to dump (config/defaults.py CURRENT_INIT_NULLS_REVISION) has run on this "
            "config. Absent/0 = not yet. It is its own stamp and never moves defaults_revision, "
            "so running it cannot re-run the deny-list sync."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def reject_allow_patterns(cls, data: Any) -> Any:
        """`allow_patterns` is gone, and its absence is load-bearing (PRD §3.3).

        It was an unused stub for the unimplemented 'manual' mode. Repurposing it would have made
        config a LOOSENING surface, and config travels with the repo: a cloned project could then
        pre-approve its own `curl | sh`. Grants live in the global store (`~/.localharness/
        grants.yaml`), written only by a human answering a prompt. `extra="forbid"` would reject
        the key anyway — this says why, so an upgrading user is told where their grants went
        instead of reading "extra inputs are not permitted".

        EMPTY is not the same as populated. Every pre-v0.14 `localharness init` wrote
        `allow_patterns: []` into config.yaml, so rejecting the bare key stopped every existing
        install from starting — and `config migrate`, the documented repair, failed on the same
        validator. An empty value (`[]` or null) carried nothing, so it is dropped with a
        logged deprecation notice and the config loads. A NON-EMPTY value is a real loosening intent
        that this release does not honor, and silently dropping it would be the dangerous
        reading: it still fails, with the message above.
        """
        if not isinstance(data, dict) or "allow_patterns" not in data:
            return data
        value = data["allow_patterns"]
        if value:
            raise ValueError(
                "permissions.allow_patterns was removed in v0.14. Permission GRANTS live in the "
                "global store (~/.localharness/grants.yaml) and are written only when a human "
                "answers a prompt — never in config, which travels with a repo and could then "
                "pre-approve itself (PRD §3.3). Delete the key; to stop being asked, answer "
                "'always' once, or set permissions.mode explicitly."
            )
        log.warning(
            "permissions.allow_patterns was removed in v0.14 and is ignored. Yours is empty, so "
            "nothing changed — `localharness config migrate` deletes the key for you. Permission "
            "grants live in the global store (~/.localharness/grants.yaml) and are written only "
            "when a human answers a prompt (PRD §3.3)."
        )
        return {k: v for k, v in data.items() if k != "allow_patterns"}

    @field_validator("mode", mode="before")
    @classmethod
    def map_legacy_mode(cls, value: Any) -> Any:
        """Load the pre-v0.14 `auto`/`manual` spellings as `guarded`, loudly (PRD §3.4).

        Rejecting them would break every config written before the gate existed; silently keeping
        them as "allow everything" would ship the gate switched off. Mapped and warned instead.
        """
        alias = LEGACY_MODE_ALIASES.get(value) if isinstance(value, str) else None
        if alias is None:
            return value
        log.warning(
            "permissions.mode: %r is deprecated and now loads as %r — the harness asks a human "
            "before boundary-crossing and destructive calls and remembers the answer. Set "
            "permissions.mode explicitly ('unattended' restores the old never-ask behaviour for "
            "bench and scheduled jobs).",
            value, alias,
        )
        return alias

    @field_validator("deny_patterns")
    @classmethod
    def validate_pattern_format(cls, patterns: list[str]) -> list[str]:
        """
        Validate deny pattern format: must be 'tool_name(arg_glob)' or 'tool_name'.
        """
        for p in patterns:
            if split_deny_pattern(p) is None:
                raise ValueError(
                    f"Invalid deny pattern {p!r}. "
                    f"Format: 'tool_name' or 'tool_name(argument_glob)'; an MCP tool is 'server__tool'. "
                    f"Example: 'bash(sudo:*)'"
                )
        return patterns


class ContextConfig(BaseModel):
    """Context window management configuration."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    max_context_tokens: int = Field(
        default=DEFAULT_MAX_CONTEXT_TOKENS,
        ge=1_000,
        le=2_000_000,
        description=(
            "The FULL context window the server serves, in tokens — `init` writes the detected "
            "window verbatim. The harness reserves room for the model's reply INSIDE this number "
            "(agent.context.response_reserve), so never subtract an output reservation here: that "
            "reserves it twice and compacts earlier than it needs to. `start` validates the value "
            "against the served window and refuses one the server cannot honor. The default tracks "
            "the served reference window (single source of truth). If this exceeds the real window, "
            "compaction never triggers and long turns die at the provider's input cap."
        ),
    )

    model_context_overrides: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Per-model context budgets, keyed by EXACT model name (no globbing). A model listed "
            "here uses its own budget instead of max_context_tokens — consulted by the start-time "
            "window guard and by the budget refit after a /model swap. One global scalar cannot be "
            "correct across models with different served windows; this is how you pin one. "
            "Absent an entry, the scalar applies exactly as before."
        ),
    )

    compaction_threshold_pct: float = Field(
        default=80.0,
        ge=50.0,
        le=99.0,
        description=(
            "Trigger summarize-middle compaction when context utilization exceeds this percentage. "
            "Default: 80% — compact when 80% of max_context_tokens is used. Wired through `start` "
            "into ContextManager/CompactionPipeline's trigger_usage_fraction — previously this "
            "field was parsed but never consulted at runtime (SummaryCompactionStage hardcoded "
            "0.80 directly). FullAutoCompactStage's emergency full-compact derives its own "
            "forced-fire point FROM this value (see that class's docstring), so any value in "
            "this field's own range is always safe — no separate ceiling needed here."
        ),
    )

    preserve_first_n_messages: int = Field(
        default=4,
        ge=1,
        description=(
            "When compacting, always preserve the first N messages in the conversation "
            "(typically: system prompt + initial task). "
            "These are never summarized."
        ),
    )

    preserve_last_n_messages: int = Field(
        default=8,
        ge=2,
        description=(
            "When compacting, always preserve the last N messages "
            "(current working context). These are never summarized."
        ),
    )

    max_tool_output_chars: Optional[int] = Field(
        default=None,
        ge=100,
        le=500_000,
        description=(
            "Maximum characters of a single tool result kept in context. None (the default) means "
            "`tool_output_ratio` of the live context window (in characters at four per token, "
            "never below 100); an explicit integer is used exactly as written. Consumed as the "
            "compaction pipeline's tool_result_cap: on every over-threshold build the "
            "deterministic ToolResultCapStage head+tail truncates any tool result longer than this "
            "(keeping both ends, with an elision marker), before the LLM summary/compaction stages "
            "run — so oversized results are capped even after the per-turn LLM fire cap is spent."
        ),
    )

    tool_result_eviction: bool = Field(
        default=True,
        description=(
            "If True (default), a bulky tool result (over `tool_result_evict_threshold_chars`, "
            "beyond the most recent few) has its body replaced with a restorable stub keyed by a "
            "deterministic content hash: a file the model read at any context usage, and every other "
            "result once usage passes 50%. While the window is under half full, a file read again the "
            "same way stays whole. A big text the model wrote with `write` or `edit` gives way in the "
            "same way at any context usage. The model re-pulls the full body on demand with "
            "tool_result_get('<id>'). This frees the largest, fastest-growing context consumer long "
            "before LLM summary-compaction (0.80) would otherwise fire. Deterministic ids keep the vLLM prefix cache stable."
        ),
    )

    tool_result_evict_threshold_chars: Optional[int] = Field(
        default=None,
        ge=500,
        le=500_000,
        description=(
            "Char size above which a tool result becomes eligible for eviction to a restorable "
            "stub (see `tool_result_eviction`). Smaller results aren't worth stubbing. None (the "
            "default) means `evict_ratio` of the live context window (in characters at four per "
            "token, never below 500); an explicit integer is used exactly as written."
        ),
    )

    tool_output_ratio: float = Field(
        default=0.0625,
        gt=0,
        le=1.0,
        description=(
            "The share of the live context window, in characters at four per token, that one "
            "tool result's output may take when `max_tool_output_chars` is unset (1/16 of the "
            "window: 32,768 characters at 131,072 tokens). The window is the one in force now: "
            "it shrinks after a server overflow and follows a /model switch, and so does this "
            "cap. A project may only lower it."
        ),
    )

    evict_ratio: float = Field(
        default=0.015625,
        gt=0,
        le=1.0,
        description=(
            "The share of the live context window, in characters at four per token, above which "
            "a tool result body is evicted to a restorable stub when "
            "`tool_result_evict_threshold_chars` is unset (1/64 of the window: 8,192 characters "
            "at 131,072 tokens). The window is the one in force now: it shrinks after a server "
            "overflow and follows a /model switch, and so does this threshold. A project may "
            "only lower it."
        ),
    )

    result_cap_ratio: float = Field(
        default=0.09375,
        gt=0,
        le=1.0,
        description=(
            "The share of the live context window, in characters at four per token, that one "
            "tool result may put into the conversation at all (the tool registry's result cap; "
            "3/32 of the window: 49,152 characters at 131,072 tokens). The window is the one in "
            "force now: it shrinks after a server overflow and follows a /model switch, and so "
            "does this cap. A project may only lower it."
        ),
    )

    max_image_tokens: int = Field(
        default=4096,
        ge=128,
        le=65_536,
        description=(
            "The most context one attached image may cost, in tokens (one per 32×32-pixel patch "
            "on Qwen3-VL: 1080p ≈ 2,042, 1440p ≈ 3,602, 4K ≈ 8,100). A larger image is downscaled "
            "to fit when Pillow is installed (`localharness[vision]`), otherwise refused with the "
            "number — never resized or dropped silently."
        ),
    )

    system_prompt_file: Optional[str] = Field(
        default=None,
        description=(
            "Path to a markdown file containing the agent's system prompt. "
            "If not set, a default system prompt is generated from the agent's 'role' field."
        ),
    )

    def resolve_budget(self, model: str | None) -> tuple[int, bool]:
        """Effective context budget for `model` as (tokens, pinned).

        THE single pin-vs-scalar resolution (#132/#137). An EXACT-name entry in
        model_context_overrides is that model's budget and outranks the scalar; absent an
        entry the scalar applies unchanged. `start` (window guard + the session's real
        budget) and `doctor` (window reconciliation) both call this — when they resolved it
        separately, doctor blessed a 61,440 scalar for a session actually running on a 40,000
        pin. No globbing, no prefix match: the key is the served model name, verbatim.
        """
        pin = self.model_context_overrides.get(model) if model else None
        return (pin, True) if pin is not None else (self.max_context_tokens, False)


class ScheduleConfig(BaseModel):
    """A cron, its time zone and the prompt's text."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    cron: Optional[str] = Field(
        default=None,
        description=(
            "Five fields, 'minute hour day month weekday': *, numbers, a-b, lists and /n steps after * or a range; "
            "weekday 0 to 7 with 0 and 7 Sunday; no names or @ shortcuts. "
            "Either day field may match when neither starts with *; otherwise both must (*/2 starts with *). "
            "Example: '30 5 * * 1-5' = 5:30 AM Monday through Friday."
        ),
    )

    timezone: Optional[str] = Field(
        default=None,
        description=(
            "IANA timezone name for cron evaluation, for example Europe/Berlin. "
            "Unset means this machine's zone (from /etc/localtime, else /etc/timezone; UTC when neither can be read)."
        ),
    )

    task: Optional[str] = Field(
        default=None,
        description=(
            "The prompt's text, sent to the model on schedule: not empty, not starting with '/', "
            "at most 2,000 characters. Surrounding whitespace is stripped."
        ),
    )

    quiet: Optional[str] = Field(
        default=None,
        description=(
            "The word the model replies with when it has nothing to tell you, for example 'nothing'; "
            "a run whose whole reply is that word sends you nothing. One line, at most 40 characters; "
            "needs a cron and a task."
        ),
    )

    @field_validator("cron")
    @classmethod
    def validate_cron_expression(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if next_due(datetime(2024, 3, 1, tzinfo=UTC), v, UTC) is None:
            raise ValueError(f"{v!r} has no due time in the next four years")
        return v

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, v: Optional[str]) -> Optional[str]:
        import zoneinfo
        if v is None:
            return v
        try:
            zoneinfo.ZoneInfo(v)
        except (zoneinfo.ZoneInfoNotFoundError, OSError):
            raise ValueError(f"Unknown timezone {v!r}. Use an IANA timezone name.")
        return v

    @field_validator("task")
    @classmethod
    def validate_task(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip()
        if not v:
            raise ValueError("the task is empty")
        if v.startswith("/"):
            raise ValueError("the task is the prompt's text and begins with `/`; it is not a command or a file path")
        if len(v) > 2000:
            raise ValueError(f"the task has {len(v):,} characters; the limit is 2,000")
        return v

    @field_validator("quiet", mode="before")
    @classmethod
    def validate_quiet(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("quiet is the word the model replies with when it has nothing to tell you, for example quiet: nothing")
        if not isinstance(v, str):
            return v
        v = v.strip()
        if not quiet_form(v):
            raise ValueError("quiet must be a word, not only punctuation or quotes")
        if len(v) > 80 or len(quiet_form(v)) > 40 or any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") for c in v):
            raise ValueError("quiet is one short word or phrase (at most 40 characters, quotes and closing marks not counted), on one line, with no control or invisible character")
        return v

    @model_validator(mode="after")
    def _cron_and_task_together(self) -> "ScheduleConfig":
        if self.quiet is not None and self.cron is None:
            raise ValueError("quiet needs a cron and a task")
        if (self.cron is None) != (self.task is None):
            missing = "task" if self.task is None else "cron"
            raise ValueError(f"{missing} is missing: a schedule needs both cron and task")
        return self


MAX_SCHEDULES = 6


def _schedule_list(value: Any) -> Any:
    return [value] if isinstance(value, (dict, ScheduleConfig)) else value


def _schedule_limit(items: list[ScheduleConfig]) -> list[ScheduleConfig] | None:
    if len(items) > MAX_SCHEDULES:
        raise ValueError(f"a schedule list has {len(items)} entries; the limit is {MAX_SCHEDULES}")
    return items or None


class BatonGateConfig(BaseModel):
    """Deterministic baton gate at the loop's tool-less acceptance seam (issue #84).

    When enabled (default), a tool-less reply whose CLOSING move announces further work
    ("Now let me read X…") instead of doing it or stating a final answer gets a bounded
    nudge (up to `max_nudges` times) before the reply is accepted — the model announced a
    next step and the turn was about to end as if done (the 'dropped baton'). Bounded per
    turn: once every nudge is spent, a further announced intention is accepted (no loop). A
    loop-structure mechanism (adds a control-flow branch + up to `max_nudges` extra LLM
    round-trips), not a prompt edit. Addressable as `agent.baton_gate.{enabled,max_nudges}`.
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Nudge (up to max_nudges times) when a tool-less reply's closing move announces "
            "further work instead of completing it (issue #84), then accept. Set False to "
            "restore verbatim acceptance. "
            "Mutable via `localharness components set agent.baton_gate.enabled <true|false>`."
        ),
    )

    max_nudges: int = Field(
        default=1,
        ge=1,
        le=3,
        description=(
            "How many bounded nudges the gate spends on an announce-shaped tool-less reply "
            "before accepting it verbatim, per turn. Default 1 preserves the original #84 "
            "behavior (bounded once) unchanged; raise for experiments where a model tends to "
            "re-announce past a single nudge. A repeat announcement after every nudge is spent "
            "is still accepted (no infinite loop). "
            "Mutable via `localharness components set agent.baton_gate.max_nudges <int>`."
        ),
    )


class RepetitionGuardConfig(BaseModel):
    """Degenerate-repetition tripwire at the loop's tool-less acceptance seam (issue #152).

    A candidate final answer that is one line repeated over and over is not an answer, but
    the acceptance gate took any non-empty non-sentinel text verbatim and the stuck rule
    structurally cannot see it (it reads tool results only, so a zero-tool-call turn
    never reaches it). When enabled (default), such a reply earns ONE corrective nudge; a
    second degenerate reply in the same turn ends the turn as a failure instead of shipping the
    repetition as the result. Distinct from `sentinel.duplicate_*` (autoresearch eval only).
    A loop-structure mechanism, addressable as
    `agent.repetition_guard.{enabled,min_lines,max_unique_ratio}`.
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Refuse a tool-less final answer that is one line repeated (issue #152): nudge once, "
            "then fail the turn honestly. Set False to restore verbatim acceptance. "
            "Mutable via `localharness components set agent.repetition_guard.enabled <true|false>`."
        ),
    )

    min_lines: int = Field(
        default=10,
        ge=2,
        le=1000,
        description=(
            "Minimum non-empty lines before the guard may fire — short replies are never "
            "flagged. Anchored on the live #152 receipt (265 lines, 1 unique): 10 leaves ~26x "
            "headroom under the observed shape while keeping every ordinary short answer, "
            "including a deliberately repeated one, out of reach. Derive it upward for models "
            "that legitimately emit long repetitive tables."
        ),
    )

    max_unique_ratio: float = Field(
        default=0.15,
        gt=0.0,
        le=1.0,
        description=(
            "unique_lines / total_lines at or below which a reply counts as degenerate. "
            "Anchored on the same receipt, whose ratio was 1/265 = 0.004 — 0.15 sits two orders "
            "of magnitude above it, so the guard fires on the observed failure with enormous "
            "margin while a legitimate answer (distinct prose, a list of distinct items: ratio "
            "near 1.0) stays far outside. Uniqueness is exact-match, never fuzzy."
        ),
    )


class RoleSectionsConfig(BaseModel):
    """Orthogonal, individually-addressable sections of the agent system prompt (MODP-01/02).

    Each section is an OPTIONAL append to `agent.role`. All default to "" so that with
    NO section set the assembled system prompt is BYTE-IDENTICAL to the bare `role`
    monolith (ROADMAP success criterion 4 — the load-bearing safety rail). `role` itself
    stays the canonical full text (it is required and has no default; there is no fixed
    monolith to carve, so the decomposition is ADDITIVE, never subtractive). A prompt
    experiment mutates exactly ONE section via its dot-path, e.g.
    `agent.role_sections.tool_use`, without rewriting the whole role (MODP-02).
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    identity: str = Field(
        default="",
        description=(
            "Identity / mandate section (who the agent is). "
            "Mutable via `localharness components set agent.role_sections.identity \"<text>\"`."
        ),
    )
    tool_use: str = Field(
        default="",
        description=(
            "Tool-use policy section (how/when to call tools). "
            "Mutable via `localharness components set agent.role_sections.tool_use \"<text>\"`."
        ),
    )
    stopping: str = Field(
        default="",
        description=(
            "Stopping & persistence section (when to stop vs. keep going / ask). "
            "Mutable via `localharness components set agent.role_sections.stopping \"<text>\"`."
        ),
    )
    output: str = Field(
        default="",
        description=(
            "Output discipline section (answer format / terseness). "
            "Mutable via `localharness components set agent.role_sections.output \"<text>\"`."
        ),
    )


class CruncherConfig(BaseModel):
    """Cruncher capability — a trusted (clean-origin) sub-agent's bounded code-exec for the
    composition the verbs can't express (two-body joins, numeric/structured aggregation,
    build-an-index-then-query). Restricted + sandboxed (restricted builtins, no __import__/open,
    RLIMIT_AS, cancellable subprocess) and seeded ONLY with clean-origin handle bodies — untrusted
    (web/memory) content is never bound into exec. Default off. Addressable as `agent.cruncher.*`.
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    exec_enabled: bool = Field(
        default=False,
        description=(
            "Grant a trusted (clean-origin) cruncher the bounded restricted cruncher_exec for "
            "joins/aggregation/index over its granted handles. Web/memory crunchers are always "
            "verbs-only regardless. Default off (opt-in). "
            "Mutable via `localharness components set agent.cruncher.exec_enabled <true|false>`."
        ),
    )
    cell_timeout_s: float = Field(
        default=30.0,
        gt=0.0,
        le=600.0,
        description=(
            "Per-exec-cell wall-clock cap (seconds), enforced by a cancellable subprocess — on "
            "breach the cell is killed and returns a flagged partial, never spins. "
            "Mutable via `localharness components set agent.cruncher.cell_timeout_s <float>`."
        ),
    )
    mem_limit_mb: int = Field(
        default=512,
        ge=64,
        le=8192,
        description=(
            "Address-space cap (RLIMIT_AS, in MB) for an exec cell's subprocess, so a runaway "
            "allocation can't exhaust host memory. "
            "Mutable via `localharness components set agent.cruncher.mem_limit_mb <int>`."
        ),
    )


_RETIRED_AGENT_KEYS = ("stuck_detector", "recovery_injection")
AgentColor = Literal["red", "blue", "green", "yellow", "purple", "orange", "pink", "cyan"]
"""The colour names a Claude Code agent file may declare."""


class AgentConfig(BaseModel):
    """
    Complete configuration for one agent.

    This is the model that the agentic loop receives after inheritance resolution.
    All fields have their final resolved values — no inheritance placeholders remain.
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    # Each bundled plugin's validated `agent.<name>` settings, set by the loader (load_agent) — NOT
    # fields: model_dump, the catalogue and AgentConfig(...) never see them. Read as attributes
    # (`agent_config.memory.recall_scope`) so the pre-plugin read path keeps working.
    _plugin_settings: dict[str, Any] = PrivateAttr(default_factory=dict)

    # Set by the loader only, never a YAML key: the budget field names (`max_actions` /
    # `max_duration_minutes`) kept from a workspace under a silent global. Read only by the
    # delegation seam. A class-level property exposes it because __getattr__ above falls through
    # to the plugin settings.
    _budget_kept_from_workspace: frozenset[str] = PrivateAttr(default_factory=frozenset)

    @property
    def budget_kept_from_workspace(self) -> frozenset[str]:
        """The budget fields the loader kept from a workspace (empty unless it set them)."""
        return self._budget_kept_from_workspace

    # Set by the loader or the walk for a plugin's converted agent, never a YAML key.
    _from_plugin: str | None = PrivateAttr(default=None)

    @property
    def from_plugin(self) -> str | None:
        """The plugin that wrote this agent's role, or None for a hand-written agent."""
        return self._from_plugin

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)  # type: ignore[misc]  # pydantic's private-attr lookup
        except AttributeError:
            private = object.__getattribute__(self, "__pydantic_private__") or {}
            settings = private.get("_plugin_settings") or {}
            if name in settings:
                return settings[name]
            raise

    # --- Identity ---
    name: str = Field(
        description=(
            "Agent identifier. Must be unique across all agents. "
            "Format: lowercase alphanumeric with hyphens. Example: 'morning-briefing'. "
            "This becomes the agent_id used in events and file paths."
        ),
    )

    division: Optional[str] = Field(
        default=None,
        description=(
            "Division this agent belongs to. "
            "Must match the 'name' of an existing DivisionConfig. "
            "If set, the agent inherits division defaults before its own config is applied."
        ),
    )

    role: str = Field(
        description=(
            "Human-readable description of what this agent does. "
            "Used as the basis for the default system prompt if system_prompt_file is not set. "
            "Also the Agent Card description `/agents` shows."
        ),
    )

    purpose: Optional[str] = Field(
        default=None,
        description="One line naming what this agent is for, shown beside its name in the agent tool's roster.",
    )

    color: Optional[AgentColor] = Field(
        default=None,
        description=f"The colour of this agent's name and activity marks in the terminal: {', '.join(get_args(AgentColor))}.",
    )

    skills: Optional[list[str]] = Field(
        default=None,
        description="The skills this agent may load, narrowing the default of every skill whose declared tools it holds; [] loads none.",
    )

    delegates: Optional[list[str]] = Field(
        default=None,
        description=(
            "The agents this agent's `agent` tool may call, by name; unset allows every agent, [] none and the "
            "agent then holds no `agent` tool. Only the agent a session starts reads it."
        ),
    )

    tools_required: bool = Field(
        default=False,
        description=(
            "This agent's caller DISCARDS a run that made zero tool calls (the research "
            "subagents: their output is worthless without evidence). Set it and the loop's "
            "act-guard stops offering the CONFIRMED escape hatch — which told the model a "
            "tool-less reply would be 'delivered to the user unchanged' while the dispatcher "
            "was about to throw that same reply away (live 2026-09-17). The nudge states the "
            "real consequence instead."
        ),
    )
    act_guard: bool = Field(
        default=True,
        description="False when a tool-less first answer is complete work, as a critic's verdict is.",
    )

    # --- Model ---
    model: str = Field(
        default="inherit",
        description=(
            "LLM model identifier. "
            "Use 'inherit' to use the division's model, or the org default. "
            "Examples: 'qwen2.5:72b', 'Qwen/Qwen3.5-122B-A10B', 'llama3.3:70b'. "
            "The model name must match what the detected LLM backend serves."
        ),
    )

    # The FILE's own rung of the effort ladder (config/effort.py is the only spelling of the order).
    # Never overwritten by the loop or a session: a /effort choice is the session rung above it.
    effort: Literal["off", "low", "high", "max", "inherit"] = Field(
        default="inherit",
        description=(
            "Reasoning effort this agent asks for; 'inherit' takes the division's, then the "
            "serving endpoint's, then org.default_effort, then high."
        ),
    )

    @field_validator("effort", mode="before")
    @classmethod
    def _effort_yaml_bool(cls, v: Any) -> Any:
        return coerce_yaml_effort(v)

    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=(
            "LLM sampling temperature for this agent. Unset (the default) sends no temperature: "
            "the server's own defaults (the model's) apply."
        ),
    )

    max_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=MAX_CONFIGURABLE_MAX_TOKENS,
        description=(
            "Maximum tokens to generate in a single LLM response. Unset (the default) sends NO "
            "limit: the model generates until it is finished and the server's context window is "
            "the only bound, which is what a long-running task needs. A number here is used "
            "exactly as written and sent on every request."
        ),
    )

    timeout_seconds: Optional[float] = Field(
        default=None,
        ge=30.0,
        le=3600.0,
        description=(
            "Per-agent HTTP timeout override for LLM API calls. "
            "None means use the global provider timeout. "
            "Use higher values for large models (e.g. 600s for 122B)."
        ),
    )

    # --- Subsystem configs ---
    tools: ToolConfig = Field(
        default_factory=ToolConfig,
        description="Tool access specification.",
    )

    permissions: PermissionConfig = Field(
        default_factory=PermissionConfig,
        description="Permission policy.",
    )

    context: ContextConfig = Field(
        default_factory=ContextConfig,
        description="Context window management.",
    )

    schedule: Optional[Annotated[list[ScheduleConfig], BeforeValidator(_schedule_list), AfterValidator(_schedule_limit)]] = Field(
        default=None,
        description=(f"One mapping of cron, timezone and task, or a list of up to {MAX_SCHEDULES} such mappings; "
                     "only the machine-level agent file may set it."),
    )

    # --- Channel ---
    channel: Optional[str] = Field(
        default="terminal",
        description=(
            "Channel for delivering results. "
            "v1: 'terminal' only. "
            "v2: 'discord://channel-name', 'slack://channel-name'."
        ),
    )

    task_flow: TaskFlowConfig = Field(
        default_factory=lambda: TaskFlowConfig(),
        description=(
            "The critic harness's panels, review level and critic budgets, held within its code limits. "
            "Global-only as a whole. Addressable via "
            "`agent.task_flow.{panels,revisions,critics,reply_opening}`."
        ),
    )

    baton_gate: BatonGateConfig = Field(
        default_factory=BatonGateConfig,
        description=(
            "Deterministic baton gate at the tool-less acceptance seam (issue #84). Default ON. "
            "Addressable via `agent.baton_gate.enabled`."
        ),
    )

    repetition_guard: RepetitionGuardConfig = Field(
        default_factory=RepetitionGuardConfig,
        description=(
            "Degenerate-repetition tripwire at the tool-less acceptance seam (issue #152). "
            "Default ON. Addressable via "
            "`agent.repetition_guard.{enabled,min_lines,max_unique_ratio}`."
        ),
    )

    role_sections: RoleSectionsConfig = Field(
        default_factory=RoleSectionsConfig,
        description=(
            "Orthogonal system-prompt sections (MODP-01/02). All default to '' so the "
            "unmutated assembly is byte-identical to `role`. Addressable via "
            "`agent.role_sections.{identity,tool_use,stopping,output}`."
        ),
    )

    max_subagent_depth: int = Field(
        default=2,
        ge=1,
        le=4,
        description=(
            "How deep delegation may nest. Depth 0 = this agent; a subagent it spawns runs at "
            "depth 1, a sub-subagent (e.g. a web-researcher's search-verifier) at depth 2. A "
            "subagent at depth d may delegate iff d < max_subagent_depth; =1 disables nesting "
            "(kill-switch). Addressable via `agent.max_subagent_depth`."
        ),
    )

    cruncher: CruncherConfig = Field(
        default_factory=CruncherConfig,
        description=(
            "Cruncher capability config — a trusted clean-origin sub-agent's bounded restricted "
            "code-exec for composition the verbs can't express. Default off. Addressable via "
            "`agent.cruncher.{exec_enabled,cell_timeout_s,mem_limit_mb}`."
        ),
    )

    # --- Agent Card (listed by /agents) ---
    capabilities: list[str] = Field(
        default_factory=list,
        description=(
            "List of capability keywords carried on the Agent Card. "
            "Examples: ['web-search', 'hacker-news', 'summarization']."
        ),
    )

    tags: list[str] = Field(
        default_factory=list,
        description="Free-form tags for organizing and filtering agents.",
    )

    @model_validator(mode="before")
    @classmethod
    def drop_retired_sections(cls, data: Any) -> Any:
        """The stuck rule reads the chat, so its old sections are ignored with one notice, never an error."""
        if not isinstance(data, dict) or not (gone := [k for k in _RETIRED_AGENT_KEYS if k in data]):
            return data
        log.warning("agent config keys %s are retired and ignored: the stuck rule now reads the chat; "
                    "delete them from your config", ", ".join(gone))
        return {k: v for k, v in data.items() if k not in _RETIRED_AGENT_KEYS}

    @field_validator("name")
    @classmethod
    def validate_name_format(cls, v: str) -> str:
        if not re.fullmatch(r"^[a-z][a-z0-9-]{0,62}[a-z0-9]$|^[a-z]$", v):
            raise ValueError(
                f"Agent name {v!r} is invalid. "
                f"Must be lowercase alphanumeric with hyphens, 1-64 chars, "
                f"start and end with a letter or digit. Example: 'hn-monitor'."
            )
        return v

    @field_validator("division")
    @classmethod
    def validate_division_format(cls, v: Optional[str]) -> Optional[str]:
        if v and not is_segment(v):
            raise ValueError("must be a name, not a path")
        return v

    @field_validator("delegates")
    @classmethod
    def validate_delegates_hyphens(cls, v: Optional[list[str]]) -> Optional[list[str]]:
        return None if v is None else list(dict.fromkeys(n.replace("_", "-") for n in v))

    @field_validator("model")
    @classmethod
    def validate_model_not_empty(cls, v: str) -> str:
        if v.strip() == "":
            raise ValueError("model cannot be empty. Use 'inherit' to inherit from division/org.")
        return v

    # resolve_memory_defaults removed in phase 38 (dead config, zero readers — v013 Risk #1):
    # it backfilled memory.{sqlite,history,notes}_path with a HARDCODED ~/.localharness/agents/
    # {name}/... that no code ever read, so --config-dir and the coming workspace layer would
    # both have been contradicted by a config object that looked authoritative.


class ServerAgentConfig(AgentConfig):
    """An agent generated for one MCP server; no agent file can produce one."""


class DivisionConfig(BaseModel):
    """
    Configuration for a division (group of related agents).

    Division config sets defaults for all agents in the division.
    Agent configs override individual fields. Division inherits from OrgConfig.
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    name: str = Field(
        description="Division identifier. Lowercase alphanumeric with hyphens.",
    )

    description: str = Field(
        default="",
        description="Human-readable description of this division's purpose.",
    )

    model: str = Field(
        default="inherit",
        description="Default model for all agents in this division. 'inherit' uses org default.",
    )

    # None, not a level, for the same reason max_tokens is None: a default here would shadow the
    # rungs below the division (the serving endpoint's, the org's).
    effort: Optional[EffortLevel] = Field(
        default=None,
        description="Default reasoning effort for the division's agents; None passes through.",
    )

    @field_validator("effort", mode="before")
    @classmethod
    def _effort_yaml_bool(cls, v: Any) -> Any:
        return coerce_yaml_effort(v)

    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=(
            "Default sampling temperature for the division's agents; unset sends no temperature "
            "and passes through to the next rung."
        ),
    )
    # None, not 4096: a schema default here SHADOWS the org rung below it for every agent in the
    # division — the same bug the org comment in loader.py describes, one level down. "Not set"
    # has to be spellable or inheritance cannot pass through a division.
    max_tokens: Optional[int] = Field(default=None, ge=1, le=MAX_CONFIGURABLE_MAX_TOKENS)

    tools: ToolConfig = Field(
        default_factory=ToolConfig,
        description="Shared tool configuration for all agents in this division.",
    )

    permissions: PermissionConfig = Field(
        default_factory=PermissionConfig,
        description=(
            "Baseline permission policy for this division. "
            "Individual agents may add to the deny list but cannot remove inherited entries."
        ),
    )

    context: ContextConfig = Field(
        default_factory=ContextConfig,
    )

    shared_memory: Optional[str] = Field(
        default=None,
        description=(
            "Path to the division's shared SQLite database. "
            "Agents with shared_read=['division'] can read from this. "
            "Defaults to ~/.localharness/divisions/{name}/shared.db."
        ),
    )

    @field_validator("name")
    @classmethod
    def validate_name_format(cls, v: str) -> str:
        if not re.fullmatch(r"^[a-z][a-z0-9-]{0,62}[a-z0-9]$|^[a-z]$", v):
            raise ValueError(
                "a division name must be lowercase letters, digits and hyphens, starting with a letter "
                "and ending with a letter or digit, at most 64 characters, for example 'data-team'")
        return v


KV_CACHE_TYPES: tuple[str, ...] = (
    "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")
"""llama.cpp's cache type list. It must equal `provider/autosense.KV_BYTES` (a literal tuple here
to avoid an import cycle); a test pins the two together."""

_PARSER_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")  # used with fullmatch: no trailing newline


_CHILD_BUDGET_DEFAULTS: dict[str, tuple[int, float]] = {
    "explore": (8, 3.0),
    "web_researcher": (56, 20.0),
    "search_verifier": (12, 6.0),
    "cruncher": (6, 20.0),
    "chunk_summarizer": (3, 6.0),
    "default": (8, 3.0),
}
"""Entry name -> (actions, minutes). Both the entry fields' defaults and the partial-entry
completion read this table, so the two cannot drift."""


class ChildBudget(BaseModel):
    """One child agent's own ceiling: tool calls dispatched and wall-clock minutes."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    actions: int = Field(ge=1, le=10_000, description=(
        "Tool calls the child may dispatch, checked before each of its model calls."))
    minutes: float = Field(gt=0, le=1440.0, description="Wall-clock minutes the child may run.")


CRITIC_NAME = re.compile(r"[a-z-]+")
CriticName = Annotated[str, StringConstraints(pattern=f"^{CRITIC_NAME.pattern}$")]


class TaskFlowConfig(BaseModel):
    """The critic harness's knobs; every number is held within the limits table at use."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    panels: dict[str, list[CriticName]] = Field(
        default_factory=dict,
        description="Critics a boundary's panel adds to its floor, by boundary: reply, open or check.")
    revisions: dict[str, NonNegativeInt] = Field(
        default_factory=dict,
        description="The reply's review level, under reply; held within the limits table; /review and the project's saved level take its place.")
    critics: dict[CriticName, ChildBudget] = Field(
        default_factory=dict,
        description="A critic's own budget, by critic; held within the limits table.")
    reply_opening: bool = Field(
        default=True,
        description="Whether a reviewed reply opens on how it was reached; false gives only the answer.")


AgentConfig.model_rebuild()


def _child_default(entry: str) -> ChildBudget:
    actions, minutes = _CHILD_BUDGET_DEFAULTS[entry]
    return ChildBudget(actions=actions, minutes=minutes)


class ChildrenBudgetConfig(BaseModel):
    """The budget of each built-in child agent, and the share a model-delegated child takes."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    explore: ChildBudget = Field(
        default_factory=lambda: _child_default("explore"),
        description="The explore child's own ceiling.")
    web_researcher: ChildBudget = Field(
        default_factory=lambda: _child_default("web_researcher"),
        description="The web-researcher child's own ceiling.")
    search_verifier: ChildBudget = Field(
        default_factory=lambda: _child_default("search_verifier"),
        description="The search-verifier child's own ceiling.")
    cruncher: ChildBudget = Field(
        default_factory=lambda: _child_default("cruncher"),
        description="The cruncher child's own ceiling.")
    chunk_summarizer: ChildBudget = Field(
        default_factory=lambda: _child_default("chunk_summarizer"),
        description="The chunk-summarizer child's own ceiling.")
    default: ChildBudget = Field(
        default_factory=lambda: _child_default("default"),
        description="The ceiling of any child that has no entry of its own.")
    lookup_share: float = Field(
        default=0.25, gt=0, le=1,
        description="Share of a finite parent's budget a lookup-style delegated child takes.")
    review_share: float = Field(
        default=0.5, gt=0, le=1,
        description="Share of a finite parent's budget a review-style delegated child takes.")

    @model_validator(mode="before")
    @classmethod
    def _complete_partial_entries(cls, data: Any) -> Any:
        """Fill a missing `actions` or `minutes` of an entry from that entry's own default.

        A project or global file may write one key of an entry (`explore: {actions: 4}`). A
        sibling another layer wrote reaches this validator already merged by `deep_merge` and
        wins, because only a key that is absent is filled. A value that is not a mapping passes
        through untouched so pydantic still accepts or refuses it as before; the caller's dict is
        never mutated.
        """
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for entry, (actions, minutes) in _CHILD_BUDGET_DEFAULTS.items():
            value = out.get(entry)
            if isinstance(value, dict) and ("actions" not in value or "minutes" not in value):
                out[entry] = {"actions": actions, "minutes": minutes, **value}
        return out

    def entry_name(self, name: str) -> str:
        """The field that governs the agent called `name`: its own entry, else `default`."""
        field = name.replace("-", "_")
        if field != "default" and field in _CHILD_BUDGET_DEFAULTS:
            return field
        return "default"

    def for_name(self, name: str) -> ChildBudget:
        """The budget of the agent called `name` (`web-researcher`, `explore`, ...)."""
        return getattr(self, self.entry_name(name))


class OrgConfig(BaseModel):
    """
    Organization-level defaults.

    The org config is the lowest-priority ancestor in the inheritance chain.
    All agents inherit org defaults unless overridden at division or agent level.
    """
    model_config = ConfigDict(frozen=False, extra="forbid")

    name: str = Field(
        default="default",
        description="Organization identifier.",
    )

    default_model: str = Field(
        default="",
        description=(
            "Default LLM model for all agents. "
            "Must be set either here or in each agent/division config. "
            "Empty string means 'use whatever the LLM backend reports as default'."
        ),
    )

    # None: nobody chose one. The machine/project default for the root agent's sampling
    # temperature; unset sends no temperature and the server's (the model's) defaults apply.
    default_temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=(
            "The machine/project default sampling temperature for the root agent. Unset (the "
            "default) sends no temperature: the server's own defaults, the model's, apply."
        ),
    )
    default_effort: Optional[EffortLevel] = Field(
        default=None,
        description=(
            "The machine's default reasoning effort (off, low, high or max), named like "
            "default_model and default_temperature. Unset (the default) means no machine default. "
            "Machine-level only: a project's value is ignored."
        ),
    )

    @field_validator("default_effort", mode="before")
    @classmethod
    def _effort_yaml_bool(cls, v: Any) -> Any:
        return coerce_yaml_effort(v)

    default_max_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=MAX_CONFIGURABLE_MAX_TOKENS,
        description=(
            "Per-reply output cap for all agents. Unset (the default, written as `null`) means "
            "NO cap: the request omits max_tokens and the model decides when it is done, bounded "
            "only by the served context window. Set a number to pin it exactly; an agent's or "
            "division's own `max_tokens` still outranks this."
        ),
    )

    permissions: PermissionConfig = Field(
        default_factory=PermissionConfig,
        description=(
            "Org-level baseline permission policy. "
            "Applied to all agents before division or agent-level overrides."
        ),
    )

    context: ContextConfig = Field(
        default_factory=ContextConfig,
    )

    log_level: Literal["debug", "info", "warning", "error"] = Field(
        default="info",
        description="Structlog log level for the harness process.",
    )

    memory_enabled: bool = Field(
        default=True,
        description=(
            "Deprecated — use `memory.enabled`. Still read as a fallback at every layer until 1.0 "
            "(a layer's own `memory.enabled` wins), with one startup warning when it decides the "
            "outcome."
        ),
    )

    enforce_capability_floor: bool = Field(
        default=True,
        description=(
            "Capability floor. When True (default): no agent's resolved toolset may combine a "
            "tool that declares untrusted ingest with one that declares a host-dangerous action "
            "(read from each tool's own `ingest` and `host` declarations, never its name), "
            "enforced where toolsets are resolved, and the root agent is not given the "
            "untrusted-ingest tools. When False: those checks are skipped, with a startup "
            "warning. Machine-level only: only the global config.yaml or overrides.yaml may set "
            "it; a workspace value that differs is ignored with a startup warning."
        ),
    )

    children_budget: ChildrenBudgetConfig = Field(
        default_factory=ChildrenBudgetConfig,
        description=(
            "Each built-in child agent's own ceiling (actions and minutes) and the share a "
            "model-delegated child takes of a finite parent. A project may only lower these."
        ),
    )

    audit_log_path: Optional[str] = Field(
        default="audit.jsonl",
        description=(
            "Path to the org-level audit log. "
            "All events from all agents are also written here. "
            "A bare relative name (the default) resolves UNDER the config dir "
            "(default ~/.localharness/audit.jsonl); an absolute or ~ path is honored as-is. "
            "A link at the file's own name is not followed, whichever way the path is given. "
            "Set to null to disable org-level audit log."
        ),
    )

    hooks: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "Free-form per-hook config dict keyed by hook plugin name. "
            "Addressable via `org.hooks.<plugin_name>.<key>`. "
            "Phase 14 ships the schema slot for REG-04 surface 6; hook plugins read their own subtree."
        ),
    )

    web_fetch_allow_private: list[str] = Field(
        default_factory=list,
        description=(
            "Private addresses web_fetch may reach on purpose: an IP address (`10.1.2.3`), a "
            "network (`192.168.1.0/24`) or a host name (`nas.example.ts.net`). Empty (the default): "
            "a URL the model hands to web_fetch reaches only public addresses. Machine-level only."
        ),
    )

    @field_validator("web_fetch_allow_private")
    @classmethod
    def _allow_private_entries(cls, v: list[str]) -> list[str]:
        for entry in v:
            try:
                ipaddress.ip_network(entry, strict=False)
                continue
            except ValueError:
                pass
            if not HOSTNAME_RE.fullmatch(entry.rstrip(".")):
                raise ValueError(f"{entry!r} is not an IP address, a network such as "
                                 "192.168.1.0/24, or a host name")
        return v


class EndpointRef(BaseModel):
    """A peer OpenAI-compatible endpoint the `/model` tree can switch to, beyond the primary
    `provider`. Default (lifecycle=None) is an ALREADY-RUNNING server (attach-only): the harness
    re-points its client at the peer, re-probes capabilities, and refits the token budget, exactly
    as a same-endpoint hot-swap does. A peer MAY instead carry a `lifecycle` launch spec (Phase C2)
    so the harness brings it up itself — a cold cross-framework heavy-swap on the freed accelerator.
    The primary provider is the implicit endpoint[0]; do NOT duplicate it into the peer list."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    name: str = Field(description="Human label for the endpoint, e.g. 'ollama-local'.")
    base_url: str = Field(description="OpenAI-compatible base URL, with /v1 suffix.")
    provider_type: Literal["ollama", "vllm", "llamacpp", "lmstudio", "strata", "unknown"] = Field(
        default="unknown",
        description="Runtime family — drives the token-counter's tokenize contract (vLLM/llama.cpp "
        "exact, ollama/lmstudio labeled-approximate).",
    )
    api_key: SecretStr = Field(default=SecretStr("none"), description=(
        "API key ('none' for local servers). Written as typed to the machine's 0600 config; shown "
        "as ********** everywhere."))
    extra_headers: dict[str, SecretStr] = Field(
        default_factory=dict, description=(
            "Optional per-endpoint HTTP headers. The values are treated as secrets: shown as "
            "**********, sent as written.")
    )
    gpu: bool = Field(
        default=False,
        description=(
            "Does this peer occupy the GPU/accelerator? EXPLICIT per owner ruling (no inference). "
            "Default False — the 0.10.0 use case is a CPU-light peer (e.g. CPU-Ollama) coexisting "
            "with the primary heavy server. The Phase C2 GPU-lock reads it: at most one gpu=True "
            "endpoint serves at a time, so switching to a cold gpu peer stops the incumbent heavy "
            "first, while CPU-only ATTACH peers coexist. MUST be True when a `lifecycle` block is "
            "present — a launchable peer is heavy (validator below)."
        ),
    )
    lifecycle: Optional[ManagedServerConfig] = Field(
        default=None,
        description=(
            "How to LAUNCH this peer when it is cold (not already serving). None = attach-only "
            "(0.10.0 behavior; the peer must already be up). Present = the harness brings the peer "
            "up itself on a /model switch (Phase C2 heavy-swap) — the nested spec carries "
            "runtime/binary/model/port/extra_args (e.g. a llama.cpp llama-server on the freed GPU)."
        ),
    )

    _configured_api_key: Optional[SecretStr] = PrivateAttr(default=None)

    @property
    def configured_api_key(self) -> SecretStr:
        """The key this peer is CONFIGURED with: `api_key` as loaded, whatever a session read of its
        `lifecycle.api_key_file` has put into `api_key` since."""
        return self._configured_api_key if self._configured_api_key is not None else self.api_key

    def set_session_key(self, key: Optional[SecretStr]) -> None:
        """Hold ``key`` (a key file's content, in memory only) as this peer's `api_key`; None puts the
        configured key back, so an earlier launch's file key never outlives a later refusal."""
        if self._configured_api_key is None:
            self._configured_api_key = self.api_key
        self.api_key = key if key is not None else self._configured_api_key

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: str) -> str:
        """#1: reject a genuinely-malformed base_url at LOAD time (a clean config error) rather than
        letting the common typo become a silent runtime skip on every `/model`. STRUCTURAL only:
        scheme must be http/https and a host must be present. Deliberately LENIENT beyond that — the
        `/v1` suffix is NOT required (servers differ; Ollama's native API omits it), and a
        non-numeric port is left to fail as a graceful probe-time skip (httpx.InvalidURL) instead of
        blocking config load."""
        from urllib.parse import urlparse
        parsed = urlparse(v.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"base_url {v!r} is not a valid http(s) URL — expected e.g. "
                "'http://localhost:11434/v1'."
            )
        return v

    @model_validator(mode="after")
    def _lifecycle_requires_gpu(self) -> "EndpointRef":
        """A LAUNCHABLE peer (a `lifecycle` block) must be GPU-heavy: `gpu` AND `lifecycle.gpu` both
        True. Rationale — the harness tracks one launched server at a time via a single per-config
        pidfile, and the GPU-lock keeps at most one launched heavy up, so the pidfile always tracks
        the sole live launched server. A CPU-light *launchable* peer would COEXIST with the heavy
        primary, and the shared pidfile cannot track two live processes (the second launch overwrites
        the first's handle → an orphaned/mis-stopped process, and with a binary primary a real
        two-heavy freeze). Attaching to an already-running CPU peer is fully supported (lifecycle=None);
        LAUNCHING one needs per-server process tracking — a future phase. (Subsumes the older
        gpu==lifecycle.gpu consistency guard.)"""
        if self.lifecycle is not None and not (self.gpu and self.lifecycle.gpu):
            raise ValueError(
                f"a launchable peer (lifecycle set) must be gpu=True on both the endpoint "
                f"(gpu={self.gpu}) and its lifecycle spec (lifecycle.gpu={self.lifecycle.gpu}) — "
                "the harness tracks one launched server at a time (single pidfile), so a coexisting "
                "CPU launchable peer is not yet supported; attach to it instead (omit lifecycle)."
            )
        return self


class ActiveSelection(BaseModel):
    """The endpoint+model the session is currently switched to when it is NOT the primary provider
    (i.e. after a cross-endpoint `/model` switch). Persisted ADDITIVELY into the user overlay so it
    never mutates the primary `provider`/`server` identity — reusing the default-model persistence
    for a peer would rewrite `server.model` and make the next `start` build a `vllm serve <peer>`
    command. None here = the primary provider is active (today's behavior)."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    name: str = Field(default="", description="Label of the active peer endpoint.")
    base_url: str = Field(description="Active endpoint base URL.")
    provider_type: Literal["ollama", "vllm", "llamacpp", "lmstudio", "strata", "unknown"] = Field(
        default="unknown", description="Active endpoint runtime family."
    )
    model: str = Field(description="Active model id served by that endpoint.")
    api_key: SecretStr = Field(default=SecretStr("none"), description=(
        "Active endpoint API key; shown as **********."))
    effort: Optional[EffortLevel] = Field(default=None, description=(
        "The effort persisted for this peer by /effort; cleared on a switch."))

    @field_validator("effort", mode="before")
    @classmethod
    def _effort_yaml_bool(cls, v: Any) -> Any:
        return coerce_yaml_effort(v)


class ProviderConfig(BaseModel):
    """Detected LLM provider configuration. Written by localharness init."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    provider_type: Literal["ollama", "vllm", "llamacpp", "lmstudio", "strata", "unknown"] = Field(
        description="Detected provider type.",
    )
    base_url: str = Field(description="OpenAI-compatible base URL with /v1 suffix.")
    api_key: SecretStr = Field(default=SecretStr("none"), description=(
        "API key ('none' for local servers). Written as typed to the machine's 0600 config; shown "
        "as ********** everywhere. Machine-level only."))
    default_model: str = Field(description="First model from the detected backend's model list.")
    available_models: list[str] = Field(default_factory=list)
    supports_function_calling: Optional[bool] = Field(
        default=None,
        description=(
            "Whether the default model supports native function calling. "
            "None means not yet probed. Set by PROV-03 startup probe."
        ),
    )
    timeout_seconds: float = Field(
        default=600.0,
        description=(
            "HTTP timeout for LLM API calls. Default 600s suits slow local "
            "single-stream decode — a 4096-token completion at ~10 tok/s is ~410s, "
            "which the previous 300s default killed mid-generation."
        ),
    )
    inference_queue_wait_seconds: Optional[float] = Field(
        default=600.0,
        ge=0.0,
        description=(
            "#62: ceiling (seconds) on time a request spends WAITING for the local inference gate "
            "— the in-process semaphore and cross-process flock that serialize the shared GPU — "
            "NEVER the generation itself. On a multi-session single-GPU box, waiting behind another "
            "session's in-flight generation is LEGITIMATE, so the default is GENEROUS (600s): this "
            "is a backstop against a wedged/stuck slot, not a scheduler. On breach the request fails "
            "with a clear 'gave up waiting for a model slot' error naming the wait. 0 or null "
            "disables the bound (wait indefinitely). A dead endpoint is handled separately by a "
            "fail-fast TCP probe before the queue, so this ceiling only ever trims a genuinely "
            "stuck wait, never a healthy one."
        ),
    )
    reconnect_wait_seconds: float = Field(
        default=1800.0,
        ge=0.0,
        le=86400.0,
        description=(
            "The longest (seconds) the agentic loop waits for the model server to come back after a "
            "dropped connection before it ends the turn. 0 turns the wait off and keeps one short "
            "retry. A workspace may set it, like timeout_seconds, because it can only lengthen or "
            "shorten a wait for a dead server and never reach a new address (liveness only). Not "
            "inference_queue_wait_seconds: that one bounds the wait for a model slot, and its 0 or "
            "null still means wait indefinitely. A server that accepts the request but sends no "
            "response headers within timeout_seconds is read as gone too: when its /models still "
            "answers, the request is sent once more and that hang costs timeout_seconds twice."
        ),
    )


class ProposerConfig(BaseModel):
    """The autoresearch proposer's own config block, separate from `provider` (PROP-02): the
    proposer is called at its own address with its own key, never through the main provider.
    NO default model/base_url — explicit choice forced (mirrors ScenarioSpec.slice).
    Its model may be the main model again, answering at the proposer's address (a second local
    instance, or the same local server); a cloud model needs `api_key`.
    Cloud example: base_url=https://api.anthropic.com/v1, model=claude-..., api_key=<key>.
    Local 120B+ example: base_url=http://127.0.0.1:11434/v1, model=gpt-oss:120b,
    is_local=True, timeout_seconds=600 (LLMClient requires >=300s when is_local)."""
    model_config = ConfigDict(frozen=False, extra="forbid")
    base_url: str = Field(description=(
        "OpenAI-compatible base URL for the proposer model. Machine-level only: only the global "
        "config.yaml or overrides.yaml may set it; a workspace value that differs is ignored with a "
        "startup warning."))
    model: str = Field(description=(
        "Proposer model id. The main model again is fine when it answers at the proposer's "
        "address (a second local instance, or the same local server); a cloud model needs "
        "`api_key`."))
    # SecretStr (G2): masked wherever it is shown; proposer.py reads .get_secret_value().
    api_key: SecretStr = Field(default=SecretStr("none"),
                               description="API key ('none' for local). Machine-level only, as base_url is.")
    is_local: bool = Field(default=False, description="True for a slow local model; requires timeout_seconds >= 300.")
    timeout_seconds: float = Field(default=120.0, ge=1.0, le=3600.0)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1)


class SentinelConfig(BaseModel):
    """Eval-sentinel thresholds (REP-03/04). Auto-surfaced as `sentinel.*` registry knobs
    (REG-04). SEALED from the proposer — see _OFFREGISTRY_PREFIXES in experiment.py/adoption.py."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    overfit_gap_threshold: float = Field(
        default=0.10, ge=0.0, le=1.0,
        description="train_score - holdout_score above this flags overfitting (10pp default).")
    duplicate_similarity: float = Field(
        default=0.90, ge=0.0, le=1.0,
        description="difflib.SequenceMatcher ratio at/above which two consecutive same-component proposals are near-duplicate.")
    duplicate_consecutive_k: int = Field(
        default=3, ge=2, le=50,
        description="N consecutive near-duplicate proposals that trip the search-diversity-collapse alert.")
    saturation_k: int = Field(
        default=5, ge=2, le=100,
        description="A train fixture passed by the last K mutations is 'saturated' (rotation candidate).")
    saturation_ceiling: float = Field(
        default=0.99, ge=0.5, le=1.0,
        description="Per-fixture train score counted as 'passing' for saturation (tolerates Wilson noise).")


class LocalModelEntry(BaseModel):
    """A locally-downloaded checkpoint the managed server can serve by name.

    The /model picker offers `name`; a swap mounts/serves `path` with the server's shared
    extra_args plus this entry's own (e.g. a MoE-only backend flag that must never reach a
    dense sibling). `name` doubles as the served model id (--served-model-name)."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    name: str = Field(description="Picker + served model id (e.g. qwen3.6-27b).")
    path: str = Field(description="Host directory of the checkpoint (HF layout).")
    extra_args: list[str] = Field(
        default_factory=list,
        description="Per-model `vllm serve` args appended after the server's shared extra_args.",
    )
    quant: Optional[str] = Field(
        default=None,
        description="Quantization format, if known (e.g. 'nvfp4 (modelopt)'). Display-only.",
    )
    tps: Optional[float] = Field(
        default=None,
        description=(
            "Measured generation tokens/sec on THIS hardware — set only from a real "
            "measurement (bench run or live serve logs), never estimated."
        ),
    )


class ManagedServerConfig(BaseModel):
    """A model server the harness itself launched (init guided setup) and may
    restart — on `start` after a reboot, or on a REPL /model swap. Absent for
    user-managed servers."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    runtime: Literal["vllm", "llamacpp", "ollama", "lmstudio", "strata"] = Field(
        default="vllm",
        description=(
            "Which server the harness launches. 'vllm' (default) = the existing docker/binary "
            "vLLM path, unaffected. 'llamacpp' = the harness spawns llama.cpp's `llama-server` "
            "itself (0.11 Phase B). 'ollama' = the harness spawns the `ollama serve` daemon and "
            "loads a model into it (0.11 Phase D; `model` is the ollama tag, `binary` defaults to "
            "PATH `ollama`, `port` is the daemon port). 'lmstudio' = the harness drives LM Studio's "
            "headless `lms` CLI (0.11 Phase D5: daemon up → load → server start; `model` is the LM "
            "Studio model key, `binary` the `lms` path, `port` the OpenAI server port). 'strata' = "
            "the harness runs an installed Strata (`engine_dir`) on a GGUF it already holds. `runtime` "
            "drives the command builder + the lifecycle strategy. ADDITIVE: existing vLLM configs "
            "never set this and keep the default."
        ),
    )
    launch: Literal["binary", "docker"] = Field(
        default="binary",
        description="binary = a vllm executable (system or harness venv); docker = foreground `docker run` (DGX Spark route).",
    )
    binary: Optional[str] = Field(default=None, description=(
        "The server executable: `vllm` (launch=binary) or `llama-server` (runtime=llamacpp). "
        "Optional on llamacpp, where a record without one is declared, not launchable."))
    docker_image: Optional[str] = Field(default=None, description="Image to run (launch=docker).")
    model: str = Field(description=(
        "What the server loads: an HF repo id or checkpoint for vLLM, the GGUF path for llama.cpp "
        "(`-m`), the tag for Ollama, the model key for LM Studio."))
    port: int = Field(default=8081, description="Host port the OpenAI API is served on.")
    extra_args: list[str] = Field(default_factory=list, description=(
        "Extra server arguments, placed after the harness's own flags."))
    refarch: Optional[str] = Field(default=None, description="Reference-architecture key this setup came from.")
    local_models: list[LocalModelEntry] = Field(
        default_factory=list,
        description="Named local checkpoints the /model picker can swap to (restart-on-swap).",
    )
    gpu: bool = Field(
        default=True,
        description=(
            "Does this managed server occupy the GPU? EXPLICIT per owner ruling (no inference "
            "from provider_type/host). ADDITIVE — nothing keys off it in 0.11 Phase A. A future "
            "GPU-lock (Phase C heavy-swap) reads it to encode the box rule: at most one GPU-heavy "
            "backend active at a time, so switching to a cold heavy peer stops the incumbent and "
            "confirms the GPU is free before launching, while CPU-only peers coexist. Defaults "
            "True — a harness-managed vLLM server is GPU-bound."
        ),
    )
    bind_all: bool = Field(
        default=False,
        description=(
            "vLLM and llama.cpp: listen on every network interface (how 0.16 launched it) instead "
            "of this machine only. False (new installs) launches on 127.0.0.1: docker publishes "
            "`-p 127.0.0.1:<port>:8000`, a binary gets `--host 127.0.0.1` as its last argument, so "
            "a `--host` in `extra_args` cannot widen the launch. A config written before "
            "this setting existed is given `bind_all: true` by the config migration, so another "
            "machine using this server keeps working. Machine-level only, like all of `server`."
        ),
    )
    require_api_key: bool = Field(
        default=False,
        description=(
            "vLLM and llama.cpp: launch the server requiring the API key the harness sends it "
            "(provider.api_key, or the peer endpoint's api_key for a launched peer), passed in its "
            "environment and never on its command line; the harness's own readiness and "
            "model-list checks then send the key too. False (the default) launches it with no key, "
            "as 0.16 did: any program that can reach the port can use it. Machine-level only, like "
            "all of `server`."
        ),
    )
    mmproj: Optional[str] = Field(default=None, description=(
        "llama.cpp only: the multimodal projector GGUF passed as `--mmproj`; `~` is expanded at "
        "launch."))
    served_name: Optional[str] = Field(default=None, description=(
        "llama.cpp only: the alias the server answers to (`-a`); `/model` and `localharness "
        "model` match it while `model` stays the GGUF path."))
    engine_dir: Optional[str] = Field(default=None, description=(
        "Strata only: the Strata install the harness runs; `~` is expanded at launch, and its "
        "`.venv/bin/python` is the interpreter."))
    engine_config: Optional[str] = Field(default=None, description=(
        "Strata only: the config file Strata's setup wrote, relative to engine_dir."))
    context: Optional[int] = Field(default=None, ge=1, description=(
        "The window to serve; on llama.cpp it becomes `-c`. Unset means the harness computes it."))
    cache_type_k: Optional[str] = Field(default=None, description=(
        "llama.cpp only: the K cache type (`--cache-type-k`), e.g. q8_0."))
    cache_type_v: Optional[str] = Field(default=None, description=(
        "llama.cpp only: the V cache type (`--cache-type-v`), e.g. q8_0."))
    cache_ram: Optional[int] = Field(default=None, ge=0, description=(
        "llama.cpp only: host prompt-cache size in MiB (`--cache-ram`); 0 turns it off. Unset "
        "means the harness computes it."))
    speculative: Optional[Literal["off", "draft-mtp"]] = Field(default=None, description=(
        "llama.cpp only: speculative decoding. Unset = derived at launch (MTP drafting when the "
        "model has MTP layers and autosense.draft_mtp is on); off = never; draft-mtp = always."))
    reasoning_parser: Optional[str] = Field(default=None, description=(
        "vLLM only: the --reasoning-parser. Unset = derived from the checkpoint's config.json "
        "model_type; off = none."))
    tool_call_parser: Optional[str] = Field(default=None, description=(
        "vLLM only: the --tool-call-parser. Unset = derived from the checkpoint's config.json "
        "model_type; off = none."))
    api_key_file: Optional[str] = Field(default=None, description=(
        "llama.cpp only: an absolute path (`~` allowed) to the file holding the server's API key, "
        "passed as `--api-key-file`. Requires `require_api_key: true`. The harness checks only "
        "that it is a regular file and never reads it at launch."))
    env: Optional[dict[str, str]] = Field(default=None, description=(
        "llama.cpp only: LLAMA_ARG_* variables set in the server's environment at launch, for "
        "settings no record field holds. Never a key, host/port, download or TLS option. Numbers "
        "and booleans are written as text (99 -> \"99\", true -> \"true\"); quote any other value."))
    config_ini: Optional[str] = Field(default=None, description=(
        "llama.cpp only: the text of a llama.cpp config.ini carried on the record. It may not set "
        "the options `env` refuses."))
    effort: Optional[EffortLevel] = Field(default=None, description=(
        "The default reasoning effort while this preset serves."))

    @field_validator("effort", mode="before")
    @classmethod
    def _effort_yaml_bool(cls, v: Any) -> Any:
        return coerce_yaml_effort(v)

    @field_validator(
        "served_name", "mmproj", "cache_type_k", "cache_type_v", "api_key_file", "engine_dir", "engine_config")
    @classmethod
    def _argv_text_clean(cls, v: Optional[str], info: Any) -> Optional[str]:
        """These strings reach argv: a blank, NUL-bearing or multi-line one would crash `Popen` at
        launch or smuggle a second argument, so it is refused at load instead."""
        if v is None:
            return v
        if not v.strip() or "\x00" in v or "\n" in v or "\r" in v:
            raise ValueError(f"{info.field_name} must be a non-empty single line with no NUL byte")
        return v

    @field_validator("reasoning_parser", "tool_call_parser")
    @classmethod
    def _parser_name_clean(cls, v: Optional[str], info: Any) -> Optional[str]:
        """These strings become argv values of the vLLM launch; a leading `-` would be read as a
        flag, so only `off` or a plain parser name is accepted."""
        if v is None or v == "off":
            return v
        if not _PARSER_NAME_RE.fullmatch(v):
            raise ValueError(
                f"{info.field_name} must be a parser name (letters, digits, _ . -) or off")
        return v

    @field_validator("api_key_file")
    @classmethod
    def _api_key_file_absolute(cls, v: Optional[str]) -> Optional[str]:
        """The key file is named by an absolute path (after `~`), so no launch depends on the cwd."""
        if v is not None and not os.path.isabs(os.path.expanduser(v)):
            raise ValueError("api_key_file must be an absolute path (~ allowed)")
        return v

    @field_validator("env", mode="before")
    @classmethod
    def _env_scalars_to_text(cls, v: Any) -> Any:
        """An environment value is text, but YAML writes `99` and `true` as an int and a bool: those
        become `"99"` and `"true"` so the natural spelling loads. Anything that is not a scalar
        (empty, a list, a mapping) is refused with the quoting rule, naming the variable."""
        if not isinstance(v, dict):
            return v
        coerced: dict[Any, Any] = {}
        for name, value in v.items():
            if isinstance(value, bool):
                coerced[name] = "true" if value else "false"
            elif isinstance(value, (int, float)):
                coerced[name] = str(value)
            elif isinstance(value, str):
                coerced[name] = value
            else:
                raise ValueError(
                    f"env value for {name} must be text or a number; quote it (\"...\") "
                    "if it is neither")
        return coerced

    @field_validator("env")
    @classmethod
    def _env_names_admitted(cls, v: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
        """Only `LLAMA_ARG_*` names, none of the key, host/port, download or TLS options (the one
        table in provider/server.py), and no NUL byte or newline in a value. Every offender is
        named, in sorted order, so the message is the same for any dict order."""
        # Function-local: provider/server.py imports this module at module level.
        from localharness.provider.server import excluded_option

        if v is None:
            return v
        offences = []
        for name in sorted(v):
            reasons = []
            if not re.fullmatch(r"LLAMA_ARG_[A-Z0-9_]+", name):
                reasons.append("not a LLAMA_ARG_ name")
            category = excluded_option(name)
            if category is not None:
                reasons.append(f"a {category} option")
            if "\x00" in v[name] or "\n" in v[name] or "\r" in v[name]:
                reasons.append("value contains a NUL byte or newline")
            if reasons:
                offences.append(f"{name} ({', '.join(reasons)})")
        if offences:
            raise ValueError("env refuses " + "; ".join(offences))
        return v

    @field_validator("config_ini")
    @classmethod
    def _config_ini_keys_admitted(cls, v: Optional[str]) -> Optional[str]:
        """The INI text may not set an option `env` refuses, by env name or by flag name with its
        dashes stripped, in any section and any letter case. Comments, blank lines and section
        headers are skipped; a line without `=` is left to llama-server's own parser."""
        # Function-local: provider/server.py imports this module at module level. The walker is the
        # one the KV / MTP derivation reads the same text with (CR-01).
        from localharness.provider.autosense import config_ini_items
        from localharness.provider.server import excluded_option

        if v is None:
            return v
        offences = []
        for key, _value in config_ini_items(v):
            category = excluded_option(key)
            if category is not None:
                offences.append(f"config_ini refuses {key} (a {category} option)")
        if offences:
            raise ValueError("; ".join(offences))
        return v

    def entry_for(self, name: str) -> Optional[LocalModelEntry]:
        return next((e for e in self.local_models if e.name == name), None)

    _key_file_refused: bool = PrivateAttr(default=False)

    @property
    def key_file_refused(self) -> bool:
        """True when this session read `api_key_file` and the byte rule refused it. Session state, not
        configuration: it is never loaded, dumped, fingerprinted or compared, and it rides the spec
        object itself (the launch decision is never given a narrowed copy), so every launch path that
        meets this spec - `start`, a cold peer, the managed restart, a restore - sees the same answer."""
        return self._key_file_refused

    def set_key_file_refused(self, refused: bool) -> None:
        self._key_file_refused = bool(refused)

    def _engine_record_admitted(self, name: str) -> None:
        if self.bind_all is True or self.extra_args:
            raise ValueError(
                f"runtime={self.runtime}: bind_all and extra_args do not apply — {name}'s engine arguments "
                "live in its engine_config and it serves on 127.0.0.1 only")
        missing = [f for f in ("engine_dir", "engine_config", "served_name") if getattr(self, f) is None]
        if missing:
            listed = missing[0] if len(missing) == 1 else f"{', '.join(missing[:-1])} and {missing[-1]}"
            raise ValueError(f"runtime={self.runtime} requires {listed}")
        if not os.path.isabs(os.path.expanduser(self.engine_dir)):
            raise ValueError("engine_dir must be an absolute path (~ allowed)")
        config = PurePath(self.engine_config)
        if config.is_absolute() or ".." in config.parts:
            raise ValueError("engine_config must be a path inside engine_dir")

    @model_validator(mode="after")
    def _launch_target_present(self) -> "ManagedServerConfig":
        from localharness.provider.runtimes import RUNTIMES, has_engine_config
        row = RUNTIMES[self.runtime]
        for key, other in RUNTIMES.items():
            names = [n for n in other.record_fields
                     if key != self.runtime and n not in row.record_fields and getattr(self, n) is not None]
            if names:
                verb = "is" if len(names) == 1 else "are"
                raise ValueError(f"runtime={self.runtime}: {', '.join(names)} {verb} {other.name}-only (runtime: {key})")
        if self.api_key_file is not None and self.require_api_key is not True:
            raise ValueError("api_key_file requires require_api_key: true")
        for flag, why in row.derived_args.items():
            if any(a == flag or a.startswith(f"{flag}=") for a in self.extra_args):
                raise ValueError(f"runtime={self.runtime}: `{flag}` must not appear in extra_args — {why}.")
        if has_engine_config(self.runtime):
            self._engine_record_admitted(row.name)
        if not row.checkpoint:
            return self
        if self.launch == "binary" and not self.binary:
            raise ValueError("launch=binary requires `binary` (path to the vllm executable)")
        if self.launch == "docker" and not self.docker_image:
            raise ValueError("launch=docker requires `docker_image`")
        return self


CTRL_G_TAKEN_LINE = (
    "terminal.keys: ctrl-g skips a pending call and cannot be a nudge or line-break chord — "
    "use ctrl-o"
)


def _keys_collision_line(chord: str, nudge: list[str], newline: list[str]) -> str:
    """The one refusal line for a chord that two set lists share (spec 21 §5).

    It offers `ctrl-o` when neither list uses it, as the list the colliding
    chord calls home (`newline` for `shift-enter`, `nudge` for every other chord), so following
    the example and then retrying the person's own change succeeds. When it is taken the example
    is left out. Only vocabulary names and constants go into the line."""
    head = f"terminal.keys: {chord} is in both nudge and newline — set one list without it first"
    free = None if "ctrl-o" in (*nudge, *newline) else "ctrl-o"
    if free is None:
        return f"{head}, then retry"
    home = "newline" if chord == "shift-enter" else "nudge"
    return f"{head} (e.g. localharness components set terminal.keys.{home} {free}), then retry"


class TerminalKeysConfig(BaseModel):
    """The chords for the nudge and the line break in the terminal box (spec 21 §5). Nested on
    `TerminalConfig` as `keys`; machine-level only."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    nudge: list[ChordName] = Field(
        default_factory=lambda: ["alt-enter"],
        description=(
            "Chords that send the typed line into the running turn now (a nudge): alt-enter, "
            "shift-enter or ctrl-o. A list or a comma-separated string is read. An empty "
            "list leaves the typed `!` prefix as the only way to nudge. A list you set away from "
            "its default takes its chords from the newline list when that one is at its default. Applies at the next "
            "start. Mutable via `localharness components set terminal.keys.nudge <chords>`. "
            "Machine-level only."
        ),
    )
    newline: list[ChordName] = Field(
        default_factory=lambda: ["shift-enter"],
        description=(
            "Chords that insert a line break in the box: alt-enter, shift-enter or "
            "ctrl-o. A list or a comma-separated string is read. An empty list leaves "
            "backslash-then-Enter as the only way to break a line. A list you set away from "
            "its default takes its chords from the nudge list when that one is at its default. Applies at the next "
            "start. Mutable via `localharness components set terminal.keys.newline <chords>`. "
            "Machine-level only."
        ),
    )

    @field_validator("nudge", "newline", mode="before")
    @classmethod
    def _read_comma_string(cls, v: Any) -> Any:
        """A string reads as a comma-separated list; blank pieces are dropped, so a blank string
        is the empty list. Anything else goes to pydantic unchanged."""
        if isinstance(v, str):
            v = [piece.strip() for piece in v.split(",") if piece.strip()]
        if isinstance(v, list) and "ctrl-g" in v:
            raise ValueError(CTRL_G_TAKEN_LINE)
        return v

    @field_validator("nudge", "newline", mode="after")
    @classmethod
    def _keep_each_chord_once(cls, v: list[str]) -> list[str]:
        """A chord repeated in one list is kept once, in first-seen order. Done after element
        validation, so a non-hashable raw element is a validation error, never a TypeError."""
        return list(dict.fromkeys(v))

    @model_validator(mode="after")
    def _resolve_precedence(self) -> "TerminalKeysConfig":
        """A list counts as set only when it is in `model_fields_set` and its value differs from the
        field's default. A set list wins over a list that is not set: the chords it names leave the
        other list, silently. A list at its default value always yields, whether it was left out,
        dumped by `model_dump()` or written out by hand, so a dump that is merged with an overlay
        and validated again never refuses. Two lists set away from their defaults that share a
        chord are refused. `model_fields_set` is read before anything is written, and the trimmed
        list goes in with `object.__setattr__`: a plain assignment would add the field to that set."""
        fields_set = set(self.model_fields_set)
        fields = type(self).model_fields
        nudge_set = "nudge" in fields_set and self.nudge != fields["nudge"].get_default(
            call_default_factory=True
        )
        newline_set = "newline" in fields_set and self.newline != fields["newline"].get_default(
            call_default_factory=True
        )
        if nudge_set and newline_set:
            shared = next((c for c in self.nudge if c in self.newline), None)
            if shared is not None:
                raise ValueError(_keys_collision_line(shared, self.nudge, self.newline))
            return self
        if nudge_set:
            trimmed = [c for c in self.newline if c not in self.nudge]
            if trimmed != self.newline:
                object.__setattr__(self, "newline", trimmed)
        elif newline_set:
            trimmed = [c for c in self.nudge if c not in self.newline]
            if trimmed != self.nudge:
                object.__setattr__(self, "nudge", trimmed)
        return self


class TerminalConfig(BaseModel):
    """Interactive terminal-REPL behavior (type-anytime input box). Nested on HarnessConfig
    as `terminal`; both switches default ON."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    inputbox_enabled: bool = Field(
        default=True,
        description=(
            "Persistent type-anytime input box: keep an input box live during a turn so you can "
            "queue messages / nudge the running turn. Off reverts to the classic read_input "
            "sequencing (one prompt between turns). "
            "Mutable via `localharness components set terminal.inputbox_enabled <true|false>`."
        ),
    )
    input_router_tier2_enabled: bool = Field(
        default=True,
        description=(
            "Allow the input router's tier-2 LLM classifier (one bounded call) when the tier-1 "
            "lexical rules abstain. Off falls back to tier-1 + queue-by-default (no model call). "
            "Mutable via `localharness components set terminal.input_router_tier2_enabled <true|false>`."
        ),
    )
    show_reasoning: bool = Field(
        default=False,
        description=(
            "Stream the model's reasoning (thinking) into the terminal as dim lines while it "
            "generates, so a long think is visible instead of dead air. Needs the server's "
            "reasoning parser (vLLM --reasoning-parser, llama.cpp --reasoning-format, Ollama "
            "think); without one the thinking arrives as inline <think> text that the harness "
            "strips. `localharness start --show-reasoning` turns it on for one session; "
            "/reasoning toggles it live."
        ),
    )
    keys: TerminalKeysConfig = Field(
        default_factory=TerminalKeysConfig,
        description=(
            "The chords for the nudge and the line break in the terminal box (spec 21 §5). "
            "Machine-level only."
        ),
    )


class ChannelsConfig(BaseModel):
    """Rules for the remote channels — the phone app (`mobile`) and Discord (`dispatch`)."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    remote_unattended: bool = Field(
        default=True,
        description=(
            "May a remote channel (the phone app, Discord) switch the session to `unattended` and "
            "answer a question with \"always\"? True (the default) keeps 0.16's behaviour: a paired "
            "phone or an allowlisted Discord account can do both. False refuses both from every "
            "remote channel with one line naming this setting; an interactive terminal (a tty, "
            "without --no-input, not launched by the agent) and Zed are never affected, while a "
            "--no-input, piped or agent-launched session is locked like a remote one. "
            "Not for a session on a remote channel that no person at a terminal started: that one "
            "is locked whatever this says, and its mode can only be made stricter from the channel. "
            "Machine-level only."
        ),
    )

    unattended_max_actions: int = Field(
        default=100,
        ge=1,
        description=(
            "The most tool calls one turn of any loop may dispatch while no local operator is "
            "attached (anything but an interactive terminal or Zed: the phone, Discord, a "
            "--no-input, piped or model-launched start), in every permission mode, checked before "
            "each model call (the calls of the iteration in progress complete). 100 is the value "
            "the old cap had. Machine-level only."
        ),
    )


class InstructionsConfig(BaseModel):
    """How much of a project's own instructions file (CLAUDE.md, AGENTS.md or
    .localharness/INSTRUCTIONS.md) the session takes in. Machine-level only: a project's
    `.localharness/` loads with no prompt, so it may not widen what a file it ships can take from
    the window or push that file into every child."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    max_ratio: float = Field(
        default=0.25,
        gt=0,
        le=0.5,
        description=(
            "The largest share of the context window a project's instructions file may take, "
            "measured in tokens through four characters per token. Above it the file is not used "
            "and one line names the limit. 0.25 gives a 64 KB limit on a 65,536-token window. "
            "Above 0, at most 0.5. Machine-level only."
        ),
    )

    children: bool = Field(
        default=True,
        description=(
            "Do delegated children receive the same project instructions file as the session that "
            "started them? True (the default) gives them the one text; False leaves it to the "
            "session alone. Machine-level only."
        ),
    )


class AutosenseConfig(BaseModel):
    """How the harness sizes and tunes the server it launches. Machine-level only: these set
    memory margins and the folders searched for model files on this machine's hardware, and steer
    the flags derived at launch, so a project may not move them. Each ratio is a share bounded to
    (0, 1]. `kv_cache_type`, `draft_mtp` and `draft_p_min` are not fingerprinted by machine trust:
    each selects among closed values, and the section is machine-only."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    compute_margin_ratio: float = Field(default=0.10, gt=0.0, le=1.0, description=(
        "Share of the weights' bytes held back for compute buffers when the harness sizes a "
        "window."))
    compute_reserve: float = Field(default=3.0, ge=0.0, le=64.0, description=(
        "GiB of GPU memory held back beside compute_margin_ratio for what a llama.cpp launch's bytes "
        "do not price: compute buffers and the CUDA context (about 2.7 GiB measured on a dense 27B at "
        "131,072 tokens)."))
    template_margin_ratio: float = Field(default=1 / 64, gt=0.0, le=1.0, description=(
        "Share of the window held back for chat-template overhead (default 1/64 of the window). "
        "Applies to the main agent's loop; subagents and the bench keep 1/64."))
    unified_reserve_ratio: float = Field(default=0.15, gt=0.0, le=1.0, description=(
        "Share of total memory held back on a unified-memory machine."))
    cache_ram_ratio: float = Field(default=0.40, gt=0.0, le=1.0, description=(
        "Share of available RAM minus host-resident weights given to llama.cpp's prompt cache."))
    cache_ram_ceiling_ratio: float = Field(default=0.50, gt=0.0, le=1.0, description=(
        "The prompt cache's ceiling as a share of total RAM."))
    notify_ratio: float = Field(default=0.25, gt=0.0, le=1.0, description=(
        "`start` reports the window when the served window falls short of the fit by more than "
        "this share."))
    model_roots: list[str] = Field(
        default_factory=lambda: ["~/models", "~/.cache/huggingface"],
        description="The folders searched for GGUF files.",
    )
    kv_cache_type: str = Field(default="q8_0", description=(
        "The K and V cache type the harness gives a llama.cpp launch whose record sets none; f16 "
        "restores the 0.18 launch."))
    draft_mtp: bool = Field(default=True, description=(
        "Whether a model with MTP layers drafts with them (llama.cpp --spec-type draft-mtp)."))
    draft_p_min: float = Field(default=0.6, ge=0.0, le=1.0, description=(
        "--spec-draft-p-min for a derived draft-mtp (llama.cpp's own default is 0.0)."))

    strata_dir: Optional[str] = Field(default=None, description=(
        "The Strata clone the harness may launch from (a program the harness runs; its `terminal/` "
        "folder is the install); unset means ~/Strata, else ~/src/Strata. Machine-level only."))

    @field_validator("strata_dir")
    @classmethod
    def _strata_dir_clean(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and (not v.strip() or "\x00" in v or "\n" in v or "\r" in v):
            raise ValueError("strata_dir must be a non-empty single line with no NUL byte")
        if v is not None and not os.path.isabs(os.path.expanduser(v)):
            raise ValueError("strata_dir must be an absolute path (~ allowed)")
        return v

    @field_validator("kv_cache_type")
    @classmethod
    def _kv_cache_type_known(cls, v: str) -> str:
        if v not in KV_CACHE_TYPES:
            raise ValueError(
                f"kv_cache_type must be one of {', '.join(KV_CACHE_TYPES)} (got {v!r})")
        return v


class EffortBudgetConfig(BaseModel):
    """What share of a reply's output headroom each reasoning level may spend. Machine-level only,
    like `autosense`. Ratios, never levels; each is bounded to (0, 1]."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    low_ratio: float = Field(default=0.125, gt=0.0, le=1.0, description=(
        "The reasoning share of a request's output headroom at effort low."))
    high_ratio: float = Field(default=0.5, gt=0.0, le=1.0, description=(
        "The reasoning share of a request's output headroom at effort high."))


class HarnessConfig(BaseModel):
    """Root harness configuration. Stored at ~/.localharness/config.yaml."""
    model_config = ConfigDict(frozen=False, extra="forbid")

    version: str = Field(default="1", description="Config schema version.")
    provider: ProviderConfig
    extra_endpoints: list[EndpointRef] = Field(
        default_factory=list,
        description="Peer OpenAI-compatible endpoints the /model tree can switch to, beyond the "
        "primary provider. Each is an already-running server (attach); lifecycle management is out "
        "of scope for this step. The primary provider is the implicit endpoint[0] — never "
        "duplicated here. Empty (the default) = single-endpoint behavior, unchanged.",
    )
    active_endpoint: Optional[ActiveSelection] = Field(
        default=None,
        description="Set when the session has switched to a NON-primary endpoint+model via /model "
        "(cross-endpoint). Recorded additively so it never mutates provider/server. None = the "
        "primary provider is active.",
    )
    pending_preset: Optional[str] = Field(
        default=None,
        description="The preset the next start serves, recorded by `localharness model <name>` "
        "from the shell. Machine-level only.",
    )
    terminal: TerminalConfig = Field(
        default_factory=TerminalConfig,
        description="Interactive terminal-REPL behavior (type-anytime input box switches).",
    )
    channels: ChannelsConfig = Field(
        default_factory=ChannelsConfig,
        description="Remote-channel rules (the phone app, Discord). Machine-level only.",
    )
    instructions: InstructionsConfig = Field(
        default_factory=InstructionsConfig,
        description="The project instructions file's size bound and whether children get it. "
                    "Machine-level only.",
    )
    org: OrgConfig = Field(default_factory=OrgConfig)
    server: Optional[ManagedServerConfig] = Field(
        default=None,
        description="Harness-managed model server (written by init guided setup). None = user-managed.",
    )
    autosense: AutosenseConfig = Field(
        default_factory=AutosenseConfig,
        description=(
            "How the harness sizes the window and prompt cache of a server it launches (memory "
            "margins, the folders searched for model files). Machine-level only."),
    )
    effort_budget: EffortBudgetConfig = Field(
        default_factory=EffortBudgetConfig,
        description=(
            "The share of a reply's output headroom each reasoning level may spend. "
            "Machine-level only."),
    )
    proposer: Optional[ProposerConfig] = None
    sentinel: SentinelConfig = Field(
        default_factory=SentinelConfig,
        description="Eval-sentinel thresholds (REP-03/04). Addressable via `sentinel.{overfit_gap_threshold,duplicate_similarity,duplicate_consecutive_k,saturation_k,saturation_ceiling}`.")

    @field_validator("pending_preset")
    @classmethod
    def _pending_preset_clean(cls, v: Optional[str]) -> Optional[str]:
        """The same rule as `_argv_text_clean`: a blank, NUL-bearing or multi-line name is refused."""
        if v is None:
            return v
        if not v.strip() or "\x00" in v or "\n" in v or "\r" in v:
            raise ValueError("pending_preset must be a non-empty single line with no NUL byte")
        return v

    @model_validator(mode="after")
    def _peer_inherits_primary_binary(self) -> "HarnessConfig":
        """A llama.cpp peer with no binary takes the primary's, decided once here at load and never
        at launch. The primary must be llama.cpp with a binary; a vLLM or declared-only primary
        lends nothing. The assignment is in place so the peer's lifecycle object keeps its identity
        (`_active_heavy` compares by it) and the YAML file is untouched."""
        from localharness.provider.runtimes import RUNTIMES
        primary = self.server
        if primary is None or not primary.binary or not RUNTIMES[primary.runtime].path_binary:
            return self
        for ep in self.extra_endpoints:
            life = ep.lifecycle
            if life is not None and life.runtime == primary.runtime and not life.binary:
                life.binary = primary.binary
        return self
