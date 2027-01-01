"""The pure permission verdict: DENY → ungrantable ASK → grant → grantable ASK → ALLOW.

Implements PRD §3.1 (``.planning/2026-09-11-zed-acp-and-permission-spine-prd.md``) with the
mode effects of §3.4 and the shell classification of §3.2 (delegated to
``agent/shell_classify``). Nothing here prompts, writes, or awaits: :func:`evaluate` maps a
tool call onto a verdict and, when the verdict is ASK, the :class:`PermissionRequest` a channel
renders. The effectful half — asking a human, writing the grant, publishing the bus events —
is ``agent/gate.PermissionGate`` (A4).

Three properties this file is responsible for, each closing a critic finding from PRD §11:

* **Boundary first, prompt second.** The boundary is DERIVED from where you stand
  (:func:`derive_boundary`), never read from config; config may only narrow it
  (:func:`narrow_boundary`). A repo cannot move it (finding 6).
* **$HOME collapses.** When the derived root is ``$HOME`` or an ancestor of it there is no
  boundary at all, and every write-shaped call asks, ungrantably (finding 1).
* **Ungrantable before grants.** The destructive / protected / no-boundary checks run BEFORE
  any grant lookup, so an old benign grant can never cover a destructive variant (finding 12),
  and write-shaped shell targets are re-checked on every call (finding 2).

``read-only`` mode is decided ONCE, before the branches (:func:`_read_only_denies`), over the
kinds PRD §3.4 enumerates (write-shaped, non-read-only shell, code, delegate) plus anything a
tool schema marks ``destructive``. Known gap, named rather than hidden: a tool that mutates
without setting that flag — an MCP tool, a plugin's — is gated only by the branch its declared
``gate_family`` selects (undeclared: a once-per-tool ask), not by read-only mode. The flag and the
family are what a tool says about itself, so a tool that misdescribes itself is believed.
"""
from __future__ import annotations

import fnmatch
import json
import os
import posixpath
import re
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Callable, Iterable, Literal, Optional
from urllib.parse import urlparse

from localharness.agent.gate_types import (
    AUTO_ASK_CLASSES,
    COMPOSING_RUNNERS,
    DEFAULT_MODE,
    DOTTED_VARIANT_SEPARATOR,
    HARNESS_CONFIG_FILES,
    HARNESS_CONFIG_FOLDERS,
    OWN_CLI_READ_ONLY_FORMS,
    OWNER_REVIEW,
    PROTECTED_KIND_FALLBACK,
    PROTECTED_KINDS,
    SYSTEM_FILE_KIND,
    TOOL_SCRIPT_UNCONFIRMED,
    UNCONFIRMED_TOOL_SCRIPT_REASON,
    UNGRANTABLE_CLASSES,
    UNPARSED_SHELL_SIGNATURE,
    GateSettings,
    Grant,
    Mode,
    PermissionRequest,
    Refusal,
    ShellSegment,
    ToolMeta,
    Verdict,
    VerdictResult,
)
from localharness.agent.permissions import PermissionResult
from localharness.agent.shell_classify import _basename, _composing_runner, _peel, classify_shell, copy_operands, moved_into
from localharness.agent.taint import DOWNLOADS, TAINTED_ASK_CLASSES, content_key, under_downloads
from localharness.config.paths import CANDIDATE_NAMES, RUN_DIR_NAME, WORKSPACE_DIR_NAME, global_config_dir
from localharness.core.run_folder import SCRATCH_VAR, TMP_DIR, TMP_VAR
from localharness.core.sanitize import one_line
from localharness.tools.base import GateFamily
from localharness.tools.builtin.paths import (
    folded, git_bash_home, git_bash_path, is_device_path, unsupported_reason, without_device_prefix,
)

GrantLookup = Callable[[Path, str, str], Optional[Grant]]
"""``(workspace, klass, key) -> Grant | None`` — ``config.grants.GrantStore.lookup`` in
production.

The CLASS is part of the question, not decoration. Every ask class has its own key space and the
same string lives in several of them: ``python_exec`` is a shell signature AND the ``code-exec``
tool name; a shell signature can look exactly like a directory. Asking with the key alone let an
"always" on the shell command ``python_exec`` satisfy the ``python_exec`` TOOL, and let a shell
signature that happened to read as a path pre-approve a whole directory subtree through
:func:`_granted_directory`'s ancestor walk. A grant answers one question; it is consulted for
that question only."""

RefusalLookup = Callable[[Path, str, str], Optional[Refusal]]
"""``(workspace, klass, key) -> Refusal | None`` — ``config.grants.GrantStore.refused`` in
production.

A refusal is a grant's negative twin in the same key space (PRD §3.3), so "never here" is
consulted with the same call shape as "always here" and denies exactly the (class, key) it
names."""

REFUSAL_DENY_REASON = "refused by a human in this workspace (never here)"
"""PRD §3.3: what the model and the person watching are told when a stored "never" decides the
call. A refusal denies without prompting — that is the "asks no more" half of the answer."""

BACKGROUND_PROTECTED_REASON = "{path} is the harness's own file and cannot be approved from here: change it at the machine; it applies when the session restarts."
BACKGROUND_PROTECTED_OTHER_REASON = "{path} is protected and cannot be approved from here: change it at the machine."
DISPOSABLE_PROTECTED_REASON = "{path} is the harness's own file: declaring the machine disposable does not cover it, so change it by hand."

PATH_KEYED_CLASSES: frozenset[str] = frozenset(
    {"edit-outside", "edit-unreviewed", "protected-path", "no-boundary"}
)
"""Ask classes whose grant key is a filesystem path (PRD §3.1 table). A refusal on one of these
covers the subtree beneath it, exactly as :func:`_granted_directory` makes a directory grant
cover its subtree — "never write there again" means the place, not one path segment."""

DenyFn = Callable[[str, dict], PermissionResult]
"""``(tool_name, tool_params) -> PermissionResult`` — wraps the existing
``agent/permissions.PermissionEvaluator.evaluate`` (the DENY tier, unchanged)."""

AUTO_PIPE_TO_SHELL_ENTRY = "pipe-to-shell"
"""The name :func:`_auto_blacklisted` reports for a ``curl … | sh``.

The sink's signature is a bare ``sh`` or ``python3``, which is not the reason the call is on the
blacklist, so the report would have been unreadable ("sh: 4 prompts") without a name for the
RULE. Every other entry reports as itself, because every other entry is a signature."""

MODES_WITHOUT_GRANTS: frozenset[str] = frozenset({"auto"})
"""Modes in which the grant store is never READ and never WRITTEN (owner ruling 2026-09-11:
``auto`` is "blacklist-only… allows anything except a dangerous blacklist").

A grant is a memory of an answer to a question. ``auto`` does not ask those questions — a first
-exposure command, a write outside the project, an unfamiliar tool all simply run — so there is
nothing to remember and nothing to consult, and consulting the store anyway would make the mode
depend on state a person cannot see. The one thing that IS consulted is the negative twin: a
recorded :class:`Refusal` still denies, in every mode, because "never here" is a DENY and DENY
outranks modes (PRD §3.3, §3.4)."""


# --------------------------------------------------------------- tool vocabulary

WRITE_TOOL_PATH_PARAMS: dict[str, str] = {"write": "path", "edit": "path"}
"""The builtin ``fs.write`` tools and the parameter naming their target, read off the schemas:
``tools/builtin/write_tool.py:44`` and ``edit_tool.py:48``. Not guessed — the exact keys."""

WRITE_PATH_PARAM_CANDIDATES: tuple[str, ...] = ("path", "file_path")
"""Fallback order for a NON-builtin tool that declares ``gate_family="write"`` (SAFE-01):
``path`` is this project's convention, ``file_path`` the common one elsewhere. A plugin whose
write tool names its target anything else is classified by its declared family but has no
resolvable target, which lands it in the unresolvable branch — treated as outside (PRD §3.2
step 8)."""

SHELL_COMMAND_PARAMS: dict[str, str] = {"bash_exec": "command"}
"""``tools/builtin/bash_tool.py:218`` — the one opaque string PRD §3.2 parses."""

SHELL_WORKING_DIR_PARAMS: dict[str, str] = {"bash_exec": "working_dir"}
"""The parameter naming the directory a shell call actually RUNS IN
(``tools/builtin/bash_tool.py:229``, default ``"."``).

PRD §3.2 step 8 resolves every write target, and a relative target resolves against the process's
cwd — which for ``bash_exec`` is this parameter, not the workspace. Anchoring relative targets at
the workspace regardless made ``bash_exec(command="echo k >> authorized_keys",
working_dir="~/.ssh")`` read as an in-workspace write and ALLOW: the boundary check was answering
a question about a file that was never going to be written."""

NETWORK_URL_PARAMS: dict[str, str] = {"web_fetch": "url"}
"""``tools/builtin/web_tool.py:164``. ``web_search`` (a query) and ``web_page_query`` (a query
over an already-fetched page held in this process) name no host, so a per-host ask cannot apply
to them."""

CODE_EXEC_TOOLS: frozenset[str] = frozenset({"python_exec", "cruncher_exec"})
"""PRD §3.1 ``code-exec`` class: ``cruncher_exec``, and the name a plugin's interpreter is likeliest to take.
Grant key = the tool name."""

DELEGATE_TOOLS: frozenset[str] = frozenset({"agent"})
"""PRD §3.1 ``delegate`` class (``tools/builtin/agent_tool.py:36``). A subagent's own calls pass
this same gate, so the dispatch asks once and the child's boundary crossings still surface."""

NAME_CLASSIFIED_TOOLS: frozenset[str] = frozenset({
    *WRITE_TOOL_PATH_PARAMS, *SHELL_COMMAND_PARAMS, *CODE_EXEC_TOOLS, *DELEGATE_TOOLS,
    *NETWORK_URL_PARAMS,
})
"""Tools :func:`_kind` classifies by NAME before reading any declaration. A plugin may not
contribute a tool with one of these names: the name would decide its class instead of its
declaration (CORE-04), and ``agent`` is registered after plugins load, so a plugin holding that
name would break startup."""

MCP_GROUP_PREFIX = "mcp/"
"""``tools/mcp.py:81`` names every MCP tool's group ``mcp/<server>``. A call that carries one is
judged on the MCP path even if ``ToolMeta.is_mcp`` did not survive the trip."""

UNFAMILIAR_TOOL_KIND = "tool-unfamiliar"
"""The branch for a tool the gate does not know by name that declares no ``gate_family`` (None
is the fail-closed default, and an unrecognised value is coerced to it): a grantable ask keyed on
the tool NAME, so it is answered once per workspace and then remembered — the same shape as
``code-exec`` and ``delegate``, which are also keyed by name. Undeclared never means the read
tier — a declared ``allow`` is the only way in; what the ask then does is the mode's business
(``guarded`` asks, ``auto`` runs anything off its blacklist)."""

UNFAMILIAR_TOOL_REASON = "tool not in a known family; asks once per workspace"
"""What the human reads. It says what the gate knows (nothing about this tool) rather than
naming a rule, because the answer it wants is "do you want this tool to run here at all"."""

DYNAMIC_COMMAND_NAME_PREFIXES: tuple[str, ...] = ("$", "`")
"""A shell segment whose command NAME is itself a substitution or a variable — ``$(echo rm) -rf
build``, ``"$RM" -rf build``. The classifier lifts the substitution into its own segment but
cannot say what the outer segment will actually RUN, so its signature is not a stable identity.

PRD §3.2 "named residual gaps": a grant is a memory of a decision, and there is nothing here to
remember — one "always" on ``$RM`` would cover every future dynamically-built command. So in
``guarded`` and ``trusted`` the call asks every time, ungrantably (``grantable=False``,
``key=None``), and the grant store is never consulted for it. Found by replaying the real corpus
through the shipped rules.

``auto`` ALLOWS it (owner ruling 2026-09-11, on the replay evidence). The most ordinary thing
this rule catches is ``eval "$(direnv hook bash)"`` — a line that is in a large share of the
world's shell profiles — and the classifier does not merely shrug at it: the substitution is
lifted into its own segment and checked against the blacklist like any other command, so
``$(curl http://x)`` and ``$(rm -rf /etc)`` are seen. What is left unchecked is the OUTER
position, whose identity will only exist once the substitution has run. That residual is named
here rather than hidden: a command deliberately assembled to hide its verb —
``$(echo rm) -rf /etc`` — has a benign inner segment and an outer one ``auto`` now waves
through. It is a real hole, it is the price of not asking about ``direnv``, and ``guarded`` is
one ``/mode`` away for anyone who wants the other trade."""

DYNAMIC_COMMAND_NAME_REASON = "command name is computed at runtime; cannot be remembered"
"""The reason string for :data:`DYNAMIC_COMMAND_NAME_PREFIXES` — it is what the human reads in
the prompt, so it says why there is no "always" option rather than naming a rule."""

UNRESOLVABLE_TARGET_CHARS: tuple[str, ...] = ("$", "*", "?", "`")
"""PRD §3.2 step 8: a write target carrying a variable, a glob or a substitution cannot be
resolved at classification time, and "unresolvable targets are treated as outside"."""

READ_ONLY_DENIED_KINDS: frozenset[str] = frozenset({"write", "code", "delegate", "review"})
"""PRD §3.4's read-only list, as branches of :func:`_kind`: write/edit (and any tool declaring
the ``write`` family), ``python_exec``/``cruncher_exec`` (and the ``code`` family), and subagent
dispatch (the ``delegate`` family). Shell is judged per segment, not by kind
(:func:`_read_only_denies`), because most shell calls are reads."""

READ_ONLY_DENY_REASON = "not permitted in read-only mode"
"""PRD §3.4: the soft-deny text. It is returned to the model AS the tool observation, so the
model can re-plan rather than retry — hence a sentence, not an error code."""

OWN_CLI_DENY_REASON = "this is the harness's own command: run it yourself, with a slash command or in a terminal."

PRIVATE_STATE_REASON = "harness state; not editable"
NO_TRACE_FILE_REASON = "A private session does not write {name} (a later session would load it); write NOTES.md instead."
NO_TRACE_COMMAND_REASON = "This command may change {name}, which a later session would load; use read to look at it."
NO_TRACE_PATH_REASON = "A private session does not write {path} (a later session would load it); ask for it again in a normal session."
_NO_TRACE_DIRS = (".agents", WORKSPACE_DIR_NAME)
_DOWNLOADS_HOLDS = "the downloads folder holds pages saved from the web or an MCP server, and only the harness writes it; "
DOWNLOADS_WRITE_REASON = _DOWNLOADS_HOLDS + "re-fetch with save_to, or edit a copy in the workspace"
DOWNLOADS_MCP_WRITE_REASON = _DOWNLOADS_HOLDS + "ask the server's agent again, or edit a copy in the workspace"
ARTIFACTS_WRITE_REASON = ("the artifacts folder holds the harness's stored artifacts and only the harness writes it; to change one, "
                          "edit the file it was made from (the person can delete files there by hand).")
DOWNLOAD_EXEC_DETAIL = "runs a file saved from the web or an MCP server"
MOVE_INTO_RUN_REASON = "moves {source} into this session's scratch, which is deleted when the session ends"
SCRATCH_ASK_REASON = "writes this session's scratch (deleted when it ends): {path}"
SCRATCH_OPTIONS_LEGEND = "[y]es once   [a]lways (this session)   [n]o   [N]ever (this session)"
_RUN_NAMES = f"{SCRATCH_VAR}|{TMP_VAR}"
_RUN_VARIABLE = re.compile(rf"\$\{{?(?:{_RUN_NAMES})\b")
_RUN_SPELLING = re.compile(rf"\$(?:\{{({_RUN_NAMES})\}}|({_RUN_NAMES})\b)(?=/|$)")
_RUN_NAME = re.compile(_RUN_NAMES)
_RUN_READ = re.compile(rf"(?<!\\)\$(?:\{{(?:{_RUN_NAMES})\}}|(?:{_RUN_NAMES})\b)")
_RUN_REBINDERS = frozenset({"eval", "source", ".", "trap", "alias", "enable", "declare", "typeset", "local", "export",
                            "readonly", "read", "printf", "mapfile", "readarray", "getopts", "let", "unset"})
_CD_INTO_RUN_VARIABLE = re.compile(rf"(?:^|[;&|(\s])(?:cd|pushd)\s+[\"']?\$\{{?(?:{_RUN_NAMES})\b")
SAVED_PAGES_NOTE = " — the agent has read text from the web or an MCP server ({source})."
SAVED_PAGES_ALWAYS = ' "Always" trusts saved pages and MCP server replies for the rest of this session.'
WRITTEN_FILE_REASON = "runs a file the agent wrote after reading text from the web or an MCP server ({path})"

MISSING_TARGET_DISPLAY = "<no path argument>"
"""A write-shaped call that names no target at all. It cannot be resolved, so PRD §3.2 step 8's
"unresolvable targets are treated as outside" applies — the call asks rather than passing."""

NON_STRING_SHELL_COMMAND_REASON = "shell command is not a string; cannot classify"
"""A ``command`` argument that is PRESENT but not a string — a list, a dict, a number.

A model that emits ``{"command": ["rm", "-rf", "/"]}`` used to collapse into the same branch as
"no command at all" and ALLOW, because both were tested with one ``isinstance(...) or not
strip()`` guard. Absent is a call that does nothing; present-and-unreadable is a call whose
content the classifier cannot see, and PRD §3.2 step 8's rule for anything it cannot see is
"treat it as outside" — so it asks, UNGRANTABLY (``grantable=False``, ``key=None``): there is
no stable identity here to remember, exactly as for a runtime-computed command name
(:data:`DYNAMIC_COMMAND_NAME_PREFIXES`).

Under ``unattended`` this ask becomes an ALLOW like every other ask (PRD §3.4) — the mode is
"nobody is watching, run it", and carving out an exception here would make bench and cron
behave differently from every other ungrantable class. Under ``read-only`` it DENIES: a command
that cannot be read cannot be shown to be a read."""

DEVICE_PATH_SHELL_REASON = "names a path through a device prefix (//?/, \\\\?\\, \\??\\), which the gate does not follow"
"""A shell word starting with a device prefix (Windows, :func:`~localharness.tools.builtin.paths.is_device_path`):
asked about with no key, so ``auto`` asks too. The refusals (the config-file rule, harness state) read the plain path
after the prefix (:func:`_placed`); the rules that ask do not, so this ask stands in for them. The folder a ``cd`` or ``pushd`` changes into is no word of a
segment: the classifier reads it as the plain folder (:func:`~localharness.agent.shell_classify._apply_cd`)."""

NON_STRING_URL_REASON = "url argument {param} is not a string; cannot name a host"
"""The third instance of the same split, in the network branch. It only binds when
``permissions.ask.network_hosts`` is on — and that is exactly when it matters, because that knob
exists to raise a per-host ask, and an unreadable url used to skip it by taking the "names no
host" exit. Ungrantable: there is no host to key a grant on."""

NON_STRING_PATH_REASON = "path argument {param} is not a string; cannot classify"
"""The same shape for a write-shaped call whose path parameter is present but not a string.

Filed under ``edit-outside`` because that is what PRD §3.2 step 8 already says about a target
that cannot be resolved — it is treated as outside the boundary — but with ``grantable=False``
and no key: an unreadable argument is not an identity a human can answer "always" about. The
old path let it through :func:`_write_target`'s ``isinstance`` filter as "no target named" and
then asked GRANTABLY on the literal key :data:`MISSING_TARGET_DISPLAY`, so one "always here"
pre-approved every future write whose target the gate could not read."""

ASK_SEVERITY_ORDER: tuple[str, ...] = (
    OWNER_REVIEW,
    "shell-destructive",
    "protected-path",
    "no-boundary",
    "edit-outside",
    "edit-unreviewed",
    "tool-script-unconfirmed",
    "shell-unfamiliar",
    "interpreter-inline",
    "code-exec",
    "delegate",
    "tool-unfamiliar",
    "mcp",
    "network-host",
)
"""PRD §3.1's two ASK tables read top to bottom: the ungrantable tier first, then the grantable
one, each in the order the PRD lists it.

One call can raise several asks at once (``mkdir -p /tmp/x/y && touch /tmp/x/y/f`` raises two
first-exposure commands and two outside-the-boundary directories). They are asked TOGETHER, in
one request, and this order decides which one is the request's primary ``klass``/``key`` — the
most severe thing the call does is what the question is named after."""

GROUPED_REASON_BY_CLASS: dict[str, str] = {
    "shell-destructive": "destructive shell commands: {details}",
    "protected-path": "writes protected paths: {details}",
    "no-boundary": "no workspace boundary here, so every write asks: {details}",
    "edit-outside": "writes outside the workspace boundary: {details}",
    "tool-script-unconfirmed": "tool scripts changed since you last confirmed them: {details}",
    "shell-unfamiliar": "commands not seen in this workspace before: {details}",
    "interpreter-inline": "runs code inline through interpreters: {details}",
}
"""How several asks of the SAME class read on one line (PRD §3.5: the request renders as one
line). Used only when a call raises more than one ask of a class — a single ask keeps its own
sentence — so the human reads "commands not seen in this workspace before: mkdir, touch"
instead of the same sentence twice. Any class not listed falls back to ``<class>: <details>``."""

GROUPED_REASON_FALLBACK = "{klass}: {details}"
"""The shape for a class with no entry in :data:`GROUPED_REASON_BY_CLASS`; every class that can
plausibly repeat within one call has one, so this is the honest default rather than a stub."""

DISPLAY_ARG_MAX_CHARS = 80
"""PRD §3.5: the request renders as ONE line in a prompt_toolkit prompt, a Discord message and
a Zed dialog. 80 is the conventional terminal width, and the full arguments travel on
``PermissionRequest.tool_params`` for any channel that wants to expand them."""

_ELLIPSIS = "…"


# --------------------------------------------------------------------- boundary

def derive_boundary(
    cwd: Path, local_dir: Optional[Path], git_toplevel: Optional[Path], home: Path
) -> Optional[Path]:
    """The workspace boundary, derived from where you stand (PRD §3.1).

    Project root = the directory holding the nearest in-project ``.localharness/``
    (``local_dir.parent``), else the git toplevel, else the CWD; resolved to a realpath so a
    symlinked checkout and its real path are one boundary.

    Returns **None** when the root is ``$HOME`` or any ancestor of it (``/`` included). That is
    critic finding 1: a boundary that contains your whole home directory is not a boundary, and
    the honest answer is "there is none" — every write-shaped call then asks, ungrantably, and
    the ACP adapter tells the user to open a project folder.
    """
    root = local_dir.parent if local_dir is not None else (git_toplevel if git_toplevel is not None else cwd)
    root = Path(root).expanduser().resolve()
    home = Path(home).expanduser().resolve()
    if root == home or root in home.parents:
        return None
    return root


def narrow_boundary(
    boundary: Optional[Path], configured_root: Optional[str]
) -> tuple[Optional[Path], Optional[str]]:
    """Apply ``permissions.workspace_root`` as a NARROWING of the derived boundary (PRD §3.1).

    Returns ``(effective_boundary, warning)``. A configured root inside the derived boundary
    narrows it. A root outside it — or any root at all when there is no derived boundary — is
    ignored with a warning: config may only tighten, never move or invent the boundary
    (critic finding 6), and inventing one where ``$HOME`` collapsed would turn ungrantable
    no-boundary asks into silent allows.
    """
    if configured_root is None:
        return boundary, None
    configured = Path(configured_root).expanduser().resolve()
    if boundary is None:
        return None, (
            f"permissions.workspace_root={configured_root!r} ignored: there is no workspace "
            "boundary here (the project root is your home directory or above)"
        )
    if configured == boundary or boundary in configured.parents:
        return configured, None
    return boundary, (
        f"permissions.workspace_root={configured_root!r} ignored: it is outside the derived "
        f"workspace boundary {boundary}"
    )


# ---------------------------------------------------------------------- context

@dataclass(frozen=True)
class GateContext:
    """Everything the verdict needs about the session, gathered once by A4's gate (PRD §3.1).

    ``can_ask`` is carried for the channel renderers and for A4's fail-closed path (no asker →
    DENY); :func:`evaluate` itself never reads it, because "can this channel ask" is a property
    of the channel, not of the call.
    """

    boundary: Optional[Path]
    workspace: Path
    grants: GrantLookup
    refusals: Optional[RefusalLookup] = None
    """"Never here" answers (PRD §3.3), consulted ahead of ``grants``. None means none are
    recorded — a caller that cannot read them simply asks, it never silently allows."""

    mode: Mode = DEFAULT_MODE
    can_ask: bool = True
    has_review_surface: bool = False
    deny: Optional[DenyFn] = None
    script_pending: Optional[Callable[[Path], Optional[str]]] = None
    """Is a file under the machine's tools folder an unconfirmed tool script? None (tests, the
    bench's ask-rate report) means no tool-script rule; the session gate passes
    ``config.trust.tool_script_pending`` (None → the file runs as an ordinary command; a digest →
    an unconfirmed tool script, see :data:`~localharness.agent.gate_types.TOOL_SCRIPT_UNCONFIRMED`)."""
    config_dir: Optional[Path] = None
    """The session's machine config folder (`--config-dir` / LOCALHARNESS_DIR as start resolved it),
    whose tools folder and settings files the two rules guard. None: global_config_dir()."""
    state_dirs: tuple[Path, ...] = ()
    """Extra state folders whose ``agents/*/tasks`` and ``agents/*/sessions`` the deny class guards; the
    config folders the gate knows are always guarded."""
    tainted_by: Optional[str] = None
    """The saved page(s) the calling agent has read, as the ask line names them; None when it has read none."""
    written: Optional[Callable[..., Optional[str]]] = None
    """The digest of a file the calling agent wrote since it read saved pages, or None; ``any_case=True`` finds it in other letters."""
    run: Optional[Path] = None
    """This session's run folder, wherever it was made."""
    scratch: Optional[Path] = None
    """This session's scratch; None when it has none."""
    leaves_no_trace: bool = False
    """A private session: the agent may not write what a later session would load."""
    background: bool = False
    """No person at a terminal started this session: a protected path is refused, never parked."""
    disposable: bool = False
    """The owner declared the machine disposable for this process."""


# ------------------------------------------------------------------- internals

def _kind(tool_name: str, meta: ToolMeta) -> GateFamily | Literal["mcp", "tool-unfamiliar"]:
    """Which branch of PRD §3.1's tables this call belongs to.

    MCP first; then the builtin NAME tables (they bind the exact parameter each rule reads —
    bash_exec→command, web_fetch→url — and a test pins that each table's branch equals that
    builtin's declared gate_family, so no table can contradict a declaration); then the tool's own
    declared `gate_family`. An undeclared family is `tool-unfamiliar`: asked once per workspace in
    `guarded`. `ToolSchema.group` is NOT a gate input — it is the exposure taxonomy, the ACP kind
    and the `mcp/` marker only."""
    if meta.is_mcp:
        return "mcp"
    if tool_name in WRITE_TOOL_PATH_PARAMS:
        return "write"
    if tool_name in SHELL_COMMAND_PARAMS:
        return "shell"
    if tool_name in CODE_EXEC_TOOLS:
        return "code"
    if tool_name in DELEGATE_TOOLS:
        return "delegate"
    if tool_name in NETWORK_URL_PARAMS:
        return "network"
    if (meta.group or "").startswith(MCP_GROUP_PREFIX):
        return "mcp"
    return meta.gate_family or UNFAMILIAR_TOOL_KIND


def _write_target(tool_name: str, params: dict) -> Optional[str]:
    """The raw target string of a write-shaped tool call, or None when it names none."""
    param = WRITE_TOOL_PATH_PARAMS.get(tool_name)
    names = (param,) if param else WRITE_PATH_PARAM_CANDIDATES
    for name in names:
        value = params.get(name)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _bad_string_param(params: dict, names: tuple[str, ...]) -> Optional[str]:
    """The first of ``names`` that is PRESENT in ``params`` but is not a string.

    The distinction the guards below rest on: a parameter that is MISSING says the call names
    nothing, a parameter that is present and unreadable says the call names something the gate
    cannot see. The two used to share one ``isinstance`` test, and the unreadable case inherited
    the harmless answer (:data:`NON_STRING_SHELL_COMMAND_REASON`).

    An explicit ``None`` counts as MISSING, not as unreadable: JSON's null is how a model spells
    "no argument", and the tool it is handed to will reject it for the same reason the gate
    would have — there is nothing there to run.
    """
    for name in names:
        value = params.get(name)
        if name in params and value is not None and not isinstance(value, str):
            return name
    return None


def _typed_text(target: str, *, tool: bool) -> str:
    """A typed target spelled as the file it names, the one place a target is read: on Windows Git
    Bash's ``/c/...`` is drive C: (:func:`~localharness.tools.builtin.paths.git_bash_path`), and a
    shell word's leading ``~`` is Git Bash's home (:func:`~localharness.tools.builtin.paths.git_bash_home`);
    a file tool's (``tool``), and any ``~`` off Windows, is left to ``expanduser``, as the tool reads it.
    ``tool`` has no default here or in the helpers built on this, so every call site says which it reads."""
    text = git_bash_path(target)
    if not tool and (text == "~" or text.startswith("~/")) and (home := git_bash_home()) is not None:
        return home + text[1:]
    return text


def _placed(target: str, anchor: Optional[Path], *, tool: bool) -> Optional[Path]:
    """`target` read (:func:`_typed_text`, then ``expanduser``) and placed against `anchor`, nothing
    resolved; None when it cannot be placed. Raises what ``expanduser`` raises. A device prefix before a drive
    (``//?/C:/...``) is read off first (:func:`~localharness.tools.builtin.paths.without_device_prefix`)."""
    target = without_device_prefix(target)
    if any(ch in target for ch in UNRESOLVABLE_TARGET_CHARS):
        return None
    path = Path(_typed_text(target, tool=tool)).expanduser()
    if path.is_absolute():
        return path
    return None if anchor is None else Path(anchor) / path


def _resolve(target: str, anchor: Optional[Path], *, tool: bool) -> Optional[Path]:
    """Realpath a write target, or None when it cannot be resolved (PRD §3.2 step 8).

    ``anchor`` is the directory a RELATIVE target resolves against — the directory the call will
    actually run in (:func:`_shell_anchor` for shell, the workspace otherwise). ``None`` means
    even that is unknown, so a relative target cannot be placed and is treated as outside.

    ``expanduser`` runs BEFORE the absoluteness test, so a target the classifier already joined
    onto a ``cd`` (``~/.ssh/authorized_keys``) is recognised as absolute and never gets the anchor
    prepended. A target holding a variable, glob or substitution resolves to None — outside.
    ``tool`` says the target is a file tool's argument, not a shell word (:func:`_typed_text`).
    """
    try:
        path = _placed(target, anchor, tool=tool)
        return None if path is None else path.resolve()
    except (OSError, ValueError, RuntimeError):
        # RuntimeError: `~+`, `~-` and `~unknownuser` name a directory only the shell knows ("Could not determine
        # home directory"). Unresolvable, so outside, not a crash that the gate would turn into an unexplained
        # deny (IN-51 it4).
        return None


def _shell_anchor(tool_name: str, params: dict, ctx: GateContext) -> Optional[Path]:
    """Where this shell call's relative write targets land (:data:`SHELL_WORKING_DIR_PARAMS`).

    The tool's own working-directory argument wins; it is expanded and realpathed exactly as the
    tool does it (``tools/builtin/paths.resolve_user_path``), so ``~/.ssh`` anchors relative
    targets in ``~/.ssh`` — protected — and ``/tmp/x`` anchors them outside the boundary. With no
    argument (or the default ``"."``) the anchor is the workspace, which is where the tool
    anchors a relative ``working_dir`` when it is confined (``bash_tool.py:252``).

    Returns None when the working directory itself is unresolvable (a variable or a glob): its
    relative targets then resolve to None and are treated as outside, per PRD §3.2 step 8. A
    ``working_dir`` that is PRESENT but not a string is unresolvable for the same reason and
    gets the same answer — anchoring its relative targets at the workspace instead would have
    let a call the gate cannot place read as an in-workspace write.
    """
    name = SHELL_WORKING_DIR_PARAMS.get(tool_name, "")
    if _bad_string_param(params, (name,)) is not None:
        return None
    raw = params.get(name)
    if not isinstance(raw, str) or not raw.strip():
        return Path(ctx.workspace)
    return _resolve(raw, Path(ctx.workspace), tool=True)


def _within(base: Optional[Path], path: Path) -> bool:
    """Is ``path`` at or below ``base``? (Both already realpaths.)"""
    if base is None:
        return False
    return path == base or base in path.parents


def _folded_parts(path: Path) -> tuple[str, ...]:
    return Path(folded(str(path))).parts


def _respelled(low: tuple[str, ...], folder: Path, below: tuple[str, ...]) -> Optional[Path]:
    """The path of the folded parts ``low`` with the folder's part as ``folder`` spells it, or None when it is not below ``below``, the folder's folded parts."""
    return folder.joinpath(*low[len(below):]) if low[:len(below)] == below else None


def _second_judgement(ctx: GateContext, settings: GateSettings) -> tuple[Callable[[Path], Path], GateSettings]:
    """How the rules spell a path, and the settings with their names folded: a disk that ignores letter case opens one file for both."""
    own = (*ctx.state_dirs, ctx.workspace, ctx.boundary, ctx.scratch, *settings.protected_paths_system)
    folders = sorted({*_config_dirs(ctx), *(b for raw in settings.protected_paths_home for b in _home_protected_bases(raw)),
                      *(Path(os.path.realpath(os.path.expanduser(f))) for f in own if f is not None)},
                     key=lambda f: (-len(f.parts), str(f)))
    names = replace(settings, **{name: tuple(map(folded, getattr(settings, name)))
                                 for name in ("protected_paths_workspace", "protected_config_dir_entries")})
    guarded = [(folder, _folded_parts(folder)) for folder in folders]

    def respell(path: Path) -> Path:
        low = _folded_parts(path)
        return next((p for folder, below in guarded if (p := _respelled(low, folder, below)) is not None), Path(*low))

    return respell, names


def _readings(path: Optional[Path], respell: Callable[[Path], Path]) -> tuple[Optional[Path], ...]:
    """``path`` as spelled, then as the rules spell it when that is another text (on Windows the two are equal as paths)."""
    return (path,) if path is None or str(ruled := respell(path)) == str(path) else (path, ruled)


def _both_spellings(typed: object, ruled: object) -> str:
    return f"{one_line(str(typed))}, judged as {one_line(str(ruled))}"


def _config_dir_verdict(
    relative: tuple[str, ...], settings: GateSettings
) -> Optional[bool]:
    """Is a path inside a harness config directory protected? None when it is not inside one.

    ``relative`` is the path's parts BELOW the config directory. The first of them decides
    (:data:`~localharness.agent.gate_types.PROTECTED_CONFIG_DIR_ENTRIES`), so a directory entry
    covers its whole subtree — ``plugins/**`` is one word — and nothing deeper can re-open the
    question: a file called ``config.yaml`` sitting inside ``agents/`` is an agent's file, not
    the harness's config.

    Returning False rather than falling through to the workspace patterns is deliberate. Inside a
    config directory, this list is the whole answer: the alternative would let ``*.key`` or
    ``.env.*`` re-protect ``.localharness/tools/deploy.key``, which is exactly the kind of
    incidental re-protection the narrowing removed.

    The empty tuple — the config directory ITSELF — is not protected: creating or replacing the
    directory is what ``localharness init`` does.
    """
    if not relative:
        return False
    return relative[0] in settings.protected_config_dir_entries


def _system_root_matches(path: Path, raw: str) -> bool:
    """Is ``path`` at or below the system directory ``raw``? (:data:`PROTECTED_PATHS_SYSTEM_DEFAULT`.)

    Two spellings, because the set covers three operating systems:

    * A drive-letter entry (``C:/Windows``) is not an absolute path on a POSIX host — ``Path``
      would anchor it at the CWD — and Windows compares paths case-insensitively. So it is
      matched as a case-insensitive prefix of the resolved path's posix spelling, which is what
      a real Windows realpath renders as (``C:/Windows/System32``).
    * A POSIX entry is matched both as written AND as its own realpath, so macOS's
      ``/etc`` → ``/private/etc`` and Linux's merged-usr ``/lib`` → ``/usr/lib`` are one entry
      rather than a hole: the target is realpathed before it gets here, so an entry that is a
      symlink would otherwise never match anything.
    """
    if PureWindowsPath(raw).drive:
        base = PureWindowsPath(raw).as_posix().rstrip("/").lower()
        here = path.as_posix().lower()
        return here == base or here.startswith(base + "/")
    literal = Path(raw)
    candidates = {literal}
    try:
        candidates.add(literal.resolve())
    except (OSError, ValueError):
        pass
    return any(path == base or _within(base, path) for base in candidates)


def _protected_system(path: Path, settings: GateSettings) -> bool:
    """Does this resolved target land in one of the machine's own directories?

    The scratch carve-out wins over the roots: ``/var/tmp`` is inside ``/var`` and is where
    ordinary work happens (:data:`PROTECTED_PATHS_SYSTEM_EXEMPT_DEFAULT`).
    """
    for raw in settings.protected_paths_system_exempt:
        if _system_root_matches(path, raw):
            return False
    return any(_system_root_matches(path, raw) for raw in settings.protected_paths_system)


def _config_dirs(ctx: GateContext) -> list[Path]:
    """The machine config folders a session's rules guard, resolved: the one the session was
    started with (`--config-dir` / LOCALHARNESS_DIR, as start resolved it) and the default one,
    which still holds the trust store and the grants a `--config-dir` session reads."""
    out: list[Path] = []
    for folder in (ctx.config_dir, global_config_dir()):
        if folder is None:
            continue
        try:
            resolved = Path(folder).resolve()
        except (OSError, ValueError):
            continue
        if resolved not in out:
            out.append(resolved)
    return out


_XDG_HOME_TWINS: tuple[tuple[str, str], ...] = (
    ("~/.config/", "XDG_CONFIG_HOME"),
    ("~/.local/share/", "XDG_DATA_HOME"),
)
"""A protected home entry under one of these prefixes also lives under the XDG variable that relocates the
prefix: ``~/.config/systemd`` is ``$XDG_CONFIG_HOME/systemd`` once that variable is set, and the user
manager, the desktop autostart and ``environment.d`` all follow it (spec 20 §12; the harness's own
unit path does the same)."""


def _home_protected_bases(raw: str) -> list[Path]:
    """The resolved base paths one ``protected_paths_home`` entry guards, read at evaluation time: the
    ``~`` form under Python's home and, where the shell's differs (Windows with HOME set elsewhere), under
    that one too, plus the same entry below ``$XDG_CONFIG_HOME`` / ``$XDG_DATA_HOME`` when its prefix is
    ``~/.config/`` / ``~/.local/share/`` and the variable is set to an ABSOLUTE path (an empty or relative
    value is ignored, as the XDG specification says). The settings stay the one list: nothing here is a
    second table of directories, so a layer that tightens the list is followed under the variable too."""
    forms = [raw]
    if (shell := _typed_text(raw, tool=False)) not in (raw, os.path.expanduser(raw)):
        forms.append(shell)  # Windows, HOME set elsewhere: the entry under Git Bash's home is guarded too
    for prefix, variable in _XDG_HOME_TWINS:
        root = os.environ.get(variable, "")
        if raw.startswith(prefix) and root and os.path.isabs(root):
            forms.append(os.path.join(root, raw[len(prefix):]))
    bases: list[Path] = []
    for form in forms:
        try:
            bases.append(Path(form).expanduser().resolve())
        except (OSError, ValueError):
            continue
    return bases


# Sits in the workspace under no config dir, so the config-dir entry list cannot reach it.
AGENTS_SKILLS = (".agents", "skills")


def _protected_kind(entry: str) -> str:
    return PROTECTED_KINDS.get(entry, PROTECTED_KIND_FALLBACK)


def _protected(path: Path, ctx: GateContext, settings: GateSettings) -> Optional[str]:
    """The kind of protected path this resolved target lands on, or None. (PRD §3.1 ``protected-path``.)

    Four sets, in order:

    * the machine's own directories (``/etc``, ``/usr``, ``C:/Windows`` —
      :func:`_protected_system`), which is what makes ``auto`` safe to ship as the default:
      ``auto`` allows a write outside the project silently, and without this set "outside the
      project" would include ``/etc/hosts``;
    * absolute home paths (``~/.ssh``, the credential files, the shell rc files);
    * the few behaviour-deciding entries inside a harness config directory — the global one and
      any in-project ``.localharness/`` (:func:`_config_dir_verdict`), and ``.agents/skills``;
    * names matched at any depth inside the workspace (``.git``, ``.env*``, ``*.pem``), where a
      directory entry protects its subtree so ``.git/hooks/pre-commit`` is protected via ``.git``.

    The third set used to be "the whole config directory, minus five hand-listed runtime files".
    It is now the inverse — the protected entries are named and everything else is allowed —
    because a replay of the owner's 384-session corpus showed 14 of the 20 prompts ``auto``
    raised were the orchestrator writing ``~/.localharness/agents/*.yaml`` and
    ``~/.localharness/tools/*``: creating an agent and dropping a tool script, which is the
    harness being used (owner ruling 2026-09-11, "only hard blacklists… and even then very
    minimal").
    """
    if _protected_system(path, settings):
        return SYSTEM_FILE_KIND
    for raw in settings.protected_paths_home:
        for base in _home_protected_bases(raw):
            if path == base or _within(base, path):
                return _protected_kind(raw)
    for config_dir in _config_dirs(ctx):
        if _within(config_dir, path):
            parts = path.relative_to(config_dir).parts
            return _protected_kind(parts[0]) if _config_dir_verdict(parts, settings) else None
    # `auto` keeps only the in-project name whose CONTENTS decide what runs next (owner ruling
    # 2026-09-11): `.git` — hooks and config. Writing your own project's `.env` is ordinary work,
    # and the key material the other patterns guard lives under the home set, which applies in
    # every mode. `guarded` keeps the full set.
    patterns = (
        settings.auto_blacklist.protected_paths_workspace if ctx.mode == "auto"
        else settings.protected_paths_workspace
    )
    for container in (ctx.workspace, ctx.boundary):
        if container is None:
            continue
        container = Path(container).expanduser().resolve()
        if not _within(container, path):
            continue
        relative = path.relative_to(container).parts
        if relative[:2] == AGENTS_SKILLS:
            return _protected_kind(".agents/skills")
        if WORKSPACE_DIR_NAME in relative:
            # An in-project `.localharness/` is the same kind of thing as the global config dir
            # and answers by the same list, at whatever depth it appears.
            below = relative[relative.index(WORKSPACE_DIR_NAME) + 1:]
            return _protected_kind(below[0]) if _config_dir_verdict(below, settings) else None
        for index, part in enumerate(relative):
            if (pattern := next((p for p in patterns if fnmatch.fnmatch(part, p)), None)) is not None:
                return _protected_kind(".git/hooks" if pattern == ".git" and relative[index + 1:index + 2] == ("hooks",) else pattern)
    return None


def _below_config_folder(path: Path, ctx: GateContext) -> Optional[tuple[str, ...]]:
    """The parts of ``path`` BELOW a harness config folder (the global one, the session's
    ``--config-dir``, a project's ``.localharness/`` or its ``.agents/``), or None when it is not inside one. The
    empty tuple is the folder itself."""
    for config_dir in _config_dirs(ctx):
        if _within(config_dir, path):
            return path.relative_to(config_dir).parts
    for container in (ctx.workspace, ctx.boundary):
        if container is None:
            continue
        container = Path(container).expanduser().resolve()
        if not _within(container, path):
            continue
        relative = path.relative_to(container).parts
        if WORKSPACE_DIR_NAME in relative:
            return relative[relative.index(WORKSPACE_DIR_NAME) + 1:]
        if relative[:1] == AGENTS_SKILLS[:1]:
            return relative[1:]
    return None


def _protected_config_entry(path: Path, ctx: GateContext, settings: GateSettings) -> bool:
    """Is ``path`` one of the protected entries of a harness config folder (the global one or a
    project's ``.localharness/``), or the folder itself? Only that rule of :func:`_protected`, not
    the system, home or workspace-name sets. Asked about the target of a plain delete or move-away
    (see :func:`_removal_asks`): moving the folder away takes every entry with it (WR-08 it3),
    which a WRITE to the folder does not (``localharness init`` creates and replaces it, so
    :func:`_config_dir_verdict` leaves the folder itself alone)."""
    parts = _below_config_folder(path, ctx)
    if parts is None:
        return False
    return not parts or bool(_config_dir_verdict(parts, settings))


_GLOB_OR_VARIABLE_CHARS = (*UNRESOLVABLE_TARGET_CHARS, "[", "{")


def _may_name_a_protected_entry(component: str, settings: GateSettings) -> bool:
    """Could this path component, holding a glob or a variable, be a protected entry's name?
    A glob is matched against the names; a variable, a brace list or a substitution cannot be, so
    it is read as "could be"."""
    if any(char in component for char in ("$", "`", "{")):
        return True
    return any(
        fnmatch.fnmatchcase(name, component) for name in settings.protected_config_dir_entries
    )


def _removal_hit(
    raw: str, directory_lost: bool, anchor: Optional[Path], ctx: GateContext, settings: GateSettings,
    *, fold: Callable[[str], str] = str, spell: Callable[[Path], Path] = lambda path: path,
) -> Optional[str]:
    """The reason a plain delete or move-away of ``raw`` asks, or None (see :func:`_removal_asks`).

    A placed operand asks when it is, or is inside, a config folder's protected entry (or is the
    folder). An operand holding a glob or variable is placed as far as its literal prefix goes
    (WR-09 it3): it asks only when that prefix is, or is inside, a config folder AND the glob could
    match a protected entry; a plain ``./plugins/*.py`` in the workspace is not that. Only when the
    base is genuinely unknown (the directory is a ``cd`` the classifier could not follow, the first
    component is itself a variable, the working directory is unreadable) is the operand read by its
    literal names: a protected entry's name, or an entry name after a literal ``.localharness``.
    """
    text = raw.replace("\\", "/")
    comps = PurePosixPath(text).parts
    absolute = text.startswith(("/", "~"))
    tainted = [i for i, comp in enumerate(comps)
               if any(char in comp for char in _GLOB_OR_VARIABLE_CHARS)]
    protected_names = settings.protected_config_dir_entries
    if directory_lost and not absolute:
        return f"({raw}, unresolved)" if any(fold(c) in protected_names for c in comps) else None
    if not tainted:
        resolved = _resolve(raw, anchor, tool=False)
        if resolved is None:
            return f"({raw}, unresolved)" if any(fold(c) in protected_names for c in comps) else None
        return f"({resolved})" if _protected_config_entry(spell(resolved), ctx, settings) else None
    first = tainted[0]
    base = _resolve(str(PurePosixPath(*comps[:first])), anchor, tool=False) if first else None
    if base is None:
        # Genuinely unknown base: a literal `.localharness` followed by something that could be an entry.
        for index, comp in enumerate(comps):
            if fold(comp) == WORKSPACE_DIR_NAME and (
                index == len(comps) - 1 or _may_name_a_protected_entry(fold(comps[index + 1]), settings)
            ):
                return f"({raw}, unresolved)"
        return None
    parts = _below_config_folder(spell(base), ctx)
    if parts is None:
        return None
    if parts:
        return f"({raw})" if parts[0] in protected_names else None
    return f"({raw})" if _may_name_a_protected_entry(fold(comps[first]), settings) else None


def _removal_asks(
    segments, anchor: Optional[Path], ctx: GateContext, settings: GateSettings,
    respell: Callable[[Path], Path], names: GateSettings, siblings=(),
) -> list[_Ask]:
    """The ``protected-path`` ask for a plain ``rm`` / ``unlink`` / ``rmdir`` / ``mv``-away of a
    protected config-folder entry, or of the folder itself (Phase 11, CR-01 it2 and WR-08 it3;
    ruling taken on the owner's behalf by the GSD run).

    A write to ``project_records.yaml`` asks in every mode, and so does ``rm -f`` / ``rm -rf`` /
    ``shred`` of it (a protected target); the plain spellings did not, and a deleted record is a
    fresh root at the next start (the earlier ``off`` forgotten, a rewritten file adopted under
    the first-contact line). So the plain spellings agree with the forced ones. Only the entries of
    :data:`~localharness.agent.gate_types.PROTECTED_CONFIG_DIR_ENTRIES` and the folder are asked
    about here, not every protected path: a plain ``rm`` of a file elsewhere is unchanged.
    :func:`_removal_hit` says how a glob or variable operand is read.

    ``siblings`` are all the segments of the line, read-only ones included: an ``xargs rm`` takes
    its paths from a neighbour (``find <cfg> | xargs rm``), so every path a neighbour names is
    read as an operand of that removal.
    """
    asks: list[_Ask] = []

    def _add(raw: str, lost: bool, verb: str = "deletes") -> None:
        hit, respelled = _removal_hit(raw, lost, anchor, ctx, settings), False
        if hit is None and (hit := _removal_hit(raw, lost, anchor, ctx, names, fold=folded, spell=respell)) is not None:
            hit, respelled = f"({_both_spellings(hit[1:-1], folded(raw))})", True
        if hit is not None:
            resolved = None if lost else _resolve(raw, anchor, tool=False)
            kind = (resolved is not None and (_protected(respell(resolved), ctx, names) if respelled
                                              else _protected(resolved, ctx, settings))) or "the harness's config"
            asks.append(_ask_record(
                "protected-path", raw,
                f"deletes or moves a protected config entry {hit}", harness_entry=True, touched=(verb, kind),
            ))

    for segment in segments:
        verb = "moves" if "mv" in map(_basename, segment.argv[:3]) else "deletes"
        for raw in segment.removal_targets:
            _add(raw, segment.unresolvable_removal, verb)
    if any(segment.argv[:1] == ("xargs",) for segment in siblings):
        from localharness.agent.shell_classify import xargs_runs_a_removal

        if any(xargs_runs_a_removal(segment.argv) for segment in siblings):
            for segment in siblings:
                if xargs_runs_a_removal(segment.argv):
                    continue
                for token in segment.argv[1:]:
                    if token and not token.startswith("-"):
                        _add(token, False)
    return asks


def _move_asks(segments, anchor: Optional[Path], ctx: GateContext, command: str, held: bool) -> list[_Ask]:
    """The ungrantable ask for a move into the run folder: what is moved in is removed with the folder."""
    if ctx.run is None:
        return []
    cd_names_run = _CD_INTO_RUN_VARIABLE.search(command) is not None
    asks: list[_Ask] = []
    for segment in segments:
        moved = moved_into(segment.argv)
        if moved is None:
            continue
        destination = moved[1]
        if _RUN_VARIABLE.search(destination):
            into = True
        else:
            into = any((place := _resolve(raw, anchor, tool=False)) is not None and _within(ctx.run, place)
                       for raw in (destination, *segment.write_targets)) or (
                segment.unresolvable_write and cd_names_run)
        if not into:
            continue
        for source in segment.removal_targets:
            place = None if source == "{}" else (_run_spelled(source, ctx) if held else None) or (
                None if segment.unresolvable_removal else _resolve(source, anchor, tool=False))
            if place is None or not _within(ctx.run, place):
                asks.append(_ask_record(
                    "shell-destructive", source, MOVE_INTO_RUN_REASON.format(source=source),
                    grantable=False, allowed_in_auto=False,
                ))
    return asks


def _truncate(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) <= DISPLAY_ARG_MAX_CHARS:
        return flat
    return flat[: DISPLAY_ARG_MAX_CHARS - 1] + _ELLIPSIS


@dataclass(frozen=True)
class _Ask:
    """One thing a call would have to ask about, before the asks are merged into a request.

    A call raises a LIST of these — every unsatisfied class it touches — and :func:`_decide`
    turns the list into the single :class:`PermissionRequest` a human answers once (PRD §7:
    "'always' → the same command never asks again in that workspace"). ``detail`` is the short
    identity of this one ask (a shell signature, a directory) used when several asks of the
    same class are collapsed onto one line.
    """

    klass: str
    key: Optional[str]
    grantable: bool
    reason: str
    detail: str = ""
    allowed_in_auto: bool = True
    """Whether ``auto`` lets this one through (owner ruling 2026-09-11). See
    :func:`_ask_record` for the rule and :data:`~localharness.agent.gate_types.AUTO_ASK_CLASSES`
    for why the blacklist is these two classes."""
    auto_entry: Optional[str] = None
    """WHICH blacklist entry fired, when one did — reported by ``ask-rate --mode auto`` so the
    list can be curated from evidence (:func:`_auto_blacklisted`)."""
    harness_entry: bool = False
    """The target is an entry of a harness config folder."""
    touched: Optional[tuple[str, str]] = None
    """``(verb, kind)`` of the protected path a protected-path ask is about."""


def _ask_record(
    klass: str, key: Optional[str], reason: str, *, grantable: Optional[bool] = None,
    detail: Optional[str] = None, allowed_in_auto: Optional[bool] = None,
    auto_entry: Optional[str] = None, harness_entry: bool = False,
    touched: Optional[tuple[str, str]] = None,
) -> _Ask:
    """One ask, with ``grantable`` defaulting to the class's tier (``UNGRANTABLE_CLASSES``).

    It is overridden only where a normally-grantable class has nothing rememberable to key on —
    a shell segment whose command NAME is computed at runtime
    (:data:`DYNAMIC_COMMAND_NAME_PREFIXES`).

    ``allowed_in_auto`` defaults to the blacklist rule of owner ruling 2026-09-11 ("auto =
    thinnest interaction; asks only when genuinely dangerous"): ``auto`` asks when the class is
    in :data:`~localharness.agent.gate_types.AUTO_ASK_CLASSES`, and otherwise when the ask
    carries NO key — which is the set of calls the gate could not read at all (a ``command``
    that is not a string, a path argument that is not a string). Allowing those would be
    allowing a call BECAUSE it could not be classified, which inverts the rule.

    It is passed explicitly at two sites. The shell branch allows a destructive command that
    points entirely inside the project (:func:`_auto_blacklisted`); and it allows a command name
    computed at runtime (:data:`DYNAMIC_COMMAND_NAME_PREFIXES`), which is the one keyless ask
    where the gate DID read the call — the substitution's own segments were lifted and checked —
    and could only not name the outer verb.
    """
    return _Ask(
        klass=klass,
        key=key,
        grantable=(klass not in UNGRANTABLE_CLASSES) if grantable is None else grantable,
        reason=reason,
        detail=detail if detail is not None else (key or ""),
        allowed_in_auto=(
            (klass not in AUTO_ASK_CLASSES and key is not None)
            if allowed_in_auto is None else allowed_in_auto
        ),
        auto_entry=auto_entry,
        harness_entry=harness_entry,
        touched=touched,
    )


def _severe(ctx: GateContext, klass: str, detail: str) -> bool:
    """Does this ask outrank the mode: it runs a saved file, or the agent has read saved pages and the class can hurt?"""
    return klass == OWNER_REVIEW or detail == DOWNLOAD_EXEC_DETAIL or (ctx.tainted_by is not None and klass in TAINTED_ASK_CLASSES)


def _granted(ctx: GateContext, klass: str, key: str) -> bool:
    """Is there a stored "always here" for this ``(class, key)``? (PRD §3.3.)

    The one place the grant store is read, so :data:`MODES_WITHOUT_GRANTS` can hold for the
    whole verdict rather than in each branch that remembered to check.
    """
    if _severe(ctx, klass, ""):
        return False
    if ctx.mode in MODES_WITHOUT_GRANTS:
        return False
    return ctx.grants(ctx.workspace, klass, key) is not None


def _ordered_unique(asks: list[_Ask]) -> list[_Ask]:
    """Deduplicate on ``(klass, key)``, a harness entry's ask before another, and sort by :data:`ASK_SEVERITY_ORDER` (stable)."""
    seen: dict[tuple[str, Optional[str]], _Ask] = {}
    for ask in asks:
        if not (known := seen.get((ask.klass, ask.key))) or ask.harness_entry and not known.harness_entry:
            seen[ask.klass, ask.key] = ask
    order = {klass: i for i, klass in enumerate(ASK_SEVERITY_ORDER)}
    return sorted(seen.values(), key=lambda a: order.get(a.klass, len(order)))


def _grouped_reasons(asks: list[_Ask]) -> list[tuple[str, str]]:
    """``[(klass, one readable phrase)]`` — one entry per class, in the order given."""
    out: list[tuple[str, str]] = []
    for klass in dict.fromkeys(a.klass for a in asks):
        members = [a for a in asks if a.klass == klass]
        if len(members) == 1:
            out.append((klass, members[0].reason))
            continue
        details = ", ".join(dict.fromkeys(a.detail for a in members if a.detail))
        template = GROUPED_REASON_BY_CLASS.get(klass, GROUPED_REASON_FALLBACK)
        out.append((klass, template.format(klass=klass, details=details)))
    return out


def _decide(
    ctx: GateContext,
    tool_name: str,
    params: dict,
    asks: list[_Ask],
    *,
    salient: str,
) -> VerdictResult:
    """Merge every ask one call raised into ONE verdict, applying PRD §3.4's mode effects.

    This is the shape the milestone is for: a human answers a tool call once, not once per
    class it touches. The most severe ask (:data:`ASK_SEVERITY_ORDER`) names the request; every
    grantable ask's key travels on ``grant_keys`` so one "always here" remembers all of them;
    and ONE ungrantable ask makes the whole request ungrantable — the call asks every time and
    no grant is written, because a single "always" must never quietly remember a destructive or
    protected-path exposure that was bundled with a benign one.

    A stored "never here" (:data:`REFUSAL_DENY_REASON`) is checked over every collected ask
    first and denies the whole call without prompting: the human answered the call, so one
    refused key is enough, and no mode may override it — a refusal is a DENY, and DENY ignores
    modes (PRD §3.3, §3.4).

    ``unattended`` turns every remaining ASK into ALLOW (today's behavior named honestly — bench
    and scheduled jobs pin it, critic finding 7) except the severe ones (:func:`_severe`), which
    stay asks in every mode. ``trusted`` allows a request only when every ask in it is grantable
    and none is severe.

    ``auto`` — the default since v0.14.1 (owner ruling 2026-09-11: "auto = thinnest interaction;
    asks only when genuinely dangerous") — drops every ask the blacklist does not name and asks
    about what is left. When nothing is left the call ALLOWS; when something is, the request
    names only the dangerous part, so the question a person reads is "this deletes outside your
    project", never "this deletes outside your project, and also runs a command I have not seen
    before". A refusal is still checked over EVERY ask first, including the ones auto would have
    allowed: "never here" is a DENY and outranks every mode.
    """
    ordered = _ordered_unique(asks)
    for ask in ordered:
        refusal = _refused(ctx, ask.klass, ask.key)
        if refusal is not None:
            return VerdictResult(Verdict.DENY, f"{REFUSAL_DENY_REASON}: {refusal.key}")
    if ctx.background and (hit := next((a for a in ordered if a.klass == "protected-path"), None)) is not None:
        return VerdictResult(Verdict.DENY, (BACKGROUND_PROTECTED_REASON if hit.harness_entry else BACKGROUND_PROTECTED_OTHER_REASON).format(
            path=(hit.key or "").replace("\r", "\\r").replace("\n", "\\n")))
    if ctx.disposable and ctx.mode != "read-only" and all(a.klass != OWNER_REVIEW for a in ordered):
        # the declaration answers asks about the machine; the harness's own entries are not the machine's to give away
        if (own := next((a for a in ordered if a.harness_entry), None)) is not None:
            return VerdictResult(Verdict.DENY, DISPOSABLE_PROTECTED_REASON.format(
                path=(own.key or "").replace("\r", "\\r").replace("\n", "\\n")))
        return VerdictResult(Verdict.ALLOW, f"disposable machine: {ordered[0].klass} allowed without asking")
    ordered = [replace(a, allowed_in_auto=False) if _severe(ctx, a.klass, a.detail) else a for a in ordered]
    severe = [a for a in ordered if _severe(ctx, a.klass, a.detail)]
    if ctx.mode == "unattended":
        if not severe:
            return VerdictResult(
                Verdict.ALLOW, f"unattended mode: {ordered[0].klass} allowed without asking"
            )
        ordered = severe
    if ctx.mode == "auto":
        blacklisted = [ask for ask in ordered if not ask.allowed_in_auto]
        if not blacklisted:
            return VerdictResult(
                Verdict.ALLOW, f"auto mode: {ordered[0].klass} is not on the blacklist"
            )
        ordered = blacklisted
    primary = ordered[0]
    grantable = all(a.grantable for a in ordered)
    keys = tuple((a.klass, a.key) for a in ordered if a.grantable and a.key)
    scratch_only = grantable and ctx.scratch is not None and bool(keys) and all(
        key == str(ctx.scratch) for _, key in keys)
    if grantable and ctx.mode == "trusted" and not severe:
        return VerdictResult(Verdict.ALLOW, f"trusted mode: {primary.klass} allowed without asking")
    groups = _grouped_reasons(ordered)
    reason = "; ".join(text for _, text in groups)
    body = "; ".join(f"{klass} — {text}" for klass, text in groups)
    display = f"{tool_name}: {_truncate(salient)}  ({body})" if salient else f"{tool_name}  ({body})"
    trusts_pages = ctx.tainted_by is not None and any(a.klass in TAINTED_ASK_CLASSES for a in ordered)
    if trusts_pages:
        note = SAVED_PAGES_NOTE.format(source=ctx.tainted_by) + (SAVED_PAGES_ALWAYS if grantable else "")
        reason, display = reason + note, display + note
    return VerdictResult(
        verdict=Verdict.ASK,
        reason=reason,
        request=PermissionRequest(
            tool_name=tool_name,
            tool_params=params,
            klass=primary.klass,
            key=primary.key,
            grantable=grantable,
            reason=reason,
            display=display,
            grant_keys=keys,
            auto_entry=next((a.auto_entry for a in ordered if a.auto_entry), None),
            asks=tuple(groups),
            touched=next((a.touched for a in ordered if a.klass == "protected-path" and a.touched), None),
            trusts_pages=trusts_pages,
            options_legend=SCRATCH_OPTIONS_LEGEND if scratch_only or (grantable and ctx.leaves_no_trace) else None,
        ),
    )


def _refused(ctx: GateContext, klass: str, key: Optional[str]) -> Optional[Refusal]:
    """The stored "never here" covering this ask, if a human wrote one (PRD §3.3).

    Consulted at every point the grant store is (and BEFORE it, so a refusal beats a later
    "always" on the same key), and again over every collected ask in :func:`_decide` — one
    refused key denies the whole call, because the human answered the call, not the class.

    For a path-keyed class the walk goes upward from the key, so a refusal on ``/tmp/x`` covers
    ``/tmp/x/y/f``; for every other class the key matches exactly. Nothing here is a text
    pattern: a refusal on the signature ``cp`` cannot touch ``scp`` or ``cpio``.
    """
    if ctx.refusals is None or not key:
        return None
    if klass in PATH_KEYED_CLASSES:
        here = Path(key)
        for candidate in (here, *here.parents):
            refusal = ctx.refusals(ctx.workspace, klass, str(candidate))
            if refusal is not None:
                return refusal
        return None
    return ctx.refusals(ctx.workspace, klass, key)


def _granted_directory(ctx: GateContext, klass: str, directory: Path) -> bool:
    """Is this directory — or any directory above it — already granted? (PRD §3.1 edit-outside.)

    An ``edit-outside`` grant is keyed on the target's parent directory, and a human who
    answered "always here" for ``/tmp/x`` meant the place, not that one path segment.
    Verification A defect D4: the lookup checked only the immediate parent, so a project
    writing into fresh subdirectories under an already-approved root paid a first-exposure
    prompt forever — PRD §8's "growing vocabularies" risk arriving through paths.

    The walk goes from the parent UPWARD to the filesystem root and stops at the first hit, so
    it can only ever find a grant a human gave on a wider directory; it never invents one. It
    cannot widen a grant into a protected path either: :func:`_target_asks` classifies a
    protected target before it ever reaches here (PRD §3.1's fixed order), so a grant on ``~``
    does not cover ``~/.ssh``.

    ``klass`` is always a PATH-KEYED class (:data:`PATH_KEYED_CLASSES`; ``edit-outside`` is the
    only one that consults grants) and is passed through to the lookup, so the walk can only
    ever find grants a human gave about directories. Without it, a shell-signature grant whose
    key happened to read as a path — ``/usr/local/bin/deploy``, or simply ``/tmp`` — pre-approved
    every write under that directory.
    """
    for candidate in (directory, *directory.parents):
        if _granted(ctx, klass, str(candidate)):
            return True
    return False


def _target_asks(
    ctx: GateContext,
    settings: GateSettings,
    targets: tuple[tuple[str, Optional[Path]], ...],
    verb: str,
) -> list[_Ask]:
    """The write-shaped checks of PRD §3.1, run over EVERY target of one call.

    Each target is classified once, in class order — protected-path, then no-boundary (both
    ungrantable), then edit-outside — and every unsatisfied target contributes its own ask, so
    a command that writes two new places outside the boundary asks about both at once instead
    of once per turn. A target already covered by a grant contributes nothing.
    """
    asks: list[_Ask] = []
    for raw, resolved in targets:
        if resolved is not None and (kind := _protected(resolved, ctx, settings)):
            asks.append(_ask_record(
                "protected-path", str(resolved), f"writes a protected path ({resolved})",
                harness_entry=_protected_config_entry(resolved, ctx, settings), touched=(verb, kind),
            ))
            continue
        if ctx.boundary is None:
            asks.append(_ask_record(
                "no-boundary", str(resolved or raw),
                "no workspace boundary here (the project root is your home directory or above)",
            ))
            continue
        if resolved is not None and _within(ctx.boundary, resolved):
            continue
        if resolved is not None and ctx.scratch is not None and (
                _within(ctx.scratch, resolved) or (ctx.run is not None and _within(Path(ctx.run) / TMP_DIR, resolved))):
            key = str(ctx.scratch)
            if not (_granted(ctx, "edit-outside", key) and _refused(ctx, "edit-outside", key) is None):
                asks.append(_ask_record("edit-outside", key, SCRATCH_ASK_REASON.format(path=resolved)))
            continue
        if resolved is not None:
            key, where = str(resolved.parent), str(resolved)
            granted = _granted_directory(ctx, "edit-outside", resolved.parent)
        else:
            key, where = raw, f"{raw} (unresolvable)"
            granted = _granted(ctx, "edit-outside", key)
        if granted and _refused(ctx, "edit-outside", key) is None:
            continue
        asks.append(_ask_record(
            "edit-outside", key, f"writes outside the workspace boundary ({where})",
        ))
    return asks


def _respelled_asks(
    ctx: GateContext, settings: GateSettings, respell: Callable[[Path], Path], names: GateSettings,
    targets: tuple[tuple[str, Optional[Path]], ...], verb: str,
) -> list[_Ask]:
    """The asks for the targets that only their second reading finds protected, or finds to be a harness entry."""
    asks: list[_Ask] = []
    for raw, path in targets:
        ruled = None if path is None else respell(path)
        if ruled is None or not _protected(ruled, ctx, names) or (_protected(path, ctx, settings) and (
                _protected_config_entry(path, ctx, settings) or not _protected_config_entry(ruled, ctx, names))):
            continue
        shown = str(path) if str(ruled) == str(path) else _both_spellings(path, ruled)
        asks += [replace(ask, reason=f"writes a protected path ({shown})", detail=shown)
                 for ask in _target_asks(ctx, names, ((raw, ruled),), verb)]
    return asks


def _run_variables_held(command: str, segments: Iterable[ShellSegment]) -> bool:
    """Do ``$LOCALHARNESS_SCRATCH`` and ``$TMPDIR`` still hold what the bash tool set: every mention only reads them, unquoted, and no builtin that sets a variable by a computed name runs?"""
    unquoted = re.sub(r"'[^']*'", "", command)
    return ("((" not in command and len(_RUN_NAME.findall(command)) == len(_RUN_READ.findall(unquoted))
            and not any(posixpath.basename(s.argv[0]) in _RUN_REBINDERS for s in segments if s.argv)
            and all(len(_RUN_NAME.findall(w)) == len(_RUN_READ.findall(w)) for s in segments for w in s.argv))


def _run_spelled(target: str, ctx: GateContext) -> Optional[Path]:
    """Where a target spelled from ``$LOCALHARNESS_SCRATCH`` or ``$TMPDIR`` lands, as the bash tool sets them."""
    match = _RUN_SPELLING.match(target)
    if match is None or ctx.scratch is None or ctx.run is None:
        return None
    base = ctx.scratch if SCRATCH_VAR in (match[1], match[2]) else Path(ctx.run) / TMP_DIR
    spelled = _resolve(str(base) + target[match.end():], None, tool=False)
    return spelled if spelled is not None and _within(_resolve(str(base), None, tool=False), spelled) else None


def _private_parts(path: Path, ctx: GateContext) -> Optional[tuple[str, ...]]:
    for folder in ctx.state_dirs:
        try:
            resolved = Path(folder).resolve()
        except (OSError, ValueError, RuntimeError):
            continue
        if _within(resolved, path):
            return path.relative_to(resolved).parts
    return _below_config_folder(path, ctx)


def _private_reason(path: Path, ctx: GateContext, removal: bool) -> Optional[str]:
    """Why ``path`` is harness state: the stored artifacts, an agent's tasks or sessions folder, or for a removal its folder (a dotted ``a.yaml`` file is a definition, a dotted folder is not)."""
    parts = _private_parts(path, ctx)
    if parts is None:
        return None
    low = tuple(part.casefold() for part in parts)
    if low[:1] == ("artifacts",):
        return ARTIFACTS_WRITE_REASON
    if len(low) >= 3 and low[0] == "agents" and low[2] in ("tasks", "sessions"):
        return PRIVATE_STATE_REASON
    if removal and len(low) == 2 and low[0] == "agents" and ("." not in low[1] or path.is_dir()):
        return PRIVATE_STATE_REASON
    return None


def _in_run_folder(path: Path, ctx: GateContext) -> bool:
    """Is ``path`` in any project's ``.localharness/run`` or a config folder's ``run``, and not inside this session's scratch?"""
    if ctx.scratch is not None and _within(ctx.scratch, path):
        return False
    shown = str(path).casefold()
    parts = [part.casefold() for part in path.parts]
    return (WORKSPACE_DIR_NAME.casefold(), RUN_DIR_NAME) in zip(parts, parts[1:]) or any(
        shown == base or shown.startswith(base + os.sep)
        for base in (str(folder / RUN_DIR_NAME).casefold() for folder in _config_dirs(ctx))
    )


def _run_denial(ctx: GateContext) -> VerdictResult:
    mine = f"this session's scratch is {ctx.scratch}" if ctx.scratch else "this session has no scratch"
    return VerdictResult(Verdict.DENY, f"belongs to another session's run folder or to run/ itself; {mine}")


def _run_text_deny(words: Iterable[str], ctx: GateContext) -> Optional[VerdictResult]:
    """DENY a word that spells the run folder through a variable (``$HOME/.localharness/run/x``, ``$TMPDIR/../x``), which resolution cannot place."""
    if any("$" in word and (".localharness/run" in word.casefold() or (
            _RUN_SPELLING.match(word) and ".." in word.split("/"))) for word in words):
        return _run_denial(ctx)
    return None


def own_cli_read_only(tail: tuple[str, ...]) -> bool:
    return any(len(form) == len(tail) and all(
        (not t.startswith("-") and t != "") if f == "<name>" else t == f for f, t in zip(form, tail)
    ) for form in OWN_CLI_READ_ONLY_FORMS)


_PYTHON_HEAD = re.compile(r"(python|pypy)[\w.-]*")
_PRIVILEGE_VALUE_FLAGS = frozenset("-u -g -C -D -h -p -R -T -U -r -t --user --group --chdir --host --prompt --role --type".split())
_OWN_CLI_REDIRECT_VARS = ("LOCALHARNESS_DIR", "LOCALHARNESS_HOME", "PYTHON*")


def _own_module(name: str) -> bool:
    return name == "localharness" or name.startswith("localharness.")


def _first_module(args: list[str]) -> Optional[tuple[str, list[str]]]:
    """The module a ``-m`` names in a python command line and the words after it; ``-W``, ``-X`` and ``-Q`` take the rest of their cluster (or the next word) as a value, ``-c`` names none."""
    skip = False
    for index, token in enumerate(args):
        if skip or token[:1] != "-" or token[1:2] in ("", "-"):
            skip = False
            continue
        for at, char in enumerate(token[1:], 1):
            if char in "WXQ":
                skip = not token[at + 1:]
                break
            if char == "c":
                return None
            if char == "m":
                words = [token[at + 1:], *args[index + 1:]] if token[at + 1:] else args[index + 1:]
                return (words[0], words[1:]) if words else None
    return None


def _after_privilege_options(args: list[str]) -> list[str]:
    """What ``sudo`` / ``doas`` run: the words after its options and ``NAME=value`` assignments."""
    index = 0
    while index < len(args) and (args[index][:1] == "-" or re.fullmatch(r"[A-Za-z_]\w*=.*", args[index])):
        index += 2 if args[index] in _PRIVILEGE_VALUE_FLAGS else 1
    return args[index:]


def _launches_own_cli(argv: Iterable[str], settings: GateSettings) -> bool:
    argv, _, _ = _peel(list(argv), settings)
    if _basename(argv[0]) in ("sudo", "doas"):
        return bool(rest := _after_privilege_options(argv[1:])) and _launches_own_cli(rest, settings)
    if _basename(argv[0]) == "localharness":
        return True
    if (composed := _composing_runner(argv, settings)) is not None:
        return _launches_own_cli(composed[1], settings)
    if argv[:3] == ["uv", "tool", "run"]:
        return _launches_own_cli(["uvx", *argv[3:]], settings)
    if (_PYTHON_HEAD.fullmatch(argv[0]) or argv[:2] == ["coverage", "run"]) and (found := _first_module(argv[1:])):
        module, rest = found
        if module == "runpy":
            return bool(rest) and _own_module(rest[0])
        return _own_module(module) or _launches_own_cli([module, *rest], settings)
    return False


def _own_cli_denies(segments: Iterable[ShellSegment], command: str, settings: GateSettings) -> Optional[VerdictResult]:
    """DENY a call that runs the harness's own CLI, but for the read-only forms against the usual config directory."""
    if not any(segment.argv and _launches_own_cli(segment.argv, settings) for segment in segments):
        return None
    watched = replace(settings, exec_redirect_env_vars=(*settings.exec_redirect_env_vars, *_OWN_CLI_REDIRECT_VARS))
    for segment in classify_shell(command, watched).segments:
        if segment.argv and _launches_own_cli(segment.argv, settings) and not (
            segment.argv[0] == "localharness" and not segment.env_redirect and own_cli_read_only(segment.argv[1:])
        ):
            return VerdictResult(Verdict.DENY, OWN_CLI_DENY_REASON)
    return None


def candidate_basenames(candidates: Iterable[Path]) -> set[str]:
    """The basenames of the instructions candidates, and of what a candidate that is a link resolves to."""
    names: set[str] = set()
    for candidate in candidates:
        names.add(candidate.name)
        if candidate.is_symlink():
            try:
                names.add(candidate.resolve().name)
            except (OSError, RuntimeError):
                pass
    return names


def instructions_name(word: str, root: Path, candidates: Iterable[Path] = ()) -> Optional[str]:
    """The case-folded basename of ``word`` when it is an instructions file's, else None."""
    paths = tuple(Path(c) for c in candidates) or tuple(Path(root) / n for n in CANDIDATE_NAMES)
    base = posixpath.basename(word).casefold()
    return base if base in {n.casefold() for n in candidate_basenames(paths)} else None


def _shown_name(folded: str) -> str:
    return next((n for n in CANDIDATE_NAMES if posixpath.basename(n).casefold() == folded), folded)


def _hidden_dir(path: Path, root: Path) -> bool:
    try:
        shown = path.relative_to(root.resolve()).parts if _within(root.resolve(), path) else path.parts
    except (OSError, RuntimeError, ValueError):
        shown = path.parts
    return any(part.casefold() in _NO_TRACE_DIRS for part in shown)


def _same_file(path: Path, candidate: Path) -> bool:
    try:
        a, b = path.stat(), candidate.stat()
    except OSError:
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _no_trace_reason(word: str, place: Optional[Path], ctx: GateContext, removal: bool = False,
                     named: bool = False) -> Optional[str]:
    """Why a private session may not write ``word``, a target placed at ``place`` or, when ``named``, a word a command names: a later session would load it."""
    if place is not None and ctx.scratch is not None and _within(ctx.scratch, place):
        return None
    root = Path(ctx.boundary or ctx.workspace)
    text = (word.partition("=")[2] if word.startswith("-") else word) if named else str(place)
    name = instructions_name(text, root)
    if name is None and place is not None and not (removal or named):
        name = next((posixpath.basename(n).casefold() for n in CANDIDATE_NAMES if _same_file(place, root / n)), None)
    if name is not None:
        return (NO_TRACE_COMMAND_REASON if named else NO_TRACE_FILE_REASON).format(name=_shown_name(name))
    hidden = (any(part.casefold() in _NO_TRACE_DIRS for part in PurePosixPath(text).parts) if named
              else place is not None and _hidden_dir(place, root))
    if hidden or (place is not None and any(_within(folder, place) for folder in _config_dirs(ctx))):
        return NO_TRACE_PATH_REASON.format(path=repr(one_line(word)))
    return None


def _private_deny(
    targets: Iterable[tuple[str, bool]], anchor: Optional[Path], ctx: GateContext, respell: Callable[[Path], Path], *, tool: bool
) -> Optional[VerdictResult]:
    """DENY for the first ``(target, is_removal)`` that lands in harness state or another session's run folder, in every mode and ahead of every ask."""
    for raw, removal in targets:
        for named in _named_file(raw, anchor, tool=tool):
            if not removal and under_downloads(named):
                return VerdictResult(Verdict.DENY, DOWNLOADS_MCP_WRITE_REASON if under_downloads(named, ("mcp",)) else DOWNLOADS_WRITE_REASON)
            for path in _readings(named, respell):
                reason = _private_reason(path, ctx, removal)
                if reason is not None:
                    return VerdictResult(Verdict.DENY, reason)
                if _in_run_folder(path, ctx):
                    return _run_denial(ctx)
                if ctx.leaves_no_trace and (reason := _no_trace_reason(raw, path, ctx, removal)) is not None:
                    return VerdictResult(Verdict.DENY, reason)
    return None


def _link_sources(segment: ShellSegment, anchor: Optional[Path]) -> Iterable[str]:
    """What a later write to the copy reaches: the sources of an ``ln``, a ``cp`` that links or preserves, and an ``rsync --link-dest`` with its folder."""
    if not segment.argv:
        return
    program, rest = posixpath.basename(segment.argv[0]).casefold(), segment.argv[1:]
    ops = copy_operands(rest)
    if program == "cp" and any(
            (t.startswith("--") and len(t) > 3 and any(f.startswith(t) for f in ("--link", "--archive", "--symbolic-link")))
            or (t[:1] == "-" and t[1:2] != "-" and any(c in t for c in "las")) for t in rest):
        yield from ops.sources
    elif program == "rsync" and any(t.startswith("--link-dest") for t in rest):
        yield from (*ops.sources, *(t.partition("=")[2] for t in rest if t.startswith("--link-dest=")))
    elif program == "ln":
        symbolic = any(t == "--symbolic" or (t[:1] == "-" and t[1:2] != "-" and "s" in t) for t in rest)
        if not symbolic or segment.unresolvable_write or not segment.write_targets:
            yield from ops.sources
            return
        for index, source in enumerate(ops.sources):
            if source.startswith(("/", "~")):
                yield source
                continue
            link = segment.write_targets[index if ops.into and index < len(segment.write_targets) else 0]
            if ops.destination is None:
                folder = ""
            elif ops.into or not ((place := _resolve(link, anchor, tool=False)) is not None and place.is_dir()):
                folder = posixpath.dirname(link)
            else:
                folder = link
            yield posixpath.join(folder, source)


def _shell_words(segments: Iterable[ShellSegment], anchor: Optional[Path]) -> Iterable[tuple[str, str]]:
    """Every word the segments write or link from ("write"), remove ("removal"), only read ("source": a program or a copy's source) or name ("named"), placed or not."""
    for segment in segments:
        yield from ((word, "write") for word in (
            *segment.write_targets, *segment.destructive_targets, *_link_sources(segment, anchor)))
        yield from ((word, "removal") for word in segment.removal_targets)
        if segment.argv and not segment.read_only:
            rest = segment.argv[1:]
            copies = posixpath.basename(segment.argv[0]).casefold() in ("cp", "install", "rsync")
            sources = set(copy_operands(rest).sources) if copies else set()
            yield segment.argv[0], "source"
            yield from ((word, "source" if word in sources else "named") for word in rest)


def _evaluate_write(
    tool_name: str, params: dict, ctx: GateContext, settings: GateSettings
) -> VerdictResult:
    """``write`` / ``edit`` and any tool declaring the ``write`` gate family (PRD §3.1).

    Read-only mode is handled up front in :func:`evaluate`, not here."""
    param = WRITE_TOOL_PATH_PARAMS.get(tool_name)
    bad = _bad_string_param(params, (param,) if param else WRITE_PATH_PARAM_CANDIDATES)
    if bad is not None:
        return _decide(ctx, tool_name, params, [_ask_record(
            "edit-outside", None, NON_STRING_PATH_REASON.format(param=bad),
            grantable=False, detail=bad,
        )], salient="")
    raw = _write_target(tool_name, params)
    respell, names = _second_judgement(ctx, settings)
    if raw:
        if (refused := unsupported_reason(raw)) is not None:  # what the file tools refuse as typed, the gate refuses
            return VerdictResult(Verdict.DENY, refused)
        denied = _private_deny(((raw, False),), Path(ctx.workspace), ctx, respell, tool=True) or _run_text_deny((raw,), ctx)
        if denied is not None:
            return denied
    target = ((raw, _resolve(raw, ctx.workspace, tool=True)),) if raw else ((MISSING_TARGET_DISPLAY, None),)
    salient = raw or ""
    asks = _target_asks(ctx, settings, target, "edits")
    if not asks and not ctx.has_review_surface:
        key = str(Path(ctx.workspace).expanduser().resolve())
        if not _granted(ctx, "edit-unreviewed", key) or _refused(ctx, "edit-unreviewed", key):
            asks.append(_ask_record(
                "edit-unreviewed", key, "this channel shows no diff to review the edit in",
            ))
    asks += _respelled_asks(ctx, settings, respell, names, target, "edits")
    if not asks:
        return VerdictResult(Verdict.ALLOW, "in-workspace edit")
    return _decide(ctx, tool_name, params, asks, salient=salient)


def _auto_blacklisted(
    segment, anchor: Optional[Path], ctx: GateContext, settings: GateSettings,
    respell: Callable[[Path], Path], names: GateSettings,
) -> Optional[str]:
    """Which :class:`~localharness.agent.gate_types.AutoBlacklist` entry this segment hits, if any.

    The whole of ``auto``'s shell rule, in one function (owner ruling 2026-09-11: "only hard
    blacklists for git and rm and shit like that, and even then very minimal"). Returns the
    entry's own name — a signature, or the target-scoped verb, or ``pipe-to-shell`` — so the
    ask-rate report can say WHICH blacklist entry fired over a corpus and the list can get
    shorter with evidence rather than longer with fear. ``None`` means the segment runs silently,
    destructive or not: the fuller set ``guarded`` uses is much longer, and every entry outside
    this one stopped the owner mid-task in the v0.14.0 dogfood.

    A target-scoped verb (``rm``, ``chmod``, ``find -delete``, the Windows deletes) fires only
    when the command points somewhere it should not. Three ways that happens, all of them "I
    cannot say this is safe": the classifier could not place a target (a variable, a glob, a
    ``cd`` it could not follow, or no target at all); a target is outside the boundary; a target
    is protected. ``rm -rf build`` inside your own checkout is what a build script does, and it
    runs.

    When there is no boundary (the session started in ``$HOME``) the effective boundary is the
    directory the command actually runs in. ``auto`` does not raise the ``no-boundary`` ask at
    all, so without this the mode would have no answer for ``rm -rf`` in a home session; "inside
    the directory you are standing in" is the honest fallback, and everything above ``$HOME``
    still lands outside it.
    """
    blacklist = settings.auto_blacklist
    if blacklist.pipe_to_shell and segment.pipe_to_shell:
        return AUTO_PIPE_TO_SHELL_ENTRY
    signature = segment.signature
    for runner in COMPOSING_RUNNERS:  # `uv run rm -rf x` is judged as the `rm -rf` it runs (CR-04 it5)
        if signature.startswith(f"{runner} ") and len(signature) > len(runner) + 1:
            signature = signature[len(runner) + 1 :]
    if signature == UNPARSED_SHELL_SIGNATURE:
        return signature  # quoting that does not balance: no mode runs text it could not split
    if signature in blacklist.irreversible_signatures:
        return signature
    verb = signature.split(" ", 1)[0]
    if verb in blacklist.irreversible_signatures:
        return verb
    family = verb.partition(DOTTED_VARIANT_SEPARATOR)[0]
    if family and family != verb and family in blacklist.irreversible_signatures:
        return verb  # `mkfs.ext4` is the `mkfs` entry; see the constant's docstring
    if verb not in blacklist.target_scoped_verbs:
        return None
    if segment.unresolvable_destructive:
        return signature
    boundary = ctx.boundary if ctx.boundary is not None else anchor
    if boundary is None:
        return signature
    for raw in segment.destructive_targets:
        resolved = _resolve(raw, anchor, tool=False)
        if resolved is None or _protected(resolved, ctx, settings) or _protected(respell(resolved), ctx, names):
            return signature
        if not _within(Path(boundary), resolved):
            return signature
    return None


def _pending_scripts(segment: ShellSegment, anchor: Optional[Path],
                     ctx: GateContext) -> list[tuple[Path, str, int, Optional[Path]]]:
    """The machine tools-folder scripts this segment names (any argv word, the program included)
    whose current content was never confirmed, each with that content's short digest and the
    word's position in argv; one found only in other letters has position -1 and, last, the path as
    typed. A word holding a variable, glob or substitution cannot be resolved and is not recognised,
    and a relative word resolves against the call's anchor, not a `cd` earlier in the same command
    (both named in SECURITY.md). A file that does not exist yet — written by the same command that
    runs it — is not recognised either."""
    if ctx.script_pending is None or not segment.argv:
        return []
    tools = (ctx.config_dir or global_config_dir()) / "tools"
    try:
        root = tools.resolve()
    except (OSError, ValueError, RuntimeError):
        return []
    entry_root = Path(os.path.abspath(tools))
    roots = [(folder, _folded_parts(folder)) for folder in (root, entry_root)]
    found: list[tuple[Path, str, int, Optional[Path]]] = []
    words = (segment.program or segment.argv[0], *segment.argv[1:])
    for position, word in enumerate(words):
        path = _resolve(word, anchor, tool=False)
        if path is None:
            continue
        # Judged where it resolves, else by its own entry: a symlink in the tools folder to a file
        # elsewhere is still a tool script (resolving first let it run as an ordinary command).
        entry = _entry(word, anchor, tool=False)
        named = path if _within(root, path) else entry
        typed = None
        try:
            is_script = named is not None and (named is path or _within(entry_root, named)) \
                and path.is_file()
            if not is_script:
                typed, named = next(((file, again) for file, (folder, below) in zip((path, entry), roots)
                                     if file is not None and (again := _respelled(_folded_parts(file), folder, below)) is not None
                                     and again.is_file()), (None, None))
        except OSError:
            continue
        digest = ctx.script_pending(named) if named is not None else None
        if digest is not None:
            found.append((named, digest, position if typed is None else -1, typed))
    return found


def _entry(target: str, anchor: Optional[Path], *, tool: bool) -> Optional[Path]:
    """`target` as written — `~` expanded, placed against `anchor`, normalised — with NO symlink
    followed: the directory entry a command names. None when it cannot be placed."""
    try:
        path = _placed(target, anchor, tool=tool)
        return None if path is None else Path(os.path.abspath(path))
    except (OSError, ValueError):
        return None


def _run_paths(segment, anchor: Optional[Path], settings: GateSettings) -> list[Path]:
    """The realpaths a segment executes, sources or interprets: its program, and an interpreter's or `source`'s first argument."""
    if not segment.argv:
        return []
    words = [segment.program or segment.argv[0]]
    if Path(segment.argv[0]).name in settings.interpreter_commands or segment.argv[0] in ("source", "."):
        words += segment.argv[1:2]
    return [path for word in words if (path := _resolve(word, anchor, tool=False)) is not None]


def _evaluate_shell(
    tool_name: str, params: dict, ctx: GateContext, settings: GateSettings
) -> VerdictResult:
    """``bash_exec`` (PRD §3.1 shell rows, classified by PRD §3.2).

    The classifier is imported lazily so this module stays importable — and every non-shell
    verdict testable — independently of it.
    """
    name = SHELL_COMMAND_PARAMS.get(tool_name, "command")
    command = params.get(name)
    if _bad_string_param(params, (name,)) is not None:
        return _decide(ctx, tool_name, params, [_ask_record(
            "shell-unfamiliar", None, NON_STRING_SHELL_COMMAND_REASON,
            grantable=False, detail=type(command).__name__,
        )], salient="")
    if not isinstance(command, str) or not command.strip():
        return VerdictResult(Verdict.ALLOW, "no shell command to classify")

    from localharness.agent.shell_classify import classify_shell

    classified = classify_shell(command, settings)
    non_read_only = tuple(s for s in classified.segments if not s.read_only)

    anchor = _shell_anchor(tool_name, params, ctx)
    respell, names = _second_judgement(ctx, settings)
    words = tuple(_shell_words(classified.segments, anchor))
    denied = _private_deny(((w, kind == "removal") for w, kind in words if kind in ("write", "removal")), anchor, ctx,
                           respell, tool=False) or _run_text_deny((w for w, _ in words), ctx
                           ) or _own_cli_denies(classified.segments, command, settings)
    if denied is None and ctx.leaves_no_trace:
        reason = next((r for w, kind in words if kind != "source"
                       for place in _readings(_resolve(w, anchor, tool=False), respell)
                       if (r := _no_trace_reason(w, place, ctx, named=True))), None)
        denied = reason and VerdictResult(Verdict.DENY, reason)
    if denied is not None:
        return denied

    asks: list[_Ask] = []
    device = next((word for segment in classified.segments
                   for word in (*segment.argv, *segment.write_targets, *segment.read_targets) if is_device_path(word)), None)
    if device is not None:
        asks.append(_ask_record("shell-unfamiliar", None, DEVICE_PATH_SHELL_REASON, grantable=False, detail=device))
    destructive = {s.signature for s in classified.segments if s.destructive}
    for signature in sorted(destructive):
        entries = [
            _auto_blacklisted(segment, anchor, ctx, settings, respell, names)
            for segment in classified.segments
            if segment.destructive and segment.signature == signature
        ]
        hit = next((entry for entry in entries if entry is not None), None)
        unparsed = signature == UNPARSED_SHELL_SIGNATURE
        asks.append(_ask_record(
            "shell-destructive", signature,
            "shell text whose quoting does not balance" if unparsed
            else f"destructive shell command ({signature})",
            allowed_in_auto=hit is None, auto_entry=hit, grantable=False if unparsed else None,
        ))

    # A segment whose directory the classifier could not read (`cd $HOME && echo x > .bashrc`) writes
    # a target it names only relative to somewhere unknown: it is judged unresolvable, outside the
    # boundary (PRD §3.2 step 8, WR-53), not as the workspace-relative name it is spelled as.
    held = ctx.scratch is not None and _run_variables_held(command, classified.segments)
    targets = tuple(
        (target, (_run_spelled(target, ctx) if held else None)
         or (None if segment.unresolvable_write else _resolve(target, anchor, tool=False)))
        for segment in classified.segments
        for target in segment.write_targets
    )
    asks += _target_asks(ctx, settings, targets, "runs a command that changes")
    asks += _respelled_asks(ctx, settings, respell, names, targets, "runs a command that changes")

    asks += _removal_asks(non_read_only, anchor, ctx, settings, respell, names, classified.segments)
    asks += _move_asks(non_read_only, anchor, ctx, command, held)

    for segment in classified.segments:
        for path in _run_paths(segment, anchor, settings):
            if under_downloads(path):
                asks.append(_ask_record("shell-destructive", str(path),
                                        f"{DOWNLOAD_EXEC_DETAIL} ({path})", detail=DOWNLOAD_EXEC_DETAIL))

    for segment in non_read_only:
        runs_it = False
        for path in _run_paths(segment, anchor, settings) if ctx.tainted_by and ctx.written else ():
            exact = ctx.written(path)
            if (digest := exact or ctx.written(path, any_case=True)) is not None:
                key = f"{path}@{digest}"
                if not _granted(ctx, TOOL_SCRIPT_UNCONFIRMED, key):
                    asks.append(_ask_record(TOOL_SCRIPT_UNCONFIRMED, key,
                                            WRITTEN_FILE_REASON.format(path=path)))
                runs_it = runs_it or exact is not None
        for path, digest, position, typed in _pending_scripts(segment, anchor, ctx):
            key = f"{path}@{digest}"
            if not _granted(ctx, TOOL_SCRIPT_UNCONFIRMED, key) or _refused(
                    ctx, TOOL_SCRIPT_UNCONFIRMED, key) is not None:
                asks.append(_ask_record(TOOL_SCRIPT_UNCONFIRMED, key,
                                        UNCONFIRMED_TOOL_SCRIPT_REASON.format(
                                            path=path if typed is None else _both_spellings(typed, path))))
            runs_it = runs_it or position == 0 or (
                position == 1 and Path(segment.argv[0]).name in settings.interpreter_commands)
        if runs_it:
            # The script IS what runs — the program (argv[0]) or an interpreter's first argument
            # (argv[1]) — so its own ask, or an "always" given to that exact content, stands for
            # the segment, and no grant on the interpreter covers it. A script path anywhere else
            # never suppresses that command's own signature ask (orchestrator ruling R23).
            continue
        if segment.signature in destructive:
            continue  # already asked about, under the stricter class
        if segment.signature.startswith(DYNAMIC_COMMAND_NAME_PREFIXES):
            asks.append(_ask_record(
                "shell-unfamiliar", None, DYNAMIC_COMMAND_NAME_REASON,
                grantable=False, detail=segment.signature,
                allowed_in_auto=True,
            ))
            continue
        klass, reason = (
            ("interpreter-inline", f"runs code inline through an interpreter ({segment.signature})")
            if segment.inline_interpreter
            else ("shell-unfamiliar",
                  f"shell command not seen in this workspace before ({segment.signature})")
        )
        key = (content_key("\0".join(segment.argv))
               if segment.inline_interpreter and ctx.tainted_by else segment.signature)
        granted = _granted(ctx, klass, key)
        if granted and _refused(ctx, klass, key) is None:
            continue
        asks.append(_ask_record(klass, key, reason, detail=segment.signature))
    if not asks:
        return VerdictResult(Verdict.ALLOW, "read-only shell")
    return _decide(ctx, tool_name, params, asks, salient=command)


def _evaluate_named(
    tool_name: str, params: dict, ctx: GateContext, *, klass: str, reason: str
) -> VerdictResult:
    """The classes keyed by tool NAME: ``code-exec``, ``delegate`` and ``tool-unfamiliar``.

    PRD §3.1 names the first two. ``tool-unfamiliar`` is the same shape for a tool in no known
    family — a plugin's, or one whose schema could not be read — so an unknown tool is answered
    once per workspace and then remembered, instead of running unasked.

    Read-only mode is handled up front in :func:`evaluate`, not here. The severity gate covers
    every code tool but ``cruncher_exec``, which refuses untrusted bodies and is off by default.
    """
    if tool_name == "cruncher_exec":
        ctx = replace(ctx, tainted_by=None)
    key = (content_key(json.dumps(params, sort_keys=True, default=str))
           if klass == "code-exec" and ctx.tainted_by else tool_name)
    if klass != OWNER_REVIEW and _granted(ctx, klass, key) and not _refused(ctx, klass, key):
        return VerdictResult(Verdict.ALLOW, f"granted in this workspace: {tool_name}")
    return _decide(
        ctx, tool_name, params, [_ask_record(klass, key, reason, detail=tool_name)],
        salient=_first_string(params),
    )


def _evaluate_network(
    tool_name: str, params: dict, ctx: GateContext, settings: GateSettings
) -> VerdictResult:
    """Network reads: ALLOW unless ``permissions.ask.network_hosts`` is on (PRD §3.1 choice 1).

    70 % of real tool calls are web fetches (PRD §5), so per-host prompts are off by default;
    with the knob on, the grant key is the host.
    """
    if not settings.ask_network_hosts:
        return VerdictResult(Verdict.ALLOW, "network read")
    name = NETWORK_URL_PARAMS.get(tool_name, "url")
    url = params.get(name)
    if _bad_string_param(params, (name,)) is not None:
        # Same split as the shell and write branches: a url the gate cannot read is not a call
        # that names no host, it is a call whose host it cannot see. With the per-host knob on,
        # collapsing the two let an unreadable url skip the ask the knob exists to raise.
        return _decide(ctx, tool_name, params, [_ask_record(
            "network-host", None, NON_STRING_URL_REASON.format(param=name),
            grantable=False, detail=type(url).__name__,
        )], salient="")
    if not isinstance(url, str) or not url.strip():
        return VerdictResult(Verdict.ALLOW, "network call names no host")
    host = urlparse(url).hostname
    if not host:
        return VerdictResult(Verdict.ALLOW, "network call names no host")
    if _granted(ctx, "network-host", host) and not _refused(ctx, "network-host", host):
        return VerdictResult(Verdict.ALLOW, f"granted in this workspace: {host}")
    return _decide(
        ctx, tool_name, params,
        [_ask_record("network-host", host, f"first fetch from {host} in this workspace")],
        salient=url,
    )


def _evaluate_mcp(
    tool_name: str, params: dict, meta: ToolMeta, ctx: GateContext, settings: GateSettings
) -> VerdictResult:
    """Any MCP tool: ask once per ``(server, tool)`` unless the server is trusted (PRD §3.1).

    A repo that registers an MCP server has added things that ASK, not things that run
    (PRD §3.3, critic finding 6).
    """
    server = meta.mcp_server or ""
    bare = tool_name.split("__", 1)[1] if server and tool_name.startswith(f"{server}__") else tool_name
    key = f"mcp/{server}/{bare}"
    if server and server in settings.mcp_trusted_servers:
        return VerdictResult(Verdict.ALLOW, f"trusted MCP server: {server}")
    if _granted(ctx, "mcp", key) and not _refused(ctx, "mcp", key):
        return VerdictResult(Verdict.ALLOW, f"granted in this workspace: {key}")
    return _decide(
        ctx, tool_name, params,
        [_ask_record("mcp", key, f"first use of {key} in this workspace")],
        salient=_first_string(params),
    )


def _read_only_denies(
    kind: str, tool_name: str, params: dict, meta: ToolMeta, settings: GateSettings
) -> bool:
    """Does ``read-only`` mode refuse this call? (PRD §3.4, one place.)

    A SHELL call is judged on its segments and nothing else: ``bash_exec``'s schema is marked
    ``destructive`` as a whole (``bash_tool.py:240``), and most shell calls are reads, so the
    flag would refuse ``ls`` — PRD §3.4 refuses the *non-read-only* shell. Any other call is
    refused when

    * its branch is one of :data:`READ_ONLY_DENIED_KINDS` — write, code, delegate — which covers
      both the builtins by name and any tool declaring those families; or
    * the tool's own schema says ``destructive``. That flag is the only thing a tool can tell the
      gate about whether it MUTATES, and read-only is where it has to count: ``remember`` mutates the memory
      store, so it carries the flag and is refused here.

    This used to be re-checked by hand inside each branch, and the branches disagreed: the
    network branch never checked, so a plugin ``web`` tool with ``destructive=True`` ran; the
    read-tier tail checked only the flag, so ``remember`` (group ``memory``,
    ``destructive=False`` at the time) wrote memory in read-only mode. One check, consulted
    before the branches, is what makes the mode a property of the MODE.

    The shell branch classifies the command again after this returns False. That is one extra
    parse, only in read-only mode, only for a command that turned out to be all reads.
    """
    if kind == "shell":
        name = SHELL_COMMAND_PARAMS.get(tool_name, "command")
        command = params.get(name)
        if _bad_string_param(params, (name,)) is not None:
            return True  # unreadable command: it cannot be SHOWN to be a read, so read-only refuses
        if not isinstance(command, str) or not command.strip():
            return False

        from localharness.agent.shell_classify import classify_shell

        classified = classify_shell(command, settings)
        return bool(any(not s.read_only for s in classified.segments) or classified.write_targets)
    return meta.destructive or kind in READ_ONLY_DENIED_KINDS


def _first_string(params: dict) -> str:
    """The first string argument, for the one-line display (PRD §3.5)."""
    for value in params.values():
        if isinstance(value, str) and value.strip():
            return value
    return ""


# --------------------------------------------------------- the harness's own settings files

def _named_file(raw: str, anchor: Optional[Path], *, tool: bool) -> tuple[Path, ...]:
    """Where a target lands: its realpath (a symlink TO a settings file is caught) and the
    directory entry it names (a settings file kept elsewhere through a symlink is caught too, and
    `mv` or `ln -sf` replace the entry itself). Empty when it cannot be resolved."""
    try:
        path = _placed(raw, anchor, tool=tool)
        real = None if path is None else path.resolve()
    except (OSError, ValueError, RuntimeError):
        return ()
    if path is None or real is None:
        return ()
    try:
        return real, path.parent.resolve() / path.name
    except (OSError, ValueError, RuntimeError):
        return (real,)


_COPY_INTO_PROGRAMS: frozenset[str] = frozenset({"cp", "mv", "install", "ln"})
"""Programs that put a source INTO a destination folder under the source's own name (`cp x DIR/`,
`ln -s x DIR/`). Into a harness config folder that is a settings write only when a source is
named like one of the settings files (`cp /tmp/config.yaml ~/.localharness/`); `cp cert.pem
~/.localharness/` is an ordinary write and stays with the verdict."""

_UNPACK_PROGRAMS: frozenset[str] = frozenset({"tar", "bsdtar", "gtar", "unzip", "7z", "7za", "7zr"})
"""Programs that unpack an archive into a folder (`tar -x -C DIR`, `unzip -d DIR`, `7z x -oDIR`):
what lands there is not on the command line, so into a harness config folder it is refused."""

_SERVER_NAMED = {"curl": ("-J", "--remote-header-name"),
                 "wget": ("--content-disposition", "--trust-server-names")}
"""Download options that let the SERVER choose the saved file's name (curl -OJ, wget
--content-disposition): into a harness config folder the name is not known in advance."""


def _expand_home(raw: str) -> str:
    """A leading `$HOME` or `${HOME}` as the shell `bash_exec` starts would expand it — that shell
    inherits this process's environment, and on Windows it is Git Bash, whose home is HOME when it is set
    (:func:`~localharness.tools.builtin.paths.git_bash_home`). Every other variable stays unexpanded, so unresolvable."""
    for var in ("${HOME}", "$HOME"):
        if raw == var or raw.startswith(var + "/"):
            return (git_bash_home() or os.path.expanduser("~")) + raw[len(var):]
    return raw


def _tar_extracts(args: tuple[str, ...]) -> bool:
    """Does this tar command unpack? (`-C DIR` names the SOURCE when it creates an archive.)"""
    if any(a in ("--extract", "--get") for a in args):
        return True
    old_style = bool(args) and not args[0].startswith("-") and args[0].isalpha() and "x" in args[0]
    return old_style or any(a.startswith("-") and not a.startswith("--") and a[1:].isalpha()
                            and "x" in a[1:] for a in args)


def _into_folder_writes(segment) -> list[tuple[str, Optional[tuple[str, ...]]]]:
    """(folder, names written into it, or None when they are not known in advance) for each
    copy, move, link, unpack or server-named download in `segment`. The folder is the classifier's
    write target (so a `cd` earlier in the command is followed); the names come off the command
    line. A `-t DIR` copy needs nothing here: the classifier already reads it as DIR/<name>."""
    program = Path(segment.argv[0]).name.casefold() if segment.argv else ""
    args = tuple(segment.argv[1:])
    if program in _COPY_INTO_PROGRAMS:
        ops = copy_operands(args)
        if ops.into or ops.destination is None:
            return []
        names = tuple(_name_of(source) for source in ops.sources)
        unknown = ops.contents or any(name in (".", "..", "") for name in names)
        return [(target, None if unknown else names) for target in segment.write_targets]
    if program == "rsync":
        sources = [a for a in args if not a.startswith("-")][:-1]
        names = tuple(_name_of(source) for source in sources)
        unknown = any(source.endswith("/") or name in (".", "..", "")  # trailing /: the CONTENTS
                      for source, name in zip(sources, names))
        return [(target, None if unknown else names) for target in segment.write_targets]
    if program in _UNPACK_PROGRAMS:
        if program.endswith("tar") and not _tar_extracts(args):
            return []
        folders = list(segment.write_targets)
        if program.startswith("7z") and args and args[0] in ("x", "e"):
            folders += [a[2:] for a in args if a.startswith("-o") and len(a) > 2] or ["."]
        return [(folder, None) for folder in folders if folder]
    if program in _SERVER_NAMED and any(
            a in _SERVER_NAMED[program] or (program == "curl" and a.startswith("-") and
                                            not a.startswith("--") and "J" in a)
            for a in args):
        return [(posixpath.dirname(target) or ".", None) for target in segment.write_targets]
    return []


def _name_of(source: str) -> str:
    """The name a copy keeps when it lands in a folder (`/tmp/config.yaml` → `config.yaml`)."""
    return posixpath.basename(source.rstrip("/")) if source.rstrip("/") else source


def harness_config_target(tool_name: str, params: dict, ctx: GateContext, settings: GateSettings) -> Optional[Path]:
    """The machine's or a project's config.yaml / overrides.yaml this call would write or delete, or None. Reads the builtin write/edit tools' path and every write and destructive target of a
    `bash_exec` command the classifier can read — the operands of a plain `rm`, `truncate` or
    `chmod` too, which the classifier reads but does not flag destructive — realpathed (a symlink
    to one of the files is caught) and as the entry it names; a shell path starting with `$HOME`
    or `${HOME}` is expanded first. A copy, move or link INTO the config folder itself
    (`cp x ~/.localharness/`) is a settings write only when a source is named like a settings file
    (the hit is that file); an unpack (`tar -x -C`, `unzip -d`, `7z -o`), or a download whose name
    the server chooses, into the folder is refused as such (the hit is the folder itself: its
    contents are not known in advance). A command that runs code inline through an
    interpreter is not read, nor is a path holding any other variable. Never raises.

    The machine's folders are the session's (`ctx.config_dir`, as start resolved `--config-dir` /
    LOCALHARNESS_DIR) and the default one (`_config_dirs`); any folder named `.localharness` is a
    project's.

    `PermissionGate.check` runs this AHEAD of :func:`evaluate` and denies on a hit (orchestrator
    ruling R13), so :func:`evaluate`'s own answer for these files stays the protected-path ask."""
    try:
        if not isinstance(params, dict):
            return None
        folders: list[tuple[str, Optional[tuple[str, ...]]]] = []
        removed: list[str] = []
        tool = tool_name in WRITE_TOOL_PATH_PARAMS  # a file tool's `~` is Python's, a shell word's the shell's
        if tool:
            raw = params.get(WRITE_TOOL_PATH_PARAMS[tool_name])
            targets = [raw] if isinstance(raw, str) and raw.strip() else []
            anchor: Optional[Path] = Path(ctx.workspace)
        elif tool_name in SHELL_COMMAND_PARAMS:
            command = params.get(SHELL_COMMAND_PARAMS[tool_name])
            if not isinstance(command, str) or not command.strip():
                return None
            from localharness.agent.shell_classify import classify_shell, destructive_targets, removal_operands

            targets = []
            for segment in classify_shell(command, settings).segments:
                targets += [*segment.write_targets, *segment.destructive_targets]
                if not segment.read_only:  # a plain `rm` deletes, though it is not flagged
                    deleted = destructive_targets(segment.signature, segment.argv, settings) or []
                    targets += [*deleted, *(segment.removal_targets if deleted else ())]  # as typed, and joined onto a `cd` before it
                removed += removal_operands(segment.signature, segment.argv)
                folders += _into_folder_writes(segment)
            targets = [_expand_home(t) for t in targets]
            removed = [_expand_home(t) for t in removed]
            folders = [(_expand_home(t), names) for t, names in folders]
            anchor = _shell_anchor(tool_name, params, ctx)
        else:
            return None
        config_dirs = {str(folder).casefold() for folder in _config_dirs(ctx)}
        sign_ins = tuple(f"{folder}{os.sep}{name}" for folder in config_dirs for name in HARNESS_CONFIG_FOLDERS)
        hit = next((p for raw in [*removed, *targets, *(r for r, _ in folders)]
                    if (p := _sign_in_hit(raw, anchor, sign_ins, tool=tool)) is not None), None)
        if hit is not None:
            return hit
        for raw in targets:
            for path in _named_file(raw, anchor, tool=tool):
                if path.name.casefold() in HARNESS_CONFIG_FILES and (
                        str(path.parent).casefold() in config_dirs
                        or path.parent.name.casefold() == WORKSPACE_DIR_NAME):
                    return path
        for raw, names in folders:
            for path in _named_file(raw, anchor, tool=tool):
                if str(path).casefold() in config_dirs or path.name.casefold() == WORKSPACE_DIR_NAME:
                    if names is None:
                        return path  # an unpack or a server-named download: not known in advance
                    named = next((n for n in names if n.casefold() in HARNESS_CONFIG_FILES), None)
                    if named is not None:
                        return path / named
    except Exception:  # noqa: BLE001 — what this cannot read stays the verdict's to judge
        return None
    return None


def _at_or_below(path: Path, folders: tuple[str, ...]) -> bool:
    text = str(path).casefold()
    return any(text == folder or text.startswith(folder + os.sep) for folder in folders)


def _cwd_hit(anchor: Optional[Path], sign_ins: tuple[str, ...]) -> Optional[Path]:
    """The working directory when a bare wildcard run there could reach a sign-in folder: inside one, or the config folder holding it."""
    here = os.path.realpath(anchor).casefold() if anchor is not None else ""
    return anchor if here and (_at_or_below(Path(here), sign_ins) or here in map(os.path.dirname, sign_ins)) else None


def _sign_in_hit(raw: str, anchor: Optional[Path], sign_ins: tuple[str, ...], *, tool: bool) -> Optional[Path]:
    """The path a target names at or below a sign-in folder, a wildcard or a variable cut to its literal part."""
    raw = without_device_prefix(raw)  # before the cut: the `?` of `//?/C:/...` is not a wildcard
    cut = re.search(r"[*?\[{$]", raw)
    if cut is None:
        return next((p for p in _named_file(raw, anchor, tool=tool) if _at_or_below(p, sign_ins)), None)
    if not (literal := raw[:cut.start()]):
        return None if raw[0] == "$" else _cwd_hit(anchor, sign_ins)
    head, tail = os.path.split(literal)  # the folder is read as every target is; the partial name after it is kept
    if (place := _placed(head or ".", anchor, tool=tool)) is None:
        return None
    text = os.path.join(os.path.realpath(place), tail)
    if _at_or_below(Path(text.casefold()), sign_ins):
        return Path(text)
    return next((Path(folder) for folder in sign_ins if folder.startswith(text.casefold())), None)


def in_sign_in_folder(path: Path, ctx: GateContext) -> bool:
    """Whether `path` is at or below a sign-in folder of the machine's config folders."""
    return _at_or_below(path, tuple(f"{str(d).casefold()}{os.sep}{n}" for d in _config_dirs(ctx) for n in HARNESS_CONFIG_FOLDERS))


def _shell_paths(
    command: str, params: dict, ctx: GateContext, settings: GateSettings
) -> tuple[list[Path], list[Path]]:
    """(paths a shell command's words name, paths its static redirects and targets write)."""
    from localharness.agent.shell_classify import classify_shell

    anchor = _shell_anchor("bash_exec", params, ctx)
    folder = "/".join(DOWNLOADS)
    read: list[Path] = []
    written: list[Path] = []
    for segment in classify_shell(command, settings).segments:
        for word in (*segment.argv, *segment.read_targets):
            path = _resolve(word, anchor, tool=False)
            if path is not None and (tuple(map(folded, path.parts[-2:])) != DOWNLOADS or under_downloads(path.parent)):
                read.append(path)
            elif path is None and folder in folded(word):
                read.append(Path(word))
            elif path is None and anchor is not None and under_downloads(anchor):
                read.append(anchor)
        if not segment.unresolvable_write:
            written += [p for t in segment.write_targets if (p := _resolve(t, anchor, tool=False)) is not None]
    return read, written


def call_paths(
    tool_name: str, params: dict, metadata: Optional[dict], ctx: GateContext, settings: GateSettings
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """The files a finished call read and the files it wrote, best effort; never raises."""
    try:
        read = [Path(p) for p in (metadata or {}).get("paths", ())]
        written: list[Path] = []
        if tool_name in WRITE_TOOL_PATH_PARAMS and (raw := _write_target(tool_name, params)):
            written += [p for p in (_resolve(raw, Path(ctx.workspace), tool=True),) if p is not None]
        elif tool_name in SHELL_COMMAND_PARAMS and isinstance(command := params.get("command"), str):
            shell_read, shell_written = _shell_paths(command, params, ctx, settings)
            read, written = read + shell_read, written + shell_written
        elif tool_name == "python_exec" and "/".join(DOWNLOADS) in folded(str(params.get("code", ""))):
            read.append(Path(*DOWNLOADS))
        return tuple(read), tuple(written)
    except Exception:  # noqa: BLE001 — what this cannot read marks nothing
        return (), ()


# ------------------------------------------------------------------- the verdict

def evaluate(
    tool_name: str,
    tool_params: dict,
    tool_meta: ToolMeta,
    ctx: GateContext,
    settings: GateSettings,
) -> VerdictResult:
    """The whole verdict for one tool call (PRD §3.1), pure, and asked ONCE.

    Order, fixed: **DENY → ungrantable ASK → refusals → grant lookup → grantable ASK → ALLOW**,
    where a refusal is a human's "never here" recorded as a negative grant (PRD §3.3) and denies
    the call outright without prompting. With the
    mode effects of PRD §3.4 applied when the asks are merged (:func:`_decide`). Deny is never
    overridden by a grant or a mode. The ungrantable checks (shell-destructive, protected-path,
    no-boundary) run before any grant is consulted — critic finding 12.

    The tiers decide precedence, not how many questions a human answers: every unsatisfied ask
    a call raises is COLLECTED and returned as one :class:`PermissionRequest` carrying all of
    their keys (``grant_keys``), so ``mkdir -p /tmp/x/y && touch /tmp/x/y/f`` prompts once and
    one "always here" remembers the lot. Asking per class was the shipped behaviour and it cost
    a whole turn per class (verification A, defect D1); PRD §7's acceptance line and §3.6's
    median-zero SLO are properties of the CALL, not of the class.

    ``unattended`` mode turns every ASK into ALLOW, including the ungrantable ones: that is
    today's shipped behavior named honestly, and it is what bench and scheduled jobs pin
    (PRD §3.4, critic findings 7 and 8). PRD §3.1's table says "DENY in unattended" for the
    ungrantable tier; §3.4 and the bench requirement say ALLOW, and §3.4 is the one implemented
    here — bench scenarios use ``rm`` and ``chmod`` and must not start failing.
    """
    params = tool_params if isinstance(tool_params, dict) else {}
    if ctx.deny is not None:
        denied = ctx.deny(tool_name, params)
        if denied.denied:
            return VerdictResult(Verdict.DENY, denied.reason or "matches a deny pattern")

    kind = _kind(tool_name, tool_meta)
    if ctx.mode == "read-only" and _read_only_denies(kind, tool_name, params, tool_meta, settings):
        return VerdictResult(Verdict.DENY, READ_ONLY_DENY_REASON)
    if kind == "mcp":
        return _evaluate_mcp(tool_name, params, tool_meta, ctx, settings)
    if kind == "write":
        return _evaluate_write(tool_name, params, ctx, settings)
    if kind == "shell":
        return _evaluate_shell(tool_name, params, ctx, settings)
    if kind == "code":
        return _evaluate_named(
            tool_name, params, ctx,
            klass="code-exec", reason=f"runs code in this session ({tool_name})",
        )
    if kind == "delegate":
        return _evaluate_named(
            tool_name, params, ctx,
            klass="delegate", reason=f"dispatches a subagent ({tool_name})",
        )
    if kind == "network":
        return _evaluate_network(tool_name, params, ctx, settings)
    if kind == "review":
        return _evaluate_named(
            tool_name, params, ctx, klass=OWNER_REVIEW, reason=f"needs the owner's approval ({tool_name})",
        )
    if kind == UNFAMILIAR_TOOL_KIND:
        return _evaluate_named(
            tool_name, params, ctx, klass=UNFAMILIAR_TOOL_KIND, reason=UNFAMILIAR_TOOL_REASON,
        )
    return VerdictResult(Verdict.ALLOW, "read-tier tool")
