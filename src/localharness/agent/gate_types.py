"""Shared vocabulary for the permission gate.

Implements the data half of PRD §3 (``.planning/2026-09-11-zed-acp-and-permission-spine-prd.md``).
Pure data: no I/O and no imports from the loop, the tool registry, or channels, so the shell
classifier (``agent/shell_classify``), the verdict (``agent/verdict``), the grant store
(``config/grants``), the effectful gate (``agent/gate``) and every channel renderer share one
vocabulary without import cycles. The one import from ``tools`` is ``GateFamily``, which lives
beside ``ToolSchema`` in ``tools/base.py`` — a module that never imports the agent package.

Every default rule set below is a named value with its source. None of them is a bare
constant: the sets are the enumerated policy the PRD ratified, and each is overridable from
``permissions.ask`` in config (A3 maps ``AskConfig`` onto ``GateSettings``).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Literal

from localharness.tools.base import GateFamily

# --------------------------------------------------------------------------- modes

Mode = Literal["auto", "guarded", "trusted", "read-only", "unattended"]

MODE_STRICTNESS: dict[str, int] = {
    "unattended": 0, "auto": 1, "trusted": 2, "guarded": 3, "read-only": 4,
}
"""Strictness order used by the loader's narrow-only union (PRD §3.3, §3.4).

A project layer may only raise strictness; ``unattended`` is never a default and is never
settable from a channel command. ``auto`` sits one rung above ``unattended`` because it is the
first mode that still asks about anything at all, and below ``trusted`` because ``trusted``
asks about every destructive command while ``auto`` asks only about the ones that point outside
the project (owner ruling 2026-09-11).
"""

DEFAULT_MODE: Mode = "auto"
"""The default for every channel that can ask.

Owner ruling 2026-09-11, after using the shipped ``guarded`` default for a day: "way too
intrusive, it stopped me multiple times… the default should be an auto mode that almost never
triggers unless genuinely risky / dangerous… essentially the thinnest interaction off of no
interaction". ``guarded`` — which asks once per new shell signature, once per write outside the
project, once per interpreter, and on EVERY write when the session starts in ``$HOME`` — is
still there, one ``/mode guarded`` away, for anyone who wants it. It is no longer what a person
meets on first run.
"""

OWNER_REVIEW = "owner-review"
OWNER_REVIEW_WAIT_S = 1800
"""Ask class of a call whose tool declares gate family ``review``: the owner's own answer on a channel that has one, never remembered, never parked, and how long its card waits when ``permissions.ask.timeout_s`` is unset."""


def review_wait_s(ask_timeout_s: float | None) -> int:
    """How long an ``owner-review`` card waits: the ask's own timeout when it is positive, else the default."""
    return math.ceil(ask_timeout_s) if isinstance(ask_timeout_s, (int, float)) and ask_timeout_s > 0 else OWNER_REVIEW_WAIT_S


AUTO_ASK_CLASSES: frozenset[str] = frozenset({"protected-path", "shell-destructive", OWNER_REVIEW})
"""The only two ask classes ``auto`` still raises (owner ruling 2026-09-11: "auto = thinnest
interaction; asks only when genuinely dangerous").

Everything else a call can raise — a first-exposure shell signature, a write outside the
project, an inline interpreter, a subagent dispatch, an MCP tool, a fetch from a new host, a
session with no boundary at all — is allowed silently: none of it is irreversible, and asking
about all of it is the prompt fatigue that trains a person to answer "yes" without reading.
What is left is the pair that cannot be undone by the next command: writing a path whose
contents decide what runs later (:data:`PROTECTED_PATHS_HOME_DEFAULT`,
:data:`PROTECTED_PATHS_SYSTEM_DEFAULT`, :data:`PROTECTED_PATHS_WORKSPACE_DEFAULT`), and a
destructive shell command — the latter narrowed further by
:data:`TARGET_SCOPED_DESTRUCTIVE_VERBS`, because ``rm -rf build`` inside your own project is
routine.

``auto`` also asks about an ask that carries NO key, whatever its class: a command the gate
could not read (``{"command": ["rm", "-rf", "/"]}``), a command name computed at runtime
(``$RM -rf build``), a path argument that is not a string. Those are not benign classes, they
are calls the gate could not classify, and the whole rule above rests on having classified the
call. See :func:`localharness.agent.verdict._ask_record`.
"""


# --------------------------------------------------------------------------- verdicts

class Verdict(Enum):
    """PRD §3.1: the three outcomes of the pure verdict, evaluated deny → ask → allow."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


AskClass = Literal[
    "shell-destructive",
    "protected-path",
    "no-boundary",
    "edit-outside",
    "edit-unreviewed",
    "shell-unfamiliar",
    "interpreter-inline",
    "code-exec",
    "delegate",
    "tool-unfamiliar",
    "mcp",
    "network-host",
    "tool-script-unconfirmed",
    "owner-review",
]

UNGRANTABLE_CLASSES: frozenset[str] = frozenset({"shell-destructive", "protected-path", "no-boundary", OWNER_REVIEW})
"""PRD §3.1 ungrantable tier: asks every time in guarded and trusted; allowed in unattended,
which is v0.13's behavior by definition (only the DENY tier holds there, PRD §3.4).

Checked before any grant lookup (critic finding 12) so an old benign grant can never cover a
destructive variant.
"""

TOOL_SCRIPT_UNCONFIRMED = "tool-script-unconfirmed"
"""Ask class: a shell segment runs a script under the machine's tools folder that was added or
changed since the user last confirmed their tool scripts at start (config.trust.machine_snapshot).
Keyed on "<path>@sha256:<first 12 hex>" and it replaces the segment's signature ask, so an earlier
"always" on `python3` or `node` never covers it and an "always" given to it covers that exact
content only. Grantable and not in AUTO_ASK_CLASSES, so it gets exactly what any shell command gets
in the current mode (owner's Option 1, orchestrator ruling R21): `guarded` asks; `trusted` allows
(every ask in the request grantable); `auto` and `unattended` allow. No mode gains an ask it does
not already have for shell."""

UNCONFIRMED_TOOL_SCRIPT_REASON = (
    "runs {path}, a tool script added or changed since you last confirmed your tool scripts — "
    "confirm it at the next `localharness start` on a terminal, or answer always here for this "
    "exact content")


class CardNotSent(Exception):
    """An asker could not put the card of an ``owner-review`` call in front of the owner."""


REVIEW_DENIED_REASON = (
    "The owner did not approve this call: {call}. It was not run. "
    "Do not ask again for it; say in your reply that you proposed it.")
REVIEW_UNANSWERED_REASON = (
    "The owner did not answer within {minutes} minutes, so this call was not run: {call}. "
    "Do not ask again; say in your reply that it waits for the owner.")
REVIEW_NOT_SENT_REASON = (
    "The owner could not be sent the card for this call, so it was not run: {call}. "
    "Do not ask again; say in your reply that it waits for the owner.")
REVIEW_NO_ASKER_REASON = "This call needs the owner's approval and this session cannot ask."
REVIEW_NO_MORE_REASON = "No more calls of this kind are asked of the owner in this run."
REVIEW_NO_CARD_REASON = (
    "This call could not be shown to the owner, so it was not run. "
    "Do not ask again; say in your reply that it was not shown.")


@dataclass(frozen=True)
class PermissionRequest:
    """What a channel renders when the verdict is ASK (PRD §3.5)."""

    tool_name: str
    tool_params: dict[str, Any]
    klass: str
    key: str | None
    grantable: bool
    reason: str
    display: str
    """One-line human rendering, e.g. ``bash: rm -rf build/  (destructive, asks every time)``."""

    grant_keys: tuple[tuple[str, str], ...] = ()
    """Every ``(klass, key)`` an ``allow_always`` answer should remember, not just the primary.

    One tool call can raise several asks at once (two unfamiliar commands writing into two new
    directories). They are merged into ONE request — ``klass``/``key`` name the most severe of
    them — and this carries the rest, so a single "always here" ends the whole call's asking
    (PRD §7: "the same command never asks again in that workspace"). Empty means "just
    ``(klass, key)``". Ignored when ``grantable`` is False: one ungrantable ask makes the whole
    request ungrantable and nothing durable is written."""

    agent_id: str | None = None
    """WHO is asking — the id of the agent whose tool call raised this (PRD §3.4: subagents
    share the parent's gate, and therefore its channel).

    One gate serves an orchestrator and every subagent it dispatches, so without this a renderer
    could only say "a tool call wants to run `rm -rf`" and the person answering had no way to
    tell which agent's call it was. Optional because a caller that builds a request by hand (a
    test, a channel replaying one) has no agent to name; the gate fills it in on every real ask.
    ``PermissionGate`` also prefixes ``display`` with it when the asker is not the session's own
    agent, so a channel that renders nothing but the one line still shows who asked."""

    options_legend: str | None = None
    """A replacement for the channel's own key legend, for a question that is not a tool call.

    The workspace-trust question (``cli/session_trust``) is the one user of it: it is rendered
    through this same request shape so it lands where every other permission question lands, but
    the ungrantable legend ends "(asks every time — cannot be remembered)" and this answer is
    precisely the one that IS remembered. None everywhere else, and a channel that does not read
    it simply draws its own two options — the same question with plainer buttons."""

    trusts_pages: bool = False
    """An "always" here would trust saved pages and MCP server replies for the session rather than write a grant."""

    auto_entry: str | None = None
    """Which :class:`AutoBlacklist` entry raised this, when ``auto`` is the mode.

    Reported by ``localharness ask-rate --mode auto`` so the blacklist can be curated from what
    actually fires over a real corpus. None in every other mode, and on an ask that ``auto``
    would not have raised at all."""

    call_id: str | None = None
    """The tool call's own id (``Action.tool_call_id``), so a channel can pair the question with
    the call it is about.

    ACP is the reason it has to travel on the request: the client renders a permission dialog
    against a `tool_call` it already knows about, and without the id the adapter can only guess
    which one — the last call it saw — which is wrong the moment a model emits two tool calls in
    one response. Optional for the same reason as ``agent_id``."""

    asks: tuple[tuple[str, str], ...] = ()
    """The ``(class, reason phrase)`` groups the request was merged from, most severe first."""

    touched: tuple[str, str] | None = None
    """``(verb, kind)`` of the protected path the call changes, when a protected-path ask raised it."""

    card: "Card | None" = None
    """What the person is shown; the gate builds it once the call is attributed."""


@dataclass(frozen=True)
class VerdictResult:
    verdict: Verdict
    reason: str = ""
    request: PermissionRequest | None = None


DecisionKind = Literal["allow_once", "allow_always", "reject_once", "reject_always"]
"""The four ACP ``PermissionOptionKind`` values; every channel maps its UI onto these."""


@dataclass(frozen=True)
class Decision:
    kind: DecisionKind

    @property
    def allowed(self) -> bool:
        return self.kind.startswith("allow")

    @property
    def remembered(self) -> bool:
        return self.kind.endswith("always")


Asker = Callable[[PermissionRequest], Awaitable[Decision]]
"""A channel's rendering of an ASK: awaitable so the loop pauses until a human answers."""


@dataclass(frozen=True)
class Card:
    """What a held call says about itself, built once by the gate and rendered by ``agent/card``."""

    says: str | None
    read_outside: bool
    held: str
    held_long: str
    label: str
    tool: str
    target: str
    change: str
    limit: int
    yes_means: str
    call: str
    pending_id: int | None = None
    note: str = ""
    """Why an answer cannot be remembered here, when the machine keeps "always" to the people at it."""

    @property
    def cut(self) -> int:
        return max(0, len(self.target) - self.limit)

    @property
    def call_line(self) -> str:
        target = f"{self.target[:self.limit]}… cut, {self.cut} more characters" if self.cut else self.target
        return f"{self.label}{self.tool}  {target}" + (f"  {self.change}" if self.change else "")

    def fitted(self, width: int) -> str:
        """The call line in `width` characters: the target gives way, the size of the change stays."""
        line, tail = self.call_line, f"  {self.change}" if self.change else ""
        return line if len(line) <= width else line[:max(0, width - len(tail) - 1)] + "…" + tail


# ------------------------------------------------------------------- staging

@dataclass(frozen=True)
class PendingCall:
    """One blocked call parked for a human instead of held open in front of the loop.

    Owner ruling 2026-09-12: in ``auto`` — the default mode — a prompt must NEVER hold the agent
    loop. The asker is the wrong shape for that: a terminal or a Zed dialog holds the question
    open with no deadline (PRD §3.5's "Timeout: none"), which is exactly right when a person is
    looking at it and exactly wrong when they stepped away, because the turn stops dead until
    they come back. So in ``auto`` the gate does not ask at all — it STAGES: it records the call
    here, hands the model a refusal it can route around
    (:data:`PENDING_OBSERVATION`), and lets the human answer later from the channel
    (``/pending``, ``/approve N``, ``/deny N``). The queue waits for the human; the loop does
    not.

    ``guarded`` and ``trusted`` are unchanged: a person who chose to be asked about everything
    chose the blocking ask, and ``unattended`` never asks at all.
    """

    id: int
    """Small per-session counter, 1-based. It is what a human types (``/approve 2``) and what the
    model is told to mention, so it is a running number rather than a uuid."""

    request: PermissionRequest
    """The request the asker would have been handed, already attributed (agent id, call id), so
    nothing about the call has to be re-derived to render or re-run it."""

    rendering: str
    """The call line without the subagent prefix, e.g. ``bash_exec  rm -rf ~/old-notes``. Kept as its
    own field because the model's observation, the answered lines and the nudge show this string."""

    agent_label: str
    """Who asked, as :data:`~localharness.agent.gate.SUBAGENT_DISPLAY_PREFIX` renders it, or ``""``
    for the session's own agent. Separate from ``rendering`` so a channel can lay the two out its
    own way; one gate serves the orchestrator and every subagent it dispatches (PRD §3.4)."""

    session_id: str
    """The session the call belongs to, carried because the resolution event needs it and the
    request does not have it. A pending call outlives the turn that raised it, so the session
    cannot simply be read off "the turn running now"."""

    created_at: float
    """Wall clock (``time.time()``), not the monotonic clock the ask latency uses: this number is
    read by a human deciding whether a queued call is still worth running, and "queued at 14:02"
    only means something on a clock they share."""


PENDING_OBSERVATION = (
    "needs a human (pending #{id}: {rendering}). The human is not required to answer now. "
    "Continue the task without this step, work around it if you can, and mention pending #{id} "
    "in your final answer."
)
"""What the model is told the moment a call is staged (owner ruling 2026-09-12).

Three things it has to say, in this order, or the loop stalls anyway. That the call did not run.
That waiting is NOT the plan — a model told only "a human was asked" will politely wait, which is
the very stall staging exists to remove. And that the pending number belongs in the final answer,
so the human who never looked at the channel still learns what was skipped."""

NOT_SHOWN_LINE = "Not shown: the files it runs or reads, and its environment. Approve only if you know them."
CALL_NOT_SHOWN_REASON = (
    "the owner cannot be sent a notice about this call now: leave it and say so in your answer."
)

PENDING_MAX = 100
PENDING_FULL_REASON = (
    "{n} calls already wait for a person, so this one was refused and not queued. Do not retry it; go on with "
    "work that needs no approval, and say in your answer that the queue is full."
)

PENDING_REPEAT_OBSERVATION = "already pending as #{id}; do not retry it, continue without it."
"""The same call, staged again. Shorter on purpose: the long instruction above was already given
once, and a model that is re-trying is a model that is looping, so the only new information is
"this is the one you already queued"."""

UNGRANTABLE_OBSERVATION_SUFFIX = (
    " This is on the never-run list and cannot be approved by anyone. Do not ask the human to "
    "run it; continue the task without it or use a safer alternative."
)
"""Appended to the refusal reason of the config DENY tier (``PermissionGate._deny``).

A DENY is not an ASK that failed: no human can lift it from a prompt, because it is the owner's
own ``permissions.deny_patterns``, a tier above asking. The model could not tell the two apart —
it read "Permission denied" and stopped to compose prose asking the human to run ``rm -rf``
itself, which the owner watched it do. Saying "nobody can approve this" is what turns a hard
refusal into a fact the model can plan around instead of a request it waits on."""


@dataclass(frozen=True)
class GateOutcome:
    """Result of the effectful ``PermissionGate.check`` (A4): the loop only needs allow/deny."""

    allowed: bool
    reason: str = ""
    pending: PendingCall | None = None
    """Set when this outcome is a STAGED refusal (``auto`` mode) rather than a plain one.

    The reason string already carries the pending number for the MODEL; this carries the call
    itself for the loop and the channels, so a surface that wants to render "⏸ needs you #2" does
    not have to parse an English sentence to find out that one is owed."""


@dataclass(frozen=True)
class ToolMeta:
    """The schema facts the verdict needs, decoupled from ``ToolSchema`` (PRD §3.1 table)."""

    destructive: bool = False
    group: str = "other"
    is_mcp: bool = False
    mcp_server: str | None = None
    gate_family: GateFamily | None = None
    """The tool's own declared gate family (``ToolSchema.gate_family``, SAFE-01) — what the verdict
    classifies a tool by when it does not know it by name. ``group`` is not a gate input; it is
    read only for the ``mcp/`` marker. None means undeclared: the ``tool-unfamiliar`` ask."""


# --------------------------------------------------------------------------- shell

@dataclass(frozen=True)
class ShellSegment:
    """One command after PRD §3.2 structural classification."""

    signature: str
    argv: tuple[str, ...]
    read_only: bool = False
    destructive: bool = False
    inline_interpreter: bool = False
    write_targets: tuple[str, ...] = ()
    unresolvable_write: bool = False
    read_targets: tuple[str, ...] = ()

    target_scoped_destructive: bool = False
    """True when this segment's destructiveness is entirely a question of WHERE it points —
    its verb is in :data:`TARGET_SCOPED_DESTRUCTIVE_VERBS` (owner ruling 2026-09-11).

    False on every other destructive segment, including every non-destructive one: ``sudo``,
    ``curl … | sh``, ``git push --force`` and ``dd`` are irreversible wherever they run, so
    ``auto`` asks about them regardless of target."""

    destructive_targets: tuple[str, ...] = ()
    """The paths a target-scoped destructive segment operates ON, joined onto the directory the
    segment runs in exactly as :attr:`write_targets` are.

    Kept apart from ``write_targets`` on purpose: ``rm`` does not WRITE its operands, it deletes
    them, and folding the two together would change what ``guarded`` asks about. Empty on every
    segment whose ``target_scoped_destructive`` is False."""

    removal_targets: tuple[str, ...] = ()
    """The paths a plain ``rm`` / ``unlink`` / ``rmdir`` deletes or an ``mv`` moves away, joined
    onto the directory the segment runs in as :attr:`write_targets` are. Read only by the verdict's
    protected-config-entry check (Phase 11, CR-01 it2): a delete of the instructions record is not
    a write, and ``rm x`` is not destructive by signature, so neither field above names it."""

    unresolvable_removal: bool = False
    """True when the directory the segment runs in is one the classifier could not follow (a ``cd``
    into a variable or a glob), so its relative :attr:`removal_targets` are not placed anywhere. A
    glob or variable INSIDE an operand is not this: the operand is as written and the verdict reads
    its literal prefix (WR-09 it3)."""

    pipe_to_shell: bool = False
    """True when this segment is the SINK of a ``curl … | sh`` (:data:`PIPE_TO_SHELL_SINKS_DEFAULT`).

    Carried separately from ``destructive`` because the sink's signature — a bare ``sh``, a
    ``python3`` — says nothing about why it is dangerous, and ``auto``'s blacklist is read off
    signatures for everything else."""

    unresolvable_destructive: bool = False
    """True when a target-scoped destructive segment names a target the classifier cannot place
    — a variable, a glob, a substitution, a ``cd`` it could not follow — or names none at all.

    ``auto`` reads it as "ask": the whole narrowing rests on knowing where the command points,
    so not knowing is the one answer that cannot be allowed."""

    env_redirect: bool = False
    """True when an environment assignment on this command, or earlier in its shell sequence,
    redirects what runs or what config it loads (:data:`EXEC_REDIRECT_ENV_VARS_DEFAULT`; Phase 10,
    D-27, D-41).

    Never read-only: ``PATH=./d ls`` signs as ``ls`` but is not the ``ls`` the tier assumed. This
    is the fact the read-only tier and Phase 11's reader predicate read."""

    program: str = field(default="", compare=False, repr=False)
    """The program word as the command line wrote it, directory kept (`~/.localharness/tools/a.sh`,
    `/usr/bin/python3`) — after a wrapper is peeled, the peeled program's word. `argv[0]` is its
    basename, which the signature uses. Empty when not known. Not part of equality or repr, so no
    existing segment comparison changes; read by the verdict's tool-script rule."""


@dataclass(frozen=True)
class ShellClassification:
    segments: tuple[ShellSegment, ...]
    dropped: tuple[str, ...] = ()

    @property
    def signatures(self) -> tuple[str, ...]:
        return tuple(s.signature for s in self.segments)

    @property
    def destructive(self) -> bool:
        return any(s.destructive for s in self.segments)

    @property
    def inline_interpreter(self) -> bool:
        return any(s.inline_interpreter for s in self.segments)

    @property
    def write_targets(self) -> tuple[str, ...]:
        return tuple(t for s in self.segments for t in s.write_targets)

    @property
    def unresolvable_write(self) -> bool:
        return any(s.unresolvable_write for s in self.segments)


# --------------------------------------------------------------------------- grants

@dataclass(frozen=True)
class Grant:
    """PRD §3.3: a remembered "allow always". Provenance is mandatory; a record without it is invalid."""

    key: str
    klass: str
    granted_at: str
    """ISO-8601 UTC."""
    channel: str
    session_id: str
    workspace: str
    """Realpath of the workspace the grant belongs to; nested workspaces inherit."""


@dataclass(frozen=True)
class Refusal:
    """PRD §3.3: a remembered "never here" — a grant's negative twin, same key space.

    A "never" is STRUCTURAL, not a text pattern: it is filed under the very key the prompt
    offered ("this shell signature", "this directory", "this MCP tool"), so it denies exactly
    the calls that key names and nothing else. The earlier shape turned a refusal into an
    fnmatch DENY pattern (``bash_exec(*cp*)``), which also banned ``scp``, ``cpio`` and any
    command mentioning a path containing "cp" — far more than the human answered.

    Provenance is mandatory, exactly as for :class:`Grant`. A refusal wins over any grant on
    the same key, in any mode, and cannot be undone from a prompt (edit ``grants.yaml``).
    """

    key: str
    klass: str
    refused_at: str
    """ISO-8601 UTC."""
    channel: str
    session_id: str
    workspace: str
    """Realpath of the workspace the refusal belongs to; nested workspaces inherit."""


# --------------------------------------------------------------------------- settings

READ_ONLY_SIGNATURES_DEFAULT: frozenset[str] = frozenset({
    "ls", "cat", "head", "tail", "wc", "grep", "rg", "find", "tree", "which", "env", "printenv",
    "stat", "file", "du", "df", "date", "uname", "pwd", "echo", "true", "false", "type",
    "git status", "git diff", "git log", "git show", "git branch", "git rev-parse", "git remote",
    "git remote show", "git remote get-url", "git stash list", "git stash show",
    "sed -n", "sort", "uniq", "cut", "tr", "basename", "dirname", "realpath", "readlink",
    "id", "whoami", "hostname", "nproc", "free", "uptime", "ps", "ss", "lsof",
    "docker ps", "docker logs", "docker images", "docker inspect", "docker version", "docker info",
    "localharness skills",
})
"""PRD §3.1 ALLOW tier for shell. Union of Claude Code's built-in read-only Bash set
(code.claude.com/docs/en/permissions) and the read-only tokens observed in the 384-session
dogfood corpus (PRD §5). ``find`` is read-only only without ``-exec``/``-delete`` (the classifier
lifts those payloads, PRD §3.2 step 5).

The docker row is the other half of narrowing the destructive set below: asking about
``docker ps`` is the fatigue the ASK tier exists to avoid (docker-ps(1), docker-logs(1),
docker-images(1), docker-inspect(1) — all report, none of them start, stop or remove anything).

``localharness skills`` lists the skills the harness found and changes nothing."""

WINDOWS_DESTRUCTIVE_FLAG_VERBS: dict[str, tuple[str, ...]] = {
    "Remove-Item": ("-Recurse", "-Force"),
    "ri": ("-Recurse", "-Force"),
    "del": ("/s", "/q"),
    "erase": ("/s", "/q"),
    "rd": ("/s", "/q"),
    "rmdir": ("/s", "/q"),
}
"""The Windows half of :data:`DESTRUCTIVE_FLAG_VERBS_DEFAULT`, spelled the way Windows spells it.

``bash_exec`` on Windows runs git-bash, and git-bash will happily start ``powershell`` or ``cmd``
(v0.14 critic A4), so the delete verbs on the other side of that door need the same treatment
``rm`` gets: the flag that makes them recursive is in the signature, and the plain verb is a
different key. ``Remove-Item`` and its alias ``ri`` are the PowerShell cmdlets; ``del``/``erase``
and ``rd``/``rmdir`` are the cmd builtins (about_Remove-Item, del(1)/rmdir(1) in the Windows
Commands reference).

The flags carry their own lead character because the two shells disagree about it — PowerShell
uses one dash and a whole word, cmd uses a slash — and the classifier matches them the way each
shell does: a dash flag case-insensitively by prefix (``-Recurse``, ``-recurse``, ``-rec``,
``-r`` are one flag), a slash flag case-insensitively but whole. The third delete verb,
``rm``, needs no entry: it is PowerShell's alias for ``Remove-Item`` too, and ``rm -Recurse``
already canonicalizes to ``rm -r`` through the POSIX cluster rule."""

WINDOWS_DESTRUCTIVE_SIGNATURES: frozenset[str] = frozenset(
    " ".join((verb, *combination))
    for verb, flags in WINDOWS_DESTRUCTIVE_FLAG_VERBS.items()
    for size in range(1, len(flags) + 1)
    for combination in itertools.combinations(flags, size)
)
"""Every flag combination of :data:`WINDOWS_DESTRUCTIVE_FLAG_VERBS`, derived rather than typed.

The classifier emits the flags it found in the verb's own canonical order, so ``del /s /q`` and
``del /q`` and ``del /s`` are three different signatures and all three have to be in the
destructive set — exactly the shape ``rm -r`` / ``rm -f`` / ``rm -rf`` has above. Deriving them
from the one flag table is what keeps the two in step: a flag added there can never go missing
here."""

PRIVILEGE_AND_EXEC_WRAPPERS: frozenset[str] = frozenset({
    "pkexec", "runuser", "newgrp", "machinectl", "nsenter", "unshare", "setpriv", "bwrap", "firejail",
})
"""The privilege helpers: they change WHO or WHERE the command after their options runs, with an option grammar
the classifier does not model (review iteration 4, WR-03 / IN-53). Peeling them would sign the wrapper (an
unfamiliar word, silent in ``auto``) and hide ``rm -rf`` behind it, so they are filed with ``sudo``/``su``/``doas``:
destructive, ungrantable, and asked about by ``auto`` wherever they point. Deliberately NOT config-settable.
The pure wrappers (:data:`PURE_EXEC_WRAPPERS`) are not here: they change nothing about who runs the command."""

COMPOSING_RUNNERS = frozenset({"uv run"})
"""Commands that run another command in a changed environment. PRD §3.2 step 7 lists
``uv run`` as its own interpreter key, so the runner composes with the inner signature
instead of peeling away (see the classifier's module docstring). ``auto`` judges a composed
signature as the inner command it runs (``uv run rm -rf x`` is the ``rm -rf`` entry)."""

PURE_EXEC_WRAPPERS: frozenset[str] = frozenset({
    "sg", "taskset", "chrt", "setarch", "strace", "ltrace", "valgrind", "perf", "numactl", "prlimit",
    "fakeroot", "faketime", "eatmydata", "xvfb-run", "dbus-run-session",
})
"""Programs that profile, pin or sandbox-lite a command they run after options the classifier does not model
(``strace -c ls``, ``taskset -c 0 python3 bench.py``, ``xvfb-run pytest``; review iteration 5, WR-02 / WR-51).
Filing them with ``sudo`` made every ordinary use an unanswerable question, so they are ordinary unfamiliar
commands (a grantable ask, silent in ``auto``, as before iteration 4) — except that the classifier reads EVERY
later word of the argument list as the start of a command, and a word that starts a destructive, writing or
inline command is lifted as a segment of its own (``taskset -c 0 rm -rf /etc/x`` is an ``rm -rf`` segment).
No option is skipped, so an option the tables do not know cannot hide anything. ``sg`` is the group switcher
of shadow-utils and also the ast-grep binary; its ``-c STRING`` is read as shell text. Not config-settable."""

DESTRUCTIVE_SIGNATURES_DEFAULT: frozenset[str] = WINDOWS_DESTRUCTIVE_SIGNATURES | PRIVILEGE_AND_EXEC_WRAPPERS | frozenset({
    "rm -r", "rm -f", "rm -rf",
    "format", "diskpart",
    "git push --force", "git reset --hard", "git clean -f",
    "git branch -D", "git branch -d", "git branch -M",
    "git remote set-url", "git remote remove", "git remote rm", "git remote prune",
    "git stash drop", "git stash clear",
    "git checkout --", "git restore", "git restore --worktree",
    "git reflog expire", "git gc --prune", "git filter-branch", "git push --delete",
    "git worktree remove --force", "git submodule deinit --force",
    "chmod -R", "chown", "chgrp",
    "sudo", "su", "doas",
    "docker exec", "docker run", "docker start", "docker restart", "docker stop", "docker kill",
    "docker rm", "docker rmi", "docker system prune",
    "docker container exec", "docker container run", "docker container start",
    "docker container restart", "docker container stop", "docker container kill",
    "docker container rm", "docker container prune", "docker image rm", "docker image prune",
    "docker volume rm", "docker volume prune", "docker network rm",
    "docker compose up", "docker compose down", "docker compose exec", "docker compose run",
    "docker compose rm",
    "docker-compose up", "docker-compose down", "docker-compose exec", "docker-compose run",
    "docker-compose rm",
    "dd", "mkfs", "shred", "truncate",
    "find -delete",
})
"""PRD §3.1 ungrantable ``shell-destructive`` class: matched on the canonical signature
(flags included, PRD §3.2 step 7), before any grant lookup. Sources: PRD §3.1 table; Claude Code
auto-mode block list (force push, ``git reset --hard``, recursive delete); the project's own
shipped deny defaults (sudo, ``rm -rf``, docker). Pipe-to-shell is a separate rule below.

A BARE name here condemns every spelling of it — right for ``sudo``, ``su``, ``doas``, ``dd``,
``mkfs`` and ``shred``, which do only one thing. Docker is not like that, so it is enumerated by
subcommand instead (owner ruling on review finding R9): the entries above are the ones that run
code on the host (``exec``, ``run``, ``compose up/run/exec``) or destroy state (``stop``,
``kill``, ``rm``, ``rmi``, ``prune``, ``compose down``), the ``docker container …`` /
``docker image …`` management spellings of the same operations, and both spellings of compose
carry their own subcommand. Everything else docker does is left where it belongs — ``ps``, ``logs``,
``images``, ``inspect``, ``version`` and ``info`` are reads in the ALLOW tier above, and
``build``, ``pull``, ``push``, ``tag``, ``login`` are ordinary unfamiliar commands the human can
grant once. The bare ``docker`` entry this replaces made every one of those ungrantable, which is
ask-fatigue on commands nobody needs protection from. The shipped deny defaults still hard-deny
the worst of these first (stop, kill, rm, ``compose down``): DENY is a tier above ASK, not a
substitute for these entries.

The git block is the same judgement applied to git's own operations (v0.14 critic A2). ``git
branch`` and ``git remote`` are READS in the ALLOW tier above, and every operation they carry as a
third word or a flag used to collapse onto those two keys — so the read-only verdict covered
``git branch -D``, and ``git remote set-url origin http://attacker/`` (every later push and pull
redirected) asked nothing at all. The entries here are the ones that destroy work that is not
recoverable from the repository itself: a deleted branch or stash, a discarded worktree change
(``git checkout --``, ``git restore`` with no ``--staged``), an expired reflog or pruned object
(``git reflog expire``, ``git gc --prune`` — the two commands that throw away the copies the other
deletes are recoverable FROM), a rewritten history (``git filter-branch``), a deleted remote
branch (``git push --delete``), and a forced removal of a worktree or submodule with whatever was
in it. Everything else git does stays grantable on its own key: ``git remote add``, ``git stash``
and its push/pop/apply, ``git checkout BRANCH``, ``git switch``, ``git worktree add``,
``git submodule update``.

``format`` and ``diskpart`` are bare names for the same reason ``mkfs`` is: each does exactly one
thing, and it is not recoverable (Windows Commands reference).

Docker's management-command spellings ARE in this set (``370513d``): ``docker container rm`` and
``docker container exec/run/start/restart/stop/kill``, ``docker image rm``, and the ``prune`` of
each group are the same operations as the short spellings beside them, so they are ungrantable for
the same reason. The residual is narrower than it was, and named: a management group holds reads
too — ``docker container ls``, ``docker image ls``, ``docker network inspect`` — and those are
neither in this set nor in the read-only tier above, so they classify as unfamiliar and can be
granted, one operation at a time, which is what :data:`NESTED_SUBCOMMAND_GROUPS` in the classifier
buys."""

DESTRUCTIVE_FLAG_VERBS_DEFAULT: dict[str, tuple[str, ...]] = {
    "rm": ("r", "f"),
    "chmod": ("R",),
    "git push": ("force",),
    "git reset": ("hard",),
    "git clean": ("f",),
    "git worktree remove": ("force",),
    "git submodule deinit": ("force",),
    **WINDOWS_DESTRUCTIVE_FLAG_VERBS,
}
"""Verbs whose destructive variant is a flag. The classifier canonicalizes only these flags
into the signature (``rm -r -f x`` → ``rm -rf``; ``git push -f`` → ``git push --force``) so a grant on
``rm`` never covers ``rm -rf`` (critic finding 12). Long forms map: ``--recursive``→r,
``--force``→f/force, ``--recursive`` for chmod→R.

The two three-word git keys are the operations that are only destructive when forced:
``git worktree remove`` and ``git submodule deinit`` both refuse to throw away uncommitted work
until ``--force`` is passed, so the unforced spelling stays grantable and the forced one is in the
ungrantable set above (git-worktree(1), git-submodule(1))."""

PIPE_TO_SHELL_SOURCES_DEFAULT: frozenset[str] = frozenset({
    "curl", "wget", "iwr", "Invoke-WebRequest",
})
"""The fetch side of the pipe-to-shell rule: a segment with one of these signatures piped into a
sink below makes the SINK destructive (PRD §3.1; Claude Code block list). ``curl`` and ``wget``
are the two fetchers the dogfood corpus (PRD §5) actually used; the rule is overridable from
``permissions.ask.pipe_to_shell_sources`` for anyone whose install ships another.

``iwr`` and its full spelling ``Invoke-WebRequest`` are the PowerShell fetcher, added with the
rest of the Windows row (v0.14 critic A4) — ``iwr http://x | iex`` is the download-and-run idiom
every PowerShell install instruction uses, and it is the same rule, on the other shell. (On
Windows, ``curl`` and ``wget`` are aliases for this cmdlet, so those two already carried.)"""

PIPE_TO_SHELL_SINKS_DEFAULT: frozenset[str] = frozenset({
    "sh", "bash", "zsh", "python", "python3",
    "powershell", "pwsh", "cmd", "iex", "Invoke-Expression",
})
"""The execute side of the same rule: ``curl … | sh`` and friends, where the sink segment is
destructive (PRD §3.1; Claude Code block list). Read with the sources above — neither half means
anything alone, and a bare ``sh`` is an interpreter, not a destructive command.

The second row is PowerShell's and cmd's half of the same idiom (v0.14 critic A4). ``iex`` is the
alias for ``Invoke-Expression``, which runs a string as code — the exact sink ``sh`` is, spelled
in the shell the owner's Windows machine actually runs."""

INTERPRETER_COMMANDS_DEFAULT: frozenset[str] = frozenset({
    "python", "python3", "bash", "sh", "zsh", "node", "uv run", "ruby", "perl",
    "fish", "ksh", "dash", "script", "csh", "tcsh",
    "powershell", "pwsh", "cmd",
})
"""Commands whose SIGNATURE carries an interpreter mode (PRD §3.2 step 7, critic finding 5).

``python3 -c``, ``python3 -m MOD``, ``python3 <script>`` and bare ``python3`` are four different
grant keys, so answering "always" about an inline one-liner is never an answer about a script.
The list is the interpreters present in the dogfood corpus (PRD §5), where ``python3`` is the
second signature nearly every workspace is asked about.

``fish``, ``ksh`` and ``dash`` are here because a shell the list forgets is a shell the gate
never opens — their ``-c`` payload is recursed into like ``bash -c``'s (review finding R9).
``script`` is in the same row for the same reason: ``script -c CMD FILE`` runs CMD through a
shell to record the session (script(1)).

``powershell``, ``pwsh`` and ``cmd`` are the Windows row (v0.14 critic A4). ``bash_exec`` on
Windows runs git-bash, which can start either of them, and
``powershell -Command "Remove-Item -Recurse -Force X"`` signed as a bare, grantable
``powershell`` — one "always" on which covered every future command line the model cared to put
behind it. They are interpreters exactly as ``bash`` is, so the mode goes in the key and the
payload is opened."""

INLINE_CODE_FLAGS_DEFAULT: dict[str, tuple[str, ...]] = {
    "python": ("-c",), "python3": ("-c",), "uv run": ("-c",),
    "bash": ("-c",), "sh": ("-c",), "zsh": ("-c",),
    "fish": ("-c",), "ksh": ("-c",), "dash": ("-c",), "script": ("-c",),
    "csh": ("-c",), "tcsh": ("-c",),
    "node": ("-e", "--eval", "-p", "--print"),
    "ruby": ("-e",), "perl": ("-e", "-E"),
    "powershell": ("-Command", "-EncodedCommand", "-File"),
    "pwsh": ("-Command", "-EncodedCommand", "-File"),
    "cmd": ("/c", "/k"),
}
"""Per-interpreter flags that mean "the code is on the command line" (PRD §3.2 step 7).

The table that turns a command into the ``interpreter-inline`` class and puts the mode in the
grant key. Each row is that interpreter's own documented inline flags — ``node`` carries four
because ``-p``/``--print`` evaluate too. Deliberately NOT overridable from config (see
``AskConfig``): it is a canonicalization table, and a wrong row silently changes what a grant
key means.

The Windows rows carry only the CANONICAL spelling of each mode on purpose (v0.14 critic A4).
PowerShell and cmd match their options case-insensitively and accept any unambiguous prefix, so
the classifier matches these rows that way too and returns the canonical spelling — ``-c``,
``-command``, ``-Comm`` and ``-Command`` are one mode and therefore one grant key, and
``/C`` is ``/c``. Listing the abbreviations here would do the opposite: an exact hit on ``-c``
would file the same command under a second key (powershell(1) / pwsh(1) "-Command",
"-EncodedCommand", "-File"; cmd(1) "/c", "/k")."""

INLINE_BY_NATURE_DEFAULT: frozenset[str] = frozenset({"eval", "awk", "gawk", "mawk"})
"""Commands that are inline interpreters with no flag at all (PRD §3.1 ``interpreter-inline``,
grantable per owner ruling 2026-09-11 §9.3). ``eval`` takes its code as plain arguments, so
there is no mode flag to key on — the command itself is the signature.

The ``awk`` family is here for the same reason and with one difference (v0.14 critic A5): its
first positional is a PROGRAM, in awk's own language, and that program can call ``system()`` or
write through ``print > "file"``. So ``awk`` is an inline interpreter — the segment carries
``inline_interpreter`` and the human is told this command runs code — but the program text is NOT
recursed into as shell, because it is not shell (the classifier's ``OPAQUE_INLINE_PROGRAMS`` names
that half). ``perl -e`` and ``ruby -e`` reach the same class through their flags instead, being
interpreters with a mode. Source: awk(1) ``system()`` and output redirection."""

WRAPPER_COMMANDS_DEFAULT: frozenset[str] = frozenset({
    "env", "nohup", "time", "nice", "ionice", "command", "builtin", "exec", "timeout", "stdbuf",
    "watch", "flock", "setsid", "chroot", "busybox", "caffeinate", "unbuffer", "systemd-run",
    "poetry", "pipx", "uvx", "wsl", "toybox",
})
"""PRD §3.2 step 4: peeled so the signature is the wrapped command's. ``sudo`` is NOT a wrapper
(destructive before peeling).

The second row is the review's finding R9: every one of these runs its argument as a command, so
before they were peeled ``watch cp x ~/.ssh/authorized_keys`` signed as an unfamiliar ``watch``
with no write target at all. Their per-command argument shapes (``watch -n N``, ``flock`` and
``chroot``'s leading operand, ``poetry run`` / ``pipx run``'s required subcommand) live with the
peeling logic in ``shell_classify``, which is where the other canonicalization tables are.

``wsl`` is the Windows door in the other direction (v0.14 critic A4): from git-bash it starts a
command inside the Linux VM, and ``wsl rm -rf x`` / ``wsl -e rm -rf x`` / ``wsl -- rm -rf x``
all signed as a bare, grantable ``wsl``. It is a wrapper rather than an interpreter because its
payload is argv and not a string — peeling reaches the real ``rm -rf`` key, which is a better
answer than an opaque ``wsl -e``. The Linux side of that VM is not this workspace; the boundary
check on the peeled command's targets is what decides, exactly as it does for ``chroot``."""

DROPPED_COMMANDS_DEFAULT: frozenset[str] = frozenset({
    "cd", "pushd", "popd", "export", "pwd", "true", ":",
})
"""PRD §3.2 step 6: dropped only when the segment is exactly this command with no substitution
inside. ``cd`` was the most frequent first token in the corpus, always as ``cd X && …``.

Dropped does not mean ignored: navigation moves the shell, so the classifier tracks the
directory across the sequence and joins relative write targets onto it (``cd ~/.ssh && echo x >>
authorized_keys`` is a write to ``~/.ssh/authorized_keys``, review finding R2a). ``pushd`` and
``popd`` are here for the same reason ``cd`` is — they are navigation, and leaving them out made
them unfamiliar commands that asked."""

SUBCOMMAND_TOOLS_DEFAULT: frozenset[str] = frozenset({
    "git", "uv", "pip", "pip3", "npm", "npx", "pnpm", "yarn", "docker", "docker-compose",
    "cargo", "make", "gh", "kubectl", "localharness",
})
"""PRD §3.2 step 7: the signature includes the first subcommand (``git status`` ≠ ``git push``).

``docker-compose`` is the old standalone spelling of ``docker compose`` and needs the same
treatment, or ``docker-compose up`` and ``docker-compose ps`` would share one key.

``localharness`` is here so ``localharness skills`` can be a read while every other
``localharness`` subcommand keeps a key of its own."""

PAYLOAD_COMMANDS_DEFAULT: frozenset[str] = frozenset({"find", "xargs", "parallel"})
"""PRD §3.2 step 5: ``find -exec/-execdir/-ok CMD``, ``xargs CMD`` and ``parallel CMD ::: args``
lift CMD into its own segment (critic finding 4).

The set is a real knob (review finding R9b): any command listed here has its payload read as
"the first non-option token onward", so an install whose runner is not in this row can add it in
config without a code change. GNU ``parallel`` is in the defaults because it is the runner the
review used as its example — ``parallel rm -rf {} ::: a b`` signed as an unfamiliar
``parallel``."""

WRITE_SHAPED_COMMANDS_DEFAULT: frozenset[str] = frozenset({
    "tee", "cp", "mv", "install", "rsync", "dd", "curl", "wget", "ln", "touch", "mkdir", "unzip",
    "tar", "git",
})
"""PRD §3.2 step 8 (critic finding 2): commands whose arguments name a write target, checked
against the boundary and the protected set on every call. Redirections ``>``/``>>`` apply to any
segment.

``git`` is here for the four subcommands that choose where a repository goes — ``clone``, ``init``,
``worktree add``, ``submodule add`` (v0.14 critic A3). ``git clone https://x ~/.ssh`` reported no
write target at all, so nothing checked the destination against the protected set, and a clone
writes a ``.git/hooks`` directory git will later execute. Every other git signature names no
target: git writes inside the repository it is already in, which the boundary already covers. The
per-subcommand destination table lives with the other canonicalization tables in
``shell_classify``."""

GIT_CONFIG_DANGEROUS_KEYS_DEFAULT: tuple[str, ...] = (
    "core.hooksPath", "core.sshCommand", "core.fsmonitor", "core.pager", "core.editor",
    "core.askPass", "credential.helper",
    "include.path", "includeIf.*",
    "alias.*", "url.*.insteadOf",
    "diff.*.command", "diff.external", "filter.*.clean", "filter.*.smudge", "merge.*.driver",
    "sequence.editor", "gpg.program",
    "diff.*.textconv", "pager.*", "credential.*.helper", "filter.*.process",
    "remote.*.uploadpack", "remote.*.receivepack", "remote.*.vcs", "gpg.*.program", "core.gitProxy",
    "core.alternateRefsCommand", "uploadpack.packObjectsHook", "trailer.*.cmd", "interactive.diffFilter",
    "difftool.*.cmd", "mergetool.*.cmd",
)
"""Git config keys whose VALUE is a command git will run later (PRD §3.1 ``shell-destructive``).

Writing one of these repoints future execution: ``core.hooksPath`` makes an ordinary ``git commit``
run a script of the attacker's choosing, ``core.pager`` and ``diff.external`` turn a *read*
(``git log``, ``git diff``) into an exec, ``credential.helper`` and ``core.askPass`` hand over
secrets, ``url.*.insteadOf`` silently redirects a fetch to another host, and ``include.path`` /
``includeIf.*`` pull in a whole config file that can set any of the others. That is why they are
ungrantable rather than merely unfamiliar: the damage happens on some *later* command, so an
"always" answer here would be an answer about a command the human never sees.

Derivation: every git-config(1) key whose documented value is a command line or a path git later
executes or includes, restricted to the ones reachable from a single ``git config`` write (the
hook, pager, editor, credential, alias, external-diff/filter/merge-driver and include families).
A textconv driver and a per-command pager (``pager.log``) run on a *read*, a URL-scoped credential
helper (``credential.https://x.helper``, covered by the glob) hands over secrets exactly like
``credential.helper``, and a process filter runs a program like a clean one does (Phase 10, D-21).
Source: git-config(1) and githooks(5); raised by the v0.14 critic as F3(a), because the shipped
classifier filed all of these under one grantable ``git config`` key. Review iteration 4 (CR-51) added
the program-running keys a READ can reach (``remote.*.uploadpack`` for ``git remote show``,
``gpg.*.program`` for ``git log --show-signature``, ``core.gitProxy``, the pack-objects hook and the
alternate-refs command); an inline ``git -c KEY=…`` whose key is on neither this list nor the short
display-key allow-list in ``shell_classify`` also loses the read-only tier.

``*`` is a glob over the rest of the key (``alias.*`` covers every alias; ``url.*.insteadOf``
covers every URL base, dots and slashes included), matched case-insensitively because git treats
section and variable names that way. Over-matching is the safe direction: it asks.
"""

EXEC_REDIRECT_ENV_VARS_DEFAULT: tuple[str, ...] = (
    "PATH", "BASH_ENV", "ENV", "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "HOME", "*_CONFIG*",
    "GIT_EXTERNAL_DIFF", "GIT_SSH_COMMAND", "GIT_PAGER", "PAGER", "GIT_EDITOR",
    "GIT_SEQUENCE_EDITOR", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_*",
    "GIT_DIR", "GIT_COMMON_DIR",
    "GIT_SSH", "GIT_ASKPASS", "SSH_ASKPASS", "GIT_PROXY_COMMAND", "GIT_EXEC_PATH",
    "GIT_TRACE*", "GIT_REDIRECT_*",
)
"""Environment variables whose value redirects WHICH program runs or WHAT config a program loads
(Phase 10, SHELL-03, D-25, D-48, D-70).

Covers the executable search path (``PATH``), shell startup scripts (``BASH_ENV``, ``ENV``),
preload and audit libraries (``LD_PRELOAD``, ``LD_LIBRARY_PATH``, ``LD_AUDIT``), the home and
config directories git and other tools read (``HOME``, ``*_CONFIG*`` such as
``RIPGREP_CONFIG_PATH`` and ``XDG_CONFIG_HOME``), git's external diff, ssh command, pager and
editors, config injected through the environment (``GIT_CONFIG_PARAMETERS``, ``GIT_CONFIG_COUNT``,
``GIT_CONFIG_KEY_*``) and an alternate git directory (``GIT_DIR``, ``GIT_COMMON_DIR``). Also the
other programs a git read can start (``GIT_SSH``, ``GIT_ASKPASS``, ``SSH_ASKPASS``,
``GIT_PROXY_COMMAND``, ``GIT_EXEC_PATH``) and the variables that make it append to or redirect into
a named file (``GIT_TRACE*``, ``GIT_REDIRECT_*``; WR-02 / WR-57). A plain
``git diff`` or ``ls`` reads none of them as a command, but each can make a read run one.

``*`` is an :func:`fnmatch.fnmatchcase` glob over the whole name, matched CASE-SENSITIVELY
(environment names are). The list is grow-only from a project layer. Over-matching asks, which is
the safe direction."""

COMMAND_VALUED_ENV_VARS: frozenset[str] = frozenset({
    "GIT_PAGER", "PAGER", "GIT_EDITOR", "GIT_SEQUENCE_EDITOR", "GIT_EXTERNAL_DIFF",
    "GIT_SSH_COMMAND",
})
"""The table names whose value is itself a command line (D-26).

An empty value, or one the full classifier judges read-only, keeps the read-only tier
(``GIT_PAGER=cat git log``); any other value takes the command out of it. The one exemption, fixed
in code: it is not a ``GateSettings`` or ``AskConfig`` field, so no layer can move a name into it."""

ENV_REDIRECT_EXCLUDED: frozenset[str] = frozenset({"GIT_CONFIG_NOSYSTEM"})
"""Names that never set the redirect fact even though ``*_CONFIG*`` matches them (D-26).

``GIT_CONFIG_NOSYSTEM`` is a boolean that only drops ``/etc/gitconfig``; it names no file and no
command. Exact and case-sensitive, fixed in code, and no layer extends it."""

SOURCE_COMMANDS_DEFAULT: frozenset[str] = frozenset({"source", "."})
"""Shell builtins that run a FILE's contents in the current shell (PRD §3.2 step 7).

``source ~/.bashrc`` and ``. ./env.sh`` are the same command and are an interpreter by nature:
nothing on the command line says what will run. They get the ``<script>`` placeholder key that
``python3 <script>`` gets, and carry ``inline_interpreter`` so the gate files them under
``interpreter-inline`` — grantable per owner ruling §9.3, with the interpreter gap named in
SECURITY.md rather than hidden behind a signature that looks like a plain command."""

PROTECTED_PATHS_HOME_DEFAULT: tuple[str, ...] = (
    "~/.ssh", "~/.aws", "~/.gnupg", "~/.config/gh", "~/.kube", "~/.docker",
    "~/.bashrc", "~/.zshrc", "~/.profile", "~/.bash_profile", "~/.zprofile",
    "~/.git-credentials", "~/.netrc", "~/.npmrc", "~/.pypirc",
    "~/.config/gcloud", "~/.azure",
    "~/AppData/Roaming/GitHub CLI", "~/AppData/Local/Microsoft/Credentials",
    "~/Documents/PowerShell", "~/Documents/WindowsPowerShell",
    # spec 20 §12: what runs at the next login (the user manager's units and environment, the
    # desktop autostart entries) — a write below any of these changes a later session.
    "~/.config/systemd",
    "~/.local/share/systemd/user",
    "~/.config/environment.d",
    "~/.config/autostart",
)
"""PRD §3.1 ``protected-path`` (ungrantable). Source: Claude Code "protected paths" tier + PRD
critic finding 1.

The last block is spec 20's ruling (owner-confirmed 2026-10-13): the four login-time
directories. A file below any of them decides what the user's session starts, so a write there is
a ``protected-path`` ask in every mode; a sibling with a longer name (``~/.config/systemd-backup``)
is outside, the test being component-wise.

``~/.localharness`` used to be an entry here — the WHOLE tree, with a hand-listed exemption for
the handful of files the harness writes as it runs. It is gone, replaced by
:data:`PROTECTED_CONFIG_DIR_ENTRIES`, which names the few files inside it that are protected
instead of naming the few that are not. The replay of the owner's 384-session corpus is why: 14
of the 20 prompts ``auto`` raised were the orchestrator writing ``~/.localharness/agents/*.yaml``
and ``~/.localharness/tools/*`` — creating an agent and dropping a tool script, which is the
harness being USED, not the harness being rewritten (owner ruling 2026-09-11: "only hard
blacklists… and even then very minimal"). An allow-list of protected entries also fails in the
safe direction as the directory grows: a new kind of runtime state added under the config dir is
allowed by default, where the old exemption list had to be remembered or it became a prompt.

The second block is the credential files the first one missed (v0.14 critic A6), each one a
plaintext token store for a service that can publish or deploy: ``~/.git-credentials`` (git's own
``store`` helper, git-credential-store(1)), ``~/.netrc`` (curl, wget and git fall back to it,
netrc(5)), ``~/.npmrc`` and ``~/.pypirc`` (the npm and PyPI upload tokens — a write here
redirects a publish to another registry, npmrc(5), distutils "The .pypirc file"), and
``~/.config/gcloud`` / ``~/.azure`` (the two cloud SDK credential stores that were missing beside
``~/.aws``). ``~/.docker`` already covers ``~/.docker/config.json``: a directory entry protects
its subtree.

The third block is the same tier on Windows, where the owner also dogfoods: GitHub CLI's token
store, the Windows Credential Manager's file backing, and the two PowerShell profile directories —
whose ``profile.ps1`` runs on every new session, the way ``~/.bashrc`` does (about_Profiles).
They are written under ``~`` like every other entry, which is platform-agnostic and harmless
where the directory does not exist."""

PROTECTED_PATHS_WORKSPACE_DEFAULT: tuple[str, ...] = (
    ".git", ".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*",
)
"""PRD §3.1: names matched at any depth inside the workspace; a directory entry protects its
subtree (``.git/hooks/pre-commit`` is protected via ``.git``).

``.localharness`` is no longer one of them, for the reason
:data:`PROTECTED_PATHS_HOME_DEFAULT` gives about its global twin: a project's
``.localharness/agents/`` and ``.localharness/tools/`` are what you WRITE when you use the
harness in that project, and stopping for each of them is the fatigue this release exists to
remove. The files inside it that decide what runs — ``config.yaml``, ``overrides.yaml``,
``plugins/`` — are protected by :data:`PROTECTED_CONFIG_DIR_ENTRIES` instead, at whatever depth
the directory appears. ``.git`` keeps its whole subtree: there is no part of it you write by
hand, and ``.git/hooks`` and ``.git/config`` both re-point what the next ordinary git command
executes."""

SECRET_PATHS_HOME_DEFAULT: tuple[str, ...] = (
    "~/.ssh", "~/.aws", "~/.gnupg", "~/.config/gh", "~/.kube", "~/.docker",
    "~/.git-credentials", "~/.netrc", "~/.npmrc", "~/.pypirc",
    "~/.config/gcloud", "~/.azure",
    "~/AppData/Roaming/GitHub CLI", "~/AppData/Local/Microsoft/Credentials",
)
"""Where the person's credentials live, in every mode: the secret files the harness masks."""

SECRET_PATHS_WORKSPACE_DEFAULT: tuple[str, ...] = (
    ".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*",
)
"""Names matched at any depth inside the workspace."""

PROTECTED_CONFIG_DIR_ENTRIES: tuple[str, ...] = (
    "config.yaml",
    "overrides.yaml",
    "trusted_workspaces.yaml",
    "grants.yaml",
    "declined_workspace_offers.yaml",
    "plugins",
    "browser",
    "runtimes",
    "external-plugins",
    "project_records.yaml",
    "project_records.yaml.lock",
    "model-library.json",
    "overrides.yaml.lock",
    "server-floor.json",
    "strata",
    "skills",
    "affordance",
    "dispatch",
    "schedule",
)
"""The entries inside a harness config directory — the global one and any in-project
``.localharness/`` — that are protected in every mode.

The list is the answer to one question: which files here change what the harness DOES, rather
than recording what it did? ``config.yaml`` and ``overrides.yaml`` carry ``permissions.mode``,
the deny patterns and the ``ask`` rule sets, so a write there edits the gate itself.
``trusted_workspaces.yaml`` decides which directories run in ``auto`` and whose config layers
load; ``grants.yaml`` holds every "always here" and every "never here" a human has answered;
``declined_workspace_offers.yaml`` is its smaller sibling. ``plugins/`` is CODE the harness
imports and runs. A directory entry protects its subtree, so ``plugins/**`` is covered by the
one word. ``external-plugins/`` holds each plugin ``localharness plugins install`` copied and the copies
derived from it; what is later loaded and started from there is code, so it is protected like ``plugins/``.
``project_records.yaml`` is the per-root instructions record and ``project_records.yaml.lock`` its lock: a replaced store would clear every mark and set ``yes`` under the model's own hash, and a
replaced lock is lost exclusion. ``model-library.json`` is the deny-only record of which model files the
person has been shown and declined, and ``overrides.yaml.lock`` is the overlay's lock: a replaced library
hides a file the person never saw, and a replaced lock is lost exclusion. ``server-floor.json`` is the window floor cached for
``start``'s first launch: it can only raise the floor, and a planted value is read clamped.
``strata/`` holds the copies of Strata's config the harness writes before a launch and their logs, so
a planted copy cannot change what the engine is started with. ``skills/`` holds the procedures every later start
lists for the model and the model loads and follows, so a write there would be the model giving itself standing orders.
``affordance/`` holds the skill cue's threshold measured on this machine, so a planted record would choose which skill
the model is pointed at. ``dispatch/`` holds each chat channel's session lock, which decides the one session that answers it.
``schedule/`` holds each agent's schedule record, its approval and its lock, so a planted approval would run a task
nobody approved and a planted record would skip a due time. ``runtimes/`` holds the llama.cpp build the harness installed, which
``server.binary`` launches, so a replaced ``llama-server`` would run at the next launch without a question.

Everything else under a config directory is allowed: ``agents/`` and ``divisions/`` (agent
definitions — creating one through the harness is the harness working), ``tools/`` (scripts the
user drops in), ``memory.db`` and the session, history and bus-event stores, ``archive.db``,
``audit.jsonl``, ``speed_stats.json``, ``KILL``, ``.repl_history``, and every backup file beside
them. That is the inversion this constant is: the old rule protected the whole tree and
hand-listed five runtime files as exemptions, which made 14 of the 20 prompts a replay of the
owner's real corpus raised in ``auto`` be the orchestrator creating agents and tool scripts.
Each agent's ``tasks/`` and ``sessions/`` are the exception, refused by the verdict's deny class, not by this list.

What an agent yaml may do is decided at start, not here. A config written before the
``write(*/agents/*.yaml)`` deny left the shipped defaults still carries it (a DENY, a tier above
asking, for anyone who keeps it); new installs ship without it, because the agent may write agent
files and what such a file starts, loads or loosens waits for the user's confirmation at the next
start (``config.trust.machine_snapshot``). ``config.yaml`` and ``overrides.yaml`` are out of the
agent tools' reach in every mode through :data:`HARNESS_CONFIG_FILES`, ahead of this list; the
protected-path ask here is still what the verdict answers for them when it is asked directly.

Matched on the FIRST path component under the config directory, so ``config.yaml.bak`` is not
``config.yaml`` (a backup is not read by anything) and a file called ``config.yaml`` sitting
inside ``agents/`` is not either."""

BACKGROUND_PROTECTED_ENTRIES: tuple[str, ...] = ("agents", "divisions", "org.yaml")
"""Protected as well, in a session no person at a terminal started."""

PROTECTED_KINDS: dict[str, str] = {
    **dict.fromkeys(("skills", ".agents/skills"), "a skill"),
    **dict.fromkeys(BACKGROUND_PROTECTED_ENTRIES, "an agent file"),
    **dict.fromkeys((
        "config.yaml", "overrides.yaml", "overrides.yaml.lock", "model-library.json", "server-floor.json",
        "strata", "affordance", "dispatch", "schedule", "project_records.yaml", "project_records.yaml.lock",
    ), "the harness's config"),
    **dict.fromkeys(("plugins", "external-plugins"), "a plugin"),
    **dict.fromkeys(("grants.yaml", "trusted_workspaces.yaml", "declined_workspace_offers.yaml"), "your saved permissions"),
    **dict.fromkeys((
        "~/.bashrc", "~/.zshrc", "~/.profile", "~/.bash_profile", "~/.zprofile",
        "~/Documents/PowerShell", "~/Documents/WindowsPowerShell",
    ), "a shell startup file"),
    **dict.fromkeys((
        "~/.config/systemd", "~/.local/share/systemd/user", "~/.config/environment.d", "~/.config/autostart",
    ), "a startup entry"),
    **dict.fromkeys((
        "~/.ssh", "~/.aws", "~/.gnupg", "~/.config/gh", "~/.kube", "~/.docker", "~/.git-credentials", "~/.netrc",
        "~/.npmrc", "~/.pypirc", "~/.config/gcloud", "~/.azure", "~/AppData/Roaming/GitHub CLI",
        "~/AppData/Local/Microsoft/Credentials", ".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*",
    ), "a credentials file"),
    "browser": "a browser sign-in",
    "runtimes": "a runtime the harness installed",
    ".git": "git's own files",
    ".git/hooks": "a git hook",
}
"""Protected entry, as the lists spell it, to what a person calls it. An entry with no row (a layer added one) is
:data:`PROTECTED_KIND_FALLBACK`."""

PROTECTED_KIND_FALLBACK = "a file the harness protects"
SYSTEM_FILE_KIND = "a system file"

OWN_CLI_READ_ONLY_FORMS: tuple[tuple[str, ...], ...] = (
    ("--version",),
    ("--help",),
    ("plugins", "list"),
    ("plugins", "info", "<name>"),
    ("skills",),
    ("start", "--channel", "discord", "--autostart", "status"),
)
"""The only argv tails after ``localharness`` the gate does not refuse. Matched token for token;
``<name>`` stands for one token that does not begin with ``-``. A constant, not a settings field:
the CLI reads it before any config loads."""

HARNESS_CONFIG_FILES: tuple[str, ...] = ("config.yaml", "overrides.yaml")
"""The files that hold the harness's own settings — in the machine's config folder and in any
project's `.localharness/`. The agent's write/edit tools and shell commands the gate can read as
writing or deleting a file never change them, in any mode (orchestrator ruling R13): the settings
there decide where requests and keys go, what launches and what the gate allows. Code, not a deny
pattern, so no config can delete it. Agent files and tool scripts are deliberately NOT here: the
agent may extend itself, and what such a file starts or loosens waits for the user at start."""

HARNESS_CONFIG_FOLDERS: tuple[str, ...] = ("browser",)
"""The folders of the machine's config folder (a name in :data:`PROTECTED_CONFIG_DIR_ENTRIES`) that the person's
commands and the harness's own code write and the agent's tools never do, in any mode: a sign-in's grants,
its record of moves and its profile. Refused at or below the folder, ahead of the verdict, like the files above. A
target with `*`, `?`, `[`, `{` or `$` is cut at it and refused when the cut part is at or above the folder or leads into it.
Not read: a target led by a variable other than `$HOME`, a `cd` into the folder then a relative target the classifier does not follow, `find -delete`, `rsync`, `dd of=`, interpreters."""

SIGN_IN_FOLDER_REASON = (
    "{path} is a browser sign-in's folder (its grants, its record of moves and its profile); the agent's tools do "
    "not change it: the person changes it with localharness browser at a terminal (to remove a sign-in: "
    "localharness browser forget <name>)")

HARNESS_CONFIG_FILE_REASON = (
    "{path} holds the harness's own settings; the agent's tools do not change it — ask the user to "
    "run `localharness components set <key> <value>`")

HARNESS_CONFIG_FOLDER_REASON = (
    "{path} holds the harness's own settings files, and what this would write into it is not known "
    "in advance (an archive's contents, or a name the server chooses) — unpack or fetch it "
    "elsewhere and copy the files you mean; settings change with `localharness components set "
    "<key> <value>`")
"""The refusal for an unpack or a server-named download INTO a harness config folder: the hit is
the folder itself, not a settings file, so the copy-elsewhere advice is what the model can act on."""

PROTECTED_PATHS_SYSTEM_DEFAULT: tuple[str, ...] = (
    "/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/var", "/opt", "/root", "/srv",
    "/System", "/Library", "/Applications",
    "C:/Windows", "C:/Program Files", "C:/Program Files (x86)", "C:/ProgramData",
)
"""The machine's own directories, ungrantable like the two sets above (owner ruling 2026-09-11:
"auto = thinnest interaction; asks only when genuinely dangerous").

``auto`` allows a write outside the project silently — that is most of what made ``guarded``
intrusive — and this set is what keeps "outside the project" from meaning ``/etc/hosts``,
``/usr/bin``, a systemd unit or a startup item. Without it the new default would have been a
strict loosening of the shipped one on exactly the paths a person cannot undo from the next
prompt. The three rows are the Linux/BSD system tree (FHS: ``/etc`` configuration, ``/usr`` and
``/bin``/``/sbin``/``/lib`` the installed system, ``/boot`` the kernel, ``/var`` service state,
``/opt`` and ``/srv`` add-on software and served data, ``/root`` the superuser's home), macOS's
three (``/System``, ``/Library``, ``/Applications``), and Windows's, where the owner also
dogfoods.

Matched AFTER realpath, against both the entry as written and its own realpath, so macOS's
``/etc`` → ``/private/etc`` and Linux's merged-usr ``/lib`` → ``/usr/lib`` are the same entry
rather than a hole. The Windows rows are matched case-insensitively on the posix spelling of the
resolved path, because Windows paths are case-insensitive and a drive-letter path is not
absolute on a POSIX host (see :func:`localharness.agent.verdict._system_root_matches`).

:data:`PROTECTED_PATHS_SYSTEM_EXEMPT_DEFAULT` carves the scratch directories back out."""

PROTECTED_PATHS_SYSTEM_EXEMPT_DEFAULT: tuple[str, ...] = ("/tmp", "/var/tmp")
"""Scratch directories that are NOT protected, even though one of them sits inside ``/var``.

``/tmp`` and ``/var/tmp`` are where every build, every test run and every ``mktemp`` writes
(FHS: both are for temporary files, and ``/var/tmp`` is the one that survives a reboot). Leaving
``/var/tmp`` inside the ``/var`` entry above would make an ordinary scratch write an ungrantable
prompt, which is the fatigue this release exists to remove. ``/tmp`` needs no carve-out on a
stock Linux — it is not under any entry above — and is listed anyway because on a host where it
is a symlink into one, the honest answer is still "scratch".

Deliberately NOT config-settable, in either layer: every other rule set here can be TIGHTENED
from a project layer, and this is the one list where adding an entry removes protection."""

TARGET_SCOPED_DESTRUCTIVE_VERBS: frozenset[str] = frozenset({
    "rm", "rmdir", "chmod", "chown", "chgrp", "truncate",
    "find",
    "Remove-Item", "ri", "del", "erase", "rd",
})
"""Destructive verbs whose danger is ENTIRELY where they point (owner ruling 2026-09-11).

``rm -rf build`` inside your own project is routine — it is what a build script does — and
``rm -rf ~/Documents`` is not. Nothing about the verb separates them; only the target does. So
``auto`` resolves these verbs' operands (:attr:`ShellSegment.destructive_targets`) and allows
the command when every one of them lands inside the workspace boundary and none is protected,
and asks otherwise: outside the boundary, protected, or unresolvable.

Every OTHER member of :data:`DESTRUCTIVE_SIGNATURES_DEFAULT` is irreversible regardless of
target and keeps asking in ``auto``: ``sudo``/``su``/``doas`` (the target is the whole machine),
pipe-to-shell (the target is code nobody has read), ``git push --force``/``--delete``,
``git reset --hard``, ``git clean -f``, ``git checkout --``/``git restore``, ``git stash
drop``/``clear``, ``git branch -D``, ``git filter-branch``, ``git reflog expire``,
``git gc --prune`` (each destroys work that is inside the project and still unrecoverable),
``dd``, ``mkfs``, ``format``/``diskpart`` (a device, not a path), and the docker verbs that run
or destroy containers.

``find`` is in the set for its ``-delete`` spelling only — a plain ``find`` is read-only and
never reaches the destructive branch. ``shred`` is in it despite overwriting irrecoverably: so
does ``rm``, and the same operand rule tells them apart. The Windows delete verbs are the
spellings of the same operation on the other shell (:data:`WINDOWS_DESTRUCTIVE_FLAG_VERBS`).

Deliberately NOT config-settable: adding a verb here LOOSENS ``auto``."""

UNPARSED_SHELL_SIGNATURE = "__lh_unparsed_shell__"
"""The signature of the segment the classifier adds when a command's quoting does not balance.

The text was cut short by a quote, a backtick or a substitution that never closes, so the
classifier cannot tell where the commands in it begin and end: a stray apostrophe in a comment, or a
construct it mis-reads, would otherwise swallow the commands after it into one quoted word. Bash
itself refuses such a line, so asking costs nothing real. The segment is destructive and ``auto``
asks about it (:func:`~localharness.agent.verdict._auto_blacklisted`), so no mode runs the text
unexamined."""

DOTTED_VARIANT_SEPARATOR = "."
"""How a command family spells its variants: ``mkfs`` is a dispatcher and the thing anybody
actually runs is ``mkfs.ext4``, ``mkfs.xfs``, ``mkfs.vfat`` (mkfs(8): "mkfs.<fstype>").

The destructive sets name the FAMILY, and without this the entry matched only the bare
dispatcher — which nobody types — so every real invocation of the one command in the set that
makes a filesystem was classified as an unfamiliar, grantable command. Restricted to a dotted
suffix on an entry that is already a bare name, so it can never widen a flagged entry like
``rm -rf`` or a subcommand entry like ``git push --force``."""

AUTO_IRREVERSIBLE_SIGNATURES: frozenset[str] = PRIVILEGE_AND_EXEC_WRAPPERS | frozenset({
    "sudo", "su", "doas",
    "dd", "mkfs", "shred", "format", "diskpart",
    "git push --force", "git push --delete", "git reset --hard", "git clean -f",
})
"""The commands ``auto`` asks about wherever they point (owner ruling 2026-09-11: "only hard
blacklists for git and rm and shit like that, and even then very minimal").

Matched on the canonical signature, so ``git push -f`` and ``git push --force-with-lease`` are
the one ``git push --force`` entry and ``git push origin :branch`` is the one
``git push --delete`` entry (the classifier canonicalizes both).

Why each is here and not merely "destructive": ``sudo``/``su``/``doas`` put the command outside
the boundary by definition — the target is the machine. ``dd``, ``mkfs``, ``format`` and
``diskpart`` write DEVICES, which no path check covers, and ``shred`` overwrites so that the
file is gone even from a backup of the block. The four git entries destroy work that no later
command can recover: a force-push and a delete-push rewrite what other people have already
pulled, ``git reset --hard`` and ``git clean -f`` throw away uncommitted work with no reflog
entry to walk back to.

What is deliberately NOT here, though the fuller
:data:`DESTRUCTIVE_SIGNATURES_DEFAULT` that ``guarded`` uses still carries it: every docker verb
(the shipped ``permissions.deny_patterns`` already hard-denies ``docker stop``/``kill``/``rm``/
``compose down``, which is a tier above asking), ``git branch -D``/``-d``, ``git stash
drop``/``clear``, ``git checkout --``/``git restore``, ``git reflog expire``,
``git gc --prune``, ``git filter-branch``, ``git worktree remove --force``,
``git submodule deinit --force``, ``git remote set-url``, and ``git config`` writes to a key git
later executes. Each of those is recoverable, rare, or already covered — and each of them
stopped the owner mid-task in the v0.14.0 dogfood. They keep their classification so ``guarded``
is unchanged; ``auto`` does not ask about them."""

AUTO_PROTECTED_PATHS_WORKSPACE: tuple[str, ...] = (".git",)
"""The in-project protected names ``auto`` keeps, out of
:data:`PROTECTED_PATHS_WORKSPACE_DEFAULT` (owner ruling 2026-09-11).

``.git`` because a write under it re-points what the next ordinary git command executes
(``.git/hooks/*``, ``.git/config``). ``.env``/``.env.*``, ``*.pem``, ``*.key``, ``id_rsa*`` and
``id_ed25519*`` are dropped: writing your own project's ``.env`` is ordinary work, the real key
material lives under ``~/.ssh`` and the other home entries, and those stay protected in every
mode. ``guarded`` keeps the full set.

``.localharness`` is absent from BOTH sets now, not just this one: its few behaviour-deciding
files are named by :data:`PROTECTED_CONFIG_DIR_ENTRIES`, which applies in every mode."""


@dataclass(frozen=True)
class AutoBlacklist:
    """The ONE curated structure that decides what ``auto`` still asks about.

    Owner ruling 2026-09-11: "default to auto mode so that it asks to trust the workspace, and
    allows anything except a dangerous blacklist that we can explore rather than building out a
    whitelist", refined to "only hard blacklists for git and rm and shit like that, and even then
    very minimal". Kept apart from the fuller rule sets ``guarded`` uses so the two can be curated
    independently: ``guarded``'s job is to ask about anything it has not seen, ``auto``'s is to
    ask about the handful of things that cannot be undone.

    ``localharness ask-rate --mode auto`` reports which of these entries actually fired over a
    corpus, which is how the list gets shorter over time rather than longer.

    Not in it, and therefore silent in ``auto``: every interpreter, ``python_exec``, ``agent``,
    every MCP and plugin tool, every network call, and every write to a path this does not name.
    Two tiers still run ahead of it and are unaffected: the config ``deny_patterns`` (a DENY, the
    owner's own list) and a recorded :class:`Refusal`.
    """

    target_scoped_verbs: frozenset[str] = TARGET_SCOPED_DESTRUCTIVE_VERBS
    """Asks only when a target is outside the boundary, protected, or unresolvable."""

    irreversible_signatures: frozenset[str] = AUTO_IRREVERSIBLE_SIGNATURES
    """Asks wherever it points."""

    protected_paths_workspace: tuple[str, ...] = AUTO_PROTECTED_PATHS_WORKSPACE
    """The in-project protected names; the home and system sets apply in full."""

    pipe_to_shell: bool = True
    """``curl … | sh`` and its PowerShell twin: the code being run has not been read by anyone,
    so there is no target to check and no signature that means anything
    (:data:`PIPE_TO_SHELL_SOURCES_DEFAULT`, :data:`PIPE_TO_SHELL_SINKS_DEFAULT`)."""


AUTO_BLACKLIST = AutoBlacklist()
"""The shipped blacklist. One value, so a change is one diff and one review."""


@dataclass(frozen=True)
class GateSettings:
    """Every tunable of the gate, with the PRD defaults. Built from ``permissions.ask`` (A3)."""

    read_only_signatures: frozenset[str] = READ_ONLY_SIGNATURES_DEFAULT
    destructive_signatures: frozenset[str] = DESTRUCTIVE_SIGNATURES_DEFAULT
    destructive_flag_verbs: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DESTRUCTIVE_FLAG_VERBS_DEFAULT)
    )
    pipe_to_shell_sources: frozenset[str] = PIPE_TO_SHELL_SOURCES_DEFAULT
    pipe_to_shell_sinks: frozenset[str] = PIPE_TO_SHELL_SINKS_DEFAULT
    interpreter_commands: frozenset[str] = INTERPRETER_COMMANDS_DEFAULT
    inline_code_flags: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(INLINE_CODE_FLAGS_DEFAULT)
    )
    inline_by_nature: frozenset[str] = INLINE_BY_NATURE_DEFAULT
    source_commands: frozenset[str] = SOURCE_COMMANDS_DEFAULT
    git_config_dangerous_keys: tuple[str, ...] = GIT_CONFIG_DANGEROUS_KEYS_DEFAULT
    exec_redirect_env_vars: tuple[str, ...] = EXEC_REDIRECT_ENV_VARS_DEFAULT
    wrapper_commands: frozenset[str] = WRAPPER_COMMANDS_DEFAULT
    dropped_commands: frozenset[str] = DROPPED_COMMANDS_DEFAULT
    subcommand_tools: frozenset[str] = SUBCOMMAND_TOOLS_DEFAULT
    payload_commands: frozenset[str] = PAYLOAD_COMMANDS_DEFAULT
    write_shaped_commands: frozenset[str] = WRITE_SHAPED_COMMANDS_DEFAULT
    protected_paths_home: tuple[str, ...] = PROTECTED_PATHS_HOME_DEFAULT
    protected_paths_workspace: tuple[str, ...] = PROTECTED_PATHS_WORKSPACE_DEFAULT
    secret_paths_home: tuple[str, ...] = SECRET_PATHS_HOME_DEFAULT
    secret_paths_workspace: tuple[str, ...] = SECRET_PATHS_WORKSPACE_DEFAULT
    protected_config_dir_entries: tuple[str, ...] = PROTECTED_CONFIG_DIR_ENTRIES
    protected_paths_system: tuple[str, ...] = PROTECTED_PATHS_SYSTEM_DEFAULT
    protected_paths_system_exempt: tuple[str, ...] = PROTECTED_PATHS_SYSTEM_EXEMPT_DEFAULT
    """Not reachable from ``AskConfig``: see the constant's docstring."""
    target_scoped_destructive_verbs: frozenset[str] = TARGET_SCOPED_DESTRUCTIVE_VERBS
    """Not reachable from ``AskConfig``: see the constant's docstring."""
    auto_blacklist: AutoBlacklist = AUTO_BLACKLIST
    """The ``auto`` blacklist. Not reachable from ``AskConfig``: every field of it either
    LOOSENS the mode when extended (the two signature sets) or is the one list that decides
    whether the default mode is safe at all — and config travels with a repo (PRD §3.3)."""
    mcp_trusted_servers: frozenset[str] = frozenset()
    """PRD §3.1: a whole MCP server whose tools skip the once-per-tool ask."""
    ask_network_hosts: bool = False
    """PRD §3.1 choice 1 / owner ruling §9.4: network reads are silent by default."""
    ask_timeout_s: float | None = None
    """PRD §3.5: None derives the wait from the tool timeout at the call site."""
