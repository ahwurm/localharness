"""All 38 LocalHarness event models, BudgetSpec, AnyEvent union, EVENT_TYPE_MAP, deserialize_event.

event_type field values are PascalCase matching the Python class name: the bus keys subscriptions
and delivery by the class name, and deserialize_event resolves a logged line through EVENT_TYPE_MAP
by that same name, so the two must agree.

Events are immutable (frozen=True). Use model_copy(update={...}) to create modified instances.

ArtifactRef also lives here, with the one artifact-id shape and the table of kinds: a typed
reference to a file a plugin produced — not an event.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from localharness.agent.gate_types import DecisionKind, PendingCall
from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS

from .types import AgentID, DivisionID, EventSeq, OrgID, SessionID, ToolCallID  # noqa: F401

ARTIFACT_ID_RE = re.compile(r"art-\d{8}-\d{6}-[0-9a-f]{6}", re.ASCII)
"""The ONE shape of an artifact id (PAPI-10). Core mints every id (core/artifacts.mint_artifact_id)
and every consumer fullmatches before touching a filesystem, so an id can never carry a path, a
glob or markup. A plugin cannot substitute its own pattern. re.ASCII keeps the digit class to 0-9;
Python's default would also accept other scripts' digits."""

TYPES: dict[str, tuple[str, str]] = {
    "image/png": ("image", ".png"), "image/jpeg": ("image", ".jpg"), "image/webp": ("image", ".webp"),
    "text/plain": ("file", ".txt"), "text/csv": ("file", ".csv"), "text/markdown": ("file", ".md"),
}
"""The one artifact allowlist: media type -> (kind, suffix)."""


class ArtifactRef(BaseModel):
    """A typed reference to one stored file; `plugin` and `id` reach the phone's artifact URL."""

    model_config = ConfigDict(frozen=True)
    plugin: str
    kind: Literal["image", "file"]
    id: str
    mime: str
    size: Optional[int] = None
    digest: Optional[str] = None

    @field_validator("id")
    @classmethod
    def _minted_shape(cls, value: str) -> str:
        if not ARTIFACT_ID_RE.fullmatch(value):
            raise ValueError(f"artifact id {value!r} is not a core-minted id")
        return value

    @field_validator("plugin")
    @classmethod
    def _plugin_name(cls, value: str) -> str:
        # Imported here, not at module top: the one name rule lives in the plugin API, and this
        # module is imported by nearly everything, so it takes no module-level edge onto it.
        from localharness.plugins.api import PLUGIN_NAME_RE

        if not PLUGIN_NAME_RE.fullmatch(value):
            raise ValueError(f"artifact plugin {value!r} is not a plugin name")
        return value

    @model_validator(mode="after")
    def _a_row_of_the_table(self) -> "ArtifactRef":
        if TYPES.get(self.mime, ("",))[0] != self.kind:
            raise ValueError(f"artifact {self.kind!r} of type {self.mime!r} is not a row of TYPES")
        return self


class BaseEvent(BaseModel):
    """Base class for all LocalHarness events. Immutable — use model_copy() to set seq."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    seq: Optional[EventSeq] = Field(default=None)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    agent_id: Optional[AgentID] = Field(default=None)
    session_id: Optional[SessionID] = Field(default=None)
    parent_id: Optional[str] = Field(default=None)


class SystemReady(BaseEvent):
    """Published once when the harness is fully initialized."""

    event_type: str = "SystemReady"
    config_path: str
    provider_base_url: str
    provider_type: Literal["ollama", "vllm", "llama_cpp", "lm_studio", "unknown"]
    detected_models: list[str]


class AgentCreated(BaseEvent):
    """Published when a new agent config is written to disk."""

    event_type: str = "AgentCreated"
    agent_id: AgentID
    config_path: str
    division_id: Optional[DivisionID] = None


class AgentDeleted(BaseEvent):
    """Published when an agent config is removed."""

    event_type: str = "AgentDeleted"
    agent_id: AgentID
    config_path: str


class BudgetSpec(BaseModel):
    """Budget constraints for one agent execution session."""

    model_config = ConfigDict(frozen=True)

    max_actions: int = 100
    max_duration_minutes: float = 30.0
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    kill_file_path: Optional[str] = None


class TurnStarted(BaseEvent):
    """Published at the beginning of each run_turn() call."""

    event_type: str = "TurnStarted"
    agent_id: AgentID
    session_id: SessionID
    task_summary: str
    budget: BudgetSpec
    disposable: bool = False


class TurnCompleted(BaseEvent):
    """Published when run_turn() exits normally."""

    event_type: str = "TurnCompleted"
    agent_id: AgentID
    session_id: SessionID
    iterations: int
    duration_seconds: float
    elapsed_tokens: int
    summary: str
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_estimated: bool = False
    # Ground truth for "which tools did the model actually see this turn": the exact names
    # resolved at the dispatch seam (loop.py), recorded so a which-tools dispute is settled by
    # the session log, not by reconstruction (born 2026-09-29, live). None = not recorded
    # (old lines, or a turn that failed before resolution). Additive/default-None.
    tool_names: Optional[list[str]] = None


TurnFailReason = Literal[
    "budget_exceeded", "stuck_detected", "kill_file", "llm_error", "server_unavailable", "internal_error"
]


class TurnFailed(BaseEvent):
    """Published when run_turn() exits due to an error or limit."""

    event_type: str = "TurnFailed"
    agent_id: AgentID
    session_id: SessionID
    reason: TurnFailReason
    detail: str
    iterations: int
    duration_seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_estimated: bool = False
    # Same instrument as TurnCompleted.tool_names; None on the wrapper arms that fail before
    # the turn ever resolved a toolset — an honest "not recorded", never a guessed list.
    tool_names: Optional[list[str]] = None


class UserMessage(BaseEvent):
    """Published by a channel adapter when the user sends input."""

    event_type: str = "UserMessage"
    content: str
    channel: str
    attachments: list[str] = Field(default_factory=list)


class TaskRequest(BaseEvent):
    """Published by the orchestrator to dispatch a task to a specific agent."""

    event_type: str = "TaskRequest"
    agent_id: AgentID
    session_id: SessionID
    task: str
    budget: BudgetSpec


class TaskComplete(BaseEvent):
    """Published by the agent loop when the task finishes."""

    event_type: str = "TaskComplete"
    agent_id: AgentID
    session_id: SessionID
    success: bool
    summary: str
    duration_seconds: float
    iterations: int
    verdict: Optional[Literal["pass", "blocked", "unreviewed"]] = Field(
        default=None, description="The reply panel's verdict on this reply; None when no panel ran."
    )
    stage: Optional[str] = Field(default=None, description="The task stage a verdict belongs to; None at the reply seam.")
    step: Optional[int] = Field(default=None, description="The task step a verdict belongs to; None at the reply seam.")
    finding: str = Field(
        default="",
        description="The first blocker when blocked; why the reply went unchecked when unreviewed, empty when "
                    "the person's own stop caused it; one line, a leading ◆ neutralised, at most Caps.FINDING characters.",
    )
    blockers: int = Field(default=0, description="Blockers the reply panel found; 0 at a task unit or with no panel.")
    notes: int = Field(default=0, description="Warnings and notes the reply panel found; 0 at a task unit or with no panel.")
    ending: Optional[Literal["fixed", "asked", "unread"]] = Field(
        default=None,
        description="How a reviewed reply ended: fixed, a check passed after a fix; asked, the root asked the person; "
                    "unread, a fix's check did not come back, so the check before it stands; None otherwise.",
    )
    scratch_files: tuple[str, ...] = Field(
        default=(), description="Scratch files this reply names that the turn made, relative to the scratch folder; empty with no scratch."
    )
    kept: tuple[str, ...] = Field(
        default=(), description="Files a private session wrote that stay on disk after it ends, project-relative where possible; empty otherwise."
    )


class Action(BaseEvent):
    """Represents agent intent: something the agent wants to do."""

    event_type: str = "Action"
    agent_id: AgentID
    session_id: SessionID
    action_type: str
    content: Optional[str] = None
    # True when this iteration's llm_response ALSO emitted tool calls — the content is
    # interstitial narration (tools follow), not the final answer. Additive/default-False so
    # every existing construction + old JSONL line stays valid. The terminal renders narration
    # only for these; a tool-less llm_response is the final answer (rendered via TaskComplete)
    # and must never be echoed as narration (double-print).
    has_tool_calls: bool = False
    # Why an llm_response looks the way it does. finish_reason "length" with empty content
    # and no tool calls == the whole output budget went to hidden reasoning (observed live:
    # two 3-minute empty replies, and the ledger could not say why). reasoning_chars is the
    # size of the reasoning_content the server returned, 0 when it sent none. Optional so
    # every existing construction and old JSONL line stays valid.
    finish_reason: Optional[str] = None
    reasoning_chars: Optional[int] = None
    # The max_tokens this llm_response was requested with (the loop's dynamic per-call cap);
    # None when the client's configured cap was used unchanged.
    output_cap: Optional[int] = None
    # Which model answered, what the provider reported it cost, and how long the call took.
    # Additive/default-None so every existing construction and old JSONL line stays valid. The
    # token counts live on the llm_response row only (a tool_call row carries None), so summing
    # a history file counts each response once.
    model: Optional[str] = Field(
        None, description="The model name the request went to (None when the client names none)."
    )
    prompt_tokens: Optional[int] = Field(
        None,
        description=(
            "Provider-reported prompt tokens of this response; None when the provider reported "
            "none, and on tool_call rows so one response's usage is counted once."
        ),
    )
    completion_tokens: Optional[int] = Field(
        None,
        description=(
            "Provider-reported completion tokens of this response; None when the provider "
            "reported none, and on tool_call rows so one response's usage is counted once."
        ),
    )
    latency_ms: Optional[int] = Field(
        None, description="Wall time of the completion call that produced the response, in ms."
    )
    tool_call_id: Optional[ToolCallID] = None
    tool_name: Optional[str] = None
    tool_params: Optional[dict[str, Any]] = None
    risk_level: Optional[Literal["low", "medium", "high"]] = None
    signature: Optional[str] = None


DelegationStatus = Literal["completed", "stuck", "budget_exhausted", "killed", "error", "failed"]
DELEGATION_WORDS: dict[DelegationStatus, str] = {
    "completed": "completed", "stuck": "it kept repeating a call", "budget_exhausted": "out of budget",
    "killed": "kill file", "error": "it errored", "failed": "no tool calls",
}


class Observation(BaseEvent):
    """Represents the result of executing an action."""

    event_type: str = "Observation"
    agent_id: AgentID
    session_id: SessionID
    observation_type: str
    tool_call_id: Optional[ToolCallID] = None
    tool_name: Optional[str] = None
    output: Optional[str] = None
    truncated: bool = False
    # Real pre-cap size of the result (#133), when the producer knows it. None = unknown
    # (old ledger lines, or a tool that flagged truncation without measuring the original);
    # consumers fall back to len(output). Additive/default-None: every existing construction
    # and every replayed JSONL line stays valid.
    original_length: Optional[int] = None
    error: Optional[str] = None
    staged: bool = False  # the refusal parked the call for a human
    exit_code: Optional[int] = None
    # v4 (channels/mobile/protocol.py): the first file this call stored, from core's own record of the
    # call; nothing a tool puts in its result can name one. The page builds
    # /api/artifacts/<plugin>/<id> from it and never from output text. Additive/default-None: every replayed JSONL line stays valid; an older
    # line carrying the unreleased v2 image field loads (unknown keys are ignored) and shows no picture.
    artifact: Optional[ArtifactRef] = None
    delegation_artifacts: tuple[ArtifactRef, ...] = ()
    # How a delegated child's run ended: the runtime's status, never its text, and only for the core delegate tool.
    delegation_status: Optional[DelegationStatus] = None


class DelegationRequest(BaseEvent):
    """Published by the orchestrator to delegate a sub-task to another agent."""

    event_type: str = "DelegationRequest"
    requesting_agent_id: AgentID
    target_agent_id: AgentID
    session_id: SessionID
    task_file: str
    budget: BudgetSpec


class DelegationResult(BaseEvent):
    """Published by the delegated agent when it completes its sub-task."""

    event_type: str = "DelegationResult"
    requesting_agent_id: AgentID
    target_agent_id: AgentID
    session_id: SessionID
    success: bool
    summary: str


class Escalation(BaseEvent):
    """Published when an agent cannot proceed and requires orchestrator intervention."""

    event_type: str = "Escalation"
    agent_id: AgentID
    session_id: SessionID
    reason: str
    detail: str
    stuck_signature: Optional[str] = None
    iteration_at_escalation: int


class PermissionAsked(BaseEvent):
    """Published when the gate stops a tool call and puts the question to a human (PRD §3.6).

    Rides the same trace files as Action/Observation, which is the whole point: the ask rate —
    prompts per session, SLO median 0 — is then measurable from traces already on disk, with no
    extra instrumentation, and the replay script becomes the regression tool for any classifier
    change. Prompt fatigue is itself a security failure (rubber-stamping), so the rate is a
    first-class metric rather than a log line.

    `key` is the grant key the answer would be remembered under, and is None for the ungrantable
    classes (shell-destructive, protected-path, no-boundary), which ask every time.
    """

    event_type: str = "PermissionAsked"
    agent_id: AgentID
    session_id: SessionID
    tool_name: str
    klass: str
    """The AskClass (PRD §3.1). Spelled `klass` because `class` is a keyword."""
    key: Optional[str] = None
    channel: str


class PermissionStaged(BaseEvent):
    """Published when `auto` PARKS a blocked call for a human instead of asking (2026-09-12).

    The staged twin of PermissionAsked, and the only way a channel learns that something is owed:
    the agent loop holds no channel handle — it surfaces a denial by writing
    `DENIED_OBSERVATION_PREFIX` onto the Observation and letting each channel match it — so a
    notice that is ABOUT the queue rather than about one tool result has to travel on its own
    event. A channel subscribes to this and renders `ChannelAdapter.send_pending_notice`.

    Its resolution is an ordinary PermissionResolved carrying `allow_once` or `reject_once`,
    published whenever the human answers — which may be turns later, or never. `total` is the
    size of the queue at the moment of staging, so the notice can say "3 pending" without the
    renderer holding a copy of the gate's state.

    Deliberately NOT a PermissionAsked: nobody was asked. `localharness ask-rate` counts prompts
    a human was actually stopped by, and folding a staged call into that number would report
    interruptions that never happened.
    """

    event_type: str = "PermissionStaged"
    agent_id: AgentID
    session_id: SessionID
    pending: PendingCall
    """The parked call itself (`agent/gate_types.PendingCall`) — id, request, one-line rendering,
    who asked, when."""
    total: int
    """How many calls are waiting on a human, this one included."""
    channel: str


CANCELLED_RESOLUTION = "cancelled"
"""The resolution of an ask nobody ever answered because the turn itself went away.

Not a DecisionKind: no human chose it and the gate did not fall back to one — the awaiting task
was cancelled (Ctrl-C, a channel shutting down, a turn timeout). It exists so every
PermissionAsked has a PermissionResolved. Without it a cancelled prompt left the pair open
forever, which reads in a trace exactly like a prompt still waiting for an answer, and silently
inflates the ask-latency and unanswered-prompt numbers PRD §3.6 measures.

A renderer should treat it as "not allowed": the call did not run."""

ResolutionKind = Union[DecisionKind, Literal["cancelled"]]
"""How a PermissionAsked ended: one of the four DecisionKinds, or CANCELLED_RESOLUTION."""


class PermissionResolved(BaseEvent):
    """Published when the human's answer arrives, the wait runs out, or the turn is cancelled
    (PRD §3.6).

    Paired with PermissionAsked by (session_id, tool_name, klass, key). `decision` is a
    DecisionKind (`agent/gate_types.py`): allow_once / allow_always / reject_once /
    reject_always — the four ACP PermissionOptionKind values every channel maps its UI onto —
    or `cancelled` (CANCELLED_RESOLUTION) when nobody got to answer.
    A timeout resolves as `reject_once` (fail closed, PRD §3.5), so timeout-denies are countable
    as their own guardrail alongside reject_always, whose rise means the classifier is asking
    about the wrong things.

    `wrote_grant` records whether the answer became durable state in the global grant store —
    the difference between a prompt that will recur and one that will not.
    """

    event_type: str = "PermissionResolved"
    agent_id: AgentID
    session_id: SessionID
    tool_name: str
    klass: str
    key: Optional[str] = None
    decision: ResolutionKind
    latency_ms: Optional[int] = None
    """Wall time from the ask to the answer. None when nothing was awaited."""
    wrote_grant: bool = False
    pending_id: Optional[int] = None
    """The parked decision this answer closes (`PermissionGate.pending`), when the call was
    staged in auto mode rather than asked. Two parked calls of the same tool and class (two
    `rm -rf` targets) share every pairing field above, so a channel annotating the right
    notice needs the id, not the class."""


PENDING_APPROVED_NUDGE = (
    "Human approved pending #{id} ({rendering}). Run it now if it is still useful, then continue."
)
PENDING_DENIED_NUDGE = "Human declined pending #{id} ({rendering}); do not retry it."
"""What the MODEL hears when a parked call is answered, from any channel.

One home for both sentences because three surfaces say them (the REPL for the terminal and
Discord, the ACP channel for Zed) and `channels` may not import `cli` or `agent`. "If it is still
useful": by the time a human answers, the model may already have worked around the step, and an
approval is a one-shot pass on that exact call, not an order to run it."""


class ConversationCleared(BaseEvent):
    """Published when /clear empties the conversation; the session id is kept."""

    event_type: str = "ConversationCleared"
    agent_id: AgentID
    session_id: SessionID


class Heartbeat(BaseEvent):
    """Published periodically by each running agent."""

    event_type: str = "Heartbeat"
    agent_id: AgentID
    session_id: SessionID
    iteration: int
    context_utilization_pct: float
    last_tool: Optional[str] = None


class ProviderLost(BaseEvent):
    """Published once per server death when a reconnect wait outlasts the visibility threshold.

    Channels show the bound ("model server unreachable — waiting up to Ns") so a person watching
    a stalled turn knows the harness is waiting for the model server rather than hung. A child
    loop may publish it (it carries parent_id) and no channel filters on that. `detail` is the
    publisher's redacted error text; the event never carries a key or URL credentials, and the
    channel text never includes `detail`.
    """

    event_type: str = "ProviderLost"
    agent_id: AgentID
    session_id: SessionID
    detail: str
    wait_seconds: float


InstructionsCause = Literal[
    "start", "adopted", "harness_written", "shadowed", "too_large", "refused"
]


@dataclass(frozen=True)
class InstructionsNotice:
    """What the project-instructions handle hands the loop when a status line is owed.

    Built by the handle (config.project_records), published by the loop as `InstructionsChanged`;
    `core` is the one package both `config` and `agent` import, so the shape lives here. It
    carries the file's name, resolved path, size and state and the rendered line, never the
    file's bytes. It is not a `BaseEvent` and not in `EVENT_TYPE_MAP`.
    """

    cause: InstructionsCause
    name: str
    path: str
    size: int
    state: str
    shadowed: str | None
    reason: str | None
    text: str


class InstructionsChanged(BaseEvent):
    """A project instructions file was used, changed, dropped or refused.

    `text` is the rendered status line. The event carries the file's name, resolved path, size,
    state and cause, never the file's bytes. A child loop may publish it (it carries parent_id)
    and no channel filters on that.
    """

    event_type: str = "InstructionsChanged"
    agent_id: AgentID
    session_id: SessionID
    path: str
    name: str
    size: int
    state: str
    cause: InstructionsCause
    shadowed: Optional[str] = None
    text: str


class NarrowingNotice(BaseEvent):
    """A dispatch-time narrowing of a project value that the start did not show.

    `text` already names the global file that would accept the value, so a channel renders it as
    is. A child loop may publish it and no channel filters on that.
    """

    event_type: str = "NarrowingNotice"
    agent_id: AgentID
    session_id: SessionID
    key: str
    file: str
    accept_file: str
    text: str


class CompactionTriggered(BaseEvent):
    """Published by ContextManager.build_messages when CompactionPipeline modifies messages.

    SCEN-event-counts derives `compaction_triggered` per scenario by counting these events.
    pre_usage_fraction = TokenBudget.usage_fraction BEFORE compaction ran.
    post_usage_fraction = TokenBudget.usage_fraction AFTER compaction ran.
    Both are denominated against TokenBudget.effective_limit — the window MINUS the shared
    reply reserve — so a value above 1.0 means the request overran the usable budget.
    stages_modified lists CompactionStage subclass names that returned modified=True
    (for diagnostic visibility — not currently surfaced through the pipeline; use empty
    list for now and revisit if stage-level granularity is needed).
    """

    event_type: str = "CompactionTriggered"
    agent_id: AgentID
    session_id: SessionID
    iteration: int
    pre_usage_fraction: float
    post_usage_fraction: float
    stages_modified: list[str] = Field(default_factory=list)


class ScenarioCompleted(BaseEvent):
    """Published by the bench runner when a scenario run finishes (success or fail).

    Carries the standardized SCEN-02 metric payload aggregated from event subscriptions
    across one scenario run. Latency semantics:
      - latency_ttft: prompt-submit -> first user-visible token (user-friction, regression-gated).
        NOTE: when provider streaming is non-functional (current native mode), this equals
        latency_total -- see Phase 11 known limitation.
      - latency_total: prompt-submit -> final response (user-friction, regression-gated).
      - internal_latencies: dict of internal latency buckets (model_gen, tool_exec, mcp), info-only.
    """

    event_type: str = "ScenarioCompleted"
    scenario_name: str
    model: str
    success: bool
    latency_ttft: float
    latency_total: float
    tokens_in: int
    tokens_out: int
    iterations: int
    parse_failures: int
    stuck_recoveries: int
    tool_call_count: int
    internal_latencies: dict[str, float] = Field(default_factory=dict)
    tokens_estimated: bool = False


class ParseFailed(BaseEvent):
    """Published by the agent loop when a tool-call parse attempt fails and parse_retries is bumped.

    SCEN-02 derives `parse_failures` per scenario by counting these events for the run's session.
    """

    event_type: str = "ParseFailed"
    agent_id: AgentID
    session_id: SessionID
    iteration: int
    parse_retry_count: int  # session.parse_retries value AT emission (after increment)
    raw_content_preview: str  # first 200 chars of the unparseable assistant content


class StuckRecovered(BaseEvent):
    """Published on a call's first repeat of a result the model still holds."""

    event_type: str = "StuckRecovered"
    agent_id: AgentID
    session_id: SessionID
    iteration: int
    stuck_signature: str


class InputRouted(BaseEvent):
    """Published for every type-anytime input-box routing decision (nudge vs queue).

    Lands in the session ledger (audit.jsonl / bus-events.jsonl) as dogfood tuning data:
    which tier decided (force | tier1 | tier2), the rule name or reason, and a short preview
    of the typed message. Display-only telemetry — the decision itself is acted on inline."""

    event_type: str = "InputRouted"
    decision: Literal["nudge", "queue"]
    tier: Literal["force", "tier1", "tier2"]
    rule_or_reason: str
    text_preview: str = ""


class ComponentMutated(BaseEvent):
    """Published by `localharness components set`, the Phase 17 experiment runner,
    and the Phase 18 autoresearch adoption write.

    Records every component-registry mutation. Persisted to audit.jsonl via the
    standard EventBus path. Phase 15 SQLite archive may query this stream for
    raw mutation history.

    actor='orchestrator' is the autoresearch loop's adoption write to the LIVE
    project-local overlay (layer='user'), distinct from actor='experiment' (the
    gate's throwaway worktree overlay) and actor='cli' (a human `components set`).
    actor='channel' is a person's `/effort` on a channel (terminal, phone, Discord); `actor_detail`
    is the channel id.

    Fields are kept JSON-serializable (Any restricted to YAML-primitive types by
    coerce-on-set in the registry CLI; see Pitfall 6 in 14-RESEARCH.md).
    """

    event_type: str = "ComponentMutated"
    path: str  # dot-path: e.g. "agent.baton_gate.max_nudges"
    before_value: Any  # int|float|str|bool|list|dict|None — JSON-primitive only
    after_value: Any
    layer: Literal["user", "experiment"]  # which overlay was written
    actor: Literal["cli", "experiment", "proposer", "orchestrator", "channel"]
    actor_detail: Optional[str] = None  # proposal_id, experiment_id, etc.


class MutationArchived(BaseEvent):
    """Published by ArchiveStore.write() on every persisted mutation.

    The event bus is the source of truth; the SQLite archive is a projection.
    NB: mutation lineage uses `mutation_parent_id` (NOT BaseEvent.parent_id,
    which is event causality) to avoid overloading the field's meaning.
    """

    event_type: str = "MutationArchived"
    mutation_id: str  # the archive row id (full UUID)
    component: str  # dot-path, e.g. "agents.main.system_prompt"
    # status (free-text TEXT, no schema migration — see archive.py update_verdict):
    #   in_flight | train_rejected | holdout_rejected | promoted | superseded  (Phases 15-17)
    #   adopted | held | adoption_rejected                                     (Phase 18 AUTO-04)
    status: str
    train_score: Optional[float] = None
    holdout_score: Optional[float] = None
    p_value: Optional[float] = None
    cost: Optional[float] = None
    mutation_parent_id: Optional[str] = None  # archive lineage parent (full UUID)


class SentinelAlert(BaseEvent):
    """Non-blocking eval-sentinel alert (REP-03/04). Emitted on the EventBus + journaled +
    surfaced in `autoresearch report`. NEVER pauses/halts the loop (fire-and-forget, AUTO-04 amended)."""

    event_type: str = "SentinelAlert"
    kind: Literal["overfit", "near_duplicate", "saturation"]
    detail: str                                   # human-readable one-liner
    mutation_id: Optional[str] = None             # offending archive row (full UUID), if any
    metric_value: Optional[float] = None          # gap / similarity ratio / etc.
    threshold: Optional[float] = None
    fixtures: list[str] = Field(default_factory=list)  # saturated fixtures (kind="saturation")


class MemoryGateFired(BaseEvent):
    """Prediction-error write-gate decision (WRITE-03/06). Emitted by memory.gate.WriteGate
    on every gated auto-capture — the fork-(b) live observability surface for gate density
    and precision (fire counts per tier, watched instead of pre-measured). Fire-and-forget;
    the gate never blocks or fails the agent loop."""

    event_type: str = "MemoryGateFired"
    agent_id: AgentID
    session_id: SessionID
    tier: Literal["resolved_error", "stuck_recovered", "novelty"]
    fact_key: str
    tool_name: Optional[str] = None
    detail: str = ""  # human-readable one-liner (error preview etc.)


class ExpectationAttached(BaseEvent):
    """Harness-computed (L1 statistical-prior) expectation attached to a pending tool
    call (COLL-04, collect-only). Published by memory.predictive_gate between the loop's
    Action publish and dispatch; nothing reads it inline — it is the audit trail of what
    the harness expected at dispatch time. source='l1_priors' now; 'l3_expect_slot' is
    Phase-37 territory."""

    event_type: str = "ExpectationAttached"
    agent_id: AgentID
    session_id: SessionID
    tool_call_id: ToolCallID
    tool_name: str
    source: str = "l1_priors"
    prior_n: int = 0
    prior_error_rate: Optional[float] = None
    lat_mean_ms: Optional[float] = None
    lat_var_ms: Optional[float] = None
    size_mean: Optional[float] = None
    size_var: Optional[float] = None


class OutcomeObserved(BaseEvent):
    """The observed outcome for a previously-expected tool call (COLL-04). is_error
    derives from Observation.error IS NOT NULL (exit_code is a dead field);
    duration_ms is the Action→Observation timestamp delta (zero loop instrumentation)."""

    event_type: str = "OutcomeObserved"
    agent_id: AgentID
    session_id: SessionID
    tool_call_id: ToolCallID
    tool_name: str
    is_error: bool
    output_len: int = 0
    duration_ms: Optional[int] = None


class SurpriseScored(BaseEvent):
    """Graded surprise for one tool outcome (COLL-01 × COLL-04). Score everything,
    gate nothing: no subscriber acts on this in Phase 34; Phase 35 sets thresholds
    from the persisted distribution. quadrant per the reframe taxonomy:
    routine|surprising_failure|unsurprising_failure|quiet_surprise|cold_start."""

    event_type: str = "SurpriseScored"
    agent_id: AgentID
    session_id: SessionID
    tool_call_id: ToolCallID
    tool_name: str
    score: float
    quadrant: str
    error_surprisal: float = 0.0
    z_latency: float = 0.0
    z_size: float = 0.0


class ConsolidationStarted(BaseEvent):
    """Published by ConsolidationScheduler when a background memory pass begins (#20).

    The interactive terminal renders a quiet '· dreaming…' console.status while one is in
    flight; non-interactive channels (Discord/bench/eval) don't subscribe, so it is a no-op
    there. Fire-and-forget — a delivery fault never blocks or fails the pass."""

    event_type: str = "ConsolidationStarted"


class ConsolidationFinished(BaseEvent):
    """Published by ConsolidationScheduler when a background memory pass ends — ANY outcome
    (completed, cancelled by user activity, or crashed). Clears the terminal's '· dreaming…'
    status (#20). Fire-and-forget, same contract as ConsolidationStarted."""

    event_type: str = "ConsolidationFinished"


class TurnEndMicroPassCompleted(BaseEvent):
    """Published by ConsolidationScheduler after each turn-end micro-pass firing (#90) — the bounded
    tail-work drain (backfill-classify, discovery-candidate naming, promotion/prune, #88 bucket-
    conflict heals). An auditable ledger record of what each firing did and whether the next user
    turn cut it short. Fire-and-forget; a delivery fault never blocks the pass."""

    event_type: str = "TurnEndMicroPassCompleted"
    classified: int = 0
    named: int = 0
    promoted: int = 0
    pruned: int = 0
    bucket_conflicts_healed: int = 0
    units: int = 0
    budget_spent_s: float = 0.0
    cancelled: bool = False


class ModelSwitched(BaseEvent):
    """The session's model binding changed: which model, on which endpoint name, and how."""

    event_type: str = "ModelSwitched"
    model: str
    endpoint: str
    kind: Literal["hot", "cross", "cold"]


class AffordanceCued(BaseEvent):
    """The agent loop cued the model toward a skill."""

    event_type: str = "AffordanceCued"
    name: str
    origin: str


class SignInRead(BaseEvent):
    """One read through a sign-in: which sign-in, which agent, the grant's site host, how it ended."""

    event_type: str = "SignInRead"
    sign_in: str
    agent: str
    host: str
    outcome: Literal["ok", "lapsed", "refused-url", "in-use", "failed"]
    first_lapse: bool = False
    clicked: bool = False
    pressed: str = ""
    stopped: str = ""


AnyEvent = Union[
    SystemReady,
    AgentCreated,
    AgentDeleted,
    TurnStarted,
    TurnCompleted,
    TurnFailed,
    UserMessage,
    TaskRequest,
    TaskComplete,
    Action,
    Observation,
    DelegationRequest,
    DelegationResult,
    Escalation,
    PermissionAsked,
    PermissionStaged,
    PermissionResolved,
    Heartbeat,
    ConversationCleared,
    ProviderLost,
    InstructionsChanged,
    NarrowingNotice,
    CompactionTriggered,
    ScenarioCompleted,
    ParseFailed,
    StuckRecovered,
    InputRouted,
    ComponentMutated,
    MutationArchived,
    SentinelAlert,
    MemoryGateFired,
    ExpectationAttached,
    OutcomeObserved,
    SurpriseScored,
    ConsolidationStarted,
    ConsolidationFinished,
    TurnEndMicroPassCompleted,
    ModelSwitched,
    AffordanceCued,
    SignInRead,
]

EVENT_TYPE_MAP: dict[str, type[BaseEvent]] = {
    "SystemReady": SystemReady,
    "AgentCreated": AgentCreated,
    "AgentDeleted": AgentDeleted,
    "TurnStarted": TurnStarted,
    "TurnCompleted": TurnCompleted,
    "TurnFailed": TurnFailed,
    "UserMessage": UserMessage,
    "TaskRequest": TaskRequest,
    "TaskComplete": TaskComplete,
    "Action": Action,
    "Observation": Observation,
    "DelegationRequest": DelegationRequest,
    "DelegationResult": DelegationResult,
    "Escalation": Escalation,
    "PermissionAsked": PermissionAsked,
    "PermissionStaged": PermissionStaged,
    "PermissionResolved": PermissionResolved,
    "Heartbeat": Heartbeat,
    "ConversationCleared": ConversationCleared,
    "ProviderLost": ProviderLost,
    "InstructionsChanged": InstructionsChanged,
    "NarrowingNotice": NarrowingNotice,
    "CompactionTriggered": CompactionTriggered,
    "ScenarioCompleted": ScenarioCompleted,
    "ParseFailed": ParseFailed,
    "StuckRecovered": StuckRecovered,
    "InputRouted": InputRouted,
    "ComponentMutated": ComponentMutated,
    "MutationArchived": MutationArchived,
    "SentinelAlert": SentinelAlert,
    "MemoryGateFired": MemoryGateFired,
    "ExpectationAttached": ExpectationAttached,
    "OutcomeObserved": OutcomeObserved,
    "SurpriseScored": SurpriseScored,
    "ConsolidationStarted": ConsolidationStarted,
    "ConsolidationFinished": ConsolidationFinished,
    "TurnEndMicroPassCompleted": TurnEndMicroPassCompleted,
    "ModelSwitched": ModelSwitched,
    "AffordanceCued": AffordanceCued,
    "SignInRead": SignInRead,
}


def deserialize_event(line: str) -> AnyEvent:
    """Deserialize one JSONL line into the correct event type."""
    data = json.loads(line)
    event_type = data.get("event_type")
    model_class = EVENT_TYPE_MAP.get(event_type)
    if model_class is None:
        raise ValueError(f"Unknown event_type: {event_type!r}")
    return model_class.model_validate(data)
