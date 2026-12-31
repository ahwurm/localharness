"""ContextManager: build_messages with repair_tool_pairing boundary guard."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import re
import time
import urllib.request
import warnings
from collections import OrderedDict
from collections.abc import Callable, Collection
from dataclasses import dataclass
from itertools import islice, takewhile
from pathlib import Path
from typing import Any, Literal, NamedTuple

from localharness.agent.taint import under_downloads
from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS
from localharness.core.types import Message, is_harness_message, is_outside_reply, provider_messages, result_digest
from localharness.core.content import MAX_REFERENCE_BYTES, content_image_tokens, drop_images, text_of, with_text
from localharness.core.private_files import atomic_write_text, read_capped_text
from localharness.core.sanitize import visible_text


def _text_only(messages: list[Message]) -> list[Message]:
    """Each parts-list body replaced by its text projection — for the renderers that only
    speak text (llama.cpp /apply-template, the local GGUF template)."""
    return [{**m, "content": text_of(m["content"])} if isinstance(m.get("content"), list) else m
            for m in messages]

log = logging.getLogger("localharness.agent.context")

# Runtimes that serve an exact /tokenize. provider_type picks which contract to try FIRST;
# both are always attempted, so a stale provider_type degrades to a warning, never a failure.
_EXACT_SHAPES = ("vllm", "llamacpp")

# A local server loading or swapping a model holds an accepted count for 11-14 s, and a swap can
# run twice in a row (both measured by the reporter of #214).
COUNT_TRY_SECONDS = 30.0
COUNT_WAIT_SECONDS = 90.0
_UNANSWERED = (
    "The model server at {url} accepted the request and did not answer within {seconds:g} s. "
    "It is probably still loading a model: leave it running and try again. If it happens again, "
    "check the server."
)

RESPONSE_RESERVE_TOKENS: int = 4096


def response_reserve(max_context_tokens: int, max_response_tokens: int | None = None) -> int:
    """Output room held back from the window — the ONE place the harness reserves it.

    This is a PLANNING reserve for compaction, not a generation limit. Nothing computed here is
    ever sent to the server: it only tells the context manager how much of the window to keep
    free for the reply when it decides what history still fits. The number the request actually
    carries — when it carries one at all — is `clamp_response_tokens` below.

    `max_response_tokens` is the configured per-reply output cap (agent/org `max_tokens`), and is
    None whenever nobody configured one, which is the default: the request then omits max_tokens
    entirely and the model generates until it is done. Uncapped, the reserve is computed from the
    window alone — the flat RESPONSE_RESERVE_TOKENS floor, which is the curve every window has
    always had. A CONFIGURED cap grows the reserve to hold it — a reply the model is allowed to
    produce must have room in the window it is produced into — bounded at half the window so
    history always keeps at least as much room as the reply.

    `max_context_tokens` MEANS the full served window (config/defaults.py): init writes the
    window the server serves, and the reply reserve is subtracted here, once. No other site
    may subtract it again — an init-time reserve plus a runtime reserve is the double reserve
    this function exists to kill.

    A normal window gives up RESPONSE_RESERVE_TOKENS. A window too small to give that up and
    still leave a workable prompt reserves proportionally instead (`max(256, window // 8)`),
    clamped so ~1_024 tokens of prompt budget always survive. A non-positive window reserves
    nothing (you cannot reserve what you do not have).

    KNOWN WART — the curve is not monotonic at the branch cutover. A 12_287-token window
    reserves 1_535 (10_752 usable); one token larger takes the flat branch and reserves 4_096
    (8_192 usable), so every window in [12_288, 14_847] gets LESS usable budget than a smaller
    one does. It is safe (the invariants above hold either side) and it is not fixed here on
    purpose: a continuous curve moves the published small-window numbers (512 on 4_096, 1_024
    on 8_192) and changes real 16K-window behavior, which is a deliberate follow-up, not a
    quiet edit inside a correctness fix.
    """
    if max_context_tokens <= 0:
        return 0
    if max_context_tokens - RESPONSE_RESERVE_TOKENS >= 8_192:
        wanted = max(RESPONSE_RESERVE_TOKENS, max_response_tokens or 0)
        return min(wanted, max_context_tokens // 2)
    return min(max(256, max_context_tokens // 8), max(0, max_context_tokens - 1_024))


def harness_floor(fixed_tokens: int, max_response_tokens: int | None = None) -> int:
    """Smallest window, in 256-token steps, from which every larger window holds the fixed prompt at the compaction target."""
    def holds(w: int) -> bool:
        return fixed_tokens <= COMPACTION_TARGET_USAGE_FRACTION * (w - response_reserve(w, max_response_tokens))

    window = 12_288  # usable space only grows from the reserve's jump here, so a window that holds here holds above
    while not holds(window):
        window += 256
    while window > 256 and holds(window - 256):
        window -= 256
    return window


def schema_tokens(counter: Any, tool_schemas: list | None) -> int:
    return counter.estimate_messages(
        [{"role": "system", "content": json.dumps([t.model_dump() for t in tool_schemas])}]
    ) if tool_schemas else 0


def floor_schemas(registry: Any, agent_id: str, division_id: str, tool_config: Any) -> list:
    """A role's tool schemas for the floor, without the registry's tool-count warning, which belongs to a turn."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Agent .* has \d+ tools", category=UserWarning)
        return list(registry.get_tools_for_agent(agent_id, division_id, tool_config).values())


def fixed_tokens(counter: Any, system_prompt: str, tool_schemas: list | None) -> int:
    return counter.estimate_messages(
        [{"role": "system", "content": system_prompt}]
    ) + schema_tokens(counter, tool_schemas)


def clamp_response_tokens(
    max_context_tokens: int, configured_max_tokens: int | None
) -> int | None:
    """The per-request output cap that FITS the reserve — the other half of one shared reserve.

    `None` in, `None` out, and that is the DEFAULT path: no rung of the inheritance chain (agent
    yaml -> division -> org `default_max_tokens`) set a number, so there is no cap to fit and the
    request omits max_tokens altogether. The fit below only ever runs on a cap that EXISTS —
    there is no window arithmetic to underflow when the answer is "send nothing".

    History is allowed to fill `max_context_tokens - response_reserve(...)`, so the output the
    request asks for must fit the reserve itself, or prompt + max_tokens exceeds the served
    window. Strict servers reject that outright: vLLM validates prompt + max_tokens against
    max_model_len and 400s mid-session, and recent Ollama hard-errors too.

    It only ever bites where the reserve is smaller than the configured output cap — a window
    under ~12K. On a normal window the reserve grows to hold that cap, so nothing changes. An
    unknown (<= 0) window, or one degenerate enough to reserve nothing, is left alone: there is
    no reserve to fit the output into, so guessing would be worse than the caller's own value.
    """
    if configured_max_tokens is None:
        return None
    if max_context_tokens <= 0:
        return configured_max_tokens
    reserve = response_reserve(max_context_tokens, configured_max_tokens)
    return min(configured_max_tokens, reserve) if reserve > 0 else configured_max_tokens

# Stale-web-result eviction (OpenHands BrowserOutputCondenser pattern): cheap first
# line of defense, applied well before LLM summary-compaction (0.80) kicks in.
WEB_EVICT_USAGE_FRACTION: float = 0.50
WEB_EVICT_KEEP_LAST: int = 2
_WEB_EVICT_MIN_CHARS: int = 500          # stubbing tiny results saves nothing
_WEB_TOOLS = frozenset({"web_fetch", "web_search"})
_WEB_STUB_PREFIX = "[web output omitted"

# Large-tool-result eviction (generalizes web eviction to ALL bulky tool outputs).
# A tool result whose char size exceeds the threshold has its body replaced with a
# restorable stub; the full body is kept in the ContentStore keyed by a DETERMINISTIC
# content hash (NOT random/timestamp) so the rendered prompt stays prefix-cache stable.
# The model re-pulls the body with tool_result_get('<id>').
TOOL_EVICT_USAGE_FRACTION: float = 0.50
TOOL_EVICT_KEEP_LAST: int = 3            # leave the most recent K results un-evicted
TOOL_EVICT_THRESHOLD_CHARS: int = 8_000  # bodies under this aren't worth stubbing
# #149: keep-last is a recency proxy for "what the model is actively reasoning over", and a
# count-based window breaks exactly when results are at their largest — a live burst of
# oversized reads hit 221% utilization from INSIDE the protected window (#147's evidence).
# The protected tail may hold at most this fraction of the context window; past it, its
# oldest members spill back to eviction. The newest result always survives: the model has
# not seen it yet, and evicting it would turn every oversized read into a restore round trip.
TOOL_EVICT_PROTECT_BUDGET_FRACTION: float = 0.25
# Floors of the window-ratio sizes (ContextManager.tool_output_cap_chars / evict_threshold_chars /
# result_cap_chars): the first two are the config ints' own lower bounds, the third a floor of its
# own, so a window an overflow has shrunk to a few hundred tokens can never zero a cap.
TOOL_OUTPUT_FLOOR_CHARS: int = 100
TOOL_EVICT_FLOOR_CHARS: int = 500
RESULT_CAP_FLOOR_CHARS: int = 1_000
# The ratio defaults mirror ContextConfig's (this module does not import the config models); a test
# pins the equality so they cannot drift.
TOOL_OUTPUT_RATIO_DEFAULT: float = 1 / 16
EVICT_RATIO_DEFAULT: float = 1 / 64
RESULT_CAP_RATIO_DEFAULT: float = 3 / 32
_TOOL_STUB_PREFIX = "[tool result evicted"
# A stub names the call it replaced — tool + first string argument (a path, a url, a query, a
# command) — so a model re-reading its history can tell WHICH result is gone without pairing
# the stub back to the assistant turn that made the call. Measured live (2026-09-14): a model
# composed from "notes it read earlier" that had been evicted, because the anonymous stub gave
# it nothing to recognize. The hint cap keeps a stub near 40 tokens (one path or command line
# fits; a page of shell output does not), which is also the ledger's per-entry budget below.
_STUB_HINT_CHARS: int = 80
# The out-of-view note: every stubbed body the prompt does not hold, listed ONCE at the tail — where the
# model's attention is (the Manus recitation rule: re-append the state you need attended,
# don't leave it buried mid-history). It answers the question the model must ask before a
# load-bearing step — "is my grounding actually in front of me?" — without a history scan.
# Bounded by the window, not a bare count: an entry is one stub (~_LEDGER_TOKENS_PER_ENTRY
# tokens) and the note may spend at most _LEDGER_WINDOW_FRACTION of the context.
_OUT_OF_VIEW_PREFIX = "[out of view:"
_LEDGER_WINDOW_FRACTION: float = 0.01
_LEDGER_TOKENS_PER_ENTRY: int = 40


def _fail_closed_origin(_name: str, _arguments: dict | None = None) -> Origin:
    """No origin lookup wired: every evicted body is untrusted (restorable and verb-readable, never
    exec-bindable). #140's reason still holds — recall can carry remembered web content, and facts
    carry no per-item provenance — and it is now DECLARED by memory_search/memory_get
    (result_origin: untrusted) rather than listed here. The lookup that reads declarations is
    ToolRegistry.result_origin, wired by start and bench."""
    return "untrusted"


def _fail_closed_host(_name: str) -> Literal["dangerous", "safe"]:
    """No host lookup wired: every tool counts as one that can touch the host, so no failed
    call is ever dropped from the request. The lookup that reads declarations is
    ToolRegistry.host, wired by start and bench."""
    return "dangerous"


# #134 RESTORE PIN: restoring a body re-inflates usage, which re-arms this very pass, which
# evicts the just-restored body under the SAME handle — measured live as a 24-minute turn of
# restore/evict/restore. A body pulled back by these tools is therefore PINNED against the
# usage-fraction pass for the rest of the TURN (ContextManager owns the turn scope). Pins do
# NOT shield it from the 0.80/0.95 compaction stages or the emergency floor. Be precise
# about what that means: once usage crosses 0.80 for ANY reason (not necessarily the pinned
# body's fault), ToolResultCapStage may head+tail-truncate a pinned body silently — the model
# then holds a partial view of content it just restored in full. That is bounded and
# idempotent (deterministic off canonical messages — no spiral), but it is a silent partial
# view, not merely graceful degradation.
_RESTORE_TOOLS = frozenset({"tool_result_get"})
APPROX_CHARS_PER_TOKEN: int = 4  # the chars//4 planning approximation used wherever no counter is at hand
COMPACTION_SUMMARY_MARKER = "[Context Summary]\n"
# The summarizer's own request must fit the window it is clearing (a middle span that has
# accumulated for many turns 400s the summarizer itself, and that failure is swallowed as a
# warning — measured on the owner's Windows sessions, 2026-09-14). Its input is capped at a
# quarter of the window (three quarters left for the system line, the summary and the counting
# slack of approximate runtimes); each message is cut to SUMMARIZER_MESSAGE_CHARS, never below
# SUMMARIZER_MIN_MESSAGE_CHARS (role + the opening of the line: enough to know it happened) —
# except a previous summary, which IS the rolled-up past and is carried whole.
SUMMARIZER_INPUT_FRACTION: float = 0.25
SUMMARIZER_MESSAGE_CHARS: int = 500
SUMMARIZER_MIN_MESSAGE_CHARS: int = 80


def summarizer_input_chars(max_context_tokens: int) -> int:
    """The summarizer's input budget in chars, derived from the window it serves."""
    return int(max_context_tokens * SUMMARIZER_INPUT_FRACTION) * APPROX_CHARS_PER_TOKEN
# MOVE 0c (coordinator ruling 2026-07-06, REPLACING the earlier must-shrink latch): bound the
# summary-compaction storm with hysteresis + a hard floor — never by switching compaction off.
# The latch inherited the root problem: shrink-per-fire near the trigger is often tiny (SEMA-05
# sawtooth 82→70→80→81→73), so one "non-shrinking" fire disabled compaction mid-long-turn and a
# live run overflowed to 101.1% utilization (designed-20260706T143144Z, killed). Now:
# - COMPACTION_TARGET_USAGE_FRACTION: a fire must land utilization AT TARGET, well below the
#   0.80 trigger — the stage WIDENS the summarized span until the target is met or no safe cut
#   remains (hysteresis: trigger high, land low).
# - MAX_COMPACTION_FIRES_PER_TURN: backstop cap on expensive summarizer runs per turn.
# - Emergency floor (build_messages): overflow is IMPOSSIBLE — at the cap / with no safe cut,
#   utilization above 100% hard-truncates the oldest non-system messages, loudly logged.
# Deep re-trigger diagnosis (why utilization re-approaches the trigger) stays a separate open item.
MAX_COMPACTION_FIRES_PER_TURN: int = 3
COMPACTION_TARGET_USAGE_FRACTION: float = 0.60

# THE (newly wired) single source of truth for when summary-compaction may fire, mirrored by
# ContextConfig.compaction_threshold_pct (config/models.py) — previously that config field was
# DEAD: SummaryCompactionStage hardcoded 0.80 directly (as did TokenBudget's now-removed
# needs_summary_compact property), so nothing a user set there ever reached this check.
# ContextManager/CompactionPipeline/SummaryCompactionStage/FullAutoCompactStage now all accept
# an explicit `trigger_usage_fraction`/`compaction_trigger_fraction` param (still defaulting to
# 0.80 for every DIRECT construction — including every existing unit test — so behavior is
# unchanged unless a caller opts in); `start_cmd.py` is the one production caller that threads
# the real agent_config.context.compaction_threshold_pct value through. The schema still allows
# the field's full original range (50–99) — FullAutoCompactStage derives its own forced-fire
# point FROM this trigger instead (see that class's docstring), so no ceiling is needed here to
# keep a raised trigger from silently no-op'ing the 0.95 emergency stage and reopening the
# ordering hole v0.12.7 closed.
DEFAULT_COMPACTION_TRIGGER_FRACTION: float = 0.80


Origin = Literal["trusted", "untrusted"]
_STORE_WEB_MAX: int = 32  # web (re-fetchable) bodies are LRU-bounded in the unified store


def _content_handle(content: str) -> str:
    """Deterministic content-addressable handle for a body: content hash, no randomness/time.
    Same body -> same handle across turns AND across agents, so a stub stays prefix-cache stable
    and identical bodies dedupe to one entry."""
    return hashlib.sha1(content.encode("utf-8", "replace")).hexdigest()[:12]


class ActiveReferenceError(RuntimeError):
    """A declared dependent step cannot run with its required reference snapshots."""


class ActiveReferenceOverflow(ActiveReferenceError):
    """The packed request with its references cannot fit with the reply reserve."""


@dataclass(frozen=True)
class ActiveReference:
    source: str
    handle: str
    revision: str


MAX_ACTIVE_REFERENCES = 4


class ContentStore:
    """One per-agent content-addressable store: handle -> (body, origin).

    Generalizes the prior evicted-body store (durable, non-web restorable tool bodies) and absorbs
    web page store (LRU-bounded, re-fetchable web bodies) onto a single substrate. Handles are a
    deterministic content hash, so identical bodies dedupe and a given body always restores under
    the same handle.

    - origin: a body is 'trusted' unless it came from the web, was read back from memory, or was
      derived from an untrusted handle. Taint is STICKY and monotonic — once untrusted, a handle
      (and anything derived from it) never relaunders. Only a clean-origin handle may ever be bound
      into an exec namespace (the injection floor).
    - pg-N aliases: per-agent, so each agent's OWN first web fetch is deterministically pg-1 (the
      blind-verifier gate depends on this). No module-global counter.
    - web LRU: web (re-fetchable) bodies are bounded; if one ages out, web_page_query just asks to
      re-fetch (the 're-fetch-stub lever'). Trusted bodies are durable — a restore must not fail.
    - grant view: a child built with (parent, granted) may read ONLY the granted parent handles —
      the per-delegation capability, no global registry. Leaves get parent=None / granted=∅.
    """

    def __init__(
        self,
        max_web: int = _STORE_WEB_MAX,
        parent: "ContentStore | None" = None,
        granted: "frozenset[str] | None" = None,
        mask: "Callable[[str], str] | None" = None,
    ) -> None:
        self._mask = mask or (parent._mask if parent is not None else None)
        self._bodies: dict[str, tuple[str, Origin]] = {}
        self._web: "OrderedDict[str, None]" = OrderedDict()
        self._aliases: dict[str, str] = {}
        self._web_ids: dict[tuple[str, str], str] = {}
        self._sources: dict[str, str] = {}
        self._fetch_seq = 0
        self._max_web = max_web
        self._parent = parent
        self._granted = frozenset(granted or ())
        self.active_step: str | None = None
        self._active_references: dict[str, ActiveReference] = {}
        # The index: a stub's entry -> the call whose result still shows it, or None when the body has left the window.
        self.stubbed: dict[str, str | None] = {}

    def adopt_mask(self, mask: "Callable[[str], str] | None") -> None:
        self._mask = self._mask or mask

    @property
    def active_references(self) -> tuple[ActiveReference, ...]:
        return tuple(self._active_references.values())

    def clear_active_references(self) -> None:
        """End a dependent step; protection never persists across human turns."""
        self.active_step = None
        self._active_references.clear()

    def room(self, source: str) -> tuple[str, bool]:
        """The step a declaration of `source` would join and whether that step has room for it."""
        step = self.active_step or source
        held = self._active_references.keys() if self.active_step == step else ()
        return step, source in held or len(held) < MAX_ACTIVE_REFERENCES

    def withdraw(self) -> bool:
        """Clear the active set; True when it held any reference."""
        held = bool(self._active_references)
        self.clear_active_references()
        return held

    def declare_active_reference(self, step: str, handle: str, source: str | None = None) -> None:
        """Opt in a stored snapshot for one bounded step, replacing this source's revision.

        Source is a caller label, not a promise to watch a filesystem path. Callers must
        explicitly declare a new handle after a source changes. Handles identify immutable
        revisions; no additional content copy or persistent registry is introduced.
        """
        if not step:
            self.clear_active_references()
            return
        source = source or handle
        if len(step) > 160 or len(source) > 240:
            raise ActiveReferenceError("Active step/source labels are too long; narrow the declaration.")
        body = self.get(handle)
        if body is None:
            raise ActiveReferenceError("Required reference is unavailable; read it again before this step.")
        references = dict(self._active_references) if self.active_step == step else {}
        if source not in references and len(references) >= MAX_ACTIVE_REFERENCES:
            raise ActiveReferenceError("Active step exceeds four references; split or narrow the step.")
        references[source] = ActiveReference(source, handle, _content_handle(body))
        self.active_step = step
        self._active_references = references

    def put(self, body: str, origin: Origin = "trusted", derived_from: str | None = None,
            source: str | None = None) -> str:
        """Store a body, return its handle. Origin is sticky: untrusted if explicitly untrusted,
        derived from an untrusted handle, or this exact body was already stored untrusted.
        `source` is the saved page the body came from, or else the one `derived_from` carries."""
        if self._mask is not None:
            body = self._mask(body)
        h = _content_handle(body)
        if source := source or (self.source(derived_from) if derived_from else None):
            self._sources[h] = source
        prev = self._bodies.get(h)
        tainted = (
            origin == "untrusted"
            or (derived_from is not None and self.origin(derived_from) == "untrusted")
            or (prev is not None and prev[1] == "untrusted")
        )
        self._bodies[h] = (body, "untrusted" if tainted else "trusted")
        return h

    def put_web(self, body: str, url: str | None = None) -> str:
        """Retain a web body (ALWAYS untrusted), mint a per-agent pg-N alias, LRU-bound the web set.
        Returns the pg-N alias; the same `url` and body while the page is still retained returns its alias."""
        if self._mask is not None:
            body = self._mask(body)
        h = _content_handle(body)
        if url and (alias := self._web_ids.get((url, h))) and self._aliases.get(alias) == h and h in self._web:
            self._web.move_to_end(h)
            return alias
        self._fetch_seq += 1
        alias = f"pg-{self._fetch_seq}"
        self.put(body, origin="untrusted")
        if url:
            self._web_ids[(url, h)] = alias
        self._aliases[alias] = h
        self._web[h] = None
        self._web.move_to_end(h)
        while len(self._web) > self._max_web:
            old, _ = self._web.popitem(last=False)
            self._bodies.pop(old, None)
            for a in [a for a, hh in self._aliases.items() if hh == old]:
                self._aliases.pop(a, None)
            self._web_ids = {k: a for k, a in self._web_ids.items() if k[1] != old}
        return alias

    def get(self, ref: str) -> str | None:
        """Resolve a handle OR a pg-N alias to its body. Reads through to a GRANTED parent handle
        only (the capability); never an ambient cross-agent read."""
        h = self._aliases.get(ref, ref)
        v = self._bodies.get(h)
        if v is not None:
            if h in self._web:
                self._web.move_to_end(h)  # LRU touch
            return v[0]
        if self._parent is not None and h in self._granted:
            return self._parent.get(h)
        return None

    def origin(self, ref: str) -> Origin | None:
        h = self._aliases.get(ref, ref)
        v = self._bodies.get(h)
        if v is not None:
            return v[1]
        if self._parent is not None and h in self._granted:
            return self._parent.origin(h)
        return None

    def source(self, ref: str) -> str | None:
        """The saved page a handle or alias holds, if it holds one."""
        return self._sources.get(self._aliases.get(ref, ref))

    def list_stub(self, entry: str, call_id: str | None = None) -> None:
        """Index a stub's `entry` under the call that shows it, None once out of the window; a listed entry keeps its place."""
        self.stubbed[entry] = call_id

    def stub_meta(self, ref: str) -> tuple[int, Origin] | None:
        """(byte size, origin) for a handle/alias — used to size the inline stub for the trigger."""
        h = self._aliases.get(ref, ref)
        v = self._bodies.get(h)
        if v is None and self._parent is not None and h in self._granted:
            v = self._parent._bodies.get(h)
        return (len(v[0]), v[1]) if v else None

    def reset(self) -> None:
        """Clear all bodies, the index, the web LRU and the pg-N alias sequence."""
        self.stubbed.clear()
        self._bodies.clear()
        self._web.clear()
        self._aliases.clear()
        self._web_ids.clear()
        self._fetch_seq = 0
        self.clear_active_references()


def _parsed_call(tc: Any) -> tuple[str, str, dict]:
    """(id, function name, arguments) of one of a message's tool_calls, a dict (replayed history) or an object (fresh provider parse)."""
    fn = tc.get("function", {}) if isinstance(tc, dict) else getattr(tc, "function", None)
    name = (fn.get("name", "") if isinstance(fn, dict) else getattr(fn, "name", "")) or ""
    raw = (fn.get("arguments") if isinstance(fn, dict)
           else getattr(fn, "arguments", None)) or "{}"
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        args = {}
    tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
    return tc_id, name, args if isinstance(args, dict) else {}


def _call_meta(messages: list[Message]) -> dict[str, tuple[str, str, str, dict]]:
    """tool_call id -> (function name, hint, path argument, parsed arguments). The hint is the call's first string argument —
    whitespace-collapsed, capped at _STUB_HINT_CHARS — and is what makes a stub self-describing."""
    meta: dict[str, tuple[str, str, str, dict]] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            tc_id, name, args = _parsed_call(tc)
            first = next((v for v in args.values() if isinstance(v, str) and v.strip()), "")
            path = args.get("path")
            if tc_id:
                meta[tc_id] = (name, " ".join(first.split())[:_STUB_HINT_CHARS],
                               path if isinstance(path, str) else "", args)
    return meta


def _tool_call_ids_named(messages: list[Message], names: frozenset[str]) -> set[str]:
    """tool_call ids whose function name is in `names`."""
    return {i for i, (n, *_) in _call_meta(messages).items() if n in names}


def _out_of_view_note(stubbed: dict[str, str | None], messages: list[Message], max_context_tokens: int) -> str:
    """One tail line naming the index entries `messages` no longer show, oldest first; empty when all are in view."""
    from localharness.core.artifacts import is_picture_entry

    shown_calls = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    entries = [entry for entry, call in stubbed.items() if call is None or call not in shown_calls]
    if not entries:
        return ""
    cap = max(1, int(max_context_tokens * _LEDGER_WINDOW_FRACTION) // _LEDGER_TOKENS_PER_ENTRY)
    older = max(0, len(entries) - cap)
    listed = entries[older:]
    shown = "; ".join(listed) + (f"; +{older} older" if older else "")
    return (f"{_OUT_OF_VIEW_PREFIX} {len(entries)} stubbed earlier in this session — {shown}."
            f"{'' if all(map(is_picture_entry, listed)) else ' Restore or read a text one before relying on it.'}]")


def _tool_outcome(message: Message) -> dict[str, Any] | None:
    """The private outcome the agentic loop stamped on a tool message, or None (unstamped)."""
    stamp = message.get("_lh")
    outcome = stamp.get("outcome") if isinstance(stamp, dict) else None
    return outcome if isinstance(outcome, dict) else None


def _drop_superseded_failures(
    messages: list[Message],
    host: Callable[[str], str] | None,
) -> list[Message]:
    """Request view only: leave out a failed tool exchange that a later identical call fixed.

    Pure -- returns a new list (or the input list itself when nothing is dropped) and never
    mutates a message. An exchange is dropped, both halves together, only when ALL hold:
    the assistant message carries exactly one tool call and no other content; its tool message
    carries a stamped outcome with ok False, neither denied nor staged, and its content does not
    start with the denial prefix; the tool's declared host is "safe" (a lookup that raises or is
    unwired means not safe); and a LATER tool message carries ok True with the same call-only
    signature. An unstamped tool message (a session saved before the stamp existed) is never
    dropped. It never commits: the caller's list, the bus and history.jsonl keep both halves.
    """
    # Imported here: agent/gate.py loads this module, so a module-level import would be a cycle.
    from localharness.agent.gate import DENIED_OBSERVATION_PREFIX

    if host is None:
        return messages
    tool_index: dict[str, int] = {}
    last_success: dict[str, int] = {}
    for i, m in enumerate(messages):
        if m.get("role") != "tool":
            continue
        tc_id = m.get("tool_call_id")
        if tc_id:
            tool_index.setdefault(tc_id, i)
        outcome = _tool_outcome(m)
        if outcome is not None and outcome.get("ok") is True and outcome.get("call"):
            last_success[outcome["call"]] = i

    dropped: set[int] = set()
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        content = m.get("content")
        if len(calls) != 1 or (isinstance(content, str) and content.strip()) \
                or (content and not isinstance(content, str)):
            continue
        meta = _call_meta([m])
        if len(meta) != 1:
            continue
        tc_id, (name, *_) = next(iter(meta.items()))
        j = tool_index.get(tc_id)
        if j is None or j <= i:
            continue
        tool_msg = messages[j]
        outcome = _tool_outcome(tool_msg)
        if outcome is None or outcome.get("ok") is not False:
            continue
        if outcome.get("denied") or outcome.get("staged"):
            continue
        body = tool_msg.get("content")
        if not isinstance(body, str) or body.startswith(DENIED_OBSERVATION_PREFIX):
            continue
        try:
            safe = host(name) == "safe"
        except Exception:  # noqa: BLE001 — fail closed: a lookup error means not safe
            safe = False
        if not safe:
            continue
        if last_success.get(outcome.get("call", ""), -1) <= j:
            continue
        dropped.update((i, j))
    if not dropped:
        return messages
    return [m for k, m in enumerate(messages) if k not in dropped]


REPEAT_POINTER = "[same result as your identical call {k} tool results above]"
BUDGET_NOTE_PREFIX = "\n\n[budget: "


class Repeat(NamedTuple):
    """A repeated result: `told` once its call already had the pointer (a stop), `back` tool results to the latest held copy."""
    told: bool
    back: int


def repeats(
    messages: list[Message],
    gate_family: Callable[[str], str | None] | None,
) -> dict[int, Repeat]:
    """Each tool message repeating a result its call returned since the person spoke, by index."""
    names = _call_meta(messages)
    ever: dict[tuple[str, str], int] = {}
    last: dict[str, tuple[str, int]] = {}
    told: set[str] = set()
    found: dict[int, Repeat] = {}
    writes = ordinal = 0
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "user" and not is_harness_message(m):
            ever, last, told, writes = {}, {}, set(), 0
        if role != "tool":
            continue
        ordinal += 1
        outcome = _tool_outcome(m)
        content = m.get("content")
        if (outcome is None or not outcome.get("call") or not outcome.get("result")
                or not isinstance(content, str) or content.startswith((_TOOL_STUB_PREFIX, _WEB_STUB_PREFIX))):
            continue
        call, result = key = (outcome["call"], outcome["result"])
        # A repeat: a result the call had moved away from (a cycle), or the same result with no write since.
        # A cycle only points: a count near its target lands on earlier values while the model still works.
        if key in ever and ((cycle := last[call][0] != result) or last[call][1] == writes):
            found[i] = Repeat(call in told and not cycle, ordinal - ever[key])
            told.add(call)
        elif outcome.get("ok") is True:
            # A missing, unknown or raising family lookup counts as not a write, so toward stopping.
            try:
                family = gate_family(names.get(m.get("tool_call_id"), ("",))[0]) if gate_family else None
            except Exception:  # noqa: BLE001
                family = None
            writes += family == "write"
        ever[key] = ordinal
        last[call] = (result, writes)
    return found


def _point_repeats(
    messages: list[Message],
    gate_family: Callable[[str], str | None] | None,
) -> list[Message]:
    """Request view only: a call's first repeat becomes a pointer to the latest held copy; the input list when none."""
    pointed = {i: r.back for i, r in repeats(messages, gate_family).items() if not r.told}
    if not pointed:
        return messages
    out = list(messages)
    for i, k in pointed.items():
        content = messages[i]["content"]
        head, sep, tail = content.rpartition(BUDGET_NOTE_PREFIX)
        # The note rides on only when the text before it digests to the stamp, so tool output cannot pose as one.
        note = sep + tail if sep and result_digest(head) == _tool_outcome(messages[i])["result"] else ""
        out[i] = {**messages[i], "content": REPEAT_POINTER.format(k=k) + note}
    return out


def _past_newest(items: list, keep_last: int) -> list:
    return items[:max(0, len(items) - keep_last)]


def _stub_text(line: str, tail: list[str], handle: str, tools: Collection[str], body: str, note: str = "") -> str | None:
    """`line` with the stamp's `tail` under it, or None when that is no shorter than `body`."""
    from localharness.core.artifacts import with_handle

    text = "\n".join([line, *with_handle(tail, handle, tools, note)])
    return text if len(text) < len(body) else None


def _evict_large_tool_results(
    messages: list[Message],
    store: "ContentStore",
    threshold_chars: int = TOOL_EVICT_THRESHOLD_CHARS,
    keep_last: int = TOOL_EVICT_KEEP_LAST,
    protect_budget_chars: int | None = None,
    pinned_call_ids: frozenset[str] = frozenset(),
    result_origin: Callable[[str, dict], Origin] = _fail_closed_origin,
    tools: Collection[str] = (),
    only_stubbed: bool = False,
) -> tuple[list[Message], int]:
    """Replace the bodies of bulky NON-web tool results with a restorable stub keyed by a
    deterministic content hash; the full body is stashed in `store` for tool_result_get.
    Web results are handled by _evict_stale_web_results (URL-restorable, no store needed).
    The newest `keep_last` evictable results are left verbatim for immediate reasoning.
    `protect_budget_chars` (#149) size-caps that window: walking newest to oldest, the first
    member that would push the tail's combined size past the budget spills back to eviction
    with everything older (contiguous — no cherry-picking a small old body past an oversized
    middle one). The newest always stays. None = count-only protection (pre-#149 behavior).
    `pinned_call_ids` (#134) are results the model restored THIS turn: they are SKIPPED, never
    evicted — but they still count toward the keep-last window, so a pin costs exactly its own
    eviction and never pushes another body into protection (non-pinned bodies evict first).
    A `read` whose stamp carries a `stub` gets those lines under its first line, and what `tools`, the
    ones offered in this request, can do with it; it stays whole when that is no shorter. With
    `only_stubbed` no other result is touched, and a call that repeats an earlier stale one stays whole.
    Returns (new list, evicted count); input messages are never mutated. Deterministic:
    same input -> same stubs (same id), so the prompt stays prefix-cache stable.
    Each stub's entry goes into the store's index as out of view, and so does an artifact whose own stub is evicted.
    Each body enters the store with the origin its producing tool DECLARES, read through
    `result_origin` (SAFE-03): memory recall (#140) declares untrusted — restorable and
    verb-readable, never exec-bindable. A body no tool vouches for (no lookup wired, or its
    assistant call compacted away) is untrusted."""
    from localharness.core.artifacts import stub_head

    # tool_call_ids that resolve to web tools — those go through the web path, skip here.
    meta = _call_meta(messages)
    web_ids = {i for i, (n, *_) in meta.items() if n in _WEB_TOOLS}
    evictable = [
        i for i, m in enumerate(messages)
        if m.get("role") == "tool"
        and m.get("tool_call_id") not in web_ids
        and len(m.get("content") or "") > threshold_chars
        and not (m.get("content") or "").startswith(_TOOL_STUB_PREFIX)
    ]
    stale = _past_newest(evictable, keep_last)
    if keep_last > 0 and protect_budget_chars is not None:
        tail = evictable[-keep_last:]
        used, kept = 0, 0
        for n, i in enumerate(reversed(tail)):  # newest -> oldest
            size = len(messages[i].get("content") or "")
            if n > 0 and used + size > protect_budget_chars:
                break  # this member and everything older spills
            used += size
            kept += 1
        stale = stale + tail[: len(tail) - kept]
    if pinned_call_ids:
        stale = [i for i in stale if messages[i].get("tool_call_id") not in pinned_call_ids]
    if not stale:
        return messages, 0
    # history masks a call's arguments as JSON text, where a value JSON escapes does not match
    out, count, calls, mask = list(messages), 0, set(), store._mask or str
    for i in stale:
        m = out[i]
        body = m.get("content") or ""
        name, hint, path, arguments = meta.get(m.get("tool_call_id") or "", ("", "", "", {}))
        outcome = _tool_outcome(m) or {}
        part, *tail = (outcome.get("stub") if name == "read" else None) or [""]
        repeat = (call := outcome.get("call")) in calls
        calls.add(call)
        if only_stubbed and (repeat or not tail):
            continue
        origin: Origin = "untrusted" if is_outside_reply(m) or not name else result_origin(name, arguments)
        saved = name in ("read", "load_document") and under_downloads(path)
        rid = store.put(body, origin="untrusted" if saved else origin, source=path if saved else None)
        words = (name, mask(visible_text(path))[:_STUB_HINT_CHARS] if tail else hint, part)
        line, entry = stub_head(prefix=_TOOL_STUB_PREFIX, what=" ".join(s for s in words if s),
                                tokens=len(body) // APPROX_CHARS_PER_TOKEN, handle=rid)
        if tail and (line := _stub_text(line, tail, rid, tools, body)) is None:
            continue
        out[i], count = {**m, "content": line}, count + 1
        gone = [known for known, call in store.stubbed.items() if call is not None and call == m.get("tool_call_id")]
        for known in [*gone, entry]:
            store.list_stub(known)
    return out, count


_WRITTEN_ARGUMENT = {"write": "content", "edit": "new_string"}


def written_body(name: str, arguments: dict) -> str:
    """The text a `write` or `edit` call puts in its file; empty for any other call."""
    body = arguments.get(_WRITTEN_ARGUMENT.get(name))
    return body if isinstance(body, str) else ""


def _evict_written_bodies(
    messages: list[Message],
    store: "ContentStore",
    threshold_chars: int = TOOL_EVICT_THRESHOLD_CHARS,
    keep_last: int = TOOL_EVICT_KEEP_LAST,
    tools: Collection[str] = (),
) -> list[Message]:
    """Request view only: a big body in the arguments of a `write` or `edit` that succeeded becomes its stub past the newest `keep_last`."""
    from localharness.core.artifacts import WRITTEN_NOTE, WRITTEN_STUB_PREFIX, stub_head

    written: list[tuple[int, int, str, dict, list[str]]] = []
    for i, m in enumerate(messages):
        # where the call is text in the content, a swapped argument would leave the body there
        if m.get("role") != "assistant" or any(tag in text_of(m.get("content")) for tag in ("</tool_call>", "</function>")):
            continue
        for j, tc in enumerate(m.get("tool_calls") or []):
            call_id, name, args = _parsed_call(tc)
            if len(written_body(name, args)) <= threshold_chars:
                continue
            # a call id can repeat in a session, so only the results right after the message count
            answers = [_tool_outcome(t) or {} for t in takewhile(lambda t: t.get("role") == "tool", islice(messages, i + 1, None))
                       if t.get("tool_call_id") == call_id]
            if len(answers) == 1 and answers[0].get("ok") is True and answers[0].get("stub"):
                written.append((i, j, name, args, answers[0]["stub"]))
    out, mask = list(messages), store._mask or str
    for i, j, name, args, (_, *tail) in _past_newest(written, keep_last):
        body = written_body(name, args)
        rid = store.put(body, origin="untrusted")
        line, entry = stub_head(prefix=WRITTEN_STUB_PREFIX, what=f"{name} {mask(visible_text(args.get('path')))[:_STUB_HINT_CHARS]}",
                                tokens=len(body) // APPROX_CHARS_PER_TOKEN, handle=rid)
        if (stub := _stub_text(line, tail, rid, tools, body, WRITTEN_NOTE)) is None:
            continue
        # half a surrogate pair cannot be sent as UTF-8; its backslash form is its JSON escape
        arguments = json.dumps({**args, _WRITTEN_ARGUMENT[name]: stub}, ensure_ascii=False).encode(errors="backslashreplace").decode()
        calls = list(out[i]["tool_calls"])
        tc = calls[j]
        calls[j] = ({**tc, "function": {**tc["function"], "arguments": arguments}} if isinstance(tc, dict)
                    else {"id": tc.id, "type": "function", "function": {"name": name, "arguments": arguments}})
        out[i] = {**out[i], "tool_calls": calls}
        store.list_stub(entry)
    return out


def _evict_stale_web_results(
    messages: list[Message], keep_last: int = WEB_EVICT_KEEP_LAST,
) -> tuple[list[Message], int]:
    """Replace the bodies of all but the newest `keep_last` web tool results with a
    restorable stub (URL/query preserved — the agent can re-fetch). Web pages are the
    bulkiest, least re-read observations; dropping their bodies is lossless in practice
    (Manus rule). Returns (new list, evicted count); input messages are never mutated.
    Deterministic: same input -> same stubs, so the rendered prompt stays prefix-cache
    stable between turns that add no new web results."""
    id_meta: dict[str, tuple[str, str]] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {}) if isinstance(tc, dict) else getattr(tc, "function", None)
            name = (fn.get("name", "") if isinstance(fn, dict) else getattr(fn, "name", "")) or ""
            if name not in _WEB_TOOLS:
                continue
            raw = (fn.get("arguments") if isinstance(fn, dict)
                   else getattr(fn, "arguments", None)) or "{}"
            try:
                args = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                args = {}
            hint = args.get("url") or args.get("query") or ""
            tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
            id_meta[tc_id] = (name, hint)
    web_idxs = [
        i for i, m in enumerate(messages)
        if m.get("role") == "tool" and m.get("tool_call_id") in id_meta
        and len(m.get("content") or "") >= _WEB_EVICT_MIN_CHARS
        and not (m.get("content") or "").startswith(_WEB_STUB_PREFIX)
    ]
    stale = web_idxs[:-keep_last] if keep_last > 0 else web_idxs
    if not stale:
        return messages, 0
    out = list(messages)
    for i in stale:
        m = out[i]
        name, hint = id_meta[m["tool_call_id"]]
        target = f" {hint}" if hint else ""
        out[i] = {**m, "content": (
            f"{_WEB_STUB_PREFIX} — {name}{target}; {len(m.get('content') or '')} chars "
            f"dropped to free context; call {name} again to re-read]"
        )}
    return out, len(stale)


APPROX_TOKENIZE_SAFETY_FACTOR = 1.5
"""Inflation applied to cl100k estimates on runtimes with NO tokenize endpoint (Ollama —
ollama/ollama#12030 unmerged; LM Studio — none documented). cl100k UNDERcounts Qwen-family
tokenizers — ~1.85x worst case on digit/code-heavy text, near parity on prose — so the factor
biases budgets to OVER-count: compaction fires early instead of the provider 400ing on a real
context overflow (issue #8)."""

_BYTES_PER_TOKEN = 3
"""The estimate when the cl100k vocabulary cannot be had (offline on a cold cache, or no tiktoken):
one token per three UTF-8 bytes. A conservative OVER-count — English prose runs about four bytes a
token in cl100k — so budgets fire early, never late."""


def _as_count(value) -> int | None:
    """Defensive int for a server-reported "count": a malformed 200 (non-numeric field from a
    non-conformant OpenAI-compat server) must read as "no exact source" (None → degrade or
    fail-loud RuntimeError per the caller's contract), never as a raw TypeError/ValueError
    traceback that skips start_cmd's `except RuntimeError` handler."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class TokenCounter:
    """Token counting. Prefers the SERVED model's exact tokenizer (model-truth) when
    base_url+model are given, selected by provider_type and probed once at construction:
    vLLM's POST {server_root}/tokenize {model,prompt} -> {"count": N}, or llama.cpp's
    POST {server_root}/tokenize {content} -> {"tokens": [...]}. Runtimes that serve no
    tokenize endpoint (ollama, lmstudio) count EXACTLY from the served model's own GGUF vocab
    (mode "exact_local", `agent/gguf_tokenizer.py`) — matching the server to the token, offline —
    and fall back to EXPLICIT approximate mode (cl100k x APPROX_TOKENIZE_SAFETY_FACTOR, surfaced
    via `.approximate`) only when no local GGUF / llama-cpp-python is reachable.
    provider_type is a PRIORITY HINT, not a lock: both exact shapes are always probed, the
    configured one first, so a config that has drifted from the running server self-heals
    (logged) instead of hard-failing. Only when NEITHER shape answers is it an error.

    cl100k undercounts Qwen by ~1.85x on digit/code text, so the remote path is the only
    accurate source for non-cl100k models. The remote call is sync (urllib) — the agentic loop
    is serial and model-bottlenecked, so a ~9ms round-trip is acceptable — and is probed once
    at construction. A runtime KNOWN to serve /tokenize (vllm/llamacpp) that is unreachable is
    a HARD error (doctor's check 5c reports the same); an UNKNOWN runtime degrades to labeled
    approximate rather than blocking `start` (#8's leniency for the ambiguous case; a silent local
    server raises instead). Counts are content-hash cached.

    count_messages is MESSAGE-LEVEL exact on both live runtimes (verified == the real call's
    usage.prompt_tokens, tools block included): vLLM applies the chat template server-side
    (POST /tokenize {model,messages,add_generation_prompt,tools}); llama.cpp renders it via
    POST /apply-template then tokenizes the rendered prompt. Capability is probed at rebind
    (_messages_exact) — an older server build that lacks messages-mode/apply-template keeps
    exact CONTENT counting and degrades message counting to the summed per-message estimate,
    warned once. Two message-counting contracts: count_messages = a COMPLETE wire request
    (the loop's usage-fallback; anything costing a real call) — fail-loud, template-rendered;
    estimate_messages = budget/compaction arithmetic over arbitrary history FRAGMENTS, which
    no chat template accepts (Qwen3.6 rejects user-less lists) — structural, never renders.
    Exact counts render the template's DEFAULT thinking mode, matching the subject-turn
    requests they cost; internal disable_thinking calls change the rendered prompt (Qwen3:
    +2 tokens for the empty think block) but are never counted through this path — vLLM's
    /tokenize accepts chat_template_kwargs if that ever changes.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        provider_type: str | None = None,
        *,
        offline: bool = False,
        api_key: Any = None,
    ) -> None:
        # The cl100k vocabulary is built on the first count that needs it (`_cl100k`), never here:
        # an exact runtime never needs it, and building it can fetch it from the network (R8).
        # `offline` counts with the byte estimate and never builds it.
        self._encoder = None
        self._encoder_state = "failed" if offline else "unbuilt"  # "unbuilt" | "ready" | "failed" (never retried)

        # Model-identity state (owned by rebind so a /model swap can re-derive it):
        # /tokenize lives at the SERVER ROOT, not under /v1.
        self._tokenize_url: str | None = None
        self._gguf = None  # exact_local: a GgufTokenizer over the served model's own GGUF vocab
        self._model: str | None = None
        self._messages_exact: bool = False  # server can count whole message lists (probed at rebind)
        # Why the last _post_json returned None — the string for messages, the exception for
        # classifying transport-death vs contract weirdness in _tokenize_failure.
        self._last_post_error: str | None = None
        self._last_post_exc: Exception | None = None
        self._auth: dict[str, str] = {}
        self._auth_netloc = ""
        self._cache: dict[str, int] = {}
        # "off": offline cl100k estimator (no server configured — tests/bench). "vllm"/"llamacpp":
        # exact remote via that runtime's /tokenize contract. "approximate": inflated cl100k (the
        # runtime serves no tokenize endpoint, or an unknown runtime's probe found none).
        self._mode: str = "off"
        self.rebind(base_url, model, provider_type, api_key=api_key)

    def rebind(
        self,
        base_url: str | None = None,
        model: str | None = None,
        provider_type: str | None = None,
        api_key: Any = None,
    ) -> None:
        """(Re)bind to a served model: re-probe /tokenize, reset mode + model identity, and
        CLEAR the content-hash cache (cached counts were computed under the previous tokenizer
        and are wrong for a different model). Called at construction AND after a REPL /model
        swap so mid-session counting tracks the live model, not the construction-time one (#25).
        Same fail-loud contract as construction: a KNOWN exact runtime (vllm/llamacpp) whose
        /tokenize is unreachable raises; an unknown runtime degrades to labeled approximate; a
        silent local server raises.
        Exception-safe (#30): a failed re-probe RESTORES the prior binding before re-raising, so
        the counter is never left _mode=live + _tokenize_url=None — the half-set state that made
        count() raise on EVERY later turn (a bricked session the caller reported as a clean swap)."""
        prev = (
            self._model, self._tokenize_url, self._gguf, self._mode,
            self._messages_exact, dict(self._cache), self._auth, self._auth_netloc,
        )
        from urllib.parse import urlsplit
        from localharness.provider.server import auth_headers
        self._auth, self._auth_netloc = auth_headers(api_key), urlsplit(base_url or "").netloc
        try:
            self._rebind_probe(base_url, model, provider_type)
        except Exception:
            (self._model, self._tokenize_url, self._gguf, self._mode,
             self._messages_exact, self._cache, self._auth, self._auth_netloc) = prev
            raise

    def _rebind_probe(
        self,
        base_url: str | None,
        model: str | None,
        provider_type: str | None,
    ) -> None:
        """Actual (re)probe + state mutation; MAY raise. rebind() wraps this and restores the
        prior binding on failure so the counter always ends in a CONSISTENT, usable state."""
        self._model = model
        self._tokenize_url = None
        self._gguf = None
        self._mode = "off"
        self._messages_exact = False
        self._cache.clear()
        if not (base_url and model):
            return
        ptype = (provider_type or "").lower()
        if ptype in ("ollama", "lmstudio"):
            # No /tokenize endpoint (Ollama: /api/* only; LM Studio: none). Count EXACTLY from the
            # served model's OWN GGUF vocab (the harness's own tokenizer) — matches the server to the
            # token, offline. Fall back to labeled-approximate ONLY when the GGUF / llama-cpp-python is
            # unreachable (a remote server with no local model files).
            from localharness.agent.gguf_tokenizer import load_gguf_tokenizer
            self._gguf = load_gguf_tokenizer(model, ptype)
            if self._gguf is not None:
                self._mode = "exact_local"
                return
            self._mode = "approximate"
            log.warning(
                "TokenCounter: exact GGUF counting unavailable for %s (%s) — no local model file "
                "reachable; using APPROXIMATE (cl100k x %s). Co-locate the harness with the model "
                "files (or install the exact-tokenizer extra) for exact counts.",
                model, ptype, APPROX_TOKENIZE_SAFETY_FACTOR,
            )
            return
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        self._tokenize_url = f"{root}/tokenize"
        until = self._deadline()
        # Probe the runtime's /tokenize contract. Known llama.cpp speaks {content}->{tokens};
        # vLLM speaks {model,prompt}->{count}. provider_type ORDERS this probe, it never
        # narrows it: a config that has drifted from the running server (vLLM swapped for
        # llama.cpp behind the same port) self-heals instead of hard-failing. Before this,
        # an explicit provider_type was strictly WORSE than an absent one — absent tried
        # both shapes, explicit tried one and raised. Correct config is still one round
        # trip: its own shape is probed first.
        shapes = (
            (ptype, *(s for s in _EXACT_SHAPES if s != ptype))
            if ptype in _EXACT_SHAPES
            else _EXACT_SHAPES
        )
        for shape in shapes:
            self._mode = shape
            if self._remote_count("token", until) is not None:
                if ptype in _EXACT_SHAPES and shape != ptype:
                    log.warning(
                        "provider_type=%s but %s/tokenize speaks the %s contract — counting "
                        "with %s. Run `localharness init` to persist the real provider_type.",
                        ptype, root, shape, shape,
                    )
                # Message-level capability rides on the same lock: vLLM builds without
                # /tokenize messages-mode and llama-server builds without /apply-template
                # answer the content shape but not this — probe once so count_messages
                # degrades to the summed estimate instead of failing every call.
                self._messages_exact = (
                    self._remote_count_messages([{"role": "user", "content": "x"}], None, until)
                    is not None
                )
                if not self._messages_exact:
                    if self._unanswered():
                        raise self._tokenize_failure("message-level tokenize")
                    log.warning(
                        "TokenCounter: %s answers /tokenize but not message-level counting "
                        "(vLLM messages-mode / llama.cpp /apply-template) — content counts "
                        "stay exact; count_messages uses the summed per-message estimate. "
                        "Upgrade the server for template-exact message counts.",
                        self._mode,
                    )
                break  # exact mode locked onto the shape the server actually speaks
            if self._unanswered():
                raise self._tokenize_failure("/tokenize call")
        else:
            # No exact source answered. A runtime we KNOW serves /tokenize (vllm/llamacpp)
            # being unreachable is a HARD error — exact counting is required and doctor
            # reports the same failure. An UNKNOWN runtime degrades to labeled approximate.
            self._tokenize_url = None
            if ptype in ("vllm", "llamacpp"):
                # An HTTPError means the server ANSWERED and refused: a wrong REQUEST, not a
                # dead port. Calling that "unreachable" sent #141's reporter debugging the
                # connection while the server was healthily 400ing a body it disliked.
                import urllib.error as _urlerr
                why = (
                    f"rejected the request at {root}/tokenize ({self._last_post_error})"
                    if isinstance(self._last_post_exc, _urlerr.HTTPError)
                    else f"unreachable at {root}/tokenize"
                )
                raise RuntimeError(
                    f"TokenCounter: exact token counting unavailable — {ptype} /tokenize "
                    f"{why}. Refusing an approximate fallback for a runtime that should "
                    f"count exactly."
                )
            self._mode = "approximate"
            log.warning(
                "TokenCounter: %s/tokenize did not answer a known contract — using "
                "APPROXIMATE token counting (cl100k x %s). Budget gates fire conservatively; "
                "run vLLM or llama.cpp for exact counts. (base_url=%s)",
                root, APPROX_TOKENIZE_SAFETY_FACTOR, base_url,
            )

    def _cl100k(self):
        """The cl100k encoder behind the approximate estimate, built on the first count that needs
        it — never at construction, so a start reaches nothing but the model server (R8). tiktoken
        fetches the vocabulary once, from
        https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken (sha256-checked,
        cached under TIKTOKEN_CACHE_DIR, else the temp directory's data-gym-cache), and only when it
        is not cached. Offline, or without tiktoken, this is None and counts use the byte estimate,
        said once; a failed build is not retried."""
        if self._encoder_state == "unbuilt":
            try:
                import tiktoken
                self._encoder = tiktoken.get_encoding("cl100k_base")
                self._encoder_state = "ready"
            except Exception:  # noqa: BLE001 — offline, not installed, a bad cache: all one answer
                self._encoder_state = "failed"
                log.warning("TokenCounter: the cl100k vocabulary is not available (offline, or "
                            "tiktoken is not installed) — counting with a byte estimate")
        return self._encoder

    @property
    def mode(self) -> str:
        """The RESOLVED counting mode, after probing the live server.

        One of: "vllm" | "llamacpp" (exact, server-side) | "exact_local" (exact, from the served
        model's own GGUF vocab) | "approximate" (inflated cl100k) | "off" (no endpoint given).

        Public because `doctor` must report THIS value rather than re-deriving it from the
        configured provider_type. Those two disagree whenever the config has drifted from the
        running server, and the counter is the one that is right — it treats provider_type as a
        hint and probes both exact shapes. doctor previously branched on the config instead and
        reported "token accounting falls back to tiktoken" on a box whose counts were exact.
        """
        return self._mode

    @property
    def approximate(self) -> bool:
        """True when counting on the inflated cl100k estimator (the runtime serves no exact
        /tokenize, or an unknown runtime's probe found none) — `start` surfaces a warning."""
        return self._mode == "approximate"

    def _deadline(self) -> float | None:
        """When a whole count stops waiting; None for a remote endpoint, where a POST gets one try."""
        from localharness.provider.detector import is_local_endpoint
        if not is_local_endpoint(self._tokenize_url or ""):
            return None
        return time.monotonic() + COUNT_WAIT_SECONDS

    def _unanswered(self) -> bool:
        """True when the last POST to a local endpoint was accepted and got no reply."""
        return isinstance(self._last_post_exc, TimeoutError) and self._deadline() is not None

    def _post_json(self, url: str, payload: dict, until: float | None = None) -> dict | None:
        """POST JSON, return the parsed JSON reply, or None on ANY failure — callers decide
        whether a miss is a probe result (degrade) or a mid-session error (raise). The failure
        CAUSE is kept on _last_post_error so mid-session raises can name it — a dead server
        (connection refused after a kill) and a contract miss are different operator problems,
        and "call failed" alone sent the user hunting a counter bug when the endpoint was down."""
        import json as _json
        import urllib.error
        import urllib.request
        while True:
            self._last_post_error = None
            self._last_post_exc = None
            timeout = 10.0 if until is None else max(1.0, min(COUNT_TRY_SECONDS, until - time.monotonic()))
            try:
                body = _json.dumps(payload).encode("utf-8")
                from urllib.parse import urlsplit
                keyed = self._auth if urlsplit(url).netloc == self._auth_netloc else {}
                req = urllib.request.Request(
                    url, data=body, headers={"Content-Type": "application/json", **keyed}
                )
                with urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout) as resp:
                    data = _json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict):
                    return data
                self._last_post_error = f"non-object JSON reply from {url}"
                return None
            except Exception as exc:
                said = ""
                if isinstance(exc, urllib.error.HTTPError):
                    # The server ANSWERED and refused — its body says WHY (#141: "model name is
                    # missing from the request"). Without it the operator only sees "400".
                    try:
                        said = f" — server said: {exc.read().decode('utf-8', 'replace').strip()[:300]}"
                    except Exception:
                        said = ""
                key = self._auth.get("Authorization", "").removeprefix("Bearer ")
                text = f"{type(exc).__name__}: {exc}{said} (POST {url})"
                self._last_post_error = text.replace(key, "***") if key else text
                self._last_post_exc = exc
                # urlopen wraps what fails before the connection is accepted in URLError, so a
                # bare TimeoutError is a server that took the request and stayed silent.
                if until is None or not isinstance(exc, TimeoutError) or time.monotonic() >= until:
                    return None

    def _tokenize_failure(self, what: str) -> Exception:
        """The error for a counting miss, by what was seen; never an approximate number."""
        import urllib.error
        if self._unanswered():
            from localharness.provider.client import ProviderUnansweredError
            return ProviderUnansweredError(
                _UNANSWERED.format(url=self._tokenize_url, seconds=COUNT_WAIT_SECONDS),
                cause=self._last_post_exc,
            )
        cause = self._last_post_error or "unrecognized reply shape"
        if isinstance(self._last_post_exc, OSError) and not isinstance(
            self._last_post_exc, urllib.error.HTTPError  # HTTPError = the server ANSWERED
        ):
            from localharness.provider.client import ProviderConnectionError
            return ProviderConnectionError(
                f"model server unreachable at {self._tokenize_url} ({cause}) — it may have "
                f"been stopped; restart it and the session will resume. Exact token counting "
                f"refuses approximate substitutes.",
                cause=self._last_post_exc,
            )
        return RuntimeError(
            f"TokenCounter: {what} failed mid-session at {self._tokenize_url} ({cause}); "
            f"refusing to substitute an approximate count."
        )

    def _remote_count(self, text: str, until: float | None) -> int | None:
        """Exact server-side count, or None on ANY failure. Shape follows self._mode:
        "llamacpp" POSTs {"content"} and reads len("tokens") (llama-server has no "count"
        field); otherwise POSTs {"model","prompt"} and reads "count" (vLLM contract).

        Both shapes NAME the model (#141): llama.cpp ROUTER mode (one llama-server fronting
        several models via --models-preset) routes by the body's "model" and answers an
        unnamed body HTTP 400 "model name is missing from the request" — which killed exact
        counting at `start`. A single-model llama-server ignores the extra field (verified
        live: identical token ids with and without it), so it always rides along."""
        if not self._tokenize_url:
            return None
        if self._mode == "llamacpp":
            data = self._post_json(self._tokenize_url, {"content": text, "model": self._model}, until)
            tokens = data.get("tokens") if data else None
            return len(tokens) if isinstance(tokens, list) else None
        data = self._post_json(self._tokenize_url, {"model": self._model, "prompt": text}, until)
        return _as_count(data.get("count") if data else None)

    def _remote_count_messages(
        self, messages: list[dict], tools: list[dict] | None, until: float | None
    ) -> int | None:
        """Message-level exact count from the server's own chat-template render, or None on
        any failure. vLLM: /tokenize messages-mode applies the template (+tools block)
        server-side and returns the count. llama.cpp: /apply-template renders the exact
        prompt the chat path would send (+tools), then /tokenize counts it with
        add_special=true — the chat path tokenizes its render exactly that way
        (server-context.cpp handle_completions_impl: tokenize_input_prompts(..., true, true)),
        so BOS-adding models count identically by construction; parse_special defaults true.
        Both verified live == the real call's usage.prompt_tokens, with and without tools."""
        if not self._tokenize_url:
            return None
        if self._mode == "llamacpp":
            # "model" on both hops for router mode (#141) — ignored by single-model servers.
            payload: dict = {"messages": messages, "model": self._model}
            if tools:
                payload["tools"] = tools
            root = self._tokenize_url.removesuffix("/tokenize")
            data = self._post_json(f"{root}/apply-template", payload, until)
            prompt = data.get("prompt") if data else None
            if not isinstance(prompt, str) or not prompt:
                return None
            data = self._post_json(
                self._tokenize_url,
                {"content": prompt, "add_special": True, "model": self._model},
                until,
            )
            tokens = data.get("tokens") if data else None
            return len(tokens) if isinstance(tokens, list) else None
        payload = {"model": self._model, "messages": messages, "add_generation_prompt": True}
        if tools:
            payload["tools"] = tools
        data = self._post_json(self._tokenize_url, payload, until)
        return _as_count(data.get("count") if data else None)

    def count(self, text: str) -> int:
        if not text:
            return 0
        key = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if self._mode == "exact_local":
            # The harness's own tokenizer — exact from the served model's GGUF vocab (ollama/lmstudio).
            n = self._gguf.count(text)
        elif self._mode in ("vllm", "llamacpp"):
            # Live mode: the server tokenizer is the only source of truth. Fail loud on a miss.
            n = self._remote_count(text, self._deadline())
            if n is None:
                raise self._tokenize_failure("/tokenize call")
        else:
            # "off" (no server configured — tests/bench) and "approximate": the cl100k estimator,
            # built on first use, else the byte estimate. disallowed_special=() so literal
            # special-token text is counted as ordinary text. Approximate mode inflates by the
            # safety factor (over-count is safe); "off" is the plain, uninflated estimate.
            enc = self._cl100k()
            raw = (len(enc.encode(text, disallowed_special=())) if enc is not None
                   else math.ceil(len(text.encode("utf-8", "replace")) / _BYTES_PER_TOKEN))
            n = math.ceil(raw * APPROX_TOKENIZE_SAFETY_FACTOR) if self._mode == "approximate" else raw
        if len(self._cache) < 50_000:
            self._cache[key] = n
        return n

    def count_messages(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        """EXACT token count of a whole RENDERABLE request — a complete conversation as it
        would go over the wire (what usage.prompt_tokens will report). `tools` = the
        wire-format tools list the call carries (client `_tools_to_api_format` output) — the
        rendered tools block is typically the LARGEST structural cost (260 tokens for ONE
        small schema, measured live), dwarfing the +4/message overhead. vllm/llamacpp with
        _messages_exact count server-side and fail LOUD on a mid-session miss (same contract
        as count()). exact_local renders the GGUF chat template locally — message structure
        exact; the tools block is NOT rendered there (needs per-runtime template verification
        — Ollama re-renders with its own Go template) so `tools` is ignored, disclosed in the
        support matrix. Non-exact modes (off / approximate / older server builds) fall back to
        estimate_messages + a serialized-tools term.

        NOT for message FRAGMENTS: chat templates reject non-conversations (Qwen3.6 raises
        "No user query found" on a system-only list, live-hit at build_messages' tool-schema
        line), and the fail-loud contract turns that into a crashed turn. Budget/compaction
        arithmetic slices history into fragments — that spine uses estimate_messages."""
        if not messages:
            return 0  # a template render of [] is a server-side error, not a count
        messages = provider_messages(messages)
        # vLLM's /tokenize counts image parts itself (verified live 2026-10-06: == usage.prompt_tokens).
        # llama.cpp's /apply-template and the local GGUF render are text renders, so there the
        # pictures are charged by the patch formula on top of their text projection. The offline
        # estimator (off/approximate) reads parts natively inside estimate_messages.
        pictures = 0
        if self._mode in ("llamacpp", "exact_local") and any(isinstance(m.get("content"), list) for m in messages):
            pictures = sum(content_image_tokens(m.get("content")) for m in messages)
            messages = _text_only(messages)
        if not (self._mode in ("vllm", "llamacpp") and self._messages_exact):
            if self._mode == "exact_local":
                # The GGUF tokenizer renders the model's REAL chat template + tokenizes once — the
                # exact count the server produces (message structure incl. role markers / default
                # system prompt). Template-rejected shapes fall back inside GgufTokenizer.
                return self._gguf.count_messages(messages) + pictures
            return self.estimate_messages(messages) + pictures + (
                self.count(json.dumps(tools, default=str)) if tools else 0
            )
        key = "msgs:" + hashlib.sha1(
            json.dumps([messages, tools], sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return cached + pictures
        n = self._remote_count_messages(messages, tools, self._deadline())
        if n is None:
            raise self._tokenize_failure("message-level tokenize")
        if len(self._cache) < 50_000:
            self._cache[key] = n
        return n + pictures

    def estimate_messages(self, messages: list[dict]) -> int:
        """Structural token ESTIMATE for budget arithmetic — safe on ANY message fragment
        (compaction/eviction/trimming operate on history slices that no chat template would
        accept: system-only, assistant/tool-only, orphaned tool results). Sums exact per-
        content counts + a flat 4-token/message overhead — the pre-exact-mode contract every
        budget threshold was tuned against; never dials the message renderer, never raises on
        shape. exact_local delegates to the GGUF render (which falls back internally on
        template-rejected shapes). For the exact cost of a COMPLETE request, use
        count_messages."""
        # Pictures are charged by the patch formula (core.content) on the canonical list, whose
        # part-level _lh still carries the pixel size; the text goes through the usual counters.
        pictures = sum(content_image_tokens(m.get("content")) for m in messages)
        messages = provider_messages(messages)
        if self._mode == "exact_local":
            return self._gguf.count_messages(_text_only(messages)) + pictures
        total = pictures
        for msg in messages:
            total += 4  # message overhead tokens
            content = msg.get("content") or ""
            if isinstance(content, str):
                total += self.count(content)
            elif isinstance(content, list):
                total += sum(self.count(p.get("text") or "") for p in content
                             if isinstance(p, dict) and p.get("type") == "text")
            # tool_calls in assistant messages
            for tc in (msg.get("tool_calls") or []):
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                total += self.count(fn.get("name", ""))
                total += self.count(fn.get("arguments", ""))
        return total


class WindowProbe(NamedTuple):
    """What a runtime reports about `model`'s window: `served` (what a request is checked against
    now) and `trained` (what the weights were trained for). None is "the runtime did not say"."""

    served: int | None
    trained: int | None
    # The server's own default temperature, llama.cpp only (read from the one /props response); None
    # when the runtime did not report one. Spec 20 §7's "what is said" compares it to a configured rung.
    sampling: float | None = None


def _float(v: Any) -> float | None:
    """`v` as a finite, non-negative float, or None: a server body steers numbers only, never types
    (a bool, a string, a list, NaN, infinity or a negative is not a temperature)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) and f >= 0 else None


def _int(v: Any) -> int | None:
    """`v` as a positive int, or None: a server body steers numbers only, never types."""
    try:
        n = int(v) if v else 0
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n > 0 else None


def _gguf_trained(model: str, ptype: str) -> int | None:
    """The trained window from the model's own GGUF header (Ollama / LM Studio: their APIs report
    the served window, not the ceiling), or None when no local file resolves or it cannot be read."""
    try:
        from localharness.provider.gguf_header import read_header
        from localharness.agent.gguf_tokenizer import resolve_gguf_path

        path = resolve_gguf_path(model, ptype)
        return _int(read_header(path, {"context_length"}).get("context_length")) if path else None
    except Exception:  # GgufHeaderError, OSError (NotRegularFile too), a malformed value
        return None


def _probe_llamacpp(root: str, model: str, hk: dict[str, Any]) -> WindowProbe:
    import httpx

    served = trained = None
    try:
        items = [e for e in (httpx.get(f"{root}/models", timeout=3.0, **hk).json().get("data") or [])
                 if isinstance(e, dict)]
        entry = next((e for e in items if e.get("id") == model), items[0] if len(items) == 1 else None)
        meta = (entry or {}).get("meta") or {}
        served, trained = _int(meta.get("n_ctx")), _int(meta.get("n_ctx_train"))
    except Exception:
        served = trained = None
    # ONE /props GET per probe: the fallback for `served` and the server's default temperature come from this body.
    sampling = None
    try:
        props = httpx.get(f"{root.removesuffix('/v1')}/props", timeout=3.0, **hk).json()
        dgs = props.get("default_generation_settings")
        dgs = dgs if isinstance(dgs, dict) else {}
        if served is None:
            served = _int(dgs.get("n_ctx") or props.get("n_ctx"))
        params = dgs.get("params")
        sampling = _float(params.get("temperature")) if isinstance(params, dict) else None
        if sampling is None:
            sampling = _float(dgs.get("temperature"))
    except Exception:
        pass
    return WindowProbe(served, trained, sampling)


def _probe_ollama(root: str, model: str, hk: dict[str, Any]) -> WindowProbe:
    import httpx

    # Ollama's SERVED window is num_ctx (default 4096), NOT the model's trained max. /api/ps
    # reports the LOADED model's context_length = the actual served window (what truncates /
    # 400s mid-session). /api/show model_info "*.context_length" is the model CEILING — using
    # it OVER-reports and causes silent prompt truncation (the same unsafe direction we avoid
    # for LM Studio below). Read the served window only; not-loaded (Ollama lazy-loads on
    # first request) or older builds → None (disclose, never fabricate).
    served = None
    try:
        native = root.removesuffix("/v1")
        data = httpx.get(f"{native}/api/ps", timeout=3.0).json()
        for m in (data.get("models") or []):
            if model in (m.get("model"), m.get("name")):
                served = _int(m.get("context_length"))
                break
    except Exception:
        served = None
    return WindowProbe(served, _gguf_trained(model, "ollama"))


def _probe_lmstudio(root: str, model: str, hk: dict[str, Any]) -> WindowProbe:
    import httpx

    # LM Studio's native REST list reports loaded_context_length — the window the model was
    # actually LOADED with (≤ its max_context_length), i.e. what 400s mid-session. Read the
    # loaded window ONLY (never max_context_length: over-reporting would let the guard PASS a
    # too-big config). Not-loaded / older builds omit it → None.
    served = None
    try:
        native = root.removesuffix("/v1")
        data = httpx.get(f"{native}/api/v0/models", timeout=3.0).json()
        for m in (data.get("data") or []):
            if m.get("id") == model:
                served = _int(m.get("loaded_context_length"))
                break
    except Exception:
        served = None
    return WindowProbe(served, _gguf_trained(model, "lmstudio"))


WINDOW_TRY_SECONDS = 30.0
WINDOW_WAIT_SECONDS = 15.0


def _probe_openai(root: str, model: str, hk: dict[str, Any]) -> WindowProbe:
    import httpx

    def entry(timeout: float) -> dict[str, Any] | None:
        data = httpx.get(f"{root}/models", timeout=timeout, **hk).json()
        items = [e for e in (data.get("data") or []) if isinstance(e, dict)]
        # The id-matched entry, else the only one: a single-model server (vLLM, a llama-server behind
        # the wrong provider_type) whose id is an alias or a path still reports its window, as the
        # llama.cpp probe does.
        return next((e for e in items if e.get("id") == model), items[0] if len(items) == 1 else None)

    try:
        from localharness.provider.detector import is_local_endpoint

        local = is_local_endpoint(root)
        m = entry(WINDOW_TRY_SECONDS if local else 3.0)
        until = time.monotonic() + WINDOW_WAIT_SECONDS
        while local and m is not None and m.get("loaded") is False and (left := until - time.monotonic()) > 0:
            time.sleep(min(1.0, left))
            with contextlib.suppress(Exception):
                m = entry(3.0) or m
        if m is not None:
            val = m.get("max_model_len") or m.get("context_length")
            if val:
                return WindowProbe(_int(val), _int(val))
            meta = m.get("meta") or {}  # a llama-server behind a non-llamacpp provider_type
            return WindowProbe(_int(meta.get("n_ctx")), _int(meta.get("n_ctx_train")))
    except Exception:
        return WindowProbe(None, None)
    return WindowProbe(None, None)


def _probe_strata(root: str, model: str, hk: dict[str, Any]) -> WindowProbe:
    import httpx

    served = trained = None
    try:
        items = [e for e in (httpx.get(f"{root}/models", timeout=3.0, **hk).json().get("data") or [])
                 if isinstance(e, dict)]
        entry = next((e for e in items if e.get("id") == model), items[0] if len(items) == 1 else None)
        meta = (entry or {}).get("meta") or {}
        served, trained = _int(meta.get("n_ctx")), _int(meta.get("n_ctx_train"))
    except Exception:
        served = trained = None
    if served is None:
        try:
            served = _int(httpx.get(f"{root.removesuffix('/v1')}/health", timeout=3.0).json().get("max_context"))
        except Exception:
            pass
    return WindowProbe(served, trained)


def probe_window(
    base_url: str | None, model: str | None, provider_type: str | None = None, *,
    api_key: str | None = None,
) -> WindowProbe:
    """`model`'s served and trained window as its runtime's row probes it; None where it did not say. Never raises; blocking, so run it off the event loop."""
    if not (base_url and model):
        return WindowProbe(None, None)
    from localharness.provider.runtimes import row_of
    from localharness.provider.server import auth_headers
    headers = auth_headers(api_key)
    row = row_of((provider_type or "").lower())
    return (row.probe if row else _probe_openai)(
        base_url.rstrip("/"), model, {"headers": headers} if headers else {})


def probe_served_window(
    base_url: str | None, model: str | None, provider_type: str | None = None, *,
    api_key: str | None = None,
) -> int | None:
    """Served context window for `model`, or None when the runtime doesn't expose it (#31).

    The honest signal the /model refit needs: an int means "refit the budget to this", None
    means "unknowable — disclose, don't guess". Delegates to `probe_window` (per-runtime sources
    documented there) and returns its served half. Never raises."""
    return probe_window(base_url, model, provider_type, api_key=api_key).served


@dataclass
class TokenBudget:
    total_limit: int
    current_usage: int
    tool_schema_tokens: int
    headroom: int = 0
    # The configured per-reply output cap the reserve must hold (see response_reserve); None
    # keeps the flat floor. Threaded from ContextManager so every budget this pass computes
    # measures history against the same effective limit.
    max_response_tokens: int | None = None

    def __post_init__(self) -> None:
        self.headroom = self.effective_limit - self.current_usage - self.tool_schema_tokens

    @property
    def effective_limit(self) -> int:
        """The window minus the shared output reserve — what history may actually occupy.
        Every fraction below is denominated against THIS, not the raw window, so the 0.80/0.95
        triggers and the emergency floor measure the same budget and cannot invert."""
        return self.total_limit - response_reserve(self.total_limit, self.max_response_tokens)

    @property
    def usage_fraction(self) -> float:
        eff = self.effective_limit
        return (self.current_usage + self.tool_schema_tokens) / eff if eff > 0 else 1.0

    @property
    def needs_full_compact(self) -> bool:
        return self.usage_fraction >= 0.95


def _collect_valid_tool_ids(messages: list[Message]) -> set[str]:
    """Return the set of all tool_call IDs referenced in assistant tool_calls."""
    valid: set[str] = set()
    for m in messages:
        if m.get("role") == "assistant":
            for tc in (m.get("tool_calls") or []):
                tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                if tc_id:
                    valid.add(tc_id)
    return valid


def _repair_tool_pairing(messages: list[Message]) -> list[Message]:
    """Remove orphaned tool role messages. Returns new list; input unchanged."""
    valid_ids = _collect_valid_tool_ids(messages)
    result = []
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id", "") not in valid_ids:
            continue
        result.append(m)
    return result


# ANSI escape sequences (CSI + OSC) — terminal colour/cursor noise with no signal for the
# model; stripping them is free bytes under the same cap.
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")


def _clean_tool_output(text: str) -> str:
    """Deterministic, signal-preserving pre-clean for tool output: strip ANSI escapes,
    drop trailing per-line whitespace, collapse 3+ blank lines. Cheap (no model call), run
    before length measurement so the cap reflects real content."""
    text = _ANSI_RE.sub("", text)
    text = re.sub(r"[ \t]+(?=\n)", "", text)   # trailing whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)     # blank-line runs
    return text


def _head_tail(text: str, max_chars: int) -> str:
    """Keep the head AND tail of oversized output. Head-only truncation throws away the tail
    — exactly where exit codes, errors and test summaries live. 60% head / 40% tail."""
    head_chars = (max_chars * 6) // 10
    tail_chars = max_chars - head_chars
    elided = len(text) - head_chars - tail_chars
    return (
        text[:head_chars]
        + f"\n... [{elided} chars elided — head+tail kept] ...\n"
        + text[-tail_chars:]
    )


class ToolResultCapStage:
    """Stage 1: Pre-clean every tool result (ANSI/whitespace) and cap oversized ones with a
    head+tail keep (lossy first defense; the restorable page-out is the eviction stage).

    `max_chars` may be a callable returning the cap: it is resolved once per `apply`, which is how
    `start` and the bench hand the stage the context manager's live `tool_output_cap_chars`."""

    def __init__(self, max_chars: int | Callable[[], int] = 50_000) -> None:
        # An int, or a callable resolved on every `apply`: read it through `apply`, not as a number.
        self.max_chars = max_chars

    def apply(
        self,
        messages: list[Message],
        budget: TokenBudget,
        token_counter: TokenCounter,
    ) -> tuple[list[Message], bool]:
        cap = self.max_chars() if callable(self.max_chars) else self.max_chars
        result = []
        modified = False
        for m in messages:
            if m.get("role") == "tool":
                content = m.get("content") or ""
                cleaned = _clean_tool_output(content)
                if len(cleaned) > cap:
                    cleaned = _head_tail(cleaned, cap)
                if cleaned != content:
                    result.append({**m, "content": cleaned})
                    modified = True
                    continue
            result.append(m)
        return result, modified


class BoundaryGuardStage:
    """Stage 2: Repair orphaned tool_use/tool_result pairs."""

    def apply(
        self,
        messages: list[Message],
        budget: TokenBudget,
        token_counter: TokenCounter,
    ) -> tuple[list[Message], bool]:
        repaired = _repair_tool_pairing(messages)
        return repaired, repaired != messages


class SummaryCompactionStage:
    """Stage 3: Summarize middle messages at >= 80% context utilization, COMPACTING TO TARGET.

    MOVE 0c (coordinator ruling): triggering at 0.80 and landing "slightly lower" produced the
    SEMA-05 sawtooth (82→70→80→81→73 — re-trigger nearly every iteration). A fire must instead
    land utilization at `target_usage_fraction` (default 0.60), WIDENING the summarized span
    (halving the preserved head/tail, floors 1/2) and re-summarizing until the target is met or
    no safe cut remains. Hysteresis: trigger high, land low — real headroom per fire."""

    def __init__(
        self,
        preserve_first_n: int,
        preserve_last_n: int,
        llm_summarize_fn: Any = None,
        compact_md_path: Path | None = None,
        target_usage_fraction: float = COMPACTION_TARGET_USAGE_FRACTION,
        trigger_usage_fraction: float = DEFAULT_COMPACTION_TRIGGER_FRACTION,
    ) -> None:
        self.preserve_first_n = preserve_first_n
        self.preserve_last_n = preserve_last_n
        self.llm_summarize_fn = llm_summarize_fn
        self.compact_md_path = compact_md_path
        self.target_usage_fraction = target_usage_fraction
        self.trigger_usage_fraction = trigger_usage_fraction
        # (preserve_first_n, preserve_last_n) the LAST fire landed at — the widening loop below
        # may have halved them. ContextManager re-applies this span to the session's own history
        # to commit the summary there (see _commit_summary).
        self.last_span: tuple[int, int] | None = None

    async def apply(
        self,
        messages: list[Message],
        budget: TokenBudget,
        token_counter: TokenCounter,
    ) -> tuple[list[Message], bool]:
        self.last_span = None
        if budget.usage_fraction < self.trigger_usage_fraction:
            return messages, False
        if self.llm_summarize_fn is None:
            return messages, False

        # Mirror usage_fraction's math: message tokens must fit target*limit minus tool schemas.
        target_tokens = self.target_usage_fraction * budget.effective_limit - budget.tool_schema_tokens
        working = messages
        modified = False
        first_n, last_n = self.preserve_first_n, self.preserve_last_n
        while True:
            first_boundary = self._safe_cut_boundary(working, first_n, "forward")
            last_boundary = self._safe_cut_boundary(working, len(working) - last_n, "backward")
            middle = working[first_boundary:last_boundary] if last_boundary > first_boundary else []
            if len(middle) > 2:
                try:
                    summary_text = await self.llm_summarize_fn(middle)
                except Exception as exc:
                    log.warning("Summarization failed: %s. Stopping compaction at current state.", exc)
                    return working, modified
                sources = set()
                for message in middle:
                    metadata = message.get("_lh") or {}
                    if metadata.get("origin"):
                        sources.add(f"{metadata['origin']}:{metadata.get('subtype', 'unknown')}"[:80])
                    sources.update(str(s)[:80] for s in metadata.get("sources", []))
                summary_message = {
                    "role": "assistant", "content": f"{COMPACTION_SUMMARY_MARKER}{summary_text}",
                    "_lh": {"origin": "harness", "subtype": "compaction_summary",
                            "sources": sorted(sources)[:16]},
                }
                working = working[:first_boundary] + [summary_message] + working[last_boundary:]
                modified = True
                self.last_span = (first_n, last_n)
                if _writes_compact_md(self.compact_md_path):
                    _write_compact_md(self.compact_md_path, summary_text)
                log.info(
                    "Summary compaction: %d messages → 1 summary (preserve %d/%d)",
                    len(middle), first_n, last_n,
                )
                if token_counter.estimate_messages(working) <= target_tokens:
                    return working, modified  # landed at target — the point of the fire
            # Above target (or nothing summarizable at this width): WIDEN the span and retry.
            next_f, next_l = max(1, first_n // 2), max(2, last_n // 2)
            if next_f >= first_n and next_l >= last_n:
                return working, modified  # can't widen further / no safe cut remains
            first_n, last_n = min(first_n, next_f), min(last_n, next_l)

    def _safe_cut_boundary(self, messages: list[Message], start_idx: int, direction: str) -> int:
        return _safe_cut_boundary(messages, start_idx, direction)


def _safe_cut_boundary(messages: list[Message], start_idx: int, direction: str) -> int:
    """Find a safe cut boundary that does not split tool_use/tool_result pairs."""
    n = len(messages)
    start_idx = max(0, min(start_idx, n))

    if direction == "forward":
        i = start_idx
        while i < n:
            if _is_safe_cut_after(messages, i - 1):
                return i
            i += 1
        return start_idx
    else:  # backward
        i = start_idx
        while i > 0:
            if _is_safe_cut_after(messages, i - 1):
                return i
            i -= 1
        return start_idx


def _commit_summary(
    messages: list[Message], summary_message: Message, first_n: int, last_n: int,
) -> tuple[int, int] | None:
    """Write a fired summary back into the caller's history IN PLACE — the one mutation
    build_messages makes to its input, and the reason a long session stops re-summarizing.

    Until now a summary lived in one request and was thrown away: the session's own list only
    ever grew, every later build re-summarized a bigger middle with a fresh model call (three
    per turn, then the emergency floor cut history mechanically — #145, the owner's own
    diagnosis). The stage's contract is "keep the first `first_n` and last `last_n`, summarize
    the rest"; re-applying that span to the raw list — the same safe-cut rule, so no tool
    pair is split — collapses exactly the region the summary covered, without mapping through
    the evicted/capped view the stage saw. Rolling: a previous summary sitting in the middle
    is summarized into the new one, so the prompt carries ONE summary and the head stays the
    first messages of the session (the task statement). Committed only when the summary is
    shorter than what it replaces — a bloating summarizer never makes history bigger.
    Returns (index of the summary in `messages`, messages removed), or None if nothing was
    committed."""
    if not isinstance(messages, list):
        return None
    fb = _safe_cut_boundary(messages, first_n, "forward")
    lb = _safe_cut_boundary(messages, len(messages) - last_n, "backward")
    if lb - fb < 2:
        return None
    replaced = sum(len(text_of(m.get("content") or "")) for m in messages[fb:lb])
    if len(summary_message.get("content") or "") >= replaced:
        return None
    messages[fb:lb] = [dict(summary_message)]
    return fb, lb - fb - 1


class FullAutoCompactStage:
    """Stage 4: Emergency full-session compaction at >= 95% utilization.

    INVARIANT this stage depends on: forced_budget in apply() below must always evaluate to a
    usage_fraction >= the inner SummaryCompactionStage's OWN trigger_usage_fraction, or that
    stage's own gate (`if budget.usage_fraction < self.trigger_usage_fraction: return`) no-ops
    the forced call — silently skipping this designed last resort once this stage's own >=0.95
    gate has already been cleared, and reopening the ordering hole v0.12.7 closed (the
    hard-truncation floor firing before this stage ever gets a chance). Rather than a fixed
    constant (a hardcoded 0.81 previously sat BELOW a configurable trigger raised above ~0.81 on
    some window sizes), forced_budget is derived FROM the configured trigger plus a small margin
    — so the invariant holds for every value ContextConfig.compaction_threshold_pct accepts
    (50–99), by construction, with no schema cap required. At the historical default trigger
    (0.80) this reproduces the exact former forced value (0.81) byte-for-byte.
    """

    def __init__(
        self,
        llm_summarize_fn: Any = None,
        compact_md_path: Path | None = None,
        target_usage_fraction: float = COMPACTION_TARGET_USAGE_FRACTION,
        trigger_usage_fraction: float = DEFAULT_COMPACTION_TRIGGER_FRACTION,
    ) -> None:
        self.llm_summarize_fn = llm_summarize_fn
        self.compact_md_path = compact_md_path
        # Use aggressive boundaries for emergency compaction. forced_budget in apply() is
        # derived from this SAME trigger_usage_fraction (see the class docstring's invariant),
        # so keep both in sync through the one instance rather than a second, drifting copy.
        self._summary_stage = SummaryCompactionStage(
            preserve_first_n=1,
            preserve_last_n=2,
            llm_summarize_fn=llm_summarize_fn,
            compact_md_path=compact_md_path,
            target_usage_fraction=target_usage_fraction,
            trigger_usage_fraction=trigger_usage_fraction,
        )

    async def apply(
        self,
        messages: list[Message],
        budget: TokenBudget,
        token_counter: TokenCounter,
    ) -> tuple[list[Message], bool]:
        if budget.usage_fraction < 0.95:
            return messages, False
        # Reuse SummaryCompactionStage with aggressive settings, forcing it to fire. The forced
        # fraction is the configured trigger PLUS a small margin (never the trigger itself, so
        # int() truncation below can't land exactly on the boundary) — guaranteed to clear the
        # inner stage's own `usage_fraction < trigger_usage_fraction` gate for any trigger the
        # schema allows (50–99; capped at 0.999 so it's never itself an invalid usage_fraction).
        forced_fraction = min(0.999, self._summary_stage.trigger_usage_fraction + 0.01)
        forced_budget = TokenBudget(
            total_limit=budget.total_limit,
            current_usage=int(budget.effective_limit * forced_fraction),
            tool_schema_tokens=0,
            max_response_tokens=budget.max_response_tokens,
        )
        out = await self._summary_stage.apply(messages, forced_budget, token_counter)
        self.last_span = self._summary_stage.last_span
        return out


class CompactionPipeline:
    """Runs the 4 compaction stages. FIX 2 (root cause A): the stages are split into DETERMINISTIC
    (ToolResultCapStage, BoundaryGuardStage — cheap, non-LLM) and LLM (SummaryCompactionStage,
    FullAutoCompactStage). build_messages runs the deterministic stages on every over-threshold
    pass, but only the LLM stages consume the per-turn fire budget — so oversized tool results are
    always capped, even after the fire cap is spent. `run()` still runs ALL stages (back-compat).

    `tool_result_cap` may be a callable read on every apply (the context manager's live
    `tool_output_cap_chars`), so the cap follows the window the model has now."""

    def __init__(
        self,
        token_counter: TokenCounter,
        tool_result_cap: int | Callable[[], int] = 50_000,
        preserve_first_n: int = 4,
        preserve_last_n: int = 8,
        llm_summarize_fn: Any = None,
        compact_md_path: Path | None = None,
        target_usage_fraction: float = COMPACTION_TARGET_USAGE_FRACTION,
        trigger_usage_fraction: float = DEFAULT_COMPACTION_TRIGGER_FRACTION,
    ) -> None:
        self._token_counter = token_counter
        self._deterministic_stages: list = [
            ToolResultCapStage(max_chars=tool_result_cap),
            BoundaryGuardStage(),
        ]
        self._llm_stages: list = [
            SummaryCompactionStage(
                preserve_first_n=preserve_first_n,
                preserve_last_n=preserve_last_n,
                llm_summarize_fn=llm_summarize_fn,
                compact_md_path=compact_md_path,
                target_usage_fraction=target_usage_fraction,
                trigger_usage_fraction=trigger_usage_fraction,
            ),
            FullAutoCompactStage(
                llm_summarize_fn=llm_summarize_fn,
                compact_md_path=compact_md_path,
                target_usage_fraction=target_usage_fraction,
                trigger_usage_fraction=trigger_usage_fraction,
            ),
        ]
        self._stages: list = self._deterministic_stages + self._llm_stages
        self.last_span: tuple[int, int] | None = None  # span of the last LLM stage that fired

    async def _run_stages(
        self, stages: list, messages: list[Message], budget: TokenBudget,
    ) -> tuple[list[Message], bool]:
        import inspect
        any_modified = False
        working = messages
        for stage in stages:
            call = stage.apply(working, budget, self._token_counter)
            if inspect.iscoroutine(call):
                result, modified = await call
            else:
                result, modified = call
            if modified:
                working = result
                any_modified = True
                self.last_span = getattr(stage, "last_span", None) or self.last_span
                # Recompute budget after modification
                new_usage = self._token_counter.estimate_messages(working)
                budget = TokenBudget(
                    total_limit=budget.total_limit,
                    current_usage=new_usage,
                    tool_schema_tokens=budget.tool_schema_tokens,
                    max_response_tokens=budget.max_response_tokens,
                )
        return working, any_modified

    async def run(
        self, messages: list[Message], budget: TokenBudget,
    ) -> tuple[list[Message], bool]:
        """Run ALL stages (deterministic + LLM). Retained for back-compat / direct callers."""
        return await self._run_stages(self._stages, messages, budget)

    async def run_deterministic(
        self, messages: list[Message], budget: TokenBudget,
    ) -> tuple[list[Message], bool]:
        """Cheap non-LLM stages (tool-result cap + boundary guard) — safe to run every pass."""
        return await self._run_stages(self._deterministic_stages, messages, budget)

    async def run_llm(
        self, messages: list[Message], budget: TokenBudget,
    ) -> tuple[list[Message], bool]:
        """LLM-calling stages (summary + full-auto) — these consume the per-turn fire budget."""
        self.last_span = None
        return await self._run_stages(self._llm_stages, messages, budget)


def _is_safe_cut_after(messages: list[Message], idx: int) -> bool:
    """Return True if it's safe to cut the message list after index idx."""
    if idx < 0:
        return True  # beginning of list is safe
    msg = messages[idx]
    role = msg.get("role")
    # Safe after a user message
    if role == "user":
        return True
    # Safe after a tool result (last one in a batch means all results collected)
    if role == "tool":
        # Check if the next message (if any) is also a tool result
        next_idx = idx + 1
        if next_idx < len(messages) and messages[next_idx].get("role") == "tool":
            return False  # more tool results follow — not a safe boundary
        return True
    # Safe after an assistant message with no tool_calls
    if role == "assistant" and not msg.get("tool_calls"):
        return True
    return False


def _hard_truncate_to_budget(
    messages: list[Message], max_msg_tokens: int, token_counter: TokenCounter,
    as_sent: Callable[[list[Message]], list[Message]] = lambda messages: messages,
) -> tuple[list[Message], int]:
    """MOVE 0c emergency floor (coordinator ruling: overflow must be IMPOSSIBLE). Drop the OLDEST
    user-turn EXCHANGES — a user message through everything before the NEXT user message — until
    the message tokens, counted on `as_sent` of what is left, fit `max_msg_tokens`.
    FIX 1 (root cause B): the deletion unit is a WHOLE exchange, never a lone user message. Dropping just the oldest user would leave
    [system, assistant, tool, ...] with no leading user turn, which the OpenAI-compatible server
    rejects with HTTP 400 (discarding the whole turn). A user message and its response only ever
    drop together, so the survivor always begins with a user turn. The leading system message is
    never dropped, and a single remaining exchange is never emptied (content-shrink is the next
    resort). Pairing is repaired at the end as a belt. Returns (truncated_messages, n_dropped).
    Lossy by design — the fallback that runs only when compaction could not get back under budget."""
    working = list(messages)
    start = 1 if working and working[0].get("role") == "system" else 0
    dropped = 0
    while token_counter.estimate_messages(as_sent(working)) > max_msg_tokens and len(working) - start > 1:
        first_user = next(
            (i for i in range(start, len(working)) if working[i].get("role") == "user"), None
        )
        if first_user is None:
            break  # no user exchange to drop — only content-shrink can reduce further
        next_user = next(
            (i for i in range(first_user + 1, len(working)) if working[i].get("role") == "user"),
            None,
        )
        if next_user is None:
            break  # a single exchange remains — never empty it; shrink its content instead
        dropped += next_user - start
        del working[start:next_user]
    return _repair_tool_pairing(working), dropped


def _shrink_content_to_budget(
    messages: list[Message], max_msg_tokens: int, token_counter: TokenCounter,
    min_chars: int = 200,
) -> tuple[list[Message], bool]:
    """FIX 3 true last resort: when the un-droppable remnant (system + the final message) still
    exceeds budget, dropping whole exchanges cannot help — so head+tail truncate message BODIES
    (largest first, reusing `_head_tail`) until the total fits. Keeps every message (unlike
    dropping) but shrinks the bytes, each with the visible elision marker. Returns
    (new list, shrunk_any). Residual risk: if even the markers exceed budget it returns the
    smallest it could reach (the `min_chars` floor) — genuine overflow is only possible below that."""
    working = list(messages)
    # #124: an empty span has nothing to shrink. estimate_messages([]) == 0, so any NEGATIVE budget
    # (reachable: effective_limit - tool_tokens when the tools block exceeds the window) entered the
    # loop below and max(range(0)) raised ValueError, crashing the turn the floor exists to save.
    if not working:
        return working, False
    shrunk_any = False
    guard, limit = 0, len(working) * 16 + 32
    while token_counter.estimate_messages(working) > max_msg_tokens and guard < limit:
        guard += 1
        i = max(range(len(working)), key=lambda k: len(text_of(working[k].get("content") or ""))
                + content_image_tokens(working[k].get("content")) * 4)
        content = working[i].get("content") or ""
        if isinstance(content, list):
            # The floor drops the pictures before it cuts text — named in the text that stays,
            # never silent (a model told "this screenshot" with none attached invents one).
            working[i] = {**working[i], "content": drop_images(content)}
            shrunk_any = True
            continue
        if len(content) <= min_chars:
            break  # largest body already minimal — no further shrink possible
        shrunk = _head_tail(content, max(min_chars, len(content) // 2))
        if len(shrunk) >= len(content):
            break  # marker overhead dominates — cannot make progress
        working[i] = {**working[i], "content": shrunk}
        shrunk_any = True
    return working, shrunk_any


class _CompactDisabled:
    """The type of ``COMPACT_DISABLED``. One instance, compared by identity."""

    __slots__ = ()

    def __repr__(self) -> str:  # so a stray value in a log or traceback names itself
        return "COMPACT_DISABLED"


COMPACT_DISABLED = _CompactDisabled()
"""This session has NO compact.md — do not read one, do not write one, do not derive a default.

``None`` could not say this. It is the "nothing was configured" value, which the reader turns into
a default path — so bench, which passed None to mean "no prior-session context", inherited the
operator's own agent compact.md instead (F7). The two meanings now have two spellings.
"""


def _writes_compact_md(path: Any) -> bool:
    """Is `path` a real compact.md target? False for None (unset) and for COMPACT_DISABLED."""
    return path is not None and path is not COMPACT_DISABLED


def _write_compact_md(path: Path, content: str) -> None:
    """Atomically write content to compact.md."""
    atomic_write_text(path, content)


_NOT_LOADED = ", so your last session's summary is not loaded"


def load_compact_md(compact_md_path: Path) -> Message | None:
    """Load compact.md from disk and return as a system message, or None if not found."""
    content = (read_capped_text(compact_md_path, MAX_REFERENCE_BYTES, effect=_NOT_LOADED) or "").strip()
    return {"role": "system", "content": f"[Prior Session Context]\n{content}"} if content else None


def render_summarizer_input(messages: list, max_input_chars: int | None = None) -> str:
    """The middle span as the summarizer sees it: one line per message, each cut to
    SUMMARIZER_MESSAGE_CHARS — a previous summary carried whole — and the total held under
    `max_input_chars` by cutting every ordinary line down (floor SUMMARIZER_MIN_MESSAGE_CHARS)
    before, as a last resort, cutting the tail of the rendering itself."""
    def prefix(m: Any) -> str:
        metadata = m.get("_lh") or {}
        if metadata.get("origin") in {"human", "harness"}:
            return f"[{m.get('role', '?')}; {metadata['origin']}:{metadata.get('subtype', 'unknown')}]: "
        return f"[{m.get('role', '?')}]: "

    def carried(m: Any) -> bool:
        return text_of(m.get("content") or "").startswith(COMPACTION_SUMMARY_MARKER)

    def line(m: Any, cap: int) -> str:
        content = text_of(m.get("content") or "")  # the summarizer reads "[image: 1920×1080 png]"
        return prefix(m) + (content if carried(m) else content[:cap])
    text = "\n".join(line(m, SUMMARIZER_MESSAGE_CHARS) for m in messages)
    if max_input_chars is None or len(text) <= max_input_chars:
        return text
    # What the cap cannot touch: every prefix and newline, and the carried summaries whole.
    fixed = sum(len(prefix(m)) + 1 + (len(text_of(m.get("content") or "")) if carried(m) else 0)
                for m in messages)
    ordinary = sum(1 for m in messages if not carried(m))
    cap = max(SUMMARIZER_MIN_MESSAGE_CHARS, (max_input_chars - fixed) // max(1, ordinary))
    text = "\n".join(line(m, cap) for m in messages)
    return text[:max_input_chars]  # only the 80-char floor can still push it over


def make_compaction_summarize_fn(llm: Any, max_input_chars: int | None = None) -> Any:
    """Build the `llm_summarize_fn` for SummaryCompactionStage: render the middle messages and ask
    the model for a dense summary. `max_input_chars` (see summarizer_input_chars) keeps the
    summarizer's own request inside the window it is clearing.

    The (message, usage) unpack is LOAD-BEARING and shared by start_cmd + the bench runner so it
    lives in ONE tested place: `complete()` returns a (message, usage) TUPLE, and a bare
    `result.content` on that tuple silently raised → SummaryCompactionStage.apply swallowed it →
    summary-compaction was DEAD in prod AND bench (caught only by a live dogfood, no regression
    test). test_compaction_summarize_unpacks_tuple pins it OUTSIDE the swallow."""
    async def summarize(messages: list) -> str:
        prompt = [
            {"role": "system", "content": (
                "Summarize the following conversation history concisely. Preserve key facts, "
                "decisions, and tool results. Distinguish human requirements from harness "
                "control messages and tool observations; never attribute harness feedback to "
                "the user. Output a dense summary paragraph."
            )},
            {"role": "user", "content": render_summarizer_input(messages, max_input_chars)},
        ]
        # Internal summarizer call — thinking off per-request (scoped #11 exception):
        # its bounded completion must yield the summary, not hidden CoT.
        # #18: stream at the transport level (read timeout applies between chunks, not across
        # the whole summary). stream_complete returns the same (message, usage) tuple.
        result = await llm.stream_complete(prompt, tools=None, disable_thinking=True)
        msg = result[0] if isinstance(result, tuple) else result  # (message, usage) tuple — DO NOT regress
        return (getattr(msg, "content", "") or "")
    return summarize


def context_size_kwargs(ctx_cfg: Any) -> dict[str, Any]:
    """The `ContextManager` keywords that carry a ContextConfig-shaped object's tool-output sizes
    and ratios, read duck-typed (this module does not import the config models). `start`, the
    bench and the migration test all map config to the manager through this one place; the raw
    configured values go in (an unset size stays None), never a resolved number."""
    return {
        "tool_output_chars": getattr(ctx_cfg, "max_tool_output_chars", None),
        "tool_output_ratio": getattr(ctx_cfg, "tool_output_ratio", TOOL_OUTPUT_RATIO_DEFAULT),
        "tool_evict_threshold_chars": getattr(ctx_cfg, "tool_result_evict_threshold_chars", None),
        "evict_ratio": getattr(ctx_cfg, "evict_ratio", EVICT_RATIO_DEFAULT),
        "result_cap_ratio": getattr(ctx_cfg, "result_cap_ratio", RESULT_CAP_RATIO_DEFAULT),
    }


class ContextManager:
    """Manages message list preparation for LLM requests.

    repair_tool_pairing is called on every build_messages call to ensure
    no orphaned tool_result messages are sent to the LLM (which causes HTTP 400).
    """

    def __init__(
        self,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        preserve_first_n: int = 4,
        preserve_last_n: int = 8,
        pipeline: CompactionPipeline | None = None,
        bus: Any = None,
        agent_id: str = "",
        session_id: str = "",
        eviction_store: "ContentStore | None" = None,
        content_store: "ContentStore | None" = None,
        tool_evict_threshold_chars: int | None = TOOL_EVICT_THRESHOLD_CHARS,
        tool_evict_enabled: bool = True,
        token_counter: "TokenCounter | None" = None,
        compaction_trigger_fraction: float = DEFAULT_COMPACTION_TRIGGER_FRACTION,
        max_response_tokens: int | None = None,
        result_origin: Callable[[str, dict], Origin] | None = None,
        host: Callable[[str], Literal["dangerous", "safe"]] | None = None,
        tool_output_chars: int | None = None,
        tool_output_ratio: float = TOOL_OUTPUT_RATIO_DEFAULT,
        evict_ratio: float = EVICT_RATIO_DEFAULT,
        result_cap_ratio: float = RESULT_CAP_RATIO_DEFAULT,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        # The configured per-reply output cap; sizes the shared reply reserve (response_reserve).
        self.max_response_tokens = max_response_tokens
        self.preserve_first_n = preserve_first_n
        self.preserve_last_n = preserve_last_n
        self._pipeline = pipeline
        # THE gate for whether the (LLM-calling) compaction pipeline may fire this pass —
        # previously hardcoded via TokenBudget.needs_summary_compact (>= 0.80, dead config: see
        # DEFAULT_COMPACTION_TRIGGER_FRACTION's docstring). Mirrors ContextConfig.
        # compaction_threshold_pct/100 when start_cmd threads it through; defaults to the
        # historical 0.80 for every direct construction (unit tests included).
        self._compaction_trigger_fraction = compaction_trigger_fraction
        self._eviction_store = eviction_store
        # The unified per-agent content store: web pages, evicted bodies, granted handles. ALWAYS
        # present (the web/verb tools bind to it). `_eviction_store` stays the explicit-only signal
        # that gates large-tool-result eviction — the root has a tool_result_get to restore; a child
        # does not, so a child must not stub bodies it could never re-pull.
        self._content_store = content_store if content_store is not None else (
            eviction_store if eviction_store is not None else ContentStore()
        )
        # The three tool-output sizes. An explicit integer (tool_output_chars /
        # tool_evict_threshold_chars) is used as written; None means the ratio of the LIVE
        # max_context_tokens, resolved at use by the methods below — never cached here. A direct
        # construction that passes no eviction keyword keeps the historical 8,000.
        self._tool_output_chars = tool_output_chars
        self._tool_output_ratio = tool_output_ratio
        self._tool_evict_threshold_chars = tool_evict_threshold_chars
        self._evict_ratio = evict_ratio
        self._result_cap_ratio = result_cap_ratio
        self._tool_evict_enabled = tool_evict_enabled
        # How an evicted body's origin is read: the producing tool's declared result_origin
        # (ToolRegistry.result_origin, wired by start and bench); unwired, every body is untrusted.
        self._result_origin = result_origin or _fail_closed_origin
        # How a superseded failure is judged droppable: the producing tool's declared host
        # (ToolRegistry.host, wired by start and bench); unwired, every tool counts as dangerous
        # and nothing is ever dropped from the request view.
        self._host = host or _fail_closed_host
        self._token_counter = token_counter or TokenCounter()
        self._bus = bus
        self._agent_id = agent_id
        # Set by build_messages: the summary a fire produced this build (None: no fire), and
        # where it was committed into the caller's history as (index, messages removed) — the
        # loop moves its turn-start index by it (None: nothing committed).
        self.last_fire_summary: str | None = None
        self.last_commit: tuple[int, int] | None = None
        self._session_id = session_id
        self._iteration = 0
        # MOVE 0c: `_compaction_fires` counts summary compactions in the current turn (backstop
        # cap; reset per turn by reset_compaction_guard). No must-shrink latch exists (coordinator
        # ruling): compaction is never switched off — compact-to-target + the emergency floor in
        # build_messages own the not-shrinking case.
        self._compaction_fires = 0
        # Emergency-floor fires in the current turn. Fire 1 is the designed last resort; fire 2+ is
        # a different, actionable signal (see build_messages). Same turn scope as the fire cap.
        self._emergency_fires = 0
        # #134: tool_call ids of the tool_result_get calls ALREADY in history at the start of the
        # current turn — their bodies are a prior turn's restores and stay evictable. None = the
        # turn's baseline has not been taken yet (set on the turn's first build_messages).
        self._pre_turn_restore_ids: set[str] | None = None

    def set_iteration(self, iteration: int) -> None:
        """Allow the agentic loop to bump iteration so CompactionTriggered events carry it."""
        self._iteration = int(iteration)

    def set_session_id(self, session_id: str) -> None:
        """Allow the agentic loop to set the session so CompactionTriggered events carry it."""
        self._session_id = str(session_id)

    def tool_output_cap_chars(self) -> int:
        """The most characters of one tool result the compaction pipeline keeps (head+tail). An
        explicit `tool_output_chars` is used as written; otherwise `tool_output_ratio` of the live
        window in characters, never below TOOL_OUTPUT_FLOOR_CHARS. Read on every use, so an
        overflow shrink or a /model refit changes the next build's cap."""
        if self._tool_output_chars is not None:
            return self._tool_output_chars
        return max(
            TOOL_OUTPUT_FLOOR_CHARS,
            int(self.max_context_tokens * self._tool_output_ratio) * APPROX_CHARS_PER_TOKEN,
        )

    def evict_threshold_chars(self) -> int:
        """The body size above which a tool result becomes eligible for eviction to a stub. An
        explicit `tool_evict_threshold_chars` is used as written; otherwise `evict_ratio` of the
        live window in characters, never below TOOL_EVICT_FLOOR_CHARS."""
        if self._tool_evict_threshold_chars is not None:
            return self._tool_evict_threshold_chars
        return max(
            TOOL_EVICT_FLOOR_CHARS,
            int(self.max_context_tokens * self._evict_ratio) * APPROX_CHARS_PER_TOKEN,
        )

    def result_cap_chars(self) -> int:
        """What one tool result may put into the conversation at all (the tool registry's result
        cap): `result_cap_ratio` of the live window in characters, never below
        RESULT_CAP_FLOOR_CHARS. There is no explicit-integer config for it."""
        return max(
            RESULT_CAP_FLOOR_CHARS,
            int(self.max_context_tokens * self._result_cap_ratio) * APPROX_CHARS_PER_TOKEN,
        )

    def window_overflow(self, served_limit: int | None, request_tokens: int) -> int:
        """The server refused a request as larger than its window: learn the window and keep
        it for the rest of the session (a served window does not grow back). `served_limit` is
        the number the server named, if it named one; otherwise the refused request's own size
        is the best upper bound there is — the next build then sits at or over 100 % of it and
        compaction lands it at target (response_reserve scales down for small windows, so even
        llama.cpp's default 4096 is a window the harness can plan against). Returns the window
        now in force."""
        candidate = served_limit or request_tokens
        if 0 < candidate < self.max_context_tokens:
            log.warning(
                "context window overflow: the server refused a ~%d-token request; window %d -> %d "
                "for the rest of this session (served limit %s)",
                request_tokens, self.max_context_tokens, candidate, served_limit or "not named",
            )
            self.max_context_tokens = candidate
        return self.max_context_tokens

    def reset_compaction_guard(self) -> None:
        """The agentic loop's per-turn reset (the only turn-boundary signal the manager gets).
        MOVE 0c: the summary-compaction fire cap re-arms (a new turn earns fresh attempts).
        #134: restore pins expire — the next turn re-baselines, so a body restored in a past
        turn is ordinary evictable content again and pins never become permanent bloat.
        The emergency-floor escalation counter is turn-scoped for the same reason: a new turn is a
        new workload, so it must not inherit the previous turn's fire count."""
        self._compaction_fires = 0
        self._pre_turn_restore_ids = None
        self._emergency_fires = 0
        self._content_store.clear_active_references()

    def ensure_active_references(
        self, messages: list[Message], tool_schemas: list[dict] | None = None,
        *, enforce_budget: bool = False,
    ) -> list[Message]:
        """Validate the final packed request, restoring missing snapshots as paired tool data.

        Run after all lossy transforms and again after caller request-only additions. A
        failure blocks this step once, without another inference or a restore/evict loop.
        Ordinary requests do no additional counting or storage work here.
        """
        references = self._content_store.active_references
        if not references and not enforce_budget:
            return messages
        packed = self.repair_tool_pairing(messages)
        for reference in references:
            body = self._content_store.get(reference.handle)
            if body is None or _content_handle(body) != reference.revision:
                raise ActiveReferenceError(
                    "Required reference snapshot is unavailable; read it again or narrow the step."
                )
            # A full result remains available even when the request-only eviction ledger or
            # the run's budget note (both harness-appended suffixes, never model text) was
            # appended to it. A substring of a summary or a truncated body is not proof.
            if any(
                m.get("role") == "tool" and (
                    m.get("content") == body
                    or (m.get("content") or "").startswith(
                        (body + "\n\n[out of view:", body + "\n\n[budget:"))
                ) for m in packed
            ):
                continue
            call_id = "lh-ref-" + _content_handle(
                f"{self._content_store.active_step}:{reference.source}:{reference.revision}"
            )
            packed.extend([
                {
                    "role": "assistant", "content": "Restoring a required reference snapshot.",
                    "_lh": {"origin": "harness", "subtype": "active_reference"},
                    "tool_calls": [{
                        "id": call_id, "type": "function",
                        "function": {"name": "tool_result_get", "arguments": json.dumps({
                            "id": reference.handle, "active_step": self._content_store.active_step,
                            "source": reference.source,
                        })},
                    }],
                },
                {"role": "tool", "tool_call_id": call_id, "content": body},
            ])
        # Use the same tool wire conversion as the provider, including schema overhead.
        from localharness.provider.client import _tools_to_api_format
        wire_tools = _tools_to_api_format(tool_schemas)[0] if tool_schemas else None
        usage = self._token_counter.count_messages(provider_messages(packed), tools=wire_tools)
        # The local GGUF template currently ignores tool schemas; conservatively add them.
        if self._token_counter.mode == "exact_local" and wire_tools:
            usage += self._token_counter.count(json.dumps(wire_tools))
        reserve = response_reserve(self.max_context_tokens, self.max_response_tokens)
        if self.max_context_tokens > 0 and usage + reserve > self.max_context_tokens:
            raise ActiveReferenceOverflow(
                "Active step and the complete prompt cannot fit with reply reserve; "
                "split or narrow the active step."
            )
        return packed

    def _restore_pins(self, messages: list[Message]) -> frozenset[str]:
        """#134: tool_call ids of THIS turn's tool_result_get calls — the restored bodies the
        usage-fraction eviction pass must not take back. The turn's FIRST call baselines what
        history already carried (prior turns' restores: evictable), so pins are turn-scoped.
        Called on every build_messages pass, not only when the eviction gate is armed: a restore
        made while usage sat below the gate must still be pinned once usage re-crosses it."""
        ids = _tool_call_ids_named(messages, _RESTORE_TOOLS)
        if self._pre_turn_restore_ids is None:
            self._pre_turn_restore_ids = ids
            return frozenset()
        return frozenset(ids - self._pre_turn_restore_ids)

    def repair_tool_pairing(self, messages: list[Message]) -> list[Message]:
        """Remove orphaned tool role messages.

        An orphaned tool message is one whose tool_call_id does not appear in
        any preceding assistant message's tool_calls list.
        Returns a new list — input is never modified.
        """
        return _repair_tool_pairing(messages)

    async def build_messages(
        self,
        messages: list[Message],
        tool_schemas: list[dict] | None = None,
        *,
        compact: bool = True,
        gate_family: Callable[[str], str | None] | None = None,
    ) -> tuple[list[Message], TokenBudget]:
        """Return repaired messages + budget snapshot for the request that will be sent.

        Budget reflects post-compaction state so callers (heartbeat emitter) see the
        actual size of the next outgoing request. Budget is always returned (never None).
        `compact=False` skips the summary pipeline and raises ActiveReferenceOverflow where the
        emergency floor would truncate: the request is sent whole or not at all.
        """
        # Wire safety: no message may reach the payload with content=None — vLLM's
        # request validation 400s on it ('Input should be a valid string'). Covers
        # reasoning-parser tool turns plus persisted/legacy history, for ANY role;
        # only None is rewritten (tool_calls and string content pass untouched).
        copied = [
            {**m, "content": ""} if m.get("content") is None else m for m in messages
        ]
        self.last_fire_summary = None
        self.last_commit = None
        repaired = self.repair_tool_pairing(copied)
        restore_pins = self._restore_pins(repaired)
        tool_tokens = schema_tokens(self._token_counter, tool_schemas)

        # Stale-web eviction: cheap, deterministic, runs BEFORE LLM compaction so bulky
        # page bodies never trigger the expensive path. Threshold-gated (Manus caveat:
        # don't rewrite history — and invalidate the KV cache — every turn).
        evict_check = TokenBudget(
            total_limit=self.max_context_tokens,
            current_usage=self._token_counter.estimate_messages(repaired),
            tool_schema_tokens=tool_tokens,
            max_response_tokens=self.max_response_tokens,
        )
        if evict_check.usage_fraction >= WEB_EVICT_USAGE_FRACTION:
            repaired, evicted = _evict_stale_web_results(repaired)
            if evicted:
                log.info(
                    "evicted %d stale web result(s) at %.0f%% context usage",
                    evicted, evict_check.usage_fraction * 100,
                )

        # Generalized large-tool-result eviction: any bulky non-web result body is moved to
        # the ContentStore (deterministic content-hash id) and replaced with a restorable
        # stub the model can re-pull via tool_result_get. Under the threshold only a file's
        # own stub is used. A big body the model wrote gives way at any usage. Skipped if no
        # store wired or the toggle is off.
        if self._tool_evict_enabled and self._eviction_store is not None:
            half_full = evict_check.usage_fraction >= TOOL_EVICT_USAGE_FRACTION
            offered = {t.name for t in tool_schemas or ()}
            repaired, t_evicted = _evict_large_tool_results(
                repaired, self._eviction_store,
                threshold_chars=self.evict_threshold_chars(),
                protect_budget_chars=int(
                    self.max_context_tokens * TOOL_EVICT_PROTECT_BUDGET_FRACTION
                ) * APPROX_CHARS_PER_TOKEN if half_full else None,
                pinned_call_ids=restore_pins,
                result_origin=self._result_origin,
                tools=offered,
                only_stubbed=not half_full,
            )
            if t_evicted:
                log.info(
                    "evicted %d large tool result(s) to restorable stubs at %.0f%% usage "
                    "(%d restored this turn held pinned)",
                    t_evicted, evict_check.usage_fraction * 100, len(restore_pins),
                )
            repaired = _evict_written_bodies(
                repaired, self._eviction_store, threshold_chars=self.evict_threshold_chars(), tools=offered)

        if compact and self._pipeline is not None:
            pre_usage = self._token_counter.estimate_messages(repaired)
            pre_budget = TokenBudget(
                total_limit=self.max_context_tokens,
                current_usage=pre_usage,
                tool_schema_tokens=tool_tokens,
                max_response_tokens=self.max_response_tokens,
            )
            if pre_budget.usage_fraction >= self._compaction_trigger_fraction:
                pre_frac = pre_budget.usage_fraction  # before any compaction this pass
                # FIX 2 (root cause A): the cheap DETERMINISTIC stages (tool-result cap + boundary
                # guard) run on EVERY over-threshold build — no LLM, no fire budget — so oversized
                # tool results are always capped, even after the per-turn LLM fire cap is spent.
                repaired, det_modified = await self._pipeline.run_deterministic(repaired, pre_budget)
                if det_modified:
                    pre_budget = TokenBudget(
                        total_limit=self.max_context_tokens,
                        current_usage=self._token_counter.estimate_messages(repaired),
                        tool_schema_tokens=tool_tokens,
                        max_response_tokens=self.max_response_tokens,
                    )
                # Only the LLM-calling stages consume the fire budget. MOVE 0c: compaction is NEVER
                # latched off — a fire that fails to shrink is the stage's compact-to-target problem
                # (it widens the span), and the emergency floor below makes overflow impossible.
                if self._compaction_fires >= MAX_COMPACTION_FIRES_PER_TURN:
                    log.debug(
                        "compaction guard: LLM fire cap reached this turn (%d) — deterministic "
                        "capping still applied; relying on the emergency floor for overflow",
                        self._compaction_fires,
                    )
                else:
                    repaired, any_modified = await self._pipeline.run_llm(repaired, pre_budget)
                    if any_modified:
                        self._compaction_fires += 1
                        summary = next((m for m in repaired if m.get("role") == "assistant"
                                        and (m.get("content") or "").startswith(COMPACTION_SUMMARY_MARKER)), None)
                        span = getattr(self._pipeline, "last_span", None)
                        if summary is not None:
                            self.last_fire_summary = summary["content"][len(COMPACTION_SUMMARY_MARKER):]
                        if summary is not None and span is not None:
                            self.last_commit = _commit_summary(messages, summary, *span)
                            if self.last_commit is not None:
                                log.info(
                                    "compaction committed: %d history messages -> 1 summary at index %d "
                                    "(the session shrinks; later builds start from it)",
                                    self.last_commit[1], self.last_commit[0],
                                )
                        if self._bus is not None:
                            post_budget = TokenBudget(
                                total_limit=self.max_context_tokens,
                                current_usage=self._token_counter.estimate_messages(repaired),
                                tool_schema_tokens=tool_tokens,
                                max_response_tokens=self.max_response_tokens,
                            )
                            from localharness.core.events import CompactionTriggered
                            await self._bus.publish(CompactionTriggered(
                                agent_id=self._agent_id,
                                session_id=self._session_id,
                                iteration=self._iteration,
                                pre_usage_fraction=pre_frac,
                                post_usage_fraction=post_budget.usage_fraction,
                                stages_modified=[],
                            ))

        # Superseded failures leave the REQUEST view only (never `messages`, the bus or
        # history.jsonl). Every build, unconditionally: a deterministic transform of the same
        # session yields the same prefix, so the cache holds. After the pipeline block so the
        # summary's count-based commit span and compaction's inputs saw the undropped list; the
        # out-of-view note, the floor, ensure_active_references and the returned budget see the
        # request as it is sent. A repeat of a held result is pointed to in the same way (never committed).
        repaired = _drop_superseded_failures(repaired, self._host)
        repaired = _point_repeats(repaired, gate_family)

        # MOVE 0c EMERGENCY FLOOR (coordinator ruling: overflow must be IMPOSSIBLE). When — fire
        # cap reached, no safe cut, no pipeline at all — utilization still exceeds the budget, drop
        # the oldest user-turn exchanges until the request fits. Loud by design: this only runs
        # when compaction could not save the turn (the live stall: 101.1% with compaction latched
        # off — that latch no longer exists).
        # FIX 3 (reserve): compare against the budget minus the SHARED reply reserve, not the full
        # budget, so a "fits" verdict still leaves room for the model's reply. Same function the
        # 0.80/0.95 triggers use, so the floor can never fire before the stage designed to prevent it.
        reserve = response_reserve(self.max_context_tokens, self.max_response_tokens)
        effective_limit = self.max_context_tokens - reserve
        # The out-of-view note rides on the LAST message — the one spot that changes every turn
        # anyway, so the prefix cache is untouched — never on an assistant message (it would
        # read as the model's own words) and never into session history: this is the request
        # list, the session keeps the full bodies. The emergency floor counts it, and what the
        # floor drops is in it.
        def noted(msgs: list[Message]) -> list[Message]:
            note = _out_of_view_note(self._content_store.stubbed, msgs, self.max_context_tokens)
            if not (note and msgs and msgs[-1].get("role") in ("user", "tool")):
                return msgs
            return [*msgs[:-1], {**msgs[-1], "content": with_text(msgs[-1].get("content") or "", note)}]

        bare, repaired = repaired, noted(repaired)
        floor_usage = self._token_counter.estimate_messages(repaired)
        # emergency_modified/emergency_pre_frac: a single oversized message (e.g. one huge first
        # user turn, no history) gives SummaryCompactionStage no safe "middle" to summarize — the
        # LLM stages above always return any_modified=False and never publish CompactionTriggered.
        # The emergency floor below is then the ONLY thing that shrinks the request, so track
        # whether IT modified anything and publish the event after budget is (re)computed.
        emergency_modified = False
        emergency_pre_frac = 0.0
        if self.max_context_tokens > 0 and floor_usage + tool_tokens > effective_limit:
            if not compact:
                raise ActiveReferenceOverflow("the request does not fit the window with compaction off")
            # Denominated against the SAME effective limit as TokenBudget.usage_fraction, so the
            # number published as CompactionTriggered.pre_usage_fraction is on one scale with the
            # post fraction (a mixed-denominator pair would understate the overshoot).
            over_frac = (floor_usage + tool_tokens) / effective_limit if effective_limit > 0 else 1.0
            emergency_pre_frac = over_frac
            self._emergency_fires += 1
            repaired, n_dropped = _hard_truncate_to_budget(
                bare, effective_limit - tool_tokens, self._token_counter, noted,
            )
            repaired = noted(repaired)
            log.error(
                "EMERGENCY context floor: utilization %.1f%% exceeded budget (incl. %d-token reply "
                "reserve) after compaction — dropped %d oldest exchange message(s) to fit "
                "(agent=%s session=%s iter=%d)",
                over_frac * 100, reserve, n_dropped, self._agent_id, self._session_id, self._iteration,
            )
            # A single fire is compaction's normal last resort. A SECOND fire in the same turn means
            # compaction cannot hold this workload inside this window at all — a config problem the
            # user can act on, not a transient, so say so distinctly instead of repeating the line.
            if self._emergency_fires >= 2:
                log.error(
                    "EMERGENCY context floor fired %dx this turn (window %d tokens, this fire at "
                    "%.1f%% of the usable budget) — the per-turn compaction budget is exhausted and "
                    "history is being cut mechanically. context.max_context_tokens (%d) is likely "
                    "too tight for this workload: raise the SERVED window and match it in config, "
                    "or cut the size of the tool output this turn produces "
                    "(agent=%s session=%s iter=%d)",
                    self._emergency_fires, self.max_context_tokens, over_frac * 100,
                    self.max_context_tokens, self._agent_id, self._session_id, self._iteration,
                )
            # FIX 3 (root cause C): dropping whole exchanges cannot help when the un-droppable
            # remnant (system + the final message) itself exceeds budget. Shrink their CONTENT as
            # the true last resort so the request actually fits — a distinct, louder failure mode.
            shrunk = False
            if self._token_counter.estimate_messages(repaired) + tool_tokens > effective_limit:
                repaired, shrunk = _shrink_content_to_budget(
                    repaired, effective_limit - tool_tokens, self._token_counter,
                )
                if shrunk:
                    log.error(
                        "EMERGENCY context floor (content shrink): un-droppable message(s) still "
                        "exceeded budget after truncation — head+tail shrank their bodies to fit "
                        "(agent=%s session=%s iter=%d)",
                        self._agent_id, self._session_id, self._iteration,
                    )
            emergency_modified = n_dropped > 0 or shrunk

        # Pair repair and restoration must follow EVERY lossy stage, including the floor.
        repaired = self.ensure_active_references(repaired, tool_schemas)
        # Recompute budget AFTER any compaction so the return reflects what will ship
        post_usage = self._token_counter.estimate_messages(repaired)
        budget = TokenBudget(
            total_limit=self.max_context_tokens,
            current_usage=post_usage,
            tool_schema_tokens=tool_tokens,
            max_response_tokens=self.max_response_tokens,
        )
        # A silent cut is exactly what CompactionTriggered exists to record — publish it here too,
        # not just from the LLM summary stages above, so the emergency floor never hides mechanism
        # from the ledger (repo philosophy).
        if emergency_modified and self._bus is not None:
            from localharness.core.events import CompactionTriggered
            await self._bus.publish(CompactionTriggered(
                agent_id=self._agent_id,
                session_id=self._session_id,
                iteration=self._iteration,
                pre_usage_fraction=emergency_pre_frac,
                post_usage_fraction=budget.usage_fraction,
                stages_modified=[],
            ))
        return repaired, budget
