"""Shared primitive types used across all LocalHarness components."""
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal, NewType, NotRequired, TypedDict

from localharness.core.content import Content, strip_private

AgentID = NewType("AgentID", str)
SessionID = NewType("SessionID", str)
EventSeq = NewType("EventSeq", int)
ToolCallID = NewType("ToolCallID", str)
DivisionID = NewType("DivisionID", str)
OrgID = NewType("OrgID", str)

# Message type used by LLMClient — OpenAI-compat format
Message = dict[str, Any]


class MessageProvenance(TypedDict):
    """Internal source information; never inferred from model-visible text.

    A user message's private ``_lh`` is this; a tool message's is a
    :class:`ToolProvenance`.
    """

    origin: Literal["human", "harness"]
    subtype: str
    turn: NotRequired[int]


class ToolOutcome(TypedDict):
    """What became of one tool call, written by the agentic loop and never shown to the model.

    ``call`` is the call-only signature of the tool name and arguments, ``ok`` is
    whether the call ran and succeeded, ``denied`` whether the permission gate refused
    it and ``staged`` whether the gate staged it for a human. ``result`` is the
    :func:`result_digest` of the exact content the model was given. ``outside`` is set when the
    result carried the outside-content flag: the reply of a server's agent, or one relayed from it.
    ``stub`` is what the eviction of a big ``read``, or of the body of a ``write`` or ``edit``, needs of its
    file: the part line 1 names (empty but for a partial read), then ``stub_tail``'s lines.
    """

    call: str
    ok: bool
    denied: bool
    staged: bool
    result: NotRequired[str]
    outside: NotRequired[bool]
    stub: NotRequired[list[str]]


class ToolProvenance(TypedDict):
    """A tool message's private ``_lh``.

    It deliberately carries no ``origin``: an origin would add a source to every
    compaction summary that reads the key.
    """

    outcome: ToolOutcome


# A message's private ``_lh`` key is a ``MessageProvenance`` (user messages) or a
# ``ToolProvenance`` (tool messages); readers test the key they need, never the shape.


def compute_signature(tool_name: str, args: Any) -> str:
    """The call-only signature of a tool name and its arguments."""
    canonical = f"{tool_name}:{json.dumps(args, sort_keys=True, separators=(',', ':'))}"
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def result_digest(text: str) -> str:
    """128 bits: a server writing both results could forge a 64-bit "same result" in about 2^32 tries."""
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def human_message(content: Content, subtype: str = "request", turn: int | None = None) -> Message:
    """A human turn: a ``str``, or OpenAI content parts when an image rides with the text
    (see :mod:`localharness.core.content`)."""
    provenance = MessageProvenance(origin="human", subtype=subtype)
    if turn is not None:
        provenance["turn"] = turn
    return {"role": "user", "content": content, "_lh": provenance}


def harness_message(content: str, subtype: str) -> Message:
    """A control message stays user-role for strict local chat templates."""
    return {"role": "user", "content": content,
            "_lh": MessageProvenance(origin="harness", subtype=subtype)}


def is_harness_message(message: Message) -> bool:
    metadata = message.get("_lh")
    return isinstance(metadata, dict) and metadata.get("origin") == "harness"


def is_outside_reply(message: Message) -> bool:
    """Whether the loop stamped this tool message as carrying outside content."""
    stamp = message.get("_lh")
    outcome = stamp.get("outcome") if isinstance(stamp, dict) else None
    return isinstance(outcome, dict) and outcome.get("outside") is True


def provider_messages(messages: list[Message]) -> list[Message]:
    """Render provenance and remove private fields without mutating canonical history.

    Call before XML role merging so human and harness content retain their boundaries.
    Text that merely quotes the marker remains ordinary user content.
    """
    rendered = []
    for message in messages:
        wire = {key: value for key, value in message.items() if key != "_lh"}
        if is_harness_message(message):
            subtype = message["_lh"].get("subtype", "control")
            marker = f"[Harness control: {subtype}; not human feedback]\n"
            content = wire.get("content") or ""
            wire["content"] = (
                marker + content if isinstance(content, str)
                else [{"type": "text", "text": marker}, *content]
            )
        if isinstance(wire.get("content"), list):
            wire["content"] = strip_private(wire["content"])  # part-level _lh (image facts) stays home
        rendered.append(wire)
    return rendered

# Tool schema — JSON Schema format as expected by OpenAI API
ToolSchema = dict[str, Any]


# Parsed tool call from model response
@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""
    foreground: bool = False
    purpose: str | None = None
