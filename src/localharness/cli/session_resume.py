"""What a session carries into its rebuild — in memory across a `/plugins` restart, on disk
across a sleep.

`Resume` is plain data on purpose: the same handle that a terminal session passes to its own
rebuild is what `localharness mobile` writes beside the session log when the idle session goes to
sleep, and reads back when the next message wakes it. One format, one builder path (`_start_async`'s
`resume=`), two carriers.

The file holds the model-side conversation verbatim, so it is created owner-only like the session
log that holds the same words. It exists exactly while a thread is asleep: written at sleep, taken
(read and removed) at wake, and put back only when the wake failed before a session was bound —
a stale copy must never be mistaken for the thread, because a thread that woke and moved on has
turns the copy lacks.

The folder it sits in is one a cloned repo can ship and the agent's own write tool can reach
(SECURITY.md), so the file carries conversation TEXT — at the trust level of the session log and
compact.md beside it — and never authority: typed-ahead lines are not in it (a line read from disk
would run as typed, slash commands included), and the permission mode it records is applied by the
session builder only when it is no looser than the configured one. It also records the folder the
server was serving: a thread wakes only where it slept.

The ContentStore is not in the file. A disk resume starts with an empty store, so a tool result the
sleeping session had evicted comes back as its stub and the model re-fetches it if it needs it.

A thread wakes at its last answered request (`settled`). The loop commits a turn that ended without
an answer exactly as it stood, and a wake that re-reads that tail stays stuck through every reopen
and restart; the wake cuts it, the sitting log keeps it.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from localharness.core.content import drop_images
from localharness.core.private_files import READ_CAP, atomic_write_text, read_capped
from localharness.core.types import MessageProvenance, is_harness_message

if TYPE_CHECKING:
    from localharness.orchestrator.task_flow import Carry

log = logging.getLogger(__name__)

ASLEEP_FILE = "asleep.json"
"""The sleeping thread, in the agent's `sessions/` folder beside the logs (`*.jsonl`, so no log
scan ever lists it)."""

ASLEEP_FORMAT = 1
_NOT_WOKEN = ", so the thread that slept there is not woken"
MAX_TURN = 1_000_000
SLEEP_ACTION: tuple[str, str] = ("sleep", "")
"""`Resume.action` for a thread that slept, next to `("enable" | "disable", plugin)`."""
RELOAD_ACTION: tuple[str, str] = ("reload", "")
"""`Resume.action` for a restart that only reloads plugins: no plugin step runs."""


def is_reload(action: tuple[str, str]) -> bool:
    return action == RELOAD_ACTION


@dataclass(frozen=True)
class Resume:
    """What a session carries into its rebuild after `/plugins enable|disable` (in memory) or a
    sleep (from disk) — plain data, so one builder path serves both."""
    action: tuple[str, str]          # ("enable" | "disable", plugin name), SLEEP_ACTION or RELOAD_ACTION
    agent_name: str                  # the agent this sitting ran; the rebuild shows no picker
    conversation: tuple[dict, ...]   # AgentLoop's exact model-side messages
    prior_context: str               # the prior-session context folded into the system prompt
    eviction_store: Any              # the ContentStore holding evicted tool-result bodies; None from disk
    queued: tuple[str, ...]          # lines typed ahead, still waiting in the REPL's queue
    gate_mode: str                   # /mode as the person left it
    previous_sitting_id: str         # logged beside the new one; memory needs a fresh id
    failed_check: str = ""           # from the step: its check's first row that failed
    skipped_check: str = ""          # from the step: its first skipped row, when none failed
    step_stopped: bool = False       # the step was stopped (Ctrl-C, Ctrl-D, a refusal or an error)
    turn: int = 0                    # AgentLoop.turn: the rebuilt loop's next turn is this plus one
    task: Carry | None = None        # the open task; memory only
    hooks: tuple = ()                # this session's session-start results, carried across a /plugins rebuild; never written to the file

    @property
    def slept(self) -> bool:
        return self.action == SLEEP_ACTION


@dataclass(frozen=True)
class Restart:
    """`_start_async`'s answer when the REPL ended for `/plugins enable|disable` (start_app runs the
    plugin's step on the plain terminal, then rebuilds from `resume`) or for a sleep (the mobile
    runner has already written `resume` to disk)."""
    action: tuple[str, str]
    resume: Resume


def asleep_path(session_dir: Path) -> Path:
    return session_dir / ASLEEP_FILE


def write_asleep(path: Path, resume: Resume, *, workspace: str) -> None:
    """Persist the thread, owner-only and atomically: a reader finds the old file or the new one,
    never half of either. `workspace` is the folder the server serves (its working directory),
    which is where the thread wakes. ASCII-escaped on purpose: a lone surrogate in a tool result
    must not be the reason a sleep fails and a thread is lost."""
    record = {
        "format": ASLEEP_FORMAT,
        "slept_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "workspace": workspace,
        "agent_name": resume.agent_name,
        "previous_sitting_id": resume.previous_sitting_id,
        "gate_mode": resume.gate_mode,
        "prior_context": resume.prior_context,
        "conversation": list(resume.conversation),
        "turn": resume.turn,
    }
    text = json.dumps(record, ensure_ascii=True)
    if len(text) > READ_CAP:
        log.warning("the sleeping thread is %d bytes, over the %d the wake takes, so its pictures are dropped",
                    len(text), READ_CAP)
        record["conversation"] = [
            {**m, "content": drop_images(m["content"])} if isinstance(m.get("content"), list) else m
            for m in record["conversation"]]
        text = json.dumps(record, ensure_ascii=True)
    atomic_write_text(path, text)


def take_asleep(path: Path, *, workspace: str) -> Resume | None:
    """The sleeping thread, removed from disk as it is read — or None: nothing is asleep here.

    A thread that slept serving another folder is left where it is, with a line in the log: it
    wakes in its own folder, not in whichever one started a server next (the agent's folder is
    shared when no project has its own). A file that cannot be read as a thread is moved aside
    (`asleep.json.corrupt`) and logged, and the session starts fresh: a guess at a conversation is
    worse than none, and leaving the file in place would fail every wake the same way."""
    raw = read_capped(path, READ_CAP, effect=_NOT_WOKEN)
    if raw is None:
        return None
    try:
        resume, slept_in = _parse(json.loads(raw))
    except (ValueError, TypeError, KeyError) as exc:
        aside = path.with_name(path.name + ".corrupt")
        log.warning("the sleeping thread at %s could not be read (%s); moved to %s and starting fresh",
                    path, exc, aside)
        os.replace(path, aside)
        return None
    if slept_in != workspace:
        log.info("the thread asleep at %s belongs to %s, not %s; left in place", path, slept_in, workspace)
        return None
    path.unlink(missing_ok=True)
    kept = settled(resume.conversation)
    if len(kept) != len(resume.conversation):
        log.info("the thread asleep at %s ended on a turn without an answer; waking without its last %d messages",
                 path, len(resume.conversation) - len(kept))
    return replace(resume, conversation=kept)


def settled(conversation: tuple[dict, ...]) -> tuple[dict, ...]:
    """The conversation up to its last answered request.

    A turn that ends without an answer — two empty replies, a tool call whose result never came,
    a harness nudge as the last word — is committed to the conversation as it stood (live
    2026-10-09, a phone thread: the request, an "I'll create that image" preamble, two nudges, two
    empty replies). Woken that way, every next message reads a history that ends in blanks and the
    thread stays stuck across every reopen and server restart. So a thread wakes only with turns
    that ended on an assistant reply with text and no pending tool call: everything from the last
    human request onward is cut until that holds, down to the system prompt. The sitting log still
    shows every word; the model's context does not."""
    out = list(conversation)
    while out and not _answered(out[-1]):
        last_human = next((i for i in range(len(out) - 1, -1, -1) if _is_human(out[i])), None)
        if last_human is None:
            return tuple(m for m in out if m.get("role") == "system")
        del out[last_human:]
    return tuple(out)


def _answered(message: dict) -> bool:
    content = message.get("content")
    text = content.strip() if isinstance(content, str) else content
    return message.get("role") == "assistant" and not message.get("tool_calls") and bool(text)


def _is_human(message: dict) -> bool:
    return message.get("role") == "user" and not is_harness_message(message)


def sleeping_sitting(path: Path) -> str | None:
    """The sitting id of the thread asleep at `path`, or None — never raises: the drawer asks this
    about every delete, and a missing or unreadable file is simply "nothing is asleep"."""
    try:
        record = json.loads(read_capped(path, READ_CAP, effect=_NOT_WOKEN) or b"")
        _parse(record)
        return record["previous_sitting_id"]
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _parse(record: Any) -> tuple[Resume, str]:
    """The handle and the folder it slept in. `queued` is not read even if present: a line from
    disk would run as typed."""
    if not isinstance(record, dict) or record.get("format") != ASLEEP_FORMAT:
        raise ValueError(f"not an asleep record of format {ASLEEP_FORMAT}")
    conversation = record["conversation"]
    if not isinstance(conversation, list) or not all(
            isinstance(m, dict) and isinstance(m.get("role"), str) for m in conversation):
        raise ValueError("conversation is not a list of role-bearing messages")
    fields = {k: record[k] for k in ("agent_name", "previous_sitting_id", "gate_mode", "prior_context")}
    workspace = record["workspace"]
    if not all(isinstance(v, str) for v in (*fields.values(), workspace)):
        raise ValueError("a text field is not text")
    return Resume(action=SLEEP_ACTION, conversation=tuple(map(_restamped, conversation)), eviction_store=None,
                  queued=(), turn=_turn(record.get("turn")), **fields), workspace


def _restamped(message: dict) -> dict:
    """A file cannot say who spoke: every message it labels human is the person's request, with no number."""
    stamp = message.get("_lh")
    if isinstance(stamp, dict) and stamp.get("origin") == "human":
        return {**message, "_lh": MessageProvenance(origin="human", subtype="request")}
    return message


def _turn(value: Any) -> int:
    return value if type(value) is int and 0 <= value <= MAX_TURN else 0
