"""DispatchChannel — the platform-neutral chat channel core: messages in as user turns, replies out.

Everything any chat platform would do the same way lives here: the inbound queue bridging the
platform's push to the REPL's `read_input` pull, the allow-list (users, optionally conversations;
the same user set gates reactions), the ack reaction when its turn starts, reply routing to the originating
conversation, chunking at the adapter's `message_limit`, permission asks answered by reaction, the
parked-call (pending) notices, silent tool activity, `send_error` and stop. Platform verbs live in
one `ChatAdapter` per platform (`dispatch/adapters/`); this module never imports a platform SDK.

Moved from channels/discord.py (Phase 49): `_chunk`, the reaction tables and the permission /
pending constants are copied verbatim (the message limit is now a parameter); the behaviour is
pinned by tests/integration/test_dispatch_discord_golden.py against both implementations.

Config dict: `adapter` (ChatAdapter), `allow` (user ids, required to start), `channels`
(conversation ids; empty = any), `ack` (emoji reacted when a message's turn starts, default ✅; "" disables),
`owner` (the user id a send with no message to answer goes to; "" = nobody),
`live` (() -> (allow, channels, owner) | None: the settings as they read now, None when unusable; an account or
conversation counts only when these and the start values both allow it; absent, the start values stand),
`config_dir` (Path | None; the session lock `<config_dir>/dispatch/<platform>.lock` is taken in
start() and kept until the process ends; None takes none).
"""
from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import AbstractSet, Any, AsyncIterator, Awaitable, BinaryIO, Callable, Mapping, NamedTuple, Protocol

import structlog

from localharness.agent.card import SEE_REACT, brief
from localharness.agent.gate_types import CALL_NOT_SHOWN_REASON, NOT_SHOWN_LINE, OWNER_REVIEW, CardNotSent
from localharness.agent.verdict import CODE_EXEC_TOOLS, SHELL_COMMAND_PARAMS
from localharness.channels.base import (
    ARTIFACT_FAILED_LINE,
    ChannelAdapter,
    _call_receipt,
    proven,
    sanitize_for_display,
)
from localharness.channels.errors import ChannelStartError
from localharness.core.artifacts import UNREADABLE, ArtifactRefused, Found, format_size, locate, read
from localharness.core.bus import EventBus
from localharness.core.content import image_label
from localharness.core.events import (
    Action,
    ArtifactRef,
    Escalation,
    Heartbeat,
    InstructionsChanged,
    NarrowingNotice,
    Observation,
    ParseFailed,
    PermissionResolved,
    PermissionStaged,
    ProviderLost,
    SignInRead,
    TaskComplete,
    TurnFailed,
)
from localharness.core.filelock import LockHeld, try_lock
from localharness.core.sanitize import quiet_form

log = structlog.get_logger(__name__)

OWNER_MESSAGES = 4
"""Messages one turn may send the owner with no message to answer, a file counting as one."""
SIGN_IN_LAPSED_LINE = ("Your {sign_in} sign-in has lapsed, so {agent} could not read {host}. "
                       "Sign in again on the machine: localharness browser login {sign_in}")
OWNER_CUT_LINE = "cut at {n} characters; ask for the rest."
OWNER_UNREACHABLE_LINE = ("{channel_id}: cannot message the owner. Share a server with the bot and "
                          "allow direct messages from its members.")
OWNER_LOOKUP_TIMEOUT_S = 10.0
"""The bus cancels a handler after 30 s; looking the owner up must end well inside that."""
ARTIFACT_DEADLINE_S = 25.0
"""The bus cancels a handler after 30 s, and a failed upload still has to be said."""
UPLOAD_FAILED = "the upload of {size} failed"
NO_CONVERSATION = "no conversation to send it to"
OWNER_LOOKUP_BACKOFF_S = 30.0
"""A failed owner lookup is not repeated for this long, so a hung gateway costs one wait, not one per send."""
LOCK_HELD_LINE = ("{channel} is already answered by session {pid}. If that is the background session, stop it "
                  "with: localharness start --channel {channel} --autostart off (ending its process only brings "
                  "it back in 30 seconds). Otherwise end that session.")
LOCK_FAILED_LINE = "{channel}: cannot lock {path}: {why}. A session never answers {channel} without that lock."
_UNDELIVERED = object()


def _checked(roots: Mapping[str, Path], ref: ArtifactRef) -> tuple[Found, bytes]:
    found = locate(roots, ref.plugin, ref.id)
    return found, read(found, ref.digest)


def session_lock(config_dir: Path, channel: str) -> BinaryIO:
    path = config_dir / "dispatch" / f"{channel}.lock"
    try:
        return try_lock(path)
    except LockHeld as held:
        raise ChannelStartError(LOCK_HELD_LINE.format(channel=channel, pid=held.pid)) from None
    except OSError as exc:
        raise ChannelStartError(LOCK_FAILED_LINE.format(channel=channel, path=path, why=exc.strerror or exc),
                                permanent=True) from None


@dataclass(frozen=True)
class InboundMessage:
    """One platform message, normalised by the adapter. `handle` is the platform message (the ack
    and reply target); `conversation` is where replies are sent. `attachments` is metadata only.
    `load_images`, when the platform message carries pictures, fetches them as
    `(image parts, note lines)`; the allow gate awaits it only after admitting the author and
    conversation, then stores the parts in `images` and appends each note (a picture that could
    not be read, named) to `text`. A message with no text but an image is a turn."""

    author_id: str
    conversation_id: str
    text: str
    is_bot: bool
    handle: Any
    conversation: Any
    attachments: tuple = ()
    images: list = field(default_factory=list)
    load_images: Callable[[], Awaitable[tuple[list, list]]] | None = None


OnMessage = Callable[[InboundMessage], Awaitable[None]]
OnReaction = Callable[[str, int, str], Awaitable[None]]


class ChatAdapter(Protocol):
    """The platform verbs. `platform` becomes the channel's `channel_id` (history rows, trust
    records and ask-rate keys carry it), `title` is the human name in the start banner.

    `typing(conversation)`, optional and read with `getattr`, returns an async context manager that shows
    the bot typing there while it is held."""

    platform: str
    title: str
    message_limit: int

    async def connect(self, on_message: OnMessage, on_reaction: OnReaction) -> None: ...
    async def close(self) -> None: ...
    async def send(self, conversation: Any, text: str) -> Any: ...
    async def react(self, message: Any, emoji: str) -> None: ...
    async def edit(self, handle: Any, text: str) -> None: ...
    async def reply(self, handle: Any, text: str) -> Any: ...
    async def send_file(self, conversation: Any, data: bytes, name: str, mime: str) -> Any: ...


async def _hold_typing(typing: Callable[[Any], Any], conversation: Any) -> None:
    try:
        async with typing(conversation):
            await asyncio.Event().wait()
    except Exception:  # noqa: BLE001 — a failed typing call must never touch the turn
        pass


_FENCE_OPEN = re.compile(r" {0,3}(`{3,})([^`]*)")
_FENCE_CLOSE = re.compile(r" {0,3}(`+) *")
_REOPEN_SHARE = 4


class _Fence(NamedTuple):
    run: str
    language: str
    content_at: int


def _fence(line: str) -> tuple[str, str] | None:
    """The run and language of a backtick fence-opening line, else None."""
    m = _FENCE_OPEN.fullmatch(line)
    if not m:
        return None
    word = (m[2].split() or [""])[0]
    return m[1], word if re.fullmatch(r"[A-Za-z0-9_+-]+", word) else ""


def _closes(line: str, fence: _Fence) -> bool:
    m = _FENCE_CLOSE.fullmatch(line)
    return bool(m and len(m[1]) >= len(fence.run))


def _after_break(text: str, p: int) -> int:
    return p + (text[p] == "\n")


def _scan(text: str, win: int, fence: _Fence | None) -> tuple[list[tuple[int, _Fence | None]], int]:
    """The fence open after each complete line of the window, and the longest backtick run on a fence line."""
    marks, state, run, off = [], fence, len(fence.run) if fence else 0, 0
    lines = text[: win + 1].split("\n")
    for i, line in enumerate(lines):
        opened = _fence(line)
        run = max(run, len(opened[0])) if opened else run
        if i < len(lines) - 1:
            if state and _closes(line, state):
                state = None
            elif not state and opened:
                state = _Fence(*opened, off + len(line) + 1)
            marks.append((off + len(line), state))
        off += len(line) + 1
    return marks, run


def _state_at(marks: list[tuple[int, _Fence | None]], fence: _Fence | None, p: int) -> _Fence | None:
    return ([s for e, s in marks if e <= p] or [fence])[-1]


def _cut(text: str, win: int, marks: list[tuple[int, _Fence | None]], fence: _Fence | None) -> int:
    """The last newline, else the last space, in the second half of the window that leaves its fence content; else the window edge."""

    def leaves_content(p: int) -> bool:
        state = _state_at(marks, fence, p)
        rest = text[_after_break(text, p):].split("\n", 1)[0]
        return not state or bool(text[state.content_at:p].strip()) and not _closes(rest, state)

    half = max(1, win // 2)
    found = next((p for c in "\n " for p in range(win - 1, half - 1, -1) if text[p] == c and leaves_content(p)), None)
    if found is not None:
        return found
    line_start = text.rfind("\n", 0, win) + 1
    before = _state_at(marks, fence, line_start - 1)
    line = text[line_start:].split("\n", 1)[0]
    on_fence_line = _closes(line, before) if before else _fence(line)
    if line_start < win and on_fence_line and line_start > 1:
        return line_start - 1
    state = _state_at(marks, fence, win)
    if state and _closes(text[_after_break(text, win):], state):
        return win - 1
    return win


def _land(text: str, win: int, fence: _Fence | None, budget: int) -> tuple[int, _Fence | None, int]:
    """The cut in the window, the fence open there (None when its run is over the budget or it holds only blank lines), and the longest run."""
    marks, run = _scan(text, win, fence)
    cut = _cut(text, win, marks, fence)
    state = _state_at(marks, fence, cut)
    return cut, None if run > budget or state and not text[state.content_at:cut].strip() else state, run


def _own_closing(text: str, cut: int, fence: _Fence, room: int) -> str | None:
    """The fence's closing line when the cut falls just before it and it fits in room."""
    closing = text[_after_break(text, cut):].split("\n", 1)[0]
    return closing if "\n" in text[cut - 1:cut + 1] and _closes(closing, fence) and len(closing) <= room else None


def _chunk(text: str, limit: int) -> list[str]:
    """Split text into <=limit pieces at a newline, else a space, closing and reopening a code fence a cut falls in."""
    text = text or ""
    chunks: list[str] = []
    fence = None
    while text:
        head = f"{fence.run}{fence.language}\n" if fence else ""
        win = limit - len(head)
        if len(text) <= win:
            chunks.append(head + text)
            break
        budget = limit // _REOPEN_SHARE - len(head)
        cut, state, run = _land(text, win, fence, budget)
        if state:
            cut, state, _ = _land(text, win - 1 - run, fence, budget)
        rest = text[_after_break(text, cut):]
        if state and (closing := _own_closing(text, cut, state, limit - len(head) - cut - 1)):
            chunks.append(f"{head}{text[:cut]}\n{closing}")
            fence, text = None, rest[len(closing):].lstrip("\n")
        elif state:
            chunks.append(f"{head}{text[:cut]}\n{state.run}")
            fence, text = _Fence(state.run, state.language, 0), rest
        else:
            chunks.append(head + text[:cut])
            fence, text = None, text[cut:].lstrip("\n")
    return chunks


EXPAND_REACTION = "🔎"
EXPAND = "expand"
"""🔎 asks for the whole call. It maps to a verb that is neither a decision nor a resolver action, so
no code reading these tables for an answer ever sees it."""

PERMISSION_REACTIONS: dict[str, str] = {
    "✅": "allow_once",
    "♾️": "allow_always",
    "❌": "reject_once",
    EXPAND_REACTION: EXPAND,
}
"""PRD §3.5: "message with the reactions from the allowlisted user".

The PRD writes the middle option as a doubled check; a Discord reaction is ONE emoji, so
"always here" is the infinity sign — forever, unmistakable next to the single check, and not a
near-twin of it the way a boxed check would be. There is no "never here" option: the PRD's
Discord row lists three reactions, and a durable deny written by a mis-tap in a chat window is
the one answer that cannot be undone from a prompt.
"""

PERMISSION_REACTIONS_UNGRANTABLE: dict[str, str] = {
    "✅": "allow_once",
    "❌": "reject_once",
    EXPAND_REACTION: EXPAND,
}
"""PRD §3.5: an ungrantable request offers only the `_once` pair — it asks every time by
construction, so an "always" reaction would be a lie."""

PERMISSION_ALWAYS_CONFIRM = (
    "♾️ is permanent: it is remembered for this workspace and cannot be undone from chat. "
    "Tap ✅ on THIS message to confirm it, or ✅ on the question for just this once.")
"""The second tap a permanent grant takes, as on the phone (the mobile channel's server-checked
confirm). Nobody can add the same reaction twice, so the confirm is its own message, pre-reacted
✅ — and the bot's own ✅ answers nothing: the adapter drops every reaction the bot makes. Until it
is tapped the question stays open as it was: ✅ on the question is once, ❌ is no, a second ♾️
changes nothing, and the gate's deadline still ends the whole ask."""

PERMISSION_CONFIRM_REACTION = "✅"
"""The one reaction that confirms :data:`PERMISSION_ALWAYS_CONFIRM`."""

PERMISSION_DEFAULT_DECISION = "reject_once"
"""Fail closed when there is nowhere to post the question, and what the gate records when the
wait runs out (PRD §3.5 "deny on timeout")."""

PERMISSION_TIMEOUT_LINE = "⌛ No answer within {seconds:.0f}s — **denied**. Ask again to retry."
"""What the 🛑 message says once the gate's deadline has passed (D7).

Until this, an expired question stayed on screen exactly as it looked when it was asked: three
reactions, no answer, no sign it had stopped mattering. Someone coming back to their phone ten
minutes later tapped ✅ and nothing happened — the waiter was gone, so the tap was a silent
no-op, and the only visible evidence pointed the other way. The line closes the message: the
answer is recorded, the call was denied, and the way to change that is to ask again."""

PERMISSION_REVIEW_EXPIRED_LINE = "⌛ No answer within {minutes} minutes — expired, **not run**. An answer now does nothing."
"""What an expired ``owner-review`` card says; the call was refused, so nothing remains to ask again."""

PERMISSION_TIMEOUT_POST_TIMEOUT_S = 10.0
"""How long the expiry annotation may take before it is abandoned.

It is posted while the gate is already cancelling this coroutine, so it must not be able to
hold the turn open: a wedged gateway costs the annotation, never the session. Ten seconds is
Discord's own REST timeout order — long enough that an ordinary edit always lands."""

HOW_TO_ANSWER = "React ✅ to run, ❌ to refuse, 🔎 to see all of it. Answer on this message."
PERMISSION_ALWAYS_LINE = "♾️ always in this workspace"
PERMISSION_ASKS_EVERY_TIME_LINE = "This one asks every time; it cannot be remembered."
PERMISSION_HEAD = "🛑 **Permission needed**"
PERMISSION_MESSAGE = PERMISSION_HEAD + "\n`{display}`\n{legend}"
PERMISSION_LEGEND_GRANTABLE = "✅ allow once  ·  ♾️ always in this workspace  ·  ❌ no"
PERMISSION_LEGEND_UNGRANTABLE = (
    "✅ allow once  ·  ❌ no    (this one asks every time — it cannot be remembered)"
)
"""The message body. Written out rather than generated from the reaction maps because it is the
sentence someone reads on a phone, and the wording is the design."""


PENDING_REACTIONS: dict[str, str] = {"✅": "approve", "❌": "deny", EXPAND_REACTION: EXPAND}
"""The two answers a PARKED call takes, and 🔎 to see all of it (owner ruling 2026-09-12, the staging queue).

The same ✅/❌ pair a blocking ask offers, and deliberately NOT :data:`PERMISSION_REACTIONS`'
♾️: ``auto`` stages only the ungrantable tier, an approval there buys exactly one re-run of the
one command a human read (``gate.APPROVED_ONCE_REASON``) and nothing durable is ever written, so
an "always here" reaction would promise something this queue cannot keep.

The values are the verbs :attr:`DispatchChannel._pending_resolver` is called with, so the emoji
map and the resolver contract cannot drift apart.
"""

PENDING_NOTICE_HEAD = "⏸ **needs you**  #{id}  ({total} pending)"

PENDING_RESOLVED_LINES: dict[str, str] = {
    "approve": "✅ ran #{id} — approved; the model re-issues the call.",
    "deny": "❌ skipped #{id} — denied.",
}
"""What the notice becomes once it has been answered, whichever surface answered it.

Same reasoning as :data:`PERMISSION_TIMEOUT_LINE`: a notice still showing two live reactions
after the call was answered is a lie somebody will tap, and the tap is a silent no-op because
the waiter behind it is gone. "ran" is the approval's honest word only because the approval is
spent on a re-run the MODEL issues — the gate dispatches nothing itself.
"""

PENDING_NO_RESOLVER_LINE = (
    "⚠️ nothing in this session is wired to reactions — answer with `/approve {id}` or `/deny {id}`"
)
"""Posted when a reaction arrives and :attr:`DispatchChannel._pending_resolver` was never
installed (the REPL owns that wiring). The alternative is exactly the D7 failure: the person
taps, nothing happens anywhere, and the message still says a reaction is how you answer."""

SCHEDULED_PREFIX = "from the scheduled run of {due} {zone}: "
CALL_SKIPPED_LINE = "a call was skipped because the owner cannot be sent a notice about it now ({tool})."

PENDING_RAN_DECISIONS: frozenset[str] = frozenset({"allow_once", "allow_always"})
"""The ``PermissionResolved.decision`` values that mean the call may run.

Everything else the event can carry — ``reject_once``, ``reject_always``,
``CANCELLED_RESOLUTION`` — reads as "skipped": from this message's point of view they are one
outcome, the command did not run.
"""

class _ConfirmTaps:
    """The always-confirm message's reaction waiter: it hands each tap to the question's own queue,
    marked as a confirm tap, so one loop reads both messages in the order the taps arrived."""

    def __init__(self, question: asyncio.Queue) -> None:
        self._question = question

    def put_nowait(self, emoji: str) -> None:
        self._question.put_nowait(("confirm", emoji))


@dataclass
class _PendingNotice:
    """One posted notice, and the reaction waiter watching it."""

    pending: Any
    message: Any
    body: str
    waiter: asyncio.Queue
    task: asyncio.Task | None = None
    conversation: Any = None



class DispatchChannel(ChannelAdapter):
    """A chat platform as a channel: allowlisted messages in, agent replies out.

    Push (the adapter's on_message) is bridged to the REPL's pull (read_input) via an
    asyncio.Queue. Turns are processed serially — messages that arrive mid-turn queue up and run in
    order.

    Parked calls (``auto``'s staging queue) are answered here by reaction. This channel holds no
    gate handle, so the tap is handed back to whoever owns the gate: :attr:`_pending_resolver` is
    that handle, and the REPL installs it (``channel._pending_resolver = ...``). Until it is
    installed a reaction is logged and the message says so (:data:`PENDING_NO_RESOLVER_LINE`).
    """

    can_ask = True
    """PRD §3.5: a chat platform renders an ASK as reactions on a message."""

    has_review_surface = False
    """Nothing here shows a diff, so an in-workspace edit asks once per workspace (PRD §3.1
    choice 2, critic finding 11) instead of never."""

    ask_holds_dialog = False
    """PRD §3.5, Discord row: a message nobody reacts to has to expire, so the gate keeps its
    deadline here (`permissions.ask.timeout_s`, else the tool-timeout derivation) and a timeout
    resolves as `reject_once`."""

    bare_mode_command = True
    """PRD §3.4: no slash convention in chat, so a bare `mode <name>` is the mode command."""

    shows_working = False

    keeps_quiet = True

    _typing: asyncio.Task | None = None

    @property
    def prompt_note(self) -> str:
        return getattr(self._adapter, "render_note", "")

    _full_card = None
    """Set by the REPL to the gate's `full_card`: what 🔎 sends."""

    background = False
    """True for a session nobody is at: a send with no message to answer goes to the owner from the
    start; otherwise only once a turn has run."""

    def __init__(self, bus: EventBus, config: dict[str, Any]) -> None:
        super().__init__(bus, config)
        self._adapter: ChatAdapter = config["adapter"]
        self.channel_id = self._adapter.platform
        self.start_banner = f"Dispatch mode: {self._adapter.title} — listening for allowlisted messages."
        self._allow: set[str] = {str(u) for u in config.get("allow", ()) if str(u).strip()}
        self._channels: set[str] = {str(c) for c in config.get("channels", ()) if str(c).strip()}
        self._ack: str = config.get("ack", "✅")
        self._owner: str = str(config.get("owner") or "")
        self._live: Callable[[], tuple[AbstractSet[str], AbstractSet[str], str] | None] = (
            config.get("live") or (lambda: (self._allow, self._channels, self._owner)))
        self._config_dir = config.get("config_dir")
        self._lock: BinaryIO | None = None
        self._queue: asyncio.Queue = asyncio.Queue()
        self._ready: asyncio.Event = asyncio.Event()
        self._slot: InboundMessage | None = None  # read, waiting for its own turn
        self._images: list[dict] = []  # the running turn's pictures, until taken
        self._current_msg: InboundMessage | None = None  # the message being answered (reply target)
        self._turned = False
        self._owner_sent = self._owner_chars = 0
        self._owner_cut = False
        self._owner_warned: set[str] = set()
        self._lookup_retry_at = 0.0
        self._kept: Any = None  # the conversation of the notice being answered, while its resolver runs
        self._parked: Any = None  # the conversation a parked turn answers
        self._due: Any = None
        self._quiet = self._late = self._stayed_quiet = None
        self._handles: list[Any] = []
        # First-contact lines (text, receipt) with no allowlisted message to answer yet, or whose
        # send failed. Delivered at the next message turn. Not `_pending_notices`, which is the
        # parked-call map below.
        self._first_contact_pending: list[tuple[str, Callable[[], None] | None]] = []
        # message id -> queue of emoji, for ask_permission and pending notices: push (a reaction
        # event) bridged to pull (an awaiting gate) the same way on_message is bridged to read_input.
        self._reaction_waiters: dict[int, asyncio.Queue | _ConfirmTaps] = {}
        self._owner_only: set[int] = set()  # message ids of `owner-review` cards: only the owner's reaction counts
        # pending id -> the notice posted for it, insertion-ordered (oldest first), for as long
        # as nobody has answered it. Its message is edited in place when the answer arrives.
        self._pending_notices: dict[int, _PendingNotice] = {}
        self._pending_resolver: Callable[[str, int], Awaitable[None]] | None = None
        """``await resolver(action, pending_id)``, action one of :data:`PENDING_REACTIONS`' values.
        Installed by the REPL, which owns the gate and the nudge; None = reactions cannot answer."""

    async def start(self) -> None:
        if not self._allow:
            from localharness.dispatch.plugin import PAIR_STEP
            raise ChannelStartError(
                f"{self._adapter.title} allowlist empty — add your account with {PAIR_STEP} (or set "
                f"dispatch.{self.channel_id}.allow to your user id); refusing to listen to everyone", permanent=True
            )
        if self._config_dir is not None:
            self._lock = session_lock(Path(self._config_dir), self.channel_id)
        try:
            self._handles = [
                self.bus.subscribe(Action, self.on_action),
                self.bus.subscribe(Observation, self.on_observation),
                self.bus.subscribe(TaskComplete, self.on_task_complete),
                self.bus.subscribe(TurnFailed, self.on_turn_failed),
                self.bus.subscribe(Escalation, self.on_escalation),
                self.bus.subscribe(ParseFailed, self.on_parse_failed),
                self.bus.subscribe(Heartbeat, self.on_heartbeat),
                self.bus.subscribe(ProviderLost, self.on_provider_lost),  # the base text (no Esc here)
                self.bus.subscribe(InstructionsChanged, self.on_instructions_changed),
                self.bus.subscribe(NarrowingNotice, self.on_narrowing_notice),
                self.bus.subscribe(SignInRead, self.on_sign_in_read),
                # The only way this channel hears about the staging queue: the loop holds no channel
                # handle, so a parked call and its answer both travel as their own events.
                self.bus.subscribe(PermissionStaged, self.on_permission_staged),
                self.bus.subscribe(PermissionResolved, self.on_permission_resolved),
            ]
            await self._adapter.connect(self._on_message, self._on_reaction)
        except BaseException:
            self._unsubscribe()
            if self._lock is not None:
                self._lock.close()
                self._lock = None
            raise
        self._ready.set()

    async def _on_message(self, msg: InboundMessage) -> None:
        """The allow gate, in today's order: bot, user, conversation, then (admitted only) the
        image fetch, then empty — no text and no image."""
        if msg.is_bot:
            return
        if not self._admits(msg.author_id, msg.conversation_id):
            return
        if msg.load_images is not None:
            images, notes = await msg.load_images()
            msg = replace(msg, text="\n".join(t for t in (msg.text or "", *notes) if t),
                          images=list(images), load_images=None)
        if not (msg.text or "").strip() and not msg.images:
            return
        await self._queue.put(msg)

    def _admits(self, author: str, conversation: str | None = None) -> bool:
        live = self._live()
        if live is None:
            return False
        allow, channels, _ = live
        return author in (self._allow & allow) and (
            conversation is None or all(not scope or conversation in scope for scope in (self._channels, channels)))

    def _owner_now(self) -> str:
        live = self._live()
        if live is None:
            return ""
        allow, _, owner = live
        owner = owner if owner in self._allow else self._owner
        return owner if owner in (self._allow & allow) else ""

    @property
    def owner_answers_review(self) -> bool:
        """Is there an owner id that may answer an `owner-review` card?"""
        return bool(self._owner_now())

    async def _on_reaction(self, user_id: str, message_id: int, emoji: str) -> None:
        # The allowlist is the SAME set that gates inbound messages — one definition of "who may
        # drive this session"; an `owner-review` card narrows it to the owner's id.
        mid = int(message_id or 0)
        if not (bool(self._owner_now()) and str(user_id) == self._owner_now() if mid in self._owner_only else self._admits(str(user_id))):
            return
        waiter = self._reaction_waiters.get(mid)
        if waiter is not None:
            waiter.put_nowait(str(emoji))

    def _unsubscribe(self) -> None:
        for h in self._handles:
            if h is not None:
                self.bus.unsubscribe(h)
        self._handles = []

    async def stop(self) -> None:
        self._unsubscribe()
        self._ready.clear()
        self._untype()
        # Reaction waiters outlive the turn that staged them, so shutdown is the only thing that
        # ends them. Left running they would keep a closed session's tasks alive.
        for notice in list(self._pending_notices.values()):
            self._drop_notice(notice)
        await self._adapter.close()

    async def read_input(self, prompt: str = "") -> str:
        """Block until the next allowlisted message arrives; hold it for its turn; return its text."""
        if not self._ready.is_set():
            raise ChannelStartError("DispatchChannel.start() must be called before read_input()")
        msg = await self._queue.get()
        while not self._admits(msg.author_id, msg.conversation_id):
            msg = await self._queue.get()
        self._slot = msg
        return (msg.text or "").strip() or " ".join(image_label(p) for p in msg.images)

    def sender_admitted(self) -> bool:
        msg = self._slot
        return msg is None or self._admits(msg.author_id, msg.conversation_id)

    def take_images(self) -> list[dict]:
        images, self._images = self._images, []
        return images

    async def turn_started(self, origin: str, due: Any = None, *, quiet: str | None = None, late: str | None = None) -> None:
        self._quiet, self._late, self._stayed_quiet = quiet, late, False if quiet else None
        self._turned = True
        self._owner_sent = self._owner_chars = 0
        self._owner_cut = False
        self._parked = self._kept if origin == "parked" else None
        self._due = due
        msg = None
        if origin == "message":
            msg, self._slot = self._slot, None
        self._current_msg = msg
        self._images = list(msg.images) if msg else []
        if msg is None:
            return
        if self._ack:
            try:
                await self._adapter.react(msg.handle, self._ack)
            except Exception:  # noqa: BLE001 — a failed reaction must never drop the turn
                pass
        await self._deliver_first_contact()
        self._type()

    def turn_ended(self) -> bool | None:
        self._current_msg = self._parked = self._due = self._quiet = self._late = None
        self._untype()
        stayed, self._stayed_quiet = self._stayed_quiet, None
        return stayed

    async def on_task_complete(self, event: Any) -> None:
        if not getattr(event, "parent_id", None):
            self._untype()
            # set before any send: a send that times out must not leave an older outcome
            silenced = (
                self._quiet is not None and event.stage is None and event.success and proven(event)
                and quiet_form(event.summary) == quiet_form(self._quiet))
            if self._quiet is not None:
                self._stayed_quiet = silenced
            if silenced:
                return
            if self._late:
                event = event.model_copy(update={"summary": f"{self._late}\n\n{event.summary}"})
                self._late = None
        await super().on_task_complete(event)

    def _type(self) -> None:
        typing, target = getattr(self._adapter, "typing", None), self._target()
        if typing is not None and target is not None and self._typing is None and self._ready.is_set():
            self._typing = asyncio.get_running_loop().create_task(_hold_typing(typing, target))

    def _untype(self) -> bool:
        typed, self._typing = self._typing, None
        if typed is not None:
            typed.cancel()
        return typed is not None

    def _target(self) -> Any:
        """The conversation the running turn answers, and the only one a question may be posted in."""
        return self._current_msg.conversation if self._current_msg is not None else self._parked

    @staticmethod
    def _counted(target: Any) -> bool:
        """Whether a send spends the owner budget: it has no conversation to answer."""
        return target is None

    def _owner_room(self) -> bool:
        return self._owner_sent < OWNER_MESSAGES

    def _owner_reachable(self, owner: str) -> bool:
        return bool(owner and getattr(self._adapter, "owner_conversation", None)
                    and (self.background or self._turned))

    def can_notify(self) -> bool:
        return self._target() is not None or (
            self._owner_reachable(self._owner_now()) and self._owner_room() and time.monotonic() >= self._lookup_retry_at)

    def _pending_body(self, pending: Any, total: int) -> str:
        """The scheduled-run prefix, the head, the brief card, what a shell or code call hides, and how to answer."""
        request = pending.request
        shown = (f"`{sanitize_for_display(pending.rendering)}`" if request.card is None
                 else brief(request.card, SEE_REACT, code=True))
        runs_code = request.tool_name in SHELL_COMMAND_PARAMS or request.tool_name in CODE_EXEC_TOOLS
        return "\n".join([
            *([SCHEDULED_PREFIX.format(due=self._due.strftime("%Y-%m-%d %H:%M"), zone=self._due.tzinfo)]
              if self._due is not None else []),
            PENDING_NOTICE_HEAD.format(id=pending.id, total=total), shown,
            *([NOT_SHOWN_LINE] if self.background and runs_code else []), HOW_TO_ANSWER])

    async def send_full_card(self, text: str, name: str = "call", conversation: Any = None) -> None:
        """The whole card where the person asked: one fenced message when it fits and holds no fence, else one text file."""
        conversation = conversation or self._target() or await self._owner_conversation()
        if conversation is None:
            return
        fenced = f"```\n{text}\n```"
        try:
            if "```" not in text and len(fenced) <= self._adapter.message_limit:
                await self._adapter.send(conversation, fenced)
            else:
                await self._adapter.send_file(conversation, text.encode(), f"{name}.txt", "text/plain")
        except Exception as e:  # noqa: BLE001 — a failed expand must never end the turn or the wait
            log.warning(f"{self.channel_id}_full_card_failed", error=repr(e))

    async def _expand(self, which: Any, card: Any, fallback: str, name: str, conversation: Any) -> None:
        """🔎: the gate's whole card for a request or a parked number, or the brief card when no handle is installed."""
        text = await self._full_card(which) if self._full_card is not None else (
            brief(card) if card is not None else fallback)
        await self.send_full_card(text, name, conversation)

    def _owner_unreachable(self, error: BaseException) -> None:
        kind = type(error).__name__
        (log.debug if kind in self._owner_warned else log.warning)(
            OWNER_UNREACHABLE_LINE.format(channel_id=self.channel_id), error=repr(error))
        self._owner_warned.add(kind)

    async def _attempt(self, call: Callable[[], Awaitable[Any]]) -> Any:
        try:
            return await call()
        except Exception as e:  # noqa: BLE001
            self._owner_unreachable(e)
            return _UNDELIVERED

    async def _deliver(self, counted: bool, conversation: Any, call: Callable[[], Awaitable[Any]],
                       chars: int) -> Any:
        """One adapter send; a counted one spends the budget or is dropped after one cut line, and never raises."""
        if not counted:
            return await call()
        if not self._owner_room():
            if not self._owner_cut:
                self._owner_cut = True
                await self._attempt(
                    lambda: self._adapter.send(conversation, OWNER_CUT_LINE.format(n=self._owner_chars)))
            log.warning(f"{self.channel_id}_owner_cap_dropped")
            return _UNDELIVERED
        self._owner_sent += 1
        self._owner_chars += chars
        sent = await self._attempt(call)
        if sent is _UNDELIVERED:
            self._owner_sent -= 1
            self._owner_chars -= chars
        return sent

    async def _owner_conversation(self) -> Any:
        """The owner's direct messages, or None when nobody may be written to first."""
        owner = self._owner_now()
        if not self._owner_reachable(owner) or time.monotonic() < self._lookup_retry_at:
            return None
        try:
            return await asyncio.wait_for(self._adapter.owner_conversation(owner), OWNER_LOOKUP_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001
            self._lookup_retry_at = time.monotonic() + OWNER_LOOKUP_BACKOFF_S
            self._owner_unreachable(e)
            return None

    async def ask_permission(self, request: Any) -> Any:
        """Post the question and wait for an allowlisted reaction (PRD §3.5).

        No timeout of its own: `PermissionGate` awaits this under its deadline and records a
        `reject_once` when it runs out. The deadline arrives here as a cancel, and the message is
        annotated on the way out (:data:`PERMISSION_TIMEOUT_LINE`) before the cancel is re-raised,
        so an expired question never looks live. A reaction from anyone not on the allowlist is
        ignored, not counted as an answer. ♾️ is not an answer on its own: it posts
        :data:`PERMISSION_ALWAYS_CONFIRM`, and only ✅ on that message records "always".
        """
        from localharness.agent.gate_types import Decision

        review = request.klass == OWNER_REVIEW
        target = self._target() or (await self._owner_conversation() if review else None)
        if target is None or not self._ready.is_set():
            log.warning(f"{self.channel_id}_permission_no_target", tool=getattr(request, "tool_name", ""))
            if review:
                raise CardNotSent
            return Decision(kind=PERMISSION_DEFAULT_DECISION)

        options = PERMISSION_REACTIONS if request.grantable else PERMISSION_REACTIONS_UNGRANTABLE
        card = getattr(request, "card", None)
        if card is None:
            legend = PERMISSION_LEGEND_GRANTABLE if request.grantable else PERMISSION_LEGEND_UNGRANTABLE
            body = PERMISSION_MESSAGE.format(display=sanitize_for_display(request.display), legend=legend)
        else:
            body = "\n".join([
                PERMISSION_HEAD, brief(card, SEE_REACT, code=True, wrap_call=not review), HOW_TO_ANSWER,
                *([PERMISSION_ALWAYS_LINE] if request.grantable else [] if card.note else [PERMISSION_ASKS_EVERY_TIME_LINE])])
        try:
            sent = await self._adapter.send(target, body)
        except Exception:  # noqa: BLE001 — a card that did not go is a refusal, not a denial
            if review:
                raise CardNotSent from None
            raise
        waiter: asyncio.Queue = asyncio.Queue()
        self._reaction_waiters[int(sent.id)] = waiter
        if review:
            self._owner_only.add(int(sent.id))
        confirm: Any = None  # the always-confirm message, once ♾️ was tapped
        asked_at = time.monotonic()
        typed = self._untype()
        try:
            for emoji in (e for e in options if card is not None or e != EXPAND_REACTION):
                try:
                    await self._adapter.react(sent, emoji)
                except Exception:  # noqa: BLE001 — a failed reaction must not drop the question
                    log.warning(f"{self.channel_id}_permission_reaction_failed", emoji=emoji)
            while True:
                tap = await waiter.get()
                if isinstance(tap, tuple):  # on the confirm message: only its ✅ means anything
                    if tap[1] == PERMISSION_CONFIRM_REACTION:
                        return Decision(kind="allow_always")
                    continue
                kind = options.get(tap)
                if kind == EXPAND:
                    await self._expand(request, card, request.display, "call", target)
                    continue
                if kind == "allow_always":
                    if confirm is None:
                        confirm = await self._send_always_confirm(target)
                        if confirm is not None:  # its waiter first, so no quick tap is lost
                            self._reaction_waiters[int(confirm.id)] = _ConfirmTaps(waiter)
                            try:
                                await self._adapter.react(confirm, PERMISSION_CONFIRM_REACTION)
                            except Exception:  # noqa: BLE001 — the message names the reaction
                                log.warning(f"{self.channel_id}_permission_reaction_failed",
                                            emoji=PERMISSION_CONFIRM_REACTION)
                    continue
                if kind is not None:
                    return Decision(kind=kind)
        except asyncio.CancelledError:
            await self._annotate_expired(sent, body, time.monotonic() - asked_at, review)
            raise
        finally:
            self._reaction_waiters.pop(int(sent.id), None)
            self._owner_only.discard(int(sent.id))
            if confirm is not None:
                self._reaction_waiters.pop(int(confirm.id), None)
            if typed:
                self._type()

    async def _send_always_confirm(self, conversation: Any) -> Any:
        """Post :data:`PERMISSION_ALWAYS_CONFIRM` beside the question; None when the post fails,
        which leaves the question open as it was (once and no still work; the next ♾️ tries
        again). The caller registers the waiter: the moment the message exists, it owns it."""
        try:
            return await self._adapter.send(conversation, PERMISSION_ALWAYS_CONFIRM)
        except Exception:  # noqa: BLE001 — a failed post must not drop the question
            log.warning(f"{self.channel_id}_permission_confirm_failed")
            return None

    async def _annotate_expired(self, sent: Any, body: str, waited_s: float, review: bool = False) -> None:
        """Mark the 🛑 message as expired and denied (D7): an edit, falling back to a reply; a
        failure of both is logged and dropped (this runs during the gate's cancellation). The
        seconds are MEASURED, not the configured deadline."""
        line = (PERMISSION_REVIEW_EXPIRED_LINE.format(minutes=math.ceil(waited_s / 60)) if review
                else PERMISSION_TIMEOUT_LINE.format(seconds=waited_s))
        try:
            await asyncio.wait_for(
                self._edit_or_reply(sent, body, line), PERMISSION_TIMEOUT_POST_TIMEOUT_S
            )
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001 — never mask the cancel
            log.warning(f"{self.channel_id}_permission_timeout_note_failed",
                        message_id=getattr(sent, "id", None))

    async def send_pending_notice(self, pending: Any, total: int) -> None:
        """Post the parked call as its own message, with the two answers pre-reacted, and return
        WITHOUT waiting for the human (``auto`` parks a call so the loop can carry on): the wait
        lives in a detached task. The reactions are added before returning — a notice telling
        someone to tap ✅ before ✅ is there is one they will try to answer by hand."""
        target = self._target()
        conversation = target if target is not None else await self._owner_conversation()
        if conversation is None or not self._ready.is_set():
            log.warning(f"{self.channel_id}_pending_no_target", pending_id=getattr(pending, "id", None))
            return
        body = self._pending_body(pending, total)
        sent = await self._deliver(self._counted(target), conversation,
                                   lambda: self._adapter.send(conversation, body), len(body))
        if sent is _UNDELIVERED:
            return
        waiter: asyncio.Queue = asyncio.Queue()
        self._reaction_waiters[int(sent.id)] = waiter
        for emoji in PENDING_REACTIONS:
            try:
                await self._adapter.react(sent, emoji)
            except Exception:  # noqa: BLE001 — a failed reaction must not drop the notice
                log.warning(f"{self.channel_id}_pending_reaction_failed", emoji=emoji)
        notice = _PendingNotice(pending=pending, message=sent, body=body, waiter=waiter, conversation=conversation)
        self._pending_notices[int(pending.id)] = notice
        notice.task = asyncio.create_task(self._await_pending_reaction(notice))

    async def _await_pending_reaction(self, notice: _PendingNotice) -> None:
        """Wait — with no deadline: a parked call is the one a person answers later — for the first
        mapped reaction, then resolve it. Cancelled by :meth:`on_permission_resolved` when the same
        call was answered in text."""
        try:
            while True:
                action = PENDING_REACTIONS.get(await notice.waiter.get())
                if action == EXPAND:
                    await self._expand(
                        notice.pending.id, notice.pending.request.card, notice.pending.rendering,
                        f"call-{notice.pending.id}", notice.conversation)
                elif action is not None:
                    break
        finally:
            self._reaction_waiters.pop(int(notice.message.id), None)
        resolver = self._pending_resolver
        if resolver is None:
            log.warning(f"{self.channel_id}_pending_no_resolver", pending_id=notice.pending.id,
                        action=action)
            # The notice stays registered: the human still has the text commands, and when they
            # use them the resolution event edits this same message.
            await self._edit_or_reply(notice.message, notice.body, PENDING_NO_RESOLVER_LINE.format(id=notice.pending.id))
            return
        self._pending_notices.pop(int(notice.pending.id), None)
        self._kept = notice.conversation
        try:
            await resolver(action, int(notice.pending.id))
        finally:
            self._kept = None
        await self._close_pending(notice, action)

    async def on_permission_resolved(self, event: PermissionResolved) -> None:
        """Close the notice for a call answered somewhere else (``/approve 3`` in chat). Cancelling
        the reaction waiter is the point: a live ✅ on an answered message would resolve it twice."""
        notice = self._notice_for(event)
        if notice is None:
            return
        self._drop_notice(notice)
        action = "approve" if event.decision in PENDING_RAN_DECISIONS else "deny"
        await self._close_pending(notice, action)

    def _drop_notice(self, notice: _PendingNotice) -> None:
        """Forget a notice and stop listening for its reactions. The waiter is popped HERE: a task
        cancelled before it has run once never reaches its own ``finally``."""
        self._pending_notices.pop(int(notice.pending.id), None)
        self._reaction_waiters.pop(int(notice.message.id), None)
        if notice.task is not None:
            notice.task.cancel()

    def _notice_for(self, event: PermissionResolved) -> _PendingNotice | None:
        """The notice this resolution closes, by `pending_id` — and only by that: a blocking ask
        resolves through the same event with no pending id and the same pairing fields."""
        if event.pending_id is None:
            return None
        return next(
            (n for n in self._pending_notices.values() if n.pending.id == event.pending_id), None
        )

    async def _close_pending(self, notice: _PendingNotice, action: str) -> None:
        """Stamp the verdict onto the notice message (:data:`PENDING_RESOLVED_LINES`); a failure is
        logged and dropped — the call is already resolved in the gate."""
        line = PENDING_RESOLVED_LINES[action].format(id=notice.pending.id)
        try:
            await self._edit_or_reply(notice.message, notice.body, line)
        except Exception:  # noqa: BLE001 — the answer is recorded; the annotation is cosmetic
            log.warning(f"{self.channel_id}_pending_note_failed",
                        message_id=getattr(notice.message, "id", None))

    async def _edit_or_reply(self, sent: Any, body: str, line: str) -> None:
        try:
            await self._adapter.edit(sent, f"{body}\n{line}")
        except Exception:  # noqa: BLE001 — fall back to saying it somewhere the person will see
            await self._adapter.reply(sent, line)

    async def _send(self, content: str, *, to_owner: bool = False) -> None:
        target = None if to_owner else self._target()
        conversation = target if target is not None else await self._owner_conversation()
        if conversation is None:
            log.warning(f"{self.channel_id}_send_no_target", preview=(content or "")[:80])
            return
        counted = self._counted(target)
        for chunk in _chunk(content, self._adapter.message_limit):
            try:
                sent = await self._deliver(
                    counted, conversation, lambda c=chunk: self._adapter.send(conversation, c),
                    len(chunk))
            except Exception as e:  # noqa: BLE001
                log.error(f"{self.channel_id}_send_failed", error=str(e))
            else:
                if counted and sent is _UNDELIVERED:
                    return

    async def _send_or_raise(self, content: str) -> None:
        """Like :meth:`_send`, but a failed adapter send propagates (and with no current message
        there is no one to send to, which is a failure too). A receipt may only follow a send that
        returned, so this is the proof :meth:`_send` swallows."""
        msg = self._current_msg
        if msg is None:
            raise RuntimeError("no current message to answer")
        for chunk in _chunk(content, self._adapter.message_limit):
            await self._adapter.send(msg.conversation, chunk)

    async def notice_on_first_contact(
        self, text: str, on_delivered: Callable[[], None] | None
    ) -> None:
        """Send the line to the conversation of the message being answered, then run the receipt."""
        if self._current_msg is not None:
            try:
                await self._send_or_raise(text)
            except Exception as e:  # noqa: BLE001 - kept for the next allowlisted message
                log.debug(f"{self.channel_id}_first_contact_not_delivered", error=str(e))
            else:
                _call_receipt(on_delivered)
                return
        self._first_contact_pending.append((text, on_delivered))

    async def _deliver_first_contact(self) -> None:
        """Offer the kept lines again now that an allowlisted message is being answered."""
        pending, self._first_contact_pending = self._first_contact_pending, []
        for text, on_delivered in pending:
            await self.notice_on_first_contact(text, on_delivered)

    async def send_to_owner(self, content: str) -> None:
        await self._send(content, to_owner=True)

    async def send_message(
        self,
        content: str,
        agent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await self._send(content)

    async def send_streaming(
        self,
        token_stream: AsyncIterator[str],
        agent_id: str | None = None,
    ) -> str:
        """v1: assemble tokens and post once (no live message editing). Returns full text."""
        full = ""
        async for tok in token_stream:
            full += tok
        await self._send(full)
        return full

    async def send_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        agent_id: str | None = None,
    ) -> None:
        # Keep the channel clean — tool activity stays silent in v1; the final summary is the reply.
        pass

    async def send_tool_result(
        self,
        tool_name: str,
        result: str,
        is_error: bool,
        agent_id: str | None = None,
    ) -> None:
        # Intentionally silent: intermediate tool results (incl. recoverable failures the agent
        # works around) read as crashes mid-turn. The user sees the ack and the final reply.
        return

    async def send_permission_denied(self, tool_name: str, reason: str, agent_id: str | None = None) -> None:
        if reason == CALL_NOT_SHOWN_REASON:
            await self._send(CALL_SKIPPED_LINE.format(tool=sanitize_for_display(tool_name)))
            return
        await super().send_permission_denied(sanitize_for_display(tool_name), sanitize_for_display(reason), agent_id)

    async def send_error(
        self,
        error: str,
        detail: str | None = None,
        agent_id: str | None = None,
    ) -> None:
        text = f"❌ {error}"
        if detail:
            text += f"\n{detail[:600]}"
        await self._send(text)

    async def on_sign_in_read(self, event: SignInRead) -> None:
        if event.first_lapse and self.background and self._owner_reachable(self._owner_now()):
            await self.send_to_owner(SIGN_IN_LAPSED_LINE.format(sign_in=event.sign_in, agent=event.agent, host=event.host))

    async def on_heartbeat(self, event: Heartbeat) -> None:
        # No spinner in chat. Typing indicators can come in a later iteration.
        pass

    async def on_observation(self, event: Observation) -> None:
        """A tool result, then its artifact: the checked bytes, or one line saying why not, where the answer goes."""
        deadline = time.monotonic() + ARTIFACT_DEADLINE_S
        if self.background and event.staged:
            return
        target = self._target()
        await super().on_observation(event)
        ref = event.artifact
        if ref is None:
            return
        conversation = target if target is not None else await self._owner_conversation()
        why: str | None = NO_CONVERSATION
        if conversation is not None:
            counted = self._counted(target)
            why = await self._upload(ref, counted, conversation, deadline)
            if why is None or await self._say_undelivered(ref, why, counted, conversation, deadline):
                return
        log.warning(f"{self.channel_id}_artifact_undelivered", artifact=ref.id, why=why)

    async def _upload(self, ref: ArtifactRef, counted: bool, conversation: Any, deadline: float) -> str | None:
        """Why the artifact did not go out, or None when it did or the owner's cap dropped it."""
        try:
            found, data = await asyncio.wait_for(
                asyncio.to_thread(_checked, self.artifact_roots, ref), deadline - time.monotonic())
        except ArtifactRefused as refused:
            return refused.why
        except TimeoutError:
            return UNREADABLE
        dropped = counted and not self._owner_room()

        async def send() -> Any:
            try:
                return await asyncio.wait_for(
                    self._adapter.send_file(conversation, data, found.path.name, found.mime),
                    deadline - time.monotonic())
            except Exception as e:  # noqa: BLE001 — a failed upload must never end the turn
                log.error(f"{self.channel_id}_send_file_failed", error=repr(e))
                return _UNDELIVERED

        sent = await self._deliver(counted, conversation, send, 0)
        return UPLOAD_FAILED.format(size=format_size(len(data))) if sent is _UNDELIVERED and not dropped else None

    async def _say_undelivered(self, ref: ArtifactRef, why: str, counted: bool, conversation: Any,
                               deadline: float) -> bool:
        line = ARTIFACT_FAILED_LINE.format(id=ref.id, why=why)
        try:
            return await self._deliver(counted, conversation, lambda: asyncio.wait_for(
                self._adapter.send(conversation, line), max(deadline + 3 - time.monotonic(), 0)),
                len(line)) is not _UNDELIVERED
        except Exception as e:  # noqa: BLE001
            log.error(f"{self.channel_id}_send_failed", error=repr(e))
            return False
