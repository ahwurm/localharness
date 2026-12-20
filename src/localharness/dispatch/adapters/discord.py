"""The Discord adapter: discord.py's Client behind the ChatAdapter verbs. The only module under src/
that touches `discord`, and only inside connect() — importing this file needs no discord.py.

Holds what is Discord-specific and nothing else: the client and its privileged `message_content`
intent, its mention policy (nobody pinged but the person replied to), event wiring (`on_ready`,
`on_message`, `on_raw_reaction_add`), the self/bot author filter and the self reaction filter,
normalising a discord.Message into an InboundMessage, and the send / react / edit / reply / file
verbs (text sent with every masked link's address shown). The allow-list, queue, ack (default ✅),
chunking and asks live in DispatchChannel."""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import structlog

from localharness.channels.errors import ChannelStartError
from localharness.core.content import MAX_IMAGE_BYTES, ImageError, image_part
from localharness.dispatch.channel import InboundMessage, OnMessage, OnReaction
from localharness.dispatch.pairing import Sender

log = structlog.get_logger(__name__)


INVITE_PERMISSIONS = 101440
"""View Channel, Send Messages, Add Reactions, Attach Files and Read Message History."""
APP_INFO_TIMEOUT_S = 10.0
DISCORD_PY_MISSING = ("discord.py not installed — install the dispatch extra: uv sync --extra dispatch "
                      "(or pip install 'localharness[dispatch]')")

TOKEN_MISSING = (
    "Discord bot token missing — run `localharness plugins enable dispatch` to set "
    "dispatch.discord.token (~/.claude/channels/discord/.env is no longer read)")
"""The one line a start with no token gets. The last clause is for the person whose bot just
stopped starting: it borrowed Claude Code's token file, which belongs to another program."""

_MASKED_LINK = re.compile(
    r"\[([^\[\]\n]+)\]\(\s*<?(https?://(?:[^()<>\s]|\([^()<>\s]*\))+)>?\s*\)", re.IGNORECASE)
"""`[text](url)`, `[text](<url>)` and spaced forms, a URL with one level of parentheses kept whole
(a Wikipedia link)."""

_LINK_SEAM = re.compile(r"\]\((?=\s*<?https?://)", re.IGNORECASE)
"""What is left of a masked link :data:`_MASKED_LINK` did not take whole (nested brackets or a
newline in its text): breaking the `](` seam is enough for Discord to show it as plain text."""


def plain_links(text: str) -> str:
    """Every masked link as its text followed by its address — `click here (<https://…>)` — so
    model text cannot show one destination and open another. The angle brackets keep the address
    from unfurling into a preview."""
    return _LINK_SEAM.sub("] (", _MASKED_LINK.sub(r"\1 (<\2>)", text))


def _attachment_meta(msg: Any) -> tuple:
    """`(filename, size, content_type)` per uploaded file — metadata only, never the bytes."""
    return tuple((str(getattr(a, "filename", "")), int(getattr(a, "size", 0) or 0),
                  getattr(a, "content_type", None)) for a in (getattr(msg, "attachments", ()) or ()))


MAX_IMAGES_PER_MESSAGE = 4
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp")


def _is_image(a: Any) -> bool:
    return str(getattr(a, "content_type", "") or "").startswith("image/") \
        or str(getattr(a, "filename", "")).lower().endswith(_IMAGE_SUFFIXES)


async def _read_images(msg: Any) -> tuple[list[dict], list[str]]:
    """Image parts for the picture attachments (header-validated by core.content), plus one
    `[attachment <name> not read: <reason>]` note per picture that could not become a part — too
    big, over the per-message cap, unreadable, not really an image. Never a silent drop. Other
    files stay metadata only."""
    parts: list[dict] = []
    notes: list[str] = []
    for a in (getattr(msg, "attachments", ()) or ()):
        if not _is_image(a):
            continue
        name, size = str(getattr(a, "filename", "")), int(getattr(a, "size", 0) or 0)
        if len(parts) >= MAX_IMAGES_PER_MESSAGE:
            notes.append(f"[attachment {name} not read: only {MAX_IMAGES_PER_MESSAGE} images per message]")
            continue
        if size > MAX_IMAGE_BYTES:
            notes.append(f"[attachment {name} not read: {size / 1024 / 1024:.1f} MiB is over the "
                         f"{MAX_IMAGE_BYTES // 1024 // 1024} MiB limit]")
            continue
        try:
            parts.append(image_part(await a.read(), name=name))
        except ImageError as e:
            notes.append(f"[attachment {name} not read: {e}]")
        except Exception as e:  # noqa: BLE001 — a failed download is named, never fatal
            log.warning("discord_attachment_read_failed", name=name, error=f"{type(e).__name__}: {e}")
            notes.append(f"[attachment {name} not read: download failed ({type(e).__name__})]")
    return parts, notes


def _load_discord() -> Any:
    try:
        import discord
    except ImportError as e:
        raise ChannelStartError(DISCORD_PY_MISSING, permanent=True) from e
    return discord


def _intents(discord: Any) -> Any:
    intents = discord.Intents.default()
    intents.message_content = True  # privileged intent — must be enabled on the bot
    return intents


async def _logged_in(discord: Any, task: asyncio.Task, ready: asyncio.Event, token: str,
                     words: Callable[[BaseException | None, str], str]) -> None:
    """Return once `ready` is set; a login that fails never fires on_ready, so wait for whichever
    comes first. A failure is `words(error, why)` with the token scrubbed from `why`."""
    waiter = asyncio.create_task(ready.wait())
    try:
        await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        waiter.cancel()
    if not ready.is_set():
        err = None if task.cancelled() else task.exception()
        why = f"{type(err).__name__}: {err}" if err else "the client stopped before it was ready"
        raise ChannelStartError(
            words(err, why.replace(token, "**********")),
            permanent=isinstance(err, (discord.LoginFailure, discord.PrivilegedIntentsRequired))) from None


async def _stopped(client: Any, task: asyncio.Task | None) -> None:
    await client.close()
    if task is not None:
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


def _sender(user: Any) -> Sender:
    return Sender(str(user.id), user.name, user.global_name or user.display_name)


@dataclass(frozen=True)
class PairClient:
    bot_name: str
    application_id: int | None
    guild_count: Callable[[], int]
    owner: Sender | None
    no_owner: str
    next_dm: Callable[[Callable[[str], bool], float], Any]


async def _owner_of(client: Any) -> tuple[Sender | None, str]:
    """The account Discord lists as the bot's owner, or why there is none: `"team"` or the error's class."""
    try:
        info = await asyncio.wait_for(client.application_info(), APP_INFO_TIMEOUT_S)
        return (None, "team") if info.team else (_sender(info.owner), "")
    except Exception as exc:  # noqa: BLE001 — a lookup that fails sends the person to the code route
        return None, type(exc).__name__


def _pair_words(discord: Any, err: BaseException | None, why: str) -> str:
    if isinstance(err, discord.LoginFailure):
        return "Login failed: the token was rejected. Set it again: localharness plugins enable dispatch"
    if isinstance(err, discord.PrivilegedIntentsRequired):
        return ("Login failed: the Message Content intent is off. Turn it on in the Discord Developer "
                "Portal, Bot page. (`start` needs it.)")
    return f"Login failed: {why}"


@asynccontextmanager
async def pair_client(token: str):
    """Discord's facts for pairing: who owns the bot, how many servers it is in, and the first direct
    message the caller accepts. Replies, reacts and logs nothing."""
    discord = _load_discord()
    client = discord.Client(intents=_intents(discord))
    ready, inbox = asyncio.Event(), asyncio.Queue()

    @client.event
    async def on_ready() -> None:
        ready.set()

    @client.event
    async def on_message(msg: Any) -> None:
        if isinstance(msg.channel, discord.DMChannel) and not msg.author.bot and msg.author.id != client.user.id:
            inbox.put_nowait(msg)

    async def next_dm(accept: Callable[[str], bool], window_s: float) -> Sender | None:
        start, wall_start = time.monotonic(), time.time()
        while (left := window_s - (time.monotonic() - start)) > 0 and time.time() - wall_start <= window_s:
            try:
                msg = await asyncio.wait_for(inbox.get(), min(left, 5.0))
            except TimeoutError:
                continue
            if accept(msg.content or "") and time.time() - wall_start <= window_s:
                return _sender(msg.author)
        return None

    task = asyncio.create_task(client.start(token))
    try:
        await _logged_in(discord, task, ready, token, partial(_pair_words, discord))
        owner, no_owner = await _owner_of(client)
        yield PairClient(str(client.user), client.application_id, lambda: len(client.guilds),
                         owner, no_owner, next_dm)
    finally:
        await _stopped(client, task)


class DiscordAdapter:
    platform = "discord"
    title = "Discord"
    message_limit = 2000  # Discord's hard per-message character cap
    render_note = (
        "Your replies are read in Discord, often on a phone. Keep them short and plain. Discord shows **bold**, "
        "*italic*, `code`, fenced code, `-` lists and `>` quotes. Do not use tables, and use a heading only in a "
        "long reply. A message holds 2000 characters; a longer reply is split.")

    def __init__(self, token: str) -> None:
        self._token = token
        self._client: Any = None
        self._client_task: asyncio.Task | None = None
        self._discord: Any = None
        self._owner_dms: dict[str, Any] = {}

    async def connect(self, on_message: OnMessage, on_reaction: OnReaction) -> None:
        """Log in and return once the gateway is ready. Refuses before any network: no discord.py,
        or no token (the token itself is never in a message)."""
        discord = _load_discord()
        if not self._token:
            raise ChannelStartError(TOKEN_MISSING, permanent=True)
        self._discord = discord
        deliver = on_message  # the channel's gate; the name is reused by discord's event below
        # No mass, role or user pings from model text; a reply still notifies the person replied
        # to. Set on the client, it is the default of every send, edit, reply and file below.
        client = self._client = discord.Client(
            intents=_intents(discord),
            allowed_mentions=discord.AllowedMentions(everyone=False, users=False, roles=False, replied_user=True))
        ready = asyncio.Event()

        @client.event
        async def on_ready() -> None:
            log.info("discord_ready", bot=str(client.user))
            ready.set()

        @client.event
        async def on_message(msg: Any) -> None:
            if client.user is not None and msg.author.id == client.user.id:
                return
            # The bytes are fetched by the channel, and only after its allow gate admits the
            # author and conversation: a stranger's upload is never downloaded.
            await deliver(InboundMessage(
                author_id=str(msg.author.id), conversation_id=str(msg.channel.id),
                text=msg.content or "", is_bot=bool(msg.author.bot), handle=msg,
                conversation=msg.channel, attachments=_attachment_meta(msg),
                load_images=(lambda: _read_images(msg)) if any(map(_is_image, msg.attachments or ())) else None,
            ))

        @client.event
        async def on_raw_reaction_add(payload: Any) -> None:
            # RAW, not on_reaction_add: the raw event needs no message cache, so a permission
            # question still resolves after a reconnect. The bot pre-reacts to its own questions
            # and the gateway echoes those back: its reactions are never answers.
            if client.user is not None and str(getattr(payload, "user_id", "")) == str(client.user.id):
                return
            await on_reaction(str(getattr(payload, "user_id", "")),
                              int(getattr(payload, "message_id", 0) or 0),
                              str(getattr(payload, "emoji", "")))

        task = self._client_task = asyncio.create_task(client.start(self._token))
        await _logged_in(discord, task, ready, self._token, lambda err, why: f"Discord login failed — {why}")

    async def close(self) -> None:
        if self._client is not None:
            await _stopped(self._client, self._client_task)

    async def owner_conversation(self, owner_id: str) -> Any:
        """The owner's direct messages, opened on first use for each owner id and kept for the session."""
        if owner_id not in self._owner_dms:
            self._owner_dms[owner_id] = await (await self._client.fetch_user(int(owner_id))).create_dm()
        return self._owner_dms[owner_id]

    async def send(self, conversation: Any, text: str) -> Any:
        return await conversation.send(plain_links(text), suppress_embeds=True)

    async def react(self, message: Any, emoji: str) -> None:
        await message.add_reaction(emoji)

    def typing(self, conversation: Any) -> Any:
        return conversation.typing()

    async def edit(self, handle: Any, text: str) -> None:
        await handle.edit(content=plain_links(text), suppress=True)

    async def reply(self, handle: Any, text: str) -> Any:
        return await handle.reply(plain_links(text), suppress_embeds=True)

    async def send_file(self, conversation: Any, path: Any, mime: str) -> Any:
        file = self._discord.File(str(path), filename=Path(path).name)
        return await conversation.send(file=file, suppress_embeds=True)
