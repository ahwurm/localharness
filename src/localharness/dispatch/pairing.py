"""Pairing a Discord account from a terminal: the one-time code, its test and the flow top to bottom."""
from __future__ import annotations

import asyncio
import hmac
import secrets
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import NamedTuple

from rich.markup import escape

from localharness.core.sanitize import one_line
from localharness.dispatch.plugin import OWNER_LESS_LINE

ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
CODE_LENGTH = 8
WINDOW_S = 300

OFF_LINE = "dispatch is off. Pairing only adds your account; turn it on afterwards: localharness plugins enable dispatch"
INVITE_LINES = ("The bot is in no server yet. Invite it:\n"
                "  https://discord.com/oauth2/authorize?client_id={app}&scope=bot&permissions={permissions}")
TEAM_LINE = "Discord names no single owner for this bot (a team owns it)."
LOOKUP_LINE = "Could not read the bot's owner from Discord ({why})."
CODE_LINE = "From your own Discord account, send the bot this code as a direct message: {code}"
ANOTHER_LINE = "To add another account, send the bot this code from it as a direct message: {code}"
WAIT_LINE = "Waiting up to 5 minutes. Ctrl-C stops it and writes nothing."
STOPPED = "Stopped. Nothing was written."
TIMED_OUT = "No message with the code arrived in 5 minutes. Nothing was written. "
TIMED_OUT_IN_A_SERVER = TIMED_OUT + ("The code may have been mistyped, or your account and the bot may not "
                                     "share a server; run the command again for a new code.")
TIMED_OUT_NO_SERVER = TIMED_OUT + ("The bot is in no server: invite it with the link above, then run the "
                                   "command again for a new code.")
MEANING = ("Allowing this account lets it drive the agent as you can at this terminal: it can run what you "
           "can run and answer the agent's permission questions. Treat it like a shell login.")
OWNER_NOTE = "Discord lists this account as the owner of the bot. If that is not you, answer n."
CODE_NOTE = "It sent the code."
WAY_BACK = ("Pair after it has stopped, then start it again: "
            "localharness start --channel discord --autostart on")


class Sender(NamedTuple):
    id: str
    username: str
    display_name: str


class Saved(NamedTuple):
    path: Path
    ids: list[str]


class Refused(Exception):
    """The write was refused; the text is what to tell the person, secrets already scrubbed."""


def make_code() -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(CODE_LENGTH))


def accepts(code: str) -> Callable[[str], bool]:
    """A message is the code when, stripped, it is 8 ASCII characters of the alphabet (any case) equal to it."""
    def accept(content: str) -> bool:
        text = content.strip()
        if not (text.isascii() and len(text) == CODE_LENGTH):
            return False
        text = text.upper()
        return all(c in ALPHABET for c in text) and hmac.compare_digest(text.encode(), code.encode())
    return accept


def _shown(sender: Sender) -> tuple[str, str, str]:
    return tuple(escape(one_line(v)) for v in sender)  # type: ignore[return-value]


async def _allowed(sender: Sender, note: str, confirm: Callable[..., Awaitable[bool | None]],
                   say: Callable[[str], None]) -> bool | None:
    ident, handle, name = _shown(sender)
    say(f"@{handle}   id {ident}   shown as \"{name}\"")
    say(note)
    say(MEANING)
    return await confirm(text=f"Allow @{one_line(sender.username)}?", default=False)


def _already(sender: Sender, say: Callable[[str], None]) -> int:
    ident, handle, _ = _shown(sender)
    say(f"@{handle} (id {ident}) is already allowed. Nothing was written.")
    return 0


def _write(sender: Sender, save: Callable[[str], Saved | None], configured_owner: str, enabled: bool,
           say: Callable[[str], None]) -> int:
    ident, handle, _ = _shown(sender)
    try:
        saved = save(sender.id)
    except Refused as refused:
        say(escape(str(refused)))
        return 2
    if saved is None:
        return _already(sender, say)
    say(f"Allowed @{handle} (id {ident}), in {escape(str(saved.path))}.")
    if len(saved.ids) > 1 and not configured_owner:
        say(escape(OWNER_LESS_LINE))
    say("Next: localharness start --channel discord" if enabled else "Next: localharness plugins enable dispatch")
    return 0


async def _pair(client, code: str, allowed: list[str], configured_owner: str, enabled: bool,
                save: Callable[[str], Saved | None], confirm: Callable[..., Awaitable[bool | None]],
                say: Callable[[str], None]) -> int:
    from localharness.dispatch.adapters.discord import INVITE_PERMISSIONS

    if not enabled:
        say(OFF_LINE)
    say(f"Logged in as {escape(one_line(client.bot_name))}.")
    if client.guild_count() == 0 and client.application_id is not None:
        say(INVITE_LINES.format(app=client.application_id, permissions=INVITE_PERMISSIONS))
    owner, code_line = client.owner, CODE_LINE
    if owner is None:
        say(TEAM_LINE if client.no_owner == "team" else LOOKUP_LINE.format(why=escape(one_line(client.no_owner))))
    elif owner.id in allowed:
        say(f"The bot's owner @{_shown(owner)[1]} is already allowed.")
        code_line = ANOTHER_LINE
    elif (yes := await _allowed(owner, OWNER_NOTE, confirm, say)) is None:
        say(STOPPED)
        return 1
    elif yes:
        return _write(owner, save, configured_owner, enabled, say)
    say(code_line.format(code=code))
    say(WAIT_LINE)
    sender = await client.next_dm(accepts(code), WINDOW_S)
    if sender is None:
        say(TIMED_OUT_NO_SERVER if client.guild_count() == 0 else TIMED_OUT_IN_A_SERVER)
        return 1
    if sender.id in allowed:
        return _already(sender, say)
    if await _allowed(sender, CODE_NOTE, confirm, say) is not True:
        say("Nothing was written.")
        return 1
    return _write(sender, save, configured_owner, enabled, say)


async def run(token: str, allowed: list[str], configured_owner: str, enabled: bool, config_dir: Path,
              save: Callable[[str], Saved | None], confirm: Callable[..., Awaitable[bool | None]],
              say: Callable[[str], None]) -> int:
    """Pair one account and return the exit code: 0 allowed, 1 not paired, 2 refused or login failed."""
    from localharness.channels.errors import ChannelStartError
    from localharness.dispatch.adapters.discord import pair_client
    from localharness.dispatch.channel import session_lock

    try:
        lock = session_lock(Path(config_dir), "discord")
    except ChannelStartError as err:
        say(escape(str(err)))
        if not err.permanent:
            say(WAY_BACK)
        return 2
    try:
        async with pair_client(token) as client:
            return await _pair(client, make_code(), allowed, configured_owner, enabled, save, confirm, say)
    except ChannelStartError as err:
        say(escape(str(err)))
        return 2
    except (KeyboardInterrupt, asyncio.CancelledError):
        say(STOPPED)
        return 1
    finally:
        lock.close()
