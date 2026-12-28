"""Shared support for every dispatch test : env isolation + a recording fake `discord`.

SAFETY: a developer's environment may hold a live bot token in `LOCALHARNESS_DISCORD_TOKEN` or
`DISCORD_BOT_TOKEN`. Nothing reads those variables since 0.17.1 (the env fallback is gone, and
Claude Code's `~/.claude/channels/discord/.env` was never read), but every dispatch test still
calls `isolate_discord_env` FIRST, so `Path.home()` is a tmp dir and the five old variables are
unset — no test can ever see, print or log in with the real token; a test that proves the
variables are ignored sets them itself.

The fake `discord` module stands in at the discord.py API boundary (Intents, AllowedMentions,
Client.event / start / close, messages with send / add_reaction / edit / reply). It never touches
the network. Like the real gateway, a reaction the bot adds comes back to it as a raw reaction
event from its own user id (`BOT_USER_ID`): the adapter's self filter is what drops it.
Every outbound call lands as one `(op, target, payload)` tuple in ONE shared `fake.log`, in call
order: `target` is a fake id string (`c<channel id>` for a channel, `m<message id>` for a
message), `payload` the exact text or emoji. Ids are deterministic counters, never time-derived.
Generalised (copied, not imported) from tests/unit/test_discord_pending_notice.py and
tests/unit/test_channel_permission_asks.py.
"""
from __future__ import annotations

import asyncio
import os
import sys
import types
from pathlib import Path
from typing import Any

DISCORD_ENV = (
    "LOCALHARNESS_DISCORD_TOKEN",
    "DISCORD_BOT_TOKEN",
    "LOCALHARNESS_DISCORD_ALLOW",
    "LOCALHARNESS_DISCORD_CHANNELS",
    "LOCALHARNESS_DISCORD_ACK",
)
BOT_USER_ID = 999
DM_CHANNEL_OFFSET = 10000

Record = tuple[str, "str | None", str]


def isolate_discord_env(monkeypatch, tmp_path: Path) -> Path:
    """HOME -> `tmp_path/home` (created); the five Discord env sources deleted."""
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # where Windows looks first
    for name in DISCORD_ENV:
        monkeypatch.delenv(name, raising=False)
    assert Path.home().resolve().is_relative_to(tmp_path.resolve()), Path.home()
    assert not any(os.environ.get(n) for n in DISCORD_ENV)
    return home


class FakeDiscord:
    """The recording fake. `module` is what sits in `sys.modules["discord"]`."""

    def __init__(self) -> None:
        self.log: list[Record] = []
        self.typing_log: list[tuple[str, str]] = []
        self.client: Any = None
        self.files: list[Any] = []
        self.fail_edits = False
        self.suppressed: list[tuple[str, Any]] = []
        self.owner_lookups: list[int] = []
        self.refuse_dms = False
        self.fail_owner_lookup = False
        self.application_id: int | None = 4242
        self.guilds: list[Any] = [object()]
        self.app_owner: Any = types.SimpleNamespace(id=777, name="alex", global_name="Alex", display_name="Alex")
        self.app_team: Any = None
        self.app_info_error: BaseException | None = None
        self.app_info_hangs = False
        self.login_error: BaseException | None = None
        self.bot_name = "harnessbot#0"
        self._next_id = 1000
        self._channels: dict[int, Any] = {}
        self._last_sent: Any = None
        self.module = self._build_module()

    # ---------------------------------------------------------------- ids, channels, messages

    def _id(self) -> int:
        self._next_id += 1
        return self._next_id

    def channel(self, channel_id: int) -> "_FakeChannel":
        if channel_id not in self._channels:
            kind = _FakeDM if channel_id >= DM_CHANNEL_OFFSET else _FakeChannel
            self._channels[channel_id] = kind(self, channel_id)
        return self._channels[channel_id]

    def dm_channel(self, user_id: int) -> "_FakeChannel":
        return self.channel(DM_CHANNEL_OFFSET + int(user_id))

    def message(self, author_id: int, channel_id: int, content: str, *, bot: bool = False,
                attachments: list | None = None, dm: bool = False, name: str | None = None,
                global_name: str | None = None) -> "_FakeMessage":
        name = name or f"user{author_id}"
        author = types.SimpleNamespace(id=author_id, bot=bot, name=name, global_name=global_name,
                                       display_name=global_name or name)
        channel = self.dm_channel(author_id) if dm else self.channel(channel_id)
        return _FakeMessage(self, self._id(), channel, content, author, attachments=attachments or [])

    @property
    def last_sent(self) -> "_FakeMessage":
        return self._last_sent

    async def deliver(self, msg: "_FakeMessage") -> None:
        await self.client.events["on_message"](msg)

    async def deliver_dm(self, author_id: int, content: str, **kw: Any) -> None:
        await self.deliver(self.message(author_id, 0, content, dm=True, **kw))

    async def react(self, message_id: int, user_id: int, emoji: str) -> None:
        payload = types.SimpleNamespace(user_id=user_id, message_id=message_id, emoji=emoji)
        await self.client.events["on_raw_reaction_add"](payload)

    # ---------------------------------------------------------------- the module

    def _build_module(self) -> types.ModuleType:
        fake = self
        mod = types.ModuleType("discord")

        class Intents:
            def __init__(self) -> None:
                self.message_content = False

            @classmethod
            def default(cls) -> "Intents":
                return cls()

        class AllowedMentions:
            """Stores its keyword arguments, like discord.AllowedMentions' four flags."""

            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            @classmethod
            def none(cls) -> "AllowedMentions":
                return cls(everyone=False, users=False, roles=False, replied_user=False)

        async def _dm(user_id: int) -> "_FakeChannel":
            return fake.dm_channel(user_id)

        class Client:
            def __init__(self, *, intents: Any = None, allowed_mentions: Any = None, **_: Any) -> None:
                self.intents = intents
                self.allowed_mentions = allowed_mentions
                self.user = _BotUser(fake)
                self.events: dict[str, Any] = {}
                self._closed = asyncio.Event()
                fake.client = self

            @property
            def application_id(self) -> int | None:
                return fake.application_id

            @property
            def guilds(self) -> list[Any]:
                return fake.guilds

            async def application_info(self) -> Any:
                if fake.app_info_hangs:
                    await asyncio.sleep(3600)
                if fake.app_info_error is not None:
                    raise fake.app_info_error
                return types.SimpleNamespace(owner=fake.app_owner, team=fake.app_team)

            def event(self, fn):
                self.events[fn.__name__] = fn
                return fn

            async def start(self, token: str) -> None:
                fake.log.append(("connect", "client",
                                 f"message_content={getattr(self.intents, 'message_content', None)}"))
                if fake.login_error is not None:
                    raise fake.login_error
                await self.events["on_ready"]()
                await self._closed.wait()

            async def fetch_user(self, user_id: int) -> Any:
                if fake.fail_owner_lookup:
                    raise RuntimeError("unknown user")
                fake.owner_lookups.append(user_id)
                return types.SimpleNamespace(id=user_id, create_dm=lambda: _dm(user_id))

            async def close(self) -> None:
                fake.log.append(("close", "client", ""))
                self._closed.set()

        class File:
            def __init__(self, fp: Any, filename: str | None = None, **_: Any) -> None:
                self.fp = fp
                self.filename = filename or Path(str(fp)).name
                self.text = Path(str(fp)).read_text(encoding="utf-8", errors="replace") if Path(str(fp)).is_file() else None
                fake.files.append(self)

        mod.Intents = Intents
        mod.AllowedMentions = AllowedMentions
        mod.Client = Client
        mod.File = File
        mod.DMChannel = _FakeDM
        mod.LoginFailure = type("LoginFailure", (Exception,), {})
        mod.PrivilegedIntentsRequired = type("PrivilegedIntentsRequired", (Exception,), {})
        return mod


class _FakeChannel:
    def __init__(self, fake: FakeDiscord, channel_id: int) -> None:
        self._fake = fake
        self.id = channel_id

    async def send(self, content: str = "", **kw: Any) -> "_FakeMessage":
        if self._fake.refuse_dms and self.id >= DM_CHANNEL_OFFSET:
            raise RuntimeError("cannot send messages to this user")
        self._fake.log.append(("send", f"c{self.id}", content))
        self._fake.suppressed.append(("send", kw.get("suppress_embeds", False)))
        if kw.get("file") is not None:
            self._fake.log.append(("file", f"c{self.id}", kw["file"].filename))
        author = types.SimpleNamespace(id=BOT_USER_ID, bot=True)
        msg = _FakeMessage(self._fake, self._fake._id(), self, content, author)
        self._fake._last_sent = msg
        return msg

    def typing(self) -> _Typing:
        return _Typing(self._fake, f"c{self.id}")


class _FakeDM(_FakeChannel):
    """What `isinstance(channel, discord.DMChannel)` is true of."""


class _BotUser:
    id = BOT_USER_ID

    def __init__(self, fake: FakeDiscord) -> None:
        self._fake = fake

    def __str__(self) -> str:
        return self._fake.bot_name


class _Typing:
    def __init__(self, fake: FakeDiscord, target: str) -> None:
        self._fake, self._target = fake, target

    async def __aenter__(self) -> None:
        self._fake.typing_log.append((self._target, "start"))

    async def __aexit__(self, *exc: Any) -> None:
        self._fake.typing_log.append((self._target, "stop"))


class _FakeMessage:
    def __init__(self, fake: FakeDiscord, message_id: int, channel: _FakeChannel, content: str,
                 author: Any, *, attachments: list | None = None) -> None:
        self._fake = fake
        self.id = message_id
        self.channel = channel
        self.content = content
        self.author = author
        self.attachments = attachments or []

    async def add_reaction(self, emoji: str) -> None:
        self._fake.log.append(("react", f"m{self.id}", str(emoji)))
        # The gateway echoes the bot's own reaction back to it, as the real one does.
        client = self._fake.client
        handler = client.events.get("on_raw_reaction_add") if client is not None else None
        if handler is not None:
            await handler(types.SimpleNamespace(user_id=BOT_USER_ID, message_id=self.id,
                                                emoji=str(emoji)))

    async def edit(self, content: str = "", **kw: Any) -> None:
        self._fake.suppressed.append(("edit", kw.get("suppress", False)))
        if self._fake.fail_edits:
            self._fake.log.append(("edit_failed", f"m{self.id}", content))
            raise RuntimeError("cannot edit this message")
        self._fake.log.append(("edit", f"m{self.id}", content))
        self.content = content

    async def reply(self, content: str = "", **kw: Any) -> None:
        self._fake.suppressed.append(("reply", kw.get("suppress_embeds", False)))
        self._fake.log.append(("reply", f"m{self.id}", content))


def install_fake_discord(monkeypatch) -> FakeDiscord:
    fake = FakeDiscord()
    monkeypatch.setitem(sys.modules, "discord", fake.module)
    return fake


def at_a_terminal(monkeypatch) -> None:
    """Start's reading says a person at a terminal started the session."""
    monkeypatch.setattr("localharness.cli.workspace.local_operator", lambda no_input: not no_input)


def build_dispatch_discord(bus, *, allow, channels, ack, state_dir=None, owner=""):
    """DispatchChannel over the real DiscordAdapter (token "t"), on the same fake `discord`.
    `state_dir` (49-08) is where the outbound artifact path looks; None = no artifacts."""
    from localharness.dispatch.adapters.discord import DiscordAdapter
    from localharness.dispatch.channel import DispatchChannel

    return DispatchChannel(bus, {"adapter": DiscordAdapter(token="t"), "allow": set(allow),
                                 "channels": set(channels), "ack": ack, "owner": owner,
                                 "state_dir": state_dir})


async def read_turn(ch) -> str:
    """Read the next message and open the message turn the session loop opens for it."""
    text = await ch.read_input()
    await ch.turn_started("message")
    return text


def discord_events(ch) -> dict[str, Any]:
    """The handlers the Discord adapter registered on its (fake) client, by event name."""
    return ch._adapter._client.events
