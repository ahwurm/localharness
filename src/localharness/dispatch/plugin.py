"""The dispatch plugin: chat platforms as a channel — `start --channel discord` drives the agent from
allowlisted chat messages, replies posted back.

Off by default; needs the `dispatch` install extra (discord.py). plugins/builtin.py imports this
module for every `--help`, `doctor` and `plugins list`, so at module level it imports only the
plugin API and its own settings; the channel core and the adapters are imported inside the methods
(importing anything under localharness.channels runs channels/__init__.py, which pulls in
prompt_toolkit). start() opens no network: the gateway connects when the REPL starts the channel.
The settings are the only source of the Discord token, allow-list, channels and ack."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from localharness.dispatch.config import DiscordSettings, DispatchConfig
from localharness.plugins.api import Availability, Check, Plugin, PluginContext, PluginManifest, SetupField

if TYPE_CHECKING:
    from localharness.channels.base import ChannelAdapter
    from localharness.core.bus import EventBus

NOT_CONFIGURED_HINT = ("localharness plugins enable dispatch --set discord.token=… "
                       "--set discord.allow=<your user id>")
OWNER_LESS_LINE = ("discord: several accounts are allowed and none is the owner, so nothing is sent first: "
                   "localharness plugins enable dispatch --set discord.owner=<id>")


def _effective(ctx: PluginContext) -> DiscordSettings:
    """The Discord settings of this context (a context without a DispatchConfig has the defaults)."""
    cfg = ctx.config if isinstance(ctx.config, DispatchConfig) else DispatchConfig()
    return cfg.discord


class DispatchPlugin(Plugin):
    """chat: Discord

    Allowlisted messages become turns; replies and permission asks go back to the chat."""

    manifest = PluginManifest(
        name="dispatch", version="0.1.0", kind="channel", enabled_by_default=False,
        requires_extra="dispatch", channels=("discord",),
        setup=(SetupField(key="discord.token", prompt="Discord bot token", secret=True),
               SetupField(key="discord.allow", prompt="Your Discord user id(s), comma-separated")),
        setup_help=(
            "In the Discord Developer Portal, open your bot and turn on the Message Content intent.\n"
            "Invite the bot to your server (OAuth2 > URL Generator, scope 'bot').\n"
            "In Discord, turn on Developer Mode (Settings > Advanced), then right-click your name > "
            "Copy User ID."),
        next_steps="Then start the Discord session: localharness start --channel discord",
        agent_prompt=(
            "Set up the LocalHarness dispatch plugin on this machine. Install LocalHarness with its\n"
            "dispatch extra, keeping the extras I already use. Walk me through the Discord side: in the\n"
            "Discord Developer Portal, create a bot, turn on the Message Content intent and invite it to\n"
            "my server (OAuth2 > URL Generator, scope bot); then have me turn on Developer Mode and copy\n"
            "my user id. Then run `localharness plugins enable dispatch` and let me type the token at its\n"
            "hidden prompt myself: never print the token, store it in a file, or paste it into this\n"
            "chat. You are done when `localharness doctor` shows Discord configured and\n"
            "`localharness start --channel discord` answers my message."),
    )
    ConfigModel = DispatchConfig
    AgentConfigModel = None
    wants_artifacts = False

    def __init__(self) -> None:
        self.startup_warnings: list[str] = []
        self._settings: DiscordSettings | None = None
        self._state_dir: Path | None = None
        self._config_dir: Path | None = None

    async def configure(self, ctx: PluginContext) -> Availability:
        """Always ready: an unconfigured Discord refuses at `start --channel discord`, never here,
        so a terminal session with the plugin on is unaffected."""
        return "ready"

    async def start(self, ctx: PluginContext) -> None:
        """Resolve the settings once. No network."""
        self._settings = _effective(ctx)
        self._state_dir = ctx.paths.state_dir
        self._config_dir = ctx.paths.global_config_dir

    def channels(self) -> dict[str, type[ChannelAdapter]]:
        from localharness.dispatch.adapters import ADAPTERS
        from localharness.dispatch.channel import DispatchChannel
        return {name: DispatchChannel for name in ADAPTERS}

    def make_channel(self, name: str, bus: EventBus) -> ChannelAdapter:
        """The channel for `name`, built from the settings start() resolved."""
        from localharness.dispatch.adapters import ADAPTERS, load_adapter
        if name not in ADAPTERS:
            raise ValueError(f"dispatch has no {name!r} adapter (it has: {', '.join(ADAPTERS)})")
        if self._settings is None:
            from localharness.channels.errors import ChannelStartError
            raise ChannelStartError("the dispatch plugin was not started — no settings to build a channel")
        from localharness.dispatch.channel import DispatchChannel
        s = self._settings
        adapter: Any = load_adapter(name)(token=s.token.get_secret_value())
        return DispatchChannel(bus, {"adapter": adapter, "allow": set(s.allow), "channels": set(s.channels),
                                     "ack": s.ack, "owner": s.resolved_owner(),
                                     "state_dir": self._state_dir, "config_dir": self._config_dir})

    def doctor(self, ctx: PluginContext) -> list[Check]:
        """Configured or not, from the settings (doctor runs without start()). Never the token, and
        no login."""
        s = _effective(ctx)
        token, allow = bool(s.token.get_secret_value()), bool(s.allow)
        if token and allow:
            where = f"{len(s.channels)} channel(s)" if s.channels else "any channel the bot can see"
            rows = [Check(name="dispatch", status="pass",
                          detail=f"Discord configured — {len(s.allow)} allowed user(s); listens in {where}")]
            if not s.resolved_owner():
                rows.append(Check(name="dispatch", status="warn", detail=OWNER_LESS_LINE))
        else:
            missing = [k for k, ok in (("token", token), ("allow", allow)) if not ok]
            detail = "Discord not configured" + ("" if len(missing) == 2 else
                                                 f" — dispatch.discord.{missing[0]} is empty")
            rows = [Check(name="dispatch", status="skip", detail=detail, hint=NOT_CONFIGURED_HINT)]
        return rows
