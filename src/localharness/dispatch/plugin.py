"""The dispatch plugin: chat platforms as a channel — `start --channel discord` drives the agent from
allowlisted chat messages, replies posted back.

Off by default; needs the `dispatch` install extra (discord.py). plugins/builtin.py imports this
module for every `--help`, `doctor` and `plugins list`, so at module level it imports no chat SDK
and nothing under localharness.channels; the channel core and the adapters are imported inside the
methods (importing anything under localharness.channels runs channels/__init__.py, which pulls in
prompt_toolkit). start() opens no network: the gateway connects when the REPL starts the channel.
The settings are the only source of the Discord token, allow-list, channels and ack."""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog

from localharness.core.private_files import open_regular
from localharness.dispatch.config import DiscordSettings, DispatchConfig
from localharness.plugins.api import Availability, Check, Plugin, PluginContext, PluginManifest, SetupField

if TYPE_CHECKING:
    from localharness.channels.base import ChannelAdapter
    from localharness.core.bus import EventBus

log = structlog.get_logger(__name__)

NOT_CONFIGURED_HINT = "localharness plugins enable dispatch --set discord.token=…"
PAIR_STEP = "localharness plugins pair dispatch"
OWNER_LESS_LINE = ("discord: several accounts are allowed and none is the owner, so nothing is sent first: "
                   "localharness plugins enable dispatch --set discord.owner=<id>")
UNREADABLE_LINE = ("discord: the dispatch.discord settings in {files} cannot be read or are not valid, so until "
                   "they are this session answers nobody, you included. Save a fixed file (no restart needed); "
                   "`localharness doctor` names most causes, and the `error=` on this line the rest.")
SETTINGS_CAP = 1 << 20


def _effective(ctx: PluginContext) -> DiscordSettings:
    """The Discord settings of this context (a context without a DispatchConfig has the defaults)."""
    cfg = ctx.config if isinstance(ctx.config, DispatchConfig) else DispatchConfig()
    return cfg.discord


def _stamp(path: str) -> tuple[int, int, int, int] | None:
    """What differs after the file is edited, replaced or made readable again."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino


def _layer(path: str) -> dict:
    """One settings file's `dispatch` section; a link is followed, as at start."""
    import yaml
    try:
        with os.fdopen(open_regular(path), "rb") as fh:
            raw = fh.read(SETTINGS_CAP + 1)
    except FileNotFoundError:
        return {}
    if len(raw) > SETTINGS_CAP:
        raise ValueError(f"over {SETTINGS_CAP} bytes")
    return (yaml.safe_load(raw.decode("utf-8")) or {}).get("dispatch") or {}


def _live_access(files: tuple[str, str]) -> Callable[[], tuple[frozenset[str], frozenset[str], str] | None]:
    from localharness.config.overlay import deep_merge
    seen: tuple | None = None
    access = said = None

    def live():
        nonlocal seen, access, said
        stamp = tuple(map(_stamp, files))
        if stamp != seen:
            seen = stamp
            try:
                section = deep_merge(*map(_layer, files))
                s = DispatchConfig.model_validate({k: v for k, v in section.items() if k != "enabled"}).discord
                access, said = (frozenset(s.allow), frozenset(s.channels), s.resolved_owner()), None
            except Exception as exc:  # noqa: BLE001 — unusable settings admit nobody; the type only, a message can quote a value
                access = None
                seen = None if isinstance(exc, OSError) else stamp  # a failure of the moment is tried again; bad bytes stay bad until the file changes
                if said != stamp:
                    said = stamp
                    log.warning(UNREADABLE_LINE.format(files=" and ".join(files)), error=type(exc).__name__)
        return access

    return live


class DispatchPlugin(Plugin):
    """chat: Discord

    Allowlisted messages become turns; replies and permission asks go back to the chat."""

    @staticmethod
    def pairing():
        from localharness.dispatch import pairing
        return pairing

    manifest = PluginManifest(
        name="dispatch", version="0.1.0", kind="channel", enabled_by_default=False,
        requires_extra="dispatch", channels=("discord",),
        setup=(SetupField(key="discord.token", prompt="Discord bot token", secret=True),),
        setup_help=(
            "In the Discord Developer Portal, open your bot and turn on the Message Content intent.\n"
            "Invite the bot to your server (OAuth2 > URL Generator, scope 'bot', permissions: View Channel, "
            "Send Messages, Add Reactions, Attach Files, Read Message History).\n"
            "Know your user ID already? Skip pairing: --set discord.allow=<id> (Developer Mode: Settings > "
            "Advanced, then right-click your own name > Copy User ID; a channel's ID is not your user ID)."),
        next_steps="Then start the Discord session: localharness start --channel discord",
        agent_prompt=(
            "Set up the LocalHarness dispatch plugin on this machine. Install LocalHarness with its\n"
            "dispatch extra, keeping the extras I already use. Walk me through the Discord side: in the\n"
            "Discord Developer Portal, create a bot, turn on the Message Content intent and invite it to\n"
            f"my server (OAuth2 > URL Generator, scope bot); then tell me to run `{PAIR_STEP}`\n"
            "myself, at my terminal: do not run it, and do not ask me for my user id. Then run\n"
            "`localharness plugins enable dispatch` and let me type the token at its\n"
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
        from localharness.config.loader import ConfigLoader
        from localharness.dispatch.adapters import ADAPTERS, load_adapter
        if name not in ADAPTERS:
            raise ValueError(f"dispatch has no {name!r} adapter (it has: {', '.join(ADAPTERS)})")
        if self._settings is None:
            from localharness.channels.errors import ChannelStartError
            raise ChannelStartError("the dispatch plugin was not started — no settings to build a channel")
        from localharness.dispatch.channel import DispatchChannel
        s = self._settings
        adapter: Any = load_adapter(name)(token=s.token.get_secret_value())
        files = ConfigLoader(config_dir=self._config_dir).plugin_layer_files()[:2]
        return DispatchChannel(bus, {"adapter": adapter, "allow": set(s.allow), "channels": set(s.channels),
                                     "ack": s.ack, "owner": s.resolved_owner(),
                                     "state_dir": self._state_dir, "config_dir": self._config_dir,
                                     "live": _live_access(files)})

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
            if token:
                detail, hint = "Discord has no allowed account yet", PAIR_STEP
            else:
                detail = "Discord not configured" + ("" if not allow else " — dispatch.discord.token is empty")
                hint = NOT_CONFIGURED_HINT + ("" if allow else f", then {PAIR_STEP}")
            rows = [Check(name="dispatch", status="skip", detail=detail, hint=hint)]
        return rows
