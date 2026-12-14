"""The dispatch plugin's settings — `dispatch.discord.*` (its ConfigModel). Pydantic + stdlib only.

The settings are the only source: the pre-settings environment variables had one release of
grace and were deleted in 0.17.1 (DISP-02; tests/unit/test_dispatch_env_fallback_expiry.py fails
if any of them comes back). Claude Code's Discord token file is never read: it belongs to another
program, and a token is this machine's to give this harness, not to borrow.
"""
from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, SecretStr, ValidationInfo, field_validator

from localharness.plugins.api import GLOBAL_ONLY

DEFAULT_ACK = "✅"


def _ids(value: Any) -> list[str]:
    """Ids as digit strings: "1, 2,,3" (a `--set` / `components set` raw string), a YAML int
    snowflake, or a list of either. A non-digit id is refused."""
    if value is None:
        return []
    if isinstance(value, bool):
        raise ValueError(f"{value!r} is not a Discord id")
    if isinstance(value, int):
        value = [value]
    elif isinstance(value, str):
        value = value.split(",")
    elif not isinstance(value, (list, tuple)):
        raise ValueError(f"{value!r} is not a list of Discord ids")
    out = [str(v).strip() for v in value if str(v).strip()]
    bad = [v for v in out if not v.isdigit()]
    if bad:
        raise ValueError(f"not a Discord id (digits only): {', '.join(map(repr, bad))}")
    return out


def _one_id(value: Any) -> str:
    ids = _ids(value)
    if len(ids) > 1:
        raise ValueError("dispatch.discord.owner is one Discord id")
    return ids[0] if ids else ""


IdList = Annotated[list[str], BeforeValidator(_ids)]


class DiscordSettings(BaseModel):
    """The Discord adapter. token/allow/channels/owner are global-only: a project cannot change who may
    drive the agent, which bot it is or whom it messages first;
    ack (the received-message emoji, "" = none) may be layered."""
    model_config = ConfigDict(extra="forbid")

    token: SecretStr = Field(SecretStr(""), json_schema_extra=GLOBAL_ONLY,
                             description="Bot token. Never printed.")
    allow: IdList = Field(default_factory=list, json_schema_extra=GLOBAL_ONLY,
                          description="User ids allowed to drive the agent (required to start).")
    owner: Annotated[str, BeforeValidator(_one_id)] = Field(
        "", json_schema_extra=GLOBAL_ONLY,
        description="The one allowed account the bot may message first; unset = the single allow entry.")
    channels: IdList = Field(default_factory=list, json_schema_extra=GLOBAL_ONLY,
                             description="Channel ids to listen in; empty = any channel the bot sees.")
    ack: str = Field(DEFAULT_ACK, description='Reaction on a received message; "" disables it.')

    @field_validator("owner")
    @classmethod
    def _owner_is_allowed(cls, v: str, info: ValidationInfo) -> str:
        if v and v not in info.data.get("allow", []):
            raise ValueError("owner must be one of dispatch.discord.allow (to take the owner off the list, "
                             "first set dispatch.discord.owner to an account that stays on it, "
                             "or clear it when none stays)")
        return v

    def resolved_owner(self) -> str:
        return self.owner or (self.allow[0] if len(self.allow) == 1 else "")


class DispatchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    discord: DiscordSettings = Field(default_factory=DiscordSettings)
