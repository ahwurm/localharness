"""Which agents have read saved pages or MCP server replies, and what they wrote since."""
from __future__ import annotations

import hashlib
import logging
import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from localharness.agent.gate_types import TOOL_SCRIPT_UNCONFIRMED
from localharness.config.paths import WORKSPACE_DIR_NAME
from localharness.tools.builtin.paths import folded, resolve_user_path

log = logging.getLogger(__name__)

DOWNLOADS = (WORKSPACE_DIR_NAME, "downloads")

TAINTED_ASK_CLASSES = frozenset({
    "shell-destructive", "interpreter-inline", "code-exec", TOOL_SCRIPT_UNCONFIRMED, "edit-outside",
})

DISPATCHING: ContextVar[Optional[str]] = ContextVar("dispatching_agent", default=None)
"""The agent whose tool call is running now; a loop started inside that call is a subagent of it."""


def downloads_dir(boundary: Path) -> Path:
    return Path(boundary).joinpath(*DOWNLOADS)


def under_downloads(path: str | Path, sub: tuple[str, ...] = ()) -> bool:
    """Does `path`, symlinks resolved, sit in a downloads folder, or in its `sub` folder? A path the model typed
    is read as the file tools read it (:func:`~localharness.tools.builtin.paths.resolve_user_path`)."""
    try:
        parts = resolve_user_path(str(path)).parts
    except (OSError, ValueError, RuntimeError):
        parts = Path(path).parts
    parts, want = tuple(map(folded, parts)), (*DOWNLOADS, *sub)
    return any(parts[i:i + len(want)] == want for i in range(len(parts) - len(want) + 1))


def content_key(data: str | bytes) -> str:
    raw = data.encode() if isinstance(data, str) else data
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:12]


@dataclass
class _State:
    sources: dict[str, None] = field(default_factory=dict)
    written: dict[str, str] = field(default_factory=dict)
    repliers: dict[str, None] = field(default_factory=dict)


class Taint:
    """Per agent: the saved pages and MCP server replies it has read and the files it wrote since; nothing once the person trusts them."""

    def __init__(self) -> None:
        self._agents: dict[str, _State] = {}
        self.trusted = False

    def trust(self) -> None:
        """The person's "always" on a saved-page ask: saved pages stop marking anyone for the rest of the session."""
        self.trusted = True
        self._agents.clear()

    def note_read(self, agent_id: str, tool_name: str, paths: Iterable[Path | str]) -> bool:
        hits = [Path(p).name for p in paths if under_downloads(p)]
        if not hits or self.trusted:
            return False
        self._agents.setdefault(agent_id, _State()).sources.update(dict.fromkeys(hits))
        log.debug("%s read saved pages through %s: %s", agent_id, tool_name, hits)
        return True

    def note_reply(self, agent_id: str, replier: str) -> bool:
        """Mark `agent_id` as having read `replier`'s reply, outside content, as reading a saved page does; nothing once trusted."""
        if self.trusted:
            return False
        state = self._agents.setdefault(agent_id, _State())
        state.sources[f"{replier}'s reply"] = None
        state.repliers[replier] = None
        log.debug("%s read %s's reply", agent_id, replier)
        return True

    def note_write(self, agent_id: str, paths: Iterable[Path | str]) -> None:
        state = self._agents.get(agent_id)
        if state is None:
            return
        for path in paths:
            try:
                if Path(path).is_file():
                    state.written[os.path.realpath(path)] = content_key(Path(path).read_bytes())
            except OSError:
                continue

    def source(self, agent_id: Optional[str]) -> Optional[str]:
        state = self._agents.get(agent_id or "")
        if state is None:
            return None
        first, *rest = state.sources
        return f"{first} and {len(rest)} more" if rest else first

    def replier(self, agent_id: str) -> Optional[str]:
        """The first server agent whose reply `agent_id` itself read, not one it inherited."""
        state = self._agents.get(agent_id)
        return next(iter(state.repliers), None) if state else None

    def written(self, agent_id: str, path: Path | str, any_case: bool = False) -> Optional[str]:
        state, real, spell = self._agents.get(agent_id), os.path.realpath(path), folded if any_case else str
        return next((digest for file, digest in state.written.items() if spell(file) == spell(real)), None) if state else None

    def inherit(self, parent: str, child: str) -> None:
        if (state := self._agents.get(parent)) is not None:
            self._agents[child] = _State(dict(state.sources), dict(state.written))

    def end(self, agent_id: str) -> None:
        self._agents.pop(agent_id, None)
