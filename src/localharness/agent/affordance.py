"""The skill cue: a plugin the person names, else the turn scored against the skill descriptions and one skill named past a calibrated threshold."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import string
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from localharness.agent import calibration
from localharness.agent.calibration import normalise, scores
from localharness.core.types import is_harness_message

if TYPE_CHECKING:
    from localharness.agent.context import ContentStore
    from localharness.config.skills import Skill, SkillSet
    from localharness.plugins.api import QueryEmbedder
    from localharness.plugins.slot import MemorySlot

log = logging.getLogger(__name__)

CUE_LINE = "A skill may match this request: skill('{name}'){origin}. Call it if it applies; otherwise ignore this."
PLUGIN_LINE = ("The person's message names plugin {plugin}. If they are asking you to use it, call skill('plugin:{plugin}') for its "
               "commands, then skill(name) for the one that fits what they asked, and follow it before other work. Otherwise ignore this.")
PLUGIN_REMINDER = ("You listed plugin {plugin}'s commands and loaded none. Call skill(name) for the one that fits what the person "
                   "asked before going on, or tell them none fits.")


@dataclass(frozen=True)
class Cue:
    name: str
    origin: str
    line: str


def pick(scores: np.ndarray, threshold: float) -> int | None:
    if not len(scores):
        return None
    i = int(scores.argmax())
    return i if scores[i] > threshold else None


def _line(skill: Skill) -> str:
    origin = " (a project skill)" if skill.origin == "project" else f" (from plugin {skill.plugin})" if skill.plugin else ""
    return CUE_LINE.format(name=skill.name, origin=origin)


def _field(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _called_skill(call) -> str | None:
    fn = _field(call, "function")
    if fn is None or _field(fn, "name") != "skill":
        return None
    try:
        args = json.loads(_field(fn, "arguments"))
    except (TypeError, ValueError):
        return None
    name = args.get("name") if isinstance(args, dict) else None
    return name if isinstance(name, str) else None


def held_skills(messages) -> set[str]:
    """The names the model asked the skill tool for, whatever the call's outcome."""
    return {_called_skill(c) for m in messages if m.get("role") == "assistant"
            for c in m.get("tool_calls") or ()} - {None}


def cued_skills(messages, skills) -> set[str]:
    lines = {m.get("content") for m in messages
             if is_harness_message(m) and m["_lh"].get("subtype") == "affordance_cue"}
    return {s.name for s in skills if _line(s) in lines}


def pinned_skills(store: ContentStore | None, skills) -> set[str]:
    sources = {r.source for r in store.active_references} if store is not None else set()
    return {s.name for s in skills if f"skill {s.name}" in sources}


def _named_in(turn: str, names) -> set[str]:
    return set(names) & {t.strip(string.punctuation).casefold() for t in turn.split()}


def unloaded_plugins(asked, skills) -> list[str]:
    """The plugins whose command list was asked of the skill tool while none of their commands was."""
    names = {n.rpartition(":")[2] if n.count(":") == 2 else n for n in asked}
    return sorted({s.plugin for s in skills if s.plugin and f"plugin:{s.plugin}" in names} - {s.plugin for s in skills if s.name in names})


def plugin_words(skills) -> dict[str, str]:
    """Each word that names one plugin: its name, and the dash-ended start its name and every one of its skills share."""
    held: dict[str, list[str]] = {}
    for s in skills:
        if s.plugin:
            held.setdefault(s.plugin, []).append(s.name)
    shared = {p: os.path.commonprefix([p, *names]) for p, names in held.items()}
    pairs = [(w.casefold(), p) for p, start in shared.items() for w in {start[:start.rfind("-")] if "-" in start else "", p} if w]
    return {w: p for w, p in pairs if [word for word, _ in pairs].count(w) == 1}


class Affordances:
    """The cue's holder for one sitting: description vectors warmed once from a local snapshot, at most one cue a turn."""

    def __init__(self, skill_set: SkillSet, memory_slot: MemorySlot, store: ContentStore | None,
                 record_dir: Path | None = None) -> None:
        self._skill_set, self._slot, self._store, self._record_dir = skill_set, memory_slot, store, record_dir
        self._skills: tuple[Skill, ...] = ()
        self._ready: tuple[QueryEmbedder, np.ndarray, float] | None = None
        self.named: str | None = None
        self._reminded = False
        self._turns, self._idle = 0, threading.Event()
        self._idle.set()

    def turn_started(self) -> None:
        self._turns += 1
        self._idle.clear()
        self._reminded = False

    def turn_ended(self) -> None:
        self._turns -= 1
        if self._turns == 0:
            self._idle.set()

    def warm(self) -> threading.Thread:
        self._skills = self._skill_set.skills
        thread = threading.Thread(target=self._warm, args=(self._skills,), name="affordance-warm", daemon=True)
        thread.start()
        return thread

    def _warm(self, skills: tuple[Skill, ...]) -> None:
        try:
            why = self._publish(skills)
        except Exception as exc:
            why = f"{type(exc).__name__}: {exc}"
        if why:
            log.info("skill cue off: %s", why)

    def _publish(self, skills: tuple[Skill, ...]) -> str | None:
        embedder = self._slot.embedder()
        if embedder is None:
            return "the memory slot offers no embedder"
        folder = embedder.ensure_local()
        if folder is None:
            return "embedding model not on this machine yet"
        pins = calibration.shipped_pins(embedder.model_name, folder)
        prompts, record_dir = calibration.labelled()[1], calibration.usable_dir(self._record_dir)
        entry = calibration.read_entry(record_dir, embedder.model_name) if record_dir is not None else None
        state, detail = calibration.entry_state(entry, pins, prompts)
        if state in ("stale", "partial"):
            entry = calibration.measure(embedder, pins, entry if state == "partial" else None, self._idle, record_dir)
            state, detail = calibration.entry_state(entry, pins, prompts)
        if state != "ready":
            return detail
        matrix = normalise(embedder.embed_docs([s.description for s in skills]))
        if matrix.ndim != 2 or len(matrix) != len(skills):
            return f"{matrix.shape} vectors for {len(skills)} descriptions"
        self._ready = (embedder, matrix, detail)
        return None

    async def cue(self, turn: str, messages) -> Cue | None:
        try:
            return await self._cue(turn, messages)
        except Exception as exc:
            log.warning("skill cue off for this sitting: %s: %s", type(exc).__name__, exc)
            self._ready = None
            return None

    def reminder(self, messages) -> str | None:
        """Once a turn: the line for a plugin whose commands the model listed and then left for other work, loading none."""
        calls = [_called_skill(c) for m in messages if m.get("role") == "assistant" for c in m.get("tool_calls") or ()]
        left = unloaded_plugins([n for n in calls if n], self._skills)
        if self._reminded or None not in calls or not left:
            return None
        self._reminded = True
        return PLUGIN_REMINDER.format(plugin=left[0])

    async def _cue(self, turn: str, messages) -> Cue | None:
        return await self._described(turn, messages) or self._plugin(turn, messages)

    def _plugin(self, turn: str, messages) -> Cue | None:
        """The line for a plugin the turn names, once: not while that line, its command list or one of its commands is in the conversation."""
        words = plugin_words(self._skills)
        if not (hit := sorted(_named_in(turn, words))):
            return None
        cue = Cue(f"plugin:{words[hit[0]]}", "plugin", PLUGIN_LINE.format(plugin=words[hit[0]]))
        asked = held_skills(messages) | {self.named}
        mine = {s.name for s in self._skills if s.plugin == words[hit[0]]} | {cue.name}
        said = any(is_harness_message(m) and m.get("content") == cue.line for m in messages)
        return None if said or asked & mine else cue

    async def _described(self, turn: str, messages) -> Cue | None:
        ready, skills = self._ready, self._skills
        if ready is None or not turn.strip():
            return None
        embedder, matrix, threshold = ready
        vec = await asyncio.to_thread(embedder.try_embed_query, turn)
        if vec is None:
            return None
        named = _named_in(turn, [s.name for s in skills]) | ({self.named} if self.named else set())
        keep = [i for i, s in enumerate(skills) if s.name not in named]
        i = pick(scores(matrix, vec)[keep], threshold)
        if i is None:
            return None
        skill = skills[keep[i]]
        in_view = held_skills(messages) | cued_skills(messages, skills) | pinned_skills(self._store, skills)
        return None if skill.name in in_view else Cue(skill.name, skill.origin, _line(skill))
