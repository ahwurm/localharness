"""The task harness: the open task's spine and the three calls, reaching the critic harness through `Panel.run`."""
from __future__ import annotations

import time
from contextlib import suppress
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

from localharness.channels.base import one_line
from localharness.core.caps import Caps
from localharness.orchestrator.task_flow.filer import Docs, Refused, Spine, line_piece
from localharness.orchestrator.task_flow.limits import panel_critics, panel_minutes, printed_bound
from localharness.orchestrator.task_flow.panel import UNREADABLE, Panel, PanelInputs, fence, reply_brief, typed_turns
from localharness.orchestrator.task_flow.runner import root_note, spine_block
from localharness.orchestrator.task_flow.verbs import LINES, fill

__all__ = ["Carry", "TaskFlow", "carry_of"]

NO_TASK = 'no task is open; task(stage="open", doc=…) opens one'
NOTHING_NEW = "nothing new since the last read"
REVIEW_OFF_READ = "the review is off; no reader read it"
CHECK_TAKES = "check takes doc: what works and the result that shows it"
CLEAN_READ = "the reader found nothing to note"
READER_GONE = "no reader finished; nothing was read"


def _too_long(doc: str) -> str | None:
    size = len(doc.encode())
    return f"a doc is at most {Caps.BLOCK} bytes; this one is {size}" if size > Caps.BLOCK else None


class Carry(NamedTuple):
    n: int
    path: Path
    written: str | None
    at: float | None
    started: float
    told: bool


class TaskFlow:
    """The open task and its spine, the three calls on it, and the host's callables they reach through."""

    def __init__(self, *, panel: Panel, emit: Callable[[str, str, tuple, str], None] | None, docs: Docs,
                 project: Path | None = None, would_write: Callable[[str, str], bool] = lambda path, text: False,
                 turn_evidence: Callable[[], tuple | None] = lambda: None,
                 messages: Callable[[], Iterable[dict]] = lambda: (), just_compacted: Callable[[], bool] = lambda: False,
                 carried: Carry | None = None) -> None:
        self.panel, self.emit, self.docs, self.project = panel, emit, docs, project
        panel.spine = lambda: spine_block(self)
        self.would_write, self.turn_evidence, self.messages = would_write, turn_evidence, messages
        self.just_compacted = just_compacted
        self.mark: frozenset[str] | None = None
        self.was_open = False  # a task was open when the note was last composed
        self.started, self.spine, self.pointed = time.time(), None, False
        self.said, self.told = set[str](), set[Path]()
        if carried is not None and (spine := Spine.carried(docs, project, carried.n, carried.path, carried.written, carried.at)):
            self.spine, self.started, self.pointed = spine, carried.started, spine.in_project
            self.told.update([spine.path] if carried.told else [])

    def drop_scratch(self, task: int) -> int:
        """Removes a task's scratch and returns how many files it held."""
        n = self.docs.scratch_files(task)
        self.docs.remove_scratch(task)
        return n

    def _tell(self, line: str, state: str = "", commands: tuple = (), tail: str = "") -> None:
        if self.emit and self.panel.reply_rows:
            with suppress(Exception):
                self.emit(line, state, commands, tail)

    async def open(self, doc: str | None) -> str:
        if doc is None:
            return spine_block(self) or NO_TASK
        if refusal := _too_long(doc):
            return refusal
        if self.spine is None:
            try:
                spine = Spine.make(self.docs, self.project, self.would_write, doc, time.time())
            except (Refused, OSError) as error:
                return one_line(str(error))
            self.spine, self.mark = spine, None
            with suppress(OSError, Refused):
                self.docs.make_scratch(spine.n)
            first = next((line for line in doc.splitlines() if line.strip()), "")
            self._tell(f"t{spine.n} · opened by the agent · {line_piece(first)} · /task")
            if spine.in_project and not self.pointed:
                self.pointed = True
                self._tell(f"t{spine.n} · note at {spine.path}" + " · git ignores it" * spine.ignored)
            said = f"t{spine.n} opened · {one_line(str(spine.path))}"
        else:
            try:
                refusal = self.spine.write(doc, self.would_write, time.time())
            except (Refused, OSError) as error:
                return one_line(str(error))
            if refusal is not None:
                return refusal
            said = f"t{self.spine.n} written · {one_line(str(self.spine.path))}"
        return f"{said}\n{await self._read('open', '')}"

    async def check(self, doc: str | None) -> str:
        if self.spine is None:
            return NO_TASK
        if not (doc and doc.strip()):
            return CHECK_TAKES
        return _too_long(doc) or await self._read("check", doc)

    async def _read(self, boundary: str, claim: str) -> str:
        if self.panel.level == 0:
            return REVIEW_OFF_READ
        evidence = self.turn_evidence()
        paths, handles = ((), ()) if evidence is None else (evidence[1], evidence[2])
        if evidence is not None and self.mark is not None and self.mark.issuperset(handles):
            return NOTHING_NEW
        turns = tuple(typed_turns(self.messages()))
        names, limits, row = panel_critics(boundary, self.panel.limits), self.panel.limits, LINES["running"]
        self._tell(f"t{self.spine.n}", fill(row.state, {"unit": f"{boundary} panel"}), row.commands,
                   fill(row.tail, {"bound": printed_bound(panel_minutes(names, limits))}))
        brief = reply_brief(turns[-1][1] if turns else "", paths, handles, subject="the note" if boundary == "open" else "the claim")
        result = await self.panel.run(boundary, PanelInputs(brief, draft=claim, turns=turns, handles=tuple(handles)))
        # the mark moves only after a read that ran: a raise or a stop never gets here, a cut reader is unreviewed
        if evidence is not None and result.verdict != "unreviewed":
            self.mark = frozenset(handles)
        if result.verdict == "unreviewed" and all(f.rule == UNREADABLE.format(f.critic) for f in result.findings):
            return READER_GONE
        return fence(result.findings) if result.findings else CLEAN_READ

    def end(self) -> tuple[int, Path, int] | None:
        """The open task's number, path and removed scratch count; the task is forgotten."""
        spine = self.spine
        if spine is None:
            return None
        self.spine, self.mark = None, None
        return spine.n, spine.path, self.drop_scratch(spine.n)

    def close(self) -> str:
        ended = self.end()
        if ended is None:
            return "no task is open"
        n, path, _ = ended
        self._tell(f"t{n} · closed by the agent · note kept at {path}")
        return f"t{n} closed; its note stays at {one_line(str(path))}"

    def note(self) -> str:
        return root_note(self)

    def end_turn(self) -> None:
        self.said.clear()


def carry_of(flow: TaskFlow) -> Carry | None:
    spine = flow.spine
    return None if spine is None else Carry(spine.n, spine.path, spine.written, spine.at, flow.started, spine.path in flow.told)
