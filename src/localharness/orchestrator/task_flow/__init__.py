"""The task flow: a table-driven pipeline of fresh children run one unit per call."""
from __future__ import annotations
from contextlib import suppress

from typing import Any, Awaitable, Callable, Iterable

from localharness.orchestrator.task_flow.filer import Docs, Refused
from localharness.channels.base import one_line
from localharness.core.caps import Caps
from localharness.orchestrator.task_flow.panel import WEB_CRITIC_TOOLS, FlowCap, Panel, critic_names, typed_turns
from localharness.orchestrator.task_flow.limits import limited
from localharness.orchestrator.task_flow.record import Record, Row, clear_turn, open_task, scratch_clause, set_stage
from localharness.orchestrator.task_flow.runner import FOLLOW_UP, root_note, run_unit

__all__ = ["TaskFlow"]


class TaskFlow:
    """One task flow: the open record, the one panel, and the host's callables the runner reaches through."""

    def __init__(self, *, run_config_child: Callable[..., Awaitable[Any]], emit: Callable[[str, str, tuple, str], None],
                 exclude: Callable[[float], None], docs: Docs, config: Any, root_tools: Iterable[str], llm: Any = None,
                 token_counter: Any = None, messages: Callable[[], Iterable[dict]] = lambda: (), bus: Any = None,
                 record: Record | None = None, turn: Callable[[], int] = lambda: 0, web_tools: Iterable[str] = WEB_CRITIC_TOOLS) -> None:
        self.run_config_child, self.emit, self.exclude, self.docs, self.config = run_config_child, emit, exclude, docs, config
        self.root_tools, self.llm, self.token_counter, self.messages, self.bus = list(root_tools), llm, token_counter, messages, bus
        self.limits = limited(config.task_flow, known=critic_names())[0]
        self.cap = FlowCap(self.limits.flow_cap_minutes)
        self.reply_panel = Panel(run_config_child, self.limits, self.cap, docs, web_tools)
        self.record, self.excluded, self.turn = record, 0.0, turn
        if record is not None:
            docs.adopted.add(record.id)
        self.called, self.said, self.sentence, self.counted = set[str](), set[str](), "", dict[int, int]()
        self.armed: str | None = None
        self.unit: tuple[str, int] | None = None
        self.busy = self.model_opened = False
        self.reply_panel.emit = emit
        self.reply_panel.reply_opening = config.task_flow.reply_opening
        self.reply_panel.on_delivered = self.settle_close

    def open(self, objective: str, turn: int) -> Record:
        self.record = open_task(self.docs.new_task(), objective, turn)
        set_stage(self.record, "opened")
        with suppress(OSError, Refused):
            self.docs.make_scratch(self.record.id)
        return self.record

    def scratch_count(self, task: int) -> int:
        """The task's scratch file count, scanned once a turn."""
        if task not in self.counted:
            self.counted[task] = self.docs.scratch_files(task)
        return self.counted[task]

    def drop_scratch(self, task: int) -> int:
        """Removes a task's scratch and returns how many files it held."""
        n = self.scratch_count(task)
        self.docs.remove_scratch(task)
        self.counted.pop(task, None)
        return n

    def open_for_model(self) -> Record | None:
        """The model's open, once a turn and only on the person's message of this turn, which becomes the objective."""
        turns = typed_turns(self.messages())
        if self.model_opened or not turns or turns[-1][0] != self.turn() or not turns[-1][1].strip():
            return None
        self.model_opened = True
        old = self.record
        removed = scratch_clause(self.drop_scratch(old.id)) if old else ""
        record = self.open(turns[-1][1], turns[-1][0])
        if self.emit:
            with suppress(Exception):
                self.emit(f"t{record.id}", "opened by the model", ("/task clear (removes it)",),
                          " · ".join(filter(None, (f"{removed} removed" * bool(removed), one_line(turns[-1][1])[:Caps.LINE]))))
        return record

    def close(self, doc: str) -> str:
        """The model closes a task it finished before any plan: the result is filed as review.md and the task ends done."""
        record = self.record
        if record is None:
            return "no task is open"
        if record.stage == "done":
            return f"t{record.id} is already done; {FOLLOW_UP}"
        if record.stage not in ("new", "research", "plan"):
            return "a task past its plan ends through its steps"
        if ("decisions.md", None) not in record.filed:
            return "decisions.md must be filed first"
        record.closing = doc
        return f"t{record.id} closing \u00b7 the critics read your reply as the result; it ends done when they pass it"

    def settle_close(self, verdict: str | None) -> None:
        """After the reply the critics read: a closing task ends done on a pass and stays open otherwise."""
        record = self.record
        if record is None or record.closing is None:
            return
        doc, record.closing = record.closing, None
        if verdict != "pass":
            if self.emit:
                self.emit(f"t{record.id}", "not closed", ("task(stage=\"done\") again once the reply passes",), f"the reply was {verdict or 'unreviewed'}")
            return
        digest, _ = self.docs.write(record.id, "review.md", doc)
        record.filed[("review.md", None)] = Row(digest, "pass")
        set_stage(record, "task pass")

    async def run(self, boundary: str, carried: str | None = None, by: str = "model") -> str:
        return await run_unit(self, boundary, carried, by)

    def note(self) -> str:
        return root_note(self)

    def end_turn(self) -> None:
        if self.record is not None:
            clear_turn(self.record)
        self.cap.reset()
        self.excluded, self.reply_panel.jtbd_stood = 0.0, False
        self.called.clear()
        self.said.clear()
        self.counted.clear()
        self.sentence, self.armed, self.unit, self.busy, self.model_opened = "", None, None, False, False
