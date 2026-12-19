"""TaskTool: the model's three calls on the task it keeps."""
from __future__ import annotations

from typing import Any

from localharness.core.caps import Caps
from localharness.core.run_folder import SCRATCH_SENTENCE
from localharness.orchestrator.task_flow import TaskFlow
from localharness.orchestrator.task_flow.limits import panel_critics, panel_minutes
from localharness.orchestrator.task_flow.runner import NO_SCRATCH
from localharness.tools.base import Tool, ToolResult, ToolSchema

PURPOSE = ("For a job of more than a few steps, open a task. Its spine is the note you and your helpers work from when "
           "your context is cleared. Spines of earlier tasks stay in .localharness/tasks/.")
CALLS = (
    'task(stage="open", doc=…): Before a long job. The spine\'s first cut: the job in one line, what was asked and what '
    "will show each ask, what you cannot check here, what the person can try first. A reader looks for how it fails. "
    "Advice only.",
    'task(stage="open"): Reads the open task\'s spine back.',
    'task(stage="check", doc=…): When a piece works. What works and the result that shows it. A reader checks it against '
    "the spine and the turn's real results.",
    'task(stage="close"): The job is over, or has changed. The file stays.',
)
STAGE_NAMES = ("open", "check", "close")
PANEL_RETURN_S = 60


def description(flow: TaskFlow) -> str:
    scratch = f"Scratch is the folder your note names. {SCRATCH_SENTENCE}" if flow.docs.scratch_root else NO_SCRATCH
    return "\n".join((PURPOSE, *CALLS, f"A doc is at most {Caps.BLOCK} bytes.", scratch))


class TaskTool(Tool):
    def __init__(self, flow: TaskFlow) -> None:
        self._flow = flow
        limits = flow.panel.limits
        self.timeout_s = max(panel_minutes(panel_critics(b, limits), limits) for b in ("open", "check")) * 60 + PANEL_RETURN_S

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="task", group="task",
            gate_family="allow", ingest="none", host="dangerous", result_origin="untrusted",
            description=description(self._flow),
            parameters={
                "type": "object",
                "properties": {
                    "stage": {"type": "string", "enum": list(STAGE_NAMES)},
                    "doc": {"type": "string", "description": f"open: the spine, at most {Caps.BLOCK} bytes; "
                                                             "check: what works and the result that shows it"},
                },
                "required": ["stage"],
            },
            destructive=False,
            estimated_tokens=500,
        )

    async def _execute(self, stage: Any = None, doc: Any = None, **extra: Any) -> ToolResult:
        if extra:
            return self.err(f"{', '.join(sorted(extra))} not valid for task; the arguments are stage, doc", error_type="validation_error")
        if stage not in STAGE_NAMES:
            return self.err(f"stage must be one of {', '.join(STAGE_NAMES)}", error_type="validation_error")
        if doc is not None and not isinstance(doc, str):
            return self.err("doc must be text", error_type="validation_error")
        if stage == "close":
            return self.err("close takes no doc", error_type="validation_error") if doc and doc.strip() else ToolResult(output=self._flow.close())
        if stage == "open":
            return ToolResult(output=await self._flow.open(doc if doc and doc.strip() else None))
        return ToolResult(output=await self._flow.check(doc))
