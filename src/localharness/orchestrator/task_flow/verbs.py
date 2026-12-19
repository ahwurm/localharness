"""The person's /task (the note, the session docs, clear, the removed verbs), the rows a turn prints, and the flow's turn end."""
from __future__ import annotations

import time
from typing import Any, NamedTuple

from localharness.channels.base import notice, sanitize_for_display
from localharness.orchestrator.task_flow.filer import NO_REVIEW, Refused, cut, scratch_clause

Levers = tuple[str, str]


class Line(NamedTuple):
    state: str
    commands: tuple[str, ...] = ()
    tail: str = ""


LINES: dict[str, Line] = {
    "running": Line("<unit> running", ("<cancel>",), "up to <bound> min"),
    "heard": Line("heard", ("<cancel>",)),
    "queued": Line("queued", ("<cancel>",), "after this turn · ! nudges"),
    "queued slash": Line("queued", ("<cancel>",), "after this turn · a command waits"),
    "queued phone": Line("queued", ("<cancel>",), "after this turn"),
    "no task": Line("no task open"),
}


def fill(text: str, fields: dict[str, Any]) -> str:
    for name, value in fields.items():
        text = text.replace(f"<{name}>", str(value))
    return text


def render(key: str, levers: Levers, **fields: Any) -> str:
    """The `LINES` row as the finished line a channel prints."""
    line, fields = LINES[key], {"cancel": levers[1], **fields}
    return notice(fields.get("task", ""), fill(line.state, fields), [fill(c, fields) for c in line.commands],
                  fill(line.tail, fields))


def progress(flow: Any, subject: str, state: str, commands: tuple[str, ...], tail: str, levers: Levers) -> str:
    """The emit sink's line: the lever filled in, and `typing waits` said on the turn's first row a cancel stops."""
    spoken = ["typing waits"] if "<cancel>" in commands and "typing" not in flow.said else []
    if spoken:
        flow.said.add("typing")
    return notice(subject, state, [fill(c, {"cancel": levers[1]}) for c in commands], " · ".join(p for p in (*spoken, tail) if p))


USAGE = "usage: /task · /task show [reply|job|review] · /task clear"
GONE_VERBS = ("new", "research", "plan", "run", "accept", "stop")
GONE = "/task {verb} is gone: tell the agent what you want · /task prints the note · /task clear closes it"
READS = ("", "show")
SHOW = {"reply": ("reply-review.md", NO_REVIEW), "job": ("jtbd.md", "no job yet"), "review": ("task-review.md", NO_REVIEW)}


def _page(head: str, body: str, findings: str, phone: bool) -> tuple[str, ...]:
    """The terminal prints the header, the doc, then the findings; the phone one notice with the findings first and the doc cut."""
    body, findings = sanitize_for_display(body), sanitize_for_display(findings)
    if phone:
        return ("\n".join(p for p in (head, findings, cut(body)[0]) if p),)
    return tuple(p for p in (head, body, findings) if p)


def _label(flow: Any) -> str:
    return f"t{flow.spine.n}" if flow.spine else "task"


def _bare(flow: Any, levers: Levers, phone: bool) -> tuple[str, ...]:
    if flow.spine is None:
        return (render("no task", levers),)
    return _page(*flow.spine.shown(flow.started, time.time()), "", phone)


def _show(flow: Any, arg: str, levers: Levers, phone: bool) -> tuple[str, ...]:
    if not arg:
        return _bare(flow, levers, phone)
    if arg not in SHOW:
        return (USAGE,)
    name, empty = SHOW[arg]
    text = flow.docs.read_session(name)
    return _page(name, text if text.strip() else empty, "", phone)


def _clear(flow: Any) -> tuple[str, ...]:
    """Closes the open task, removes its scratch and keeps its note, and says so."""
    ended = flow.end()
    if ended is None:
        return (notice("task", "nothing to remove", []),)
    n, path, count = ended
    clause = scratch_clause(count)
    return (notice("task", "cleared", [], " · ".join((f"t{n} ({clause})" if clause else f"t{n}", f"note kept at {path}")),
                   limit=None),)


def clear_line(flow: Any) -> str:
    """The line the first /clear with a given task open prints, else empty."""
    spine = flow.spine
    if spine is None or spine.path in flow.told:
        return ""
    flow.told.add(spine.path)
    return notice(f"t{spine.n}", "", ("still open, its note stays in every request", "/task clear closes it"), limit=None)


def turn_end(flow: Any) -> None:
    flow.end_turn()


def running_now(flow: Any, levers: Levers) -> str:
    """The row a /task typed mid-turn answers: the panel running, else the turn."""
    if flow is None:
        return render("no task", levers)
    return notice(_label(flow), flow.panel.status_text() or "turn running", [levers[1]])


def reads(args: str) -> bool:
    return (args.split(maxsplit=1) or [""])[0].lower() in READS


def task_read(text: str) -> str | None:
    """The arguments of a `/task` that only reads, in the slash table's form (`/task` alone or then a space), which a running turn does not hold back; else None."""
    line = text.strip()
    args = line[len("/task"):]
    return args if (line.lower() + " ").startswith("/task ") and reads(args) else None


def mid_turn(flow: Any, levers: Levers, route: str) -> str:
    """The `heard` or `queued` row for a message typed while a turn runs, empty with no open task."""
    return render(route, levers, task=_label(flow)) if flow.spine else ""


def task_command(flow: Any, args: str, *, levers: Levers, phone: bool = False) -> tuple[str, ...]:
    """The person's /task as finished lines; synchronous, and no turn follows."""
    verb, *rest = args.split(maxsplit=1) or [""]
    verb, arg = verb.lower(), "".join(rest).strip().lower()
    if verb in GONE_VERBS:
        return (GONE.format(verb=verb),)
    try:
        if verb in READS:
            return _show(flow, arg, levers, phone)
        if verb == "clear":
            return _clear(flow)
    except Refused as e:
        return (notice(_label(flow), str(e), []),)
    return (USAGE,)
