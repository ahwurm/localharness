"""The task flow's renderer and the person's `/task`: a LINES row printed through notice(), the open task's status, show and clear."""
from __future__ import annotations

import re
from typing import Any

from localharness.channels.base import notice, one_line, sanitize_for_display
from localharness.core.caps import Caps
from localharness.orchestrator.task_flow.filer import NO_REVIEW, Refused, cut, last_section
from localharness.orchestrator.task_flow.limits import STAGES, printed_bound
from localharness.orchestrator.task_flow.record import (
    DOC_NAME, LINES, PLAN_KEY, Need, Record, Unit, fill, next_step, sections, counts_of,
    following, need, pointed, review_of, scratch_clause, unit_minutes)

Levers = tuple[str, str]


def _put(text: str, fields: dict[str, Any]) -> str:
    step = fields.get("step")
    if step is not None:
        n, m = step if isinstance(step, tuple) else (step, "")
        text = text.replace("N/M", f"{n}/{m}").replace("step N", f"step {n}")
    if fields.get("n") == 1:
        text = text.replace("<n> blockers", "<n> blocker").replace("<n> turns", "<n> turn")
    return fill(text, fields)


def _ranges(steps: tuple[int, ...]) -> str:
    runs: list[list[int]] = []
    for n in sorted(steps):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ("steps " if len(steps) > 1 else "step ") + ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in runs)


def render(key: str, levers: Levers, **fields: Any) -> str:
    """The `LINES` row as the finished line a channel prints, or empty for a row only the model reads."""
    line = LINES[key]
    if line.model and not line.commands:
        return ""
    fields = {"stop": levers[0], "cancel": levers[1], "kept": "", "removed": "", "also": "", **fields}
    counted = any(fields[k] for k in ("kept", "removed", "also"))
    state, commands = line.state, list(line.commands)
    if key == "pass" and fields.get("stage") == "plan":
        state += f", {_ranges(fields['reopened'])} reopened" if fields.get("reopened") else ""
        commands += ["plan <change> (revises)", *(["accept decisions (unreviewed)"] * bool(fields.get("decisions_unreviewed")))]
    return notice(fields.get("task", "task"), _put(state, fields), [_put(c, fields) for c in commands], _put(line.tail, fields),
                  limit=None if counted else Caps.LINE)


def bound(flow: Any, unit: Unit, sensed: tuple[str, ...] = ()) -> int:
    return printed_bound(unit_minutes(unit, flow.limits, sensed), flow.cap.remaining())


def cap_minutes(flow: Any) -> int:
    return printed_bound(flow.limits.flow_cap_minutes, flow.cap.unspent())


def progress(flow: Any, subject: str, state: str, commands: tuple[str, ...], tail: str, levers: Levers) -> str:
    """The emit sink's line: the levers filled in, and on the turn's first `<stop>` row `typing waits` and the cap said once."""
    spoken: list[str] = []
    if "<stop>" in commands:
        armed = any(c.startswith("cap ") for c in tail.split(" · "))
        if not armed and "typing" not in flow.said:
            spoken.append("typing waits")
        if not armed and "cap" not in flow.said:
            spoken.append(f"cap {cap_minutes(flow)} min")
        flow.said |= {"cap"} if armed else {"typing", "cap"}
    shown = {"stop": levers[0], "cancel": levers[1]}
    return notice(subject, state, [fill(c, shown) for c in commands], " · ".join(p for p in (*spoken, tail) if p))



DECISIONS = ("decisions.md", None)
STALE = " edited since filed"
USAGE = "usage: /task new [objective] · research · plan [change] · run · show [doc] · accept [doc] · stop · clear"
GONE_VERBS = ("new", "research", "plan", "run", "accept", "stop")
GONE = "/task {verb} is gone: tell the agent what you want · /task prints the note · /task clear closes it"

_STEP = re.compile(r"step-([1-9][0-9]*)")
_FOLDER_ARG = re.compile(r"t([1-9][0-9]{0,8})")
SESSION_DOCS = {"reply": ("reply-review.md", NO_REVIEW), "job": ("jtbd.md", "no job yet")}
FOREIGN = "not adopted · not made by this session"
CLOSED = "closed · not resumable"


def _also(flow: Any, record: Record) -> str:
    n = scratch_clause(flow.scratch_count(record.id))
    return f" and its {n}" if n else ""


def _label(record: Record | None) -> str:
    return f"t{record.id}" if record else "task"


def _refusal(flow: Any, record: Record | None, refused: Need) -> str:
    commands, tail = list(refused.commands), ""
    gloss = f"(closes t{record.id})" if record else ""
    clause = scratch_clause(flow.scratch_count(record.id)) if gloss and any(gloss in c for c in commands) else ""
    counted = bool(clause)
    if counted:
        commands = [c.replace(gloss, f"(closes t{record.id}; its {clause} go)") for c in commands]
    if refused.reason in ("plan blocked", "review blocked"):
        tail = _put("<n> blockers", {"n": counts_of(record, "plan").blockers})
    elif refused.reason == "research closed" and ("research.md", None) not in record.filed:
        commands[0] = "/task show plan"
    elif refused.reason.endswith(STALE):
        doc = refused.reason.removesuffix(STALE)
        stem = doc.removesuffix(".md")
        commands = [c.replace(doc, stem) for c in commands] if DOC_NAME.fullmatch(stem) else []
    return notice(_label(record), refused.reason, commands, tail, limit=None if counted else Caps.LINE)


def _key_of(stem: str) -> tuple[str, str | None]:
    return ("plan.md", stem) if _STEP.fullmatch(stem) else PLAN_KEY if stem == "review" else (f"{stem}.md", None)


def _blockers(flow: Any, boundary: str, step: int | None = None) -> int:
    counts = counts_of(flow.record, boundary, step)
    if counts and counts.blockers is not None:
        return counts.blockers
    review = flow.docs.read(flow.record.id, "research-review.md") if boundary == "research" else None
    return last_section(review or "").count("- [BLOCKER]")


def _head(flow: Any, stem: str) -> str:
    """The doc's verdict header: `plan.md · blocked, 2 blockers`."""
    filed, step = flow.record.filed, _STEP.fullmatch(stem)
    row = filed.get(_key_of(stem)) or filed[(f"{stem}.md", None)]
    boundary = "step" if step else {"decisions": "new", "research": "research"}.get(stem, "plan")
    verdict = row.verdict or "unreviewed"
    count = _put(", <n> blockers", {"n": _blockers(flow, boundary, step and int(step[1]))}) if verdict == "blocked" else ""
    return f"{stem}.md · {verdict}{count}"


def _page(head: str, body: str, findings: str, phone: bool) -> tuple[str, ...]:
    """The terminal prints the header, the doc, then the findings; the phone one notice with the findings first and the doc cut."""
    body, findings = sanitize_for_display(body), sanitize_for_display(findings)
    if phone:
        return ("\n".join(p for p in (head, findings, cut(body)[0]) if p),)
    return tuple(p for p in (head, body, findings) if p)


def _parse(flow: Any, arg: str) -> tuple[str, int | None] | None:
    """`(stem, folder)` for a doc name or `tN/<doc>`, the open task's own folder as None; None when the name is not a task doc."""
    folder, slash, stem = arg.rpartition("/")
    found = _FOLDER_ARG.fullmatch(folder)
    if (slash and not found) or not DOC_NAME.fullmatch(stem):
        return None
    n = int(found[1]) if found else None
    return stem, None if flow.record and n == flow.record.id else n


def _alone(flow: Any, n: int, stem: str, phone: bool) -> tuple[str, ...]:
    """A folder's doc printed with no row behind it, never trusted and never adopted."""
    head = f"t{n}/{stem}.md · {CLOSED if n in flow.docs.adopted else FOREIGN}"
    return _page(head, flow.docs.read(n, f"{stem}.md") or "", "", phone)


def _absent(flow: Any, stem: str, levers: Levers) -> str | None:
    """The line for a doc or step with no row to read or accept, else None."""
    record, step, task = flow.record, _STEP.fullmatch(stem), _label(flow.record)
    if step and ("plan.md", stem) not in record.filed:
        return render("step not in the plan", levers, task=task, step=int(step[1]))
    if (f"{stem}.md", None) in record.filed:
        return None
    return render("step not executed", levers, task=task, step=int(step[1])) if step else notice(task, f"{stem}.md not filed", ["/task show"])


def _header(flow: Any, stem: str) -> str:
    """The verdict header once the doc and its section row verify, else the mismatch line naming the one that does not."""
    record, name = flow.record, f"{stem}.md"
    keys = [(name, None), *([("plan.md", stem)] * bool(_STEP.fullmatch(stem)))]
    bad = next((k for k in keys if not flow.docs.verified(record, k)), None)
    return _refusal(flow, record, need("edited since filed", doc=bad[0])) if bad else _head(flow, stem)


def _show_open(flow: Any, stem: str, levers: Levers, phone: bool) -> tuple[str, ...]:
    record, docs, step = flow.record, flow.docs, _STEP.fullmatch(stem)
    name = f"{stem}.md"
    stopped = step and (name, None) not in record.filed and record.stopped_log and int(step[1]) == next_step(record)
    if stopped and (log := docs.read(record.id, name)) is not None:
        return _page(f"{name} · stopped · not executed", log, "", phone)
    if line := _absent(flow, stem, levers):
        return (line,)
    review = review_of(record, name)
    findings = last_section(docs.read(record.id, review) or "") if review else ""
    return _page(_header(flow, stem), docs.read(record.id, name) or "", findings, phone)


def _show(flow: Any, arg: str, levers: Levers, phone: bool) -> tuple[str, ...]:
    record, docs = flow.record, flow.docs
    if not arg:
        if record:
            if record.stage == "new" and DECISIONS not in record.filed:
                return (notice(_label(record), "interview in progress", ["/task plan (skips the questions)"]),)
            return _show_open(flow, pointed(record).removesuffix(".md"), levers, phone)
        n = docs.highest()
        names = docs.names(n) if n else []
        return _alone(flow, n, names[-1], phone) if names else (render("no task", levers),)
    target = _parse(flow, arg)
    refused = (render("not a task doc", levers, task=_label(record)),)
    if target is None:
        return refused
    stem, n = target
    if n is not None:
        return refused if stem in SESSION_DOCS or stem not in docs.names(n) else _alone(flow, n, stem, phone)
    if stem in SESSION_DOCS:
        name, empty = SESSION_DOCS[stem]
        text = docs.read_session(name)
        return _page(name, text if text.strip() else empty, "", phone)
    return _show_open(flow, stem, levers, phone) if record else (render("no task", levers),)


def _ahead(flow: Any, boundary: str) -> tuple[str, int]:
    """The command that follows a settled doc and the bound of the unit it starts."""
    out = following(flow.record, boundary, flow.limits)
    return ("/task show", 0) if isinstance(out, Need) else (f"/task {STAGES[out.boundary].stage or 'run'}", bound(flow, out))


def _status(flow: Any) -> tuple[str, dict[str, Any]]:
    """The `LINES` row that says where the open task stands and the fields it needs."""
    record = flow.record
    fields: dict[str, Any] = {"task": f"t{record.id}"}
    if record.stage == "done":
        n = scratch_clause(flow.scratch_count(record.id))
        return "done", {**fields, "kept": f"{n} stay until the next task, /task clear or the session ends; ask for a copy to keep them" if n else ""}
    steps, plan = sections(record), record.filed[PLAN_KEY] if PLAN_KEY in record.filed else None
    if record.stage == "run" and steps and plan.verdict != "unreviewed":
        n = int(_STEP.fullmatch(pointed(record).removesuffix(".md"))[1])
        ran, verdict = (f"step-{n}.md", None) in record.filed, record.filed[("plan.md", f"step-{n}")].verdict
        key = ("step stopped" if record.stopped_log else "step not executed") if not ran else {
            "blocked": "step blocked", "accepted": "step accepted", "pass": "step pass last"}.get(verdict, "step unreviewed")
        again = key in ("step stopped", "step unreviewed")
        minutes = bound(flow, Unit("step", "panel" if key == "step unreviewed" else "execute", n)) if again else _ahead(flow, "step")[1]
        return key, {**fields, "step": (n, len(steps)), "n": _blockers(flow, "step", n), "bound": minutes}
    doc = "plan" if record.stage == "run" else pointed(record).removesuffix(".md")
    boundary = "new" if doc == "decisions" else doc
    row = record.filed.get(_key_of(doc))
    fields |= {"stage": boundary, "verb": boundary, "doc": doc}
    if row is None:
        return "interview open", fields
    task = record.stage == "task"
    if row.verdict == "blocked":
        key = "review blocked" if task else "research blocked" if boundary == "research" else "blocked"
        return key, {**fields, "n": _blockers(flow, boundary)}
    if row.verdict == "unreviewed" or (task and next_step(record) is None):
        key = "review unreviewed" if task else "unreviewed" if boundary == "new" else f"{boundary} unreviewed"
        return key, {**fields, "next": STAGES[boundary].next, "bound": bound(flow, Unit("task" if task else boundary, "panel"))}
    command, minutes = _ahead(flow, boundary)
    decisions = record.filed.get(("decisions.md", None))
    return "pass", {**fields, "verdict": row.verdict, "next": command, "bound": minutes, "reopened": record.reopened,
                    "decisions_unreviewed": bool(decisions and decisions.verdict == "unreviewed")}


def status_row(flow: Any, levers: Levers) -> str:
    key, fields = _status(flow)
    return render(key, levers, **fields)


def _unadopted(flow: Any, levers: Levers) -> list[str]:
    """The highest folder this session did not make, and an old record, as one line each."""
    docs = flow.docs
    found = [n for n in docs.folders() if n not in docs.adopted]
    names = docs.names(found[-1]) if found else []
    lines = ([render("not adopted", levers, task=f"t{found[-1]}", doc=names[-1]) if names
              else notice(f"t{found[-1]}", "not adopted", [])] if found else [])
    return [*lines, *([notice("task", "old task.json", ["/task clear (removes it)"])] if docs.old_record() else [])]


def _none_open(flow: Any, levers: Levers) -> tuple[str, ...]:
    """One line: no task is open, and the highest folder on disk this session never adopted, with the way to read it."""
    docs = flow.docs
    found = [n for n in docs.folders() if n not in docs.adopted]
    if not found:
        return (render("no task", levers),)
    names = docs.names(found[-1])
    show = [f"/task show t{found[-1]}/{names[-1]}"] if names else []
    return (notice("task", f"none open · t{found[-1]} on disk, not carried over", [*show, "new <objective>"]),)


def _bare(flow: Any, levers: Levers) -> tuple[str, ...]:
    record = flow.record
    if record is None:
        return (*_none_open(flow, levers), *([notice("task", "old task.json", ["/task clear (removes it)"])] if flow.docs.old_record() else []))
    key, fields = _status(flow)
    command = _put(LINES[key].commands[0], fields) if LINES[key].commands else "/task show"
    head = " · ".join([f"t{record.id}", one_line(record.objective)[:Caps.LINE // 2], _put(LINES[key].state, fields),
                       *["paused"] * record.paused])
    row = render("paused", levers, task=f"t{record.id}", next=command, also=_also(flow, record)) if record.paused else render(key, levers, **fields)
    return (head, row, *_unadopted(flow, levers))


def _next(flow: Any) -> str:
    """The command the open task's status row leads with, without its gloss."""
    key, fields = _status(flow)
    command = _put(LINES[key].commands[0], fields) if LINES[key].commands else "/task show"
    return re.sub(r"\s*\([^)]*\)$", "", command)


def pause(flow: Any, levers: Levers) -> str:
    """Pauses an open task that is not done and returns its `paused` row, else empty."""
    record = flow.record
    if record is None or record.stage == "done":
        return ""
    record.paused = True
    return render("paused", levers, task=_label(record), next=_next(flow), also=_also(flow, record))


_EXECUTING = re.compile(r"step ([1-9][0-9]*)/([1-9][0-9]*) executing")


def cancel_row(flow: Any, levers: Levers) -> str:
    """The `step stopped` row for a cancel that came while an executor ran, else empty."""
    hit = flow.busy and flow.unit and _EXECUTING.fullmatch(flow.unit[0])
    return render("step stopped", levers, task=_label(flow.record), step=(int(hit[1]), int(hit[2])), bound=flow.unit[1]) if hit else ""


def turn_end(flow: Any, levers: Levers, *, cancelled: bool) -> tuple[str, ...]:
    """Reads what the turn left, clears it, and returns its one end line: stopped, halted or the status."""
    record, called, unit = flow.record, set(flow.called), flow.unit
    stopped = cancel_row(flow, levers) if cancelled else ""
    halted = record.halted if record else None
    flow.end_turn()
    if record is None:
        return ()
    task = _label(record)
    if stopped:
        return (stopped,)
    if halted and record.stage != "done":
        fields = {"next": _next(flow), "unit": unit[0] if unit else "this turn", "n": printed_bound(flow.limits.flow_cap_minutes)}
        return (render("halted" if halted == "stopped" else "halted cap", levers, task=task, **fields),)
    return (status_row(flow, levers),) if called else ()


def running_now(flow: Any, levers: Levers) -> str:
    """The `running` row a verb typed mid-turn answers: the unit holding the root, else the reply panel, else the turn."""
    if flow is None:
        return render("no task", levers)
    text = flow.reply_panel.status_text()
    if flow.busy and flow.unit:
        state, minutes = flow.unit
    elif text:
        shown = re.search(r"up to ([0-9]+) min", text)
        state, minutes = "reply panel running", int(shown[1]) if shown else bound(flow, Unit("reply", "panel"))
    else:
        state, minutes = "turn running", cap_minutes(flow)
    line, fields = LINES["running"], {"stop": levers[0], "cancel": levers[1], "bound": minutes}
    return notice(_label(flow.record), state, [_put(c, fields) for c in line.commands], _put(line.tail, fields))


def mid_turn(flow: Any, levers: Levers, route: str) -> str:
    """The `heard` or `queued` row for a message typed while a turn runs, empty with no open task."""
    record = flow.record
    return render(route, levers, task=_label(record)) if record and record.stage != "done" else ""


def _clear(flow: Any) -> tuple[str, ...]:
    """Deletes the open task's folder and an old `task.json`, and says what went."""
    record, docs, gone = flow.record, flow.docs, []
    if record:
        held = docs.remove(record.id)
        counts = (f"{len(held)} doc{'s' * (len(held) != 1)}", scratch_clause(flow.drop_scratch(record.id)))
        gone.append(f"t{record.id} ({', '.join(filter(None, counts))})")
        flow.record = None
    if docs.drop_old_record():
        gone.append("task.json")
    return (notice("task", "cleared", [], " · ".join(gone), limit=None) if gone else notice("task", "nothing to remove", []),)


def wake_line(docs: Any) -> str | None:
    """The line a start prints when a task folder on disk was not carried over, finished or not; None with no folder."""
    try:
        n = docs.highest()
        names = docs.names(n) if n else []
        if not n:
            return None
    except (Refused, OSError):  # an informational line: a folder it cannot read never stops a start
        return None
    show = [f"/task show t{n}/{names[-1]}"] if names else []
    return notice("task", f"t{n} on disk, not carried over", [*show, "new <objective>"])



def task_command(flow: Any, args: str, *, levers: Levers, phone: bool = False) -> tuple[str, ...]:
    """The person's /task as finished lines; synchronous, and no turn follows."""
    verb, *rest = args.split(maxsplit=1) or [""]
    verb, arg = verb.lower(), "".join(rest).strip()
    if verb in GONE_VERBS:
        return (GONE.format(verb=verb),)
    try:
        if verb == "show":
            return _show(flow, arg, levers, phone)
        if verb == "":
            return _bare(flow, levers)
        if verb == "clear":
            return _clear(flow)
    except Refused as e:
        return (notice(_label(flow.record), str(e), []),)
    return (USAGE,)
