"""The spine of a task: where it is kept, how it is made, rewritten and read, and the gate's question that decides it."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from localharness.agent import gate as gate_module
from localharness.agent.context import ContextManager
from localharness.agent.gate import PermissionGate, call_identity
from localharness.agent.gate_types import ToolMeta
from localharness.agent.loop import AgentLoop, Session
from localharness.agent.permissions import PermissionEvaluator, PermissionResult
from localharness.config.grants import GrantStore
from localharness.config.models import AgentConfig
from localharness.core.bus import EventBus
from localharness.core.caps import Caps
from localharness.core.run_folder import gitignore
from localharness.orchestrator.task_flow import filer
from localharness.orchestrator.task_flow.filer import NOT_REWRITTEN, Docs, Refused, Spine, line_piece
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.registry import ToolRegistry

JOB = "Job: export the orders as CSV\nAsks: one file per month"
WRITE_META = ToolMeta(destructive=True, group="fs.write")
HARD = "an ordinary line the person planted\n"


@pytest.fixture
def ws(tmp_path, monkeypatch):
    home = (tmp_path / "home").resolve()
    (home / ".localharness").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_DIR", str(home / ".localharness"))
    project = (home / "proj").resolve()
    (project / ".localharness").mkdir(parents=True)
    return project


def gate_of(project, tmp_path, **kw) -> PermissionGate:
    kw = {"boundary": project, "mode": "guarded", "has_review_surface": True, **kw}
    return PermissionGate(workspace=project, grants=GrantStore(tmp_path / "grants.yaml"), **kw)


async def loop_of(gate) -> AgentLoop:
    full = ToolRegistry()
    await register_builtin_tools(full)
    return AgentLoop(
        config=AgentConfig.model_validate({"name": "root", "role": "Test agent."}), llm=SimpleNamespace(), bus=EventBus(),
        context_manager=ContextManager(), tool_registry=ToolRegistry.from_allowed(["write"], base_registry=full),
        permission_evaluator=PermissionEvaluator(), gate=gate)


async def test_spine_tracer_the_loop_asks_the_gate_and_the_walk_makes_and_reads_back_the_project_spine(ws, tmp_path):
    folder = ws / ".localharness"
    loop = await loop_of(gate_of(ws, tmp_path))
    spine = Spine.make(Docs(folder, True, "root", None), folder, loop.would_write, JOB, 1000.0)
    assert spine.path == folder / "tasks" / "t1.md"
    assert (folder / "tasks" / ".gitignore").read_text() == "*\n"
    assert spine.ignored is True
    assert spine.read() == (JOB, len(JOB.encode()))
    header, text = spine.shown(900.0, 1000.0)
    assert header.startswith("task t1 · ") and "written 0 min ago" in header and text == JOB


def yes(path):
    return True


def no(path):
    return False


def would(gate):
    return lambda path: gate.would_allow(path, WRITE_META, agent_id="root")


def project_docs(ws) -> Docs:
    return Docs(ws / ".localharness", True, "root", None)


def apart(tmp_path) -> Docs:
    """Docs whose harness folder is away from the project, so a fallback to it shows."""
    (tmp_path / "state").mkdir(exist_ok=True)
    return Docs(tmp_path / "state", False, "root", None)


def harness_tasks(tmp_path) -> Path:
    return tmp_path / "state" / "agents" / "root" / "tasks"


def link(at: Path, target: Path) -> None:
    """A symlink, or on Windows without the privilege a junction, which the walk must refuse too."""
    try:
        at.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(str(target), str(at))


file_links = pytest.mark.skipif(os.name == "nt", reason="a file symlink needs a privilege Windows withholds")


def listing(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


@pytest.mark.parametrize("start", ["none", "person_made", "deleted_after"])
def test_spine_tasks_gets_a_gitignore_of_star_only_when_this_make_created_it(ws, start):
    folder = ws / ".localharness"
    ignore = folder / "tasks" / ".gitignore"
    if start == "person_made":
        (folder / "tasks").mkdir()
    first = Spine.make(project_docs(ws), folder, yes, JOB, 1.0)
    if start == "person_made":
        assert not first.ignored and not ignore.exists()
        return
    assert first.ignored and ignore.read_text() == "*\n"
    if start == "none":
        ignore.write_text("*\n!keep\n")
    else:
        ignore.unlink()
    second = Spine.make(project_docs(ws), folder, yes, JOB, 2.0)
    assert not second.ignored and second.path.name == "t2.md"
    assert (ignore.read_text() == "*\n!keep\n") if start == "none" else not ignore.exists()


def test_spine_a_gitignore_that_cannot_be_written_removes_the_tasks_folder_it_made_and_the_error_surfaces(ws, tmp_path, monkeypatch):
    def refuse(handle):
        raise OSError("read-only file system")

    monkeypatch.setattr(filer, "gitignore", refuse)
    with pytest.raises(OSError, match="read-only"):
        Spine.make(apart(tmp_path), ws / ".localharness", yes, JOB, 1.0)
    assert not (ws / ".localharness" / "tasks").exists() and not (tmp_path / "state" / "agents").exists()


@pytest.mark.parametrize("where", ["project", "harness"])
def test_spine_a_first_write_that_fails_leaves_no_empty_spine_and_the_error_surfaces(ws, tmp_path, monkeypatch, where):
    folder = ws / ".localharness"
    docs, project, ask = (project_docs(ws), folder, yes) if where == "project" else (apart(tmp_path), folder, no)
    tasks = folder / "tasks" if where == "project" else harness_tasks(tmp_path)
    real, calls = filer._write_in, []

    def once(fd, name, text):
        if not calls:
            calls.append(name)
            raise OSError("disk full")
        real(fd, name, text)

    monkeypatch.setattr(filer, "_write_in", once)
    with pytest.raises(OSError, match="disk full"):
        Spine.make(docs, project, ask, JOB, 1.0)
    assert listing(tasks) == ([".gitignore"] if where == "project" else [])
    assert Spine.make(docs, project, ask, JOB, 1.0).path == tasks / "t1.md"


GATE_NOS = {
    "read_only": {"mode": "read-only"},
    "private_run": {"run": SimpleNamespace(path=Path("run"), private=True)},
    "no_boundary": {"boundary": None},
    "deny_pattern": {"deny": lambda name, params: PermissionResult(denied=name == "write", reason="denied by a pattern")},
    "no_review_surface": {"has_review_surface": False},
}


@pytest.mark.parametrize("case", GATE_NOS)
def test_spine_is_kept_in_the_harness_folder_where_the_gate_would_ask_or_deny(ws, tmp_path, case):
    gate = gate_of(ws, tmp_path, **GATE_NOS[case])
    spine = Spine.make(apart(tmp_path), ws / ".localharness", would(gate), JOB, 1.0)
    assert spine.path == harness_tasks(tmp_path) / "t1.md" and spine.read()[0] == JOB
    assert not (ws / ".localharness" / "tasks").exists()


def test_spine_lands_in_the_project_in_unattended_mode_with_no_review_surface(ws, tmp_path):
    gate = gate_of(ws, tmp_path, mode="unattended", has_review_surface=False)
    assert Spine.make(apart(tmp_path), ws / ".localharness", would(gate), JOB, 1.0).path == ws / ".localharness" / "tasks" / "t1.md"


def test_spine_rewrite_is_refused_in_one_sentence_when_the_gate_turns_to_no_and_the_note_is_unchanged(ws, tmp_path):
    gate = gate_of(ws, tmp_path)
    spine = Spine.make(project_docs(ws), ws / ".localharness", would(gate), JOB, 1.0)
    gate.mode = "read-only"
    assert spine.write("Job: something else", would(gate), 2.0) == NOT_REWRITTEN.format(path=spine.path)
    assert spine.path.read_text() == JOB and spine.written == JOB and spine.at == 1.0


def test_spine_made_in_the_harness_folder_stays_there_when_the_gate_turns_to_yes(ws, tmp_path):
    gate = gate_of(ws, tmp_path, mode="read-only")
    spine = Spine.make(apart(tmp_path), ws / ".localharness", would(gate), JOB, 1.0)
    gate.mode, asked = "guarded", []
    assert spine.write("Job: the revised export", lambda path: asked.append(path), 2.0) is None
    assert asked == [] and spine.path.read_text() == "Job: the revised export"
    assert spine.path.parent == harness_tasks(tmp_path) and not (ws / ".localharness" / "tasks").exists()


def test_spine_a_tN_md_already_in_the_folder_is_never_read_and_the_new_spine_takes_the_next_number(ws):
    folder = ws / ".localharness"
    (folder / "tasks").mkdir()
    for n in (1, 2):
        (folder / "tasks" / f"t{n}.md").write_text(f"planted {n}\n")
    spine = Spine.make(project_docs(ws), folder, yes, JOB, 1.0)
    assert spine.path.name == "t3.md"
    assert [(folder / "tasks" / f"t{n}.md").read_text() for n in (1, 2)] == ["planted 1\n", "planted 2\n"]


def test_spine_a_claim_that_races_moves_to_the_next_number(ws, monkeypatch):
    folder = ws / ".localharness"
    (folder / "tasks").mkdir()
    (folder / "tasks" / "t1.md").write_text("planted\n")
    monkeypatch.setattr(filer, "_highest_spine", lambda fd: 0)
    asked = []
    spine = Spine.make(project_docs(ws), folder, lambda path: asked.append(Path(path).name) or True, JOB, 1.0)
    assert spine.path.name == "t2.md" and asked == ["t1.md", "t2.md"] and (folder / "tasks" / "t1.md").read_text() == "planted\n"


@pytest.mark.parametrize("component", [".localharness", "tasks"])
def test_spine_a_link_at_the_projects_folder_or_at_tasks_is_the_walks_refusal_and_nothing_is_made_anywhere(ws, tmp_path, component):
    folder, outside = ws / ".localharness", tmp_path / "outside"
    outside.mkdir()
    if component == "tasks":
        link(folder / "tasks", outside)
    else:
        folder.rmdir()
        link(folder, outside)
    with pytest.raises(Refused):
        Spine.make(apart(tmp_path), folder, yes, JOB, 1.0)
    assert listing(outside) == [] and not (tmp_path / "state" / "agents").exists()


def test_spine_a_no_from_the_gate_keeps_the_spine_in_the_harness_folder_and_leaves_a_link_at_tasks_in_the_project_untouched(ws, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link(ws / ".localharness" / "tasks", outside)
    spine = Spine.make(apart(tmp_path), ws / ".localharness", no, JOB, 1.0)
    assert spine.path == harness_tasks(tmp_path) / "t1.md" and listing(outside) == []


@pytest.mark.parametrize("gate_says", [None, no])
def test_spine_a_link_in_the_harness_folder_is_the_walks_refusal_too(ws, tmp_path, gate_says):
    docs, outside = apart(tmp_path), tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "state" / "agents" / "root").mkdir(parents=True)
    link(harness_tasks(tmp_path), outside)
    with pytest.raises(Refused):
        Spine.make(docs, None if gate_says is None else ws / ".localharness", gate_says, JOB, 1.0)
    assert listing(outside) == []


@file_links
@pytest.mark.parametrize("stale", [False, True])
def test_spine_a_link_at_the_name_is_never_read_and_the_new_spine_takes_the_next_number(ws, tmp_path, monkeypatch, stale):
    folder, target = ws / ".localharness", tmp_path / "planted.txt"
    target.write_text(HARD)
    (folder / "tasks").mkdir()
    (folder / "tasks" / "t1.md").symlink_to(target)
    if stale:
        monkeypatch.setattr(filer, "_highest_spine", lambda fd: 0)
    spine = Spine.make(project_docs(ws), folder, yes, JOB, 1.0)
    assert spine.path.name == "t2.md" and (folder / "tasks" / "t1.md").is_symlink() and target.read_text() == HARD


@pytest.mark.parametrize("component", [".localharness", "tasks"])
def test_spine_a_link_that_appears_after_the_make_is_not_read_or_written_through(ws, tmp_path, component):
    folder, moved = ws / ".localharness", tmp_path / "moved"
    spine = Spine.make(project_docs(ws), folder, yes, JOB, 1.0)
    (folder if component == ".localharness" else folder / "tasks").rename(moved)
    link(folder if component == ".localharness" else folder / "tasks", moved)
    behind = moved / "t1.md" if component == "tasks" else moved / "tasks" / "t1.md"
    assert spine.read() is None
    assert spine.shown(0.0, 61.0) == (f"task t1 · {spine.path} · written 1 min ago · not readable", "")
    with pytest.raises(Refused):
        spine.write("Job: overwritten", yes, 2.0)
    assert behind.read_text() == JOB


@file_links
def test_spine_a_rewrite_replaces_a_link_at_the_name_and_never_writes_through_it(ws, tmp_path):
    folder, target = ws / ".localharness", tmp_path / "planted.txt"
    target.write_text(HARD)
    spine = Spine.make(project_docs(ws), folder, yes, JOB, 1.0)
    spine.path.unlink()
    spine.path.symlink_to(target)
    assert spine.read() is None
    assert spine.write("Job: the revised export", yes, 2.0) is None
    assert not spine.path.is_symlink() and spine.path.read_text() == "Job: the revised export" and target.read_text() == HARD


def test_spine_a_read_takes_at_most_the_cap_whatever_the_size_and_names_the_size_from_fstat(ws, monkeypatch):
    spine = Spine.make(project_docs(ws), ws / ".localharness", yes, JOB, 1.0)
    asked, returned, real = [], [], os.read

    def spy(fd, n):
        asked.append(n)
        returned.append(len(got := real(fd, n)))
        return got

    monkeypatch.setattr(os, "read", spy)
    spine.path.write_bytes(b"a" * 1_000_000)
    header, text = spine.shown(0.0, 60.0)
    assert max(asked) <= Caps.BLOCK and sum(returned) <= Caps.BLOCK and len(text) == Caps.BLOCK
    assert header.endswith("first 4,000 of 1,000,000 bytes")
    asked.clear(), returned.clear()
    spine.path.write_bytes(b"b" * 100)
    assert spine.read() == ("b" * 100, 100) and sum(returned) == 100 and max(asked) <= Caps.BLOCK


@pytest.mark.parametrize("case", ["normal", "second_hard_link", "read_raises"])
def test_spine_a_read_closes_its_descriptor_on_every_path(ws, tmp_path, monkeypatch, case):
    spine = Spine.make(project_docs(ws), ws / ".localharness", yes, JOB, 1.0)
    if case == "second_hard_link":
        os.link(spine.path, tmp_path / "other")
    if case == "read_raises":
        monkeypatch.setattr(os, "read", lambda fd, n: (_ for _ in ()).throw(OSError("input/output error")))
    opened, closed, real_open, real_close = [], [], filer._open_regular_in, os.close
    monkeypatch.setattr(filer, "_open_regular_in", lambda fd, name: opened.append(real_open(fd, name)) or opened[-1])
    monkeypatch.setattr(os, "close", lambda fd: (opened and closed.append(fd), real_close(fd))[1])
    got = spine.read()
    assert len(opened) == 1 and closed.count(opened[0]) == 1
    assert got == ((JOB, len(JOB.encode())) if case == "normal" else None)


def test_spine_with_a_second_hard_link_is_not_readable(ws, tmp_path):
    spine = Spine.make(project_docs(ws), ws / ".localharness", yes, JOB, 1.0)
    assert spine.read() is not None
    os.link(spine.path, tmp_path / "elsewhere")
    assert spine.read() is None


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")
def test_spine_a_fifo_at_the_name_is_not_readable_without_blocking(ws):
    spine = Spine.make(project_docs(ws), ws / ".localharness", yes, JOB, 1.0)
    spine.path.unlink()
    os.mkfifo(spine.path)
    assert spine.read() is None


def test_spine_header_says_age_edits_the_cut_and_unreadable(ws):
    spine = Spine.make(project_docs(ws), ws / ".localharness", yes, JOB, 1000.0)
    assert spine.shown(0.0, 1000.0 + 41 * 60)[0] == f"task t1 · {spine.path} · written 41 min ago"
    assert "written" not in spine.shown(0.0, 500.0)[0]
    assert "written" not in spine.shown(3000.0, 1000.0 + 41 * 60)[0]
    spine.path.write_text("by hand")
    assert spine.shown(0.0, 1000.0)[0].endswith("written 0 min ago · edited since the tool wrote it")
    spine.path.write_text("a" + "é" * 2000 + "a" * 499)
    header, text = spine.shown(0.0, 1000.0)
    assert header.endswith("first 4,000 of 4,500 bytes") and text == "a" + "é" * 1999 and "\ufffd" not in text
    spine.path.unlink()
    assert spine.shown(0.0, 1000.0) == (f"task t1 · {spine.path} · written 0 min ago · not readable", "")


def test_spine_line_piece_sanitises_replaces_the_separator_and_line_breaks_and_cuts_at_60():
    assert not line_piece("\u25c6 closed · by hand").startswith("\u25c6")
    piece = line_piece("one · two\nthree \x1b[31m· · four " + "x" * 80)
    assert " · " not in piece and "\n" not in piece and "\x1b" not in piece and len(piece) == 60
    assert line_piece("Job: export the orders") == "Job: export the orders"


@pytest.mark.parametrize("has_nofollow", [True, False])
def test_spine_on_the_path_walk_claims_writes_and_ignores_by_path_on_a_python_with_no_o_nofollow(ws, monkeypatch, has_nofollow):
    monkeypatch.setattr(filer, "_walk", filer._walk_paths)
    if not has_nofollow:
        monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    written, real = [], os.write
    monkeypatch.setattr(os, "write", lambda fd, data: written.append(bytes(data)) or real(fd, data))
    folder = ws / ".localharness"
    spine = Spine.make(project_docs(ws), folder, yes, JOB, 1.0)
    assert spine.path == folder / "tasks" / "t1.md" and spine.read() == (JOB, len(JOB.encode()))
    assert (folder / "tasks" / ".gitignore").read_bytes() == b"*\n" and b"*\n" in written and b"*\r\n" not in written
    assert spine.ignored and gitignore(folder / "tasks") is False and gitignore(folder) is True


def would_allow(gate, path, **kw):
    return gate.would_allow(str(path), WRITE_META, agent_id="root", **kw)


def test_would_allow_answers_yes_only_on_allow(ws, tmp_path):
    inside = ws / ".localharness" / "tasks" / "t1.md"
    assert would_allow(gate_of(ws, tmp_path), inside) is True
    for name, kw in GATE_NOS.items():
        assert would_allow(gate_of(ws, tmp_path, **kw), inside, **({"deny": kw["deny"]} if name == "deny_pattern" else {})) is False, name
    assert would_allow(gate_of(ws, tmp_path, mode="unattended", has_review_surface=False), inside) is True
    assert would_allow(gate_of(ws, tmp_path, mode="unattended", has_review_surface=False), ws / ".localharness" / "config.yaml") is False


def test_would_allow_is_a_no_when_the_verdict_raises(ws, tmp_path, monkeypatch):
    gate = gate_of(ws, tmp_path)
    inside = ws / ".localharness" / "tasks" / "t1.md"
    assert would_allow(gate, inside) is True
    monkeypatch.setattr(gate_module, "evaluate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert would_allow(gate, inside) is False


def test_would_allow_asks_nobody_and_spends_nothing(ws, tmp_path):
    asked = []
    gate = gate_of(ws, tmp_path, has_review_surface=False, asker=lambda *a, **k: asked.append(a))
    inside = str(ws / ".localharness" / "tasks" / "t1.md")
    identity = call_identity("write", {"path": inside})
    gate._approved_once[identity] = 7
    assert would_allow(gate, inside) is False
    assert asked == [] and gate._approved_once == {identity: 7} and gate.pending == {} and gate.owner_agent_id is None


async def test_would_write_hands_the_gate_the_write_tools_facts_the_loops_deny_and_its_name(ws, tmp_path):
    seen = []

    def would_allow_spy(path, meta, *, agent_id, deny):
        seen.append((path, meta, agent_id, deny))
        return True

    loop = await loop_of(gate_of(ws, tmp_path))
    loop._gate = SimpleNamespace(would_allow=would_allow_spy)
    assert loop.would_write("/p/.localharness/tasks/t1.md") is True
    (path, meta, agent_id, deny), = seen
    assert path == "/p/.localharness/tasks/t1.md" and agent_id == "root" and deny == loop._deny_fn
    assert (meta.destructive, meta.group, meta.gate_family) == (True, "fs.write", "write")
    loop._gate = SimpleNamespace()
    assert loop.would_write("/p/x") is False
    loop._gate = SimpleNamespace(would_allow=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert loop.would_write("/p/x") is False


def call(call_id, name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def result(call_id, body):
    return {"role": "tool", "tool_call_id": call_id, "content": body}


async def test_spine_turn_evidence_is_none_without_a_content_store(ws, tmp_path):
    loop = await loop_of(gate_of(ws, tmp_path))
    loop._ctx = SimpleNamespace()
    assert loop.turn_evidence() is None


async def test_spine_turn_evidence_gives_the_live_turns_result_handles_and_leaves_out_task_calls(ws, tmp_path):
    loop = await loop_of(gate_of(ws, tmp_path))
    session = Session(agent_id="root", session_id="s", messages=[
        call("a", "glob", pattern="*.csv"), result("a", "orders.csv"),
        call("b", "glob", pattern="*.csv"), result("b", "orders.csv"),
        call("c", "task", stage="open", doc=JOB), result("c", "opened")])
    loop._live_turn = (session, SimpleNamespace())
    calls, paths, handles = loop.turn_evidence()
    store = loop._ctx._content_store
    assert [name for name, _, _ in calls] == ["glob", "glob", "task"] and paths == []
    assert len(handles) == 2 and handles[0] == handles[1] and "orders.csv" in store.get(handles[0])


async def test_spine_turn_evidence_with_no_turn_running_is_empty(ws, tmp_path):
    assert (await loop_of(gate_of(ws, tmp_path))).turn_evidence() == ([], [], [])
