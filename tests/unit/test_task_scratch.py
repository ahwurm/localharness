"""A task's scratch: its folder, its removal, and every line that says so with its count."""
import os
import time

import pytest

from localharness.core.run_folder import SCRATCH_SENTENCE, begin, end
from localharness.orchestrator.task_flow import runner
from localharness.orchestrator.task_flow.filer import Docs, scratch_clause
from localharness.tools.builtin.task_tool import TaskTool
from tests.unit.task_support import JOB, command, make_flow

pytestmark = pytest.mark.skipif(os.name != "posix", reason="descriptor-relative scratch")


def put(flow, task, n):
    folder = flow.docs.scratch(task)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (folder / f"f{i}.txt").write_text("x")


def gone(path):
    for _ in range(200):
        if not path.exists():
            return True
        time.sleep(0.01)
    return False


async def test_scratch_is_a_folder_under_the_root_made_private_and_no_scratchpad_is_written(tmp_path):
    docs = Docs(tmp_path / "state", True, "a", tmp_path / "scratch")
    assert docs.scratch(3) == tmp_path / "scratch" / "t3"
    flow = make_flow(tmp_path)[0]
    await flow.open(JOB)
    assert flow.docs.scratch(1).stat().st_mode & 0o777 == 0o700
    assert not (flow.docs.state_dir / "scratchpad").exists()


async def test_a_linked_scratch_root_is_refused_and_nothing_is_made_behind_it(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "scratch").symlink_to(tmp_path / "real")
    flow = make_flow(tmp_path)[0]
    await flow.open(JOB)
    assert list((tmp_path / "real").iterdir()) == []


async def test_no_scratch_root_makes_no_folder_and_the_notes_say_the_project(tmp_path):
    flow = make_flow(tmp_path)[0]
    flow.docs.scratch_root = None
    await flow.open(JOB)
    assert flow.docs.scratch(1) is None and not (tmp_path / "scratch").exists()
    assert runner.scratch_line(flow) == runner.NO_SCRATCH
    assert runner.NO_SCRATCH in TaskTool(flow).info().description and SCRATCH_SENTENCE not in TaskTool(flow).info().description


async def test_the_notes_the_briefs_and_the_tool_carry_the_path_and_the_one_sentence(tmp_path):
    flow = make_flow(tmp_path)[0]
    await flow.open(JOB)
    where = runner.scratch_line(flow)
    assert str(tmp_path / "scratch" / "t1") in where and SCRATCH_SENTENCE in where and where in flow.note()
    assert SCRATCH_SENTENCE in TaskTool(flow).info().description


async def test_the_count_is_taken_once_a_turn_and_caps_at_a_hundred_and_more(tmp_path):
    flow = make_flow(tmp_path)[0]
    await flow.open(JOB)
    put(flow, 1, 3)
    assert flow.scratch_count(1) == 3
    put(flow, 1, 5)
    assert flow.scratch_count(1) == 3
    flow.end_turn()
    assert flow.scratch_count(1) == 5
    put(flow, 1, 150)
    flow.end_turn()
    assert flow.scratch_count(1) == 101 and scratch_clause(101) == "100+ scratch files"


async def test_the_session_end_removes_the_scratch_a_task_made(tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "config.yaml").write_text("{}")
    run = begin(cfg)
    flow = make_flow(tmp_path)[0]
    flow.docs.scratch_root = run.scratch
    await flow.open(JOB)
    put(flow, 1, 3)
    end(run)
    assert not run.path.exists()


def test_a_scratch_that_the_remover_cannot_open_is_no_error(tmp_path):
    flow = make_flow(tmp_path)[0]
    flow.docs.scratch_root = tmp_path / "missing"
    assert flow.drop_scratch(1) == 0


async def test_close_removes_the_scratch_and_tells_the_count_and_task_clear_does_the_same(tmp_path):
    flow = make_flow(tmp_path)[0]
    await flow.open(JOB)
    put(flow, 1, 2)
    assert "t1 closed" in flow.close()
    assert gone(tmp_path / "scratch" / "t1")
    await flow.open(JOB)
    put(flow, 2, 3)
    flow.end_turn()
    assert command(flow, "clear")[0].splitlines()[0].startswith("◆ task cleared · t2 (3 scratch files) · note kept at ")
    assert gone(tmp_path / "scratch" / "t2")


async def test_a_task_that_reuses_a_dropped_id_keeps_its_own_scratch(tmp_path, monkeypatch):
    import threading

    from localharness.orchestrator.task_flow import filer

    release, real = threading.Event(), filer.remove_dir
    monkeypatch.setattr(filer, "remove_dir", lambda name, fd: release.wait(5) and real(name, fd))
    flow = make_flow(tmp_path)[0]
    await flow.open(JOB)
    put(flow, 1, 3)
    assert flow.drop_scratch(1) == 3
    flow.docs.make_scratch(1)
    (flow.docs.scratch(1) / "new.txt").write_text("y")
    release.set()
    assert gone(tmp_path / "scratch" / "t1" / "f0.txt")
    time.sleep(0.1)
    assert [p.name for p in (tmp_path / "scratch").iterdir()] == ["t1"]
    assert (flow.docs.scratch(1) / "new.txt").read_text() == "y"
