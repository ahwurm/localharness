"""Unit tests for the bounded reads: read, load_document and glob refuse or stop rather than run unbounded."""
import asyncio
import os
import threading
import time
from pathlib import Path

import pytest

from localharness.agent.context import ContentStore
from localharness.tools.builtin import glob_tool, load_document_tool, read_tool
from localharness.tools.builtin.glob_tool import GlobTool
from localharness.tools.builtin.load_document_tool import LoadDocumentTool
from localharness.tools.builtin.read_tool import ReadTool

needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no os.mkfifo here")


@pytest.mark.asyncio
async def test_read_refuses_a_file_over_the_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(read_tool, "MAX_READ_BYTES", 10)
    f = tmp_path / "big.txt"
    f.write_text("x" * 11)
    result = await ReadTool().run(path=str(f))
    assert result.success is False
    assert "too large to read whole" in result.error
    assert "grep" in result.error and "sed -n" in result.error


@pytest.mark.asyncio
async def test_read_takes_a_file_at_the_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(read_tool, "MAX_READ_BYTES", 10)
    f = tmp_path / "edge.txt"
    f.write_text("x" * 10)
    result = await ReadTool().run(path=str(f))
    assert result.success is True


@pytest.mark.asyncio
async def test_load_document_refuses_a_file_over_the_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(load_document_tool, "_MAX_DOC_BYTES", 10)
    f = tmp_path / "big.txt"
    f.write_text("x" * 11)
    result = await LoadDocumentTool(ContentStore()).run(path=str(f))
    assert result.success is False
    assert "cap" in result.error


@needs_fifo
@pytest.mark.asyncio
async def test_a_fifo_is_refused_at_once_by_read_and_load_document(tmp_path: Path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    for tool in (ReadTool(), LoadDocumentTool(ContentStore())):
        result = await asyncio.wait_for(tool.run(path=str(fifo)), timeout=5)
        assert result.success is False


@pytest.mark.asyncio
async def test_load_document_reads_off_the_event_loop_thread(tmp_path: Path, monkeypatch):
    seen = []
    real = load_document_tool.read_user_file

    def spy(path, cap):
        seen.append(threading.current_thread())
        return real(path, cap)

    monkeypatch.setattr(load_document_tool, "read_user_file", spy)
    f = tmp_path / "doc.txt"
    f.write_text("hello")
    result = await LoadDocumentTool(ContentStore()).run(path=str(f))
    assert result.success is True
    assert seen and seen[0] is not threading.main_thread()


@pytest.mark.asyncio
async def test_load_document_keeps_text_decoding(tmp_path: Path):
    store = ContentStore()
    f = tmp_path / "doc.txt"
    f.write_bytes(b"a\r\nb\rc\nd\xff")
    result = await LoadDocumentTool(store).run(path=str(f))
    assert result.success is True
    assert result.metadata["chars"] == len("a\nb\nc\nd�")


@pytest.mark.asyncio
async def test_glob_matches_sorted_then_sliced(tmp_path: Path):
    for name in ("d", "B", "a", "c", "E"):
        (tmp_path / f"{name}.py").write_text("")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "z.py").write_text("")
    expected = [str(p) for p in sorted(tmp_path.glob("**/*.py"))[:4]]
    result = await GlobTool().run(pattern="**/*.py", base_dir=str(tmp_path), limit=4)
    assert result.output.split("\n") == expected


@pytest.mark.asyncio
async def test_glob_says_so_when_it_hits_the_budget(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(glob_tool, "SCAN_BUDGET", 3)
    for i in range(5):
        (tmp_path / f"{i}.txt").write_text("")
    result = await GlobTool().run(pattern="*.txt", base_dir=str(tmp_path))
    lines = result.output.split("\n")
    assert len(lines) == 4
    assert "narrow the pattern" in lines[-1]


@pytest.mark.asyncio
async def test_glob_at_exactly_the_budget_is_not_cut(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(glob_tool, "SCAN_BUDGET", 3)
    for i in range(3):
        (tmp_path / f"{i}.txt").write_text("")
    result = await GlobTool().run(pattern="*.txt", base_dir=str(tmp_path))
    assert "narrow" not in result.output


@pytest.mark.asyncio
async def test_a_cancelled_glob_worker_stops(tmp_path: Path, monkeypatch):
    started = threading.Event()
    finished = threading.Event()

    def endless(self, pattern):
        try:
            while True:
                started.set()
                time.sleep(0.01)
                yield tmp_path / "x"
        finally:
            finished.set()

    monkeypatch.setattr(Path, "glob", endless)
    task = asyncio.ensure_future(GlobTool().run(pattern="*", base_dir=str(tmp_path)))
    while not started.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(finished.wait, 5)
