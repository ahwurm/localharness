"""What a tool call stores is on that call's list, and a store that belongs to no call is on none and says so."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

import localharness.core.artifacts as artifacts
from localharness.core.artifacts import CORE_PRODUCER, CallRecord, artifact_root, recording, write_artifact

PNG = b"\x89PNG\r\n\x1a\n" + bytes(16)


def _store(state: Path, plugin: str = CORE_PRODUCER):
    ref = write_artifact(artifact_root(state, plugin), plugin, PNG, "image/png")
    return ref, artifact_root(state, plugin) / f"{ref.id}.png"


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_a_record_is_cores_and_empty_until_something_is_stored():
    assert CallRecord() == CallRecord(producer="core", made=[])
    assert CallRecord().made is not CallRecord().made


def test_two_stores_are_listed_in_their_order(tmp_path, caplog):
    record = CallRecord("image")
    with recording(record):
        made = [_store(tmp_path, "image"), _store(tmp_path, "image")]
    assert record.made == made
    assert _warnings(caplog) == []


def test_a_relative_root_is_listed_by_its_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = CallRecord()
    with recording(record):
        ref, path = _store(Path("state"))
    assert record.made == [(ref, Path.cwd() / path)]
    assert record.made[0][1].read_bytes() == PNG


async def test_a_store_in_a_thread_that_keeps_the_context_is_listed(tmp_path):
    record = CallRecord()
    with recording(record):
        made = await asyncio.to_thread(_store, tmp_path)
    assert record.made == [made]


async def test_a_store_in_a_bare_executor_is_stored_and_not_listed(tmp_path, caplog):
    record = CallRecord()
    with recording(record):
        ref, path = await asyncio.get_running_loop().run_in_executor(None, _store, tmp_path)
    assert record.made == [] and path.read_bytes() == PNG
    assert _warnings(caplog) == [f"artifact {ref.id} is on no call's list: no tool call is open"]


async def test_calls_at_the_same_time_keep_their_own_lists(tmp_path):
    async def call(record):
        with recording(record):
            await asyncio.sleep(0)
            return await asyncio.to_thread(_store, tmp_path)

    one, two = CallRecord(), CallRecord()
    first, second = await asyncio.gather(call(one), call(two))
    assert (one.made, two.made) == ([first], [second])


def test_a_store_outside_a_call_is_stored_and_logged(tmp_path, caplog):
    ref, path = _store(tmp_path)
    assert path.read_bytes() == PNG
    assert _warnings(caplog) == [f"artifact {ref.id} is on no call's list: no tool call is open"]


@pytest.mark.parametrize("runs,stores", [("image", "core"), ("core", "image"), ("image", "drawing")])
def test_a_store_under_another_producers_name_is_stored_and_not_listed(tmp_path, caplog, runs, stores):
    record = CallRecord(runs)
    with recording(record):
        ref, path = _store(tmp_path, stores)
    assert record.made == [] and path.read_bytes() == PNG
    assert _warnings(caplog) == [
        f"artifact {ref.id} is on no call's list: it was stored as '{stores}' in a call of '{runs}'"]


def test_a_refused_or_failed_store_is_not_listed(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(artifacts, "mint_artifact_id", lambda now=None: "art-20260929-120000-abcdef")
    record = CallRecord()
    with recording(record):
        made = _store(tmp_path)
        with pytest.raises(FileExistsError):
            _store(tmp_path)
        with pytest.raises(ValueError):
            write_artifact(artifact_root(tmp_path, "core"), "core", b"GIF89a", "image/gif")
    assert record.made == [made]
    assert _warnings(caplog) == []


def test_no_call_is_open_after_the_block_not_even_after_an_exception(tmp_path, caplog):
    record = CallRecord()
    with recording(record):
        pass
    _store(tmp_path)
    with pytest.raises(RuntimeError), recording(record):
        raise RuntimeError
    _store(tmp_path)
    assert record.made == []
    assert len(_warnings(caplog)) == 2


def test_a_call_inside_a_call_gives_the_outer_one_back(tmp_path):
    outer, inner = CallRecord(), CallRecord()
    with recording(outer):
        with recording(inner):
            first = _store(tmp_path)
        second = _store(tmp_path)
    assert (inner.made, outer.made) == ([first], [second])
