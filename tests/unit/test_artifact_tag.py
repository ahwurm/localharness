"""What a tool call stores is on that call's list, and a store that belongs to no call is on none and says so."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

import localharness.core.artifacts as artifacts
from localharness.agent.loop import Session
from localharness.core.artifacts import CORE_PRODUCER, CallRecord, artifact_root, recording, write_artifact
from localharness.core.types import human_message
from localharness.tools.base import Tool
from tests.unit import artifact_support
from tests.unit.artifact_support import PNG, ActTool, loop_of, observe, observed, registry_of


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


def _then(answer, *stores):
    """An act that makes each store and returns `answer`."""
    def act():
        for made in stores:
            made()
        return answer
    return act


def _saver(state: Path, into: list, plugin: str = "image"):
    return lambda: into.append(artifact_support.store(state, plugin))


async def test_the_events_tag_is_the_stored_files_and_not_what_the_metadata_names(bus, tmp_path):
    made = []
    with recording(CallRecord("image")):
        other, _ = _store(tmp_path, "image")
    event = await observe(bus, _then(Tool.ok(None, "Saved.", artifact=other.model_dump()), _saver(tmp_path, made)))
    assert event.artifact == made[0][0] != other
    assert event.output.startswith(f"[artifact {made[0][0].id} — ") and other.id not in event.output


async def test_metadata_alone_gives_no_tag(bus, tmp_path):
    with recording(CallRecord("image")):
        ref, _ = _store(tmp_path, "image")
    event = await observe(bus, _then(Tool.ok(None, "Saved.\nTwice.", artifact=ref.model_dump())))
    assert event.artifact is None and event.output == "Saved.\nTwice."


@pytest.mark.parametrize("runs,stores", [("image", "core"), ("image", "drawing"), (None, "image")])
async def test_a_file_stored_under_another_name_gives_no_tag(bus, tmp_path, caplog, runs, stores):
    event = await observe(bus, _then("Saved.\nTwice.", _saver(tmp_path, [], stores)), plugin=runs)
    assert event.artifact is None and event.error is None and event.output == "Saved.\nTwice."
    assert f"it was stored as '{stores}' in a call of '{runs or 'core'}'" in " ".join(_warnings(caplog))


async def test_cores_own_tool_stores_under_core(bus, tmp_path):
    made = []
    event = await observe(bus, _then("Saved.", _saver(tmp_path, made, "core")), plugin=None)
    assert event.artifact == made[0][0] and event.artifact.plugin == "core"


async def test_a_file_stored_from_a_bare_executor_gives_no_tag(bus, tmp_path, caplog):
    async def act():
        await asyncio.get_running_loop().run_in_executor(None, _saver(tmp_path, [], "image"))
        return "Saved."

    event = await observe(bus, act)
    assert event.artifact is None and event.output == "Saved."
    assert "no tool call is open" in " ".join(_warnings(caplog))


async def test_a_file_stored_in_a_thread_that_keeps_the_context_gives_the_tag(bus, tmp_path):
    made = []

    async def act():
        await asyncio.to_thread(_saver(tmp_path, made))
        return "Saved."

    assert (await observe(bus, act)).artifact == made[0][0]


class NoLookup:
    """A registry whose tools' schemas cannot be read; `raises` makes the lookup itself fail."""

    def __init__(self, act, raises: bool = False):
        self._act = act
        if raises:
            self.lookup_tool = self._lookup

    def _lookup(self, *_a):
        raise RuntimeError("no such luck")

    def global_tools(self):
        return []

    def get_tools_for_agent(self, *_a):
        return {}

    async def dispatch(self, *_a):
        return Tool.ok(None, self._act())


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("plugin", ["image", "core"])
async def test_a_registry_that_cannot_look_a_tool_up_counts_it_as_cores(bus, tmp_path, raises, plugin):
    made = []
    registry = NoLookup(_then("Saved.", _saver(tmp_path, made, plugin)), raises)
    await loop_of(bus, registry, ("draw",)).run_turn("go")
    event = observed(bus)
    assert event.error is None and made[0][1].read_bytes() == PNG
    assert event.artifact == (made[0][0] if plugin == "core" else None)


async def test_the_first_of_two_files_is_the_tag(bus, tmp_path):
    made = []
    event = await observe(bus, _then("Saved.", _saver(tmp_path, made), _saver(tmp_path, made)))
    assert len(made) == 2 and event.artifact == made[0][0]
    assert made[0][0].id in event.output and made[1][0].id not in event.output


async def test_a_failed_call_that_stored_a_file_has_no_tag(bus, tmp_path):
    made = []
    event = await observe(bus, _then(Tool.err(None, "it broke"), _saver(tmp_path, made)))
    assert made and event.artifact is None and event.output == "[tool error] it broke"


@pytest.mark.parametrize("said,note", [
    ("Saved:\n  8x8,\tred\n", "Saved: 8x8, red"),
    ("x" * 240, "x" * 240),
    ("x" * 241, "x" * 239 + "…"),
    ("", None),
    (" \n ", None),
])
async def test_the_tools_own_words_are_one_short_line(bus, tmp_path, said, note):
    made = []
    lines = (await observe(bus, _then(said, _saver(tmp_path, made)))).output.split("\n")
    assert lines[2] == f"at {made[0][1]}" and lines[3:] == ([note] if note else [])


async def test_a_step_gives_the_same_stub(bus, tmp_path):
    made = []
    act = lambda: made.append(artifact_support.store(tmp_path, data=b"a,b\n1,2\n", mime="text/csv")) or "Saved."  # noqa: E731
    registry = await registry_of(ActTool("draw", act), held=("read",))
    session = Session(agent_id="root", session_id="s", messages=[human_message("go", "request", turn=1)])
    result = await loop_of(bus, registry, ("draw",)).step(session)
    [(ref, path)] = made
    assert result.tool_calls_executed == 1 and session.messages[-1]["content"] == (
        f"[artifact {ref.id} — text/csv · 8 bytes · sha256 {ref.digest[:8]} of the file]\n"
        "2 lines · modified 2026-12-31 14:15 UTC\n"
        f"at {path}\n"
        "summary (of the whole file):\nfirst: a,b 1,2\nlast: a,b 1,2\n"
        "Look closer: read that path.\nSaved.")


async def test_the_index_maps_a_stored_file_to_its_call_until_clear(bus, tmp_path):
    made = []
    text = lambda: made.append(artifact_support.store(tmp_path, data=b"a,b\n", mime="text/csv")) or "Saved."  # noqa: E731
    registry = await registry_of(ActTool("draw", _then("Saved.", _saver(tmp_path, made))), ActTool("list", text))
    loop = loop_of(bus, registry, ("draw", "list"))
    await loop.run_turn("go")
    (picture, shown), (table, listed) = made
    index = loop._ctx._content_store.stubbed
    assert index == {
        f"{picture.id} — image/png · {len(PNG)} bytes — picture at {shown}": "root-0",
        f"{table.id} — text/csv · 4 bytes — {listed}": "root-1"}
    loop.clear()
    assert index == {} and loop._ctx._content_store.stubbed == {}


async def test_a_call_that_gets_no_stub_is_not_in_the_index(bus, tmp_path):
    def gone():
        artifact_support.store(tmp_path)[1].unlink()
        return "Saved."

    registry = await registry_of(ActTool("draw", gone), ActTool("fail", _then(Tool.err(None, "no"), _saver(tmp_path, []))))
    loop = loop_of(bus, registry, ("draw", "fail"))
    await loop.run_turn("go")
    assert loop._ctx._content_store.stubbed == {}
