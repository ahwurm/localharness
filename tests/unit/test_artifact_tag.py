"""What a tool call stores is on that call's list, and a store that belongs to no call is on none and says so."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path

import pytest

import localharness.core.artifacts as artifacts
from localharness.agent.loop import BudgetTracker, Session
from localharness.core.artifacts import CallRecord, artifact_root, recording, write_artifact
from localharness.core.masking import Masker
from localharness.core.types import human_message
from localharness.tools.base import Tool
from tests.unit.artifact_support import PNG, ActTool, loop_of, observe, observed, registry_of, store
from tests.unit.llm_support import capture


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_a_record_is_cores_and_empty_until_something_is_stored():
    assert CallRecord() == CallRecord(producer="core", made=[], untrusted=True, handed_up=[])
    assert CallRecord().made is not CallRecord().made


def test_two_stores_are_listed_in_their_order(tmp_path, caplog):
    record = CallRecord("image")
    with recording(record):
        made = [store(tmp_path, "image"), store(tmp_path, "image")]
    assert record.made == made
    assert _warnings(caplog) == []


def test_a_relative_root_is_listed_by_its_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = CallRecord()
    with recording(record):
        ref, path = store(Path("state"), "core")
    assert record.made == [(ref, path)] and path.is_relative_to(Path.cwd())
    assert record.made[0][1].read_bytes() == PNG


async def test_a_store_in_a_thread_that_keeps_the_context_is_listed(tmp_path):
    record = CallRecord()
    with recording(record):
        made = await asyncio.to_thread(store, tmp_path, "core")
    assert record.made == [made]


async def test_a_store_in_a_bare_executor_is_stored_and_not_listed(tmp_path, caplog):
    record = CallRecord()
    with recording(record):
        ref, path = await asyncio.get_running_loop().run_in_executor(None, store, tmp_path, "core")
    assert record.made == [] and path.read_bytes() == PNG
    assert _warnings(caplog) == [f"artifact {ref.id} is on no call's list: no tool call is open"]


@pytest.mark.parametrize("threaded", [False, True])
async def test_a_store_after_its_call_has_ended_is_stored_logged_and_not_listed(tmp_path, caplog, threaded):
    ended = asyncio.Event()

    async def late():
        await ended.wait()
        return await asyncio.to_thread(store, tmp_path, "core") if threaded else store(tmp_path, "core")

    outer, record = CallRecord(), CallRecord()
    with recording(outer):
        with recording(record):
            left_running = asyncio.create_task(late())
        ended.set()
        ref, path = await left_running
    assert (record.made, outer.made, outer.handed_up) == ([], [], []) and path.read_bytes() == PNG
    assert _warnings(caplog) == [f"artifact {ref.id} is on no call's list: no tool call is open"]


async def test_calls_at_the_same_time_keep_their_own_lists(tmp_path):
    async def call(record):
        with recording(record):
            await asyncio.sleep(0)
            return await asyncio.to_thread(store, tmp_path, "core")

    one, two = CallRecord(), CallRecord()
    first, second = await asyncio.gather(call(one), call(two))
    assert (one.made, two.made) == ([first], [second])


def test_a_store_outside_a_call_is_stored_and_logged(tmp_path, caplog):
    ref, path = store(tmp_path, "core")
    assert path.read_bytes() == PNG
    assert _warnings(caplog) == [f"artifact {ref.id} is on no call's list: no tool call is open"]


@pytest.mark.parametrize("runs,stores", [("image", "core"), ("core", "image"), ("image", "drawing")])
def test_a_store_under_another_producers_name_is_stored_and_not_listed(tmp_path, caplog, runs, stores):
    record = CallRecord(runs)
    with recording(record):
        ref, path = store(tmp_path, stores)
    assert record.made == [] and path.read_bytes() == PNG
    assert _warnings(caplog) == [
        f"artifact {ref.id} is on no call's list: it was stored as '{stores}' in a call of '{runs}'"]


def test_a_refused_or_failed_store_is_not_listed(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(artifacts, "mint_artifact_id", lambda now=None: "art-20260929-120000-abcdef")
    record = CallRecord()
    with recording(record):
        made = store(tmp_path, "core")
        with pytest.raises(FileExistsError):
            store(tmp_path, "core")
        with pytest.raises(ValueError):
            write_artifact(artifact_root(tmp_path, "core"), "core", b"GIF89a", "image/gif")
    assert record.made == [made]
    assert _warnings(caplog) == []


def test_no_call_is_open_after_the_block_not_even_after_an_exception(tmp_path, caplog):
    record = CallRecord()
    with recording(record):
        pass
    store(tmp_path, "core")
    with pytest.raises(RuntimeError), recording(record):
        raise RuntimeError
    store(tmp_path, "core")
    assert record.made == []
    assert len(_warnings(caplog)) == 2


def test_a_call_inside_a_call_gives_the_outer_one_back(tmp_path):
    outer, inner = CallRecord(), CallRecord()
    with recording(outer):
        with recording(inner):
            first = store(tmp_path, "core")
        second = store(tmp_path, "core")
    assert (inner.made, outer.made) == ([first], [second])


def _then(answer, *stores):
    """An act that makes each store and returns `answer`."""
    def act():
        for made in stores:
            made()
        return answer
    return act


def _saver(state: Path, into: list, plugin: str = "image"):
    return lambda: into.append(store(state, plugin))


async def test_the_events_tag_is_the_stored_files_and_not_what_the_metadata_names(bus, tmp_path):
    made = []
    with recording(CallRecord("image")):
        other, _ = store(tmp_path, "image")
    event = await observe(bus, _then(Tool.ok(None, "Saved.", artifact=other.model_dump()), _saver(tmp_path, made)))
    assert event.artifact == made[0][0] != other
    assert event.output.startswith(f"[artifact {made[0][0].id} — ") and other.id not in event.output


async def test_metadata_alone_gives_no_tag(bus, tmp_path):
    with recording(CallRecord("image")):
        ref, _ = store(tmp_path, "image")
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
    act = lambda: made.append(store(tmp_path, data=b"a,b\n1,2\n", mime="text/csv")) or "Saved."  # noqa: E731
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
    text = lambda: made.append(store(tmp_path, data=b"a,b\n", mime="text/csv")) or "Saved."  # noqa: E731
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
        store(tmp_path)[1].unlink()
        return "Saved."

    registry = await registry_of(ActTool("draw", gone), ActTool("fail", _then(Tool.err(None, "no"), _saver(tmp_path, []))))
    loop = loop_of(bus, registry, ("draw", "fail"))
    await loop.run_turn("go")
    assert loop._ctx._content_store.stubbed == {}


# --- what a helper made ---------------------------------------------------------------------------


def _picture(ref, path=None) -> str:
    return f"{ref.id} — image/png · {len(PNG)} bytes" + (f" — picture at {path}" if path else "")


def _delegate(child, said: str = "The helper is done."):
    """The act of an `agent` call: `child` runs its turn inside it."""
    async def act():
        await child.run_turn("go")
        return said
    return act


async def _parent(bus, act, *others):
    """A root that calls `agent`, then each of `others`: (loop, the messages of each request)."""
    registry = await registry_of(ActTool("agent", act), *others, plugin=None)
    loop = loop_of(bus, registry, ("agent", *(tool.info().name for tool in others)))
    return loop, capture(loop._llm)


async def test_a_childs_and_a_grandchilds_files_reach_the_root(bus, tmp_path):
    made = []
    grandchild = loop_of(bus, await registry_of(ActTool("draw", _then("Saved.", _saver(tmp_path, made)))),
                         ("draw",), name="grandchild")
    registry = await registry_of(ActTool("draw", _then("Saved.", _saver(tmp_path, made))))
    await registry.register(ActTool("agent", _delegate(grandchild)), scope="global")
    child = loop_of(bus, registry, ("draw", "agent", "draw"), name="child")
    root, seen = await _parent(bus, _delegate(child))
    await root.run_turn("go")
    assert len(made) == 3
    event = observed(bus)
    assert event.delegation_artifacts == tuple(ref for ref, _ in made)
    assert event.artifact is None and event.output == "The helper is done."
    assert seen[-1][-1]["content"].endswith(
        f"[out of view: 3 stubbed earlier in this session — {'; '.join(_picture(*m) for m in made)}.]")
    assert root._ctx._content_store.stubbed == {_picture(*m): None for m in made}
    # one level down the same rule holds, and the child's own are listed under their calls
    assert observed(bus, "child-1").delegation_artifacts == (made[1][0],)
    assert child._ctx._content_store.stubbed == {
        _picture(*made[0]): "child-0", _picture(*made[1]): None, _picture(*made[2]): "child-2"}


async def test_a_known_value_in_the_path_of_a_helpers_file_is_masked_in_the_parents_index(bus, tmp_path):
    made, value = [], "swordfish-parade-1937"
    masker = Masker()
    masker.add_file(str(tmp_path / ".env"), f"API_KEY={value}\n")
    child = loop_of(bus, await registry_of(ActTool("draw", _then("Saved.", _saver(tmp_path / f"API_KEY={value}", made)))),
                    ("draw",), name="child")
    root, seen = await _parent(bus, _delegate(child))
    root._tools.set_masker(masker)
    await root.run_turn("go")
    [entry] = root._ctx._content_store.stubbed
    assert entry == _picture(*made[0]).replace(value, "[masked API_KEY, 21 chars]") and value not in str(seen[-1])


async def test_a_file_from_a_child_that_was_cancelled_reaches_the_root(bus, tmp_path):
    made, stored = [], asyncio.Event()

    async def store_and_hang():
        _saver(tmp_path, made)()
        stored.set()
        await asyncio.Event().wait()

    child = loop_of(bus, await registry_of(ActTool("draw", store_and_hang)), ("draw",), name="child")

    async def act():
        running = asyncio.create_task(child.run_turn("go"))
        await stored.wait()
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running
        return "It was stopped."

    root, seen = await _parent(bus, act)
    await root.run_turn("go")
    assert observed(bus).delegation_artifacts == (made[0][0],) and observed(bus).output == "It was stopped."
    assert _picture(*made[0]) in seen[-1][-1]["content"]


async def test_a_delegation_that_is_itself_cut_keeps_what_the_child_made(bus, tmp_path, monkeypatch):
    made = []

    async def store_and_hang():
        _saver(tmp_path, made)()
        await asyncio.Event().wait()

    child = loop_of(bus, await registry_of(ActTool("draw", store_and_hang)), ("draw",), name="child")
    root, seen = await _parent(bus, _delegate(child))
    monkeypatch.setattr(BudgetTracker, "cut", lambda self, session: asyncio.timeout(
        0.5 if session.agent_id == "root" else None))
    await root.run_turn("go")
    event = observed(bus)
    assert event.error and event.artifact is None and event.delegation_artifacts == (made[0][0],)
    assert _picture(*made[0]) in seen[-1][-1]["content"]


async def test_a_file_from_a_childs_failed_call_reaches_the_root(bus, tmp_path):
    made = []
    child = loop_of(bus, await registry_of(ActTool("draw", _then(Tool.err(None, "it broke"), _saver(tmp_path, made)))),
                    ("draw",), name="child")
    root, _ = await _parent(bus, _delegate(child))
    await root.run_turn("go")
    assert observed(bus, "child-0").artifact is None
    assert observed(bus).delegation_artifacts == (made[0][0],)
    assert root._ctx._content_store.stubbed == {_picture(*made[0]): None}


async def test_an_untrusted_tools_file_goes_up_without_its_path(bus, tmp_path):
    made = []
    registry = await registry_of(ActTool("draw", _then("Saved.", _saver(tmp_path, made)), ingest="untrusted"))
    child = loop_of(bus, registry, ("draw",), name="child")
    root, seen = await _parent(bus, _delegate(child))
    await root.run_turn("go")
    [(ref, path)] = made
    assert observed(bus).delegation_artifacts == (ref,)
    assert root._ctx._content_store.stubbed == {_picture(ref): None}
    assert str(path) not in str(seen[-1])
    assert f"\nat {path}\n" in observed(bus, "child-0").output


async def test_a_child_whose_registry_cannot_look_a_tool_up_counts_as_untrusted(bus, tmp_path):
    made = []
    child = loop_of(bus, NoLookup(_then("Saved.", _saver(tmp_path, made, "core"))), ("draw",), name="child")
    root, _ = await _parent(bus, _delegate(child))
    await root.run_turn("go")
    assert observed(bus).delegation_artifacts == (made[0][0],)
    assert root._ctx._content_store.stubbed == {_picture(made[0][0]): None}


async def test_the_call_after_a_delegation_has_none_of_its_files(bus, tmp_path):
    made = []
    child = loop_of(bus, await registry_of(ActTool("draw", _then("Saved.", _saver(tmp_path, made)))), ("draw",), name="child")
    root, _ = await _parent(bus, _delegate(child), ActTool("list", lambda: "Nothing."))
    await root.run_turn("go")
    after = observed(bus, "root-1")
    assert (after.artifact, after.delegation_artifacts, after.output) == (None, (), "Nothing.")


def test_a_call_hands_up_its_own_files_then_what_was_handed_to_it(tmp_path):
    outer, middle, inner = CallRecord(), CallRecord(untrusted=False), CallRecord()
    with recording(outer):
        with pytest.raises(RuntimeError), recording(middle):
            own = store(tmp_path, "core")
            with recording(inner):
                below = store(tmp_path, "core")
            raise RuntimeError
    assert (middle.made, middle.handed_up) == ([own], [(below[0], None)])
    assert outer.handed_up == [own, (below[0], None)] and outer.made == []
