"""Feature 2: conversation history as a queryable handle (tool-result eviction).

- A large tool result is evicted to a restorable stub.
- tool_result_get restores the EXACT body.
- ids are DETERMINISTIC (same body -> same id) for prefix-cache stability.
- tool_use/tool_result pairing is preserved after eviction.
"""
import json

import pytest

from localharness.agent.context import (
    ContentStore,
    ContextManager,
    TokenCounter,
    _OUT_OF_VIEW_PREFIX,
    _STUB_HINT_CHARS,
    _TOOL_STUB_PREFIX,
    _content_handle,
    _evict_large_tool_results,
    _out_of_view_note,
)
from localharness.core.artifacts import is_picture_entry
from localharness.tools.builtin.tool_result_get_tool import ToolResultGetTool
from tests.unit.artifact_support import file_tools, loop_of


def _msgs(big_body: str, n_results: int = 4):
    """Build a conversation: one assistant tool_call + one tool result per call."""
    out = []
    for i in range(n_results):
        cid = f"call_{i}"
        out.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": "bash_exec", "arguments": "{}"}}],
        })
        out.append({"role": "tool", "tool_call_id": cid, "content": big_body})
    return out


def test_large_result_evicted_to_stub():
    store = ContentStore()
    big = "X" * 20_000
    msgs = _msgs(big, n_results=4)
    out, n = _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=1)
    # 4 bulky results, keep_last=1 => 3 evicted.
    assert n == 3
    stubs = [m for m in out if m["role"] == "tool" and m["content"].startswith("[tool result evicted")]
    assert len(stubs) == 3
    # The kept (newest) one is still the full body.
    assert out[-1]["content"] == big
    # Stub names the restore call.
    assert "tool_result_get(" in stubs[0]["content"]


@pytest.mark.asyncio
async def test_tool_result_get_restores_exact_body():
    store = ContentStore()
    big = "lorem ipsum dolor\n" * 1_000
    msgs = _msgs(big, n_results=2)
    out, n = _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0)
    assert n == 2
    # Extract an id from a stub and restore via the tool.
    stub = next(m["content"] for m in out
                if m["role"] == "tool" and (m["content"] or "").startswith("[tool result evicted"))
    rid = stub.split("tool_result_get('")[1].split("')")[0]
    tool = ToolResultGetTool(store)
    res = await tool.run(id=rid)
    assert res.success
    assert res.output == big


@pytest.mark.asyncio
async def test_tool_result_get_unknown_id():
    tool = ToolResultGetTool(ContentStore())
    res = await tool.run(id="deadbeef")
    assert not res.success
    assert res.error_type == "not_found"


def test_the_tool_says_which_id_in_the_out_of_view_line_is_its_own():
    said = ToolResultGetTool(ContentStore()).info().description
    assert f'the tail note "{_OUT_OF_VIEW_PREFIX} ...]", pass the id from a tool_result_get(\'<id>\') in it' in said
    assert said.startswith("Restore the full body of a previously evicted tool result, or of a big text you wrote. When you see a stub")
    assert "An art- id there is a stored file, not one of these: read it at its listed path." in said


def test_ids_are_deterministic():
    # Same body -> same id, independent of store instance/time (no randomness).
    body = "deterministic body content"
    assert _content_handle(body) == _content_handle(body)
    s1, s2 = ContentStore(), ContentStore()
    assert s1.put(body) == s2.put(body)
    # Different body -> different id.
    assert _content_handle(body) != _content_handle(body + "!")


def test_eviction_preserves_tool_pairing():
    """Every evicted tool message keeps its tool_call_id, and every tool message still has a
    matching preceding assistant tool_call — no orphaned pairs introduced by eviction."""
    store = ContentStore()
    big = "Y" * 12_000
    msgs = _msgs(big, n_results=3)
    out, n = _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0)
    assert n == 3
    valid_ids = {
        tc["id"]
        for m in out if m["role"] == "assistant"
        for tc in (m.get("tool_calls") or [])
    }
    tool_msgs = [m for m in out if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    for m in tool_msgs:
        assert "tool_call_id" in m
        assert m["tool_call_id"] in valid_ids  # never orphaned


def test_web_results_skipped():
    """Web tool results are handled by the web-eviction path; the generic path skips them."""
    store = ContentStore()
    big = "Z" * 20_000
    msgs = [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "w1", "type": "function",
                         "function": {"name": "web_fetch", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "w1", "content": big},
    ]
    out, n = _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0)
    assert n == 0
    assert out[-1]["content"] == big


# ---------------------------------------------------------------------------
# #134: the restore/evict LOOP. Eviction arms at 0.50 usage; the model restores a
# body with tool_result_get; the restored body re-inflates usage, re-arms the pass,
# and the just-restored body is evicted AGAIN — the same handle, forever. The fix is
# a TURN-SCOPED pin: a body restored this turn is not re-evicted by the 0.50 pass.
# ---------------------------------------------------------------------------

_PROSE ="the harness restored the evicted body and the model kept reasoning over it; "


def _big_body(i: int) -> str:
    """A distinct, prose-shaped body well over the 8k eviction threshold (~4.5k tokens)."""
    return f"BODY-{i}\n" + f"{_PROSE}{i} " * 300


def _exchange(call_id: str, body: str, tool: str = "read_file"):
    """One assistant tool-call + its (bulky) tool result."""
    return [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": tool, "arguments": json.dumps({"path": f"/f/{call_id}"})},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": body},
    ]


def _restore_exchange(handle: str, body: str, call_id: str = "get-1"):
    """The model restoring an evicted body: tool_result_get('<handle>') + the returned body."""
    return [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "tool_result_get", "arguments": json.dumps({"id": handle})},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": body},
    ]


def _stub_handle(messages) -> str:
    """The restore id carried by the first eviction stub in `messages`."""
    stub = next(m["content"] for m in messages
                if (m.get("content") or "").startswith(_TOOL_STUB_PREFIX))
    return stub.split("tool_result_get('")[1].split("')")[0]


def _n_stubs(messages) -> int:
    return sum(1 for m in messages if (m.get("content") or "").startswith(_TOOL_STUB_PREFIX))


def _evicting_cm(store, msgs, frac: float = 0.55, **kw) -> ContextManager:
    """A ContextManager whose window puts `msgs` at ~`frac` usage — above the 0.50 eviction
    gate, below the 0.80 compaction trigger and the emergency floor."""
    tc = TokenCounter()
    return ContextManager(
        max_context_tokens=int(tc.estimate_messages(msgs) / frac),
        eviction_store=store, content_store=store, token_counter=tc, **kw,
    )


async def _looping_turn(cm, store, msgs):
    """Drive one turn to the point the live loop hit: evict -> restore -> keep working, so the
    restored body has drifted out of the keep-last window and is eligible again."""
    built, _ = await cm.build_messages(msgs)
    assert _n_stubs(built) > 0, "eviction gate never armed — test setup is wrong"
    handle = _stub_handle(built)
    restored = store.get(handle)
    assert restored is not None
    convo = list(built) + _restore_exchange(handle, restored)
    for i in range(5, 8):  # three more bulky results push the restore past keep-last
        convo += _exchange(f"c{i}", _big_body(i))
    return convo, restored


def _base_convo():
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "research six files"}]
    for i in range(5):
        msgs += _exchange(f"c{i}", _big_body(i))
    return msgs


@pytest.mark.asyncio
async def test_restored_body_is_not_re_evicted_in_the_same_turn():
    """#134 (a): the loop breaker. A body pulled back with tool_result_get survives the NEXT
    usage-fraction eviction pass in the same turn — while other eligible results still evict."""
    store = ContentStore()
    msgs = _base_convo()
    cm = _evicting_cm(store, msgs)
    convo, restored = await _looping_turn(cm, store, msgs)

    built2, budget = await cm.build_messages(convo)

    restored_msg = next(m for m in built2 if m.get("tool_call_id") == "get-1")
    assert restored_msg["content"] == restored, (
        "restored body was evicted AGAIN in the same turn — the #134 loop"
    )
    # The pass still did its job: other eligible bodies were stubbed this pass.
    assert _n_stubs(built2) > _n_stubs(convo)
    # No emergency-floor distortion in this window (guards the sizing of the fixture).
    assert not any("chars elided" in (m.get("content") or "") for m in built2)
    assert budget.usage_fraction < 0.80


@pytest.mark.asyncio
async def test_pin_expires_at_turn_rollover():
    """#134 (b): pins are TURN-scoped. After the loop's per-turn reset, the same restored body
    is ordinary evictable content again — a pin never becomes permanent context bloat."""
    store = ContentStore()
    msgs = _base_convo()
    cm = _evicting_cm(store, msgs)
    convo, restored = await _looping_turn(cm, store, msgs)
    await cm.build_messages(convo)  # same turn: pinned

    cm.reset_compaction_guard()  # the agentic loop's per-turn reset = a new user turn
    built3, _ = await cm.build_messages(convo)

    restored_msg = next(m for m in built3 if m.get("tool_call_id") == "get-1")
    assert restored_msg["content"].startswith(_TOOL_STUB_PREFIX), (
        "pin outlived its turn — restored bodies would accumulate forever"
    )


@pytest.mark.asyncio
async def test_hard_overflow_stages_still_act_on_pinned_content():
    """#134 (c): the pin shields ONLY against the 0.50 usage-fraction pass. A turn that genuinely
    cannot fit still degrades through compaction/the emergency floor — pinned content included."""
    from localharness.agent.context import CompactionPipeline

    async def tiny(middle):
        return "s"

    store = ContentStore()
    tc = TokenCounter()
    restored = _big_body(0)
    pipeline = CompactionPipeline(
        tc, llm_summarize_fn=tiny, preserve_first_n=1, preserve_last_n=1,
    )
    cm = ContextManager(
        max_context_tokens=2_000, pipeline=pipeline, eviction_store=store, content_store=store,
        token_counter=tc,
    )
    # Baseline the turn FIRST, so the restore below is a THIS-TURN restore and really is pinned
    # (a restore already in history at the turn's first build is a prior turn's — not pinned).
    convo = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    await cm.build_messages(list(convo))
    convo += _restore_exchange("deadbeef", restored)
    assert cm._restore_pins(convo) == frozenset({"get-1"})  # pin is ACTIVE for this pass
    for i in range(1, 4):
        convo += _exchange(f"c{i}", _big_body(i))

    built, budget = await cm.build_messages(convo)

    assert any("[Context Summary]" in (m.get("content") or "") for m in built)  # 0.80 stage fired
    assert not any((m.get("content") or "") == restored for m in built), (
        "pinned content escaped the hard-overflow stages"
    )
    assert budget.usage_fraction <= 1.0, "request overflowed the window despite the floor"


@pytest.mark.asyncio
async def test_no_restores_means_unchanged_eviction():
    """#134 (d) regression: with no tool_result_get in the conversation, the pass runs its
    normal policy — nothing is pin-protected. Everything beyond the keep-last window is
    stubbed; #149's size budget may spill part of the window too (these bodies are bulky
    enough that the tail can't all fit 25% of this fixture's window), but the newest
    result is always kept verbatim."""
    from localharness.agent.context import TOOL_EVICT_KEEP_LAST

    store = ContentStore()
    msgs = _base_convo()
    cm = _evicting_cm(store, msgs)
    built, _ = await cm.build_messages(msgs)
    assert 5 - TOOL_EVICT_KEEP_LAST <= _n_stubs(built) <= 4
    newest = next(m for m in built if m.get("tool_call_id") == "c4")
    assert newest["content"].startswith(_big_body(4))  # out-of-view note may ride on it


# ---------------------------------------------------------------------------
# #140: memory-recall output enters the store with UNTRUSTED origin. Memory can hold
# material that originally arrived from untrusted channels (remembered web content),
# and facts carry no per-item provenance — so an evicted recall body is verb-readable
# data, never exec-bindable. Web already had this; memory was the gap. The origin is now
# read off the producing tool's DECLARED result_origin (SAFE-03): memory_search/memory_get
# declare untrusted, bash_exec trusted — no name set in the context store.
# ---------------------------------------------------------------------------


async def _declared_origin():
    """The registry's result_origin lookup over the real builtins, memory verbs included — the
    lookup start and bench wire into the context store."""
    from localharness.tools.builtin import register_builtin_tools
    from localharness.tools.registry import ToolRegistry

    reg = ToolRegistry()
    await register_builtin_tools(reg, eviction_store=ContentStore())
    # the memory verbs reach a real root from the memory plugin; registered directly here
    from localharness.tools.builtin.memory_tools import MemoryGetTool, MemoryRememberTool, MemorySearchTool
    _mem = object()
    for _mt in (MemorySearchTool(_mem), MemoryGetTool(_mem), MemoryRememberTool(_mem)):
        await reg.register(_mt, scope="global")
    return reg.result_origin


def _named_exchange(call_id: str, body: str, tool: str):
    return [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": tool, "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": body},
    ]


async def test_memory_recall_evicts_with_untrusted_origin():
    """#140: an evicted memory_search/memory_get body carries untrusted origin in the store,
    while a generic tool body evicted in the same pass is trusted — each as its tool declares."""
    store = ContentStore()
    recall, fact, generic = "R" * 12_000, "F" * 12_000, "G" * 12_000
    msgs = (_named_exchange("m1", recall, "memory_search")
            + _named_exchange("m2", fact, "memory_get")
            + _named_exchange("b1", generic, "bash_exec"))
    out, n = _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0,
                                       result_origin=await _declared_origin())
    assert n == 3
    assert store.origin(_content_handle(recall)) == "untrusted"
    assert store.origin(_content_handle(fact)) == "untrusted"
    assert store.origin(_content_handle(generic)) == "trusted"


async def test_memory_recall_handle_refused_by_exec_floor():
    """#140 end-to-end: the exec floor refuses an evicted recall handle outright, and the
    refusal doesn't take bystander trusted handles down with it when bound alone."""
    from localharness.tools.builtin.cruncher_exec import (
        UntrustedHandleError,
        bind_clean_origin_bodies,
    )

    store = ContentStore()
    recall, generic = "R" * 12_000, "G" * 12_000
    msgs = (_named_exchange("m1", recall, "memory_search")
            + _named_exchange("b1", generic, "bash_exec"))
    _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0,
                              result_origin=await _declared_origin())
    with pytest.raises(UntrustedHandleError):
        bind_clean_origin_bodies(store, [_content_handle(recall)])
    seed = bind_clean_origin_bodies(store, [_content_handle(generic)])
    assert seed["h0"] == generic


@pytest.mark.asyncio
async def test_memory_recall_restore_and_reevict_stays_untrusted():
    """#140 relaunder guard: restoring a recall body and re-storing it via the generic
    trusted-default path keeps untrusted origin — the tag is sticky on the body hash."""
    store = ContentStore()
    recall = "sticky recall body\n" * 800
    msgs = _named_exchange("m1", recall, "memory_search")
    _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0,
                              result_origin=await _declared_origin())
    tool = ToolResultGetTool(store)
    res = await tool.run(id=_content_handle(recall))
    assert res.success and res.output == recall
    assert store.put(res.output) == _content_handle(recall)  # generic re-put, no origin arg
    assert store.origin(_content_handle(recall)) == "untrusted"


async def test_the_registry_answers_each_tools_declared_origin_and_fails_closed():
    origin = await _declared_origin()
    assert origin("bash_exec") == "trusted"
    assert origin("memory_search") == "untrusted"
    assert origin("memory_get") == "untrusted"
    assert origin("no_such_tool") == "untrusted", "a name no tool answers to must fail closed"


async def test_an_orphan_body_is_untrusted_even_with_a_lookup():
    """A tool result whose assistant call was compacted away names no tool: nothing vouches for
    it, so it is untrusted — restorable and verb-readable, never exec-bindable."""
    store = ContentStore()
    orphan = "O" * 12_000
    msgs = [{"role": "tool", "tool_call_id": "orphan", "content": orphan}]
    _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0,
                              result_origin=await _declared_origin())
    assert store.origin(_content_handle(orphan)) == "untrusted"


def test_with_no_lookup_wired_every_evicted_body_is_untrusted():
    """Fail closed: a context that was not told how to read declarations cannot vouch for any
    body — even a bash_exec body, which declares trusted, is stored untrusted."""
    store = ContentStore()
    generic = "G" * 12_000
    _, n = _evict_large_tool_results(_named_exchange("b1", generic, "bash_exec"), store,
                                     threshold_chars=8_000, keep_last=0)
    assert n == 1
    assert store.origin(_content_handle(generic)) == "untrusted"


def test_the_memory_name_set_is_gone():
    import localharness.agent.context as context

    assert not hasattr(context, "_MEMORY_TOOLS")


async def test_the_context_manager_evicts_through_its_wired_lookup():
    """build_messages — the one production eviction site — marks origin with the lookup the
    ContextManager was built with (start and bench wire ToolRegistry.result_origin); a
    ContextManager built without one fails closed."""
    lookup = await _declared_origin()
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read five files"}]
    for i in range(5):
        msgs += _exchange(f"c{i}", _big_body(i), tool="read")
    for wired, expected in ((lookup, "trusted"), (None, "untrusted")):
        store = ContentStore()
        built, _ = await _evicting_cm(store, msgs, result_origin=wired).build_messages(msgs)
        assert _n_stubs(built) > 0, "eviction gate never armed — test setup is wrong"
        assert store.origin(_stub_handle(built)) == expected, wired


def test_pin_costs_exactly_one_eviction_not_the_keep_last_window():
    """#134 ordering: a pinned result is SKIPPED by the pass, it does not push another result
    into the protected keep-last window — non-pinned eligible results are still evicted first."""
    store = ContentStore()
    msgs = []
    for i in range(5):
        msgs += _exchange(f"c{i}", _big_body(i))
    baseline, n_base = _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=3)
    assert n_base == 2  # c0, c1

    pinned, n_pinned = _evict_large_tool_results(
        msgs, store, threshold_chars=8_000, keep_last=3, pinned_call_ids=frozenset({"c0"}),
    )
    assert n_pinned == 1, "pinning the oldest must cost exactly one eviction"
    assert pinned[1]["content"] == _big_body(0)                       # pinned survives
    assert pinned[3]["content"].startswith(_TOOL_STUB_PREFIX)         # c1 still evicted
    assert pinned[5]["content"] == _big_body(2)                       # c2 stays in keep-last


# ---- self-describing stubs + the out-of-view note (2026-09-14) ----------------------------
# Live failure: a model composed from "notes it read earlier" that had been evicted. The stub
# gave it nothing to recognize, and nothing at the tail said what was out of view.


def test_stub_names_the_tool_and_its_first_argument():
    store = ContentStore()
    msgs = _exchange("c0", _big_body(0)) + _exchange("c1", _big_body(1))
    out, n = _evict_large_tool_results(msgs, store, keep_last=1)
    assert n == 1
    stub = out[1]["content"]
    assert stub.startswith(f"{_TOOL_STUB_PREFIX} — read_file /f/c0 — ~")
    assert stub.endswith(" to restore the full body]")
    assert store.get(_stub_handle(out)) == _big_body(0)  # the handle still redeems


def test_stub_hint_is_whitespace_collapsed_and_capped():
    store = ContentStore()
    cmd = "find . -name '*.py'\n  | xargs   wc -l " + "x" * 200
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "b0", "type": "function",
            "function": {"name": "bash_exec", "arguments": json.dumps({"command": cmd})}}]},
        {"role": "tool", "tool_call_id": "b0", "content": "y" * 20_000},
    ] + _exchange("c1", _big_body(1))
    out, _ = _evict_large_tool_results(msgs, store, keep_last=1)
    head = out[1]["content"].split(" — ~")[0]
    hint = head[len(f"{_TOOL_STUB_PREFIX} — bash_exec "):]
    assert "\n" not in hint and "  " not in hint
    assert len(hint) == _STUB_HINT_CHARS
    assert hint.startswith("find . -name '*.py' | xargs wc -l")


def test_stub_without_call_meta_still_restorable():
    # A tool result whose assistant call was compacted away: no name, no hint, same handle shape.
    store = ContentStore()
    msgs = [{"role": "tool", "tool_call_id": "orphan", "content": "z" * 20_000}]
    msgs += _exchange("c1", _big_body(1))
    out, n = _evict_large_tool_results(msgs, store, keep_last=1)
    assert n == 1
    assert out[0]["content"].startswith(f"{_TOOL_STUB_PREFIX} — ~")
    assert store.get(_stub_handle(out)) == "z" * 20_000


PICTURE = "art-20261231-141500-a1b2c3 — image/png · 1258412 bytes — picture at /state/artifacts/image/art-20261231-141500-a1b2c3.png"
REPORT = "art-20261231-142210-d4e5f6 — text/markdown · 24166 bytes — /state/artifacts/core/art-20261231-142210-d4e5f6.md"
LAST = " Restore or read a text one before relying on it.]"


def _entry(i: int) -> str:
    body = _big_body(i)
    return f"read_file /f/c{i} — ~{len(body) // 4} tokens — call tool_result_get('{_content_handle(body)}')"


def test_out_of_view_note_lists_every_stub_and_caps_by_window():
    store = ContentStore()
    msgs = _base_convo()  # five bulky results
    out, n = _evict_large_tool_results(msgs, store, keep_last=1)
    assert n == 4
    # A 100k window affords 1 % / 40 tokens = 25 entries: all four listed, none dropped.
    note = _out_of_view_note(store.stubbed, out, 100_000)
    assert note == f"[out of view: 4 stubbed earlier in this session — {'; '.join(map(_entry, range(4)))}.{LAST}"
    # A 4k window affords exactly one entry: the NEWEST is kept, the rest are counted.
    assert _out_of_view_note(store.stubbed, out, 4_000) == (
        f"[out of view: 4 stubbed earlier in this session — {_entry(3)}; +3 older.{LAST}")
    # Nothing evicted -> nothing said.
    assert _out_of_view_note({}, msgs, 100_000) == ""


def test_the_note_in_full_for_two_evicted_results_and_for_one_of_each_kind():
    store = ContentStore()
    out, _ = _evict_large_tool_results(_exchange("c0", _big_body(0)) + _exchange("c1", _big_body(1)), store, keep_last=0)
    assert _out_of_view_note(store.stubbed, out, 100_000) == (
        f"[out of view: 2 stubbed earlier in this session — {_entry(0)}; {_entry(1)}.{LAST}")
    assert _out_of_view_note({_entry(0): None, REPORT: None, PICTURE: None}, out, 100_000) == (
        f"[out of view: 3 stubbed earlier in this session — {_entry(0)}; {REPORT}; {PICTURE}.{LAST}")


def test_evicting_the_same_results_again_lists_each_once():
    store = ContentStore()
    msgs = _exchange("c0", _big_body(0)) + _exchange("c1", _big_body(1))
    for _ in range(3):
        _evict_large_tool_results(msgs, store, keep_last=0)
    assert store.stubbed == {_entry(0): None, _entry(1): None}


def test_an_artifact_is_listed_only_once_its_result_has_left_the_request():
    msgs = _exchange("c0", "short") + _exchange("c1", "short too")
    index = {PICTURE: "c0", REPORT: "c1"}
    assert _out_of_view_note(index, msgs, 100_000) == ""
    assert _out_of_view_note(index, msgs[2:], 100_000) == f"[out of view: 1 stubbed earlier in this session — {PICTURE}.]"
    # the call alone, without its result, does not show the stub
    assert PICTURE in _out_of_view_note(index, [msgs[0], *msgs[2:]], 100_000)


@pytest.mark.asyncio
async def test_a_compaction_that_takes_the_message_leaves_the_entry_in_the_note():
    store = ContentStore()
    msgs = _base_convo()
    store.stubbed[PICTURE] = "gone"  # the call whose exchange a compaction summarized
    cm = _evicting_cm(store, msgs)
    before, _ = await cm.build_messages(msgs)
    assert _entry(0) in before[-1]["content"] and PICTURE in before[-1]["content"]
    # c0's exchange is summarized too: no message holds its stub any more
    after, _ = await _evicting_cm(store, msgs, frac=0.30).build_messages([*msgs[:2], *msgs[4:]])
    assert _n_stubs(after) == 0
    assert _entry(0) in after[-1]["content"] and PICTURE in after[-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [6_000, 12_000, 24_000])
async def test_an_artifact_the_emergency_floor_drops_is_in_the_note_of_the_request_that_is_sent(window):
    store, tc = ContentStore(), TokenCounter()
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(12):
        store.stubbed[PICTURE.replace("a1b2c3", f"{i:06x}")] = f"c{i}"
        msgs += [{"role": "user", "content": f"draw {i} " + _PROSE * (window // 200)}, *_exchange(f"c{i}", f"[artifact {i}]")]
    cm = ContextManager(max_context_tokens=window, eviction_store=store, content_store=store, token_counter=tc)
    built, budget = await cm.build_messages(msgs)
    sent = {m["tool_call_id"] for m in built if m["role"] == "tool"}
    assert 0 < len(sent) < 12 and budget.usage_fraction <= 1.0
    body, _, note = built[-1]["content"].rpartition("\n\n")
    assert body == "[artifact 11]" and note == _out_of_view_note(store.stubbed, built, window)
    assert note.startswith(f"{_OUT_OF_VIEW_PREFIX} {12 - len(sent)} stubbed earlier")
    assert sum(_OUT_OF_VIEW_PREFIX in (m.get("content") or "") for m in built) == 1


def test_an_entry_listed_again_keeps_its_place_and_takes_the_new_call():
    store = ContentStore()
    store.list_stub(REPORT, "c0")
    store.list_stub(PICTURE, "c1")
    store.list_stub(REPORT)
    assert list(store.stubbed.items()) == [(REPORT, None), (PICTURE, "c1")]


def test_an_evicted_artifact_stub_is_listed_by_its_id_and_path():
    store = ContentStore()
    store.stubbed[REPORT] = "c0"
    store.stubbed[PICTURE] = "c1"
    msgs = _exchange("c0", "[artifact " + "x" * 9_000) + _exchange("c1", "short")
    out, n = _evict_large_tool_results(msgs, store, keep_last=0)
    assert n == 1 and (store.stubbed[REPORT], store.stubbed[PICTURE]) == (None, "c1")
    note = _out_of_view_note(store.stubbed, out, 100_000)
    assert REPORT in note and "tool_result_get('" in note and PICTURE not in note


@pytest.mark.parametrize("listed,ends", [
    ([PICTURE], ".png.]"),
    ([PICTURE, PICTURE.replace("a1b2c3", "ffffff")], ".png.]"),
    ([PICTURE.partition(" — picture")[0]], " bytes.]"),
    ([REPORT], f".md.{LAST}"),
    ([PICTURE, REPORT], f".md.{LAST}"),
    # a command that quotes a picture's entry is still a text result
    ([f"bash_exec echo {PICTURE[:60]} — ~5000 tokens — call tool_result_get('9f2c41d07ab3')"], f"').{LAST}"),
])
def test_the_last_sentence_is_for_a_text_one(listed, ends):
    assert _out_of_view_note(dict.fromkeys(listed), [], 100_000).endswith(ends)


def test_a_picture_only_window_with_an_older_text_entry_has_no_last_sentence():
    assert _out_of_view_note({_entry(0): None, PICTURE: None}, [], 4_000) == (
        f"[out of view: 2 stubbed earlier in this session — {PICTURE}; +1 older.]")


@pytest.mark.asyncio
async def test_reset_empties_the_index_and_the_next_request_has_no_note():
    store = ContentStore()
    msgs = _base_convo()
    await _evicting_cm(store, msgs).build_messages(msgs)
    assert store.stubbed
    store.reset()
    assert store.stubbed == {}
    fresh = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]
    built, _ = await _evicting_cm(store, fresh, frac=0.01).build_messages(fresh)
    assert _OUT_OF_VIEW_PREFIX not in built[-1]["content"]


@pytest.mark.asyncio
async def test_note_rides_on_the_last_request_message_and_never_on_history():
    store = ContentStore()
    msgs = _base_convo()
    cm = _evicting_cm(store, msgs)
    built, _ = await cm.build_messages(msgs)
    assert _n_stubs(built) > 0
    last = built[-1]
    assert last["role"] == "tool"
    body, _, note = last["content"].rpartition("\n\n")
    assert body == _big_body(4) and note.startswith(_OUT_OF_VIEW_PREFIX)
    assert sum(_OUT_OF_VIEW_PREFIX in (m.get("content") or "") for m in built) == 1
    # The caller's history is untouched: the session keeps the full bodies, no note.
    assert msgs[-1]["content"] == _big_body(4)
    assert all(_OUT_OF_VIEW_PREFIX not in (m.get("content") or "") for m in msgs)


@pytest.mark.asyncio
async def test_no_note_under_the_eviction_gate_or_on_an_assistant_tail():
    store = ContentStore()
    msgs = _base_convo()
    quiet, _ = await _evicting_cm(store, msgs, frac=0.30).build_messages(msgs)
    assert _n_stubs(quiet) == 0
    assert all(_OUT_OF_VIEW_PREFIX not in (m.get("content") or "") for m in quiet)
    # A trailing assistant message never gets the note — it would read as the model's words.
    tail = msgs + [{"role": "assistant", "content": "thinking aloud"}]
    built, _ = await _evicting_cm(store, tail).build_messages(tail)
    assert _n_stubs(built) > 0
    assert built[-1]["content"] == "thinking aloud"
    assert all(_OUT_OF_VIEW_PREFIX not in (m.get("content") or "") for m in built)


# ---------------------------------------------------------------------------
# #149: size-aware keep-last. Count-based protection shielded a whole burst of
# oversized results at once (221% utilization from inside the protected window);
# the protected tail is now budgeted newest-first and spills its oldest past the cap.
# ---------------------------------------------------------------------------


def test_protect_budget_spills_oversized_tail_oldest_first():
    store = ContentStore()
    msgs = []
    for i in range(3):
        msgs += _exchange(f"c{i}", "B" * 12_000)
    # Budget holds the newest (12k) plus one more (24k) but not all three (36k).
    out, n = _evict_large_tool_results(
        msgs, store, threshold_chars=8_000, keep_last=3, protect_budget_chars=25_000,
    )
    assert n == 1
    assert out[1]["content"].startswith(_TOOL_STUB_PREFIX)   # c0 (oldest) spilled
    assert out[3]["content"] == "B" * 12_000                 # c1 kept
    assert out[5]["content"] == "B" * 12_000                 # c2 (newest) kept


def test_protect_budget_none_keeps_window_size_blind():
    store = ContentStore()
    msgs = []
    for i in range(3):
        msgs += _exchange(f"c{i}", "B" * 12_000)
    out, n = _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=3)
    assert n == 0  # no budget passed: the pre-#149 count-only window


def test_protect_budget_newest_always_survives():
    store = ContentStore()
    msgs = _exchange("c0", "B" * 30_000)
    out, n = _evict_large_tool_results(
        msgs, store, threshold_chars=8_000, keep_last=3, protect_budget_chars=1_000,
    )
    assert n == 0
    assert out[1]["content"] == "B" * 30_000  # over budget alone, still shown once


def test_protect_budget_is_contiguous_no_cherry_picking():
    """An oversized middle member ends protection; an older, smaller one does not sneak
    back in past it — recency is the proxy, so protection is a contiguous tail."""
    store = ContentStore()
    msgs = (_exchange("old-small", "B" * 9_000)
            + _exchange("mid-huge", "B" * 40_000)
            + _exchange("new", "B" * 10_000))
    out, n = _evict_large_tool_results(
        msgs, store, threshold_chars=8_000, keep_last=3, protect_budget_chars=20_000,
    )
    assert n == 2  # mid-huge breaks the budget; old-small spills WITH it
    assert out[5]["content"] == "B" * 10_000                 # newest kept
    assert out[3]["content"].startswith(_TOOL_STUB_PREFIX)   # mid-huge spilled
    assert out[1]["content"].startswith(_TOOL_STUB_PREFIX)   # old-small spilled too


def test_protect_budget_spilled_pin_still_not_evicted():
    """#134 x #149: a pinned result spilled by the budget is still skipped by the pass —
    the pin outranks the spill (it costs budget but never re-evicts)."""
    store = ContentStore()
    msgs = []
    for i in range(3):
        msgs += _exchange(f"c{i}", "B" * 12_000)
    out, n = _evict_large_tool_results(
        msgs, store, threshold_chars=8_000, keep_last=3, protect_budget_chars=13_000,
        pinned_call_ids=frozenset({"c1"}),
    )
    assert n == 1
    assert out[1]["content"].startswith(_TOOL_STUB_PREFIX)   # c0 evicted
    assert out[3]["content"] == "B" * 12_000                 # c1 pinned, survives its spill
    assert out[5]["content"] == "B" * 12_000                 # c2 newest, survives


@pytest.mark.asyncio
async def test_build_messages_caps_protected_burst():
    """#149 end-to-end: a burst of oversized results inside the keep-last window is no
    longer shielded whole. build_messages derives the budget from the context window
    (25% x window x chars-per-token), so only the newest of three 12k-char bodies
    stays verbatim in an 8k-token window."""
    store = ContentStore()
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    for i in range(3):
        msgs += _exchange(f"c{i}", "B" * 12_000)
    cm = ContextManager(max_context_tokens=8_000, eviction_store=store)
    built, _ = await cm.build_messages(list(msgs), None)
    full = [m for m in built if m.get("role") == "tool"
            and not (m.get("content") or "").startswith(_TOOL_STUB_PREFIX)]
    assert len(full) == 1
    assert full[0]["content"].startswith("B" * 12_000)  # newest; out-of-view note may ride on it


async def test_bench_evicts_through_the_scenario_registrys_declarations():
    """The bench's ContextManager is built BEFORE its scenario registry (bench/runner.py), so its
    lookup is late-bound: it must answer from the registry the scenario actually runs with."""
    from localharness.bench import runner as bench_runner
    from localharness.bench.schema import LimitsSpec, ScenarioSpec, SuccessCriteria
    from localharness.core.events import BudgetSpec
    from localharness.tools.builtin import register_builtin_tools
    from localharness.tools.registry import ToolRegistry

    base = ToolRegistry()
    await register_builtin_tools(base, eviction_store=ContentStore())
    # the memory verbs reach a real root from the memory plugin; registered directly here
    from localharness.tools.builtin.memory_tools import MemoryGetTool, MemoryRememberTool, MemorySearchTool
    _mem = object()
    for _mt in (MemorySearchTool(_mem), MemoryGetTool(_mem), MemoryRememberTool(_mem)):
        await base.register(_mt, scope="global")
    scen = ScenarioSpec(
        name="origin-wiring", prompt="x", success_criteria=SuccessCriteria(rubric=["contains:X"]),
        budget=BudgetSpec(), limits=LimitsSpec(), tools_allowed=["bash_exec", "tool_result_get"],
        slice="train", category="tool_basics",
    )
    loop = await bench_runner._build_agent_loop(bus=None, llm_client=None, scenario=scen,
                                                base_registry=base)
    assert loop._ctx._eviction_store is not None, "premise: this scenario can restore, so it evicts"
    assert loop._ctx._result_origin("bash_exec") == "trusted"       # declared, and in the scenario
    assert loop._ctx._result_origin("memory_search") == "untrusted"  # not in the scenario: unknown


async def _agent_call_origin(reg, agent_id: str, body: str) -> str:
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": {
            "name": "agent", "arguments": json.dumps({"agent_id": agent_id, "task": "t"})}}]},
        {"role": "tool", "tool_call_id": "c0", "content": body},
    ]
    store = ContentStore()
    _evict_large_tool_results(msgs, store, threshold_chars=8_000, keep_last=0, result_origin=reg.result_origin)
    return store.origin(_content_handle(body))


async def _agent_registry():
    from localharness.tools.builtin.agent_tool import AgentTool
    from localharness.tools.registry import ToolRegistry

    async def runner(agent_id, task, **kw):
        return ""

    reg = ToolRegistry()
    await reg.register(AgentTool(agent_runner=runner), scope="global")
    reg.own("mcp-ctx", "mcp/ctx")
    return reg


async def test_server_agent_reply_evicts_as_untrusted():
    reg = await _agent_registry()
    for spelling in ("mcp-ctx", "mcp_ctx"):
        assert await _agent_call_origin(reg, spelling, spelling[:3] + "x" * 12_000 + spelling) == "untrusted"


async def test_trusted_agent_call_still_evicts_as_trusted():
    reg = await _agent_registry()
    assert await _agent_call_origin(reg, "explore", "y" * 12_000) == "trusted"
    assert reg.result_origin("agent", {"agent_id": "explore"}) == "trusted"
    assert reg.result_origin("agent", {"agent_id": "mcp-ctx"}) == "untrusted"
    assert reg.result_origin("agent") == "trusted"


# ---- what the file tools leave in the index ----


async def _session(bus, *calls):
    """(the history, the store, the context) after a session that made those calls of the real file tools."""
    store = ContentStore()
    registry = await file_tools(store)
    ctx = ContextManager(eviction_store=store, result_origin=registry.result_origin)
    loop = loop_of(bus, registry, calls, ctx=ctx)
    await loop.run_turn("go")
    return loop.resume_state()[0], store, ctx


async def test_a_loaded_document_is_listed_only_once_its_receipt_has_left_the_request(bus, tmp_path):
    path = (tmp_path / "notes.md").resolve()
    path.write_text("a line of notes\n" * 900)
    history, store, ctx = await _session(bus, ("load_document", {"path": str(path)}))
    [(entry, call)] = store.stubbed.items()
    assert call == "root-0" and not is_picture_entry(entry) and "tool_result_get" not in entry
    assert entry == (f"load_document {path} — ~{len(path.read_text()) // 4} tokens — "
                     f"chunk or cruncher on '{_content_handle(path.read_text())}'")
    ask = {"role": "user", "content": "and now?"}
    seen, _ = await ctx.build_messages([*history, ask])
    assert not any(_OUT_OF_VIEW_PREFIX in (m.get("content") or "") for m in seen)
    after, _ = await ctx.build_messages([ask])
    assert after[-1]["content"] == f"and now?\n\n[out of view: 1 stubbed earlier in this session — {entry}.{LAST}"


async def test_a_loaded_document_the_emergency_floor_drops_is_in_the_note_of_that_request(bus, tmp_path):
    path = (tmp_path / "notes.md").resolve()
    path.write_text("a line of notes\n" * 900)
    history, store, _ = await _session(bus, ("load_document", {"path": str(path)}))
    [entry] = store.stubbed
    small = ContextManager(max_context_tokens=4_500, eviction_store=store)
    built, budget = await small.build_messages([*history, {"role": "user", "content": _PROSE * 260}])
    assert not any(m["role"] == "tool" for m in built) and budget.usage_fraction <= 1.0
    assert entry in built[-1]["content"].rpartition("\n\n")[2]


async def test_two_reads_of_one_file_are_two_entries_each_with_its_lines(bus, tmp_path):
    path = (tmp_path / "notes.md").resolve()
    path.write_text("a line of notes\n" * 1_400)
    history, store, _ = await _session(
        bus, ("read", {"path": str(path), "limit": 600}), ("read", {"path": str(path), "offset": 601, "limit": 700}))
    out, n = _evict_large_tool_results(history, store, keep_last=0, only_stubbed=True)
    first, second = (m["content"] for m in history if m["role"] == "tool")
    entries = [f"read {str(path)[:_STUB_HINT_CHARS]} lines {lines} — ~{len(body) // 4} tokens — "
               f"call tool_result_get('{_content_handle(body)}')"
               for lines, body in (("1-600", first), ("601-1300", second))]
    assert n == 2 and list(store.stubbed) == entries
    assert _out_of_view_note(store.stubbed, out, 100_000) == (
        f"[out of view: 2 stubbed earlier in this session — {'; '.join(entries)}.{LAST}")


async def test_the_note_in_full_for_a_partial_read_a_written_body_and_a_picture(bus, tmp_path):
    data, report = (tmp_path / "sales.csv").resolve(), (tmp_path / "report.md").resolve()
    data.write_text("north,2026-01,1200\n" * 4_213)
    written = "A line of the report.\n" * 600
    ctx = (await _session(bus, ("read", {"path": str(data), "limit": 1_203}), ("write", {"path": str(report), "content": written}),
                          *[("write", {"path": str(tmp_path / f"{i}.md"), "content": written}) for i in range(3)],
                          *[("read", {"path": str(data), "offset": 2_000 + i, "limit": 1_203}) for i in range(3)]))
    history, store, manager = ctx
    store.stubbed.clear()
    store.list_stub(PICTURE)
    body = next(m["content"] for m in history if m["role"] == "tool")
    built, _ = await manager.build_messages([*history, {"role": "user", "content": "and now?"}])
    assert built[-1]["content"] == (
        f"and now?\n\n[out of view: 3 stubbed earlier in this session — {PICTURE}; "
        f"read {str(data)[:_STUB_HINT_CHARS]} lines 1-1203 — ~{len(body) // 4} tokens — call tool_result_get('{_content_handle(body)}'); "
        f"write {str(report)[:_STUB_HINT_CHARS]} — ~{len(written) // 4} tokens — call tool_result_get('{_content_handle(written)}').{LAST}")


@pytest.mark.parametrize("tool", ["read", "bash_exec"])
def test_a_result_with_no_stub_leaves_one_line_and_only_from_half_full(tool):
    store, body = ContentStore(), _big_body(0)
    msgs = _exchange("c0", body, tool=tool)
    assert _evict_large_tool_results(msgs, store, keep_last=0, only_stubbed=True, tools=("read", "chunk")) == (msgs, 0)
    assert store.stubbed == {}
    out, n = _evict_large_tool_results(msgs, store, keep_last=0, tools=("read", "chunk"))
    entry = f"{tool} /f/c0 — ~{len(body) // 4} tokens — call tool_result_get('{_content_handle(body)}')"
    assert n == 1 and out[1]["content"] == f"{_TOOL_STUB_PREFIX} — {entry} to restore the full body]"
