"""The stub core writes for a stored artifact, line by line, as the model and every front end get it."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import localharness.core.artifacts as artifacts
from localharness.agent.context import APPROX_CHARS_PER_TOKEN, ContentStore, ContextManager, _content_handle
from localharness.agent.gate_types import GateOutcome, GateSettings
from localharness.agent.loop import Session
from localharness.core.artifacts import (
    CallRecord, is_picture_entry, look_closer, peek, stated_type, stub_head, stub_tail)
from localharness.core.events import TYPES, ArtifactRef
from localharness.core.masking import Masker
from tests.conftest import FakeToolCall
from tests.unit.artifact_support import (
    PNG, WHEN, ActTool, file_tools, loop_of, observe, observed, registry_of, store)

ID = "art-20261231-141500-a1b2c3"
REPORT = "# Quarterly report\n\n## Summary\nSales rose in three of four regions.\n" + "A line of the body.\n" * 60 + (
    "## Open questions\nThe west figures for March are not in yet.\n")
TOOLS = ("agent", "chunk", "grep", "load_document", "read")
CLOSER = ("Look closer: read/grep that path; load_document(path), then chunk and "
          "agent('cruncher', task='<question>', grant_handles=['<handle>']).")


@pytest.fixture(autouse=True)
def _one_id(monkeypatch):
    monkeypatch.setattr(artifacts, "mint_artifact_id", lambda now=None: ID)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:8]


def _reports(state, text: str = REPORT, said: str = "Exported report.md."):
    data = text.encode()

    def act():
        store(state, "image", data, "text/markdown")
        return said

    return act


def _gate(**attributes):
    async def check(*_a, **_k):
        return GateOutcome(allowed=True)

    return SimpleNamespace(check=check, taint=None, run=None, **attributes)


async def test_a_pictures_whole_result(bus, tmp_path):
    def act():
        store(tmp_path)
        return "Image saved: 1024x1024, seed 42, 20 steps, 31.4s"

    event = await observe(bus, act, held=TOOLS)
    assert event.output == (
        f"[artifact {ID} — image/png · {len(PNG)} bytes · sha256 {_sha(PNG)} of the file]\n"
        "modified 2026-12-31 14:15 UTC\n"
        f"at {tmp_path / 'artifacts' / 'image' / ID}.png\n"
        "Image saved: 1024x1024, seed 42, 20 steps, 31.4s")


async def test_a_text_artifacts_whole_result(bus, tmp_path):
    event = await observe(bus, _reports(tmp_path), held=TOOLS)
    lines = event.output.split("\n")
    assert lines == [
        f"[artifact {ID} — text/markdown · {len(REPORT)} bytes · sha256 {_sha(REPORT.encode())} of the file]",
        "66 lines · modified 2026-12-31 14:15 UTC",
        f"at {tmp_path / 'artifacts' / 'image' / ID}.md",
        "summary (of the whole file):",
        f"first: {' '.join(REPORT.split())[:200]}",
        f"last: {' '.join(REPORT.split())[-200:]}",
        CLOSER,
        "Exported report.md."]
    assert lines[4].startswith("first: # Quarterly report ## Summary Sales rose")
    assert lines[5].endswith("The west figures for March are not in yet.")


async def test_the_event_and_the_next_request_carry_the_same_stub(bus, tmp_path):
    registry = await registry_of(ActTool("draw", _reports(tmp_path)), held=TOOLS)
    loop = loop_of(bus, registry, ("draw",))
    await loop.run_turn("go")
    [message] = [m for m in loop.resume_state()[0] if m["role"] == "tool"]
    assert message["content"] == observed(bus).output


def _without_a_summary(output: str) -> bool:
    return "summary (" not in output and "first:" not in output and "Quarterly" not in output


async def test_an_agent_without_read_is_shown_no_summary(bus, tmp_path):
    event = await observe(bus, _reports(tmp_path), held=("grep",))
    assert _without_a_summary(event.output)
    assert "66 lines · modified" in event.output and "Look closer: grep that path." in event.output


async def test_a_path_on_the_secret_list_has_no_summary(bus, tmp_path):
    event = await observe(bus, _reports(tmp_path / ".env.d"), held=TOOLS,
                          gate=_gate(settings=GateSettings(secret_paths_workspace=(".env.*",))))
    assert _without_a_summary(event.output) and f"at {tmp_path / '.env.d' / 'artifacts'}" in event.output


async def test_a_gate_with_no_settings_gives_no_summary(bus, tmp_path):
    assert _without_a_summary((await observe(bus, _reports(tmp_path), held=TOOLS, gate=_gate())).output)


async def test_a_gate_with_settings_gives_the_summary(bus, tmp_path):
    event = await observe(bus, _reports(tmp_path), held=TOOLS, gate=_gate(settings=GateSettings()))
    assert "summary (of the whole file):" in event.output


async def test_a_known_value_across_the_cut_stays_masked(bus, tmp_path):
    value = "swordfish-parade-1937"
    masker = Masker()
    masker.add_file(str(tmp_path / ".env"), f"API_KEY={value}\n")
    text = "x" * 188 + f" API_KEY={value}\nthe end\n"
    registry = await registry_of(ActTool("draw", _reports(tmp_path, text)), held=TOOLS)
    registry.set_masker(masker)
    await loop_of(bus, registry, ("draw",)).run_turn("go")
    output = observed(bus).output
    [first] = [line for line in output.split("\n") if line.startswith("first: ")]
    assert len(first) == len("first: ") + 200
    assert "swordfish" not in output and first.endswith("API_KEY=[ma")


SPLIT = ["swordfish\x1b[0m-parade-1937", "sword\u200bfish-parade-1937", "swordfish-par\0ade-1937"]


async def _masked_output(bus, tmp_path, data: bytes, said: str = "Exported.") -> str:
    masker = Masker()
    masker.add_file(str(tmp_path / ".env"), "API_KEY=swordfish-parade-1937\n")

    def act():
        store(tmp_path, "image", data, "text/markdown")
        return said

    registry = await registry_of(ActTool("draw", act), held=TOOLS)
    registry.set_masker(masker)
    await loop_of(bus, registry, ("draw",)).run_turn("go")
    return observed(bus).output


@pytest.mark.parametrize("data", [
    *(f"API_KEY={value} end\n".encode() for value in SPLIT),
    "API_KEY=swordfish-parade-1937 end\n".encode("utf-16"),
    "API_KEY=swordfish-parade-1937 end\n".encode("utf-16-le"),
], ids=["escape", "zero-width", "nul", "utf-16", "utf-16-no-mark"])
async def test_a_known_value_split_by_characters_nobody_sees_stays_masked_in_the_summary(bus, tmp_path, data):
    output = await _masked_output(bus, tmp_path, data)
    assert "parade" not in output and output.count("API_KEY=[masked API_KEY, 21 chars] end") == 2


@pytest.mark.parametrize("value", SPLIT, ids=["escape", "zero-width", "nul"])
async def test_a_known_value_split_by_characters_nobody_sees_stays_masked_in_the_tools_own_words(bus, tmp_path, value):
    output = await _masked_output(bus, tmp_path, b"a line\n", f"Saved with\nAPI_KEY={value} end")
    assert output.endswith("\nSaved with API_KEY=[masked API_KEY, 21 chars] end")


async def test_a_key_block_split_by_characters_nobody_sees_is_folded_and_the_note_stays_one_line(bus, tmp_path):
    key = "-----BEG\u200bIN X KEY-----\n" + "abcdefghijkl\n" * 5 + "-----END X KEY-----"
    output = await _masked_output(bus, tmp_path, key.encode(), key)
    assert "abcdefghijkl" not in output
    assert output.split("\n")[-1] == "-----BEGIN X KEY----- [masked, 5 lines] -----END X KEY-----"


async def test_the_line_count_is_the_files_own_when_the_masker_folds_a_block(bus, tmp_path):
    key = "-----BEGIN X KEY-----\n" + "abcdefghijkl\n" * 5 + "-----END X KEY-----\n"
    registry = await registry_of(ActTool("draw", _reports(tmp_path, key)), held=TOOLS)
    registry.set_masker(Masker())
    await loop_of(bus, registry, ("draw",)).run_turn("go")
    output = observed(bus).output
    assert "\n7 lines · modified" in output and "abcdefghijkl" not in output


AGENT = "agent('cruncher', task='<question>', grant_handles=['<handle>'])"


@pytest.mark.parametrize("missing,line", [
    ((), CLOSER),
    (("read",), f"Look closer: grep that path; load_document(path), then chunk and {AGENT}."),
    (("grep",), f"Look closer: read that path; load_document(path), then chunk and {AGENT}."),
    (("read", "grep"), f"Look closer: load_document(path), then chunk and {AGENT}."),
    (("load_document",), "Look closer: read/grep that path."),
    (("chunk",), f"Look closer: read/grep that path; load_document(path), then {AGENT}."),
    (("agent",), "Look closer: read/grep that path; load_document(path), then chunk."),
    (("chunk", "agent"), "Look closer: read/grep that path; load_document(path)."),
    (("read", "grep", "load_document"), ""),
    (TOOLS, ""),
])
def test_look_closer_offers_what_the_agent_holds(missing, line):
    assert look_closer({*TOOLS, "write"} - {*missing}) == line


async def test_an_agent_that_holds_none_of_them_has_no_such_line(bus, tmp_path):
    output = (await observe(bus, _reports(tmp_path))).output
    assert "Look closer" not in output and output.endswith(f"{ID}.md\nExported report.md.")


@pytest.mark.parametrize("mime,data", [("image/png", PNG), ("text/markdown", REPORT.encode())])
async def test_a_file_gone_before_the_stub_leaves_the_tools_text_and_the_tag(bus, tmp_path, mime, data):
    made = []

    def act():
        made.append(store(tmp_path, "image", data, mime))
        made[0][1].unlink()
        return "Saved.\nTwo lines."

    event = await observe(bus, act, held=TOOLS)
    assert event.output == "Saved.\nTwo lines." and event.artifact == made[0][0] and event.error is None


@pytest.mark.skipif(os.name == "nt", reason="an open that refuses a link is POSIX only")
async def test_a_text_file_swapped_for_a_link_is_not_read_through_it(bus, tmp_path):
    private = tmp_path / "private.txt"
    private.write_text("nothing to see here\n")

    def act():
        _, path = store(tmp_path, "image", REPORT.encode(), "text/markdown")
        path.unlink()
        path.symlink_to(private)
        return "Saved."

    assert (await observe(bus, act, held=TOOLS)).output == "Saved."


@pytest.mark.parametrize("path", [None, Path("/state/artifacts/image/x")])
@pytest.mark.parametrize("mime", TYPES)
def test_an_entry_is_a_pictures_when_what_it_names_is_a_picture(mime, path):
    ref = ArtifactRef(plugin="image", kind=TYPES[mime][0], id=ID, mime=mime, size=4, digest="0" * 64)
    entry = stub_head(ref, path)[1]
    assert is_picture_entry(entry) == (ref.kind == "image")
    # an evicted result that quotes the entry is text
    assert not is_picture_entry(stub_head(prefix="[tool result evicted", what=f"bash_exec echo {entry}", handle="9f2c")[1])


def test_peek_is_two_clean_lines():
    assert peek("a\n\x1b[2Jb\tc" + " d" * 2000) == (("a b c" + " d" * 200)[:200], ("d " * 100 + "d")[-200:])
    assert peek("") == ("", "")


def test_the_facts_of_a_file_are_not_made_without_a_masker(tmp_path):
    with pytest.raises(TypeError, match="mask"):
        stub_tail(tmp_path, "API_KEY=swordfish-parade-1937", "the whole file")


def test_a_path_is_shown_with_its_control_characters_escaped(tmp_path):
    odd = tmp_path / "a\nb"
    try:
        odd.write_text("x")
    except OSError:
        pytest.skip("this filesystem takes no such name")
    os.utime(odd, (WHEN, WHEN))
    assert stub_tail(odd, None, None, str) == ["modified 2026-12-31 14:15 UTC", f"at {tmp_path / 'a'}\\x0ab"]


RID = "9f2c41d07ab3"
CRUNCH = f"agent('cruncher', task='<question>', grant_handles=['{RID}'])"


@pytest.mark.parametrize("missing,line", [
    ((), f"Look closer: read/grep that path; chunk('{RID}'); {CRUNCH}."),
    (("read",), f"Look closer: grep that path; chunk('{RID}'); {CRUNCH}."),
    (("grep",), f"Look closer: read that path; chunk('{RID}'); {CRUNCH}."),
    (("chunk",), f"Look closer: read/grep that path; {CRUNCH}."),
    (("agent",), f"Look closer: read/grep that path; chunk('{RID}')."),
    (("read", "grep", "chunk"), f"Look closer: {CRUNCH}."),
    (("read", "grep", "chunk", "agent"), ""),
])
def test_look_closer_with_a_handle_offers_what_the_agent_holds(missing, line):
    assert look_closer({*TOOLS} - {*missing}, RID) == line


@pytest.mark.parametrize("name,said", [
    ("a.md", "text/markdown"), ("a.CSV", "text/csv"), ("a.jpeg", "image/jpeg"), ("a.json", "application/json"),
    ("a.rs", "file"), ("a.nosuchsuffix", "file"), ("Makefile", "file"), ("a.json.gz", "file")])
def test_the_type_a_stub_states(name, said):
    assert stated_type(Path(name)) == said


@pytest.mark.parametrize("guessed,said", [
    ("text/vnd.graphviz", "file"), ("text/x-python", "text/x-python"), ("application/x-yaml", "application/x-yaml"),
    ("application/yaml", "application/yaml"), ("application/toml", "application/toml"), ("application/sql", "application/sql"),
    ("application/vnd.api+json", "file"), ("application/pdf", "file"), ("image/gif", "file"), (None, "file")])
def test_a_type_core_does_not_store_is_stated_only_when_it_is_text(monkeypatch, guessed, said):
    monkeypatch.setattr(artifacts.mimetypes, "guess_type", lambda name: (guessed, None))
    assert stated_type(Path("a.other")) == said


def _file(path: Path, data: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    os.utime(path, (WHEN, WHEN))
    return path.resolve()


async def _run(bus, *calls, gate=None, masker=None, held=("agent", "grep"), wire=lambda registry: None, **context):
    """The loop after those calls of the real file tools, and its content store."""
    content = ContentStore()
    registry = await file_tools(content, held)
    if masker is not None:
        registry.set_masker(masker)
        content.adopt_mask(registry.mask)
    wire(registry)
    loop = loop_of(bus, registry, calls, gate=gate, ctx=ContextManager(
        eviction_store=content, result_origin=registry.result_origin, **context))
    await loop.run_turn("go")
    return loop, content


async def _loaded(bus, path: Path, **kw) -> tuple[str, ContentStore]:
    _, content = await _run(bus, ("load_document", {"path": str(path)}), **kw)
    return observed(bus).output, content


def _receipt(body: str) -> list[str]:
    rid = _content_handle(body)
    return [f"[document loaded — {len(body)} chars retained as handle '{rid}' (not shown inline; too large for the window)]",
            "To analyze it, delegate to the cruncher: agent('cruncher', task='<your question about the document>', "
            f"grant_handles=['{rid}'])."]


async def test_a_loaded_documents_whole_result(bus, tmp_path):
    path = _file(tmp_path / "report.md", REPORT)
    output, content = await _loaded(bus, path)
    rid = _content_handle(REPORT)
    assert output.split("\n") == [
        *_receipt(REPORT),
        f"text/markdown · {len(REPORT)} bytes · 66 lines · modified 2026-12-31 14:15 UTC · sha1 {rid} of the text loaded",
        f"at {path}",
        "summary (of the whole file):",
        f"first: {' '.join(REPORT.split())[:200]}",
        f"last: {' '.join(REPORT.split())[-200:]}",
        f"Look closer: read/grep that path; chunk('{rid}')."]
    assert output.count("cruncher'") == 1
    assert content.stubbed == {
        f"load_document {path} — ~{len(REPORT) // APPROX_CHARS_PER_TOKEN} tokens — chunk or cruncher on '{rid}'": "root-0"}


async def test_the_next_request_carries_what_the_event_of_a_load_does(bus, tmp_path):
    loop, _ = await _run(bus, ("load_document", {"path": str(_file(tmp_path / "report.md", REPORT))}))
    assert [m["content"] for m in loop._llm.sent[-1] if m["role"] == "tool"] == [observed(bus).output]


def _facts_only(output: str) -> bool:
    return _without_a_summary(output) and "66 lines · modified" in output and "Look closer: " in output


SECRET = pytest.mark.parametrize("folder,settings", [
    (".env.d", lambda path: GateSettings(secret_paths_workspace=(".env.*",))),
    ("keys", lambda path: GateSettings(secret_paths_home=(str(path.parent),))),
], ids=["a-secret-name-outside-the-project", "a-secret-folder"])


@SECRET
async def test_a_secret_document_has_facts_and_no_words(bus, tmp_path, folder, settings):
    path = _file(tmp_path / folder / "report.md", REPORT)
    output, _ = await _loaded(bus, path, gate=_gate(settings=settings(path)))
    assert _facts_only(output) and f"\nat {path}\n" in output


async def test_a_document_loaded_through_a_gate_with_no_settings_has_no_words(bus, tmp_path):
    output, _ = await _loaded(bus, _file(tmp_path / "report.md", REPORT), gate=_gate())
    assert _facts_only(output)


async def _dispatched(bus, name: str, path: Path, **kw):
    """What one dispatch gives a loop that has no gate at all: (result, record, store)."""
    loop, content = await _run(bus, **kw)
    loop._gate = None
    record = CallRecord()
    result = await loop._dispatch_tool(
        Session(agent_id="root", session_id="s", messages=[], resolved_tool_names=list(TOOLS)),
        FakeToolCall(id="c", name=name, arguments={"path": str(path)}), record)
    return result, record, content


async def test_a_document_loaded_with_no_gate_has_no_words(bus, tmp_path):
    result, _, _ = await _dispatched(bus, "load_document", _file(tmp_path / "report.md", REPORT))
    assert _facts_only(result.output)


VALUE = "swordfish-parade-1937"


def _masker(tmp_path: Path) -> Masker:
    masker = Masker()
    masker.add_file(str(tmp_path / ".env"), f"API_KEY={VALUE}\n")
    return masker


@pytest.mark.parametrize("value", [VALUE, "sword\u200bfish-parade-1937"], ids=["plain", "zero-width"])
async def test_a_known_value_across_the_cut_of_a_loaded_document_stays_masked(bus, tmp_path, value):
    path = _file(tmp_path / "a.md", "x" * 188 + f" API_KEY={value}\n" + "a line\n" * 60)
    output, _ = await _loaded(bus, path, masker=_masker(tmp_path))
    [first] = [line for line in output.split("\n") if line.startswith("first: ")]
    assert "fish" not in output and "parade" not in output and first.endswith("API_KEY=[ma")


async def test_a_crlf_document_counts_the_files_bytes_and_the_texts_lines(bus, tmp_path):
    output, _ = await _loaded(bus, _file(tmp_path / "a.csv", "region,total\r\nnorth,1\r\nsouth,2\r\n"))
    assert "\ntext/csv · 32 bytes · 3 lines · modified" in output
    assert f"sha1 {_content_handle('region,total' + chr(10) + 'north,1' + chr(10) + 'south,2' + chr(10))} of" in output


async def test_a_loaded_picture_has_only_its_facts_and_its_path(bus, tmp_path):
    path = _file(tmp_path / "a.png", PNG)
    output, content = await _loaded(bus, path)
    body = PNG.decode("utf-8", "replace").replace("\r\n", "\n")
    assert output.split("\n") == [
        *_receipt(body),
        f"image/png · {len(PNG)} bytes · modified 2026-12-31 14:15 UTC · sha1 {_content_handle(body)} of the text loaded",
        f"at {path}"]
    assert [*content.stubbed.values()] == ["root-0"]


async def test_a_loaded_documents_path_is_shown_with_its_control_characters_escaped(bus, tmp_path):
    try:
        path = _file(tmp_path / "a\x1b[2Jb\u200bc" / "r.md", REPORT)
    except OSError:
        pytest.skip("this filesystem takes no such name")
    output, content = await _loaded(bus, path)
    shown = f"{tmp_path.resolve()}{os.sep}a\\x1b[2Jb\\u200bc{os.sep}r.md"
    assert f"\nat {shown}\n" in output and [e.split(" — ")[0] for e in content.stubbed] == [f"load_document {shown}"]
    assert "\x1b" not in output and "\u200b" not in output


async def test_a_document_gone_before_the_stub_leaves_the_receipt_and_lists_nothing(bus, tmp_path, monkeypatch):
    path = _file(tmp_path / "report.md", REPORT)
    put = ContentStore.put
    monkeypatch.setattr(ContentStore, "put", lambda self, body, **kw: (path.unlink(), put(self, body, **kw))[1])
    output, content = await _loaded(bus, path)
    assert output == "\n".join(_receipt(REPORT)) and content.stubbed == {}
