"""The stub core writes for a stored artifact, line by line, as the model and every front end get it."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall

import localharness.agent.context as context
import localharness.core.artifacts as artifacts
from localharness.agent.context import (
    _STUB_HINT_CHARS, _TOOL_STUB_PREFIX, APPROX_CHARS_PER_TOKEN, ContentStore, ContextManager, TokenCounter, _content_handle,
    _evict_large_tool_results)
from localharness.agent.gate_types import GateOutcome, GateSettings
from localharness.agent.loop import Session
from localharness.config.models import AgentConfig
from localharness.core.artifacts import (
    CallRecord, is_picture_entry, look_closer, part_shown, peek, stated_type, stub_head, stub_tail)
from localharness.core.events import TYPES, Action, ArtifactRef
from localharness.core.masking import Masker
from localharness.core.types import result_digest
from localharness.tools.base import ToolResult
from localharness.tools.builtin.cruncher_exec import UntrustedHandleError, bind_clean_origin_bodies
from localharness.tools.builtin.read_tool import ReadTool, unnumbered
from localharness.tools.builtin.tool_result_get_tool import ToolResultGetTool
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


@pytest.mark.skipif(os.name == "nt", reason="making a link needs a privilege on Windows")
@pytest.mark.parametrize("name,more", [("load_document", {}), ("read", {}), ("write", {"content": REPORT})])
async def test_a_secret_name_that_is_a_link_to_a_plain_one_has_facts_and_no_words(bus, tmp_path, monkeypatch, name, more):
    path = _file(tmp_path / "notes.md", REPORT)
    (tmp_path / ".env").symlink_to(path)
    monkeypatch.chdir(tmp_path)
    gate = _gate(settings=GateSettings(secret_paths_workspace=(".env",)))
    for typed in (".env", str(tmp_path / ".env")):
        loop, _ = await _run(bus, (name, {"path": typed, **more}), gate=gate)
        stub = _stamp(loop)["stub"] if name != "load_document" else _results(loop.resume_state()[0])[0].split("\n")[1:]
        assert f"at {path}" in stub and "66 lines" in stub[1] and "Quarterly" not in "".join(stub)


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


async def test_a_loaded_document_and_a_read_of_it_count_the_files_own_lines_when_the_masker_folds_a_block(bus, tmp_path):
    path = _file(tmp_path / "a.md", "a line\n" * 100 + "-----BEGIN X KEY-----\n" + "abcdefghijkl\n" * 25 + "-----END X KEY-----\n")
    output, _ = await _loaded(bus, path, masker=Masker())
    loop, _ = await _run(bus, ("read", {"path": str(path)}), masker=Masker())
    assert " bytes · 127 lines · modified" in output and " bytes · 127 lines · modified" in _stamp(loop)["stub"][1]
    assert "abcdefghijkl" not in output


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


DOWNLOADED = Path(".localharness", "downloads")


@pytest.mark.parametrize("folder", [Path("notes"), DOWNLOADED], ids=["a-file-of-the-project", "a-saved-page"])
async def test_a_receipt_that_quotes_the_document_is_never_a_trusted_handle(bus, tmp_path, folder):
    path = _file(tmp_path / folder / "report.md", REPORT)
    loop, content = await _run(bus, ("load_document", {"path": str(path)}), masker=Masker())
    history, receipt = loop.resume_state()[0], observed(bus).output
    assert "first: # Quarterly report" in receipt
    _, _, [handed_on] = loop._turn_evidence(Session(agent_id="root", session_id="s", messages=history))
    _, evicted = _evict_large_tool_results(history, content, threshold_chars=500, keep_last=0,
                                           result_origin=loop._tools.result_origin)
    saved = folder == DOWNLOADED
    assert evicted == 1 and content.source(_content_handle(receipt)) == (str(path) if saved else None)
    for handle in (handed_on, _content_handle(receipt)):
        assert "first: # Quarterly report" in content.get(handle)
        with pytest.raises(UntrustedHandleError):
            bind_clean_origin_bodies(content, [handle])
    assert content.origin(_content_handle(REPORT)) == ("untrusted" if saved else "trusted")


async def test_a_saved_page_the_turn_read_is_handed_on_untrusted_and_a_project_file_is_not(bus, tmp_path):
    paths = [_file(tmp_path / folder / "report.md", REPORT) for folder in (Path("notes"), DOWNLOADED)]
    loop, content = await _run(bus, *(("read", {"path": str(path)}) for path in paths), masker=Masker())
    _, _, handles = loop._turn_evidence(Session(agent_id="root", session_id="s", messages=loop.resume_state()[0]))
    assert [*map(content.origin, handles)] == ["trusted", "untrusted"]


ROWS = [f"north,2026-01,{i:05d}" for i in range(4213)]
SALES = "region,month,total\n" + "\n".join(ROWS[1:]) + "\n"
CLOSER_OF = "Look closer: read/grep that path; chunk('{0}'); agent('cruncher', task='<question>', grant_handles=['{0}'])."


def _reads(folder: Path, n: int = 4, text: str = SALES, **arguments) -> list[tuple[str, dict]]:
    return [("read", {"path": str(_file(folder / f"sales{i}.csv", text)), **arguments}) for i in range(n)]


async def _packed(loop, *, held=None, full: float = 0.1) -> list[dict]:
    """The request the loop's context builds from its history when `full` of the window is used."""
    history = loop.resume_state()[0]
    schemas = [s for s in loop._tools.get_tools_for_agent("root", "", loop._config.tools).values()
               if held is None or s.name in held]
    loop._ctx.max_context_tokens = int(TokenCounter().estimate_messages(history) / full)
    return (await loop._ctx.build_messages(history, schemas))[0]


def _results(messages: list[dict]) -> list[str]:
    return [m["content"].partition("\n\n[out of view:")[0] for m in messages if m["role"] == "tool"]


def _stamp(loop, i: int = 0) -> dict:
    return [m for m in loop.resume_state()[0] if m["role"] == "tool"][i]["_lh"]["outcome"]


def _stubbed(content: str) -> bool:
    return content.startswith(_TOOL_STUB_PREFIX)


def _shown(path: Path) -> str:
    return str(path)[:_STUB_HINT_CHARS]


async def test_a_big_read_past_the_newest_three_is_its_stub_in_the_request_and_whole_in_history(bus, tmp_path):
    loop, content = await _run(bus, *_reads(tmp_path, limit=1203), max_context_tokens=1_000_000)
    path, held = (tmp_path / "sales0.csv").resolve(), _results(loop.resume_state()[0])
    body = "\n".join(f"{i}\t{line}" for i, line in enumerate(SALES.split("\n")[:1203], 1))
    assert held == [body] * 4
    first, *rest = _results(loop._llm.sent[-1])
    rid, shown = _content_handle(body), " ".join(SALES.split("\n")[:1203])
    entry = f"read {_shown(path)} lines 1-1203 — ~{len(body) // 4} tokens — call tool_result_get('{rid}')"
    assert first.split("\n") == [
        f"[tool result evicted — {entry} to restore the full body]",
        f"text/csv · {len(SALES)} bytes · 4213 lines · modified 2026-12-31 14:15 UTC · sha1 {rid} of the text read",
        f"at {path}",
        "summary (of lines 1-1203 only):",
        f"first: {shown[:200]}",
        f"last: {shown[-200:]}",
        CLOSER_OF.format(rid)]
    assert rest == [body] * 3 and content.get(rid) == body and content.stubbed == {entry: None}
    assert not any(map(_stubbed, _results(loop._llm.sent[-2])))


LONG = "x" * 9_000
FOLDED = "a line\n" * 100 + "-----BEGIN X KEY-----\n" + "abcdefghijkl\n" * 5 + "-----END X KEY-----\n"


@pytest.mark.parametrize("text,arguments,cap,part,first,last", [
    (SALES[:9_000], {}, 50_000, "", "region,month,total north", None),
    (SALES, {"limit": 500}, 50_000, "lines 1-500", "region,month,total north", ROWS[499]),
    (SALES, {"offset": 4000}, 50_000, "lines 4000-4213", ROWS[3999], ROWS[4212]),
    (SALES, {}, 9_000, "lines 1-", "region,month,total north", None),
    (f"a\n{LONG}\nb\n", {"offset": 2}, 5_000, "the start of line 2", "x" * 200, "x" * 200),
    (SALES[:9_000], {"limit": 99_999}, 50_000, "", "region,month,total north", None),
    (SALES, {"limit": 99_999}, 9_000, "lines 1-", "region,month,total north", None),
    (f"{LONG}\nb\n", {"limit": 99_999}, 5_000, "the start of line 1", "x" * 200, "x" * 200),
    (FOLDED, {}, 50_000, "", "a line a line", "-----BEGIN X KEY----- [masked, 6 lines] -----END X KEY-----"),
], ids=["whole", "limit", "offset", "page", "long-line", "moved-whole", "moved-page", "moved-long-line", "folded-key"])
async def test_what_a_reads_stub_says_it_covers(bus, tmp_path, text, arguments, cap, part, first, last):
    loop, _ = await _run(bus, *_reads(tmp_path, 1, text, **arguments), masker=Masker(),
                         wire=lambda registry: registry.set_result_size_cap(cap))
    got, facts, _, cover, *words = _stamp(loop)["stub"]
    assert f" · {len(text.splitlines())} lines · " in facts
    assert got.startswith(part) and bool(got) == bool(part)
    assert cover == f"summary (of {got + ' only' if got else 'the whole file'}):"
    if part == "lines 1-":
        shown = int(got.removeprefix(part))
        assert 100 < shown < 4213 and words[1].endswith(text.split("\n")[shown - 1])
    assert words[0].startswith(f"first: {first}") and (last is None or words[1].endswith(last))
    assert "moved from" not in "".join(words) and "\t" not in "".join(words) and "[line" not in "".join(words)


@pytest.mark.parametrize("lines", [["x" * 3_000, "b", "c"], ["y" * 800, "z" * 3_000, "c"], ["y" * 800, "2" * 150, "c"]],
                         ids=["a-long-first-line", "a-long-second-line", "a-short-second-line"])
async def test_a_line_shown_in_part_is_never_called_whole_wherever_the_registry_cuts(tmp_path, lines):
    registry = await file_tools(ContentStore())
    await registry.register(ReadTool(lambda: 1_000), scope="agent", agent_id="root")
    path, covers = _file(tmp_path / "a.txt", "\n".join(lines) + "\n"), set()
    tools = AgentConfig(name="root", role="r").tools
    for cap in range(700, 1_300):
        registry.set_result_size_cap(cap)
        text, cover = unnumbered(await registry.dispatch("read", {"path": str(path), "limit": 99_999}, "root", "", tools))
        shown = text.splitlines()
        if cover.startswith("the start of line 1"):
            assert lines[0].startswith(shown[0]) and len(shown) == 1
        elif cover == "the whole file":
            assert shown == lines
        else:
            assert cover == f"lines 1-{len(shown)} only" and shown == lines[:len(shown)]
        covers.add(cover)
    assert "the start of line 1 only" in covers and (len(lines[0]) == 3_000 or "lines 1-1 only" in covers)


@pytest.mark.parametrize("cut,cover", [
    ("", "the start of line 1 only"), ("[lin", "the start of line 1 only"), ("[line 1 of", "the start of line 1 only"),
    ("[lines 1", "lines 1-1 only"), ("2", "lines 1-1 only")])
def test_one_line_left_by_a_cut_is_whole_only_when_the_next_row_had_begun(cut, cover):
    result = ToolResult(output=f"[limit moved from 9 to 5, its limit]\n1\tabc\n{cut}\n... [output cut: 99 chars total — head kept] ...",
                        truncated=True, metadata={"total_lines": 3, "lines_returned": 1})
    assert unnumbered(result) == ("abc\n", cover)


@pytest.mark.parametrize("cover,part", [
    ("the whole file", ""), ("lines 1-1203 only", "lines 1-1203"), ("the start of line 7 only", "the start of line 7")])
def test_the_first_line_names_the_part_the_summary_covers(cover, part):
    assert part_shown(cover) == part


async def test_a_read_of_500_characters_has_no_stub_and_a_longer_one_changes_only_the_stamp(bus, tmp_path):
    loop, _ = await _run(bus, *_reads(tmp_path, 1, "x" * 498), *_reads(tmp_path / "b", 1, "x" * 499))
    assert "stub" not in _stamp(loop) and _stamp(loop, 1)["stub"]
    for i, text in enumerate(["1\t" + "x" * 498, "1\t" + "x" * 499]):
        assert _results(loop.resume_state()[0])[i] == text and _stamp(loop, i)["result"] == result_digest(text)


@SECRET
async def test_a_secret_file_that_was_read_has_facts_and_no_words(bus, tmp_path, folder, settings):
    path = _file(tmp_path / folder / "report.md", REPORT)
    loop, _ = await _run(bus, ("read", {"path": str(path)}), gate=_gate(settings=settings(path)))
    assert len(_stamp(loop)["stub"]) == 3 and _stamp(loop)["stub"][2] == f"at {path}"


async def test_a_file_read_with_no_gate_settings_has_no_words(bus, tmp_path):
    path = _file(tmp_path / "report.md", REPORT)
    loop, _ = await _run(bus, ("read", {"path": str(path)}), gate=_gate())
    _, record, _ = await _dispatched(bus, "read", path)
    assert _stamp(loop)["stub"] == record.stub and len(record.stub) == 3


@pytest.mark.parametrize("value", [VALUE, "sword\u200bfish-parade-1937"], ids=["plain", "zero-width"])
async def test_a_known_value_across_the_cut_of_a_read_stays_masked(bus, tmp_path, value):
    path = _file(tmp_path / "a.md", "x" * 188 + f" API_KEY={value}\n" + "a line\n" * 100)
    loop, _ = await _run(bus, ("read", {"path": str(path)}), masker=_masker(tmp_path))
    assert _stamp(loop)["stub"][4].endswith("API_KEY=[ma") and "parade" not in str(_stamp(loop)["stub"])


async def test_a_read_through_an_editor_states_what_the_editor_gave(bus, tmp_path):
    path, buffer = _file(tmp_path / "sales.csv", "stale\n" * 9), "région,total\n" + "north,1\n" * 200

    async def hook(target):
        path.unlink()  # a `stat` after this would fail
        return buffer

    def wire(registry):
        next(t for t in registry.global_tools() if t.info().name == "read").file_read_hook = hook

    loop, _ = await _run(bus, ("read", {"path": str(path)}), wire=wire)
    part, facts, *_ = _stamp(loop)["stub"]
    assert part == "" and facts == f"text/csv · {len(buffer.encode())} bytes · 201 lines · sha1 {{handle}}, of the text read"
    history = loop.resume_state()[0]
    out, n = _evict_large_tool_results(history, loop._ctx._content_store, threshold_chars=600, keep_last=0)
    [stub] = _results(out)
    rid = _content_handle(_results(history)[0])
    assert n == 1 and stub.split("\n")[1] == f"text/csv · {len(buffer.encode())} bytes · 201 lines · sha1 {rid}, of the text read"


async def test_a_file_gone_before_the_stub_is_made_leaves_the_rest_of_the_stamp(bus, tmp_path, monkeypatch):
    path = _file(tmp_path / "a.csv", SALES[:9_000])
    run = ReadTool._execute

    async def then_gone(self, **kw):
        result = await run(self, **kw)
        path.unlink()
        return result

    monkeypatch.setattr(ReadTool, "_execute", then_gone)
    loop, _ = await _run(bus, ("read", {"path": str(path)}))
    assert _stamp(loop)["ok"] is True and {*_stamp(loop)} == {"call", "ok", "denied", "staged", "result"}


async def test_another_servers_tool_named_read_gets_no_stub(bus):
    registry = await registry_of(ActTool("read", lambda: "1\t" + "x" * 9_000), plugin=None)
    loop = loop_of(bus, registry, ("read",))
    await loop.run_turn("go")
    assert _stamp(loop)["ok"] is True and "stub" not in _stamp(loop)


async def test_look_closer_names_only_the_tools_of_that_request(bus, tmp_path):
    loop, _ = await _run(bus, *_reads(tmp_path))
    rid = _content_handle(_results(loop.resume_state()[0])[0])
    for held, said in [(None, CLOSER_OF.format(rid)), (("read", "chunk"), f"Look closer: read that path; chunk('{rid}').")]:
        assert _results(await _packed(loop, held=held))[0].split("\n")[-1] == said
    assert "Look closer" not in _results(await _packed(loop, held=("write",)))[0]


async def test_a_single_step_stamps_a_read_as_a_turn_does(bus, tmp_path):
    call = _reads(tmp_path, 1)[0]
    loop, _ = await _run(bus, call)
    registry = await file_tools(ContentStore())
    session = Session(agent_id="root", session_id="s", messages=[{"role": "user", "content": "go"}])
    await loop_of(bus, registry, (call,)).step(session)
    assert session.messages[-1]["_lh"]["outcome"] == _stamp(loop)


# ---- when a read gives way ----


def _shells(n: int) -> list[tuple[str, dict]]:
    return [("bash_exec", {})] * n


async def _with_shell(bus, *calls, **kw):
    outputs = iter(range(100))
    content = ContentStore()
    registry = await file_tools(content)
    await registry.register(ActTool("bash_exec", lambda: f"run {next(outputs)}\n" + "s" * 9_000), scope="global")
    loop = loop_of(bus, registry, calls, ctx=ContextManager(
        max_context_tokens=1_000_000, eviction_store=content, result_origin=registry.result_origin, **kw))
    await loop.run_turn("go")
    return loop, content


async def test_under_half_full_a_read_gives_way_and_a_shell_output_does_not(bus, tmp_path):
    loop, content = await _with_shell(bus, *_shells(1), *_reads(tmp_path, 1), *_shells(3))
    assert [*map(_stubbed, _results(await _packed(loop)))] == [False, True, False, False, False]
    assert len(content.stubbed) == 1
    assert _results(await _packed(loop, full=0.55))[0].count("\n") == 0  # today's one line


async def test_under_half_full_the_newest_three_stay_whole_however_much_of_the_window_they_take(bus, tmp_path):
    loop, _ = await _run(bus, *_reads(tmp_path, text=("x" * 200 + "\n") * 240))
    assert [*map(_stubbed, _results(await _packed(loop, full=0.4)))] == [True, False, False, False]
    assert [*map(_stubbed, _results(await _packed(loop, full=0.55)))] == [True, True, True, False]


async def test_the_same_read_again_stays_whole_under_half_full_and_the_next_page_does_not(bus, tmp_path):
    [(_, again)] = _reads(tmp_path, 1)
    calls = [("read", {**again, "limit": 900}), ("read", {**again, "limit": 900}),
             ("read", {**again, "offset": 901, "limit": 900})]
    loop, _ = await _with_shell(bus, *calls, *_shells(3))
    history = _results(loop.resume_state()[0])
    under = _results(await _packed(loop))
    assert [*map(_stubbed, under[:3])] == [True, False, True] and under[1] == history[1]
    assert all(map(_stubbed, _results(await _packed(loop, full=0.55))[:3]))


@pytest.mark.parametrize("only_stubbed", [True, False])
async def test_a_stub_no_shorter_than_the_text_replaces_nothing(bus, tmp_path, only_stubbed):
    loop, content = await _run(bus, *_reads(tmp_path, 1, "x" * 600))
    history = loop.resume_state()[0]
    assert _evict_large_tool_results(history, content, threshold_chars=500, keep_last=0, only_stubbed=only_stubbed) == (history, 0)
    assert _stamp(loop)["stub"] and content.stubbed == {}


async def test_the_pass_reads_no_disk(bus, tmp_path):
    loop, _ = await _run(bus, *_reads(tmp_path))
    before = await _packed(loop)
    for path in tmp_path.glob("*.csv"):
        path.unlink()
    assert await _packed(loop) == before and _stubbed(_results(before)[0])


async def test_a_stubbed_read_keeps_its_stamp_and_its_origin(bus, tmp_path):
    loop, content = await _run(bus, *_reads(tmp_path))
    loop._conversation = [{**m, "_lh": {"outcome": {**m["_lh"]["outcome"], "outside": m["tool_call_id"] == "root-0"}}}
                          if m["role"] == "tool" else m for m in loop._conversation]
    stamps = [m["_lh"] for m in loop.resume_state()[0] if m["role"] == "tool"]
    rid = _content_handle(_results(loop.resume_state()[0])[0])
    packed = await _packed(loop)
    assert [m["_lh"] for m in packed if m["role"] == "tool"] == stamps and content.origin(rid) == "untrusted"


async def test_a_read_enters_the_store_as_its_tool_declares(bus, tmp_path):
    _, content = await _run(bus, *_reads(tmp_path), max_context_tokens=1_000_000)
    [entry] = content.stubbed
    assert content.origin(entry.split("('")[1].split("')")[0]) == "trusted"


async def test_with_eviction_off_every_read_stays_whole(bus, tmp_path):
    loop, content = await _run(bus, *_reads(tmp_path), tool_evict_enabled=False)
    for full in (0.1, 0.55):
        assert not any(map(_stubbed, _results(await _packed(loop, full=full)))) and content.stubbed == {}


async def test_a_big_edit_result_keeps_the_one_line_it_has_today(bus, tmp_path):
    path = _file(tmp_path / "a.txt", SALES)
    old, new = SALES[:9_000], SALES[:9_000].replace("north", "south")
    loop, _ = await _with_shell(bus, ("read", {"path": str(path)}),
                                ("edit", {"path": str(path), "old_string": old, "new_string": new}), *_shells(3),
                                tool_evict_threshold_chars=600)
    size = len(_results(loop.resume_state()[0])[1])
    assert size > 600, "premise: the diff is big"
    assert _results(await _packed(loop))[1] == _results(loop.resume_state()[0])[1]
    assert _results(await _packed(loop, full=0.55))[1].startswith(f"{_TOOL_STUB_PREFIX} — edit {_shown(path)} — ~{size // 4} tokens")
    assert "\n" not in _results(await _packed(loop, full=0.55))[1]


async def test_a_reads_path_is_shown_with_its_control_characters_escaped(bus, tmp_path, monkeypatch):
    try:
        path = _file(tmp_path / "a\x1b[2Jb\u200bc.csv", SALES)
    except OSError:
        pytest.skip("this filesystem takes no such name")
    monkeypatch.chdir(tmp_path)
    loop, content = await _run(bus, ("read", {"path": path.name}), *_reads(tmp_path / "b", 3), max_context_tokens=1_000_000)
    stub = _results(loop._llm.sent[-1])[0]
    [entry] = content.stubbed
    assert stub.startswith(f"{_TOOL_STUB_PREFIX} — read a\\x1b[2Jb\\u200bc.csv") and entry.startswith("read a\\x1b[2Jb\\u200bc.csv")
    assert not {"\x1b", "\u200b"} & {*stub, *entry}


async def test_a_reads_stub_names_the_path_whatever_argument_comes_first(bus, tmp_path):
    [(_, arguments), *later] = _reads(tmp_path)
    loop, content = await _run(bus, ("read", {"why": "see the totals", **arguments}), *later, max_context_tokens=1_000_000)
    [entry] = content.stubbed
    assert entry.startswith(f"read {_shown(Path(arguments['path']))} lines 1-")
    assert _results(loop._llm.sent[-1])[0].startswith(f"{_TOOL_STUB_PREFIX} — {entry} to restore")


# ---- a big body the task wrote ----

BIG = "# Quarterly report\n\n## Summary\nSales rose in three of four regions.\n" + "A line of the body.\n" * 600 + (
    "## Open questions\nThe west figures for March are not in yet.\n")
WORDS = " ".join(BIG.split())
WRITTEN = "[written body evicted"
NOTE = "This text was written to the file; do not write it again."


def _writes(folder: Path, n: int = 4, text: str = BIG, name: str = "report{}.md", **more) -> list[tuple[str, dict]]:
    folder.mkdir(exist_ok=True)
    return [("write", {"path": str(folder.resolve() / name.format(i)), "content": text, **more}) for i in range(n)]


def _arguments(messages: list[dict]) -> list[dict]:
    calls = [call if isinstance(call, dict) else call.model_dump() for m in messages for call in m.get("tool_calls") or ()]
    return [json.loads(call["function"]["arguments"]) for call in calls]


def _swapped(messages: list[dict]) -> list[bool]:
    return [any(isinstance(v, str) and v.startswith(WRITTEN) for v in arguments.values()) for arguments in _arguments(messages)]


def _modified(path: Path) -> str:
    return f"modified {datetime.fromtimestamp(path.stat().st_mtime, timezone.utc):%Y-%m-%d %H:%M} UTC"


@pytest.mark.parametrize("masker", [None, Masker()], ids=["calls-kept-as-objects", "calls-kept-as-dicts"])
async def test_a_big_body_past_the_newest_three_is_its_stub_in_the_request_and_whole_in_history(bus, tmp_path, masker):
    calls = _writes(tmp_path, purpose="Save the report")
    loop, content = await _run(bus, *calls, masker=masker, max_context_tokens=1_000_000)
    path, rid = Path(calls[0][1]["path"]), _content_handle(BIG)
    entry = f"write {_shown(path)} — ~{len(BIG) // 4} tokens — call tool_result_get('{rid}')"
    first, *rest = _arguments(loop._llm.sent[-1])
    assert first.pop("content").split("\n") == [
        f"{WRITTEN} — {entry} to restore the full body]",
        f"text/markdown · {path.stat().st_size} bytes · 606 lines · {_modified(path)} · sha1 {rid} of the body written",
        f"at {path}",
        "summary (of the whole file):",
        f"first: {WORDS[:200]}",
        f"last: {WORDS[-200:]}",
        f"{NOTE} {CLOSER_OF.format(rid)}"]
    assert first == {"path": str(path), "purpose": "Save the report"}
    assert rest == [arguments for _, arguments in calls[1:]]
    assert content.stubbed == {entry: None}
    assert _arguments(loop._llm.sent[-2]) == [arguments for _, arguments in calls[:3]]

    history = loop.resume_state()[0]
    assert _arguments(history) == [arguments for _, arguments in calls]
    assert {type(call) for m in history for call in m.get("tool_calls") or ()} == {
        ChatCompletionMessageToolCall if masker is None else dict}
    actions = [e.tool_params["content"] for e in bus.history(event_types=[Action]) if e.action_type == "tool_call"]
    assert actions == [BIG] * 4


@pytest.mark.parametrize("name", ["a.md", "it's [a] \"b\".md", "a\nb.md", "b — ~5 tokens — c.md", "n" * 200, "[masked API_KEY, 21 chars]"])
async def test_the_first_line_of_every_written_stub_is_what_is_refused(bus, name):
    call = {"id": "c", "type": "function", "function": {"name": "write", "arguments": json.dumps({"path": name, "content": BIG})}}
    history = [{"role": "assistant", "content": "", "tool_calls": [call]},
               {"role": "tool", "tool_call_id": "c", "content": "ok", "_lh": {"outcome": {"ok": True, "stub": ["", "file · 1 bytes"]}}}]
    head = _arguments(context._evict_written_bodies(history, ContentStore(), keep_last=0))[0]["content"].split("\n")[0]
    assert artifacts.WRITTEN_STUB_RE.fullmatch(head)


async def test_a_written_body_comes_back_by_its_handle_and_is_never_trusted(bus, tmp_path):
    _, content = await _run(bus, *_writes(tmp_path), max_context_tokens=1_000_000)
    rid = _content_handle(BIG)
    assert (await ToolResultGetTool(content).run(id=rid)).output == BIG and content.origin(rid) == "untrusted"
    with pytest.raises(UntrustedHandleError):
        bind_clean_origin_bodies(content, [rid])


async def _rewritten(bus, path: Path, call: tuple[str, dict], key: str, **kw) -> list[str]:
    """The lines that stand for that call's big `key` once nothing protects it."""
    loop, content = await _run(bus, call, **kw)
    out = context._evict_written_bodies(loop.resume_state()[0], content, threshold_chars=600, keep_last=0, tools=TOOLS)
    return _arguments(out)[0][key].split("\n")


async def test_an_edits_and_an_appends_stub_count_the_whole_file_and_summarise_the_new_text(bus, tmp_path):
    path = _file(tmp_path / "a.md", "one\ntwo\nthree\n")
    for call, key, cover, lines in [
        (("edit", {"path": str(path), "old_string": "two\n", "new_string": BIG}), "new_string", "the new text only", 608),
        (("write", {"path": str(path), "content": BIG, "mode": "append"}), "content", "the appended text only", 1214),
    ]:
        head, facts, at, covers, first, last, _ = await _rewritten(bus, path, call, key)
        assert head.startswith(f"{WRITTEN} — {call[0]} {_shown(path)} — ~{len(BIG) // 4} tokens")
        assert facts.startswith(f"text/markdown · {path.stat().st_size} bytes · {lines} lines · modified")
        assert (at, covers) == (f"at {path}", f"summary (of {cover}):")
        assert (first, last) == (f"first: {WORDS[:200]}", f"last: {WORDS[-200:]}")


@pytest.mark.parametrize("key", ["purpose", "content"])
async def test_a_written_stub_names_the_path_whatever_argument_comes_first(bus, tmp_path, key):
    path = tmp_path.resolve() / "a.md"
    arguments = {"purpose": "Save it", "content": BIG, "path": str(path)}
    ordered = {key: arguments.pop(key), **arguments}
    [head, *_] = await _rewritten(bus, path, ("write", ordered), "content")
    assert head.startswith(f"{WRITTEN} — write {_shown(path)} — ~")


async def test_a_long_path_is_cut_on_the_first_line_and_whole_on_the_line_that_says_where(bus, tmp_path):
    path = tmp_path.resolve() / ("a folder with a long name " * 4).strip() / "a.md"
    head, _, at, *_ = await _rewritten(bus, path, ("write", {"path": str(path), "content": BIG}), "content")
    assert head.startswith(f"{WRITTEN} — write {str(path)[:80]} — ~") and at == f"at {path}"


async def test_a_written_stubs_path_is_shown_with_its_control_characters_escaped(bus, tmp_path, monkeypatch):
    try:
        _file(tmp_path / "a\x1b[2Jb\u200bc.md", "x")
    except OSError:
        pytest.skip("this filesystem takes no such name")
    monkeypatch.chdir(tmp_path)
    call = ("write", {"path": "a\x1b[2Jb\u200bc.md", "content": BIG})
    loop, content = await _run(bus, call, *_writes(tmp_path / "b", 3), max_context_tokens=1_000_000)
    stub, [entry] = _arguments(loop._llm.sent[-1])[0]["content"], content.stubbed
    assert stub.startswith(f"{WRITTEN} — write a\\x1b[2Jb\\u200bc.md — ~") and entry.startswith("write a\\x1b[2Jb\\u200bc.md — ~")
    assert stub.split("\n")[2] == f"at {tmp_path.resolve()}{os.sep}a\\x1b[2Jb\\u200bc.md"
    assert not {"\x1b", "\u200b"} & {*stub, *entry}


async def test_a_known_value_in_a_written_path_stays_masked(bus, tmp_path):
    path = tmp_path / f"API_KEY={VALUE}" / "a.md"
    lines = await _rewritten(bus, path, ("write", {"path": str(path), "content": BIG}), "content", masker=_masker(tmp_path))
    assert path.exists() and lines[2].startswith("at ") and "[masked API_KEY" in lines[2] and VALUE not in "\n".join(lines)


MASKED = "API_KEY=[masked API_KEY, 21 chars]"


@pytest.mark.parametrize("value", [VALUE, "sw\u00f8rdfish-parade-1937"], ids=["plain", "escaped-in-json"])
@pytest.mark.parametrize("name,more", [("load_document", {}), ("read", {}), ("write", {"content": BIG})])
async def test_a_known_value_in_a_path_is_masked_in_the_index_as_on_the_line_that_says_where(
        bus, tmp_path, monkeypatch, name, more, value):
    masker = Masker()
    masker.add_file(str(tmp_path / ".env"), f"API_KEY={value}\n")
    _file(tmp_path / f"API_KEY={value}" / "a.md", BIG)
    monkeypatch.chdir(tmp_path)
    call = (name, {"path": f"API_KEY={value}/a.md", **more})
    later = [] if name == "load_document" else (_writes if more else _reads)(tmp_path / "b", 3)
    loop, content = await _run(bus, call, *later, masker=masker, max_context_tokens=1_000_000)
    text = observed(bus).output if name == "load_document" else (
        _arguments(loop._llm.sent[-1])[0]["content"] if more else _results(loop._llm.sent[-1])[0])
    [at] = [line for line in text.split("\n") if line.startswith("at ")]
    [entry] = content.stubbed
    assert at.endswith(f"{MASKED}{os.sep}a.md") and entry.startswith(f"{name} ") and f"{MASKED}{os.sep}a.md" in entry.replace("/", os.sep)
    assert "parade" not in text + entry


@pytest.mark.parametrize("mime,data", [("image/png", PNG), ("text/markdown", REPORT.encode())], ids=["picture", "text"])
async def test_a_known_value_in_an_artifacts_path_is_masked_in_the_index_as_on_the_line_that_says_where(bus, tmp_path, mime, data):
    registry = await registry_of(
        ActTool("draw", lambda: store(tmp_path / f"API_KEY={VALUE}", "image", data, mime) and "Saved."), held=TOOLS)
    registry.set_masker(_masker(tmp_path))
    loop = loop_of(bus, registry, ("draw",))
    await loop.run_turn("go")
    [entry] = loop._ctx._content_store.stubbed
    assert MASKED in entry and MASKED in observed(bus).output and VALUE not in entry + observed(bus).output


async def test_a_body_written_to_a_pictures_name_has_only_its_facts_its_path_and_the_sentence(bus, tmp_path):
    path, rid = tmp_path.resolve() / "a.png", _content_handle(BIG)
    lines = await _rewritten(bus, path, ("write", {"path": str(path), "content": BIG}), "content")
    assert lines[1:] == [
        f"image/png · {path.stat().st_size} bytes · {_modified(path)} · sha1 {rid} of the body written", f"at {path}", NOTE]


async def test_a_body_written_through_an_editor_is_counted_itself_and_no_disk_is_read(bus, tmp_path):
    path, rid = _file(tmp_path / "a.md", "stale\n" * 9), _content_handle(BIG)

    async def saved(target, text=None):
        path.unlink(missing_ok=True)  # a `stat` after this would fail
        return "stale"

    def wire(registry):
        tool = next(t for t in registry.global_tools() if t.info().name == "write")
        tool.file_read_hook = tool.file_write_hook = saved

    lines = await _rewritten(bus, path, ("write", {"path": str(path), "content": BIG}), "content", wire=wire)
    assert lines[1:4] == [f"text/markdown · {len(BIG)} bytes · 606 lines · sha1 {rid}, of the body written",
                          f"at {path}", "summary (of the whole file):"]


@SECRET
async def test_a_secret_file_that_was_written_has_facts_and_no_words(bus, tmp_path, folder, settings):
    path = tmp_path.resolve() / folder / "report.md"
    loop, _ = await _run(bus, ("write", {"path": str(path), "content": BIG}), gate=_gate(settings=settings(path)))
    assert len(_stamp(loop)["stub"]) == 3 and _stamp(loop)["stub"][2] == f"at {path}"


async def test_a_file_written_with_no_gate_settings_has_no_words(bus, tmp_path):
    loop, _ = await _run(bus, *_writes(tmp_path, 1), gate=_gate())
    assert len(_stamp(loop)["stub"]) == 3


@pytest.mark.parametrize("value", [VALUE, "sword\u200bfish-parade-1937"], ids=["plain", "zero-width"])
async def test_a_known_value_across_the_cut_of_a_written_body_stays_masked(bus, tmp_path, value):
    text = "x" * 188 + f" API_KEY={value}\n" + "a line\n" * 1_300
    loop, _ = await _run(bus, *_writes(tmp_path, text=text), masker=_masker(tmp_path), max_context_tokens=1_000_000)
    stub = _arguments(loop._llm.sent[-1])[0]["content"]
    assert stub.startswith(WRITTEN) and stub.split("\n")[4].endswith("API_KEY=[ma") and "parade" not in stub


async def _denying(*_a, **_k):
    return GateOutcome(allowed=False, reason="not here")


@pytest.mark.parametrize("calls,kw", [
    (lambda folder: [("write", {"path": str(folder), "content": f"{BIG}{i}"}) for i in range(4)], {}),
    (_writes, {"gate": SimpleNamespace(check=_denying, taint=None, run=None, settings=GateSettings())}),
    (lambda folder: _writes(folder, text=BIG[:7_900]), {}),
    (_writes, {"tool_evict_enabled": False}),
], ids=["failed", "denied", "small", "eviction-off"])
async def test_a_body_that_was_not_written_or_is_small_stays_whole_and_is_not_listed(bus, tmp_path, calls, kw):
    calls = calls(tmp_path)
    loop, content = await _run(bus, *calls, max_context_tokens=1_000_000, **kw)
    assert _arguments(loop._llm.sent[-1]) == [arguments for _, arguments in calls] and content.stubbed == {}


@pytest.mark.parametrize("said,swapped", [("On it.", True), ("<tool_call>x</tool_call>", False), ("<function=write>x</function>", False)])
async def test_a_call_written_in_the_assistants_own_text_keeps_its_body(bus, tmp_path, said, swapped):
    loop, content = await _run(bus, *_writes(tmp_path))
    content.stubbed.clear()
    loop._conversation = [{**m, "content": said} if m["role"] == "assistant" and m.get("tool_calls") else m for m in loop._conversation]
    assert _swapped(await _packed(loop)) == [swapped, False, False, False] and bool(content.stubbed) == swapped


async def test_a_written_stub_no_shorter_than_the_body_replaces_nothing(bus, tmp_path):
    loop, content = await _run(bus, *_writes(tmp_path, 1, "x" * 600))
    history = loop.resume_state()[0]
    assert _stamp(loop)["stub"]
    assert context._evict_written_bodies(history, content, threshold_chars=500, keep_last=0) == history and content.stubbed == {}


async def test_only_the_old_big_one_of_two_calls_in_one_message_changes(bus, tmp_path):
    small, big = _writes(tmp_path / "a", 1, "a small one\n")[0], _writes(tmp_path / "b", 1)[0]
    later = _writes(tmp_path / "c", 3)
    loop, _ = await _run(bus, [small, big], *later, max_context_tokens=1_000_000)
    assert _swapped(loop._llm.sent[-1]) == [False, True, False, False, False]
    assert _arguments(loop._llm.sent[-1])[0] == small[1]


async def test_a_call_whose_stamp_does_not_say_it_succeeded_keeps_its_body(bus, tmp_path):
    loop, content = await _run(bus, *_writes(tmp_path, 1))
    call, answer = history = [m for m in loop.resume_state()[0] if m["role"] == "tool" or m.get("tool_calls")]
    failed = [call, {**answer, "_lh": {"outcome": {**answer["_lh"]["outcome"], "ok": False}}}]
    assert _swapped(context._evict_written_bodies(history, content, keep_last=0)) == [True]
    assert context._evict_written_bodies(failed, content, keep_last=0) == failed


async def test_a_call_is_judged_by_the_answer_right_after_it_when_ids_repeat(bus, tmp_path):
    failed = ("write", {"path": str(tmp_path), "content": BIG})
    loop, content = await _run(bus, failed, *_writes(tmp_path, 1), failed)
    history = [{**m, **({"tool_call_id": "one"} if m["role"] == "tool" else {}),
                **({"tool_calls": [{**m["tool_calls"][0].model_dump(), "id": "one"}]} if m.get("tool_calls") else {})}
               for m in loop.resume_state()[0]]
    assert _swapped(context._evict_written_bodies(history, content, keep_last=0)) == [False, True, False]


async def test_a_call_with_half_a_character_in_another_argument_can_still_be_sent(bus, tmp_path):
    loop, _ = await _run(bus, *_writes(tmp_path, purpose="Save \ud83d é"), max_context_tokens=1_000_000)
    [raw, *_] = [c["function"]["arguments"] for m in loop._llm.sent[-1] for c in m.get("tool_calls") or () if isinstance(c, dict)]
    assert "é" in raw and raw.encode() and json.loads(raw)["purpose"] == "Save \ud83d é"


@pytest.mark.parametrize("full", [0.1, 0.55])
async def test_the_written_pass_runs_at_any_fill_and_reads_no_disk(bus, tmp_path, full):
    loop, _ = await _run(bus, *_writes(tmp_path))
    before = await _packed(loop, full=full)
    for path in tmp_path.glob("*.md"):
        path.unlink()
    assert _swapped(before) == [True, False, False, False] and _arguments(await _packed(loop, full=full)) == _arguments(before)


async def test_a_write_answers_as_it_did_and_only_a_body_over_500_characters_is_in_the_stamp(bus, tmp_path):
    [(_, small)], [(_, big)] = _writes(tmp_path, 1, "x" * 500), _writes(tmp_path / "b", 1, "x" * 501)
    loop, _ = await _run(bus, ("write", small), ("write", big))
    assert "stub" not in _stamp(loop) and _stamp(loop, 1)["stub"]
    assert _results(loop.resume_state()[0]) == [f"Created {small['path']} (500 bytes)", f"Created {big['path']} (501 bytes)"]


async def test_another_servers_tool_named_write_gets_no_stub(bus):
    registry = await registry_of(ActTool("write", lambda: "ok"), plugin=None)
    loop = loop_of(bus, registry, (("write", {"path": "a", "content": BIG}),))
    await loop.run_turn("go")
    assert _stamp(loop)["ok"] is True and "stub" not in _stamp(loop)
