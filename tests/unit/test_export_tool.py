"""`export`: one call stores a copy of a project file for the person, and each refusal says its sentence and writes nothing."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

import localharness.core.artifacts as artifacts
import localharness.core.masking as masking
import localharness.tools.builtin.export_tool as export_tool
from localharness.agent.gate import PermissionGate, tool_meta_from_schema
from localharness.agent.gate_types import Decision, GateSettings, Verdict
from localharness.agent.subagent import _config_child_allowed, builtin_toolset
from localharness.agent.verdict import derive_boundary, evaluate
from localharness.channels.acp import acp_kind_for_group
from localharness.cli.repl import OrchestratorREPL
from localharness.config.grants import GrantStore
from localharness.config.models import AgentConfig
from localharness.core.artifacts import CallRecord, recording
from localharness.core.masking import Masker
from localharness.core.run_folder import RunFolder
from localharness.tools.builtin.agent_tool import BUILTIN_AGENT_NAMES
from localharness.tools.builtin.export_tool import ExportTool
from localharness.tools.registry import ToolRegistry
from localharness.tools.secret_files import read_secret
from tests.unit.artifact_support import PNG, links, loop_of, observed, registry_of
from tests.unit.test_narrowed_root_tool_list import _call, _lookup, _root, _shown
from tests.unit.test_project_agent_held_to_machine import _theirs, _yours
from tests.unit.test_start_root_agent_fail_closed import ROOT, session_home
from tests.unit.test_workspace_state_landing import _drive

DESCRIPTION = (
    "Export a file so the person gets its original bytes to open or download. Call it when the person "
    "asked for that file or report: a report or export they asked you to make, or a file they ask you "
    "to send, share, or download. Do not call it for any other file. It takes .png, .jpg, .jpeg, .webp, "
    ".txt, .csv, and .md files inside the project folder. The copy does not change when the file "
    "changes: export again after an edit.")
MISSING = "Not exported: there is no file at {full}."
NO_PROJECT = ("Not exported: this session has no project folder; tell the person the path is {full} and that exporting "
              "needs localharness started inside a project folder.")
OUTSIDE = ("Not exported: {full} is a temporary file or outside the project folder {boundary}; if you wrote it, write it "
           "in the project (not in a temporary folder) and export that; otherwise tell the person where it is.")
NOT_A_FILE = "Not exported: {full} is a folder or not a regular file; export the files they asked for, one at a time."
KIND = ("Not exported: {full} is not a kind that can be exported (.png, .jpg, .jpeg, .webp, .txt, .csv, and .md); "
        "tell the person where it is, and do not rename it to export it.")
BYTES = ("Not exported: {full} is named as {mime} but its bytes are not; if its real type is PNG, JPEG, or WebP give it "
         "that suffix, else tell the person where it is.")
TOO_BIG = "Not exported: {full} is larger than 64.0 MB; tell the person where it is, and do not pack or split it to export it."
SECRET = "Not exported: {full} is a secret file; tell the person, and do not copy, rename, or pack it to export it."
GIT = "Not exported: {full} is in a .git folder; tell the person, and do not copy, rename, or pack it to export it."
OWN = ("Not exported: {full} is one of the harness's own files; if it is a stored artifact the person already has it, so "
       "for a new version export the file it was made from; otherwise tell the person where it is.")
UNCHECKED = ("Not exported: {full} could not be checked for secrets; tell the person, and do not copy, rename, or pack it "
             "to export it.")
MASKED = ("Not exported: {full} holds a value the harness masks as secret; tell the person, and do not copy, rename, or "
          "pack it to export it.")
FAILED = "Not exported: {full} could not be read or written ({error}); tell the person where it is."
NOTE = "Exported {full}. To change it, edit that file and export again."

KEY = "sk-live-abcdef123456"
ZIP = b"PK\x03\x04" + bytes(26)
ROWS = [("a.png", PNG), ("a.jpg", b"\xff\xd8\xff" + bytes(16)), ("a.jpeg", b"\xff\xd8\xff" + bytes(16)),
        ("a.webp", b"RIFF" + bytes(4) + b"WEBP"), ("a.txt", b"notes"), ("a.csv", b"id,total\n1,2\n"), ("a.CSV", b"id\n"),
        ("a.md", b"# Parser report\n")]

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits; Windows access control is an ACL")


@pytest.fixture
def ws(tmp_path, monkeypatch):
    home = (tmp_path / "home").resolve()
    (home / ".localharness").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCALHARNESS_DIR", str(home / ".localharness"))
    (home / "proj" / ".localharness").mkdir(parents=True)
    return home / "proj"


@pytest.fixture
def run(ws):
    folder = RunFolder(ws / ".localharness" / "run" / "0123456789ab")
    for name in ("scratch", "t", "state"):
        (folder.path / name).mkdir(parents=True)
    return folder


def held(*, config: tuple[str, ...] = (), **files: str) -> Masker:
    masker = Masker(read=read_secret)
    masker.add_config(config)
    for path, text in files.items():
        masker.add_file(path, text)
    return masker


def session(ws: Path, *, masker: Masker | None | str = "one", settings: GateSettings | None = None, **gate) -> ExportTool:
    """The tool of a session in `ws` whose state is in the project's own folder."""
    gate = PermissionGate(**{"boundary": ws, "workspace": ws, "grants": GrantStore(ws.parent / "grants.yaml"),
                             "settings": settings, **gate})
    return ExportTool(held() if masker == "one" else masker, ws / ".localharness", lambda: gate)


def put(path: Path, data: bytes | str = "notes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    return path


def stored(ws: Path) -> set[Path]:
    return {p for p in ws.parent.rglob("*") if "artifacts" in p.relative_to(ws.parent).parts}


async def refused(tool: ExportTool, ws: Path, path: Path | str, sentence: str, **facts: object) -> None:
    before = stored(ws)
    result = await tool.run(path=str(path))
    said = sentence.format(**{"full": path, "boundary": ws, **facts})
    assert (result.error, result.success, result.output) == (said, False, "")
    assert stored(ws) == before


async def exported(tool: ExportTool, ws: Path, path: Path | str, full: Path | None = None) -> Path:
    """The stored copy, once the call has said so and its bytes are the file's own."""
    before = stored(ws)
    full = full or Path(path)
    result = await tool.run(path=str(path))
    assert (result.error, result.success, result.output) == (None, True, NOTE.format(full=full))
    [copy] = [p for p in stored(ws) - before if p.is_file()]
    assert copy.parent == ws / ".localharness" / "artifacts" / "core"
    assert copy.read_bytes() == full.read_bytes()
    return copy


# ------------------------------------------------------------------ really inside the project

async def test_a_missing_file_is_refused_and_exported_once_written(ws):
    path, tool = ws / "report.md", session(ws)
    await refused(tool, ws, path, MISSING)
    await exported(tool, ws, put(path))


@posix_only
async def test_a_path_that_names_no_place_is_a_missing_file(ws):
    await refused(session(ws), ws, "~nosuchperson/report.md", MISSING)


@links
async def test_a_loop_of_links_is_a_missing_file(ws):
    (ws / "a.txt").symlink_to(ws / "b.txt")
    (ws / "b.txt").symlink_to(ws / "a.txt")
    await refused(session(ws), ws, ws / "a.txt", MISSING)


async def test_a_relative_path_is_exported(ws, monkeypatch):
    monkeypatch.chdir(ws)
    await exported(session(ws), ws, "out/report.md", full=put(ws / "out" / "report.md"))


async def test_a_session_started_in_the_home_folder_exports_nothing_and_one_below_it_does(ws):
    home, path = ws.parent, put(ws / "report.md")
    await refused(session(ws, boundary=derive_boundary(home, None, None, home)), ws, path, NO_PROJECT)
    await exported(session(ws, boundary=derive_boundary(ws, None, None, home)), ws, path)


async def test_a_file_beside_the_project_is_refused(ws):
    for path in (ws.parent / "report.md", ws.parent / "proj2" / "report.md"):
        await refused(session(ws), ws, put(path), OUTSIDE)
    await refused(session(ws), ws, f"{ws}/../report.md", OUTSIDE.replace("{full}", str(ws.parent / "report.md")))


@links
async def test_a_link_is_judged_by_where_it_leads(ws):
    outside, inside = put(ws.parent / "report.md"), put(ws / "out" / "report.md")
    (ws / "away.md").symlink_to(outside)
    (ws / "here.md").symlink_to(inside)
    (ws / "folder").symlink_to(ws / "out")
    tool = session(ws)
    await refused(tool, ws, ws / "away.md", OUTSIDE.replace("{full}", str(outside)))
    await exported(tool, ws, ws / "here.md", full=inside)
    await exported(tool, ws, ws / "folder" / "report.md", full=inside)


async def test_the_runs_temporary_folder_is_outside_and_its_scratch_is_not(ws, run):
    tool = session(ws, run=run, scratch=run.scratch)
    await refused(tool, ws, put(run.path / "t" / "report.md"), OUTSIDE)
    await exported(tool, ws, put(run.scratch / "report.md"))


async def test_a_folder_is_refused(ws):
    (ws / "out.md").mkdir()
    for path in (ws / "out.md", ws):
        await refused(session(ws), ws, path, NOT_A_FILE)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs on this platform")
async def test_a_pipe_is_refused(ws):
    os.mkfifo(ws / "pipe.txt")
    await refused(session(ws), ws, ws / "pipe.txt", NOT_A_FILE)


async def test_a_folder_is_named_as_the_model_gave_it(ws, monkeypatch):
    monkeypatch.chdir(ws)
    (ws / "out").mkdir()
    await refused(session(ws), ws, "out", NOT_A_FILE)


# ------------------------------------------------------------------ a kind on the list, and its bytes

@pytest.mark.parametrize(("name", "data"), ROWS)
async def test_each_kind_on_the_list_is_exported(ws, name, data):
    copy = await exported(session(ws), ws, put(ws / name, data))
    assert copy.suffix == {"jpeg": ".jpg"}.get(name[2:], f".{name[2:].lower()}")


@pytest.mark.parametrize("name", ["a.docx", "a.json", "Makefile", ".txt"])
async def test_a_kind_off_the_list_is_refused(ws, name):
    await refused(session(ws), ws, put(ws / name), KIND)


@links
async def test_a_listed_name_that_leads_to_another_kind_is_refused(ws):
    target = put(ws / "a.docx")
    (ws / "a.txt").symlink_to(target)
    await refused(session(ws), ws, ws / "a.txt", KIND.replace("{full}", str(target)))


async def test_a_zip_named_as_a_picture_is_refused_and_one_named_as_text_passes(ws):
    await refused(session(ws), ws, put(ws / "a.png", ZIP), BYTES, mime="image/png")
    await exported(session(ws), ws, put(ws / "a.txt", ZIP))


# ------------------------------------------------------------------ the cap

async def test_a_file_one_byte_over_the_cap_is_refused(ws):
    os.truncate(put(ws / "big.txt"), artifacts.MAX_ARTIFACT_BYTES + 1)
    await refused(session(ws), ws, ws / "big.txt", TOO_BIG)


async def test_a_file_of_exactly_the_cap_is_exported(ws, monkeypatch):
    for module in (artifacts, export_tool):
        monkeypatch.setattr(module, "MAX_ARTIFACT_BYTES", 16)
    await exported(session(ws), ws, put(ws / "full.txt", b"x" * 16))
    await refused(session(ws), ws, put(ws / "over.txt", b"x" * 17), TOO_BIG.replace("64.0 MB", "16 B"))


# ------------------------------------------------------------------ not a secret, not the harness's own

@pytest.mark.parametrize("name", [".env", "sub/.env.txt", "id_rsa.txt"])
async def test_a_secret_file_is_refused(ws, name):
    await refused(session(ws), ws, put(ws / name), SECRET)


@links
async def test_a_secret_name_that_leads_to_a_plain_file_is_refused(ws, monkeypatch):
    target = put(ws / "conf" / "local.txt")
    (ws / ".env.local").symlink_to(target)
    monkeypatch.chdir(ws)
    await refused(session(ws), ws, ".env.local", SECRET.replace("{full}", str(target)))


async def test_a_file_on_the_machines_own_secret_list_is_refused(ws):
    settings = GateSettings(secret_paths_home=(str(ws / "vault"),), secret_paths_workspace=("payroll*",))
    for name in ("vault/notes.txt", "sub/payroll-may.csv"):
        await refused(session(ws, settings=settings), ws, put(ws / name), SECRET)


@pytest.mark.parametrize("name", ["environment.txt", ".github/a.md", "agents/a.md", "artifacts-list.txt"])
async def test_a_name_that_only_looks_like_a_refused_one_is_exported(ws, name):
    await exported(session(ws), ws, put(ws / name))


@pytest.mark.parametrize("name", [".git/a.txt", ".GIT/a.txt", "sub/.git/a.txt"])
async def test_a_file_in_a_git_folder_is_refused(ws, name):
    await refused(session(ws), ws, put(ws / name), GIT)


@links
async def test_a_listed_name_that_leads_into_a_git_folder_is_refused(ws):
    target = put(ws / ".git" / "config")
    (ws / "a.txt").symlink_to(target)
    await refused(session(ws), ws, ws / "a.txt", GIT.replace("{full}", str(target)))


async def test_what_is_refused_by_name_is_refused_in_the_scratch_too(ws, run):
    tool = session(ws, run=run, scratch=run.scratch)
    await refused(tool, ws, put(run.scratch / ".git" / "a.txt"), GIT)
    await refused(tool, ws, put(run.scratch / ".env.txt"), SECRET)
    await refused(tool, ws, put(run.scratch / ".localharness" / "a.txt"), OWN)


@pytest.mark.parametrize("name", [".localharness/a.txt", ".LocalHarness/a.txt", ".agents/a.md", "sub/.agents/skills/a.md"])
async def test_a_file_in_a_harness_folder_is_refused(ws, name):
    path = put(ws / name)  # on a disk that ignores case `.LocalHarness` is `.localharness`, and the sentence says so
    await refused(session(ws), ws, path, OWN.replace("{full}", str(path.resolve())))


async def test_a_config_folder_of_another_name_is_refused_and_exported_when_it_is_no_config_folder(ws):
    path = put(ws / "conf" / "a.txt")
    await refused(session(ws, config_dir=ws / "conf"), ws, path, OWN)
    await exported(session(ws), ws, path)


async def test_the_runs_own_files_are_refused(ws, run):
    path = put(run.path / "state" / "a.txt")
    await refused(session(ws, run=run, scratch=run.scratch), ws, path, OWN)


async def test_a_stored_artifact_is_refused_and_the_file_it_was_made_from_is_exported_again(ws):
    tool, path = session(ws), put(ws / "report.md")
    first = await exported(tool, ws, path)
    await refused(tool, ws, first, OWN)
    put(path, "a second version")
    second = await exported(tool, ws, path)
    assert second != first and first.read_bytes() == b"notes"


# ------------------------------------------------------------------ no masked value

@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
async def test_a_held_value_beside_its_name_is_refused_in_each_marked_encoding(ws, encoding):
    masker = held(**{str(ws / ".env"): f"API_KEY={KEY}\n"})
    path = put(ws / "a.csv", f"name,value\nAPI_KEY={KEY}\n".encode(encoding))
    await refused(session(ws, masker=masker), ws, path, MASKED)


@pytest.mark.parametrize(("mark", "encoding"), [(b"\xfe\xff", "utf-16-be"), (b"\x00\x00\xfe\xff", "utf-32-be")])
async def test_a_held_value_is_refused_whichever_byte_comes_first(ws, mark, encoding):
    masker = held(**{str(ws / ".env"): f"API_KEY={KEY}\n"})
    await refused(session(ws, masker=masker), ws, put(ws / "a.csv", mark + f"API_KEY={KEY}".encode(encoding)), MASKED)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
async def test_a_held_value_that_spans_lines_is_refused_with_either_line_end(ws, newline):
    lines = 'NOTE_KEY="first-secret-line\nsecond-secret-line"\n'
    masker = held(**{str(ws / ".env"): lines})
    await refused(session(ws, masker=masker), ws, put(ws / "a.txt", lines.replace("\n", newline)), MASKED)


async def test_the_bytes_of_a_picture_are_read_for_a_held_value_too(ws):
    masker = held(**{str(ws / ".env"): f"API_KEY={KEY}\n"})
    await refused(session(ws, masker=masker), ws, put(ws / "a.png", PNG + f"\nAPI_KEY={KEY}\n".encode()), MASKED)


async def test_the_name_of_a_held_value_alone_is_exported(ws):
    masker = held(**{str(ws / ".env"): f"API_KEY={KEY}\n"})
    await exported(session(ws, masker=masker), ws, put(ws / "a.md", "Set API_KEY before you start the parser.\n"))


async def test_a_marked_utf_16_file_is_exported_as_its_own_bytes(ws):
    copy = await exported(session(ws), ws, put(ws / "a.csv", "name,größe\r\n".encode("utf-16")))
    assert copy.read_bytes().startswith((b"\xff\xfe", b"\xfe\xff"))


async def test_a_config_secret_is_refused_from_eight_characters_on(ws):
    tool = session(ws, masker=held(config=("ollama", "eightchr")))
    await refused(tool, ws, put(ws / "a.txt", "the key is eightchr"), MASKED)
    await exported(tool, ws, put(ws / "b.txt", "served by ollama"))


async def test_a_secret_file_rewritten_since_the_start_is_read_again_first(ws):
    env, path = put(ws / ".env", "API_KEY=an-older-value\n"), put(ws / "a.txt", f"API_KEY={KEY}\n")
    tool = session(ws, masker=held(**{str(env): env.read_text()}))
    await exported(tool, ws, path)
    put(env, f"API_KEY={KEY}\n")
    later = env.stat().st_mtime + 5
    os.utime(env, (later, later))
    await refused(tool, ws, path, MASKED)


async def test_a_file_that_cannot_be_checked_is_refused(ws, monkeypatch):
    path, broken = put(ws / "a.txt"), held()
    await refused(session(ws, masker=None), ws, path, UNCHECKED)
    monkeypatch.setattr(broken, "refresh", lambda: 1 / 0)
    await refused(session(ws, masker=broken), ws, path, UNCHECKED)
    monkeypatch.setattr(masking, "_pem", lambda text: 1 / 0)
    await refused(session(ws), ws, path, UNCHECKED)


# ------------------------------------------------------------------ read and stored

@links
async def test_a_folder_swapped_for_a_link_after_the_checks_is_not_followed(ws, monkeypatch):
    path = put(ws / "sub" / "deep" / "a.txt")
    put(ws.parent / "elsewhere" / "deep" / "a.txt", "from outside")
    real, tool = export_tool.open_beneath, session(ws)

    def swap(root, parts):
        (ws / "sub").rename(ws / "moved")
        (ws / "sub").symlink_to(ws.parent / "elsewhere")
        return real(root, parts)

    monkeypatch.setattr(export_tool, "open_beneath", swap)
    await refused(tool, ws, path, FAILED, error="sub is a link or not a folder; the filer does not follow it")


@posix_only
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
async def test_a_file_that_cannot_be_read_is_refused(ws):
    path = put(ws / "a.txt")
    path.chmod(0)
    await refused(session(ws), ws, path, FAILED, error="[Errno 13] Permission denied: 'a.txt'")
    path.chmod(0o600)
    await exported(session(ws), ws, path)


@links
async def test_a_linked_artifacts_folder_is_refused_and_nothing_lands_behind_it(ws):
    elsewhere, folder = ws.parent / "elsewhere", ws / ".localharness" / "artifacts"
    elsewhere.mkdir()
    folder.symlink_to(elsewhere)
    await refused(session(ws), ws, put(ws / "a.txt"), FAILED,
                  error=f"{folder} is a link, so nothing is written there; replace the link with a folder")
    assert not list(elsewhere.iterdir())


# ------------------------------------------------------------------ the order, the copy and the declaration

async def test_the_conditions_are_judged_in_their_order(ws):
    tool = session(ws)
    await refused(tool, ws, put(ws.parent / ".ssh" / "id_rsa.txt"), OUTSIDE)
    await refused(tool, ws, put(ws / "server.key"), SECRET)
    await refused(tool, ws, put(ws / ".git" / "config"), GIT)
    os.truncate(put(ws / "big.bin"), artifacts.MAX_ARTIFACT_BYTES + 1)
    await refused(tool, ws, ws / "big.bin", KIND)
    os.truncate(put(ws / "big.png"), artifacts.MAX_ARTIFACT_BYTES + 1)
    await refused(tool, ws, ws / "big.png", TOO_BIG)
    await refused(session(ws, masker=None), ws, put(ws / "a.png", ZIP), BYTES, mime="image/png")


@posix_only
async def test_the_copy_is_the_owners_alone(ws):
    path = put(ws / "a.txt")
    path.chmod(0o644)
    copy = await exported(session(ws), ws, path)
    assert [stat.S_IMODE(p.stat().st_mode) for p in (copy, copy.parent, copy.parent.parent)] == [0o600, 0o700, 0o700]


async def test_the_calls_record_holds_the_tag_under_cores_name(ws):
    record = CallRecord()
    with recording(record):
        copy = await exported(session(ws), ws, put(ws / "a.csv", "id,total\n"))
    [(ref, path)] = record.made
    assert (ref.plugin, ref.kind, ref.mime, ref.size, path) == ("core", "file", "text/csv", 9, copy)
    assert ref.digest == artifacts.content_digest(b"id,total\n")


async def test_the_model_reads_the_files_stub_with_the_calls_note_under_it(ws, bus):
    path = put(ws / "report.md", "# Parser report\n")
    loop = loop_of(bus, await registry_of(session(ws), plugin=None), (("export", {"path": str(path)}),))
    await loop.run_turn("export the report")
    event = observed(bus)
    lines = event.output.splitlines()
    assert event.artifact is not None and lines[0].startswith(f"[artifact {event.artifact.id} — text/markdown · 16 bytes")
    assert lines[-1] == NOTE.format(full=path)


def test_the_tool_says_when_to_call_it_and_takes_one_path(ws):
    schema = session(ws).info()
    assert (schema.name, schema.description) == ("export", DESCRIPTION)
    assert list(schema.parameters["properties"]) == schema.parameters["required"] == ["path"]


def test_the_tool_declares_what_it_is(ws):
    schema = session(ws).info()
    assert (schema.ingest, schema.result_origin, schema.gate_family, schema.destructive, schema.group, schema.host) == (
        "none", "trusted", None, True, "artifact", "safe")
    assert acp_kind_for_group(schema.group) == "other"


# ------------------------------------------------------------------ what the gate answers

def judged(ws: Path, mode: str, **gate):
    """The gate's verdict on one export, read off the tool's own schema."""
    tool = session(ws, mode=mode, **gate)
    ctx = tool._gate().context()
    return evaluate("export", {"path": str(ws / "a.txt")}, tool_meta_from_schema(tool.info()), ctx, GateSettings())


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(("mode", "verdict"), [
    ("guarded", Verdict.ASK), ("auto", Verdict.ALLOW), ("trusted", Verdict.ALLOW), ("unattended", Verdict.ALLOW),
    ("read-only", Verdict.DENY)])
def test_each_mode_answers_an_export_as_it_does_a_tool_in_no_family(ws, monkeypatch, mode, verdict, background):
    monkeypatch.setattr(PermissionGate, "background", background)
    result = judged(ws, mode)
    assert result.verdict is verdict
    if mode == "read-only":
        assert result.reason == "not permitted in read-only mode"


async def test_an_always_in_guarded_answers_the_next_file(ws):
    asked = []

    async def always(request):
        asked.append(request)
        return Decision(kind="allow_always")

    tool = session(ws, mode="guarded", asker=always, channel_name="test")
    meta = tool_meta_from_schema(tool.info())
    for name in ("a.txt", "b.txt"):
        outcome = await tool._gate().check("export", {"path": str(ws / name)}, meta, agent_id="a", session_id="s")
        assert outcome.allowed
    assert len(asked) == 1 and str(ws / "a.txt") in asked[0].display


# ------------------------------------------------------------------ who holds it

@pytest.mark.parametrize("context", [None, {"tool_result_eviction": False}])
async def test_a_default_root_is_shown_export_and_stores_a_project_file_with_it(tmp_path, monkeypatch, context):
    project, conf = tmp_path / "proj", tmp_path / "conf"
    path = put(project / "report.md", "# Parser report\n")
    monkeypatch.chdir(project)

    async def probe(agent):
        return _shown(agent), _lookup(agent, "export"), await _call(
            agent, "export", {"path": "report.md", "purpose": "The report they asked for."})

    shown, found, result = await _root(conf, monkeypatch, probe, context=context)
    assert "export" in shown and found is not None
    assert (result.error, result.output) == (None, NOTE.format(full=path.resolve()))
    [copy] = (conf / "artifacts" / "core").iterdir()
    assert copy.read_bytes() == path.read_bytes()


async def _not_held(agent) -> None:
    result = await _call(agent, "export", {"path": "report.md"})
    assert "export" not in _shown(agent) and _lookup(agent, "export") is None
    assert (result.success, result.error_type) == (False, "permission_denied")
    assert result.error == f"Tool 'export' exists but is not permitted for agent '{agent._config.name}'"


async def test_a_root_that_inherits_nothing_holds_export_only_when_it_lists_it(tmp_path, monkeypatch):
    await _root(tmp_path / "a", monkeypatch, _not_held, tools={"inherit": [], "add": ["read"]})

    async def probe(agent):
        return "export" in _shown(agent) and _lookup(agent, "export") is not None

    assert await _root(tmp_path / "b", monkeypatch, probe, tools={"inherit": [], "add": ["read", "export"]})


@pytest.mark.parametrize(("yours", "theirs", "holds"), [
    ({}, None, True), ({"deny": ["export"]}, None, False), ({}, {"deny": ["export"]}, False),
    ({"deny": ["export"]}, {"add": ["export"]}, False)])
async def test_your_file_or_the_projects_takes_export_away_and_the_projects_cannot_give_it_back(
        tmp_path, monkeypatch, fake_home, yours, theirs, holds):
    home, project, seen = session_home(tmp_path, monkeypatch, fake_home, agent=None), tmp_path / "home" / "proj", []
    put(project / "report.md")
    _yours(home, ROOT, tools=yours)
    if theirs is not None:
        _theirs(project / ".localharness", ROOT, tools=theirs)

    async def run(self):
        if holds:
            assert (await _call(self._agent, "export", {"path": "report.md"})).success
        else:
            await _not_held(self._agent)
        seen.append(self._agent._config.name)

    monkeypatch.setattr(OrchestratorREPL, "run", run)
    await _drive()
    assert seen == [ROOT]
    assert bool(list((tmp_path / "home").rglob("artifacts/core/*"))) is holds


async def test_no_built_in_helper_holds_export_and_a_configured_one_only_when_its_file_adds_it(tmp_path, monkeypatch):
    def holds(tools: dict, base) -> bool:
        cfg = AgentConfig(name="helper", role="r", tools=tools)
        return ToolRegistry.from_allowed(_config_child_allowed(cfg), base_registry=base).has("export")

    async def probe(agent):
        base = agent._tools
        assert base.has("export")
        built_in = [name for name in BUILTIN_AGENT_NAMES if "export" in builtin_toolset(name, base)]
        return built_in, [holds(tools, base) for tools in (
            {}, {"add": ["read"]}, {"add": ["read", "export"]}, {"add": ["read", "export"], "deny": ["export"]})]

    assert await _root(tmp_path, monkeypatch, probe) == ([], [False, False, True, False])
