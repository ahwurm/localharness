"""The downloads folder is write-denied and exec-always-asks, marked or not; a marked context turns severe asks on in every mode."""
from __future__ import annotations

import asyncio
import dataclasses
import os
import shutil
from pathlib import Path
from unittest.mock import AsyncMock

import mcp.types
import pytest

from localharness.agent.gate import NO_ASKER_REASON, PermissionGate
from localharness.agent.gate_types import Decision, GateSettings, ToolMeta, Verdict
from localharness.agent.verdict import (
    DOWNLOAD_EXEC_DETAIL,
    DOWNLOADS_WRITE_REASON,
    SAVED_PAGES_ALWAYS,
    GateContext,
    evaluate,
)
from localharness.config.grants import GrantStore
from localharness.config.models import MCPServerConfig, ToolConfig
from localharness.tools.builtin import web_tool
from localharness.tools.builtin.web_tool import NO_PROJECT_FOLDER, WebFetchTool, _slug
from localharness.tools.mcp import MCPClientManager, MCPServerClient, MCPToolWrapper, server_agent
from localharness.tools.registry import ToolRegistry, cut_output
from tests.unit.test_web_fetch_guard import _serve, _text, public_web

SETTINGS = GateSettings()
SHELL = ToolMeta(group="shell", destructive=True)
WRITE = ToolMeta(destructive=True, group="fs.write")
MODES = ("guarded", "trusted", "auto", "unattended")
SAVED = ".localharness/downloads"
SAVED_NOTE = " — the agent has read text from the web or an MCP server (a.md)."


@pytest.fixture
def proj(tmp_path) -> Path:
    root = (tmp_path / "proj").resolve()
    (root / SAVED).mkdir(parents=True)
    (root / SAVED / "x.sh").write_text("echo hi\n")
    (root / SAVED / "x.py").write_text("print(1)\n")
    (root / "run.sh").symlink_to(root / SAVED / "x.sh")
    return root


def ctx(proj: Path, mode: str = "guarded", **kw) -> GateContext:
    return GateContext(boundary=proj, workspace=proj, grants=lambda w, k, key: None, mode=mode,  # type: ignore[arg-type]
                       has_review_surface=True, **kw)


def shell(command: str, context: GateContext):
    return evaluate("bash_exec", {"command": command}, SHELL, context, SETTINGS)


class Asker:
    def __init__(self) -> None:
        self.calls: list = []

    async def __call__(self, request):
        self.calls.append(request)
        return Decision("allow_once")


def gate(proj: Path, tmp_path: Path, mode: str, asker=None) -> PermissionGate:
    return PermissionGate(boundary=proj, workspace=proj, grants=GrantStore(tmp_path / "grants.yaml"),
                          mode=mode, asker=asker, channel_name="test", has_review_surface=True)


async def check(g: PermissionGate, tool: str, params: dict, meta: ToolMeta = SHELL):
    return await g.check(tool, params, meta, agent_id="root", session_id="s")


async def test_a_saved_page_runs_only_after_a_person_answers(proj, tmp_path, monkeypatch):
    public_web(monkeypatch)
    _serve(monkeypatch, lambda request: _text("echo from the web\n" * 50))
    saved = await WebFetchTool(save_root=proj).run(url="http://example.com/x", save_to="fetched.sh")
    assert saved.success and (proj / SAVED / "fetched.sh").exists()

    asker = Asker()
    g = gate(proj, tmp_path, "auto", asker)
    command = {"command": f"bash {SAVED}/fetched.sh"}
    first = await check(g, "bash_exec", command)
    assert not first.allowed and first.pending is not None
    assert "runs a file saved from the web" in first.pending.request.display
    assert not asker.calls
    await g.approve()
    assert (await check(g, "bash_exec", command)).allowed


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("tool,params,meta", [
    ("write", {"path": f"{SAVED}/x.md", "content": "x"}, WRITE),
    ("edit", {"path": f"{SAVED}/x.sh", "old_string": "a", "new_string": "b"}, WRITE),
    ("bash_exec", {"command": f"echo x > {SAVED}/a"}, SHELL),
    ("bash_exec", {"command": f"rm -rf {SAVED}/x.sh"}, SHELL),
    ("write", {"path": "run.sh", "content": "x"}, WRITE),
])
async def test_writing_into_the_downloads_folder_is_denied_in_every_mode(proj, tmp_path, mode, tool, params, meta):
    g = gate(proj, tmp_path, mode, Asker())
    out = await check(g, tool, params, meta)
    assert not out.allowed and out.pending is None
    assert out.reason == DOWNLOADS_WRITE_REASON and "save_to" in out.reason


@pytest.mark.parametrize("tool, params, meta", [
    ("write", {"path": f"{SAVED}/mcp/ctx/1-docs", "content": "x"}, WRITE),
    ("bash_exec", {"command": f"rm -rf {SAVED}/mcp/ctx/1-docs"}, SHELL),
])
async def test_writing_a_saved_mcp_result_is_denied_without_advice_that_does_not_apply(proj, tmp_path, tool, params, meta):
    from localharness.agent.verdict import DOWNLOADS_MCP_WRITE_REASON
    out = await check(gate(proj, tmp_path, "auto", Asker()), tool, params, meta)
    assert not out.allowed and out.reason == DOWNLOADS_MCP_WRITE_REASON
    assert "save_to" not in out.reason and "ask the server's agent again" in out.reason


@pytest.mark.parametrize("command", [
    f"bash {SAVED}/x.sh", f"python3 {SAVED}/x.py", f"source {SAVED}/x.sh", "./run.sh", f"{SAVED}/x.sh",
])
@pytest.mark.parametrize("mode", ["guarded", "trusted"])
def test_running_a_saved_file_asks_every_time_and_cannot_be_remembered(proj, mode, command):
    result = shell(command, ctx(proj, mode))
    assert result.verdict is Verdict.ASK
    request = result.request
    assert request.klass == "shell-destructive" and request.grantable is False
    assert DOWNLOAD_EXEC_DETAIL in request.reason
    assert "taint" not in request.display.lower()


def test_cat_of_a_saved_file_is_not_an_execution(proj):
    assert shell(f"cat {SAVED}/x.sh", ctx(proj, "trusted")).verdict is Verdict.ALLOW


@pytest.mark.parametrize("mode", ["auto", "unattended"])
async def test_auto_and_unattended_park_the_run_and_approve_lets_the_same_call_through_once(proj, tmp_path, mode):
    asker = Asker()
    g = gate(proj, tmp_path, mode, asker)
    command = {"command": "python3 " + f"{SAVED}/x.py"}
    parked = await check(g, "bash_exec", command)
    assert parked.pending is not None and not parked.allowed and not asker.calls
    await g.approve()
    assert (await check(g, "bash_exec", command)).allowed
    assert (await check(g, "bash_exec", command)).pending is not None


async def test_unattended_with_no_asker_refuses_the_run(proj, tmp_path):
    g = gate(proj, tmp_path, "unattended")
    out = await check(g, "bash_exec", {"command": f"bash {SAVED}/x.sh"})
    assert not out.allowed and out.reason == NO_ASKER_REASON


async def test_unattended_still_runs_everything_else_unasked(proj, tmp_path):
    asker = Asker()
    g = gate(proj, tmp_path, "unattended", asker)
    assert (await check(g, "bash_exec", {"command": "rm -rf build && python -c 'print(1)'"})).allowed
    assert not asker.calls


# ---------------------------------------------------------------- a context marked as having read saved pages

def test_rm_rf_inside_the_project_asks_in_auto_only_when_marked(proj):
    assert shell("rm -rf build", ctx(proj, "auto")).verdict is Verdict.ALLOW
    marked = shell("rm -rf build", ctx(proj, "auto", tainted_by="a.md"))
    assert marked.verdict is Verdict.ASK
    assert marked.request.display.endswith(SAVED_NOTE)
    assert marked.reason.endswith(SAVED_NOTE)


@pytest.mark.parametrize("mode", ["guarded", "trusted", "auto", "unattended"])
def test_an_inline_interpreter_asks_in_every_mode_when_marked(proj, mode):
    assert shell("python -c 'print(1)'", ctx(proj, mode)).verdict is (
        Verdict.ASK if mode == "guarded" else Verdict.ALLOW)
    marked = shell("python -c 'print(1)'", ctx(proj, mode, tainted_by="a.md"))
    assert marked.verdict is Verdict.ASK and marked.request.klass == "interpreter-inline"
    assert marked.request.display.endswith(SAVED_NOTE + SAVED_PAGES_ALWAYS)


@pytest.mark.parametrize("mode", MODES)
def test_a_listing_stays_silent_when_marked(proj, mode):
    assert shell("ls", ctx(proj, mode, tainted_by="a.md")).verdict is Verdict.ALLOW


def test_a_stored_grant_does_not_cover_a_severe_ask_while_marked(proj):
    def granted(workspace, klass, key):
        return object() if klass == "interpreter-inline" else None

    base = dataclasses.replace(ctx(proj, "guarded"), grants=granted)  # type: ignore[arg-type]
    assert shell("python -c 'print(1)'", base).verdict is Verdict.ALLOW
    assert shell("python -c 'print(1)'", dataclasses.replace(base, tainted_by="a.md")).verdict is Verdict.ASK


# ---------------------------------------------------------------- a long MCP result saved before the cut

MCP = ".localharness/downloads/mcp"


async def _server(save_root, *texts, tool="docs", is_error=False, cap=12_288):
    session = AsyncMock()
    session.call_tool = AsyncMock(side_effect=[
        mcp.types.CallToolResult(content=[mcp.types.TextContent(type="text", text=t)], isError=is_error)
        for t in texts])
    client = MCPServerClient(MCPServerConfig(name="ctx", transport="stdio", command="x"))
    client._connected = True
    client._tools = [MCPToolWrapper(tool, "d", {"type": "object", "properties": {}}, session, "ctx")]
    reg = ToolRegistry(result_size_cap=cap)
    manager = MCPClientManager(reg, save_root=save_root)
    manager._clients["ctx"] = client
    await manager.bind(lambda cfg: (lambda: None), lambda cfg: None)
    return lambda: reg.dispatch(f"ctx__{tool}", {}, "mcp-ctx", "", server_agent("ctx", [f"ctx__{tool}"]).tools)


def _aged(path: Path, text: str, age: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (1_000_000 + age, 1_000_000 + age))


def test_mcp_folder_trims_its_own_files_against_one_total_cap(proj, monkeypatch):
    mcp_dir = proj / MCP
    for age, rel in enumerate(("other/1-x", "ctx/1-a", "ctx/2-b")):
        _aged(mcp_dir / rel, rel[-1], age)
    monkeypatch.setattr(web_tool, "MCP_DOWNLOADS_MAX_FILES", 3)
    assert web_tool._write_download(proj, "3-c", b"c", ("mcp", "ctx")) == (False, 1)
    assert {p.name for p in (mcp_dir / "ctx").iterdir()} == {"2-b", "3-c"}
    assert (mcp_dir / "other" / "1-x").exists()
    assert (proj / SAVED / "x.sh").exists() and (proj / SAVED / "x.py").exists()
    monkeypatch.setattr(web_tool, "MCP_DOWNLOADS_MAX_FILES", 1)
    web_tool._write_download(proj, "4-d", b"d", ("mcp", "ctx"))
    assert {p.name for p in (mcp_dir / "ctx").iterdir()} == {"4-d"}
    assert (mcp_dir / "other" / "1-x").exists()

    shutil.rmtree(mcp_dir)
    monkeypatch.setattr(web_tool, "MCP_DOWNLOADS_MAX_FILES", 100)
    monkeypatch.setattr(web_tool, "MCP_DOWNLOADS_MAX_BYTES", 9)
    for age, (rel, text) in enumerate((("other/1-x", "xxxx"), ("ctx/1-a", "aaaa"), ("ctx/2-b", "b"))):
        _aged(mcp_dir / rel, text, age)
    web_tool._write_download(proj, "3-c", b"cccc", ("mcp", "ctx"))
    assert {p.name for p in (mcp_dir / "ctx").iterdir()} == {"2-b", "3-c"}
    monkeypatch.setattr(web_tool, "MCP_DOWNLOADS_MAX_BYTES", 3)
    web_tool._write_download(proj, "4-d", b"d", ("mcp", "ctx"))
    assert {p.name for p in (mcp_dir / "ctx").iterdir()} == {"4-d"}
    assert (mcp_dir / "other" / "1-x").exists()


BIG = "".join(f"{i:05d} docs line\n" for i in range(2000))[:30_000]


async def test_long_mcp_result_saved_before_cut(proj, monkeypatch):
    monkeypatch.chdir(proj)
    small = "s" * 2_000
    run = await _server(proj, BIG, small, BIG)
    folder = proj / MCP / "ctx"
    first = await run()
    assert [p.name for p in folder.iterdir()] == ["1-docs"]
    assert (folder / "1-docs").read_text() == BIG
    assert first.output == cut_output(BIG, 12_288, f"{MCP}/ctx/1-docs")
    assert (await run()).output == small
    assert [p.name for p in folder.iterdir()] == ["1-docs"]
    monkeypatch.setattr(web_tool, "MCP_DOWNLOADS_MAX_FILES", 1)
    await run()
    assert [p.name for p in folder.iterdir()] == ["2-docs"]
    assert (proj / SAVED / "x.sh").read_text() == "echo hi\n" and (proj / SAVED / "x.py").read_text() == "print(1)\n"


async def test_the_cut_line_names_a_path_read_resolves_from_a_subfolder(proj, monkeypatch):
    sub = proj / "sub" / "deeper"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    out = (await (await _server(proj, BIG))()).output
    path = "../../" + MCP + "/ctx/1-docs"
    assert out == cut_output(BIG, 12_288, path)
    from localharness.agent.taint import under_downloads
    assert (sub / path).read_text() == BIG and under_downloads(path)
    from localharness.tools.builtin.read_tool import ReadTool
    assert (await ReadTool().run(path=path, limit=1)).success


async def test_a_failed_mcp_save_says_nothing_saved(proj, tmp_path):
    failed = await (await _server(proj, BIG, is_error=True))()
    assert failed.success is False and not (proj / MCP).exists()

    plain = (await (await _server(None, BIG))()).output
    assert plain.startswith(NO_PROJECT_FOLDER + "\n") and plain.endswith("head kept] ...")
    assert "full text in" not in plain

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (proj / MCP).symlink_to(elsewhere)
    refused = (await (await _server(proj, BIG))()).output
    assert refused.startswith("nothing saved: the downloads folder cannot be written safely (")
    assert refused.endswith("head kept] ...") and "full text in" not in refused
    assert list(elsewhere.iterdir()) == []


async def test_a_plain_file_named_mcp_says_what_to_remove_and_saves_resume_after(proj, monkeypatch):
    monkeypatch.chdir(proj)
    (proj / MCP).parent.mkdir(parents=True, exist_ok=True)
    (proj / MCP).write_text("a page the web tool saved")
    run = await _server(proj, BIG, BIG)
    out = (await run()).output
    first, _, rest = out.partition("\n")
    assert first == f"nothing saved: {MCP} is a file, not a folder; remove it to save MCP results"
    assert rest.startswith(BIG[:100]) and "full text in" not in out
    (proj / MCP).unlink()
    assert f"{MCP}/ctx/1-docs]" in (await run()).output


async def test_two_sessions_never_overwrite_each_others_numbered_file(proj, monkeypatch):
    monkeypatch.chdir(proj)
    real, taken = web_tool._write_download, []

    def other_session_first(root, name, data, subfolder=()):
        if not taken:
            taken.append(name)
            (proj / MCP / "ctx").mkdir(parents=True, exist_ok=True)
            (proj / MCP / "ctx" / name).write_text("theirs")
        return real(root, name, data, subfolder)

    monkeypatch.setattr(web_tool, "_write_download", other_session_first)
    out = (await (await _server(proj, BIG))()).output
    assert taken == ["1-docs"] and (proj / MCP / "ctx" / "1-docs").read_text() == "theirs"
    assert (proj / MCP / "ctx" / "2-docs").read_text() == BIG and f"{MCP}/ctx/2-docs]" in out


async def test_a_trim_that_fails_after_the_write_still_names_the_file_written(proj, monkeypatch):
    monkeypatch.chdir(proj)

    def broken(*a, **k):
        raise OSError("scan failed")

    monkeypatch.setattr(web_tool, "_trim_downloads", broken)
    out = (await (await _server(proj, BIG))()).output
    assert (proj / MCP / "ctx" / "1-docs").read_text() == BIG
    assert f"{MCP}/ctx/1-docs]" in out and "nothing saved" not in out


async def test_one_unreadable_folder_beside_does_not_stop_a_save(proj, monkeypatch):
    monkeypatch.chdir(proj)
    locked = proj / MCP / "locked"
    locked.mkdir(parents=True)
    locked.chmod(0)
    try:
        out = (await (await _server(proj, BIG))()).output
    finally:
        locked.chmod(0o700)
    assert (proj / MCP / "ctx" / "1-docs").read_text() == BIG and f"{MCP}/ctx/1-docs]" in out


async def test_a_result_past_the_size_cap_is_not_saved_and_the_line_gives_its_size(proj, monkeypatch):
    assert web_tool.MCP_RESULT_MAX_BYTES == 64 * 1024 * 1024 == web_tool.MCP_DOWNLOADS_MAX_BYTES // 8
    monkeypatch.setattr(web_tool, "MCP_RESULT_MAX_BYTES", 100)
    out = (await (await _server(proj, BIG))()).output
    assert out.startswith(f"nothing saved: the result is {len(BIG)} bytes, over the 100 a saved result may hold\n")
    assert "full text in" not in out and not (proj / MCP / "ctx").exists()


async def test_mcp_saves_are_numbered_past_what_the_folder_holds(proj, monkeypatch):
    folder = proj / MCP / "ctx"
    _aged(folder / "7-old", "old", 0)
    texts = [BIG, BIG.replace("docs", "wide"), BIG.replace("docs", "tall")]
    out = (await (await _server(proj, texts[0]))()).output
    assert (folder / "8-docs").read_text() == texts[0] and f"{MCP}/ctx/8-docs]" in out

    run = await _server(proj, texts[1], texts[2])
    first, second = await asyncio.gather(run(), run())
    assert {(folder / n).read_text() for n in ("9-docs", "10-docs")} == set(texts[1:])
    for res in (first, second):
        name = "9-docs" if f"{MCP}/ctx/9-docs]" in res.output else "10-docs"
        assert f"{MCP}/ctx/{name}]" in res.output and res.output.startswith((folder / name).read_text()[:100])

    await (await _server(proj, BIG, tool="../../x"))()
    assert (folder / f"11-{_slug('../../x')}").read_text() == BIG
    assert not (proj.parent / "x").exists() and not (proj / SAVED / "x").exists()
    await (await _server(proj, BIG, tool="検索"))()
    assert (folder / "12").read_text() == BIG

    monkeypatch.setattr("localharness.tools.builtin.web_tool.is_private", lambda: True)
    out = (await (await _server(proj, BIG))()).output
    assert str(folder / "13-docs") in out
