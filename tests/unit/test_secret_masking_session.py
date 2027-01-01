"""Secret masking through the real registry, tools, ContentStore and AgentLoop."""
from __future__ import annotations

import dataclasses
import fnmatch
import json
import os
import subprocess
import threading
from pathlib import Path

import pytest

from localharness.agent.context import ContentStore, ContextManager
from localharness.agent.gate import PermissionGate
from localharness.agent.gate_types import AUTO_PROTECTED_PATHS_WORKSPACE, GateSettings
from localharness.agent.loop import AgentLoop
from localharness.agent.permissions import PermissionEvaluator
from localharness.agent.subagent import _child_ctx_with_store_tools
from localharness.agent.verdict import call_paths
from localharness.config.grants import GrantStore
from localharness.config.models import AgentConfig, PermissionConfig, ToolConfig
from localharness.core.bus import EventBus
from localharness.core.masking import Masker
from localharness.memory.sqlite import MemoryStore
from localharness.tools import ToolRegistry
from localharness.tools.builtin.bash_tool import BashExecTool
from localharness.tools.builtin.glob_tool import GlobTool
from localharness.tools.builtin.grep_tool import GrepTool
from localharness.tools.builtin.load_document_tool import LoadDocumentTool
from localharness.tools.builtin.read_tool import ReadTool
from localharness.tools.builtin.write_tool import WriteTool
from localharness.tools.mcp import MCPClientManager
from localharness.tools import secret_files
from localharness.tools.secret_files import fill, is_secret, read_secret
from tests.conftest import FakeLLMResponse, FakeToolCall, MockLLMClient, _point_home_at

KEY = "sk-live-abcdef123456"
MASK = "[masked API_KEY, 20 chars]"


class Rig:
    pass


def call(n: int, name: str, **arguments) -> FakeLLMResponse:
    return FakeLLMResponse(content=None, tool_calls=[FakeToolCall(id=f"tc-{n}", name=name, arguments=arguments)])


class Recording(MockLLMClient):
    def __init__(self, responses):
        super().__init__(responses)
        self.seen: list[str] = []

    async def stream_complete(self, messages=None, tools=None, on_token=None):
        self.seen.append(json.dumps(messages, default=str))
        return await super().stream_complete(messages=messages, tools=tools, on_token=on_token)


def loop_for(rig: Rig, registry: ToolRegistry, ctx: ContextManager, llm) -> AgentLoop:
    return AgentLoop(
        config=AgentConfig(name="test-agent", role="Test agent.", permissions=PermissionConfig(mode="unattended")),
        llm=llm, bus=rig.bus, context_manager=ctx, tool_registry=registry,
        permission_evaluator=PermissionEvaluator(), gate=rig.gate,
    )


async def run(rig: Rig, *calls: FakeLLMResponse) -> Recording:
    llm = Recording([*calls, FakeLLMResponse(content="Done.")])
    await loop_for(rig, rig.registry, ContextManager(content_store=rig.store), llm).run_turn("task")
    return llm


@pytest.fixture
async def rig(tmp_path, monkeypatch):
    _point_home_at(monkeypatch, tmp_path / "home")
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    (ws / ".env").write_text(f"API_KEY={KEY}\nREGION=us-east-1\n")
    r = Rig()
    r.tmp, r.ws = tmp_path, ws
    r.bus = EventBus(persist_path=tmp_path / "bus-events.jsonl")
    r.gate = PermissionGate(boundary=ws, workspace=ws, grants=GrantStore(tmp_path / "grants.yaml"), mode="unattended")
    r.masker = Masker(secret=lambda p: is_secret(p, r.gate.settings, ws), read=read_secret)
    r.masker.bind(lambda tool, params: [
        os.path.realpath(p) for p in call_paths(tool, params, None, r.gate.context(), r.gate.settings)[0]])
    r.store = ContentStore(mask=r.masker.text)
    r.registry = ToolRegistry()
    r.registry.set_masker(r.masker)
    for tool in (ReadTool(), GrepTool(), GlobTool(), BashExecTool(), WriteTool(), LoadDocumentTool(r.store)):
        await r.registry.register(tool, scope="global")
    r.memory = MemoryStore(agent_id="test-agent", division_id="", org_id="", base_dir=str(tmp_path / "mem"), bus=r.bus)
    await r.memory.open()
    fill(r.masker, r.gate.settings, ws)
    yield r
    await r.memory.close()


def sinks(rig: Rig) -> dict[str, str]:
    ledgers = {p.name: p.read_text() for p in (rig.tmp / "sessions").glob("*.jsonl")}
    return {
        "bus-events.jsonl": (rig.tmp / "bus-events.jsonl").read_text(),
        "ledger": "".join(ledgers.values()),
        "history.jsonl": Path(rig.memory._history_path).read_text(),
        "store": "".join(body for body, _ in rig.store._bodies.values()),
        "events": "".join(e.model_dump_json() for e in rig.bus.history()),
    }


@pytest.mark.asyncio
async def test_no_sink_holds_a_secret_value(rig):
    path = str(rig.ws / ".env")
    llm = await run(
        rig,
        call(1, "read", path=path),
        call(2, "grep", pattern="API_KEY", path=str(rig.ws)),
        call(3, "bash_exec", command="cat .env"),
        call(4, "bash_exec", command="cat .e*"),
        call(5, "load_document", path=path),
    )
    child = ToolRegistry.from_allowed(["read"], base_registry=rig.registry)
    child_ctx = _child_ctx_with_store_tools(None, child)
    child_llm = Recording([call(6, "read", path=path), FakeLLMResponse(content="Done.")])
    await loop_for(rig, child, child_ctx, child_llm).run_turn("task")
    child_ctx._content_store.put(f"API_KEY={KEY}")

    held = {**sinks(rig), "model": "".join(llm.seen), "child model": "".join(child_llm.seen),
            "child store": "".join(b for b, _ in child_ctx._content_store._bodies.values())}
    for where, text in held.items():
        assert KEY not in text, where
    assert MASK in held["model"] and MASK in held["child model"] and MASK in held["bus-events.jsonl"]
    assert MASK in held["history.jsonl"] and MASK in held["store"] and MASK in held["child store"]
    assert MASK in held["ledger"]


@pytest.mark.asyncio
async def test_a_command_can_still_use_the_value(rig):
    llm = await run(rig, call(1, "bash_exec", command="set -a; . ./.env; set +a; sh -c 'printf %s \"$API_KEY\" > got.txt'; echo \"$API_KEY\""))
    assert (rig.ws / "got.txt").read_text() == KEY
    assert MASK in "".join(llm.seen) and KEY not in "".join(llm.seen)


@pytest.mark.asyncio
async def test_a_bare_value_in_an_unrelated_result_is_shown(rig):
    llm = await run(rig, call(1, "bash_exec", command="echo us-east-1"))
    assert "us-east-1" in "".join(llm.seen).split("tool_call_id")[-1]
    assert "[masked REGION" not in "".join(llm.seen)


@pytest.mark.asyncio
async def test_the_model_cannot_write_a_mask_back(rig):
    for name, args in (("write", {"path": str(rig.ws / "o.txt"), "content": f"k={MASK}"}),
                       ("bash_exec", {"command": f"echo {MASK} > o.txt"})):
        res = await rig.registry.dispatch(name, args, "a", "d", ToolConfig(inherit=["global"]))
        assert res.error_type == "permission_denied" and "$NAME" in res.error
    assert not (rig.ws / "o.txt").exists()


@pytest.mark.asyncio
async def test_text_that_mentions_the_mask_format_stays_writable(rig):
    res = await rig.registry.dispatch(
        "write", {"path": str(rig.ws / "n.md"), "content": "a mask reads [masked OTHER, 20 chars]"},
        "a", "d", ToolConfig(inherit=["global"]))
    assert res.success


@pytest.mark.asyncio
async def test_a_child_registry_and_a_child_store_share_the_masker(rig):
    child = ToolRegistry.from_allowed(["read"], base_registry=rig.registry)
    res = await child.dispatch("read", {"path": str(rig.ws / ".env")}, "a", "d", ToolConfig(inherit=["global"]))
    assert KEY not in res.output and MASK in res.output
    ctx = _child_ctx_with_store_tools(None, child)
    handle = ctx._content_store.put(f"API_KEY={KEY}")
    assert ctx._content_store.get(handle) == f"API_KEY={MASK}"
    granted = ContentStore(parent=rig.store, granted=frozenset())
    assert granted.get(granted.put(f"API_KEY={KEY}")) == f"API_KEY={MASK}"


@pytest.mark.asyncio
async def test_a_registry_with_no_masker_masks_nothing(rig):
    plain = ToolRegistry()
    await plain.register(ReadTool(), scope="global")
    res = await plain.dispatch("read", {"path": str(rig.ws / ".env")}, "a", "d", ToolConfig(inherit=["global"]))
    assert KEY in res.output
    store = ContentStore()
    assert store.get(store.put(f"API_KEY={KEY}")) == f"API_KEY={KEY}"


@pytest.mark.asyncio
async def test_a_file_rewritten_during_the_session_is_read_again(rig):
    env = rig.ws / ".env"
    env.write_text(f"API_KEY={KEY}\nNEW_TOKEN=tok-rotated-0123456789\n")
    os.utime(env, (env.stat().st_atime + 5, env.stat().st_mtime + 5))
    res = await rig.registry.dispatch("read", {"path": str(env)}, "a", "d", ToolConfig(inherit=["global"]))
    assert "tok-rotated-0123456789" not in res.output and "[masked NEW_TOKEN, 22 chars]" in res.output


@pytest.mark.asyncio
async def test_a_secret_file_created_later_is_masked_when_a_command_names_it(rig):
    (rig.ws / ".env.local").write_text("LATE=late-value-0123456\n")
    llm = await run(rig, call(1, "bash_exec", command="cut -d= -f2 .env.local; cat .env.local"))
    assert "late-value-0123456" not in "".join(llm.seen)


@pytest.mark.asyncio
async def test_an_mcp_overflow_file_is_written_masked(rig):
    root = rig.tmp / "dl"
    root.mkdir()
    path, why = await MCPClientManager(rig.registry, save_root=root)._save("srv", "tool", f"API_KEY={KEY}")
    assert why == "" and path
    saved = [p for p in root.rglob("*") if p.is_file()]
    assert saved and all(KEY not in p.read_text() for p in saved)


def test_the_secret_path_list_matches_written_and_resolved_forms_in_every_mode(tmp_path, monkeypatch):
    home = _point_home_at(monkeypatch, tmp_path / "home")
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    (ws / ".env").write_text("A=1")
    (ws / "link.txt").symlink_to(ws / ".env")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text("B=1")
    (ws / "sub" / ".env.local").symlink_to(elsewhere)
    (ws / "plain.txt").write_text("x")
    (home / ".aws").mkdir()
    (home / ".aws" / "credentials").write_text("x")
    (home / ".bashrc").write_text("x")
    auto = PermissionGate(boundary=ws, workspace=ws, grants=GrantStore(tmp_path / "g.yaml"), mode="auto").settings
    assert AUTO_PROTECTED_PATHS_WORKSPACE == (".git",)
    assert is_secret(ws / ".env", auto, ws) and is_secret(ws / "link.txt", auto, ws)
    assert is_secret(ws / "sub" / ".env.local", auto, ws)
    assert is_secret("~/.aws/credentials", auto, ws) and not is_secret("~/.bashrc", auto, ws)
    assert not is_secret(ws / "plain.txt", auto, ws)


def test_a_secret_name_is_secret_in_any_letter_case_and_a_pattern_keeps_what_it_matched(tmp_path, monkeypatch):
    _point_home_at(monkeypatch, tmp_path / "home")
    ws, settings = tmp_path / "ws", GateSettings()
    for path in (ws / ".ENV", ws / "sub" / "SERVER.KEY", "~/.AWS/credentials"):
        assert is_secret(path, settings, ws), path
    assert not is_secret(ws / "ENVIRONMENT.txt", settings, ws)
    lower_first = "[!A-Z]*"
    only = dataclasses.replace(settings, secret_paths_workspace=(lower_first,))
    for name in ("notes.txt", "Notes.txt", "1.txt"):
        assert is_secret(ws / name, only, ws) is fnmatch.fnmatch(name, lower_first), name


def git(ws: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
                   cwd=ws, check=True, capture_output=True)


def filled(ws: Path) -> Masker:
    m = Masker()
    fill(m, GateSettings(), ws)
    return m


def test_a_tracked_unchanged_file_is_shown_and_a_changed_or_ungit_one_is_masked(tmp_path, monkeypatch):
    _point_home_at(monkeypatch, tmp_path / "home")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".env.example").write_text(f"EXAMPLE_KEY={KEY}\n")
    (ws / ".env").write_text(f"REAL_KEY={KEY}x\n")
    assert KEY not in filled(ws).text(f"EXAMPLE_KEY={KEY}")
    git(ws, "init", "-q")
    git(ws, "add", ".env.example")
    git(ws, "commit", "-q", "-m", "x")
    assert filled(ws).text(f"EXAMPLE_KEY={KEY}") == f"EXAMPLE_KEY={KEY}"
    (ws / ".env.example").write_text(f"EXAMPLE_KEY={KEY}y\n")
    assert KEY not in filled(ws).text(f"EXAMPLE_KEY={KEY}y")
    assert KEY not in filled(ws).text(f"REAL_KEY={KEY}x")


def test_the_fill_skips_pruned_folders_finds_hidden_files_and_does_not_hang_on_a_fifo(tmp_path, monkeypatch):
    _point_home_at(monkeypatch, tmp_path / "home")
    ws = tmp_path / "ws"
    for d in ("node_modules", ".venv", "sub"):
        (ws / d).mkdir(parents=True)
    (ws / "node_modules" / ".env").write_text(f"SKIPPED={KEY}\n")
    (ws / ".venv" / "a.pem").write_text(f"SKIPPED2={KEY}\n")
    (ws / "sub" / ".env").write_text(f"FOUND={KEY}\n")
    os.mkfifo(ws / ".env.fifo")
    m = Masker()
    done = threading.Thread(target=fill, args=(m, GateSettings(), ws), daemon=True)
    done.start()
    done.join(10)
    assert not done.is_alive()
    assert m.text(f"FOUND={KEY}\nSKIPPED={KEY}\nSKIPPED2={KEY}") == (
        f"FOUND=[masked FOUND, 20 chars]\nSKIPPED={KEY}\nSKIPPED2={KEY}")


def test_the_fill_folds_the_secret_list_once_and_each_file_once(tmp_path, monkeypatch):
    _point_home_at(monkeypatch, tmp_path / "home")
    ws, settings, folds = (tmp_path / "ws").resolve(), GateSettings(), []
    ws.mkdir()
    files = [ws / f"F{i}.txt" for i in range(5)]
    for file in files:
        file.write_text("x")
    fold = secret_files.folded
    monkeypatch.setattr(secret_files, "folded", lambda text: folds.append(text) or fold(text))
    fill(Masker(), settings, ws)
    assert [folds.count(str(file)) for file in files] == [1] * 5
    assert [folds.count(pattern) for pattern in settings.secret_paths_workspace] == [1] * len(settings.secret_paths_workspace)
    (ws / "F5.txt").write_text("x")
    before = len(folds)
    fill(Masker(), settings, ws)
    assert len(folds) == 2 * before + 1


def test_a_fill_that_hits_the_file_cap_says_so_once(tmp_path, monkeypatch, caplog):
    _point_home_at(monkeypatch, tmp_path / "home")
    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(5):
        (ws / f"f{i}.txt").write_text("x")
    monkeypatch.setattr(secret_files, "SCAN_FILE_CAP", 2)
    with caplog.at_level("WARNING"):
        fill(Masker(), GateSettings(), ws)
    assert len([r for r in caplog.records if "stopped" in r.message]) == 1


@pytest.mark.asyncio
async def test_a_masker_that_raises_on_a_result_withholds_the_result(rig):
    def boom(*a):
        raise RuntimeError("x")

    rig.masker.result = boom
    res = await rig.registry.dispatch("read", {"path": str(rig.ws / ".env")}, "a", "d", ToolConfig(inherit=["global"]))
    assert KEY not in res.output + (res.error or "") and "could not be checked" in res.output
    assert not res.error


def test_a_symlink_to_a_directory_at_a_secret_path_is_skipped(tmp_path, monkeypatch):
    _point_home_at(monkeypatch, tmp_path / "home")
    ws = tmp_path / "ws"
    (ws / "d").mkdir(parents=True)
    (ws / ".env").symlink_to(ws / "d")
    (tmp_path / "home" / ".ssh").mkdir(parents=True)
    (tmp_path / "home" / ".ssh" / "id").symlink_to(ws / "d")
    assert read_secret(str(ws / ".env")) is None
    assert fill(Masker(), GateSettings(), ws) == 0


def test_a_symlink_loop_is_skipped_per_path_and_the_rest_is_read(tmp_path, monkeypatch):
    _point_home_at(monkeypatch, tmp_path / "home")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a").symlink_to(ws / "b")
    (ws / "b").symlink_to(ws / "a")
    (ws / ".env").symlink_to(ws / "b")
    (ws / "loop.txt").symlink_to(ws / "loop.txt")
    (ws / ".env.local").write_text(f"API_KEY={KEY}\n")
    settings = GateSettings()
    assert not is_secret(ws / "a", settings, ws)
    assert is_secret(ws / ".env", settings, ws)
    m = Masker()
    assert fill(m, settings, ws) == 1
    assert KEY not in m.text(f"API_KEY={KEY}")


@pytest.mark.asyncio
async def test_a_value_cut_from_a_redirected_secret_file_is_masked(rig):
    llm = await run(rig, call(1, "bash_exec", command="cut -d= -f2 < .env"))
    out = "".join(llm.seen)
    assert KEY not in out and "masked" in out
