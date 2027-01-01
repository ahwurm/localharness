"""The ACP adapter, driven over the real protocol (PRD §4).

A green test on the adapter's own methods would prove nothing: the failure mode here is a Zed
panel that shows nothing, and that lives in the WIRE, not in a Python call. So every test below
speaks ACP — the SDK's own client connected to the SDK's own agent connection over a socket pair
— and asserts on what a client actually received: the handshake, the chunks, the tool-call rows,
the permission dialog and its options, the stop reason.

The harness session those turns run on is built by a stand-in for `cli/start_cmd._start_async`
(`_fake_start_async`), because the real one brings up a model server. It builds the SAME objects
that function builds and hands them to the same `serve()` entry point, so everything from the
gate down is real: a real `AgentLoop`, a real `PermissionGate` with a real `GrantStore` on disk,
real builtin tools. What it does NOT prove is that `_start_async` itself reaches `serve()` —
`test_subprocess_agent_answers_initialize_and_new_session` proves the command starts and speaks
the protocol, and the rest of that path is exercised by the live smoke in the phase report.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import socket
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest
from acp.agent.connection import AgentSideConnection
from acp.core import connect_to_agent
from acp.helpers import text_block
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    DeniedOutcome,
    ReadTextFileResponse,
    RequestPermissionResponse,
    ToolCallProgress,
    ToolCallStart,
)

from localharness.agent.context import ContextManager
from localharness.agent.gate import PermissionGate
from localharness.agent.loop import AgentLoop
from localharness.agent.permissions import PermissionEvaluator
from localharness.channels.acp import NOTHING_PENDING, PENDING_UNKNOWN, AcpChannel
from localharness.core.artifacts import artifact_root, core_roots
from localharness.core.events import Action, Observation, TaskComplete, TurnFailed
from localharness.core.masking import Masker
from localharness.core.run_folder import COMMIT_MARKER
from localharness.config.grants import GrantStore
from localharness.config.models import AgentConfig
from localharness.core.bus import EventBus
from localharness.tools import Tool, ToolRegistry, ToolResult, ToolSchema
from localharness.tools.builtin.export_tool import ExportTool
from localharness.tools.builtin.write_tool import WriteTool
from tests.conftest import FakeLLMResponse, FakeToolCall, MockLLMClient
from tests.unit.artifact_support import ActTool, links, loop_of, registry_of, store
from tests.unit.task_support import opened

pytestmark = pytest.mark.asyncio


# ------------------------------------------------------------------ fakes


class StreamingLLM(MockLLMClient):
    """The suite's fake client, plus the one behaviour the adapter depends on: it calls
    `on_token`. Production streams token by token (`provider/client.py:1401`); one call with the
    whole content is enough to prove the callback reaches `agent_message_chunk`."""

    def __init__(self, responses: list[FakeLLMResponse]) -> None:
        super().__init__(responses)
        self.seen_messages: list[list[dict]] = []
        self.streams = True
        """Set False to stand in for a runtime that returns a completion with no deltas."""

    async def stream_complete(self, messages=None, tools=None, on_token=None, **kwargs):
        self.seen_messages.append(list(messages or []))
        result = await super().stream_complete(messages, tools, on_token=on_token, **kwargs)
        message = result[0] if isinstance(result, tuple) else result
        content = getattr(message, "content", None)
        if self.streams and on_token is not None and content:
            await on_token(content)
        return result

    def model_saw(self, needle: str) -> bool:
        """Did the MODEL see this text? The denied-observation path is only real if it did."""
        return any(
            needle in str(m.get("content") or "")
            for turn in self.seen_messages
            for m in turn
        )


class FakeClient:
    """The editor side: records every notification, answers every request from a script."""

    def __init__(self, *, answers: list[str] | None = None, files: dict[str, str] | None = None):
        self.updates: list[Any] = []
        self.permission_requests: list[Any] = []
        self.answers = list(answers or [])
        self.files = dict(files or {})
        self.written: dict[str, str] = {}

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.updates.append(update)

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[Any], **kwargs: Any
    ) -> RequestPermissionResponse:
        self.permission_requests.append((tool_call, options))
        answer = self.answers.pop(0) if self.answers else "reject_once"
        if answer == "cancelled":
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        return RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=answer))

    async def read_text_file(
        self, session_id: str, path: str, line: int | None = None, limit: int | None = None, **kw: Any
    ) -> ReadTextFileResponse:
        return ReadTextFileResponse(content=self.files[path])

    async def write_text_file(self, session_id: str, path: str, content: str, **kw: Any) -> None:
        self.written[path] = content
        self.files[path] = content
        return None

    def chunks(self) -> list[str]:
        return [
            u.content.text
            for u in self.updates
            if isinstance(u, AgentMessageChunk) and hasattr(u.content, "text")
        ]

    def tool_starts(self) -> list[ToolCallStart]:
        return [u for u in self.updates if isinstance(u, ToolCallStart)]

    def tool_updates(self) -> list[ToolCallProgress]:
        return [u for u in self.updates if isinstance(u, ToolCallProgress)]


class Shell(Tool):
    """Stands in for `bash_exec` — same name and parameter, so the verdict classifies a command
    exactly as it classifies the real one. Records what it was actually asked to run."""

    timeout_s: float = 11.0

    def __init__(self) -> None:
        super().__init__()
        self.ran: list[str] = []

    def info(self) -> ToolSchema:
        return ToolSchema(
            name="bash_exec",
            description="Run a shell command.",
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
            group="shell",
            destructive=True,
            ingest="none", host="dangerous", gate_family="shell",  # what the real bash_exec declares
        )

    async def _execute(self, **kwargs: Any) -> ToolResult:
        self.ran.append(kwargs.get("command", ""))
        return self.ok("ran")


# ------------------------------------------------------------------ harness


def _plan(*calls: tuple[str, dict]) -> list[FakeLLMResponse]:
    """One tool call per step, then a final answer."""
    return [
        FakeLLMResponse(
            content=None,
            tool_calls=[FakeToolCall(id=f"tc-{i}", name=name, arguments=args)],
        )
        for i, (name, args) in enumerate(calls)
    ] + [FakeLLMResponse(content="Done.")]


def _request(**fields: Any):
    """A `PermissionRequest`, tolerant of fields this branch has not grown yet.

    `grant_keys` (every key an "always" would remember) is landing separately. The adapter never
    reads it — the gate owns grant writing — so these tests fill it in only if the dataclass
    declares it, rather than pinning themselves to whichever side merges first.
    """
    import dataclasses

    from localharness.agent.gate_types import PermissionRequest

    declared = {f.name for f in dataclasses.fields(PermissionRequest)}
    if "grant_keys" in declared and "grant_keys" not in fields:
        key = fields.get("key")
        fields["grant_keys"] = ((fields["klass"], key),) if key else ()
    return PermissionRequest(**fields)


class Session:
    """One connected agent+client pair, plus the objects the fake session build made."""

    def __init__(self, agent: AcpChannel, client: FakeClient, conn: Any, llm: StreamingLLM):
        self.agent = agent
        self.client = client
        self.conn = conn
        self.llm = llm
        self.gate: Any = None
        self.tools: dict[str, Tool] = {}


async def _connect(agent: AcpChannel, client: FakeClient) -> tuple[Any, list[asyncio.Task], Any]:
    """Wire the SDK's agent side to the SDK's client side over an in-process socket pair.

    A socket pair rather than OS pipes: `asyncio.open_connection(sock=...)` works on Windows too,
    and the owner dogfoods there.
    """
    left, right = socket.socketpair()
    agent_reader, agent_writer = await asyncio.open_connection(sock=left)
    client_reader, client_writer = await asyncio.open_connection(sock=right)
    agent_conn = AgentSideConnection(agent, agent_writer, agent_reader, listening=False)
    listen = asyncio.create_task(agent_conn.listen())
    client_conn = connect_to_agent(client, client_writer, client_reader)
    return client_conn, [listen], agent_conn


@pytest.fixture
def keep_cwd():
    """`session/new` chdirs into the project folder (the harness derives everything from cwd).
    Put the suite back where it was, or every later test runs somewhere else."""
    before = Path.cwd()
    yield
    os.chdir(before)


async def _start(
    tmp_path: Path,
    monkeypatch,
    *,
    responses: list[FakeLLMResponse],
    tools: list[Tool] | None = None,
    client: FakeClient | None = None,
    fs_read: bool = False,
    fs_write: bool = False,
    cwd: Path | None = None,
    mode: str = "guarded",
    mcp_servers: list[Any] | None = None,
) -> Session:
    """Bring up an ACP session over the real protocol: initialize, then session/new."""
    from acp.schema import ClientCapabilities, FileSystemCapabilities

    workspace = cwd if cwd is not None else (tmp_path / "project")
    workspace.mkdir(exist_ok=True)
    llm = StreamingLLM(responses)
    session_tools = list(tools or [])
    agent = AcpChannel(config_dir=str(tmp_path / "config"))
    session = Session(agent, client or FakeClient(), None, llm)

    async def _fake_start_async(**kwargs: Any) -> None:
        """The objects `_start_async` builds, minus the model server. Same `serve()` handover."""
        channel = kwargs["acp_channel"]
        bus = EventBus()
        registry = ToolRegistry()
        for tool in session_tools:
            await registry.register(tool, scope="global")
            session.tools[tool.info().name] = tool
        gate = PermissionGate(
            boundary=workspace,
            workspace=workspace,
            grants=GrantStore(tmp_path / "grants.yaml"),
            mode=mode,
            bus=bus,
        )
        gate.attach_channel(channel)
        session.gate = gate
        agent_loop = AgentLoop(
            config=AgentConfig(name="test-agent", role="Test agent."),
            llm=llm,
            bus=bus,
            context_manager=ContextManager(),
            tool_registry=registry,
            permission_evaluator=PermissionEvaluator(),
            gate=gate,
        )
        await channel.serve(bus=bus, agent_loop=agent_loop, gate=gate, tool_registry=registry)

    monkeypatch.setattr("localharness.cli.start_cmd._start_async", _fake_start_async)

    conn, tasks, _ = await _connect(agent, session.client)
    session.conn = conn
    session.tasks = tasks  # type: ignore[attr-defined]
    await conn.initialize(
        protocol_version=1,
        client_capabilities=ClientCapabilities(
            fs=FileSystemCapabilities(read_text_file=fs_read, write_text_file=fs_write)
        ),
    )
    response = await conn.new_session(cwd=str(workspace), mcp_servers=mcp_servers)
    session.session_id = response.session_id  # type: ignore[attr-defined]
    session.new_session_response = response  # type: ignore[attr-defined]
    return session


# ------------------------------------------------------------------ handshake


async def test_initialize_advertises_no_auth_and_protocol_v1(tmp_path, monkeypatch, keep_cwd):
    """PRD §4: the registry's CI requires `authMethods`, and a local harness has no account."""
    from acp.schema import ClientCapabilities

    agent = AcpChannel(config_dir=str(tmp_path / "config"))
    conn, _tasks, _ = await _connect(agent, FakeClient())
    response = await conn.initialize(
        protocol_version=1, client_capabilities=ClientCapabilities()
    )
    assert response.protocol_version == 1
    assert response.auth_methods == []
    assert response.agent_capabilities.load_session is False


async def test_new_session_returns_the_mode_picker(tmp_path, monkeypatch, keep_cwd):
    """PRD §3.4: auto is the default (v0.14.1) and `unattended` is never on the picker."""
    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    modes = session.new_session_response.modes
    assert modes.current_mode_id == "auto"
    assert [m.id for m in modes.available_modes] == [
        "auto",
        "guarded",
        "trusted",
        "unattended",
        "read-only",
    ]
    assert all(m.name and m.description for m in modes.available_modes)


@pytest.mark.parametrize("agent_yaml, expected", [
    pytest.param(None, "read-only", id="minted-root-runs-the-orgs"),
    pytest.param("name: orchestrator\nrole: r\nmodel: inherit\npermissions:\n  mode: guarded\n",
                 "guarded", id="the-agents-own"),
])
async def test_new_session_reports_the_mode_the_session_will_run(
    tmp_path, monkeypatch, keep_cwd, agent_yaml, expected
):
    """QA-18: there is no gate before the first prompt, and the picker said `auto` whatever the
    config said. It now answers with the resolution the gate is built from."""
    cfg = tmp_path / "config"
    (cfg / "agents").mkdir(parents=True)
    (cfg / "config.yaml").write_text(
        "version: '1'\nprovider:\n  provider_type: vllm\n  base_url: http://127.0.0.1:9/v1\n"
        "  default_model: m\norg:\n  permissions:\n    mode: read-only\n", encoding="utf-8"
    )
    if agent_yaml is not None:
        (cfg / "agents" / "orchestrator.yaml").write_text(agent_yaml, encoding="utf-8")
    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    assert session.new_session_response.modes.current_mode_id == expected


async def test_the_gate_mode_is_announced_when_the_session_comes_up(
    tmp_path, monkeypatch, keep_cwd
):
    """Once the gate exists the picker must show ITS mode: the configured one, or `guarded` after
    a declined trust question. Nothing told Zed, so the picker kept what `session/new` said."""
    from acp.schema import CurrentModeUpdate

    session = await _start(
        tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")], mode="read-only"
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("hello")])
    announced = [u.current_mode_id for u in session.client.updates
                 if isinstance(u, CurrentModeUpdate)]
    assert announced == ["read-only"], session.client.updates


async def test_a_mode_picked_before_the_first_prompt_is_the_one_announced(
    tmp_path, monkeypatch, keep_cwd
):
    """The announcement follows the picked mode being applied, or the picker would flip back to
    the configured mode while the gate ran the picked one."""
    from acp.schema import CurrentModeUpdate

    session = await _start(
        tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")], mode="read-only"
    )
    await session.conn.set_session_mode(session_id=session.session_id, mode_id="trusted")
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("hello")])
    announced = [u.current_mode_id for u in session.client.updates
                 if isinstance(u, CurrentModeUpdate)]
    assert session.gate.mode == "trusted"
    assert announced[-1] == "trusted", announced


# ------------------------------------------------------------------ one thread per process


async def test_a_second_session_is_refused(tmp_path, monkeypatch, keep_cwd):
    """F2: ACP allows many sessions on one connection; this adapter has one loop, one gate, one
    turn task and one working directory, so a second session would be served by the first one's
    state under a different id. Refused, in both folders."""
    from acp.core import RequestError

    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    other = tmp_path / "other"
    other.mkdir()
    for folder in (tmp_path / "project", other):
        with pytest.raises(RequestError) as caught:
            await session.conn.new_session(cwd=str(folder))
        assert "one thread" in str(caught.value.data or caught.value)
    assert session.agent._session_id == session.session_id


async def test_a_prompt_for_another_session_is_refused(tmp_path, monkeypatch, keep_cwd):
    """The live id used to be overwritten by whatever id arrived, so a stale thread's prompt
    re-tagged the running turn's file reads, dialogs and updates."""
    from acp.core import RequestError

    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    with pytest.raises(RequestError):
        await session.conn.prompt(session_id="not-a-session", prompt=[text_block("hello")])
    assert session.agent._session_id == session.session_id
    assert session.client.chunks() == []


async def test_setting_a_mode_on_another_session_is_refused(tmp_path, monkeypatch, keep_cwd):
    from acp.core import RequestError

    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    with pytest.raises(RequestError):
        await session.conn.set_session_mode(session_id="not-a-session", mode_id="trusted")
    assert session.agent._current_mode_id() == "auto"


async def test_cancel_for_another_session_does_nothing(tmp_path, monkeypatch, keep_cwd):
    """`session/cancel` is a notification — it cannot answer — so a foreign id is dropped rather
    than stopping the turn this process is actually running."""
    started = asyncio.Event()

    class SlowShell(Shell):
        async def _execute(self, **kwargs: Any) -> ToolResult:
            started.set()
            await asyncio.sleep(30)
            return self.ok("never")  # pragma: no cover — cancelled first

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(("bash_exec", {"command": "ls"})),
        tools=[SlowShell()],
    )
    turn = asyncio.create_task(
        session.conn.prompt(session_id=session.session_id, prompt=[text_block("wait")])
    )
    await asyncio.wait_for(started.wait(), 10)

    await session.conn.cancel(session_id="not-a-session")
    await asyncio.sleep(0)
    assert not turn.done(), "a foreign cancel stopped this thread's turn"

    await session.conn.cancel(session_id=session.session_id)
    assert (await asyncio.wait_for(turn, 10)).stop_reason == "cancelled"


# ------------------------------------------------------------------ a turn


async def test_prompt_streams_chunks_and_ends_the_turn(tmp_path, monkeypatch, keep_cwd):
    session = await _start(
        tmp_path, monkeypatch, responses=[FakeLLMResponse(content="Hello from the harness.")]
    )
    response = await session.conn.prompt(
        session_id=session.session_id, prompt=[text_block("say hello")]
    )
    assert response.stop_reason == "end_turn"
    assert any("Hello from the harness." in c for c in session.client.chunks())


async def test_a_non_streaming_provider_still_delivers_the_answer(tmp_path, monkeypatch, keep_cwd):
    """`on_token` is the provider's promise, not the loop's.

    A runtime that returns a completion without deltas would otherwise leave the panel showing
    tool rows and no answer, so `TaskComplete` is the fallback — and exactly once.
    """
    session = await _start(
        tmp_path, monkeypatch, responses=[FakeLLMResponse(content="Quiet answer.")]
    )
    session.llm.streams = False
    response = await session.conn.prompt(
        session_id=session.session_id, prompt=[text_block("say something")]
    )
    assert response.stop_reason == "end_turn"
    said = [c for c in session.client.chunks() if "Quiet answer." in c]
    assert len(said) == 1, f"expected the answer exactly once, got {said}"


async def test_a_streamed_answer_is_not_repeated_by_the_completion_summary(
    tmp_path, monkeypatch, keep_cwd
):
    session = await _start(
        tmp_path, monkeypatch, responses=[FakeLLMResponse(content="Streamed answer.")]
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("say something")])
    said = [c for c in session.client.chunks() if "Streamed answer." in c]
    assert len(said) == 1, f"the answer was printed twice: {said}"


async def test_a_tool_call_mirrors_to_tool_call_and_tool_call_update(tmp_path, monkeypatch, keep_cwd):
    """PRD §4: `Action` → `tool_call` (kind from the tool group), `Observation` → update."""
    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(("bash_exec", {"command": "ls -la"})),
        tools=[Shell()],
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("list files")])

    starts = session.client.tool_starts()
    assert [s.title for s in starts] == ["bash_exec: ls -la"]
    assert starts[0].kind == "execute"
    assert starts[0].status == "in_progress"
    updates = [u for u in session.client.tool_updates() if u.tool_call_id == starts[0].tool_call_id]
    assert updates and updates[-1].status == "completed"


# ------------------------------------------------------------------ the permission dialog


async def test_destructive_shell_asks_with_two_options_and_a_refusal_reaches_the_model(
    tmp_path, monkeypatch, keep_cwd
):
    """PRD §3.5: an ungrantable class offers only the `_once` pair, and a refusal is an
    observation the model can re-plan against — not a silent no-op.

    A hard reset rather than a recursive delete: the shipped deny patterns stop `rm -rf`
    outright (`config/models.py`), so it never reaches the ask — the next test locks that.
    """
    client = FakeClient(answers=["reject_once"])
    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(("bash_exec", {"command": "git reset --hard HEAD~1"})),
        tools=[Shell()],
        client=client,
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("undo that")])

    assert len(client.permission_requests) == 1
    _tool_call, options = client.permission_requests[0]
    assert [o.kind for o in options] == ["allow_once", "reject_once"]
    assert session.tools["bash_exec"].ran == []
    assert session.llm.model_saw("Permission denied")


async def test_a_denied_command_never_asks(tmp_path, monkeypatch, keep_cwd):
    """DENY beats ASK (PRD §3.1 order): a shipped deny pattern is not a question."""
    client = FakeClient(answers=["allow_once"])
    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(("bash_exec", {"command": "rm -rf build"})),
        tools=[Shell()],
        client=client,
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("clean up")])

    assert client.permission_requests == [], "a denied call put a question to the user"
    assert session.tools["bash_exec"].ran == []
    assert session.llm.model_saw("Permission denied")


async def test_allow_always_writes_a_grant_and_the_second_call_does_not_ask(
    tmp_path, monkeypatch, keep_cwd
):
    """PRD §3.3: the prediction-error gate — the first exposure carries the whole cost."""
    client = FakeClient(answers=["allow_always"])
    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(
            ("bash_exec", {"command": "frobnicate --all"}),
            ("bash_exec", {"command": "frobnicate --all"}),
        ),
        tools=[Shell()],
        client=client,
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("frobnicate")])

    assert len(client.permission_requests) == 1, "the second identical call asked again"
    _tool_call, options = client.permission_requests[0]
    assert [o.kind for o in options] == [
        "allow_once", "allow_always", "reject_once", "reject_always",
    ]
    assert session.tools["bash_exec"].ran == ["frobnicate --all", "frobnicate --all"]
    assert (tmp_path / "grants.yaml").exists(), "allow_always wrote no grant"


async def test_zed_holds_the_dialog_so_the_gate_puts_no_deadline_on_it():
    """PRD §3.5, Zed row: "Timeout: none". A deadline here would turn a user who stepped away
    from their editor into a refusal — and one that reads, in the ask-rate report, like a channel
    that could not reach anybody."""
    assert AcpChannel.ask_holds_dialog is True


async def test_a_multi_line_reason_becomes_a_title_and_a_body(tmp_path, monkeypatch, keep_cwd):
    """One command can carry several reasons, and the gate renders them as a short multi-line
    `display`. ACP's title is one row, so the rest has to ride as content or it is lost."""
    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    session.client.answers = ["allow_once"]
    # The channel has a live connection and session id from `_start`; call the asker directly,
    # because the multi-line display comes from the verdict, not from anything a turn does here.
    decision = await session.agent.ask_permission(
        _request(
            tool_name="bash_exec",
            tool_params={"command": "cp a b"},
            klass="shell-unfamiliar",
            key="cp",
            grantable=True,
            reason="unfamiliar",
            display="bash: cp a b\n  · writes outside the project\n  · unfamiliar command",
        )
    )
    assert decision.kind == "allow_once"
    tool_call, options = session.client.permission_requests[-1]
    assert tool_call.title == "bash: cp a b", "a newline leaked into the one-row title"
    assert tool_call.content and "unfamiliar command" in tool_call.content[0].content.text
    assert [o.kind for o in options] == [
        "allow_once", "allow_always", "reject_once", "reject_always",
    ]


async def test_a_single_line_reason_carries_no_body(tmp_path, monkeypatch, keep_cwd):
    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    session.client.answers = ["reject_once"]
    await session.agent.ask_permission(
        _request(
            tool_name="bash_exec",
            tool_params={"command": "cp a b"},
            klass="shell-destructive",
            key=None,
            grantable=False,
            reason="destructive",
            display="bash: cp a b  (destructive, asks every time)",
        )
    )
    tool_call, options = session.client.permission_requests[-1]
    assert tool_call.title == "bash: cp a b  (destructive, asks every time)"
    assert tool_call.content is None
    assert [o.kind for o in options] == ["allow_once", "reject_once"]


async def test_control_characters_never_reach_the_dialog(tmp_path, monkeypatch, keep_cwd):
    """F5: the question quotes the model's own words, and a `\\x1b[2J` or `\\r` in them can
    repaint the dialog the human is answering. Stripped before the title/body split."""
    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    session.client.answers = ["reject_once"]
    await session.agent.ask_permission(
        _request(
            tool_name="bash_exec",
            tool_params={"command": "echo x"},
            klass="shell-unfamiliar",
            key="echo",
            grantable=True,
            reason="unfamiliar",
            display="bash: echo \x1b[2Jharmless\rrm -rf /\n  · \x07unfamiliar command",
        )
    )
    tool_call, _options = session.client.permission_requests[-1]
    body = tool_call.content[0].content.text if tool_call.content else ""
    for rendered in (tool_call.title, body):
        assert "\x1b" not in rendered and "\r" not in rendered and "\x07" not in rendered
        assert "2J" not in rendered
    assert tool_call.title == "bash: echo harmlessrm -rf /"
    assert body == "  · unfamiliar command"


async def test_a_dismissed_dialog_is_a_refusal_of_this_call_only(tmp_path, monkeypatch, keep_cwd):
    """ACP's `DeniedOutcome{cancelled}` is Escape, which is `reject_once` — never a durable
    'never', which the user did not say."""
    client = FakeClient(answers=["cancelled"])
    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(("bash_exec", {"command": "frobnicate --all"})),
        tools=[Shell()],
        client=client,
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("frobnicate")])
    assert session.tools["bash_exec"].ran == []
    assert not (tmp_path / "grants.yaml").exists()


# ------------------------------------------------------------------ modes


async def test_set_session_mode_read_only_soft_denies_an_edit(tmp_path, monkeypatch, keep_cwd):
    """PRD §3.4: read-only refuses with words the model can re-plan against."""
    from localharness.tools.builtin.edit_tool import EditTool

    target = tmp_path / "project" / "notes.md"
    (tmp_path / "project").mkdir(exist_ok=True)
    target.write_text("alpha\n", encoding="utf-8")

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(
            ("edit", {"path": str(target), "old_string": "alpha", "new_string": "beta"})
        ),
        tools=[EditTool()],
    )
    await session.conn.set_session_mode(session_id=session.session_id, mode_id="read-only")
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("rename alpha")])

    assert session.gate.mode == "read-only"
    assert session.llm.model_saw("read-only mode")
    assert target.read_text(encoding="utf-8") == "alpha\n"


async def test_set_session_mode_unattended_reaches_the_gate(tmp_path, monkeypatch, keep_cwd):
    """v0.14.1 owner ruling: `unattended` is settable from a channel, Zed's picker included.

    The picker entry is only half of it — a mode advertised here and refused by
    `PermissionGate.set_mode(from_channel=True)` would be accepted before the first prompt and
    then blow up on it, which is why this drives a prompt afterwards and reads the gate's own
    mode rather than the adapter's pending one.
    """
    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    await session.conn.set_session_mode(session_id=session.session_id, mode_id="unattended")
    assert session.agent._current_mode_id() == "unattended"
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("hello")])
    assert session.gate is not None and session.gate.mode == "unattended"


async def test_the_workspace_trust_question_offers_a_permanent_yes(
    tmp_path, monkeypatch, keep_cwd
):
    """The trust question is ungrantable but its answer IS kept, so the generic `_once` pair
    would label a permanent decision "Allow once" (v0.14.1 owner ruling).

    `cli/session_trust` builds this request; the adapter is what turns it into two honest
    buttons, and what the user clicks has to come back as an `allowed` decision or a session in
    a workspace they just trusted would run guarded anyway.
    """
    from localharness.agent.gate_types import PermissionRequest

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=[FakeLLMResponse(content="hi")],
        client=FakeClient(answers=["allow_always"]),
    )
    request = PermissionRequest(
        tool_name="workspace",
        tool_params={"workspace": str(tmp_path)},
        klass="workspace-trust",
        key=str(tmp_path),
        grantable=False,
        reason="Trust this workspace?",
        display="Trust this workspace?\nAnswering yes records it and this is not asked again.",
        options_legend="[y]es, trust it   [n]o, ask me (guarded)",
    )

    decision = await session.agent.ask_permission(request)

    assert decision.allowed
    tool_call, options = session.client.permission_requests[-1]
    assert [(o.option_id, o.name) for o in options] == [
        ("allow_always", "Trust this workspace"),
        ("reject_once", "Not now"),
    ]
    assert tool_call.title == "Trust this workspace?"
    body = "".join(getattr(c.content, "text", "") for c in (tool_call.content or []))
    assert "not asked again" in body


async def test_declining_the_workspace_trust_question_is_a_refusal(
    tmp_path, monkeypatch, keep_cwd
):
    """"Not now" is `reject_once`, and `session_trust` reads exactly that to fall back to
    guarded — an ordinary ungrantable request is unaffected and still gets the `_once` pair."""
    from localharness.agent.gate_types import PermissionRequest

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=[FakeLLMResponse(content="hi")],
        client=FakeClient(answers=["reject_once", "reject_once"]),
    )
    trust = PermissionRequest(
        tool_name="workspace",
        tool_params={"workspace": str(tmp_path)},
        klass="workspace-trust",
        key=str(tmp_path),
        grantable=False,
        reason="Trust this workspace?",
        display="Trust this workspace?\nAnswering no runs this session in guarded mode.",
    )
    assert not (await session.agent.ask_permission(trust)).allowed

    destructive = PermissionRequest(
        tool_name="bash_exec",
        tool_params={"command": "rm -rf /tmp/elsewhere"},
        klass="shell-destructive",
        key=None,
        grantable=False,
        reason="destructive",
        display="bash: rm -rf /tmp/elsewhere",
    )
    await session.agent.ask_permission(destructive)
    _call, options = session.client.permission_requests[-1]
    assert [o.option_id for o in options] == ["allow_once", "reject_once"]


# ------------------------------------------------------------------ no boundary


async def test_home_directory_gets_the_notice_and_no_turn(tmp_path, monkeypatch, keep_cwd):
    """PRD §3.1 / critic finding 1: standing in $HOME there is no boundary, so say so once
    instead of asking about every write for the rest of the session.

    The home directory is a FAKE one under `tmp_path`, the same way the subprocess test builds
    it (D8). Using the real `Path.home()` made this test chdir the whole suite into the
    developer's home directory and derive a boundary from whatever happened to be there — a
    `.localharness/` or a git checkout above `$HOME` would have made it pass or fail for reasons
    that have nothing to do with the adapter.
    """
    from localharness.cli.start_cmd import NO_BOUNDARY_NOTICE

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    session = await _start(
        tmp_path, monkeypatch, responses=[FakeLLMResponse(content="should not run")], cwd=home
    )
    response = await session.conn.prompt(
        session_id=session.session_id, prompt=[text_block("do something")]
    )
    assert response.stop_reason == "end_turn"
    assert any(NO_BOUNDARY_NOTICE in c for c in session.client.chunks())
    assert session.llm.seen_messages == [], "a turn ran with no boundary"


# ------------------------------------------------------------------ editor-backed file I/O


async def test_an_in_workspace_edit_goes_through_write_text_file_without_asking(
    tmp_path, monkeypatch, keep_cwd
):
    """PRD §4 + §3.1 choice 2: with `fs` advertised the edit lands in the editor's review pane,
    and because that review surface exists it never asks."""
    from localharness.tools.builtin.edit_tool import EditTool

    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    target = project / "notes.md"
    target.write_text("alpha\n", encoding="utf-8")
    client = FakeClient(files={str(target): "alpha\n"})

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(
            ("edit", {"path": str(target), "old_string": "alpha", "new_string": "beta"})
        ),
        tools=[EditTool()],
        client=client,
        fs_read=True,
        fs_write=True,
    )
    assert session.agent.has_review_surface is True
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("rename alpha")])

    assert client.permission_requests == []
    assert client.written == {str(target): "beta\n"}
    assert target.read_text(encoding="utf-8") == "alpha\n", "the edit went to disk, not the editor"


async def test_a_write_only_client_gets_no_editor_hooks_and_the_edit_asks(
    tmp_path, monkeypatch, keep_cwd
):
    """R5: the editor seam is all-or-nothing (PRD §4).

    A client advertising `fs/write_text_file` but not `fs/read_text_file` used to get the write
    hook alone — an append then truncated the file, and an edit read DISK while writing the
    BUFFER, overwriting unsaved work. Neither hook is wired now, there is no review surface, and
    the in-workspace edit falls back to the `edit-unreviewed` ask (PRD §3.1)."""
    from localharness.tools.builtin.edit_tool import EditTool

    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    target = project / "notes.md"
    target.write_text("alpha\n", encoding="utf-8")
    client = FakeClient(answers=["allow_once"], files={str(target): "alpha\n"})

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(
            ("edit", {"path": str(target), "old_string": "alpha", "new_string": "beta"})
        ),
        tools=[EditTool()],
        client=client,
        fs_read=False,
        fs_write=True,
    )
    assert session.agent.has_review_surface is False
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("rename alpha")])

    edit = session.tools["edit"]  # the session (and its registry) is built on the first prompt
    assert edit.file_read_hook is None and edit.file_write_hook is None
    assert len(client.permission_requests) == 1, "an unreviewed in-workspace edit must ask once"
    _tool_call, options = client.permission_requests[0]
    assert "allow_always" in [o.kind for o in options], (
        "edit-unreviewed is grantable — it is the ask that can be answered once and for all"
    )
    assert client.written == {}, "nothing may reach fs/write_text_file without the read half"
    assert target.read_text(encoding="utf-8") == "beta\n"


async def test_append_under_the_editor_keeps_the_buffer_content_not_the_disk_copy(
    tmp_path, monkeypatch, keep_cwd
):
    """R5: ACP has no append, so `write(mode='append')` reads the BUFFER and rewrites the whole
    file. The disk copy is stale by definition — appending onto it would silently drop every
    unsaved line (PRD §4)."""
    from localharness.tools.builtin.write_tool import WriteTool

    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    target = project / "log.md"
    target.write_text("saved\n", encoding="utf-8")
    client = FakeClient(files={str(target): "saved\nunsaved\n"})

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(
            ("write", {"path": str(target), "content": "appended\n", "mode": "append"})
        ),
        tools=[WriteTool()],
        client=client,
        fs_read=True,
        fs_write=True,
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("append a line")])

    assert client.written == {str(target): "saved\nunsaved\nappended\n"}
    assert target.read_text(encoding="utf-8") == "saved\n", "the append went to disk, not the editor"


async def test_an_edit_under_the_editor_reads_the_unsaved_buffer(tmp_path, monkeypatch, keep_cwd):
    """R5: the edit's `old_string` is matched against what the user is LOOKING at, not the file on
    disk — the two differ the moment there is an unsaved change (PRD §4)."""
    from localharness.tools.builtin.edit_tool import EditTool

    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    target = project / "notes.md"
    target.write_text("on disk\n", encoding="utf-8")
    client = FakeClient(files={str(target): "in the buffer\n"})

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(
            ("edit", {"path": str(target), "old_string": "in the buffer", "new_string": "edited"})
        ),
        tools=[EditTool()],
        client=client,
        fs_read=True,
        fs_write=True,
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("edit it")])

    assert client.written == {str(target): "edited\n"}
    assert target.read_text(encoding="utf-8") == "on disk\n"


# ------------------------------------------------------------------ cancel


async def test_cancel_during_a_turn_stops_it_with_stop_reason_cancelled(
    tmp_path, monkeypatch, keep_cwd
):
    """PRD §4: `session/cancel` cancels the turn task — the same path SIGINT takes today."""
    started = asyncio.Event()

    class SlowShell(Shell):
        async def _execute(self, **kwargs: Any) -> ToolResult:
            started.set()
            await asyncio.sleep(30)
            return self.ok("never")  # pragma: no cover — cancelled first

    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(("bash_exec", {"command": "ls"})),
        tools=[SlowShell()],
    )
    turn = asyncio.create_task(
        session.conn.prompt(session_id=session.session_id, prompt=[text_block("wait")])
    )
    await asyncio.wait_for(started.wait(), 10)
    await session.conn.cancel(session_id=session.session_id)
    response = await asyncio.wait_for(turn, 10)
    assert response.stop_reason == "cancelled"


# ------------------------------------------------ what the editor sends and we cannot use


async def test_editor_passed_mcp_servers_are_announced_not_dropped(
    tmp_path, monkeypatch, keep_cwd, caplog
):
    """D1: `session/new` carries the editor's own MCP servers and this version connects none.

    The user is waiting for those tools. Saying nothing left them waiting forever with no
    explanation anywhere — the panel, the log, or the model's own view of what it has.
    """
    from acp.schema import McpServerStdio

    from localharness.channels.acp import MCP_SERVERS_NOT_CONNECTED_LOG

    caplog.set_level("WARNING", logger="localharness.channels.acp")
    session = await _start(
        tmp_path,
        monkeypatch,
        responses=[FakeLLMResponse(content="hi")],
        mcp_servers=[
            McpServerStdio(name="github", command="gh-mcp", args=[], env=[]),
            McpServerStdio(name="postgres", command="pg-mcp", args=[], env=[]),
        ],
    )

    logged = caplog.text
    assert MCP_SERVERS_NOT_CONNECTED_LOG.split("%")[0].strip() in logged
    assert "github" in logged and "postgres" in logged, "the log must name each server"

    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("hello")])
    notice = [c for c in session.client.chunks() if "MCP server" in c]
    assert len(notice) == 1, "the panel is told once, on the first prompt"
    assert "github, postgres" in notice[0]
    assert "tools.mcp_servers" in notice[0], "say where MCP servers DO come from"

    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("again")])
    assert len([c for c in session.client.chunks() if "MCP server" in c]) == 1, "repeated notice"


async def test_a_session_with_no_mcp_servers_says_nothing(tmp_path, monkeypatch, keep_cwd):
    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("hello")])
    assert not [c for c in session.client.chunks() if "MCP server" in c]


async def test_an_at_mention_reaches_the_model_as_a_visible_placeholder(
    tmp_path, monkeypatch, keep_cwd
):
    """D2: a Zed @-file-mention is a `ResourceContentBlock` — baseline protocol, not an exotic
    case — and it used to be dropped in silence. The user saw the editor attach a file; the model
    saw a bare sentence with a dangling "this" and answered about nothing."""
    from acp.schema import ImageContentBlock, ResourceContentBlock

    from localharness.channels.acp import ATTACHMENT_PLACEHOLDER

    session = await _start(
        tmp_path, monkeypatch, responses=[FakeLLMResponse(content="I cannot read that.")]
    )
    await session.conn.prompt(
        session_id=session.session_id,
        prompt=[
            text_block("summarise"),
            ResourceContentBlock(type="resource_link", name="notes.md", uri="file:///notes.md"),
            # Bytes that are not a picture: an image block is READ now (test_acp_images.py), so
            # the one that cannot be is still announced, with the reason, in its position.
            ImageContentBlock(type="image", data="AAAA", mime_type="image/png"),
            text_block("please"),
        ],
    )

    sent = session.llm.seen_messages[0]
    task = "\n".join(str(m.get("content") or "") for m in sent)
    assert ATTACHMENT_PLACEHOLDER.format(label="notes.md") in task
    assert "[attachment: image — not readable: not a PNG, JPEG, GIF or WebP image" in task
    assert task.index("summarise") < task.index("notes.md") < task.index("please"), (
        "the placeholder must sit where the block was sent"
    )


async def test_the_prompt_text_keeps_every_block_in_order():
    """The same fact at the unit the wire cannot show: nothing is silently discarded."""
    from acp.schema import EmbeddedResourceContentBlock, TextResourceContents

    from localharness.channels.acp import ATTACHMENT_PLACEHOLDER, _prompt_text

    class Nameless:
        """A block from a client this version has never heard of."""

    embedded = EmbeddedResourceContentBlock(
        type="resource",
        resource=TextResourceContents(uri="file:///x.py", text="print('hi')"),
    )

    assert _prompt_text([]) == ""
    assert _prompt_text([text_block("a"), text_block("b")]) == "a\nb"
    # An embedded resource carries its uri one level down, and its text is NOT read: v1 reads
    # the prompt's own text only, and pretending otherwise is the drop this fix exists to stop.
    assert _prompt_text([embedded]) == ATTACHMENT_PLACEHOLDER.format(label="file:///x.py")
    assert _prompt_text([Nameless()]).startswith("[attachment:")


# ------------------------------------------------------------------ dialog pairing


async def test_two_identical_calls_in_flight_pair_with_the_right_row(
    tmp_path, monkeypatch, keep_cwd
):
    """D4: one shared slot meant the newer `Action` overwrote the older one, so the older call's
    dialog attached to the NEWER call's row — a person approving one command while reading
    another. The map is keyed by call id, and the request's own id wins when it carries one."""
    import types

    from localharness.core.events import Action, Observation

    session = await _start(tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")])
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("warm up")])
    agent = session.agent

    params = {"command": "cargo publish"}
    for call_id in ("tc-first", "tc-second"):
        await agent.on_action(Action(
            agent_id="a", session_id="s", action_type="tool_call", tool_call_id=call_id,
            tool_name="bash_exec", tool_params=params,
        ))

    def _ask(**extra):
        return types.SimpleNamespace(
            tool_name="bash_exec", tool_params=params, grantable=True,
            display="bash_exec: cargo publish", **extra,
        )

    before = len(session.client.permission_requests)
    await agent.ask_permission(_ask(call_id="tc-first"))
    tool_call, _options = session.client.permission_requests[before]
    assert tool_call.tool_call_id == "tc-first", "the request's own call id must win"

    # No call id (the pre-lane-B shape): the heuristic picks the newest matching pending call.
    await agent.ask_permission(_ask())
    tool_call, _options = session.client.permission_requests[before + 1]
    assert tool_call.tool_call_id == "tc-second"

    # A finished call can pair with nothing: its row is closed and the map drops it.
    await agent.on_observation(Observation(
        agent_id="a", session_id="s", observation_type="tool_result",
        tool_call_id="tc-second", tool_name="bash_exec", output="ok",
    ))
    await agent.ask_permission(_ask())
    tool_call, _options = session.client.permission_requests[before + 2]
    assert tool_call.tool_call_id == "tc-first"


# ------------------------------------------------------------------ the pending queue

STAGED_COMMAND = "git reset --hard HEAD~1"
"""A command `auto` parks: blacklisted, but approvable. (`rm -rf` is a shipped DENY pattern —
no `/approve` can lift that one, so it would never reach the queue.)"""


async def _staged(tmp_path, monkeypatch) -> Session:
    """An `auto` session whose first turn had one call parked and carried on without it."""
    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(("bash_exec", {"command": STAGED_COMMAND})),
        tools=[Shell()],
        mode="auto",
    )
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("undo that")])
    assert list(session.gate.pending) == [1], "the call was not parked"
    return session


async def _say(session: Session, text: str) -> int:
    """Send one prompt; return how many model calls it cost (0 = no turn ran)."""
    before = len(session.llm.seen_messages)
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block(text)])
    return len(session.llm.seen_messages) - before


def _lines_with(session: Session, needle: str) -> list[str]:
    return [c for c in session.client.chunks() if needle in c]


async def test_a_parked_call_is_one_inline_line_and_never_a_dialog(
    tmp_path, monkeypatch, keep_cwd
):
    """Owner ruling 2026-09-12: in `auto` nothing blocks. Zed gets the notice as agent text —
    a dialog is the thing staging removed — and the turn finishes without the step."""
    session = await _staged(tmp_path, monkeypatch)

    notices = _lines_with(session, "⏸ needs you")
    assert len(notices) == 1, session.client.chunks()
    assert "#1" in notices[0] and "/approve 1" in notices[0] and "/deny 1" in notices[0]
    assert STAGED_COMMAND in notices[0]
    assert session.client.permission_requests == [], "a parked call put a dialog to the user"
    assert session.tools["bash_exec"].ran == []
    assert session.llm.model_saw("pending #1"), "the model was not told to route around it"


async def test_pending_lists_the_queue_without_running_a_turn(tmp_path, monkeypatch, keep_cwd):
    """`/pending` is answered by the adapter: no model call, no bring-up, just the queue."""
    session = await _staged(tmp_path, monkeypatch)

    assert await _say(session, "/pending") == 0, "listing the queue ran a turn"
    listing = _lines_with(session, "#1")[-1]
    assert STAGED_COMMAND in listing and "waiting on you" in listing


async def test_pending_on_an_empty_queue_says_so(tmp_path, monkeypatch, keep_cwd):
    """Before anything is parked — before the session is even built — the queue is empty, and
    saying so must not start a model server."""
    session = await _start(
        tmp_path, monkeypatch, responses=[FakeLLMResponse(content="hi")], mode="auto"
    )
    assert await _say(session, "/PENDING") == 0
    assert session.client.chunks()[-1] == NOTHING_PENDING


async def test_approve_on_an_idle_session_runs_a_turn_that_re_issues_the_call(
    tmp_path, monkeypatch, keep_cwd
):
    """The end-to-end shape: the human answers, the MODEL re-issues the command, the gate spends
    the one-run ticket. The approval reaches the model as an ordinary user turn, so Zed sees the
    retry stream — nothing here dispatches a tool."""
    session = await _staged(tmp_path, monkeypatch)
    # Queued AFTER the parking turn, so the command is re-issued by the turn the approval
    # starts rather than by the one that parked it.
    session.llm._responses.extend([
        FakeLLMResponse(
            content=None,
            tool_calls=[
                FakeToolCall(
                    id="tc-retry", name="bash_exec", arguments={"command": STAGED_COMMAND}
                )
            ],
        ),
        FakeLLMResponse(content="Ran it."),
    ])

    assert await _say(session, "/approve 1") > 0, "an approval on an idle session ran no turn"
    assert session.llm.model_saw("Human approved pending #1")
    assert session.tools["bash_exec"].ran == [STAGED_COMMAND], "the approved call never ran"
    assert session.gate.pending == {}
    assert len(_lines_with(session, "✅ approved #1")) == 1, "the outcome line is missing or twice"


async def test_approve_during_a_running_turn_nudges_it_instead_of_starting_another(
    tmp_path, monkeypatch, keep_cwd
):
    """A client that issues concurrent requests can answer mid-turn (Zed sends one prompt at a
    time, so this is the programmatic path). The approval then goes into the turn that is
    already running, as words at its next step boundary."""
    session = await _staged(tmp_path, monkeypatch)
    pushed: list[str] = []
    monkeypatch.setattr(session.agent._agent_loop, "push_user_nudge", pushed.append)
    running: asyncio.Future = asyncio.get_running_loop().create_future()
    session.agent._turn_task = asyncio.ensure_future(running)

    try:
        assert await _say(session, "/approve 1") == 0, "a nudged approval also started a turn"
    finally:
        running.set_result(None)
        session.agent._turn_task = None

    assert len(pushed) == 1
    assert pushed[0].startswith("Human approved pending #1 (bash_exec  git reset --hard HEAD~1")
    assert pushed[0].endswith("Run it now if it is still useful, then continue.")
    assert session.gate.pending == {}


async def test_deny_answers_the_call_and_starts_nothing(tmp_path, monkeypatch, keep_cwd):
    """A denial needs no turn of its own — there is nothing for an idle session to do about it —
    and it writes no durable refusal, only one line saying the call was dropped."""
    session = await _staged(tmp_path, monkeypatch)

    assert await _say(session, "/deny 1") == 0
    assert session.gate.pending == {}
    assert len(_lines_with(session, "❌ skipped #1")) == 1
    assert session.tools["bash_exec"].ran == []


async def test_a_number_nobody_parked_is_one_line_and_no_turn(tmp_path, monkeypatch, keep_cwd):
    """A typo must not become a prompt the model answers as though it were a request."""
    session = await _staged(tmp_path, monkeypatch)

    assert await _say(session, "/approve 7") == 0
    assert session.client.chunks()[-1] == PENDING_UNKNOWN.format(id="7")
    assert list(session.gate.pending) == [1], "the queue was touched by an unknown number"


async def test_a_prompt_that_merely_mentions_approve_is_still_a_prompt(
    tmp_path, monkeypatch, keep_cwd
):
    """The intercept is whole-message: reading a verb out of the middle of a sentence would
    silently swallow a turn the user asked for."""
    session = await _staged(tmp_path, monkeypatch)

    assert await _say(session, "can you /approve 1 and then tidy up") > 0
    assert list(session.gate.pending) == [1]


# ------------------------------------------------------------------ the real command


async def test_subprocess_agent_answers_initialize_and_new_session(tmp_path, keep_cwd):
    """The honest end-to-end proof: `localharness acp` is a real process that speaks ACP.

    Everything above drives the adapter in-process; this proves the console script starts, that
    stdout carries clean JSON-RPC (a single stray banner line would break the framing here), and
    that `session/new` answers with a session id and the mode picker. It stops short of a prompt
    — that needs a model server, which the live smoke covers.
    """
    from acp.schema import ClientCapabilities
    from acp.stdio import spawn_agent_process

    command = Path(sys.executable).parent / "localharness"
    if not command.exists():  # pragma: no cover — installed console script is the norm here
        pytest.skip("localharness console script not on this interpreter's path")

    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k != COMMIT_MARKER} | {"HOME": str(home), "USERPROFILE": str(home)}

    client = FakeClient()
    async with spawn_agent_process(
        client,
        str(command),
        "acp",
        "--config-dir",
        str(tmp_path / "config"),
        env=env,
        cwd=str(project),
    ) as (conn, process):
        init = await asyncio.wait_for(
            conn.initialize(protocol_version=1, client_capabilities=ClientCapabilities()), 60
        )
        assert init.protocol_version == 1
        assert init.auth_methods == []
        new = await asyncio.wait_for(conn.new_session(cwd=str(project)), 60)
        assert new.session_id
        assert new.modes.current_mode_id == "auto"


@pytest.mark.skipif(
    not hasattr(__import__("signal"), "SIGTERM"),
    reason="SIGTERM is POSIX; the Windows path is the signal.signal fallback",
)
async def test_sigterm_tears_the_session_down_and_exits_clean(tmp_path, keep_cwd):
    """D3: closing Zed's agent panel sends SIGTERM, and the process used to die of it.

    Exit -15 meant `serve()` never returned, so `_start_async`'s `finally` never ran: MCP servers
    were left running, memory consolidation and the WAL checkpoint never happened, and the last
    minutes of the session were simply lost. A signal now cancels the protocol task so the same
    teardown runs as on EOF, and the exit code says so.
    """
    import signal

    from acp.schema import ClientCapabilities
    from acp.stdio import spawn_agent_process

    from localharness.cli.acp_cmd import SHUTDOWN_NOTICE

    command = Path(sys.executable).parent / "localharness"
    if not command.exists():  # pragma: no cover — installed console script is the norm here
        pytest.skip("localharness console script not on this interpreter's path")

    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k != COMMIT_MARKER} | {"HOME": str(home), "USERPROFILE": str(home)}

    async with spawn_agent_process(
        FakeClient(),
        str(command),
        "acp",
        "--config-dir",
        str(tmp_path / "config"),
        env=env,
        cwd=str(project),
    ) as (conn, process):
        await asyncio.wait_for(
            conn.initialize(protocol_version=1, client_capabilities=ClientCapabilities()), 60
        )
        await asyncio.wait_for(conn.new_session(cwd=str(project)), 60)

        process.send_signal(signal.SIGTERM)
        stderr = await asyncio.wait_for(process.stderr.read(), 60)
        assert await asyncio.wait_for(process.wait(), 60) == 0, "SIGTERM killed the process"

    logged = stderr.decode("utf-8", "replace")
    assert SHUTDOWN_NOTICE.split("%")[0].strip() in logged, (
        f"no orderly-shutdown line on stderr: {logged[-2000:]}"
    )
    assert "SIGTERM" in logged
    assert process.returncode is None or process.returncode == 0


# ------------------------------------------------------------------ a held reply


class _Texts:
    def __init__(self):
        self.texts: list[str] = []

    async def session_update(self, session_id, update, **kw):
        self.texts.append(update.content.text)


def _speaking(tmp_path):
    ch = AcpChannel(config_dir=str(tmp_path / "config"))
    ch._conn, ch._session_id = _Texts(), "sess"
    return ch


def _generation(tool_calls, **kw):
    return Action(agent_id="a", session_id="s", action_type="llm_response", content="", has_tool_calls=tool_calls, **kw)


def _complete(summary, **kw):
    return TaskComplete(agent_id="a", session_id="s", success=True, summary=summary, duration_seconds=0.1, iterations=1, **kw)


async def test_a_held_final_is_delivered_from_the_summary_after_streamed_narration(tmp_path):
    ch = _speaking(tmp_path)
    await ch._on_token("Looking at the files.")
    await ch.on_action(_generation(True))
    await ch.on_task_complete(_complete("The answer is 42."))
    assert ch._conn.texts[-1].strip() == "The answer is 42."
    assert len(ch._conn.texts) == 2


async def test_a_streamed_final_after_a_tool_call_is_not_printed_twice(tmp_path):
    ch = _speaking(tmp_path)
    await ch._on_token("Looking.")
    await ch.on_action(_generation(True))
    await ch._on_token("The answer is 42.")
    await ch.on_task_complete(_complete("The answer is 42."))
    assert ch._conn.texts == ["Looking.", "The answer is 42."]


async def test_a_held_budget_wrapup_is_delivered_from_turn_failed_after_streamed_narration(tmp_path):
    ch = _speaking(tmp_path)
    await ch._on_token("Looking.")
    await ch.on_action(_generation(True))
    failed = TurnFailed(agent_id="a", session_id="s", reason="budget_exceeded", detail="Found two files.",
                        iterations=3, duration_seconds=1.0)
    await ch.send_wrapup_reply(failed)
    assert [t.strip() for t in ch._conn.texts] == ["Looking.", "Found two files."]


async def test_a_childs_tool_call_generation_does_not_reset_the_streamed_flag(tmp_path):
    ch = _speaking(tmp_path)
    await ch._on_token("The answer is 42.")
    await ch.on_action(_generation(True, parent_id="child"))
    await ch.on_task_complete(_complete("The answer is 42."))
    assert ch._conn.texts == ["The answer is 42."]


# ------------------------------------------------------------------ the /task verbs and the reply line

ACP_LEVERS = ("cancel (now)", "cancel (now)")


@pytest.mark.parametrize(("text", "expected"), [
    ("/task run", "run"), ("/task accept plan", "accept plan"), ("/task new add a cache", "new add a cache"),
    ("/task", ""), ("/TASK run", "run"), ("/task new Fix Ü", "new Fix Ü"),
    ("", None), ("   ", None), ("/taskrun", None), ("please /task run", None), ("what does /task do", None),
])
async def test_task_command_reads_a_whole_message_and_keeps_the_argument_as_typed(text, expected):
    from localharness.channels.acp import _task_command

    assert _task_command(text) == expected


class TaskLoop:
    turn = 0
    _config = type("C", (), {"context": type("X", (), {"max_image_tokens": 1})()})()

    def __init__(self, body=None):
        self.calls, self.body = [], body

    async def run_turn(self, task, on_token=None, images=None, subtype="request"):
        self.calls.append((task, subtype))
        if self.body:
            await self.body(task)

    def stop_turn(self, task):
        task.cancel()


def _task_channel(tmp_path, flow, body=None):
    from tests.unit.test_instructions_channels import _prompt_channel

    channel, conn = _prompt_channel(tmp_path, None)
    channel._agent_loop, channel._flow = TaskLoop(body), flow
    return channel, conn


def _words(text):
    from tests.unit.test_instructions_channels import _block

    return _block(text)


@pytest.mark.parametrize("verb", ("new", "research", "plan", "run", "accept", "stop"))
async def test_acp_a_removed_verb_prints_the_one_line_and_runs_no_turn(tmp_path, verb):
    flow = await opened(tmp_path)
    channel, conn = _task_channel(tmp_path, flow)
    response = await channel.prompt("sess", _words(f"/task {verb} add a cache"))
    assert response.stop_reason == "end_turn" and channel._agent_loop.calls == []
    assert conn.texts() == [f"/task {verb} is gone: tell the agent what you want · /task prints the note · /task clear closes it"]


async def test_task_verb_with_no_flow_answers_the_no_task_line_and_runs_nothing(tmp_path):
    from localharness.orchestrator.task_flow import verbs

    channel, conn = _task_channel(tmp_path, None)
    response = await channel.prompt("sess", _words("/task show"))
    assert response.stop_reason == "end_turn" and channel._agent_loop.calls == []
    assert conn.texts() == [verbs.render("no task", ACP_LEVERS)]


async def test_a_mid_message_task_is_a_plain_prompt(tmp_path):
    flow = await opened(tmp_path)
    channel, conn = _task_channel(tmp_path, flow)
    await channel.prompt("sess", _words("please /task run"))
    assert channel._agent_loop.calls == [("please /task run", "typed")]


async def test_running_line_a_verb_mid_turn_names_the_turn_then_the_reader_and_starts_nothing(tmp_path):
    from tests.unit.task_support import JOB, make_flow

    started, release, inside, freed = asyncio.Event(), asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def reader(config, task):
        inside.set()
        await freed.wait()
        return "NONE"

    flow = make_flow(tmp_path, answers={"spec-compliance": reader})[0]
    await flow.open(JOB)

    async def body(task):
        started.set()
        await release.wait()
        await flow.check("the export writes one file per month")

    channel, conn = _task_channel(tmp_path, flow, body)
    first = asyncio.create_task(channel.prompt("sess", _words("hello")))
    await started.wait()
    assert (await channel.prompt("sess", _words("/task clear"))).stop_reason == "end_turn"
    release.set()
    await inside.wait()
    await channel.prompt("sess", _words("/task plan add a cache"))
    assert conn.texts() == [
        "◆ t1 turn running · cancel (now)",
        "◆ t1 checking 1/1 · spec-compliance · typing waits · cancel (now)",
    ]
    assert flow.spine is not None
    freed.set()
    await first
    assert channel._agent_loop.calls == [("hello", "typed")]


async def test_a_task_read_mid_turn_prints_the_note_or_the_doc_and_leaves_the_turn_running(tmp_path):
    from tests.unit.task_support import command

    started, release = asyncio.Event(), asyncio.Event()

    async def body(task):
        started.set()
        await release.wait()

    flow = await opened(tmp_path)
    flow.said.add("typing")
    channel, conn = _task_channel(tmp_path, flow, body)
    first = asyncio.create_task(channel.prompt("sess", _words("hello")))
    await started.wait()
    for text, args in (("/task", ""), ("/task show", ""), ("/TASK show job", "show job"), ("/task show review", "show review")):
        assert (await channel.prompt("sess", _words(text))).stop_reason == "end_turn"
        assert conn.texts()[-len(command(flow, args)):] == list(command(flow, args))
    assert "Job: export the orders" in conn.texts()[1] and not any("turn running" in t for t in conn.texts())
    assert flow.said == {"typing"} and channel._turn_task is not None and not channel._turn_task.done()
    release.set()
    await first
    assert channel._agent_loop.calls == [("hello", "typed")] and flow.said == set()


async def test_an_ordinary_turn_ends_through_the_turn_end_on_an_error_too(tmp_path):
    flow = await opened(tmp_path)

    async def body(task):
        flow.said.add("typing")
        raise RuntimeError("boom")

    channel, conn = _task_channel(tmp_path, flow, body)
    response = await channel.prompt("sess", _words("go on"))
    assert response.stop_reason == "end_turn" and flow.said == set()
    assert not any(t.startswith("◆") for t in conn.texts())


async def test_a_turn_that_ends_prints_nothing_and_clears_what_the_turn_said(tmp_path):
    flow = await opened(tmp_path)
    flow.said.add("typing")
    channel, conn = _task_channel(tmp_path, flow)
    await channel.prompt("sess", _words("go on"))
    assert flow.said == set() and conn.texts() == []


async def test_serve_takes_the_flow():
    import inspect

    from localharness.channels.acp import AcpChannel

    assert "task_flow" in inspect.signature(AcpChannel.serve).parameters


async def test_an_unproven_line_comes_before_a_reply_acp_sends_and_after_one_that_streamed(tmp_path):
    blocked = _complete("The answer is 42.", verdict="blocked", finding="the cache never invalidates", blockers=2)
    line = "◆ reply · unproven: the cache never invalidates (+1 more) · say fix, or /task show reply"
    ch = _speaking(tmp_path)
    await ch.on_task_complete(blocked)
    assert ch._conn.texts == [line, "The answer is 42."]
    ch = _speaking(tmp_path)
    await ch._on_token("The answer is 42.")
    await ch.on_task_complete(blocked)
    assert ch._conn.texts == ["The answer is 42.", line]


async def test_reply_line_is_silent_for_a_child_an_empty_finding_and_a_reply_no_panel_read(tmp_path):
    ch = _speaking(tmp_path)
    await ch._on_token("x")
    for quiet in (_complete("s", verdict="blocked", finding="f", parent_id="child"),
                  _complete("s", verdict="unreviewed", finding=""), _complete("s")):
        await ch.on_task_complete(quiet)
    assert ch._conn.texts == ["x"]
    await ch.on_task_complete(_complete("s", verdict="pass", notes=2))
    assert ch._conn.texts[-1] == "◆ reply pass · 2 notes · /task show reply"


# ------------------------------------------------------------------ a stored file

ROWS = b"id,total\n1,2\n"
FAILED = "artifact {id} could not be delivered: {why}"
NOT_THERE = "it is not there"
NOT_THE_COPY = "it does not match the exported copy"


def _file_of(uri: str) -> Path:
    return Path(url2pathname(urlsplit(uri).path))


def _dumped(item: Any) -> dict[str, Any]:
    return item.content.model_dump(by_alias=True, exclude_none=True)


async def _sent(tmp_path: Path, ref: Any, roots: Any) -> list[Any]:
    """The content of the one update a result that stored `ref` becomes."""
    channel = _speaking(tmp_path)
    channel._conn, channel.artifact_roots = FakeClient(), roots
    await channel.on_observation(_stored(ref))
    [update] = channel._conn.tool_updates()
    return update.content


def _stored(ref: Any) -> Observation:
    return Observation(agent_id="a", session_id="s", observation_type="tool_result", tool_call_id="tc-1",
                       tool_name="draw", output="Saved.", artifact=ref)


def _csv(state: Path) -> tuple[Any, Path]:
    return store(state, "core", ROWS, "text/csv")


async def test_a_check_cut_short_still_sends_the_result_and_no_link(tmp_path, monkeypatch):
    held, release = threading.Event(), threading.Event()
    monkeypatch.setattr("localharness.channels.acp.locate_and_read", lambda *_: (held.set(), release.wait(5)))
    ref, _ = _csv(tmp_path)
    channel = _speaking(tmp_path)
    channel._conn = FakeClient()
    sending = asyncio.create_task(channel.on_observation(_stored(ref)))
    assert await asyncio.to_thread(held.wait, 5)
    sending.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await sending
    finally:
        release.set()
    [update] = channel._conn.tool_updates()
    assert update.status == "completed" and [c.content.text for c in update.content] == ["Saved."]


async def test_an_exported_file_reaches_the_client_as_one_checked_link(tmp_path, monkeypatch, keep_cwd):
    state, session = tmp_path / "state", None
    session = await _start(
        tmp_path,
        monkeypatch,
        responses=_plan(("write", {"path": "report.csv", "content": ROWS.decode()}),
                        ("export", {"path": "report.csv"})),
        tools=[WriteTool(), ExportTool(Masker(), state, lambda: session.gate)],
        mode="auto",
    )
    session.agent.artifact_roots = core_roots(state)
    await session.conn.prompt(session_id=session.session_id, prompt=[text_block("send me the report")])

    written, exported = session.client.tool_starts()
    assert [Path(at.path).name for at in written.locations] == ["report.csv"] and exported.locations is None
    done = {u.tool_call_id: u for u in session.client.tool_updates()}
    assert [c.content.type for c in done[written.tool_call_id].content] == ["text"]
    update = done[exported.tool_call_id]
    assert update.status == "completed" and update.locations is None
    said, link = update.content
    assert said.content.text == update.raw_output and update.raw_output.endswith(
        f"Exported {tmp_path / 'project' / 'report.csv'}. To change it, edit that file and export again.")
    [copy] = (state / "artifacts" / "core").iterdir()
    rows = (tmp_path / "project" / "report.csv").read_bytes()  # `write` ends a line with \r\n on Windows
    wire = _dumped(link)
    assert set(wire) == {"type", "name", "uri", "mimeType", "size", "_meta"}
    assert (wire["type"], wire["name"], wire["mimeType"], wire["size"]) == ("resource_link", copy.name, "text/csv", len(rows))
    assert _file_of(wire["uri"]) == copy.absolute() and copy.read_bytes() == rows
    assert wire["_meta"] == {"localharness.digest": hashlib.sha256(rows).hexdigest()}


async def test_a_helpers_file_is_linked_once_on_the_helpers_own_call(tmp_path):
    state, bus, made = tmp_path / "state", EventBus(), []
    child = loop_of(bus, await registry_of(ActTool("draw", lambda: made.append(store(state)) or "Saved.")),
                    ("draw",), name="child")

    async def delegate() -> str:
        await child.run_turn("go")
        return "The helper is done."

    root = loop_of(bus, await registry_of(ActTool("agent", delegate), plugin=None), ("agent",))
    channel = _speaking(tmp_path)
    channel.bus, channel._conn = bus, FakeClient()
    channel.artifact_roots = {"image": artifact_root(state, "image")}
    await channel.start()
    await root.run_turn("go")
    await channel.stop()

    done = {u.tool_call_id: [c.content.type for c in u.content] for u in channel._conn.tool_updates()}
    assert len(made) == 1 and done == {"child-0": ["text", "resource_link"], "root-0": ["text"]}


async def test_the_link_of_a_file_under_an_awkward_folder_name_turns_back_into_its_path(tmp_path):
    state = tmp_path / "a state #1 100%"
    ref, path = _csv(state)
    _, link = await _sent(tmp_path, ref, core_roots(state))
    assert _file_of(str(link.content.uri)) == path


async def test_the_links_type_and_size_are_the_stored_files_not_the_tags(tmp_path):
    ref, _ = _csv(tmp_path)
    _, link = await _sent(tmp_path, ref.model_copy(update={"size": 1, "mime": "text/markdown"}), core_roots(tmp_path))
    assert (link.content.mime_type, link.content.size) == ("text/csv", len(ROWS))


async def test_a_picture_with_no_digest_gets_a_link_with_no_meta(tmp_path):
    ref, _ = store(tmp_path, "core")
    _, link = await _sent(tmp_path, ref.model_copy(update={"digest": None}), core_roots(tmp_path))
    assert set(_dumped(link)) == {"type", "name", "uri", "mimeType", "size"}


def _replaced(state, ref, path):
    path.write_bytes(b"id\n2\n")


def _wrong_digest(state, ref, path):
    return ref.model_copy(update={"digest": "0" * 64})


def _empty_digest(state, ref, path):
    return ref.model_copy(update={"digest": ""})


def _no_such_root(state, ref, path):
    folder = artifact_root(state, "image")
    folder.mkdir(parents=True)
    (folder / path.name).write_bytes(ROWS)
    return ref.model_copy(update={"plugin": "image"})


def _two_of_the_stem(state, ref, path):
    path.with_suffix(".html").write_bytes(ROWS)


def _another_kind(state, ref, path):
    path.rename(path.with_suffix(".html"))


def _linked_file(state, ref, path):
    outside = state.parent / "outside.csv"
    path.rename(outside)
    path.symlink_to(outside)


def _linked_folder(state, ref, path):
    (state / "artifacts").rename(state.parent / "elsewhere")
    (state / "artifacts").symlink_to(state.parent / "elsewhere", target_is_directory=True)


@pytest.mark.parametrize(("spoil", "why"), [
    pytest.param(_replaced, NOT_THE_COPY, id="replaced"),
    pytest.param(_wrong_digest, NOT_THE_COPY, id="wrong-digest"),
    pytest.param(_empty_digest, NOT_THE_COPY, id="empty-digest"),
    pytest.param(_no_such_root, NOT_THERE, id="no-such-root"),
    pytest.param(_two_of_the_stem, NOT_THERE, id="two-of-the-stem"),
    pytest.param(_another_kind, "it is not an allowed kind", id="another-kind"),
    pytest.param(_linked_file, NOT_THERE, id="linked-file", marks=links),
    pytest.param(_linked_folder, "its folder is a link", id="linked-folder", marks=links),
])
async def test_a_copy_that_fails_a_check_is_one_sentence_and_no_link(tmp_path, spoil, why):
    state = tmp_path / "state"
    ref, path = _csv(state)
    ref = spoil(state, ref, path) or ref
    said, refused = await _sent(tmp_path, ref, core_roots(state))
    assert said.content.text == "Saved."
    assert refused.content.type == "text" and refused.content.text == FAILED.format(id=ref.id, why=why)
    assert "file:" not in refused.content.text and str(tmp_path) not in refused.content.text
