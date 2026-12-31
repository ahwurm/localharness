"""A real loop and registry whose tools store real artifacts."""
from __future__ import annotations

import copy
import inspect
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function

from localharness.agent.context import ContentStore, ContextManager
from localharness.agent.loop import AgentLoop
from localharness.agent.permissions import PermissionEvaluator
from localharness.config.models import AgentConfig, PermissionConfig
from localharness.core.artifacts import artifact_root, write_artifact
from localharness.core.events import TYPES, Observation
from localharness.tools.base import Tool, ToolSchema
from localharness.tools.builtin.chunk_tool import ChunkTool
from localharness.tools.builtin.edit_tool import EditTool
from localharness.tools.builtin.load_document_tool import LoadDocumentTool
from localharness.tools.builtin.read_tool import ReadTool
from localharness.tools.builtin.write_tool import WriteTool
from localharness.tools.registry import ToolRegistry
from tests.conftest import FakeLLMResponse, MockLLMClient

PNG = b"\x89PNG\r\n\x1a\n" + bytes(16)
WHEN = datetime(2026, 12, 31, 14, 15, tzinfo=timezone.utc).timestamp()
links = pytest.mark.skipif(os.name == "nt", reason="a symlink needs a privilege Windows withholds")


def store(state: Path, plugin: str = "image", data: bytes = PNG, mime: str = "image/png"):
    """What a tool does to store a file, with the file's time set: (tag, absolute path)."""
    ref = write_artifact(artifact_root(state, plugin), plugin, data, mime)
    path = (artifact_root(state, plugin) / f"{ref.id}{TYPES[mime][1]}").absolute()
    os.utime(path, (WHEN, WHEN))
    return ref, path


class ActTool(Tool):
    """A tool named `name` that runs `act` and answers with what it returns."""

    def __init__(self, name: str, act=lambda: "", ingest: str = "none") -> None:
        self._name, self._act, self._ingest = name, act, ingest

    def info(self) -> ToolSchema:
        return ToolSchema(name=self._name, description="d", parameters={"type": "object", "properties": {}},
                          ingest=self._ingest, host="safe", result_origin="trusted")

    async def _execute(self, **_):
        said = self._act()
        said = await said if inspect.isawaitable(said) else said
        return self.ok(said) if isinstance(said, str) else said


async def registry_of(*tools: Tool, held: tuple[str, ...] = (), plugin: str | None = "image") -> ToolRegistry:
    """`tools` as `plugin`'s own (core's with None), beside tools that only have the names in `held`."""
    registry = ToolRegistry()
    for tool in tools:
        await registry.register(tool, scope="global", source_plugin=plugin)
    for name in held:
        await registry.register(ActTool(name), scope="global")
    return registry


async def file_tools(content: ContentStore, held: tuple[str, ...] = ("agent", "grep")) -> ToolRegistry:
    """The real file tools over `content`, beside tools that only have the names in `held`."""
    registry = ToolRegistry()
    for tool in (ReadTool(lambda: registry.result_size_cap_chars), WriteTool(), EditTool(), LoadDocumentTool(content),
                 ChunkTool(content), *map(ActTool, held)):
        await registry.register(tool, scope="global")
    return registry


class RecordingLLM(MockLLMClient):
    """Keeps the messages of every request in `sent`."""

    def __init__(self, responses: list[FakeLLMResponse]) -> None:
        super().__init__(responses)
        self.sent: list[list[dict]] = []

    async def stream_complete(self, messages=None, **kwargs):
        self.sent.append(copy.deepcopy(messages))
        return await super().stream_complete(messages=messages, **kwargs)


def _called(call_id: str, call: str | tuple[str, dict]) -> ChatCompletionMessageToolCall:
    tool, arguments = (call, {}) if isinstance(call, str) else call
    return ChatCompletionMessageToolCall(
        id=call_id, type="function", function=Function(name=tool, arguments=json.dumps(arguments)))


def loop_of(bus, registry, calls: tuple[str | tuple[str, dict] | list, ...], *, name: str = "root", gate=None, ctx=None) -> AgentLoop:
    """A loop whose model makes one call a step, a tool's name or (name, arguments), or a list of them at once, then answers."""
    responses = [FakeLLMResponse(tool_calls=[_called(f"{name}-{i}" + (f".{j}" if j else ""), call)
                                             for j, call in enumerate(step if isinstance(step, list) else [step])])
                 for i, step in enumerate(calls)]
    return AgentLoop(
        config=AgentConfig(name=name, role="Test agent.", permissions=PermissionConfig(mode="unattended")),
        llm=RecordingLLM([*responses, FakeLLMResponse(content="Done.")]), bus=bus,
        context_manager=ctx or ContextManager(eviction_store=ContentStore()), tool_registry=registry,
        permission_evaluator=PermissionEvaluator(), gate=gate)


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


def observed(bus, call_id: str = "root-0") -> Observation:
    [event] = [e for e in bus.history(event_types=[Observation]) if e.tool_call_id == call_id]
    return event


async def observe(bus, act, *, held: tuple[str, ...] = (), plugin: str | None = "image", gate=None,
                  ingest: str = "none") -> Observation:
    """The event of one call of a tool that runs `act`."""
    registry = await registry_of(ActTool("draw", act, ingest), held=held, plugin=plugin)
    await loop_of(bus, registry, ("draw",), gate=gate).run_turn("go")
    return observed(bus)
