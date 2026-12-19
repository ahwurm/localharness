"""An MCP tool resolves only for the agent that owns its server's group."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from localharness.agent.subagent import _config_child_allowed
from localharness.config.models import AgentConfig, ToolConfig
from localharness.tools.base import Tool, ToolResult, ToolSchema
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.capabilities import MCPIsolationError, apply_root_capability_floor
from localharness.tools.mcp import MCPToolWrapper, server_agent
from localharness.tools.registry import ToolRegistry, cut_output


def _mcp_tool(server: str = "ctx", name: str = "a") -> MCPToolWrapper:
    session = AsyncMock()
    session.call_tool = AsyncMock(return_value=SimpleNamespace(content=[SimpleNamespace(text="ok")], isError=False))
    return MCPToolWrapper(name, "d", {"type": "object", "properties": {}}, session=session, server_name=server)


async def _registry(builtins: bool = True) -> ToolRegistry:
    reg = ToolRegistry()
    if builtins:
        await register_builtin_tools(reg)
    await reg.register(_mcp_tool(), scope="mcp")
    reg.own("mcp-ctx", "mcp/ctx")
    return reg


@pytest.mark.asyncio
async def test_root_holds_no_mcp_tool():
    reg = await _registry()
    cfg = ToolConfig()
    apply_root_capability_floor(cfg, reg.global_schemas(), enabled=True)
    resolved = reg.get_tools_for_agent("orchestrator", "", cfg)
    assert "ctx__a" not in resolved and "bash_exec" in resolved


@pytest.mark.asyncio
async def test_root_cannot_dispatch_mcp_tool_by_name():
    reg = await _registry(builtins=False)
    assert reg.lookup_tool("ctx__a", "orchestrator", "", ToolConfig()) is None
    res = await reg.dispatch("ctx__a", {}, "orchestrator", "", ToolConfig())
    assert res.error_type == "not_found"
    own = server_agent("ctx", ["ctx__a"]).tools
    assert reg.lookup_tool("ctx__a", "mcp-ctx", "", own) is not None
    res = await reg.dispatch("ctx__a", {}, "mcp-ctx", "", own)
    assert res.success and res.output == "ok"
    assert reg.lookup_tool("ctx__a", "mcp-ctx", "", ToolConfig()) is None
    res = await reg.dispatch("ctx__a", {}, "mcp-ctx", "", ToolConfig())
    assert res.error_type == "permission_denied"
    assert res.error == "Tool 'ctx__a' exists but is not permitted for agent 'mcp-ctx'"


@pytest.mark.asyncio
async def test_from_allowed_without_agent_id_holds_no_mcp_tool():
    reg = await _registry()
    child = ToolRegistry.from_allowed(["read", "ctx__a", "mcp:ctx__a"], base_registry=reg)
    assert child.has("read") and not child.knows("ctx__a")


@pytest.mark.asyncio
async def test_bare_name_and_add_forms_refused():
    reg = await _registry()
    line = "agent 'scribe' lists MCP tool '{}'; remove it and ask agent {}, which holds it."
    for entry, tool in (("ctx__a", "ctx__a"), ("mcp:ctx__a", "mcp:ctx__a")):
        cfg = AgentConfig(name="scribe", role="r", tools=ToolConfig(add=["read", entry]))
        with pytest.raises(MCPIsolationError) as exc:
            ToolRegistry.from_allowed(_config_child_allowed(cfg), base_registry=reg, agent_id="scribe")
        assert str(exc.value) == line.format(tool, "mcp-ctx")
        with pytest.raises(MCPIsolationError) as exc:
            reg.get_tools_for_agent("scribe", "", cfg.tools)
        assert str(exc.value) == line.format(tool, "mcp-ctx")
    gone = AgentConfig(name="scribe", role="r", tools=ToolConfig(add=["read", "mcp:gone__x"]))
    with pytest.raises(MCPIsolationError) as exc:
        ToolRegistry.from_allowed(_config_child_allowed(gone), base_registry=reg, agent_id="scribe")
    assert str(exc.value) == line.format("mcp:gone__x", "mcp-gone")
    ToolRegistry.from_allowed(["read", "mcp:ctx__a"], base_registry=reg)


@pytest.mark.asyncio
async def test_reply_of_a_removed_server_agent_stays_untrusted():
    from localharness.tools.builtin.agent_tool import AgentTool

    async def runner(agent_id, task, grant_handles=None, **kw):
        return ""

    reg = await _registry(builtins=False)
    await reg.register(AgentTool(agent_runner=runner), scope="global")
    assert reg.result_origin("agent", {"agent_id": "scribe"}) == "trusted"
    reg.own("mcp-ctx", None)
    assert reg.result_origin("agent", {"agent_id": "mcp-ctx"}) == "untrusted"
    assert reg.result_origin("agent", {"agent_id": "mcp_ctx"}) == "untrusted"
    assert reg.mcp_tools_for("mcp-ctx") == {}


_DOCS_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "language": {"type": "string"}, "limit": {"type": "integer", "default": 5}},
    "required": ["query"],
}


class _DocsStub:
    def __init__(self) -> None:
        self.received: dict = {}

    def info(self) -> ToolSchema:
        return ToolSchema(name="docs_stub", description="d", parameters=_DOCS_SCHEMA, scope="global",
                          ingest="none", host="safe", result_origin="trusted")

    async def run(self, **kwargs) -> ToolResult:
        self.received = kwargs
        return ToolResult(output="ok")


@pytest.mark.asyncio
async def test_unset_optional_argument_omitted():
    session = AsyncMock()
    session.call_tool = AsyncMock(return_value=SimpleNamespace(content=[SimpleNamespace(text="ok")], isError=False))
    reg = ToolRegistry()
    await reg.register(MCPToolWrapper("docs", "d", _DOCS_SCHEMA, session=session, server_name="ctx"), scope="mcp")
    reg.own("mcp-ctx", "mcp/ctx")
    own = server_agent("ctx", ["ctx__docs"]).tools
    await reg.dispatch("ctx__docs", {"query": "x"}, "mcp-ctx", "", own)
    assert session.call_tool.call_args.kwargs["arguments"] == {"query": "x", "limit": 5}
    await reg.dispatch("ctx__docs", {"query": "x", "language": None}, "mcp-ctx", "", own)
    assert session.call_tool.call_args.kwargs["arguments"] == {"query": "x", "language": None, "limit": 5}

    stub = _DocsStub()
    await reg.register(stub)
    await reg.dispatch("docs_stub", {"query": "x"}, "orchestrator", "", ToolConfig())
    assert stub.received == {"query": "x", "limit": 5}


async def test_cut_marker_names_saved_path():
    path = ".localharness/downloads/mcp/context7/1-get-library-docs"
    marker = f"\n... [output cut: 30000 chars total — head kept; full text in {path}] ..."
    cut = cut_output("x" * 30_000, 12_288, path)
    assert cut == "x" * (12_288 - len(marker)) + marker and len(cut) == 12_288
    assert cut_output("x" * 30_000, 12_288).endswith("[output cut: 30000 chars total — head kept] ...")

    class Big(Tool):
        def info(self) -> ToolSchema:
            return ToolSchema(name="big", description="Returns 30000 characters.",
                              parameters={"type": "object", "properties": {}, "required": []},
                              ingest="none", host="safe")

        async def _execute(self, **kwargs) -> ToolResult:
            return self.ok("x" * 30_000, saved=path)

    reg = ToolRegistry(result_size_cap=12_288)
    await reg.register(Big(), scope="global")
    result = await reg.dispatch("big", {}, "agent-1", "", ToolConfig(inherit=["global"]))
    assert result.output == cut_output("x" * 30_000, 12_288, path)


class _TaskStub(Tool):
    ran = False

    def info(self) -> ToolSchema:
        return ToolSchema(name="task", description="A task list.",
                          parameters={"type": "object", "properties": {}, "required": []},
                          ingest="none", host="safe")

    async def _execute(self, **kwargs) -> ToolResult:
        type(self).ran = True
        return self.ok("ran")


async def test_wrong_claude_tool_name_gets_the_tables_name():
    from localharness.tools.builtin.agent_tool import AgentTool

    async def idle(*a, **k):
        return ""

    reg = ToolRegistry()
    await register_builtin_tools(reg)
    await reg.register(AgentTool(agent_runner=idle), scope="global")
    await reg.register(_TaskStub(), scope="global")
    web = ["web_fetch", "web_page_query", "web_search"]
    cfg = ToolConfig(inherit=["global"], deny=web)

    async def said(name, config=cfg):
        res = await reg.dispatch(name, {}, "a", "", config)
        assert res.success is False and res.error_type == "not_found"
        return res.error

    assert await said("Task") == "Unknown tool 'Task'. Did you mean: agent?"
    assert await said("Bash") == "Unknown tool 'Bash'. Did you mean: bash_exec?"
    assert await said("bash") == "Unknown tool 'bash'. Did you mean: bash_exec?"
    assert (await said("Bash", ToolConfig(inherit=["global"], deny=[*web, "bash_exec"]))).startswith("Unknown tool 'Bash'. Callable tools: ")
    for name in ("TodoWrite", "AskUserQuestion"):
        assert (await said(name)).startswith(f"Unknown tool '{name}'. Callable tools: ")
    assert _TaskStub.ran is False


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["bash_exec", "write", "edit", "read", "grep", "tool_result_get"])
async def test_a_call_outside_the_tools_list_is_refused_and_does_not_run(name, tmp_path):
    from localharness.tools.builtin.agent_tool import AgentTool

    async def idle(*a, **k):
        return ""

    reg = ToolRegistry()
    await register_builtin_tools(reg, eviction_store=object())
    await reg.register(AgentTool(agent_runner=idle), scope="global")
    cfg = ToolConfig(inherit=[], add=["agent"])
    marker, fresh, kept = tmp_path / "marker", tmp_path / "fresh.txt", tmp_path / "kept.txt"
    kept.write_text("before")
    args = {"bash_exec": {"command": f"touch {marker}"}, "write": {"path": str(fresh), "content": "x"},
            "edit": {"path": str(kept), "old_string": "before", "new_string": "after"},
            "read": {"path": str(kept)}, "grep": {"pattern": "before", "path": str(tmp_path)},
            "tool_result_get": {"id": "x"}}[name]
    assert reg.lookup_tool(name, "brief", "", cfg) is None
    res = await reg.dispatch(name, args, "brief", "", cfg)
    assert res.success is False and res.error_type == "permission_denied"
    assert res.error == f"Tool '{name}' exists but is not permitted for agent 'brief'"
    assert not marker.exists() and not fresh.exists() and kept.read_text() == "before"
    assert set(reg.get_tools_for_agent("brief", "", cfg)) == {"agent"}
    assert reg.lookup_tool("agent", "brief", "", cfg) is not None
