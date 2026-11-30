"""An MCP tool resolves only for the agent that owns its server's group."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from localharness.config.models import ToolConfig
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.capabilities import apply_root_capability_floor
from localharness.tools.mcp import MCPToolWrapper
from localharness.tools.registry import ToolRegistry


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
    assert reg.lookup_tool("ctx__a", "mcp-ctx", "", ToolConfig()) is not None
    res = await reg.dispatch("ctx__a", {}, "mcp-ctx", "", ToolConfig())
    assert res.success and res.output == "ok"


@pytest.mark.asyncio
async def test_from_allowed_without_agent_id_holds_no_mcp_tool():
    reg = await _registry()
    child = ToolRegistry.from_allowed(["read", "ctx__a", "mcp:ctx__a"], base_registry=reg)
    assert child.has("read") and not child.knows("ctx__a")
