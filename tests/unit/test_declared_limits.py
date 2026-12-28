"""The limits a tool's schema declares hold for every call the registry dispatches (#185).

They used to be advice to the model: the registry checked types and dropped the rest, so `write` with
`mode="a"` replaced the file it was asked to add to, and `bash_exec` took a timeout of -1.
"""
from __future__ import annotations

import pytest

from localharness.config.models import ToolConfig
from localharness.tools.base import Tool, ToolSchema
from localharness.tools.builtin import builtin_tools
from localharness.tools.builtin.write_tool import WriteTool
from localharness.tools.mcp import server_agent
from localharness.tools.registry import ToolRegistry, _hold_to_limits

pytestmark = pytest.mark.asyncio

_LIMITED = {"type": "object", "properties": {
    "wait": {"type": "number", "minimum": 1, "maximum": 300},
    "shape": {"type": "string", "enum": ["round", "square"]},
}}


class _Echo(Tool):
    def info(self) -> ToolSchema:
        return ToolSchema(name="echo", description="d", parameters=_LIMITED)

    async def _execute(self, wait: float = 5, shape: str = "round"):
        return self.ok(f"wait={wait:g} shape={shape}")


async def _echo(**arguments):
    registry = ToolRegistry()
    await registry.register(_Echo())
    return await registry.dispatch("echo", arguments, "a", "", ToolConfig())


@pytest.mark.parametrize("sent, held", [(-1, "1"), (900, "300"), (float("inf"), "300"), (float("-inf"), "1")])
async def test_a_number_outside_its_limits_moves_to_the_nearest_and_the_model_is_told(sent, held):
    result = await _echo(wait=sent)
    assert result.success and f"wait={held} " in result.output
    assert f"to {held}, its limit]" in result.output.splitlines()[0]


async def test_a_number_inside_its_limits_is_left_alone_and_nothing_is_said():
    assert (await _echo(wait=20)).output == "wait=20 shape=round"


@pytest.mark.parametrize("arguments, said", [({"wait": float("nan")}, "NaN"), ({"shape": "oval"}, "'round', 'square'")])
async def test_a_value_with_no_nearest_limit_is_refused(arguments, said):
    result = await _echo(**arguments)
    assert not result.success and result.error_type == "validation_error" and said in result.error


@pytest.mark.parametrize("mode", ["a", "Append", "nonsense"])
async def test_write_with_an_unknown_mode_leaves_the_file_alone(tmp_path, mode):
    registry = ToolRegistry()
    await registry.register(WriteTool())
    notes = tmp_path / "notes.txt"
    notes.write_text("kept", encoding="utf-8")
    result = await registry.dispatch("write", {"path": str(notes), "content": "new", "mode": mode}, "a", "", ToolConfig())
    assert not result.success and "'append'" in result.error
    assert notes.read_text(encoding="utf-8") == "kept"


async def test_every_built_in_default_is_inside_its_own_limits():
    for tool in builtin_tools(lambda: 1000):
        schema = tool.info()
        defaults = {name: p["default"] for name, p in schema.parameters.get("properties", {}).items() if "default" in p}
        assert _hold_to_limits(defaults, schema.parameters) == [], schema.name


async def test_an_mcp_server_holds_its_own_limits():
    class _Served(_Echo):
        def info(self) -> ToolSchema:
            return ToolSchema(name="srv__echo", description="d", parameters=_LIMITED, scope="mcp", group="mcp/srv")

    registry = ToolRegistry()
    await registry.register(_Served(), scope="mcp")
    registry.own("mcp-srv", "mcp/srv")
    own = server_agent("srv", ["srv__echo"]).tools
    result = await registry.dispatch("srv__echo", {"wait": 900}, "mcp-srv", "", own)
    assert result.output == "wait=900 shape=round"
