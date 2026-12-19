"""One rule says whether an agent holds a tool: the list the model is shown and the call that runs both ask it."""
import pytest

from localharness.config.models import ToolConfig
from localharness.tools import capabilities
from localharness.tools.base import Tool, ToolResult, ToolSchema
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.capabilities import MCPIsolationError
from localharness.tools.mcp import MCPToolWrapper, server_agent
from localharness.tools.registry import ToolRegistry
from tests.unit.test_capabilities import _Declared
from tests.unit.test_registry import _mcp_tool


class _Plain(Tool):
    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name

    def info(self) -> ToolSchema:
        return ToolSchema(name=self._name, description="A tool.", parameters={"type": "object", "properties": {}},
                          ingest="none", host="safe")

    async def _execute(self) -> ToolResult:
        return self.ok("ran")


@pytest.fixture(autouse=True)
def _floor_off(monkeypatch):
    monkeypatch.setattr(capabilities, "_FLOOR_ENABLED", False)


async def _base() -> ToolRegistry:
    reg = ToolRegistry()
    await register_builtin_tools(reg, eviction_store=object())
    for name in ("skill", "x"):
        await reg.register(_Plain(name), scope="global")
    await reg.register(_Plain("d"), scope="division", division_id="div")
    await reg.register(_Plain("read"), scope="division", division_id="div")
    await reg.register(_Plain("mine"), scope="agent", agent_id="a")
    await reg.register(_mcp_tool(), scope="mcp")
    reg.own("mcp-ctx", "mcp/ctx")
    return reg


@pytest.fixture
async def regs():
    base = await _base()
    return {
        "base": base,
        "server": ToolRegistry.from_allowed(["mcp:ctx__a", "skill"], base_registry=base, agent_id="mcp-ctx"),
        "plugin": ToolRegistry.from_allowed(["plugin:p.x", "read"], base_registry=base),
    }


def _own(**kw) -> ToolConfig:
    return server_agent("ctx", ["ctx__a"]).tools.model_copy(update=kw)


def assert_shown_equals_run(reg: ToolRegistry, agent: str, division: str, cfg: ToolConfig) -> None:
    shown = set()
    for key in reg.get_tools_for_agent(agent, division, cfg):
        tool = reg.lookup_tool(key, agent, division, cfg)
        assert tool is not None, f"{key} is shown but does not run"
        shown.add(id(tool))
    for name in {*reg._tools["global"], *reg._division_tools.get(division, {}), *reg._agent_tools.get(agent, {}),
                 *reg.mcp_tools_for(agent)}:
        if (tool := reg.lookup_tool(name, agent, division, cfg)) is not None:
            assert id(tool) in shown, f"{name} runs but is not shown"


_TABLE = {
    "default": ("base", "a", "", ToolConfig()),
    "global_and_division": ("base", "a", "div", ToolConfig(inherit=["global", "division"])),
    "global_only": ("base", "a", "", ToolConfig(inherit=["global"])),
    "division_only": ("base", "a", "div", ToolConfig(inherit=["division"])),
    "inherit_nothing": ("base", "a", "", ToolConfig(inherit=[])),
    "inherit_nothing_with_add": ("base", "a", "", ToolConfig(inherit=[], add=["read", "edit"])),
    "deny_read": ("base", "a", "", ToolConfig(deny=["read"])),
    "deny_names_nothing": ("base", "a", "", ToolConfig(deny=["bash"])),
    "division_tool_hides_global_tool": ("base", "a", "div", ToolConfig(inherit=["global"])),
    "server_agent_on_base": ("base", "mcp-ctx", "", _own()),
    "server_agent_on_child": ("server", "mcp-ctx", "", _own()),
    "server_agent_deny_prefixed_on_base": ("base", "mcp-ctx", "", _own(deny=["mcp:ctx__a"])),
    "server_agent_deny_prefixed_on_child": ("server", "mcp-ctx", "", _own(deny=["mcp:ctx__a"])),
    "server_agent_deny_bare_on_base": ("base", "mcp-ctx", "", _own(deny=["ctx__a"])),
    "server_agent_deny_bare_on_child": ("server", "mcp-ctx", "", _own(deny=["ctx__a"])),
    "child_default_inherit_with_entries": ("plugin", "a", "", ToolConfig(add=["plugin:p.x", "read"])),
    "child_inherit_nothing_with_entry": ("plugin", "a", "", ToolConfig(inherit=[], add=["plugin:p.x"])),
}


@pytest.mark.parametrize("row", _TABLE)
async def test_every_shown_key_runs_and_every_tool_that_runs_is_shown(regs, row):
    which, agent, division, cfg = _TABLE[row]
    assert_shown_equals_run(regs[which], agent, division, cfg)


async def test_the_table_shows_what_it_is_meant_to_show(regs):
    def shown(row):
        return set(regs[_TABLE[row][0]].get_tools_for_agent(*_TABLE[row][1:]))

    assert "mine" in shown("inherit_nothing") and "read" not in shown("inherit_nothing")
    assert {"x", "plugin:p.x"} <= shown("child_default_inherit_with_entries")
    assert shown("child_inherit_nothing_with_entry") == {"plugin:p.x"}
    assert "read" not in shown("deny_read") and "bash_exec" in shown("deny_names_nothing")


@pytest.mark.parametrize("which", ["base", "server"])
async def test_an_mcp_servers_agent_is_shown_its_entry_and_skill_and_nothing_else(regs, which):
    shown = regs[which].get_tools_for_agent("mcp-ctx", "", server_agent("ctx", ["ctx__a"]).tools)
    assert set(shown) == {"mcp:ctx__a", "skill"}


async def test_an_alias_key_is_never_shown_while_its_entry_key_is(regs):
    reg, cfg = regs["server"], server_agent("ctx", ["ctx__a"]).tools
    shown = reg.get_tools_for_agent("mcp-ctx", "", cfg)
    assert "mcp:ctx__a" in shown and "ctx__a" not in shown
    alias = reg.lookup_tool("ctx__a", "mcp-ctx", "", cfg)
    assert alias is not None and alias is reg.lookup_tool("mcp:ctx__a", "mcp-ctx", "", cfg)


async def test_an_entry_names_only_the_tool_it_finds(regs):
    base = regs["base"]
    narrow = ToolConfig(inherit=[], add=["plugin:p.read"])
    assert base.lookup_tool("read", "brief", "", narrow) is None
    with pytest.warns(UserWarning, match="unknown tool 'plugin:p.read'"):
        assert "read" not in base.get_tools_for_agent("brief", "", narrow)
    refused = await base.dispatch("read", {"path": "/nowhere"}, "brief", "", narrow)
    assert refused.error_type == "permission_denied"

    assert base.lookup_tool("ctx__a", "mcp-ctx", "", _own()) is not None
    assert (await base.dispatch("ctx__a", {}, "mcp-ctx", "", _own())).success

    for deny, call in (("mcp:ctx__a", "ctx__a"), ("ctx__a", "mcp:ctx__a")):
        cfg = _own(deny=[deny])
        assert base.lookup_tool(call, "mcp-ctx", "", cfg) is None
        assert (await base.dispatch(call, {}, "mcp-ctx", "", cfg)).error_type == "permission_denied"


async def test_in_a_childs_registry_an_entry_allows_the_bare_call_and_a_deny_of_either_spelling_refuses_both(regs):
    child = regs["plugin"]
    cfg = ToolConfig(inherit=[], add=["plugin:p.x"])
    assert set(child.get_tools_for_agent("a", "", cfg)) == {"plugin:p.x"}
    assert (await child.dispatch("x", {}, "a", "", cfg)).success
    for deny in ("x", "plugin:p.x"):
        denied = ToolConfig(inherit=[], add=["plugin:p.x"], deny=[deny])
        assert child.get_tools_for_agent("a", "", denied) == {}
        for call in ("x", "plugin:p.x"):
            assert (await child.dispatch(call, {}, "a", "", denied)).error_type == "permission_denied"


async def test_a_divisions_tool_hides_a_global_tool_of_the_same_name_whether_or_not_division_is_inherited(regs):
    base = regs["base"]
    narrow = ToolConfig(inherit=["global"])
    assert "read" not in base.get_tools_for_agent("a", "div", narrow)
    assert base.lookup_tool("read", "a", "div", narrow) is None
    wide = ToolConfig(inherit=["global", "division"])
    assert "read" in base.get_tools_for_agent("a", "div", wide)
    assert base.lookup_tool("read", "a", "div", wide) is base._division_tools["div"]["read"]
    assert base.lookup_tool("read", "a", "other", narrow) is base._tools["global"]["read"]


async def test_an_add_entry_is_not_resolved_in_another_agents_bucket(regs):
    base, cfg = regs["base"], ToolConfig(inherit=[], add=["mine"])
    assert base.lookup_tool("mine", "b", "", cfg) is None
    assert (await base.dispatch("mine", {}, "b", "", cfg)).error_type == "permission_denied"
    with pytest.warns(UserWarning, match="unknown tool 'mine'"):
        assert base.get_tools_for_agent("b", "", cfg) == {}


async def test_a_failed_isolation_check_refuses_a_call_that_reaches_an_entry():
    reg, tool = ToolRegistry(), _Declared("mcp/ctx")
    await reg.register(_Plain("read"), scope="global")
    await reg.register(tool, scope="mcp")
    reg.own("mcp-ctx", "mcp/ctx")
    cfg = ToolConfig(inherit=[], add=["mcp:ctx__a"])
    assert reg.lookup_tool("read", "mcp-ctx", "", cfg) is None
    tool.group = "mcp/exa"
    with pytest.raises(MCPIsolationError):
        reg.lookup_tool("read", "mcp-ctx", "", cfg)
    with pytest.raises(MCPIsolationError):
        await reg.dispatch("read", {}, "mcp-ctx", "", cfg)


async def test_the_entries_of_a_servers_agent_are_resolved_once_per_call(monkeypatch):
    names = [f"ctx__t{i}" for i in range(100)]
    reg = ToolRegistry()
    await reg.register(_Plain("skill"), scope="global")
    for i in range(100):
        await reg.register(MCPToolWrapper(f"t{i}", "d", {"type": "object", "properties": {}}, session=None,
                                          server_name="ctx"), scope="mcp")
    reg.own("mcp-ctx", "mcp/ctx")
    cfg = server_agent("ctx", names).tools
    calls = []
    real = ToolRegistry.mcp_tools_for

    def counting(self, agent_id):
        calls.append(agent_id)
        return real(self, agent_id)

    monkeypatch.setattr(ToolRegistry, "mcp_tools_for", counting)
    assert set(reg.get_tools_for_agent("mcp-ctx", "", cfg)) == {*(f"mcp:{n}" for n in names), "skill"}
    assert len(calls) == 1
    calls.clear()
    assert reg.lookup_tool("ctx__t7", "mcp-ctx", "", cfg) is not None
    assert len(calls) == 1
    calls.clear()
    assert reg._agent_has_ingest("mcp-ctx", "", cfg)
    assert len(calls) == 2


class _Recorded(_Plain):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.runs: list[str] = []

    async def _execute(self) -> ToolResult:
        self.runs.append(self._name)
        return self.ok("ran")


async def test_refusal_is_none_for_every_name_that_runs_and_is_what_dispatch_answers_for_every_other(regs):
    answers = set()
    for row, (which, agent, division, cfg) in _TABLE.items():
        reg = regs[which]
        names = {*reg._tools["global"], *reg._division_tools.get(division, {}), *reg._agent_tools.get(agent, {}),
                 *reg.mcp_tools_for(agent), "Bash", "nothing_answers_to_this", "plugin:p.read", "mcp:ctx__a", "ctx__a"}
        for name in names:
            refusal = reg.refusal(name, agent, division, cfg)
            if reg.lookup_tool(name, agent, division, cfg) is not None:
                assert refusal is None, (row, name)
            else:
                assert refusal == await reg.dispatch(name, {}, agent, division, cfg), (row, name)
            answers.add(refusal.error_type if refusal else None)
    assert answers == {None, "permission_denied", "not_found"}


async def test_refusal_runs_nothing():
    reg, tool, pre, post = ToolRegistry(), _Recorded("rec"), [], []
    await reg.register(tool, scope="global")
    await reg.register(_Recorded("other"), scope="global")
    reg.register_pre_hook(lambda **kw: pre.append(kw))
    reg.register_post_hook(lambda **kw: post.append(kw))
    cfg = ToolConfig(inherit=[], add=["rec"])
    assert reg.refusal("rec", "a", "", cfg) is None
    assert reg.refusal("other", "a", "", cfg).error_type == "permission_denied"
    assert tool.runs == [] and pre == [] and post == []
