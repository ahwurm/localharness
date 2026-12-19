"""A config child is shown the tools it holds: the `edit` its `write` implies and the `skill` the harness adds, with what the file wrote kept."""
import inspect
import warnings

import pytest

from localharness.agent import subagent
from localharness.agent.permissions import PermissionEvaluator
from localharness.agent.subagent import _config_child_allowed, _with_held_tools_listed, dispatch_config_subagent
from localharness.config.models import AgentConfig, BudgetConfig, PermissionConfig, ToolConfig
from localharness.tools.builtin import register_builtin_tools
from localharness.tools.capabilities import CoResidenceError
from localharness.tools.registry import ToolRegistry
from tests.unit.test_capabilities import _builtin_registry
from tests.unit.test_git_read_registration import HANDOFF, _child_cfg
from tests.unit.test_subagent_narrowing import install_fake_loop
from tests.unit.test_tool_list_rule import _Plain, assert_shown_equals_run


@pytest.fixture(autouse=True)
def _ledger(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALHARNESS_VERIFICATION_LEDGER_DIR", str(tmp_path / "ledger"))


def _cfg(**tools) -> AgentConfig:
    return AgentConfig(name="cfg", role="r", tools=ToolConfig(**tools), permissions=PermissionConfig(budget=BudgetConfig()))


async def _dispatch(monkeypatch, base, cfg, **kw):
    loops = install_fake_loop(monkeypatch)
    await dispatch_config_subagent(
        "t", agent_config=cfg, llm=object(), bus=object(), base_registry=base, parent_session_id="p",
        permission_evaluator=PermissionEvaluator(), **kw)
    return loops[-1]


def _shown(child):
    return set(child.tool_registry.get_tools_for_agent("cfg", "", child.config.tools))


async def _run(child, name, arguments):
    return await child.tool_registry.dispatch(name, arguments, "cfg", "", child.config.tools)


async def _plain_base():
    base = await _builtin_registry()
    await base.register(_Plain("x"), scope="global")
    return base


@pytest.mark.parametrize("row", ["write_only", "defaults_only", "plugin_entry", "denied_edit", "narrowed_call"])
async def test_a_config_child_is_shown_what_it_holds_and_it_all_dispatches(row, monkeypatch, tmp_path):
    base = await _plain_base()
    kw = {}
    cfg, expected = {
        "write_only": (_cfg(inherit=[], add=["write"]), {"write", "edit", "skill"}),
        "defaults_only": (_cfg(inherit=[]), {"read", "glob", "grep", "skill"}),
        "plugin_entry": (_cfg(inherit=[], add=["plugin:p.x"]), {"plugin:p.x", "skill"}),
        "denied_edit": (_cfg(inherit=[], add=["write"], deny=["edit"]), {"write", "skill"}),
        "narrowed_call": (_cfg(inherit=[], add=["write", "bash_exec"]), {"write"}),
    }[row]
    if row == "narrowed_call":
        base, kw = ToolRegistry.from_allowed(["write"], base_registry=base), {"narrowed": True}
    child = await _dispatch(monkeypatch, base, cfg, **kw)
    assert_shown_equals_run(child.tool_registry, "cfg", "", child.config.tools)
    assert _shown(child) == expected
    if row == "write_only":
        path = tmp_path / "a.txt"
        assert (await _run(child, "write", {"path": str(path), "content": "one"})).success
        assert (await _run(child, "edit", {"path": str(path), "old_string": "one", "new_string": "two"})).success
        assert path.read_text() == "two"
        result = await _run(child, "skill", {"name": "nothing"})
        assert result.error_type != "permission_denied" and "is not permitted for agent" not in (result.error or "")
    if row == "plugin_entry":
        assert (await _run(child, "x", {})).success
        denied = await _dispatch(monkeypatch, base, _cfg(inherit=[], add=["plugin:p.x"], deny=["x"]))
        assert "plugin:p.x" not in _shown(denied) and "x" not in _shown(denied)
        assert (await _run(denied, "x", {})).error_type == "permission_denied"


async def test_a_child_that_denies_edit_neither_sees_nor_runs_it(monkeypatch, tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one")
    child = await _dispatch(monkeypatch, await _builtin_registry(), _cfg(inherit=[], add=["write"], deny=["edit"]))
    assert "edit" not in _shown(child)
    assert child.tool_registry.lookup_tool("edit", "cfg", "", child.config.tools) is None
    result = await _run(child, "edit", {"path": str(path), "old_string": "one", "new_string": "two"})
    assert result.success is False and "Unknown tool 'edit'" in result.error
    assert path.read_text() == "one"


async def test_a_child_with_the_default_inherit_is_shown_what_it_was_shown(monkeypatch):
    base = await _plain_base()
    for tools in ({"add": ["read", "grep"]}, {"add": ["plugin:p.x", "read"]}, {}):
        cfg = _cfg(**tools)
        before = ToolRegistry.from_allowed(_config_child_allowed(cfg), base_registry=base)
        child = await _dispatch(monkeypatch, base, cfg)
        assert _shown(child) == set(before.get_tools_for_agent("cfg", "", cfg.tools))


async def test_over_a_registry_without_skill_a_child_is_shown_write_and_edit_and_no_warning_is_raised(monkeypatch):
    base = ToolRegistry()
    await register_builtin_tools(base)
    child = await _dispatch(monkeypatch, base, _cfg(inherit=[], add=["write"]))
    assert child.config.tools.add == ["write", "edit"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _shown(child) == {"write", "edit"}
    assert not [w for w in caught if "unknown tool" in str(w.message)]


async def test_a_config_child_that_inherits_nothing_is_shown_write_edit_and_skill_in_its_request(mock_llm_client, bus):
    llm = mock_llm_client([mock_llm_client.Response(content=HANDOFF), mock_llm_client.Response(content="CONFIRMED")])
    requested = []
    original = llm.stream_complete

    async def wrapped(messages, *a, **kw):
        requested.append([getattr(t, "name", None) or t["name"] for t in kw.get("tools") or []])
        return await original(messages, *a, **kw)
    llm.stream_complete = wrapped
    await dispatch_config_subagent(
        "Review draft.md", agent_config=_child_cfg(inherit=[], add=["write"]), llm=llm, bus=bus,
        base_registry=await _builtin_registry(), parent_session_id="parent", permission_evaluator=PermissionEvaluator())
    assert set(requested[0]) == {"write", "edit", "skill"}


async def test_a_written_typo_stays_in_a_childs_add_and_still_warns(monkeypatch):
    child = await _dispatch(monkeypatch, await _builtin_registry(), _cfg(inherit=[], add=["write", "wrte"]))
    assert child.config.tools.add == ["write", "wrte", "edit", "skill"]
    with pytest.warns(UserWarning, match="unknown tool 'wrte'"):
        assert _shown(child) == {"write", "edit", "skill"}


async def test_the_childs_add_is_one_named_function_and_the_registry_takes_no_flag():
    assert list(inspect.signature(ToolRegistry.from_allowed).parameters) == ["allowed", "base_registry", "agent_id"]
    base = await _builtin_registry()
    two = ToolRegistry.from_allowed(["write", "edit"], base_registry=base)
    three = ToolRegistry.from_allowed(["write", "edit", "skill"], base_registry=base)
    cfg = _cfg(inherit=[], add=["write"])
    out = _with_held_tools_listed(cfg, ["write", "edit", "skill"], two)
    assert out.tools.add == ["write", "edit"] and cfg.tools.add == ["write"]
    assert _with_held_tools_listed(cfg, ["write", "edit", "skill"], three).tools.add == ["write", "edit", "skill"]
    typo = _cfg(add=["write", "wrte"])
    assert _with_held_tools_listed(typo, ["write", "wrte", "edit", "skill"], two).tools.add == ["write", "wrte", "edit"]
    stripped = _cfg(add=["read", "agent"])
    read_only = ToolRegistry.from_allowed(["read"], base_registry=base)
    assert _with_held_tools_listed(stripped, ["read", "skill"], read_only).tools.add == ["read", "agent"]
    whole = _cfg(add=["write", "edit"])
    assert _with_held_tools_listed(whole, ["write", "edit"], two) is whole
    assert _with_held_tools_listed(whole, ["write"], three) is whole


async def test_with_the_floor_on_a_child_that_lists_a_web_tool_and_the_shell_is_refused_before_the_rewrite(
    monkeypatch,
):
    called = []
    monkeypatch.setattr(subagent, "_with_held_tools_listed", lambda *a: called.append(a))
    with pytest.raises(CoResidenceError):
        await _dispatch(monkeypatch, await _builtin_registry(), _cfg(inherit=[], add=["web_fetch", "bash_exec"]))
    assert called == []
