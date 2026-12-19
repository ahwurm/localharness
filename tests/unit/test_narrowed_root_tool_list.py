"""A root that lists only some of its tools is given `tool_result_get` and holds the rest only when its file lists them."""

import yaml

from localharness.cli.start_cmd import _start_async
from tests.unit.test_start_cmd import _stub_start_boundaries


async def _root(tmp_path, monkeypatch, probe, tools=None, context=None):
    agent = {"name": "solo", "role": "r", "model": "inherit"}
    if tools is not None:
        agent["tools"] = tools
    if context is not None:
        agent["context"] = context
    (tmp_path / "agents").mkdir(parents=True, exist_ok=True)
    (tmp_path / "agents" / "solo.yaml").write_text(yaml.dump(agent))
    seen = []

    async def run(self):
        seen.append(await probe(self._agent))

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=run)
    await _start_async(None, False, False, str(tmp_path))
    return seen[0]


def _shown(agent):
    cfg = agent._config
    return set(agent._tools.get_tools_for_agent(cfg.name, cfg.division or "", cfg.tools))


def _lookup(agent, name):
    cfg = agent._config
    return agent._tools.lookup_tool(name, cfg.name, cfg.division or "", cfg.tools)


async def _call(agent, name, arguments):
    cfg = agent._config
    return await agent._tools.dispatch(name, arguments, cfg.name, cfg.division or "", cfg.tools)


async def test_a_root_that_inherits_nothing_is_shown_tool_result_get_and_reads_a_cut_result_back_with_it(
    tmp_path, monkeypatch
):
    async def probe(agent):
        handle = agent._ctx._eviction_store.put("the cut body")
        result = await _call(agent, "tool_result_get", {"id": handle})
        return list(agent._config.tools.add), _shown(agent), result

    add, shown, result = await _root(tmp_path, monkeypatch, probe, tools={"inherit": [], "add": ["read"]})
    assert add == ["read", "tool_result_get"]
    assert shown == {"read", "tool_result_get"}
    assert result.success and result.output == "the cut body"


async def test_a_root_that_denies_tool_result_get_is_not_shown_it_and_is_refused(tmp_path, monkeypatch):
    async def probe(agent):
        return (
            list(agent._config.tools.add),
            _shown(agent),
            _lookup(agent, "tool_result_get"),
            await _call(agent, "tool_result_get", {"id": "h"}),
        )

    add, shown, found, result = await _root(
        tmp_path, monkeypatch, probe, tools={"inherit": [], "add": ["read"], "deny": ["tool_result_get"]}
    )
    assert add == ["read"]
    assert shown == {"read"}
    assert found is None
    assert result.success is False
    assert result.error_type == "permission_denied"
    assert result.error == "Tool 'tool_result_get' exists but is not permitted for agent 'solo'"


async def test_a_default_root_sees_no_change_and_a_root_that_lists_the_tool_lists_it_once(tmp_path, monkeypatch):
    async def probe(agent):
        return list(agent._config.tools.add), "tool_result_get" in _shown(agent), _lookup(agent, "tool_result_get")

    add, shown, found = await _root(tmp_path, monkeypatch, probe)
    assert add == [] and shown and found is not None

    add, shown, found = await _root(
        tmp_path / "listed", monkeypatch, probe, tools={"inherit": [], "add": ["tool_result_get"]}
    )
    assert add == ["tool_result_get"] and add.count("tool_result_get") == 1
    assert shown and found is not None


async def test_a_root_with_eviction_off_is_not_given_a_tool_that_is_not_registered(tmp_path, monkeypatch):
    async def probe(agent):
        return list(agent._config.tools.add), agent._tools.has("tool_result_get"), _shown(agent)

    add, held, shown = await _root(
        tmp_path, monkeypatch, probe, tools={"inherit": [], "add": ["read"]}, context={"tool_result_eviction": False}
    )
    assert add == ["read"]
    assert held is False
    assert shown == {"read"}


HELD_ONLY_WHEN_LISTED = ("skill", "task", "memory_get", "memory_search")


async def test_a_narrowed_root_that_lists_skill_task_and_the_memory_tools_holds_them(tmp_path, monkeypatch):
    async def probe(agent):
        return _shown(agent), {n: (_lookup(agent, n), (await _call(agent, n, {})).error_type) for n in HELD_ONLY_WHEN_LISTED}

    shown, held = await _root(
        tmp_path, monkeypatch, probe, tools={"inherit": [], "add": ["read", *HELD_ONLY_WHEN_LISTED]}
    )
    assert shown == {"read", "tool_result_get", *HELD_ONLY_WHEN_LISTED}
    for name, (found, error_type) in held.items():
        assert found is not None and error_type == "validation_error", name


async def test_a_narrowed_root_that_lists_none_of_them_is_shown_none_and_is_refused_each(tmp_path, monkeypatch):
    async def probe(agent):
        return _shown(agent), {n: (_lookup(agent, n), await _call(agent, n, {})) for n in HELD_ONLY_WHEN_LISTED}

    shown, held = await _root(tmp_path, monkeypatch, probe, tools={"inherit": [], "add": ["read"]})
    assert shown == {"read", "tool_result_get"}
    for name, (found, result) in held.items():
        assert found is None, name
        assert result.success is False and result.error_type == "permission_denied", name
        assert result.error == f"Tool '{name}' exists but is not permitted for agent 'solo'"
