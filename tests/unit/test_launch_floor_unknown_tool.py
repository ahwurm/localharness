import warnings

from localharness.config.models import AgentConfig
from localharness.cli.start_serving import launch_floor


def _agent(*add):
    return AgentConfig(name="wren", role="r", tools={"add": list(add)})


async def test_the_floor_does_not_warn_about_tools_that_register_after_it():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        await launch_floor(_agent("agent", "task", "export"))
    assert not [str(w.message) for w in seen if "unknown tool" in str(w.message)]


async def test_the_floor_still_warns_about_a_tool_that_does_not_exist():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        await launch_floor(_agent("agent", "no_such_tool"))
    assert [str(w.message) for w in seen if "unknown tool" in str(w.message)] == [
        "Agent 'wren' tool_config.add contains unknown tool 'no_such_tool'"]
