"""A file a tool call stored rides that call's Observation as a typed tag (protocol v4), through a registry
that is not core's own; nothing in the result's metadata does."""
from types import SimpleNamespace

import pytest

from localharness.agent.context import ContextManager
from localharness.agent.loop import AgentLoop
from localharness.agent.permissions import PermissionEvaluator
from localharness.config.models import AgentConfig, PermissionConfig
from localharness.core.artifacts import write_artifact
from localharness.core.events import ARTIFACT_ID_RE, Observation, TurnCompleted
from localharness.tools.base import Tool, ToolSchema

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
VALID_ID = "art-20260930-120000-abcdef"


class _Registry:
    """Its one tool is the image plugin's: it stores a file when given a root, then answers with `result`."""

    def __init__(self, result, root=None):
        self._result, self._root, self.ref = result, root, None

    def global_tools(self):
        return []

    def get_tools_for_agent(self, agent_id, division_id, tool_config):
        return {}

    def lookup_tool(self, name, agent_id, division_id, tool_config):
        return SimpleNamespace(info=lambda: ToolSchema(name=name, description="d", parameters={}, host="safe",
                                                       source_plugin="image"))

    async def dispatch(self, name, arguments, agent_id, division_id, tool_config):
        if self._root is not None:
            self.ref = write_artifact(self._root, "image", PNG, "image/png")
        return self._result


async def _observe(mock_llm_client, bus, registry) -> Observation:
    R, TC = mock_llm_client.Response, mock_llm_client.ToolCall
    llm = mock_llm_client([R(content=None, tool_calls=[TC(id="tc-1", name="generate_image",
                                                          arguments={})]),
                           R(content="Done.")])
    loop = AgentLoop(
        config=AgentConfig(name="test-agent", role="Test agent.",
                           permissions=PermissionConfig(mode="unattended")),
        llm=llm, bus=bus, context_manager=ContextManager(), tool_registry=registry,
        permission_evaluator=PermissionEvaluator(),
    )
    await loop.run_turn("draw")
    assert len(bus.history(event_types=[TurnCompleted])) == 1
    [obs] = [e for e in bus.history(event_types=[Observation]) if e.tool_call_id == "tc-1"]
    return obs


# Tool.ok / Tool.err never touch self: called unbound, they are exactly the plugin contract.
def _ok(**metadata):
    return Tool.ok(None, "Image saved", **metadata)


@pytest.mark.asyncio
async def test_a_file_the_call_stored_reaches_the_observation(mock_llm_client, bus, tmp_path):
    registry = _Registry(_ok(), tmp_path)
    obs = await _observe(mock_llm_client, bus, registry)
    assert obs.artifact == registry.ref
    assert ARTIFACT_ID_RE.fullmatch(obs.artifact.id)
    assert obs.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("claimed", [
    {"plugin": "image", "kind": "image", "id": VALID_ID, "mime": "image/png"},
    {"plugin": "../x", "kind": "image", "id": VALID_ID, "mime": "image/png"},
    "not-a-dict",
    42,
], ids=["well-formed", "traversal-plugin", "string", "int"])
async def test_an_artifact_in_the_metadata_is_not_read_and_the_turn_continues(mock_llm_client, bus, claimed):
    obs = await _observe(mock_llm_client, bus, _Registry(_ok(artifact=claimed)))
    assert obs.artifact is None
    assert obs.error is None
    assert obs.output == "Image saved"


@pytest.mark.asyncio
async def test_a_failed_result_carries_no_artifact(mock_llm_client, bus, tmp_path):
    registry = _Registry(Tool.err(None, "comfy down"), tmp_path)
    obs = await _observe(mock_llm_client, bus, registry)
    assert registry.ref is not None and obs.artifact is None
    assert obs.error is not None


def test_an_old_logged_observation_with_the_v2_field_still_loads():
    old = {"agent_id": "a", "session_id": "s", "observation_type": "tool_result",
           "output": "Image saved", "image" + "_id": VALID_ID}
    obs = Observation.model_validate(old)
    assert obs.artifact is None
