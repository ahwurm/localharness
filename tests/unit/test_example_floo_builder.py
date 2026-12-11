"""The floo-builder example agent (examples/agents/floo-builder.yaml) stays valid
against the real agent schema, and its Floo MCP server entry keeps the API-key
form LocalHarness can actually run: Streamable HTTP, bearer header filled from
the FLOO_KEY environment variable, never a pasted key or an OAuth block."""
from __future__ import annotations

from pathlib import Path

import yaml

from localharness.config.models import AgentConfig

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "agents" / "floo-builder.yaml"


def _load() -> AgentConfig:
    return AgentConfig.model_validate(yaml.safe_load(EXAMPLE.read_text(encoding="utf-8")))


def test_floo_builder_example_validates():
    agent = _load()
    assert agent.name == "floo-builder"
    assert "floo" in agent.capabilities


def test_floo_builder_wires_floo_mcp_with_api_key_header():
    servers = _load().tools.mcp_servers
    assert len(servers) == 1
    server = servers[0]
    assert server.name == "floo"
    assert server.transport == "streamable_http"
    assert server.url == "https://api.getfloo.com/mcp"
    assert server.headers["Authorization"].get_secret_value() == "Bearer ${FLOO_KEY}"
