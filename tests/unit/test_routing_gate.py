"""Routing gate: the scorer's first-root-delegation rule and the prompt file's shape."""

import json
import re
from pathlib import Path

import yaml

from localharness.bench.routing import Prompt, first_delegations, load_prompts, main, render, score

PROMPTS_FILE = Path(__file__).resolve().parents[2] / "bench" / "routing" / "prompts.yaml"


def _user(text):
    return {"event_type": "UserMessage", "content": text}


def _call(tool, agent_id=None, child=False, **params):
    if agent_id is not None:
        params["agent_id"] = agent_id
    return {
        "event_type": "Action", "action_type": "tool_call", "tool_name": tool,
        "tool_params": params, "parent_id": "root-1" if child else None,
    }


EVENTS = [
    _user("p1"), _call("agent", "mcp_context7"), _call("agent", "mcp-exa", child=True),
    _user("p2"), _call("agent", "mcp-exa", child=True), _call("agent", "web-researcher"), _call("agent", "mcp-exa"),
    _user("p3"), _call("read", path="x"),
    _user("p4"), _call("agent", "explore"),
]
PROMPTS = [
    Prompt("p1", "mcp-context7"), Prompt("p2", "mcp-exa"), Prompt("p3", None), Prompt("p4", None),
    Prompt("p5", "mcp-context7"),
]


def test_routing_gate_scores_first_root_delegation(tmp_path, capsys):
    firsts = first_delegations(EVENTS)
    assert firsts == {"p1": "mcp-context7", "p2": "web-researcher", "p3": None, "p4": "explore"}
    rows = score(PROMPTS, firsts)
    assert [right for _, _, right in rows] == [True, False, True, False, False]
    assert rows[4][1] == "not run"
    text, passed = render(rows, ("context7", "exa"))
    assert passed is False
    assert (
        "routing: 2 of 5 right first try with context7, exa loaded: below 18; "
        "the fix is the agent's description and delegation hint."
    ) in text
    lines = text.splitlines()
    assert any("-> web-researcher (want mcp-exa)" in line for line in lines)
    assert lines[-2] == "web-researcher first: 1" and lines[-1].startswith("routing: 2 of 5")

    session = tmp_path / "s.jsonl"
    session.write_text("\n".join(json.dumps(e) for e in EVENTS), encoding="utf-8")
    prompts_path = tmp_path / "prompts.yaml"
    prompts_path.write_text(
        yaml.safe_dump({"prompts": [{"text": p.text, "agent": p.agent} for p in PROMPTS]}), encoding="utf-8"
    )
    assert main([str(session), "--prompts", str(prompts_path), "--loaded", "context7,exa"]) == 1
    assert "routing: 2 of 5 right first try with context7, exa loaded: below 18;" in capsys.readouterr().out


def test_routing_gate_passes_at_18_of_20_only_with_both_servers():
    def rows(right):
        return [(Prompt(f"q{i}", "mcp-exa"), "mcp-exa" if i < right else "explore", i < right) for i in range(20)]

    text, passed = render(rows(18), ("context7", "exa"))
    assert passed is True and text.endswith(": pass.")
    text, passed = render(rows(18), ("context7",))
    assert passed is False
    assert "reported only; the pass needs context7 and exa loaded." in text
    assert render(rows(17), ("context7", "exa"))[1] is False



def test_routing_gate_prompts_are_twenty_with_four_needing_no_server():
    prompts = load_prompts(PROMPTS_FILE)
    agents = [p.agent for p in prompts]
    assert len(prompts) == 20
    assert (agents.count("mcp-context7"), agents.count("mcp-exa"), agents.count(None)) == (8, 8, 4)
    assert len({p.text for p in prompts}) == 20
    assert not any(re.search(r"\b(context7|exa|mcp)\b", p.text, re.I) for p in prompts)
