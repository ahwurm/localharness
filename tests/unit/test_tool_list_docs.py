"""The docs for the tool list, `delegates` and a project's agent file say what the code does."""
import re

import pytest
import yaml

from localharness.config.models import AgentConfig
from tests.unit.test_docs_convergence import _read, _swap, section
from tests.unit.test_project_agent_held_to_machine import MINIMAL, _load, _theirs, _write, _yours

GATE = "## Human approval gate"
SECURITY_WORDS = (
    (GATE, "A call to a tool the agent does not hold is refused before the decision function and never runs"),
    (GATE, "replaces its role, and can narrow its `tools` and `delegates` and widen neither"),
)
EXAMPLES = "## Limiting an agent: `tools` and `delegates`"
EXAMPLES_WORDS = (
    (EXAMPLES, "Both are enforced, not advice"),
    (EXAMPLES, "`[]` leaves it without the `agent` tool"),
    (EXAMPLES, "keeps your file's `inherit`, `add` and `deny`"),
    (EXAMPLES, "(`mcp_servers` alone included)"),
    (EXAMPLES, "unless yours inherits `global`"),
)


def _flat(text: str | None) -> str:
    return " ".join((text or "").split())


def _check(text: str, words: tuple[tuple[str, str], ...], doc: str) -> list[str]:
    return [f"{doc} under {h!r} does not say {n}" for h, n in words if n not in _flat(section(text, h))]


def check_security_words(text: str) -> list[str]:
    return _check(text, SECURITY_WORDS, "SECURITY.md")


def check_examples_words(text: str) -> list[str]:
    return _check(text, EXAMPLES_WORDS, "examples/README.md")


def _bites(check, doc: str, words: tuple[tuple[str, str], ...], text: str) -> None:
    for heading, needle in words:
        assert check(_swap(text, needle, "x")) == [f"{doc} under {heading!r} does not say {needle}"]
    assert len(check("## Nothing\n")) == len(words)


def test_security_words_live():
    assert check_security_words(_read("SECURITY.md")) == []


def test_security_words_bites():
    _bites(check_security_words, "SECURITY.md", SECURITY_WORDS, _read("SECURITY.md"))


def test_examples_words_live():
    assert check_examples_words(_read("examples/README.md")) == []


def test_examples_words_bites():
    _bites(check_examples_words, "examples/README.md", EXAMPLES_WORDS, _read("examples/README.md"))


def _yaml_blocks(text: str) -> list:
    return [yaml.safe_load(b) for b in re.findall(r"```yaml\n(.*?)```", section(text, EXAMPLES) or "", re.S)]


def test_the_examples_yaml_blocks_parse_and_validate_as_delegates():
    blocks = _yaml_blocks(_read("examples/README.md"))
    assert blocks == [{"delegates": ["web-researcher", "cruncher"]}, {"delegates": []}]
    for block in blocks:
        assert AgentConfig(name="a", role="r", **block).delegates == block["delegates"]


@pytest.mark.parametrize(("yours", "kept"), [(["global"], ["read", "grep"]), ([], ["read"])], ids=["inherits-global", "does-not"])
def test_a_project_add_is_held_to_your_list_unless_yours_inherits_global(tmp_path, yours, kept):
    g, ws = tmp_path / "global", tmp_path / "proj" / ".localharness"
    _write(g / "config.yaml", MINIMAL)
    ws.mkdir(parents=True)
    _yours(g, tools={"inherit": yours, "add": ["read"]})
    _theirs(ws, tools={"inherit": [], "add": ["read", "grep"]})
    assert _load(g, ws)[1].tools.add == kept
