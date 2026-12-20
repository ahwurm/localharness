"""The docs for the tool list, `delegates` and a project's agent file say what the code does."""
import logging
import re

import pytest
import yaml

from localharness.agent import subagent
from localharness.agent.permissions import PermissionEvaluator
from localharness.agent.subagent import UNFIT_AGENT
from localharness.cli.start_cmd import _delegates_warnings
from localharness.config.models import AgentConfig, PermissionConfig, ToolConfig
from localharness.core.types import ToolCall
from localharness.orchestrator.cards import AgentCardRegistry
from localharness.tools.builtin.agent_tool import DelegationArgError
from tests.unit.test_agent_delegates import _runner
from tests.unit.test_docs_convergence import _read, _swap, section
from tests.unit.test_gate_loop_wiring import _NOT_LISTED, _both, _calls, _drive, _refusals, _rig
from tests.unit.test_project_agent_held_to_machine import MINIMAL, _load, _theirs, _write, _yours

GATE = "## Human approval gate"
SECURITY_WORDS = (
    (GATE, "A call to a tool the agent does not hold is refused before the decision function and never runs"),
    (GATE, "replaces its role, and can narrow the `tools` and `delegates` you set for it and widen neither"),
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


def _held(root, yours, theirs):
    g, ws = root / "global", root / "proj" / ".localharness"
    _write(g / "config.yaml", MINIMAL)
    ws.mkdir(parents=True)
    _yours(g, tools=yours)
    _theirs(ws, tools=theirs)
    return _load(g, ws)


@pytest.mark.parametrize(("yours", "kept"), [(["global"], ["read", "grep"]), ([], ["read"])], ids=["inherits-global", "does-not"])
def test_a_project_add_is_held_to_your_list_unless_yours_inherits_global(tmp_path, yours, kept):
    _, cfg = _held(tmp_path, {"inherit": yours, "add": ["read"]}, {"inherit": [], "add": ["read", "grep"]})
    assert cfg.tools.add == kept


CHANGELOG_WORDS = (
    "in every mode: `Tool '…' exists but is not permitted for agent '…'`",
    "- **`Tool '…' exists but is not permitted for agent '…'` is what the agent you talk to now gets",
    "List the tool in `tools.add`",
    "An agent with `inherit: []` and the shell",
    "counts as an action",
    "now also bounds an agent only the project defines",
    "lists the agents its `agent` tool may call",
)
CHANGELOG_SECTIONS = ["Added", "Changed", "Security", "Known limitations"]
TOP_HEADING = "## [0.36.0] — 2026-12-19"
SECTION_LINE = "the entry's sections are not Added, Changed, Security, Known limitations in that order"
ID_OR_VERSION = re.compile(r"[A-Z]{3,6}-\d{2}|[Pp]hase \d|\d+\.\d+\.\d+")
SPAN = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def top_entry(text: str) -> str:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(TOP_HEADING))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## [")), len(lines))
    return "\n".join(lines[start:end])


def quote(entry: str, prefix: str) -> str:
    found = next((s for s in SPAN.findall(entry) if s.startswith(prefix)), None)
    assert found is not None, f"the top changelog entry quotes nothing that starts {prefix!r}"
    return found


def check_changelog_words(entry: str) -> list[str]:
    flat = _flat(entry)
    body = entry.partition("\n")[2]
    found = [f"the top changelog entry does not say {n}" for n in CHANGELOG_WORDS if n not in flat]
    found += [] if entry.startswith(TOP_HEADING) else [f"the top changelog entry is not headed {TOP_HEADING}"]
    found += [] if re.findall(r"^### (.+)$", entry, re.M) == CHANGELOG_SECTIONS else [SECTION_LINE]
    found += ["the top changelog entry carries a version number or an id"] if ID_OR_VERSION.search(body) else []
    return found


def test_changelog_words_live():
    assert check_changelog_words(top_entry(_read("CHANGELOG.md"))) == []


def test_changelog_words_bites():
    entry = top_entry(_read("CHANGELOG.md"))
    for needle in CHANGELOG_WORDS:
        assert check_changelog_words(_swap(entry, needle, "x")) == [f"the top changelog entry does not say {needle}"]
    assert check_changelog_words(entry.replace(TOP_HEADING, "## [x]", 1)) == [f"the top changelog entry is not headed {TOP_HEADING}"]
    assert check_changelog_words(entry.replace("### Security", "### Other")) == [SECTION_LINE]
    assert check_changelog_words(entry + "\nSee 1.2.3.") == ["the top changelog entry carries a version number or an id"]
    assert check_changelog_words(entry + "\nSee Phase 7.") == ["the top changelog entry carries a version number or an id"]
    assert len(check_changelog_words("## [x]\n")) == len(CHANGELOG_WORDS) + 2


def _any(span: str) -> str:
    return re.escape(span).replace("…", ".+").replace("<file>", ".+").replace("<name>", ".+")


def _denies(pattern: str, name: str) -> bool:
    call = ToolCall(name="agent", arguments={"agent_id": name, "task": "t"})
    return PermissionEvaluator().evaluate(call, PermissionConfig(deny_patterns=[pattern])).denied


def _tail(span: str) -> str:
    return span.removeprefix("…")


def _full(span: str, text: str) -> bool:
    return re.fullmatch(_any(span), text) is not None


def _start(span: str, *texts: str) -> bool:
    return all(re.match(_any(span), t) for t in texts)


LOCKS = {
    "refusal": ("Tool '", lambda q, c: _full(q, c["refusal"]), None),
    "unknown": ("Unknown tool 'Bash'", lambda q, c: q == c["bash"], None),
    "helper_unknown": ("Unknown tool '…'", lambda q, c: _start(q, c["near"], c["far"]), None),
    "helper_near": ("Did you mean: …", lambda q, c: _full(q, c["near"].split(". ", 1)[1]), None),
    "helper_far": ("Callable tools: …", lambda q, c: _full(q, c["far"].split(". ", 1)[1]), None),
    "narrowed_note": ("ignoring tools.add", lambda q, c: _full(q, c["note"]), None),
    "delegate_refusal": ("you may delegate only to", lambda q, c: _start(q, c["delegate"]), None),
    "start_warning": ("delegates: no agent named", lambda q, c: q == c["warning"], None),
    "log_tail": ("…; add it to tools.add", lambda q, c: c["logged"][0].endswith(_tail(q)) and not c["logged"][1].endswith(_tail(q)), None),
    "window_floor": ("will not run: needs", lambda q, c: re.search(_any(q), c["unfit"]) is not None, None),
    "unreadable_file": ("skipping unreadable agent file", lambda q, c: q in c["start_cmd"], None),
    "deny_hyphen": ("agent(", lambda q, c: _denies(q, "web-researcher"), None),
    "deny_underscore": ("web_researcher", lambda q, c: not _denies(quote(c["entry"], "agent("), q), lambda q: "web-researcher"),
}


async def _code(bus, tmp_path, caplog) -> dict:
    registry, _ = await _both()
    held = ToolConfig(inherit=[], add=["peek"])
    child = type(registry).from_allowed(["peek"], base_registry=registry)
    caplog.set_level(logging.WARNING, logger="localharness.agent.loop")
    (tmp_path / "log").mkdir()
    rig = await _rig(bus, tmp_path / "log", _calls(("bash_exec", {}), ("nothing_here", {})), tools=_NOT_LISTED)
    await _drive("turn", rig.loop)
    with pytest.raises(DelegationArgError) as err:
        await _runner(subagent, available_agents=["a-b"], delegatees=["a-b"])("zzzz", "t")
    return {
        "entry": top_entry(_read("CHANGELOG.md")),
        "refusal": registry.refusal("bash_exec", "brief", "", held).error,
        "bash": registry.refusal("Bash", "brief", "", ToolConfig()).error,
        "near": child.refusal("peak", "brief", "", held).error,
        "far": child.refusal("bash_exec", "brief", "", held).error,
        "note": _held(tmp_path / "note", {"inherit": [], "add": ["read"]},
                      {"inherit": [], "add": ["read", "bash_exec", "write"]})[0].agent_warnings[0],
        "delegate": str(err.value),
        "warning": _delegates_warnings(["web-reserch"], AgentCardRegistry())[0],
        "logged": [r.getMessage() for r in _refusals(caplog)],
        "unfit": UNFIT_AGENT.format(name="helper", needed="9,000 tokens", window=4096),
        "start_cmd": _read("src/localharness/cli/start_cmd.py"),
    }


async def test_each_line_the_changelog_quotes_is_the_codes_own(bus, tmp_path, caplog):
    code = await _code(bus, tmp_path, caplog)
    for name, (prefix, agrees, _) in LOCKS.items():
        assert agrees(quote(code["entry"], prefix), code), name


async def test_each_quote_lock_fails_when_its_quote_changes(bus, tmp_path, caplog):
    code = await _code(bus, tmp_path, caplog)
    for name, (prefix, agrees, broken) in LOCKS.items():
        assert not agrees((broken or (lambda q: "x" + q))(quote(code["entry"], prefix)), code), name
