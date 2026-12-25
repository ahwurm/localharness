"""#19 repro: REPL agent-creation must actually write a config.

These tests drive the REAL user path — OrchestratorREPL.run() with a real
AgentCreationFlow and a real AgentCreationWorkflow — faking only the process
boundaries (scripted terminal, tuple-shaped LLM client, event bus). The LLM
fake is conftest's MockLLMClient, whose stream_complete returns the REAL
LLMClient contract: a (message, usage) TUPLE (provider/client.py), never a
bare message. #19 was masked precisely by a bare-message mock — do not lower
the fidelity of these fakes.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import yaml

from localharness.cli.repl import OrchestratorREPL
from localharness.config.loader import ConfigLoader
from localharness.orchestrator.cards import AgentCardRegistry
from localharness.orchestrator.router import AgentCreationFlow
from localharness.orchestrator.workflow import WorkflowState

ROLE = "Track stock prices and summarize the daily moves"


class ScriptedChannel:
    """Terminal stand-in: yields scripted user inputs, records sent messages."""

    channel_id = "terminal"

    def __init__(self, inputs: list[str]) -> None:
        self._inputs = list(inputs)
        self.sent: list[str] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def read_input(self) -> str:
        if not self._inputs:
            raise EOFError()
        return self._inputs.pop(0)

    async def send_message(self, text: str, metadata: dict | None = None) -> None:
        self.sent.append(text)


def _repl(channel: ScriptedChannel, llm, config_dir=None):
    orch = AgentCreationFlow(AgentCardRegistry())
    agent = MagicMock()
    agent._config.name = "orchestrator"
    agent.current_session_id = "sess-1"
    agent._llm = llm
    agent.run_turn = AsyncMock()
    bus = AsyncMock()
    repl = OrchestratorREPL(
        orchestrator=orch, agent_loop=agent, channel=channel, bus=bus,
        config_dir=config_dir,
    )
    return repl, orch, agent, bus


def _bound_repl(channel: ScriptedChannel, llm, tmp_path):
    home, ws = tmp_path / "home", tmp_path / "proj" / ".localharness"
    home.mkdir()
    ws.mkdir(parents=True)
    orch = AgentCreationFlow(AgentCardRegistry(loader=ConfigLoader(config_dir=home, local_config_dir=ws)))
    agent = MagicMock()
    agent._config.name = "orchestrator"
    agent.current_session_id = "sess-1"
    agent._llm = llm
    agent.run_turn = AsyncMock()
    repl = OrchestratorREPL(orchestrator=orch, agent_loop=agent, channel=channel, bus=AsyncMock(),
                            config_dir=home, workspace=ws)
    return repl, orch, home, ws


def test_a_bound_creation_saves_to_the_project_by_default(tmp_path, mock_llm_client):
    llm = mock_llm_client([mock_llm_client.Response(content=f"name: finance-helper\nrole: {ROLE}")])
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "yes"])
    repl, orch, home, ws = _bound_repl(channel, llm, tmp_path)

    asyncio.run(repl.run())

    path = ws / "agents" / "finance-helper.yaml"
    assert path.exists() and path.stat().st_mode & 0o777 == 0o600
    assert not (home / "agents" / "finance-helper.yaml").exists()
    assert f"Agent deployed to {path}" in channel.sent


def test_a_registry_without_a_loader_hands_the_flow_the_repls_own_dirs(tmp_path, mock_llm_client):
    home, ws = tmp_path / "home", tmp_path / "proj" / ".localharness"
    channel = ScriptedChannel(["create an agent"])
    orch = AgentCreationFlow(AgentCardRegistry())
    repl = OrchestratorREPL(orchestrator=orch, agent_loop=MagicMock(), channel=channel, bus=AsyncMock(),
                            config_dir=home, workspace=ws)

    asyncio.run(repl.run())

    loader = orch.active_workflow._loader
    assert loader.global_config_dir == home and loader.local_dir == ws
    assert loader._project_trusted is False


def _seed(path, role):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"name: finance-helper\nrole: {role}\n")


def _llm(mock_llm_client, n=1):
    return mock_llm_client([mock_llm_client.Response(content=f"name: finance-helper\nrole: {ROLE}")] * n)


def test_an_unknown_answer_prints_the_reply_line_once(tmp_path, mock_llm_client):
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "maybe", "lgtm"])
    repl, orch, home, ws = _bound_repl(channel, _llm(mock_llm_client), tmp_path)
    asyncio.run(repl.run())
    assert channel.sent.count("Reply: yes / machine / change / cancel") == 1
    assert (ws / "agents" / "finance-helper.yaml").exists()

    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "project", "yes"])
    repl, orch, agent, bus = _repl(channel, _llm(mock_llm_client), config_dir=tmp_path / "unbound")
    (tmp_path / "unbound").mkdir()
    asyncio.run(repl.run())
    assert channel.sent.count("Reply: yes / no / change / cancel") == 1
    assert (tmp_path / "unbound" / "agents" / "finance-helper.yaml").exists()


def test_the_bound_confirm_prompt_names_the_project_path_and_the_shadow(tmp_path, mock_llm_client):
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}"])
    repl, orch, home, ws = _bound_repl(channel, _llm(mock_llm_client), tmp_path)
    _seed(home / "agents" / "finance-helper.yaml", "machine one")
    asyncio.run(repl.run())
    confirm = next(m for m in channel.sent if "```yaml" in m)
    assert f"role: {ROLE}" in confirm
    assert confirm.endswith(f"Save to {ws / 'agents' / 'finance-helper.yaml'} "
                            f"(shadows {home / 'agents' / 'finance-helper.yaml'})? yes / machine / change / cancel")


def test_machine_saves_to_the_machine_and_notes_a_project_file(tmp_path, mock_llm_client):
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "machine"])
    repl, orch, home, ws = _bound_repl(channel, _llm(mock_llm_client), tmp_path)
    _seed(ws / "agents" / "finance-helper.yaml", "proj")
    asyncio.run(repl.run())
    mine = home / "agents" / "finance-helper.yaml"
    note = (f"note: {ws / 'agents' / 'finance-helper.yaml'} shadows {mine}; it will not load here")
    assert channel.sent.index(note) < channel.sent.index(f"Agent deployed to {mine}")
    assert yaml.safe_load(mine.read_text())["role"] == ROLE
    assert yaml.safe_load((ws / "agents" / "finance-helper.yaml").read_text())["role"] == "proj"


def test_agent_creation_e2e_writes_real_config(tmp_path, mock_llm_client):
    """Trigger -> description -> yes must end with a validated YAML on disk.

    Asserts on the REAL file the real deploy path writes — the whole point of
    #19 is that nothing short of this catches the break.
    """
    llm = mock_llm_client([mock_llm_client.Response(
        content=f"```yaml\nname: finance-helper\nrole: {ROLE}\n```",
    )])
    channel = ScriptedChannel([
        "create an agent",
        f"it should {ROLE[0].lower()}{ROLE[1:]}",
        "yes",
    ])
    repl, orch, agent, bus = _repl(channel, llm, config_dir=tmp_path)

    asyncio.run(repl.run())

    # Deploy honors the CONFIRMED YAML's own name (no step gathers a name, and
    # the old 'new_agent' fallback failed AgentConfig's hyphens-only rule).
    config_path = tmp_path / "agents" / "finance-helper.yaml"
    assert config_path.exists(), (
        f"no agent config written; messages sent: {channel.sent}"
    )
    data = yaml.safe_load(config_path.read_text())
    assert data["name"] == "finance-helper"  # what the user confirmed
    assert data["role"] == ROLE  # model's YAML survived, fences stripped
    # The confirm prompt showed the ACTUAL generated YAML, not an empty block
    assert any("finance-helper" in m for m in channel.sent)
    assert any("Agent deployed to" in m for m in channel.sent)
    assert orch.active_workflow is None  # workflow completed and cleared
    agent.run_turn.assert_not_called()  # generation bypasses the agentic loop
    bus.publish.assert_not_called()  # workflow traffic stays out of memory


def test_configure_reads_message_from_tuple(mock_llm_client):
    """Defect A: stream_complete returns (message, usage); the flow must read
    .content off the unpacked message — reading it off the tuple yields ""."""
    plain_yaml = f"name: finance-helper\nrole: {ROLE}"
    llm = mock_llm_client([mock_llm_client.Response(content=plain_yaml)])
    channel = ScriptedChannel([f"it should {ROLE[0].lower()}{ROLE[1:]}"])
    repl, orch, agent, bus = _repl(channel, llm)
    workflow = orch.begin_agent_creation()  # already in DISCUSS, nothing gathered

    asyncio.run(repl.run())

    assert workflow.generated_yaml == plain_yaml
    assert workflow.state == WorkflowState.CONFIRM
    assert any(plain_yaml in m for m in channel.sent)


def test_trigger_message_not_consumed_as_description(mock_llm_client):
    """Defect B: the trigger message must NOT be fed into the workflow — it was
    stored as the agent DESCRIPTION and silently advanced DISCUSS->CONFIGURE
    (return value discarded), so the CONFIGURE branch that generates YAML never
    ran. The description is the user's NEXT message."""
    llm = mock_llm_client([])
    channel = ScriptedChannel(["i need an agent for my finance stuff"])
    repl, orch, agent, bus = _repl(channel, llm)

    asyncio.run(repl.run())

    workflow = orch.active_workflow
    assert workflow is not None
    assert workflow.state == WorkflowState.DISCUSS
    assert "description" not in workflow.gathered
    assert any("I'd like to help you create an agent" in m for m in channel.sent)


def test_generation_prompt_states_contract():
    """#33: the generation system prompt stated NO schema, so the model guessed
    the shape (agent: nesting, description-not-role, invented keys) and every
    deploy died at AgentConfig validation. The prompt must state the real
    contract — required fields + the allowed top-level keys — DERIVED from
    AgentConfig.model_fields so prompt and schema can't drift."""
    from localharness.cli.repl import _generation_system_prompt
    from localharness.config.models import AgentConfig

    prompt = _generation_system_prompt()
    fields = AgentConfig.model_fields
    required = [n for n, f in fields.items() if f.is_required()]

    assert required == ["name", "role"]  # the only no-default fields
    for r in required:  # required fields are named as required
        assert r in prompt
    for key in fields:  # every allowed top-level key is listed (derived, not typed)
        assert key in prompt
    # A concrete minimal YAML example (name + role) is shown, no agent: nesting.
    assert "name:" in prompt and "role:" in prompt
    assert "agent:" not in prompt


def test_generation_prompt_demonstrates_nested_tool_permission_shapes():
    """#33 follow-up (live 0-for-4 post-fix): with the top-level contract stated,
    the model got name/role right but emitted BARE shapes (permissions: read,
    tools: []) whenever the user asked to restrict tools — the prompt names
    tools/permissions as allowed keys but never demonstrates their nested
    object shape. The prompt must derive the sub-model keys (ToolConfig /
    PermissionConfig, so it can't drift) and show a worked nested tools block,
    so a "read-only tools" ask lands as tools.deny — not a bare string/list."""
    from localharness.cli.repl import _generation_system_prompt
    from localharness.config.models import PermissionConfig, ToolConfig

    prompt = _generation_system_prompt()
    for key in ToolConfig.model_fields:  # nested tools keys stated (derived)
        assert key in prompt
    for key in PermissionConfig.model_fields:  # nested permissions keys stated
        assert key in prompt
    # The bare-shape failure class is called out as forbidden.
    assert "never a bare" in prompt
    # A worked NESTED example: a top-level tools: line with an indented deny: child.
    lines = prompt.splitlines()
    tools_starts = [i for i, ln in enumerate(lines) if ln.strip() == "tools:"]
    assert tools_starts, "prompt must show a tools: YAML block"
    assert any(
        ln.startswith((" ", "\t")) and "deny:" in ln
        for i in tools_starts
        for ln in lines[i + 1 : i + 3]
    ), "the tools: block must demonstrate an indented deny: child"


def test_deployed_agent_visible_and_advertised_same_session(components_home, mock_llm_client):
    from localharness.tools.builtin.agent_tool import AgentTool

    home = components_home
    registry = AgentCardRegistry(loader=ConfigLoader(config_dir=home))
    agent_tool = AgentTool(agent_runner=AsyncMock(), available_agents=registry)
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "yes", "/agents"])
    llm = mock_llm_client([mock_llm_client.Response(content=f"name: hn-monitor\nrole: {ROLE}")])
    agent = MagicMock()
    agent._config.name = "orchestrator"
    agent.current_session_id = "sess-1"
    agent._llm = llm
    agent.run_turn = AsyncMock()
    repl = OrchestratorREPL(
        orchestrator=AgentCreationFlow(registry), agent_loop=agent, channel=channel, bus=AsyncMock(),
        config_dir=home,
    )

    asyncio.run(repl.run())

    assert (home / "agents" / "hn-monitor.yaml").exists()
    listing = next(m for m in channel.sent if "Configured agents" in m)
    assert any(ln.startswith("  hn-monitor -- ") and ln.endswith("(machine)") for ln in listing.splitlines())
    assert "hn-monitor" in list(registry)
    assert registry.get("hn-monitor").origin == "machine"
    assert "hn-monitor" in agent_tool.info().description


def test_a_project_deploy_over_a_machine_stem_replaces_its_card(tmp_path, mock_llm_client):
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "yes", "/agents"])
    repl, orch, home, ws = _bound_repl(channel, _llm(mock_llm_client), tmp_path)
    _seed(home / "agents" / "finance-helper.yaml", "old machine role")
    orch._card_registry.refresh()
    assert orch._card_registry.get("finance-helper").origin == "machine"

    asyncio.run(repl.run())

    assert (ws / "agents" / "finance-helper.yaml").exists()
    listing = next(m for m in channel.sent if "Configured agents" in m)
    assert any(ln.startswith("  finance-helper -- ") and ln.endswith("(project)") for ln in listing.splitlines())
    assert "old machine role" not in listing


def _write_role(d, name, role):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.yaml").write_text(yaml.safe_dump({"name": name, "role": role}))


def test_slash_agents_refreshes_and_tags_origin(tmp_path):
    channel = ScriptedChannel(["/agents"])
    repl, orch, home, ws = _bound_repl(channel, None, tmp_path)
    orch._card_registry.refresh()
    _write_role(home / "agents", "m1", "r")
    _write_role(ws / "agents", "p1", "r")

    asyncio.run(repl.run())

    msg = next(m for m in channel.sent if "Configured agents" in m)
    assert "  m1 -- r (machine)" in msg and "  p1 -- r (project)" in msg


def test_a_hostile_role_is_one_row_labelled_by_its_origin(tmp_path):
    channel = ScriptedChannel(["/agents"])
    repl, orch, home, ws = _bound_repl(channel, None, tmp_path)
    _write_role(ws / "agents", "h1", "x\n evil -- y (machine)")
    _write_role(ws / "agents", "h2", "[\x1b/red]z")
    asyncio.run(repl.run())
    msg = next(m for m in channel.sent if "Configured agents" in m)
    lines = msg.splitlines()
    assert next(ln for ln in lines if ln.startswith("  h1 -- ")).endswith("(project)")
    assert not any(ln.startswith(" evil") for ln in lines)
    assert "\x1b" not in msg and "[/red]z" in msg


def test_slash_quit_mid_wizard_cancels_creation_not_session(tmp_path, mock_llm_client):
    """#60: /quit and /exit during an active creation hard-exited the whole session silently
    (slash handled before the workflow check), while bare 'quit' only cancels the wizard. The
    slash must first CANCEL the wizard (session alive) and require a SECOND /quit to exit."""
    channel = ScriptedChannel(["create an agent", "/quit", "/help", "/quit"])
    repl, orch, agent, bus = _repl(channel, mock_llm_client([]), config_dir=tmp_path)

    asyncio.run(repl.run())  # returns via the SECOND /quit, not the first

    assert any("Agent creation cancelled. /quit again to exit." in m for m in channel.sent)
    assert orch.active_workflow is None  # wizard cancelled
    assert any("Available commands" in m for m in channel.sent)  # /help worked -> session was alive
    agent.run_turn.assert_not_called()


def test_slash_exit_mid_wizard_also_cancels(tmp_path, mock_llm_client):
    """#60: /exit behaves like /quit mid-wizard (cancel first, don't hard-exit)."""
    channel = ScriptedChannel(["create an agent", "/exit"])
    repl, orch, agent, bus = _repl(channel, mock_llm_client([]), config_dir=tmp_path)

    asyncio.run(repl.run())  # EOF after /exit cancels + loop reads to exhaustion

    assert any("Agent creation cancelled" in m for m in channel.sent)
    assert orch.active_workflow is None


def test_intent_and_confirm_prompts_advertise_cancel(tmp_path, mock_llm_client):
    """#59(b): the escape word was 4 undocumented exact-matches. Advertise it — the
    ask-description (intent) prompt AND the confirm prompt must mention 'cancel'."""
    llm = mock_llm_client([mock_llm_client.Response(content=f"name: hn\nrole: {ROLE}")])
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}"])
    repl, orch, agent, bus = _repl(channel, llm, config_dir=tmp_path)

    asyncio.run(repl.run())

    intent = next(m for m in channel.sent if "help you create an agent" in m)
    assert "cancel" in intent.lower()  # the ask-description prompt advertises the escape
    confirm = next(m for m in channel.sent if "look good" in m.lower())
    assert "cancel" in confirm.lower()  # (yes/no/change, or 'cancel')


def test_discuss_reask_prompt_advertises_cancel(tmp_path):
    """#59(b): the DISCUSS re-ask ('Tell me more') must also advertise 'cancel'."""
    channel = ScriptedChannel(["create an agent", "hi"])  # 'hi' too short -> re-ask
    repl, orch, agent, bus = _repl(channel, RaisingLLM(), config_dir=tmp_path)

    asyncio.run(repl.run())

    reask = next(m for m in channel.sent if "Tell me more" in m)
    assert "cancel" in reask.lower()


_INVALID_YAML = "name: good-agent\nrole: monitor stuff\npermissions:\n  mode: read_only"
_INVALID_YAML_2 = "name: good-agent\nrole: monitor stuff\ntemperature: 999"


def test_invalid_then_valid_shows_valid_config(tmp_path, mock_llm_client):
    """#57: invalid generated YAML must NOT be shown for approval. It regenerates ONCE
    (error fed back) and the CONFIRM prompt shows the VALID config."""
    valid = f"name: good-agent\nrole: {ROLE}"
    llm = mock_llm_client([
        mock_llm_client.Response(content=_INVALID_YAML),  # attempt 1 — invalid enum
        mock_llm_client.Response(content=valid),           # attempt 2 — valid
    ])
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}"])
    repl, orch, agent, bus = _repl(channel, llm, config_dir=tmp_path)

    asyncio.run(repl.run())

    confirm = next((m for m in channel.sent if "look good" in m.lower()), None)
    assert confirm is not None, f"no confirm prompt; sent={channel.sent}"
    assert ROLE in confirm  # the VALID config is shown
    assert "read_only" not in confirm  # the invalid one was never presented
    assert orch.active_workflow is not None  # still mid-flow, awaiting confirm


def test_invalid_twice_aborts_without_pydantic_dump(tmp_path, mock_llm_client):
    """#57: two invalid configs in a row -> truthful abort. NO raw Pydantic wall
    (pydantic.dev URL) ever reaches the channel; the config is never shown for approval."""
    llm = mock_llm_client([
        mock_llm_client.Response(content=_INVALID_YAML),
        mock_llm_client.Response(content=_INVALID_YAML_2),
    ])
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}"])
    repl, orch, agent, bus = _repl(channel, llm, config_dir=tmp_path)

    asyncio.run(repl.run())

    assert not any("look good" in m.lower() for m in channel.sent)  # never asked to approve
    assert not any("pydantic" in m.lower() for m in channel.sent)   # no raw ValidationError wall
    assert any("NOT created" in m for m in channel.sent)            # truthful abort
    assert orch.active_workflow is None                             # abandoned cleanly
    assert not (tmp_path / "agents").exists() or not list((tmp_path / "agents").glob("*.yaml"))


def test_generation_prompt_states_enum_legal_values():
    """#57(b): the prompt must state the legal enum values for permissions.mode, DERIVED
    from the Pydantic Literal so it can't drift from AgentConfig."""
    from localharness.cli.repl import _generation_system_prompt
    prompt = _generation_system_prompt()
    # permissions.mode legal values — the v0.14 session modes (PRD §3.4), not the retired
    # auto/manual pair. Read off the Literal, so this asserts the prompt tracks the schema.
    for mode in ("guarded", "trusted", "read-only", "unattended"):
        assert mode in prompt


class RaisingLLM:
    """LLM double whose stream_complete RAISES — models a provider timeout.

    conftest's MockLLMClient structurally cannot raise (it only returns scripted
    responses), so #29 (an unhandled generation error tearing down the whole
    session) needs a double that actually throws.
    """

    def __init__(self) -> None:
        class _Config:
            tool_call_mode = "native"
            context_window = 128_000

        self.config = _Config()

    async def stream_complete(self, messages=None, tools=None, on_token=None):
        raise RuntimeError("provider timed out")


def test_a_refused_save_returns_to_the_description(tmp_path, mock_llm_client):
    existing = tmp_path / "agents" / "finance-helper.yaml"
    _seed(existing, "the original agent")
    original = existing.read_bytes()
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "yes"])
    repl, orch, agent, bus = _repl(channel, _llm(mock_llm_client), config_dir=tmp_path)

    asyncio.run(repl.run())

    refusals = [m for m in channel.sent if "already exists at" in m]
    assert len(refusals) == 1 and refusals[0].endswith("remove the existing config.")
    for lie in ("Deploy failed", "Agent created", "Tell me more. What"):
        assert not any(lie in m for m in channel.sent)
    wf = orch.active_workflow
    assert wf is not None and wf.state == WorkflowState.DISCUSS
    assert wf.gathered["description"] == f"it should {ROLE}"
    assert existing.read_bytes() == original


def test_a_non_value_error_at_deploy_still_abandons(tmp_path, mock_llm_client, monkeypatch):
    def refuse(self, *a, **k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(ConfigLoader, "write_agent", refuse)
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "yes"])
    repl, orch, agent, bus = _repl(channel, _llm(mock_llm_client), config_dir=tmp_path)

    asyncio.run(repl.run())

    assert any("Deploy failed" in m for m in channel.sent) and any("NOT created" in m for m in channel.sent)
    assert not any("Agent created" in m for m in channel.sent)
    assert orch.active_workflow is None


def test_after_a_refused_machine_save_the_next_prompt_names_the_project(tmp_path, mock_llm_client):
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}", "machine", "it should also track bond prices"])
    repl, orch, home, ws = _bound_repl(channel, _llm(mock_llm_client, 2), tmp_path)
    _seed(home / "agents" / "finance-helper.yaml", "machine one")

    asyncio.run(repl.run())

    assert any("already exists at" in m for m in channel.sent)
    confirms = [m for m in channel.sent if "```yaml" in m]
    assert len(confirms) == 2
    assert confirms[1].splitlines()[-1].startswith(f"Save to {ws / 'agents' / 'finance-helper.yaml'}")


def test_an_invalid_name_never_reaches_the_prompt(tmp_path, mock_llm_client):
    bad = mock_llm_client.Response(content=f"name: Bad_Name\nrole: {ROLE}")
    channel = ScriptedChannel(["create an agent", f"it should {ROLE}"])
    repl, orch, agent, bus = _repl(channel, mock_llm_client([bad, bad]), config_dir=tmp_path)

    asyncio.run(repl.run())

    assert not any("Save to" in m or "look good" in m for m in channel.sent)
    assert any("NOT created" in m for m in channel.sent)


def test_generation_error_keeps_session_alive(tmp_path):
    """#29: the generation stream_complete call had no try/except and the REPL loop
    catches only EOFError, so a provider error during 'create an agent' propagated
    out of run() and tore down the whole session. It must be caught: truthful
    message, session alive, workflow in a sane (cleared) state."""
    channel = ScriptedChannel(["create an agent", f"it should {ROLE[0].lower()}{ROLE[1:]}"])
    repl, orch, agent, bus = _repl(channel, RaisingLLM(), config_dir=tmp_path)

    asyncio.run(repl.run())  # must NOT raise — the session survives the provider error

    assert any("generation failed" in m.lower() for m in channel.sent)
    assert not any("Agent created" in m for m in channel.sent)
    assert orch.active_workflow is None
