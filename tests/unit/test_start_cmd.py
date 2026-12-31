"""Tests for localharness start command smart routing and OrchestratorREPL."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from typer.testing import CliRunner

from localharness.agent.context import WindowProbe
from localharness.cli.app import app
from localharness.cli.start_cmd import _reconcile_sole_served_model
from localharness.orchestrator.task_flow import Carry

runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_agent(agents_dir: Path, name: str, role: str = "Test role") -> None:
    agents_dir.mkdir(parents=True, exist_ok=True)
    path = agents_dir / f"{name}.yaml"
    path.write_text(yaml.dump({"name": name, "role": role, "model": "inherit"}))


def _make_mock_orchestrator():
    mock = MagicMock()
    mock._card_registry = MagicMock()
    mock._card_registry.all_cards = MagicMock(return_value=[])
    mock.active_workflow = None
    mock.begin_agent_creation = MagicMock()
    return mock


def _make_mock_agent_loop():
    """Agentic-loop double for the OrchestratorREPL routing tests.

    ``_llm = None`` is the point of the helper. ``run()`` always fires the best-effort /model
    prefetch, which reads ``_llm.config.base_url`` and hands it to ``model_ops.list_live_models``
    in a worker thread. On a bare AsyncMock that attribute is itself an AsyncMock, so the
    ``base_url.rstrip('/')`` inside the probe returns a coroutine nobody awaits (a 'never
    awaited' RuntimeWarning) and the probe then goes out over httpx to a URL built from a
    mock's repr. None is the no-LLM shape ``_prefetch_model_cache`` already short-circuits on,
    which is honest for tests about input routing rather than the model picker.
    """
    loop = AsyncMock()
    loop._llm = None
    return loop


# ---------------------------------------------------------------------------
# app.py registration
# ---------------------------------------------------------------------------

def test_app_registers_start_command():
    names = [c.name for c in app.registered_commands]
    assert "start" in names


def test_app_registers_agent_subcommand():
    group_names = [g.name for g in app.registered_groups]
    assert "agent" in group_names


# ---------------------------------------------------------------------------
# #20: interactive REPL routes memory-subsystem logs to a file, not the terminal
# ---------------------------------------------------------------------------

def test_context_logs_routed_to_a_file_and_still_propagate(tmp_path):
    """The context manager's floor and compaction records go to `<agent_dir>/context.log`; propagation stays so a caller's own handler still sees them."""
    import logging
    from io import StringIO

    from localharness.cli.start_cmd import _route_context_logs

    ctx = logging.getLogger("localharness.agent.context")  # conftest restores the shared logger afterwards
    before, propagate = len(ctx.handlers), ctx.propagate
    sink = StringIO()
    root_h = logging.StreamHandler(sink)
    root_h.setLevel(logging.DEBUG)
    logging.getLogger().addHandler(root_h)
    try:
        handler = _route_context_logs(tmp_path)
        log_path = Path(handler.baseFilename)
        assert _route_context_logs(tmp_path) is handler and len(ctx.handlers) == before + 1
        ctx.info("emergency floor reached")
        for h in ctx.handlers:
            h.flush()
        assert log_path == tmp_path / "context.log" and "emergency floor reached" in log_path.read_text(encoding="utf-8")
        assert ctx.propagate is propagate and "emergency floor reached" in sink.getvalue()
    finally:
        logging.getLogger().removeHandler(root_h)


def test_routing_for_another_folder_closes_the_first_folders_handler(tmp_path):
    import logging

    from localharness.cli.start_cmd import _route_context_logs, _route_memory_logs_to_file

    for route, name, file in ((_route_context_logs, "localharness.agent.context", "context.log"),
                              (_route_memory_logs_to_file, "localharness.memory", "memory.log")):
        lg = logging.getLogger(name)  # conftest restores the shared loggers afterwards
        mine = lambda: [h for h in lg.handlers if isinstance(h, logging.FileHandler)]  # noqa: E731
        for folder in ("a", "b"):
            (tmp_path / folder).mkdir(exist_ok=True)
        first = route(tmp_path / "a")
        assert route(tmp_path / "a") is first and mine() == [first]
        second = route(tmp_path / "b")
        assert mine() == [second] and second.baseFilename == str(tmp_path / "b" / file)
        assert first.stream is None, "the first folder's file is closed"


@pytest.mark.parametrize("route, file, name", [
    ("_route_memory_logs_to_file", "memory.log", "localharness.memory"),
    ("_route_context_logs", "context.log", "localharness.agent.context"),
], ids=["memory.log", "context.log"])
def test_a_link_planted_at_a_log_name_is_not_written_through_and_the_warning_names_it(tmp_path, caplog, route, file, name):
    import logging

    from localharness.cli import start_cmd
    from localharness.core.private_files import link_refusal

    victim = tmp_path / "victim"
    victim.write_text("keep\n")
    (tmp_path / file).symlink_to(victim)
    with caplog.at_level(logging.WARNING):
        handler = getattr(start_cmd, route)(tmp_path)  # conftest restores the shared logger afterwards
        logging.getLogger(name).warning("a record")
        handler.flush()
    assert victim.read_text() == "keep\n"
    assert link_refusal(tmp_path / file, ", so nothing is logged there") in caplog.text


def test_memory_logs_routed_to_file_not_repl_console(tmp_path):
    """The real emitter behind #20: consolidation/mining use stdlib logging, and the
    interactive start path configures no handler, so their log.warning/exception records
    reach the REPL via logging.lastResort (stderr) over the input prompt.
    _route_memory_logs_to_file sends the memory logger to a file AND stops propagation, so
    records never reach a terminal-bound root handler — while the detail is kept in the file."""
    import logging
    from io import StringIO

    from localharness.cli.start_cmd import _route_memory_logs_to_file

    mem = logging.getLogger("localharness.memory")
    root = logging.getLogger()
    saved = (mem.handlers[:], mem.level, mem.propagate)
    sink = StringIO()  # stand-in for the REPL's terminal-bound root handler (the leak target)
    root_h = logging.StreamHandler(sink)
    root_h.setLevel(logging.DEBUG)
    root.addHandler(root_h)
    try:
        handler = _route_memory_logs_to_file(tmp_path)
        log_path = Path(handler.baseFilename)
        assert _route_memory_logs_to_file(tmp_path) is handler
        # exact lines the mining + consolidation paths actually emit today
        logging.getLogger("localharness.memory.mining").warning(
            "mining B4(ii): retracted resurrected stale value"
        )
        logging.getLogger("localharness.memory.consolidation").info(
            "consolidation: folded=3 promoted=1 decayed=0 demoted=0 churn=0.10"
        )
        for h in mem.handlers:
            h.flush()
        terminal_out = sink.getvalue()
        assert "retracted resurrected stale value" not in terminal_out  # not on the terminal
        assert "folded=3" not in terminal_out
        assert mem.propagate is False                                   # bubble stopped
        file_text = Path(log_path).read_text(encoding="utf-8")
        assert "retracted resurrected stale value" in file_text        # detail kept in the file
        assert "folded=3" in file_text
    finally:
        root.removeHandler(root_h)
        mem.handlers[:] = saved[0]
        mem.setLevel(saved[1])
        mem.propagate = saved[2]


# ---------------------------------------------------------------------------
# single-source window derivation: served -> effective -> override
# ---------------------------------------------------------------------------

def test_effective_max_context_is_the_served_window():
    """#145: max_context_tokens MEANS the full served window (the reply reserve is taken inside
    it, at runtime), so a config equal to the served window is exactly right — the old
    served-minus-reserve bound rejected the value `init` itself writes."""
    from localharness.cli.start_cmd import _effective_max_context
    assert _effective_max_context(131_072, 131_072) == 131_072


def test_effective_max_context_honors_fitting_override():
    """An explicit cap that fits inside the served window wins (override)."""
    from localharness.cli.start_cmd import _effective_max_context
    assert _effective_max_context(131_072, 32_000) == 32_000


def test_effective_max_context_clamps_oversized_config():
    """A config larger than the served window is clamped down to it."""
    from localharness.cli.start_cmd import _effective_max_context
    assert _effective_max_context(64_000, 200_000) == 64_000


def test_effective_max_context_no_served_uses_config():
    """Server didn't report a window -> config value is the only signal."""
    from localharness.cli.start_cmd import _effective_max_context
    assert _effective_max_context(None, 61_440) == 61_440


def test_effective_max_context_never_exceeds_the_served_window():
    """The invariant that survives #145: whatever the config asks for, the bound never exceeds
    what the server actually serves — an over-window budget is the mid-session 400 this exists
    to prevent. (Room for the reply is held back inside that window by response_reserve.)"""
    from localharness.cli.start_cmd import _effective_max_context
    assert _effective_max_context(4_096, 8_192) != 8_192
    for served in (4_096, 8_192, 10_000, 12_288, 64_000, 131_072):
        assert _effective_max_context(served, 200_000) <= served


# ---------------------------------------------------------------------------
# _reconcile_sole_served_model — `start` adopts the only model an endpoint serves
# ---------------------------------------------------------------------------

def test_reconcile_adopts_the_sole_served_model_when_config_is_stale():
    """A single-model runtime serves ONE checkpoint, so a stale name has one sensible meaning."""
    model, notice = _reconcile_sole_served_model(
        "gemma4-31b", ["qwen3.8-27b"], True, "http://x/v1"
    )
    assert model == "qwen3.8-27b"
    assert notice is not None
    # The swap must be announced: a bench run recording the wrong model is a corrupted result.
    assert "gemma4-31b" in notice and "qwen3.8-27b" in notice


def test_reconcile_is_a_noop_when_the_configured_model_is_the_served_one():
    model, notice = _reconcile_sole_served_model(
        "qwen3.8-27b", ["qwen3.8-27b"], True, "http://x/v1"
    )
    assert model == "qwen3.8-27b"
    assert notice is None


def test_reconcile_never_guesses_when_several_models_are_served():
    """2+ served (Ollama/LM Studio) is a REAL choice — fall through to the unserved error."""
    model, notice = _reconcile_sole_served_model(
        "gemma4-31b", ["qwen3.8-27b", "deepseek-v4-flash"], True, "http://x/v1"
    )
    assert model == "gemma4-31b"
    assert notice is None


def test_reconcile_does_not_adopt_when_the_endpoint_is_unreachable():
    """A dead endpoint must surface as 'unreachable', not be masked by a bogus adoption."""
    model, notice = _reconcile_sole_served_model("gemma4-31b", [], False, "http://x/v1")
    assert model == "gemma4-31b"
    assert notice is None


def test_reconcile_does_not_adopt_when_endpoint_reachable_but_serving_nothing():
    model, notice = _reconcile_sole_served_model("gemma4-31b", [], True, "http://x/v1")
    assert model == "gemma4-31b"
    assert notice is None


def test_min_configurable_context_tokens_matches_the_schema():
    """The guard's honest-message threshold must BE ContextConfig's floor: printing a remedy the
    config schema rejects ("set max_context_tokens ≤ 0") is what made the old message unusable."""
    from localharness.cli.start_cmd import MIN_CONFIGURABLE_CONTEXT_TOKENS
    from localharness.config.models import ContextConfig

    ContextConfig(max_context_tokens=MIN_CONFIGURABLE_CONTEXT_TOKENS)  # accepted
    with pytest.raises(Exception):
        ContextConfig(max_context_tokens=MIN_CONFIGURABLE_CONTEXT_TOKENS - 1)


# ---------------------------------------------------------------------------
# start — no agents → init flow + default agent creation
# ---------------------------------------------------------------------------

def test_start_no_agents_runs_async(tmp_path, monkeypatch):
    """start with no agents should invoke _start_async and not crash at import."""
    from localharness.cli.start_cmd import start_app
    assert callable(start_app)


# ---------------------------------------------------------------------------
# OrchestratorREPL — slash commands
# ---------------------------------------------------------------------------

def test_repl_slash_help():
    """REPL /help shows help text without calling agentic loop."""
    from localharness.cli.repl import OrchestratorREPL
    from localharness.cli.slash_commands import help_text

    responses = ["/help"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    # Likewise `/help` asks the channel for `keys_help_state`; only the terminal has one (None: no box).
    mock_channel.keys_help_state = None
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    # send_message should have been called with the table's /help render
    mock_channel.send_message.assert_any_call(help_text(), metadata={"style": "system.info"})
    # Agentic loop should NOT have been called
    mock_loop.run_turn.assert_not_called()


def test_repl_slash_quit_raises_eof():
    """/quit exits the REPL cleanly."""
    from localharness.cli.repl import OrchestratorREPL

    mock_channel = AsyncMock()
    mock_channel.read_input = AsyncMock(return_value="/quit")
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    mock_channel.start.assert_called_once()
    mock_channel.stop.assert_called_once()
    mock_loop.run_turn.assert_not_called()


def test_repl_slash_exit_raises_eof():
    """/exit exits the REPL cleanly."""
    from localharness.cli.repl import OrchestratorREPL

    mock_channel = AsyncMock()
    mock_channel.read_input = AsyncMock(return_value="/exit")
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    mock_channel.start.assert_called_once()
    mock_channel.stop.assert_called_once()


def test_repl_slash_agents_empty():
    """/agents with no cards shows 'No agents configured' message."""
    from localharness.cli.repl import OrchestratorREPL

    responses = ["/agents"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    calls = mock_channel.send_message.call_args_list
    assert any("No agents configured" in str(c) for c in calls)


def test_repl_slash_agents_with_cards():
    """/agents with registered cards shows formatted list."""
    from localharness.cli.repl import OrchestratorREPL

    mock_card = MagicMock()
    mock_card.name = "finance-agent"
    mock_card.description = "Handles financial tasks"

    responses = ["/agents"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()
    mock_orch._card_registry.all_cards.return_value = [mock_card]

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    calls = mock_channel.send_message.call_args_list
    assert any("finance-agent" in str(c) for c in calls)


def test_repl_unknown_slash_rejected_deterministically():
    """#48: an unknown single-token slash command is rejected CLIENT-SIDE (no LLM turn),
    not passed through to the agentic loop. (This test previously asserted the pass-through,
    which was the bug #48 fixes — a /frobnicate burned a full non-deterministic turn.)"""
    from localharness.cli.repl import OrchestratorREPL

    responses = ["/unknown"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_agent_config = MagicMock()
    mock_agent_config.name = "test-agent"

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_loop._config = mock_agent_config
    mock_loop.current_session_id = None
    mock_loop.run_turn = AsyncMock(return_value="Done.")
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    # No generation turn — a deterministic client-side rejection instead.
    mock_loop.run_turn.assert_not_called()
    mock_channel.send_message.assert_any_call(
        "Unknown command: /unknown — /help lists commands.",
        metadata={"style": "system.error"},
    )


# ---------------------------------------------------------------------------
# OrchestratorREPL — normal routing
# ---------------------------------------------------------------------------

def test_repl_normal_input_routes_to_agent():
    """Normal text routes to agent_loop.run_turn."""
    from localharness.cli.repl import OrchestratorREPL

    responses = ["do something"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_agent_config = MagicMock()
    mock_agent_config.name = "test-agent"

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_loop._config = mock_agent_config
    mock_loop.current_session_id = None
    mock_loop.run_turn = AsyncMock(return_value="Done.")
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    mock_loop.run_turn.assert_called_once_with(task="do something", on_token=None, subtype="typed")
    # REPL should NOT call send_message with the summary — TaskComplete event does it
    summary_calls = [
        c for c in mock_channel.send_message.call_args_list
        if len(c[0]) > 0 and c[0][0] == "Done."
    ]
    assert len(summary_calls) == 0


def test_repl_does_not_double_fire_output():
    """ORCH-01: After run_turn, REPL does NOT call send_message (TaskComplete event does it)."""
    from localharness.cli.repl import OrchestratorREPL

    responses = ["hello"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_agent_config = MagicMock()
    mock_agent_config.name = "test-agent"

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_loop._config = mock_agent_config
    mock_loop.current_session_id = None
    mock_loop.run_turn = AsyncMock(return_value="Done.")
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    # REPL must NOT call send_message with the run_turn summary
    summary_calls = [
        c for c in mock_channel.send_message.call_args_list
        if len(c[0]) > 0 and c[0][0] == "Done."
    ]
    assert len(summary_calls) == 0, "REPL should not send summary — TaskComplete event handles output"


def test_repl_skips_empty_input():
    """REPL skips empty input without dispatching to agent."""
    from localharness.cli.repl import OrchestratorREPL

    responses = [""]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    mock_loop.run_turn.assert_not_called()


def test_repl_exits_on_eof():
    """REPL loop should exit cleanly on EOFError (Ctrl-D)."""
    from localharness.cli.repl import OrchestratorREPL

    mock_channel = AsyncMock()
    mock_channel.read_input = AsyncMock(side_effect=EOFError)
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    mock_channel.stop.assert_called_once()


# ---------------------------------------------------------------------------
# OrchestratorREPL — agent creation workflow
# ---------------------------------------------------------------------------

def test_repl_creation_intent_starts_workflow():
    """User types 'create an agent for finance' -> begins agent creation workflow."""
    from localharness.cli.repl import OrchestratorREPL

    responses = ["create an agent for handling finance tasks"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    mock_workflow = MagicMock()
    mock_orch.begin_agent_creation.return_value = mock_workflow

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    # begin_agent_creation should have been called
    mock_orch.begin_agent_creation.assert_called_once()
    # #19: the trigger message must NOT be fed into the workflow — it was
    # consumed as the agent DESCRIPTION and silently advanced DISCUSS->CONFIGURE
    # (return value discarded), so YAML generation never ran. The description
    # is the user's NEXT message.
    mock_workflow.transition.assert_not_called()
    # Channel should show the creation start message
    calls = mock_channel.send_message.call_args_list
    assert any("I'd like to help you create an agent" in str(c) for c in calls)
    # Agentic loop should NOT have been called
    mock_loop.run_turn.assert_not_called()


def test_repl_active_workflow_routes_to_creation_handler():
    """When active_workflow is not None, input goes to _handle_creation_workflow."""
    from localharness.cli.repl import OrchestratorREPL
    from localharness.orchestrator.workflow import WorkflowState

    responses = ["it should handle stock analysis"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    # Set up active workflow
    mock_workflow = MagicMock()
    mock_workflow.transition = MagicMock(return_value=WorkflowState.DISCUSS)
    mock_orch.active_workflow = mock_workflow

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    # workflow.transition should have been called with the input
    mock_workflow.transition.assert_called_once_with("it should handle stock analysis")
    # Agentic loop should NOT have been called
    mock_loop.run_turn.assert_not_called()
    # Channel should show "Tell me more" message (DISCUSS state)
    calls = mock_channel.send_message.call_args_list
    assert any("Tell me more" in str(c) for c in calls)


def test_repl_agent_creation_uses_streaming_path():
    """#18 RED: REPL agent-creation YAML generation must go through the client's STREAMING
    path (it was a plain whole-response .complete). Drives the CONFIGURE branch directly."""
    from types import SimpleNamespace

    from localharness.cli.repl import OrchestratorREPL
    from localharness.orchestrator.workflow import WorkflowState

    calls = {"stream": 0, "complete": 0}

    # #57: the pre-confirm gate validates the generated YAML, so the stub must be a VALID
    # AgentConfig (name + role) — else it would trigger the one regeneration retry and this
    # test's stream-count would be 2. Keeps the test's intent: generation uses stream, not complete.
    class _LLMSpy:
        async def stream_complete(self, messages, tools=None, on_token=None):
            calls["stream"] += 1
            return SimpleNamespace(content="name: reader\nrole: reads files for the user"), None

        async def complete(self, messages, tools=None, stream=False):
            calls["complete"] += 1
            return SimpleNamespace(content="name: reader\nrole: reads files for the user"), None

    class _Workflow:
        gathered = {"description": "an agent that reads files", "name": "reader"}

        def transition(self, _x):
            return WorkflowState.CONFIGURE  # enter the LLM-generation branch

        def set_generated_yaml(self, _y):
            pass

        def confirm_prompt(self):
            return "Does this look good?"

    class _Channel:
        def __init__(self):
            self.messages = []

        async def send_message(self, text, metadata=None):
            self.messages.append(text)

    repl = OrchestratorREPL(
        orchestrator=SimpleNamespace(active_workflow=_Workflow()),
        agent_loop=SimpleNamespace(_llm=_LLMSpy()),
        channel=_Channel(),
        bus=SimpleNamespace(),
    )
    asyncio.run(repl._handle_creation_workflow("make me an agent that reads files"))
    assert calls["stream"] == 1
    assert calls["complete"] == 0


def test_repl_creation_cancel_clears_workflow():
    """User types 'cancel' during workflow -> clears active workflow."""
    from localharness.cli.repl import OrchestratorREPL
    from localharness.orchestrator.workflow import WorkflowState

    responses = ["cancel"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    # Set up active workflow that will transition to CANCELLED
    mock_workflow = MagicMock()
    mock_workflow.transition = MagicMock(return_value=WorkflowState.CANCELLED)
    mock_orch.active_workflow = mock_workflow

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    # _active_workflow should be set to None
    assert mock_orch._active_workflow is None
    # Channel should show cancellation message
    calls = mock_channel.send_message.call_args_list
    assert any("cancelled" in str(c).lower() for c in calls)


# ---------------------------------------------------------------------------
# start_app smart routing (via the folded ConfigLoader.discover_agents)
#
# Plan 38-05 deleted start_cmd's private `_discover_agents_for_start` / `_agent_yaml_paths`:
# start, `agent list` and the loader now read ONE implementation. These three tests keep their
# original assertions and only change entry point — a roster that differs would mean the fold
# is wrong, so nothing here is weakened to make it pass.
# ---------------------------------------------------------------------------

def test_start_discovers_agents_from_config_dir(tmp_path, monkeypatch):
    """The start roster returns agents from the config_dir."""
    from localharness.config.loader import ConfigLoader

    # The local layer is CWD-relative, so chdir off the repo before asserting on a roster.
    monkeypatch.chdir(tmp_path)
    _write_agent(tmp_path / "agents", "alpha")
    _write_agent(tmp_path / "agents", "beta")

    agents = ConfigLoader(config_dir=tmp_path).discover_agents()
    names = [a["name"] for a in agents]
    assert "alpha" in names
    assert "beta" in names


def test_start_single_agent_no_picker(tmp_path, monkeypatch):
    """With one agent configured, the start roster returns it (len == 1 → no picker)."""
    from localharness.config.loader import ConfigLoader

    monkeypatch.chdir(tmp_path)
    _write_agent(tmp_path / "agents", "solo")

    agents = ConfigLoader(config_dir=tmp_path).discover_agents()
    assert len(agents) == 1
    assert agents[0]["name"] == "solo"


async def test_discovery_surfaces_unparseable_agent_file(tmp_path, monkeypatch):
    """A YAML that will not parse is skipped but NAMED. Swallowing it (`except Exception: pass`)
    made a typo'd root agent look exactly like a fresh install to the caller.

    The fold moved the warning onto `ConfigLoader`'s logger plus an `on_error` printer hook.
    Asserting against the loader here would prove nothing about what a USER sees, so this drives
    the real `_start_async`: it is the proof that start still passes its printer. `good` being
    selected and started (no mint, no refusal) is the surviving "roster == [good]" assertion.
    """
    from localharness.cli.start_cmd import _start_async
    _stub_start_boundaries(tmp_path, monkeypatch)
    errs = _capture_err_console(monkeypatch)

    _write_agent(tmp_path / "agents", "good")
    (tmp_path / "agents" / "orchestrator.yaml").write_text(
        "name: orchestrator\nrole: My tuned assistant\ntools:\n   builtin:\n  - bash\n"
    )

    await _start_async(None, False, False, str(tmp_path))

    assert any("skipping unreadable agent file" in e for e in errs), errs
    assert any("orchestrator.yaml" in e for e in errs), errs
    # the good agent was the one selected and started: its memory dir exists, the broken root's does not
    assert (tmp_path / "agents" / "good").is_dir()


async def test_start_refuses_to_mint_over_unparseable_root_agent(tmp_path, monkeypatch):
    """DATA LOSS: discovery skips unparseable files, so a one-space indent typo in
    agents/orchestrator.yaml reached the `not agents` mint branch and was overwritten by the
    3-line default — role/tools/mcp_servers/permissions gone, no backup. start must refuse."""
    import typer
    from localharness.cli.start_cmd import _start_async
    _stub_start_boundaries(tmp_path, monkeypatch)
    errs = _capture_err_console(monkeypatch)

    root = tmp_path / "agents" / "orchestrator.yaml"
    root.parent.mkdir(parents=True, exist_ok=True)
    original = "name: orchestrator\nrole: My carefully tuned assistant\ntools:\n   builtin:\n  - bash\n"
    root.write_text(original)

    with pytest.raises(typer.Exit) as ei:
        await _start_async(None, False, False, str(tmp_path))
    assert ei.value.exit_code != 0
    assert root.read_text() == original, "the user's agent yaml must be left byte-identical"
    assert any("orchestrator.yaml" in e for e in errs), "the failing file must be named"


# ---------------------------------------------------------------------------
# Plan 38-05 Task 2: the session's config dir reaches plugins and subagents
#
# Both are asserted through a REAL `_start_async` drive, not against the constructors in
# isolation: the claim ("--config-dir /foo loads /foo/plugins") is only true if start actually
# passes it, and a test on an unreferenced seam would prove nothing about that.
# ---------------------------------------------------------------------------

async def test_start_roots_plugins_at_the_session_config_dir(tmp_path, monkeypatch):
    """ROADMAP Phase 38 criterion 3: `start --config-dir <D>` loads <D>/plugins.

    Before this, a --config-dir session silently loaded the REAL user's ~/.localharness/plugins —
    plan 38-03 fixed the loader's default (env-based selection); this covers the flag. Since 44-14
    folder plugins are found by `discovery.discover(<global config dir>)` (it reads
    `<dir>/plugins`), called by the session's plugin resolution and its config loader alike: every
    call this session makes must name <D>. The module attribute is what both callers read.
    """
    from localharness.cli.start_cmd import _start_async
    _stub_start_boundaries(tmp_path, monkeypatch)
    _write_agent(tmp_path / "agents", "solo")

    recorded: list[Path] = []

    def _recording_discover(global_config_dir):
        recorded.append(Path(global_config_dir))
        return []

    monkeypatch.setattr("localharness.plugins.discovery.discover", _recording_discover)

    await _start_async(None, False, False, str(tmp_path))

    assert recorded, "discovery was never called — the patch did not bite"
    assert set(recorded) == {tmp_path}, f"plugins were discovered from {sorted(set(recorded))}"


async def test_start_roots_subagents_at_the_session_config_dir(tmp_path, monkeypatch):
    """ROADMAP Phase 38 criterion 2 at the wiring seam: start hands the runner ITS config dir.

    Plan 38-02 threaded `config_dir` through every dispatch site but left it defaulting to None,
    so until this wiring landed the whole pathway was unreferenced. The end-to-end consequence
    (the child's compact.md/KILL land under that dir) is asserted in
    tests/unit/test_subagent_config_dir.py::test_criterion_2_*.
    """
    import localharness.agent.subagent as _sub
    from localharness.cli.start_cmd import _start_async
    _stub_start_boundaries(tmp_path, monkeypatch)
    _write_agent(tmp_path / "agents", "solo")

    recorded: list[dict] = []
    real_factory = _sub.make_explore_agent_runner

    def _recording_factory(**kwargs):
        recorded.append(kwargs)
        return real_factory(**kwargs)

    # function-local import at the call site → patch the module attribute
    monkeypatch.setattr("localharness.agent.subagent.make_explore_agent_runner", _recording_factory)

    await _start_async(None, False, False, str(tmp_path))

    assert recorded, "make_explore_agent_runner was never called — the patch did not bite"
    assert recorded[0]["config_dir"] == tmp_path


def test_resolve_timeout_precedence():
    """Per-agent timeout override wins when set; None falls back to the provider default.

    Regression: AgentConfig.timeout_seconds was dead config — the start path always
    used provider.timeout_seconds, so slow-decode users could not override out of a
    too-tight timeout."""
    from localharness.cli.start_cmd import _resolve_timeout
    assert _resolve_timeout(900.0, 600.0) == 900.0   # explicit agent override wins
    assert _resolve_timeout(None, 600.0) == 600.0     # unset → provider default


# ---------------------------------------------------------------------------
# Task 1: Import path regression tests
# ---------------------------------------------------------------------------

def test_register_builtin_tools_import_path():
    """CLI-02: register_builtin_tools imports from localharness.tools.builtin without error."""
    from localharness.tools.builtin import register_builtin_tools
    assert callable(register_builtin_tools)


def test_register_builtin_tools_not_in_registry():
    """Regression: register_builtin_tools must NOT be importable from tools.registry."""
    import pytest
    with pytest.raises(ImportError):
        from localharness.tools.registry import register_builtin_tools


# ---------------------------------------------------------------------------
# Task 3: UserMessage publishing tests
# ---------------------------------------------------------------------------

def test_repl_publishes_user_message_before_run_turn():
    """MEM-02: Normal input publishes UserMessage with correct agent_id and content."""
    from localharness.cli.repl import OrchestratorREPL
    from localharness.core.events import UserMessage

    responses = ["do something"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_agent_config = MagicMock()
    mock_agent_config.name = "test-agent"

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    mock_loop = _make_mock_agent_loop()
    mock_loop._config = mock_agent_config
    mock_loop.current_session_id = None
    mock_loop.run_turn = AsyncMock(return_value="Done.")
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    # bus.publish should have been called with a UserMessage
    publish_calls = mock_bus.publish.call_args_list
    user_msg_calls = [
        c for c in publish_calls
        if isinstance(c[0][0], UserMessage)
    ]
    assert len(user_msg_calls) == 1
    msg = user_msg_calls[0][0][0]
    assert msg.content == "do something"
    assert msg.channel == "terminal"
    assert msg.agent_id == "test-agent"


def test_repl_slash_commands_no_user_message():
    """MEM-02: Slash commands do NOT publish UserMessage -- they are infrastructure."""
    from localharness.cli.repl import OrchestratorREPL
    from localharness.core.events import UserMessage

    responses = ["/help"]
    response_iter = iter(responses)

    async def fake_read_input(prompt="you> "):
        val = next(response_iter, None)
        if val is None:
            raise EOFError()
        return val

    mock_channel = AsyncMock()
    mock_channel.read_input = fake_read_input
    # A test double has to declare what it is: streaming is opt-in by the channel
    # (`ChannelAdapter.streams_tokens`, default False, which is what the terminal keeps), and an
    # AsyncMock answers truthy to every attribute it has never heard of.
    mock_channel.streams_tokens = False
    # Likewise `/help` asks the channel for `keys_help_state`; only the terminal has one (None: no box).
    mock_channel.keys_help_state = None
    mock_loop = _make_mock_agent_loop()
    mock_bus = AsyncMock()
    mock_orch = _make_mock_orchestrator()

    repl = OrchestratorREPL(orchestrator=mock_orch, agent_loop=mock_loop, channel=mock_channel, bus=mock_bus)
    asyncio.run(repl.run())

    # bus.publish should NOT have been called with UserMessage
    publish_calls = mock_bus.publish.call_args_list
    user_msg_calls = [
        c for c in publish_calls
        if len(c[0]) > 0 and isinstance(c[0][0], UserMessage)
    ]
    assert len(user_msg_calls) == 0


# ---------------------------------------------------------------------------
# Task 2: deploy_config path tests
# ---------------------------------------------------------------------------

def test_deploy_config_writes_to_agents_subdir(tmp_path):
    """ORCH-02: deploy_config writes to config_dir/agents/{name}.yaml."""
    from localharness.config.loader import ConfigLoader
    from localharness.orchestrator.workflow import AgentCreationWorkflow
    wf = AgentCreationWorkflow(loader=ConfigLoader(config_dir=tmp_path))
    wf.set_generated_yaml("name: test-bot\nrole: Test\n")
    result_path = wf.deploy_config("test-bot")
    assert result_path == tmp_path / "agents" / "test-bot.yaml"
    assert result_path.exists()
    assert "name: test-bot" in result_path.read_text()


def test_deploy_config_default_path(tmp_path, monkeypatch, fake_home):
    """ORCH-02: default deploy path is ~/.localharness/agents/{name}.yaml.

    #150 phase 38: the workflow's fallback routes through resolve_config_dir() now, which means
    two things for this test. (1) The env chain (LOCALHARNESS_DIR > LOCALHARNESS_HOME > ~)
    outranks the home dir — including the autouse hermetic LOCALHARNESS_HOME every test gets — so
    unset both to exercise the genuine DEFAULT. (2) The default expands via ``expanduser()``,
    which reads ``$HOME``; it never calls ``Path.home()``, so patching that attribute is inert.
    Both spellings resolve identically on POSIX (``Path.home() == expanduser("~")``): the asserted
    path is unchanged, only the way the test fakes "home" is.

    This test unsets the ONE env var that keeps every other test off the real config directory,
    so its fake home has to hold on every platform. ``ntpath.expanduser`` never consults ``HOME``
    — it takes ``USERPROFILE``, else ``HOMEDRIVE`` + ``HOMEPATH`` — so on Windows the HOME
    monkeypatch alone was inert and this test deployed an agent into the developer's REAL
    ``~/.localharness/agents/`` (observed: a leftover ``default-bot.yaml`` there). Every var
    either expanduser consults is pointed at tmp_path, so the write lands in the tmp dir on
    POSIX and on Windows alike.
    """
    fake_home(tmp_path)
    from localharness.orchestrator.workflow import AgentCreationWorkflow
    (tmp_path / ".localharness").mkdir()
    wf = AgentCreationWorkflow()  # no config_dir
    wf.set_generated_yaml("name: default-bot\nrole: Default\n")
    result_path = wf.deploy_config("default-bot")
    assert result_path == tmp_path / ".localharness" / "agents" / "default-bot.yaml"
    assert result_path.exists()


# ---------------------------------------------------------------------------
# Plan 33-03 Task 2: session lifecycle wired into the REAL _start_async
#
# FINDING-A: the sessions table had ZERO rows across every sitting ever — the
# create_session/end_session primitives had no production caller. These drives run
# the real _start_async with only the EXTERNAL boundaries stubbed (LLM probe,
# tokenizer, REPL loop, plugin discovery); everything memory-side runs for real,
# which is the wiring under test. repl.run is a no-op, so the sitting has zero turns.
# ---------------------------------------------------------------------------

def _stub_start_boundaries(tmp_path, monkeypatch, *, capture_session_id=None, repl_run=None,
                           real_plugins=False):
    """Write a minimal (known-good) config and stub every external boundary so the
    real _start_async runs offline. `repl_run` overrides the no-op REPL loop to drive
    live bus traffic through the running harness.

    Plugin discovery (`localharness.plugins.discovery.discover`: installed entry points and the
    global `plugins/` folder) is stubbed to find nothing, so no drive depends on what happens to
    be installed in this venv (the example plugin is). `real_plugins=True` leaves discovery real,
    for a test about the installed plugins themselves. Bundled plugins are never stubbed here: a
    test bundles its own by patching `localharness.plugins.builtin.BUILTIN_PLUGINS`."""
    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: ollama\n"
        "  base_url: http://localhost:11434/v1\n"
        "  default_model: test-model\n"
        "  api_key: none\n"
    )

    async def fake_probe(llm, max_retries=3, delay=2.0):
        # served window comfortably above the default 131072 cfg + 4096 reserve so
        # the fit-check (start_cmd:248) does not abort the drive; 4th slot = probe_error (#44)
        return (True, "native", 262_144, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", fake_probe)

    from localharness.cli import model_ops

    real_sense = model_ops.sense_serving

    async def fake_sense(harness, records, **kw):
        # the sensor agrees with the fake probe: the primary's own address serves
        records = tuple(records)
        got = await real_sense(harness, [r for r in records if r.prefix != "server"], **kw)
        ids = {**got.ids, **{r.base_url: ("m",) for r in records if r.prefix == "server"}}
        return model_ops.ServingSense(got.answering, ids)
    fake_sense.real = real_sense
    monkeypatch.setattr("localharness.cli.model_ops.sense_serving", fake_sense)

    class _StubTokenCounter:
        # the real TokenCounter FAILS LOUD without a /tokenize server
        approximate = False

        def __init__(self, base_url=None, model=None, provider_type=None, offline=False, api_key=None):
            pass

        def count(self, text=""):
            return max(1, len(str(text)) // 4)

        def count_messages(self, messages, tools=None):
            return sum(self.count(m.get("content", "")) for m in messages)

        estimate_messages = count_messages
    monkeypatch.setattr("localharness.agent.context.TokenCounter", _StubTokenCounter)

    async def default_repl_run(self):
        return None  # clean, immediate return -> zero turns -> exit_reason "complete"
    monkeypatch.setattr(
        "localharness.cli.repl.OrchestratorREPL.run", repl_run or default_repl_run
    )

    if not real_plugins:
        monkeypatch.setattr("localharness.plugins.discovery.discover", lambda global_config_dir: [])

    if capture_session_id is not None:
        import localharness.agent.loop as _loop_mod
        real_init = _loop_mod.AgentLoop.__init__

        def wrapped_init(self, *args, **kwargs):
            capture_session_id.append(kwargs.get("session_id"))
            return real_init(self, *args, **kwargs)
        monkeypatch.setattr("localharness.agent.loop.AgentLoop.__init__", wrapped_init)


def _read_sessions(tmp_path, agent="orchestrator"):
    """Read the sessions table from the real memory.db the drive wrote.

    Phase 33.1: fresh/migrated installs write under 'orchestrator'; the collision
    drive reads the un-migrated legacy store by passing agent="default"."""
    import sqlite3
    db_path = tmp_path / "agents" / agent / "memory.db"
    assert db_path.exists(), f"memory.db not created at {db_path}"
    con = sqlite3.connect(str(db_path))
    try:
        return con.execute(
            "SELECT id, started_at, ended_at, exit_reason, summary, "
            "turn_count, action_count FROM sessions"
        ).fetchall()
    finally:
        con.close()


async def test_session_lifecycle_create_and_end_once(tmp_path, monkeypatch):
    """A full _start_async lifecycle inserts exactly ONE sessions row, opened at
    start and closed at shutdown with a real exit_reason."""
    from localharness.cli.start_cmd import _start_async
    _stub_start_boundaries(tmp_path, monkeypatch)

    await _start_async(None, False, False, str(tmp_path))

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1
    _id, started_at, ended_at, exit_reason, _summary, _tc, _ac = rows[0]
    assert started_at is not None
    assert ended_at is not None
    assert exit_reason == "complete"

    # ORCH-01: a fresh mint lands the root as 'orchestrator' — the sibling yaml exists
    # with the rewritten name (not the legacy 'default'), and discovery read it back.
    root_yaml = tmp_path / "agents" / "orchestrator.yaml"
    assert root_yaml.exists()
    assert yaml.safe_load(root_yaml.read_text(encoding="utf-8"))["name"] == "orchestrator"


async def test_start_guard_fires_for_discoverable_nonvllm_window(tmp_path, monkeypatch):
    """Fix C: for a non-vLLM runtime whose window detect_capabilities can't see (llama.cpp/
    LM Studio/Ollama → _probe_llm's served_window is None), the fail-loud window guard used to
    silently NO-OP (_effective_max_context returns cfg unchanged on None). It must now consult the
    provider-aware probe_window and ABORT (typer.Exit) when the discovered window is below
    the configured budget — instead of passing a config that would 400 mid-session."""
    import typer
    from localharness.cli.start_cmd import _start_async
    _stub_start_boundaries(tmp_path, monkeypatch)
    # A non-vLLM provider whose vLLM-shape capability probe finds NO window (the silent-no-op bug).
    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: llamacpp\n"
        "  base_url: http://localhost:8080/v1\n"
        "  default_model: test-model\n"
        "  api_key: none\n"
        # #127: the factory default auto-fits now — pin explicitly to keep testing the abort.
        "org:\n"
        "  context:\n"
        "    max_context_tokens: 120000\n"
    )

    async def _probe_no_window(llm, max_retries=3, delay=2.0):
        return (True, "native", None, None)   # reachable, but window undiscovered by this probe
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe_no_window)

    # The provider-aware probe DOES discover a small served window (8192 « the 131072 default budget).
    monkeypatch.setattr(
        "localharness.agent.context.probe_window",
        lambda base_url, model, provider_type=None, **kw: WindowProbe(8192, None),
    )

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))


def _stub_nonvllm_start(tmp_path, monkeypatch, *, served, probe_window):
    """A llama.cpp-shaped start: config.yaml at the default budget, _probe_llm returning what the
    real capability probe returns for a non-vLLM runtime, and a chosen provider-aware window."""
    _stub_start_boundaries(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: llamacpp\n"
        "  base_url: http://localhost:8080/v1\n"
        "  default_model: test-model\n"
        "  api_key: none\n"
    )

    async def _probe(llm, max_retries=3, delay=2.0):
        return (True, "native", probe_window, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe)
    monkeypatch.setattr(
        "localharness.agent.context.probe_window",
        lambda base_url, model, provider_type=None, **kw: WindowProbe(served, None),
    )


def _floor_of(monkeypatch, tokens=256):
    """The harness floor a tiny-window test runs under, before the launch and after the registry."""
    async def launch_floor(agent_config, skills=(), **kw):
        return tokens
    monkeypatch.setattr("localharness.cli.start_serving.launch_floor", launch_floor)
    monkeypatch.setattr("localharness.agent.loop.AgentLoop.floor", lambda self: tokens)


async def test_start_does_not_abort_on_a_fabricated_probe_window(tmp_path, monkeypatch):
    """detect_capabilities SEEDS CapabilityResult.context_window from LLMConfig and only overwrites
    it from a vLLM-shape /v1/models answer — for llama.cpp/Ollama/LM Studio/unknown it returns the
    harness's OWN default. The guard treated that fabricated number as a served window and aborted
    every such start ("exceeds the served model's usable window" for a window nobody served)."""
    from localharness.cli.start_cmd import _start_async
    from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS

    # served=None: the provider-aware probe can't reach llama.cpp's /props either — so the ONLY
    # window on offer is the probe's seeded default, which is no evidence at all.
    _stub_nonvllm_start(tmp_path, monkeypatch, served=None, probe_window=DEFAULT_MAX_CONTEXT_TOKENS)

    await _start_async(None, False, False, str(tmp_path))  # must NOT raise

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1 and rows[0][3] == "complete", \
        "an undiscovered window must disclose (config wins), never hard-fail"


async def test_start_keeps_the_capability_probes_window_when_the_entry_is_still_loading(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import httpx

    from localharness.cli import start_cmd

    _stub_start_boundaries(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: vllm\n"
        "  base_url: http://localhost:8000/v1\n"
        "  default_model: test-model\n"
        "  api_key: none\n"
    )

    async def _probe(llm, max_retries=3, delay=2.0):
        return (True, "native", 51_200, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe)

    def _get(url, timeout=0, **kw):
        if url != "http://localhost:8000/v1/models":
            raise httpx.ConnectError("refused")
        return SimpleNamespace(json=lambda: {"data": [{"id": "test-model", "loaded": False}]})
    monkeypatch.setattr(httpx, "get", _get)

    slept: list[float] = []
    monkeypatch.setattr("localharness.agent.context.time",
                        SimpleNamespace(monotonic=lambda: sum(slept), sleep=slept.append))
    served: list[int | None] = []
    real = start_cmd._effective_max_context

    def _record(window, configured):
        served.append(window)
        return real(window, configured)
    monkeypatch.setattr(start_cmd, "_effective_max_context", _record)

    await start_cmd._start_async(None, False, False, str(tmp_path))

    assert served[0] == 51_200 and sum(slept) == 15.0


async def test_factory_default_budget_autofits_on_the_reference_window(tmp_path, monkeypatch):
    """#127: served == DEFAULT_MAX_CONTEXT_TOKENS (the documented reference setup) means the
    untouched factory default can never satisfy config <= served-reserve — the guard aborted
    every fresh install on the exact rig the default documents. The default must auto-fit
    (session-only) and start cleanly; an explicit value keeps the fail-loud abort."""
    from localharness.cli.start_cmd import _start_async
    from localharness.config.defaults import DEFAULT_MAX_CONTEXT_TOKENS

    _stub_nonvllm_start(
        tmp_path, monkeypatch, served=DEFAULT_MAX_CONTEXT_TOKENS, probe_window=None
    )

    await _start_async(None, False, False, str(tmp_path))  # must NOT raise

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1 and rows[0][3] == "complete", \
        "factory default vs its own reference window must auto-fit, never hard-fail"
    # And the fit must not silently persist: the config file keeps no max_context_tokens pin.
    assert "max_context_tokens" not in (tmp_path / "config.yaml").read_text()


async def test_explicit_over_window_budget_still_aborts(tmp_path, monkeypatch):
    """The #127 auto-fit is for the FACTORY default only — a user-pinned over-window value
    keeps the honest abort (it would 400 mid-session and the user asked for it by name)."""
    import typer
    from localharness.cli.start_cmd import _start_async

    _stub_nonvllm_start(tmp_path, monkeypatch, served=131_072, probe_window=None)
    cfg = tmp_path / "config.yaml"
    # #145: 130000 now FITS a 131072 server (the reserve lives inside the window), so the
    # over-window value the abort is about has to be genuinely over the window.
    cfg.write_text(cfg.read_text() + "org:\n  context:\n    max_context_tokens: 140000\n")

    import pytest as _pytest
    with _pytest.raises((typer.Exit, SystemExit)):
        await _start_async(None, False, False, str(tmp_path))


async def test_start_window_guard_prints_the_bound_it_enforces(tmp_path, monkeypatch):
    """The guard checked `max(8_192, served-reserve)` but printed the unfloored `served-reserve`,
    so the remedy it named was not the value it accepted. The printed bound must BE the ceiling."""
    import re

    import typer
    from localharness.cli.start_cmd import _effective_max_context, _start_async

    _stub_nonvllm_start(tmp_path, monkeypatch, served=10_000, probe_window=None)
    # #127: the factory default now auto-fits — an EXPLICIT over-window pin keeps the abort.
    _c = tmp_path / "config.yaml"
    _c.write_text(_c.read_text() + "org:\n  context:\n    max_context_tokens: 120000\n")
    errs = _capture_err_console(monkeypatch)

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))

    msg = "\n".join(errs)
    match = re.search(r"max_context_tokens ≤ (\d+)", msg)
    assert match, msg
    bound = int(match.group(1))
    assert _effective_max_context(10_000, bound) == bound, \
        "the printed remedy must actually pass the guard"
    assert _effective_max_context(10_000, bound + 1) != bound + 1, \
        "…and it must be the CEILING, not an arbitrary number below it"


async def test_start_window_guard_small_window_names_the_server_fix(tmp_path, monkeypatch):
    """A served window under ContextConfig's ge=1_000 floor cannot be written to config at all,
    and the guard used to tell the user to "set max_context_tokens ≤ 0" — a value the schema
    rejects, with `localharness init` (which keeps 131,072 for Ollama) as the only other remedy.
    Onboarding dead-ended. The message must name the SERVER-side fix instead.

    #145: the threshold moved with the semantic — the bound is the served window itself, so a
    4,096-token Ollama is now merely TIGHT (it runs on 3,584 usable), not impossible. Only a
    window below the configurable minimum is unrunnable, and that is what this asserts. The
    refusal is the harness-floor sentence; its remedy is the server's window."""
    import typer
    from localharness.cli.start_cmd import _start_async

    _stub_nonvllm_start(tmp_path, monkeypatch, served=512, probe_window=None)
    errs = _capture_err_console(monkeypatch)

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))

    msg = "\n".join(errs)
    assert "≤ 0" not in msg and "≤ -" not in msg, f"unsatisfiable remedy: {msg}"
    assert "serves a 512-token window and the harness needs at least" in msg
    assert "raise the window at the server" in msg, "name the server-side fix"


async def test_start_threads_config_dir_into_llm_config(tmp_path, monkeypatch):
    """The speed ledger the /model picker READS is <config-dir>/speed_stats.json (repl passes its
    cfg_path). Without the config dir on LLMConfig the client writes to the ambient
    ~/.localharness instead, so measured t/s never shows up for a `--config-dir` session."""
    from localharness.cli.start_cmd import _start_async
    from localharness.provider.client import LLMClient

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen: list = []
    real_init = LLMClient.__init__

    def spy_init(self, config, *a, **k):
        seen.append(config)
        return real_init(self, config, *a, **k)
    monkeypatch.setattr(LLMClient, "__init__", spy_init)

    await _start_async(None, False, False, str(tmp_path))

    live = [c for c in seen if c.provider_type]  # the session client, not the bare probe client
    assert live, "no LLMClient was built with the provider type"
    assert all(Path(c.config_dir) == tmp_path for c in live), \
        [str(c.config_dir) for c in live]


@pytest.mark.parametrize("served", [8_192, 32_768, 131_072])
async def test_start_sends_no_output_cap_when_none_is_configured(tmp_path, monkeypatch, served):
    """The default, end to end: these agents configure no `max_tokens` at any rung, so the
    session's LLMConfig carries NO cap and the request omits the parameter — the model generates
    until it is done and the served window is the only bound.

    0.13.1 derived a number here (a quarter of the window: 32,768 / 8,192 / the 4,096 floor
    fitted to 1,024). No number is derived now, at any window size, including the small one."""
    from localharness.cli.start_cmd import _start_async
    from localharness.provider.client import LLMClient

    _stub_nonvllm_start(tmp_path, monkeypatch, served=served, probe_window=None)
    _floor_of(monkeypatch)
    seen: list = []
    real_init = LLMClient.__init__

    def spy_init(self, config, *a, **k):
        seen.append(config)
        return real_init(self, config, *a, **k)
    monkeypatch.setattr(LLMClient, "__init__", spy_init)

    await _start_async(None, False, False, str(tmp_path))

    live = [c for c in seen if c.provider_type]  # the session client, not the bare probe client
    assert live, "no LLMClient was built with the provider type"
    for cfg in live:
        assert cfg.max_tokens is None, cfg.max_tokens
        # Uncapped, the reserve is still a real planning number the window can afford — it is
        # what compaction leaves free for the reply, and it is never sent anywhere.
        from localharness.agent.context import response_reserve
        assert 0 < response_reserve(served, None) <= served // 2


@pytest.mark.parametrize(
    "served, expected_max_tokens", [(8_192, 1_024), (32_768, 4_096), (131_072, 4_096)]
)
async def test_start_fits_a_configured_output_cap_to_the_window_reserve(
    tmp_path, monkeypatch, served, expected_max_tokens
):
    """#145, unchanged for anyone who configured a number: the session's LLMConfig must ask for
    an output that fits inside the reserve. With the budget equal to the served window, history
    may fill (window - reserve): on an 8,192 server that is 7,168 tokens, and a 4,096 cap would
    make every request 7,168 + 4,096 = 11,264 > 8,192 — an HTTP 400 mid-session on vLLM, which
    validates prompt + max_tokens against max_model_len.

    The cap here is set at the org rung of a real config.yaml, so this also covers the chain
    reaching `start` at all: 4,096 passes through on a roomy window and is fitted to 1,024 on
    the 8,192 one."""
    from localharness.cli.start_cmd import _start_async
    from localharness.provider.client import LLMClient

    _stub_nonvllm_start(tmp_path, monkeypatch, served=served, probe_window=None)
    _floor_of(monkeypatch)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(cfg_path.read_text() + "org:\n  default_max_tokens: 4096\n")
    seen: list = []
    real_init = LLMClient.__init__

    def spy_init(self, config, *a, **k):
        seen.append(config)
        return real_init(self, config, *a, **k)
    monkeypatch.setattr(LLMClient, "__init__", spy_init)

    await _start_async(None, False, False, str(tmp_path))

    live = [c for c in seen if c.provider_type]
    assert live, "no LLMClient was built with the provider type"
    for cfg in live:
        assert cfg.max_tokens == expected_max_tokens, cfg.max_tokens
        # the invariant, stated end-to-end: input allowance + requested output fits the server.
        # The reserve is asked for the SAME cap the request carries — a grown reserve is half of
        # what makes a grown cap safe, and checking it against the flat floor would pass while
        # the live session overran.
        from localharness.agent.context import response_reserve
        assert (served - response_reserve(served, cfg.max_tokens)) + cfg.max_tokens <= served


@pytest.mark.parametrize("served", [1_000, 1_024])
async def test_start_refuses_a_window_with_no_room_for_a_reply(tmp_path, monkeypatch, served):
    """#145 boundary: windows in [1_000, 1_024] are legal to ContextConfig (ge=1_000) and to the
    MIN_CONFIGURABLE floor, but response_reserve returns 0 there — nothing is held back for the
    reply, and clamp_response_tokens stands down because there is no reserve to fit into. Such a
    session would start silently and 400 on its first real turn. It must be refused LOUDLY, and
    no session client may be built."""
    import typer

    from localharness.cli.start_cmd import _start_async
    from localharness.provider.client import LLMClient

    _stub_nonvllm_start(tmp_path, monkeypatch, served=served, probe_window=None)
    errs = _capture_err_console(monkeypatch)
    seen: list = []
    real_init = LLMClient.__init__

    def spy_init(self, config, *a, **k):
        seen.append(config)
        return real_init(self, config, *a, **k)
    monkeypatch.setattr(LLMClient, "__init__", spy_init)

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))

    msg = "\n".join(errs)
    assert f"serves a {served:,}-token window and the harness needs at least" in msg, msg
    assert "raise the window at the server" in msg, "name the server-side fix"
    assert "below 1,000" not in msg, f"1,024 is not below the 1,000 minimum — say why it fails: {msg}"
    assert not [c for c in seen if c.provider_type], "no session client may be built for it"


async def test_start_refuses_a_tiny_window_even_when_the_config_agrees_with_it(
    tmp_path, monkeypatch
):
    """#145: the guard's other branches only fire when the config DISAGREES with the served
    window. A hand-written budget equal to a too-small served window agrees with it, so the
    disagreement gate alone would wave through exactly the config that cannot run."""
    import typer

    from localharness.cli.start_cmd import _start_async

    _stub_nonvllm_start(tmp_path, monkeypatch, served=1_024, probe_window=None)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(cfg.read_text() + "org:\n  context:\n    max_context_tokens: 1024\n")
    errs = _capture_err_console(monkeypatch)

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))

    assert "the harness needs at least" in "\n".join(errs), errs


async def test_start_accepts_the_smallest_runnable_window(tmp_path, monkeypatch):
    """#145: 1_025 is the first window that reserves anything, so it must START — and what it
    builds must satisfy the invariant the whole fix exists for: the history allowance leaves the
    reply somewhere to go. With no cap configured no output size is requested at all, so the
    invariant is the reserve's own: something is held back, and history does not get the lot."""
    from localharness.agent.context import response_reserve
    from localharness.cli.start_cmd import _start_async
    from localharness.provider.client import LLMClient

    _stub_nonvllm_start(tmp_path, monkeypatch, served=1_025, probe_window=None)

    _floor_of(monkeypatch)
    seen: list = []
    real_init = LLMClient.__init__

    def spy_init(self, config, *a, **k):
        seen.append(config)
        return real_init(self, config, *a, **k)
    monkeypatch.setattr(LLMClient, "__init__", spy_init)

    await _start_async(None, False, False, str(tmp_path))

    live = [c for c in seen if c.provider_type]
    assert live, "the smallest runnable window must still start a session"
    for cfg in live:
        assert cfg.max_tokens is None, cfg.max_tokens
        assert 0 < response_reserve(1_025, cfg.max_tokens) <= 1_025


async def test_start_wires_the_bus_into_the_context_manager(tmp_path, monkeypatch):
    """CompactionTriggered is published by ContextManager only when it holds a bus; without
    bus= the interactive REPL's compactions are invisible (a real one fired 2026-08-13 with
    zero telemetry). Pin bus + agent_id wiring so the publishes stay reachable."""
    from localharness.agent.context import ContextManager
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen: list = []
    real_init = ContextManager.__init__

    def spy_init(self, *a, **k):
        seen.append(k)
        return real_init(self, *a, **k)
    monkeypatch.setattr(ContextManager, "__init__", spy_init)

    await _start_async(None, False, False, str(tmp_path))

    wired = [k for k in seen if k.get("bus") is not None]
    assert wired, "session ContextManager was built without bus= — compaction events are dead code"
    assert all(k.get("agent_id") for k in wired), "CompactionTriggered needs a non-empty agent_id"


async def test_session_id_threaded_to_agent_loop(tmp_path, monkeypatch):
    """The sitting id minted in start_cmd is the SAME id AgentLoop carries and the
    SAME id the sessions row is keyed by (create == loop == end)."""
    from localharness.cli.start_cmd import _start_async
    captured: list = []
    _stub_start_boundaries(tmp_path, monkeypatch, capture_session_id=captured)

    await _start_async(None, False, False, str(tmp_path))

    assert len(captured) == 1, "exactly one AgentLoop is constructed in a zero-turn drive"
    loop_session_id = captured[0]
    assert loop_session_id is not None, "start_cmd must pass session_id=sitting_id"
    rows = _read_sessions(tmp_path)
    assert len(rows) == 1
    assert rows[0][0] == loop_session_id  # sessions row id == AgentLoop session_id


async def test_vacuous_sitting_leaves_shelf_suppressed(tmp_path, monkeypatch):
    """SESS-05 KILL guardrail, end-to-end: a zero-turn sitting writes a NULL summary
    and the injected index does NOT advertise an empty 'Recent Session History'."""
    from localharness.cli.start_cmd import _start_async
    from localharness.memory.sqlite import MemoryStore
    _stub_start_boundaries(tmp_path, monkeypatch)

    await _start_async(None, False, False, str(tmp_path))

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1
    assert rows[0][4] is None  # summary NULL (vacuous -> suppressed, not "worked on stuff")
    assert rows[0][5] == 0     # turn_count 0

    # A fresh store rendering the injected index must not promise an empty shelf.
    store = MemoryStore(
        agent_id="orchestrator", division_id="default", org_id="default",
        base_dir=str(tmp_path),
    )
    await store.open()
    try:
        ctx = await store.load_context()
    finally:
        await store.close()
    assert "Recent Session History" not in ctx.agent_memory_md


async def test_gate_capture_produces_payload_first_summary_row(tmp_path, monkeypatch):
    """Positive control for the KILL guardrail: a sitting with a real gate capture +
    tool use — published on the LIVE bus the accumulator is subscribed to, during the
    running drive — closes with counts AND a payload-first summary that leads with the
    capture detail, not bookkeeping. This exercises the composed spine end-to-end
    (bus -> SessionAccumulator -> derive_session_summary -> end_session -> sessions row)."""
    from localharness.cli.start_cmd import _start_async
    from localharness.core.events import MemoryGateFired, Observation, TurnCompleted

    async def driving_repl_run(self):
        # agent_id must be the running agent ("orchestrator") for the accumulator filter
        # to pass; session_id is the sitting id the loop carries. publish() awaits handlers
        # inline, so the accumulator has counted these before the finally derives the summary.
        sid = self._agent.current_session_id
        await self._bus.publish(TurnCompleted(
            agent_id="orchestrator", session_id=sid, iterations=1, duration_seconds=1.0,
            elapsed_tokens=150, input_tokens=100, output_tokens=50, summary="done",
        ))
        await self._bus.publish(Observation(
            agent_id="orchestrator", session_id=sid, observation_type="tool_result",
            tool_name="bash_exec", output="ok",
        ))
        await self._bus.publish(MemoryGateFired(
            agent_id="orchestrator", session_id=sid, tier="resolved_error",
            fact_key="gate/resolved_error/bash_exec/k", tool_name="bash_exec",
            detail="uv: command not found",
        ))

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=driving_repl_run)

    await _start_async(None, False, False, str(tmp_path))

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1
    _id, _s, _e, exit_reason, summary, turn_count, action_count = rows[0]
    assert exit_reason == "complete"
    assert turn_count == 1
    assert action_count == 1
    assert summary is not None
    assert summary.startswith("resolved: uv: command not found")
    assert "bash_exec" in summary


async def test_user_message_produces_topical_summary_row(tmp_path, monkeypatch):
    """TIME-01 composed spine: a repl-shaped UserMessage published on the LIVE bus during
    a real _start_async drive flows SessionAccumulator (UserMessage subscription) ->
    derive_session_summary -> end_session -> sessions row. A pure-chat delegation sitting
    (NO gate capture) closes with a zero-model topical slice leading the line — the exact
    owner UAT-2 anchor, pinned by string EQUALITY (a substring assert would miss the
    em-dash separator and the fixed pluralization)."""
    from localharness.cli.start_cmd import _start_async
    from localharness.core.events import Observation, TurnCompleted, UserMessage

    async def driving_repl_run(self):
        # agent_id must be the running agent ("orchestrator") for the accumulator filter to
        # pass; session_id is the sitting id the loop carries. publish() awaits handlers
        # inline, so the accumulator has counted these before the finally derives the summary.
        sid = self._agent.current_session_id
        await self._bus.publish(UserMessage(
            agent_id="orchestrator", session_id=sid,
            content="any fun 4th of July events near the boardwalk?", channel="terminal",
        ))
        for _ in range(3):
            await self._bus.publish(TurnCompleted(
                agent_id="orchestrator", session_id=sid, iterations=1, duration_seconds=1.0,
                elapsed_tokens=150, input_tokens=100, output_tokens=50, summary="done",
            ))
        await self._bus.publish(Observation(
            agent_id="orchestrator", session_id=sid, observation_type="tool_result",
            tool_name="agent", output="ok",
        ))

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=driving_repl_run)

    await _start_async(None, False, False, str(tmp_path))

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1
    _id, _s, _e, exit_reason, summary, turn_count, action_count = rows[0]
    assert exit_reason == "complete"
    assert turn_count == 3
    assert action_count == 1
    assert summary == (
        'asked: "any fun 4th of July events near the boardwalk?" — 3 turns, 1 delegation'
    )


# ---------------------------------------------------------------------------
# Phase 33.1 (ORCH-01/02/03): upgrade drives — the rename must not cost a single memory.
# Composed proof that plan 01's store migration + Task 1's YAML migration + selection +
# gate wiring cooperate through the REAL production entry point (_start_async), memory
# side fully real (no new stubbing seams beyond _stub_start_boundaries).
# ---------------------------------------------------------------------------

async def test_upgrade_drive_migrates_legacy_root_and_gate_captures(tmp_path, monkeypatch):
    """THE end-to-end upgrade proof: a real pre-rename install — legacy default.yaml (the
    exact bytes an old mint wrote) + a default-keyed store holding a fact and an ended
    sitting — driven through the REAL _start_async comes out MIGRATED: orchestrator.yaml
    with name rewritten, default.yaml gone, the OLD fact + OLD session reachable under
    'orchestrator', AND a live gate capture during the SAME sitting lands in the new
    sitting's payload-first summary row. The (2)+(4) split is Pitfall 1's exact test —
    old memory renders AND live capture lands under the new name = no split-brain."""
    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _start_async
    from localharness.core.events import MemoryGateFired, Observation, TurnCompleted
    from localharness.memory.sqlite import MemoryStore

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "default.yaml").write_text(
        yaml.dump(_build_agent_yaml("default", "General-purpose assistant", None),
                  default_flow_style=False),
        encoding="utf-8",
    )
    legacy = MemoryStore(agent_id="default", division_id="default", org_id="default",
                         base_dir=str(tmp_path))
    await legacy.open()
    await legacy.store_fact(
        "learned/bash_exec/resolved_error", "uv fix: use .venv/bin/python", confidence=0.9,
    )
    await legacy.create_session("old-sit", {}, "dogfood", 8192)
    await legacy.end_session(
        "old-sit", exit_reason="complete",
        summary="resolved: old-sitting marker; 3 turns, 4 tool calls (bash_exec)",
        turn_count=3, action_count=4, tokens_in=100, tokens_out=50,
    )
    await legacy.close()

    async def driving_repl_run(self):
        # live capture during the migrated sitting — agent_id is the NEW root name; a stale
        # 'default' here would make the accumulator filter drop it (Pitfall 1 signature).
        sid = self._agent.current_session_id
        await self._bus.publish(TurnCompleted(
            agent_id="orchestrator", session_id=sid, iterations=1, duration_seconds=1.0,
            elapsed_tokens=150, input_tokens=100, output_tokens=50, summary="done",
        ))
        await self._bus.publish(Observation(
            agent_id="orchestrator", session_id=sid, observation_type="tool_result",
            tool_name="bash_exec", output="ok",
        ))
        await self._bus.publish(MemoryGateFired(
            agent_id="orchestrator", session_id=sid, tier="resolved_error",
            fact_key="gate/resolved_error/bash_exec/k", tool_name="bash_exec",
            detail="uv: command not found",
        ))

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=driving_repl_run)
    await _start_async(None, False, False, str(tmp_path))

    # (1) YAML migrated: name rewritten, legacy file gone
    orch_yaml = agents_dir / "orchestrator.yaml"
    assert orch_yaml.exists()
    assert yaml.safe_load(orch_yaml.read_text(encoding="utf-8"))["name"] == "orchestrator"
    assert not (agents_dir / "default.yaml").exists()

    # (2) two rows in the orchestrator db: the migrated OLD sitting AND the new LIVE one
    rows = _read_sessions(tmp_path)
    assert len(rows) == 2
    summaries = [r[4] for r in rows]
    assert any(s and "old-sitting marker" in s for s in summaries), \
        "the migrated old sitting must be reachable under the new name"
    assert any(s and s.startswith("resolved: uv: command not found") for s in summaries), \
        "the live capture must land under the NEW name (no split-brain — Pitfall 1)"

    # (3) directory adopted: legacy data dir gone
    assert not (tmp_path / "agents" / "default").exists()

    # (4) the old fact renders under the new root (re-keyed, not just dir-aliased)
    store = MemoryStore(agent_id="orchestrator", division_id="default", org_id="default",
                        base_dir=str(tmp_path))
    await store.open()
    try:
        agent_md = (await store.load_context(index_mode=True)).agent_memory_md
    finally:
        await store.close()
    assert "uv fix: use .venv/bin/python" in agent_md


async def test_upgrade_drive_collision_keeps_legacy_root_working(tmp_path, monkeypatch):
    """ORCH-03 collision: a user's OWN pre-existing orchestrator.yaml (different content)
    blocks the rename — the migration refuses, BOTH yaml files stay byte-untouched, and the
    sitting runs under the un-migrated legacy root 'default' (selection prefers it), so the
    user keeps full memory continuity under the old name (nothing merged, nothing clobbered)."""
    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _start_async
    from localharness.memory.sqlite import MemoryStore

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "default.yaml").write_text(
        yaml.dump(_build_agent_yaml("default", "General-purpose assistant", None),
                  default_flow_style=False),
        encoding="utf-8",
    )
    (agents_dir / "orchestrator.yaml").write_text(
        yaml.dump(_build_agent_yaml("orchestrator", "My custom orchestrator", None),
                  default_flow_style=False),
        encoding="utf-8",
    )
    legacy = MemoryStore(agent_id="default", division_id="default", org_id="default",
                         base_dir=str(tmp_path))
    await legacy.open()
    await legacy.store_fact(
        "learned/bash_exec/resolved_error", "uv fix: use .venv/bin/python", confidence=0.9,
    )
    await legacy.close()

    _stub_start_boundaries(tmp_path, monkeypatch)
    await _start_async(None, False, False, str(tmp_path))

    # both yaml files untouched — never merged, never clobbered
    assert yaml.safe_load(
        (agents_dir / "default.yaml").read_text(encoding="utf-8"))["name"] == "default"
    assert yaml.safe_load(
        (agents_dir / "orchestrator.yaml").read_text(encoding="utf-8"))["role"] == \
        "My custom orchestrator"

    # the sitting ran under the LEGACY root: exactly one new row in the default db
    rows = _read_sessions(tmp_path, agent="default")
    assert len(rows) == 1

    # the fact stays reachable under the un-migrated 'default' (never re-keyed)
    store = MemoryStore(agent_id="default", division_id="default", org_id="default",
                        base_dir=str(tmp_path))
    await store.open()
    try:
        fact = await store.get_fact("learned/bash_exec/resolved_error")
    finally:
        await store.close()
    assert fact is not None and fact.agent_id == "default"


async def test_upgrade_drive_collision_never_grafts_legacy_dir_into_user_orchestrator(
    tmp_path, monkeypatch
):
    """BLOCKER 2 data-loss guard: when the YAML rename REFUSED because the user has their
    own 'orchestrator' agent, the legacy root's DATA DIR must never be adopted into that
    unrelated agent. Pre-rename install — default.yaml + a default-keyed store holding a
    fact — PLUS the user's own orchestrator.yaml and NO orchestrator data dir yet. Driving
    the real _start_async with --agent orchestrator must leave agents/default/ intact (the
    fact still under 'default'), must NOT graft it into the orchestrator store, and must
    NOT delete default.yaml — the released "nothing is merged or overwritten" guarantee."""
    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _start_async
    from localharness.memory.sqlite import MemoryStore

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "default.yaml").write_text(
        yaml.dump(_build_agent_yaml("default", "General-purpose assistant", None),
                  default_flow_style=False),
        encoding="utf-8",
    )
    # the user's OWN orchestrator agent (different content) — genuine ORCH-03 collision,
    # and it has NO data dir yet (never run), so the destination is free for a bad rename.
    (agents_dir / "orchestrator.yaml").write_text(
        yaml.dump(_build_agent_yaml("orchestrator", "My custom orchestrator", None),
                  default_flow_style=False),
        encoding="utf-8",
    )
    legacy = MemoryStore(agent_id="default", division_id="default", org_id="default",
                         base_dir=str(tmp_path))
    await legacy.open()
    await legacy.store_fact(
        "learned/bash_exec/resolved_error", "uv fix: use .venv/bin/python", confidence=0.9,
    )
    await legacy.close()

    _stub_start_boundaries(tmp_path, monkeypatch)
    await _start_async("orchestrator", False, False, str(tmp_path))

    # (1) the legacy data dir is UNTOUCHED — never adopted into the unrelated orchestrator
    assert (agents_dir / "default").is_dir(), \
        "legacy 'default' data dir was adopted into the user's orchestrator — guarantee broken"

    # (2) the old fact stays reachable under 'default', never re-keyed away
    dstore = MemoryStore(agent_id="default", division_id="default", org_id="default",
                         base_dir=str(tmp_path))
    await dstore.open()
    try:
        fact = await dstore.get_fact("learned/bash_exec/resolved_error")
    finally:
        await dstore.close()
    assert fact is not None and fact.agent_id == "default"

    # (3) the user's orchestrator store never received the legacy fact (nothing merged)
    ostore = MemoryStore(agent_id="orchestrator", division_id="default", org_id="default",
                         base_dir=str(tmp_path))
    await ostore.open()
    try:
        grafted = await ostore.get_fact("learned/bash_exec/resolved_error")
    finally:
        await ostore.close()
    assert grafted is None, \
        "legacy fact was grafted into the user's orchestrator store — nothing should be merged"

    # (4) collision-refusal state preserved: default.yaml never deleted
    assert (agents_dir / "default.yaml").exists()


async def test_agent_flag_default_redirects_to_orchestrator(tmp_path, monkeypatch):
    """ORCH-03 never a hard break: on a migrated/fresh install (only orchestrator.yaml),
    `--agent default` does NOT typer.Exit — it redirects to 'orchestrator' with a note and
    the sitting runs, landing one row in the orchestrator db."""
    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _start_async

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "orchestrator.yaml").write_text(
        yaml.dump(_build_agent_yaml("orchestrator", "General-purpose assistant", None),
                  default_flow_style=False),
        encoding="utf-8",
    )

    _stub_start_boundaries(tmp_path, monkeypatch)
    # must NOT raise typer.Exit — the redirect keeps old muscle memory / scripts working
    await _start_async("default", False, False, str(tmp_path))

    rows = _read_sessions(tmp_path)  # orchestrator db
    assert len(rows) == 1


# ---------------------------------------------------------------------------
# Phase 33.1 (ORCH-01/03): the one-time root-agent YAML migration helper.
# agents/default.yaml -> agents/orchestrator.yaml with name: rewritten (a bare rename
# is not enough — the loaded agent takes its name from the name: key). Idempotent + crash-safe + collision-safe.
# ---------------------------------------------------------------------------

def test_migrate_legacy_root_yaml_renames_and_rewrites_name(tmp_path):
    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _migrate_legacy_root_agent_yaml

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    (agents_dir / "default.yaml").write_text(
        yaml.dump(_build_agent_yaml("default", "General-purpose assistant", None),
                  default_flow_style=False),
        encoding="utf-8",
    )

    _migrate_legacy_root_agent_yaml(agents_dir)

    assert not (agents_dir / "default.yaml").exists()
    orch = agents_dir / "orchestrator.yaml"
    assert orch.exists()
    assert yaml.safe_load(orch.read_text(encoding="utf-8"))["name"] == "orchestrator"


def test_migrate_legacy_root_yaml_collision_refuses_untouched(tmp_path):
    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _migrate_legacy_root_agent_yaml

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    legacy = agents_dir / "default.yaml"
    theirs = agents_dir / "orchestrator.yaml"
    legacy.write_text(
        yaml.dump(_build_agent_yaml("default", "General-purpose assistant", None),
                  default_flow_style=False),
        encoding="utf-8",
    )
    # A genuinely different, pre-existing user 'orchestrator' agent.
    theirs.write_text(
        yaml.dump(_build_agent_yaml("orchestrator", "My custom orchestrator", None),
                  default_flow_style=False),
        encoding="utf-8",
    )
    legacy_before = legacy.read_bytes()
    theirs_before = theirs.read_bytes()

    _migrate_legacy_root_agent_yaml(agents_dir)  # must not raise

    # Both files still exist, byte-identical — never merged, never clobbered.
    assert legacy.read_bytes() == legacy_before
    assert theirs.read_bytes() == theirs_before


def test_migrate_legacy_root_yaml_completes_crash_remnant(tmp_path):
    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _migrate_legacy_root_agent_yaml

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    (agents_dir / "default.yaml").write_text(
        yaml.dump(_build_agent_yaml("default", "General-purpose assistant", None),
                  default_flow_style=False),
        encoding="utf-8",
    )
    # Simulate a crash between write and unlink: orchestrator.yaml already holds the
    # parsed-equal migrated copy the helper would have written.
    migrated = _build_agent_yaml("orchestrator", "General-purpose assistant", None)
    (agents_dir / "orchestrator.yaml").write_text(
        yaml.dump(migrated, default_flow_style=False), encoding="utf-8"
    )

    _migrate_legacy_root_agent_yaml(agents_dir)

    # The remnant path finishes the job: unlink the legacy file, keep the migrated copy.
    assert not (agents_dir / "default.yaml").exists()
    orch = agents_dir / "orchestrator.yaml"
    assert yaml.safe_load(orch.read_text(encoding="utf-8"))["name"] == "orchestrator"


def test_migrate_legacy_root_yaml_ignores_non_root_default_file(tmp_path):
    from localharness.cli.start_cmd import _migrate_legacy_root_agent_yaml

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    # A file literally named default.yaml whose name: field is NOT 'default' — not the
    # minted root; the helper must leave it entirely alone.
    default_file = agents_dir / "default.yaml"
    default_file.write_text(
        yaml.dump({"name": "something-else", "role": "x", "model": "inherit"},
                  default_flow_style=False),
        encoding="utf-8",
    )
    before = default_file.read_bytes()

    _migrate_legacy_root_agent_yaml(agents_dir)

    assert default_file.read_bytes() == before
    assert not (agents_dir / "orchestrator.yaml").exists()


# ---------------------------------------------------------------------------
# The collect-only predictive gate (phase 34) left with the resonance rebuild (d72d667), and
# `agent.memory.predictive_gate` with it. The drive that tested its off-switch outlived both and
# stayed green only because `start` ran a root agent it could not load on a bare config (QA-16).
# The same agent file is now that fix's upgrade case: a key an earlier release removed.
# ---------------------------------------------------------------------------


def _capture_start_console(monkeypatch):
    """Capture start_cmd's console output — the summary line carries the warnings list
    (`... [predictive-gate: ...]`). Returns the growing list of printed strings."""
    import localharness.cli.start_cmd as _sc
    printed: list[str] = []
    monkeypatch.setattr(
        _sc.console, "print", lambda *a, **k: printed.append(" ".join(str(x) for x in a))
    )
    return printed


async def test_an_agent_file_with_a_removed_key_refuses_start(tmp_path, monkeypatch, capsys):
    """An agent yaml still carrying `memory.predictive_gate` stops `start` with its file and line,
    before any session store opens. It used to start with none of that file's settings."""
    import typer
    from localharness.cli.agent_cmd import _build_agent_yaml
    from localharness.cli.start_cmd import _start_async

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    data = _build_agent_yaml("orchestrator", "General-purpose assistant", None)
    data["memory"] = {"predictive_gate": {"enabled": False}}
    (agents_dir / "orchestrator.yaml").write_text(
        yaml.dump(data, default_flow_style=False), encoding="utf-8"
    )
    _stub_start_boundaries(tmp_path, monkeypatch)

    with pytest.raises(typer.Exit) as exc:
        await _start_async(None, False, False, str(tmp_path))

    assert exc.value.exit_code == 1
    err = " ".join(capsys.readouterr().err.split())
    assert str(agents_dir / "orchestrator.yaml") in err, err
    assert "memory.predictive_gate (line" in err, err
    assert not (tmp_path / "agents" / "orchestrator" / "memory.db").exists()





# ---------------------------------------------------------------------------
# Phase 35-02 (PGATE-01/02/03): PredictiveWriteGate wired LIVE into the REAL
# _start_async. The gate is constructed + opened beside PredictiveGate/UserSignals
# (config-gated on predictive_gate.enabled AND write_live), soft-degrades on its own
# try/except, and closes in ordered shutdown after user_signal_detector. These drives
# prove the LIVE write path end-to-end: a reliable tool failing surprisingly on the live
# bus produces a persisted sub-0.7 fact — reachability, not object existence.
# ---------------------------------------------------------------------------


async def _drive_reliable_tool_then_surprising_failure(self):
    """Six clean bash_exec calls build a reliable prior (error_rate 0, n=6 >= min_prior_n 5),
    then ONE failure of the SAME tool. PredictiveGate scores that as quadrant
    'surprising_failure' and publishes SurpriseScored onto the live bus; the wired
    PredictiveWriteGate consumes it and writes a gated fact. publish() awaits handlers inline,
    so every write lands before shutdown closes the store."""
    from localharness.core.events import Action, Observation
    sid = self._agent.current_session_id
    for i in range(6):
        await self._bus.publish(Action(
            agent_id="orchestrator", session_id=sid, action_type="tool_call",
            tool_call_id=f"ok-{i}", tool_name="bash_exec",
        ))
        await self._bus.publish(Observation(
            agent_id="orchestrator", session_id=sid, observation_type="tool_result",
            tool_call_id=f"ok-{i}", tool_name="bash_exec", output="ok",
        ))
    # the surprising failure: a normally-reliable tool errors (is_error=1 on a ~0 prior rate)
    await self._bus.publish(Action(
        agent_id="orchestrator", session_id=sid, action_type="tool_call",
        tool_call_id="boom", tool_name="bash_exec",
    ))
    await self._bus.publish(Observation(
        agent_id="orchestrator", session_id=sid, observation_type="tool_result",
        tool_call_id="boom", tool_name="bash_exec", error="unexpected failure", exit_code=1,
    ))


def _read_predgate_facts(tmp_path, agent="orchestrator"):
    """(key, confidence, source) of the facts the PredictiveWriteGate stat channel wrote
    (key predgate/surprising_failure/...) — read straight from the real memory.db."""
    import sqlite3
    db_path = tmp_path / "agents" / agent / "memory.db"
    assert db_path.exists(), f"memory.db not created at {db_path}"
    con = sqlite3.connect(str(db_path))
    try:
        return con.execute(
            "SELECT key, confidence, source FROM facts "
            "WHERE key LIKE 'predgate/surprising_failure/%'"
        ).fetchall()
    finally:
        con.close()








# ===========================================================================================
# #44: the capability probe never raises — it reports failures via CapabilityResult.probe_error,
# which _probe_llm ignored, so probe_ok was ALWAYS True. The "Cannot reach model" hard-fail, its
# retry and fallback were DEAD CODE: start proceeded against unserved models / dead endpoints and
# then MISATTRIBUTED the cause at the TokenCounter step ("exposes an exact tokenizer..."). These
# tests pin the fix: a real reachability probe_error aborts start BEFORE the memory store opens,
# with a cause-naming message; an "HTTP 400" probe_error (server rejects the tools param — reachable
# AND serving the model, detect_capabilities forces xml) still proceeds in xml mode.
# ===========================================================================================

def _cap_result(probe_error, *, tool_call_mode="xml", context_window=262_144, server_reached=None):
    from localharness.provider.client import CapabilityResult
    if server_reached is None:
        # Mirror client.py semantics: a clean probe or a 400 tools-rejection means the server
        # ANSWERED for this model; transport/404 strings mean nothing ever did.
        server_reached = probe_error is None or probe_error.startswith("HTTP 400")
    return CapabilityResult(
        tool_call_mode=tool_call_mode,
        context_window=context_window,
        supports_streaming=True,
        probe_duration_ms=0.0,
        probe_error=probe_error,
        server_reached=server_reached,
    )


def _capture_err_console(monkeypatch):
    """Capture start_cmd's err_console output — the reachability failure message lands there."""
    import localharness.cli.start_cmd as _sc
    printed: list[str] = []
    monkeypatch.setattr(
        _sc.err_console, "print", lambda *a, **k: printed.append(" ".join(str(x) for x in a))
    )
    return printed


def _stub_start_realprobe(tmp_path, monkeypatch, *, probe_error, available_models=None, **cap_kwargs):
    """Stub every boundary EXCEPT the probe: LLMClient.detect_capabilities returns a chosen
    CapabilityResult so the REAL _probe_llm logic runs (the code under test). Cold-start retries
    run instantly (asyncio.sleep no-op). TokenCounter/REPL/plugins are stubbed so a probe that
    PROCEEDS runs offline. cap_kwargs forwards to _cap_result (tool_call_mode/server_reached)."""
    lines = [
        "version: '1'",
        "provider:",
        "  provider_type: vllm",
        "  base_url: http://localhost:8000/v1",
        "  default_model: test-model",
        "  api_key: none",
    ]
    if available_models:
        lines.append("  available_models: [" + ", ".join(available_models) + "]")
    (tmp_path / "config.yaml").write_text("\n".join(lines) + "\n")

    async def fake_detect(self):
        return _cap_result(probe_error, **cap_kwargs)
    monkeypatch.setattr("localharness.provider.client.LLMClient.detect_capabilities", fake_detect)

    async def fast_sleep(*a, **k):
        return None
    monkeypatch.setattr("asyncio.sleep", fast_sleep)  # collapse the cold-start retry backoff

    class _StubTokenCounter:
        approximate = False

        def __init__(self, base_url=None, model=None, provider_type=None, offline=False, api_key=None):
            pass

        def count(self, text=""):
            return max(1, len(str(text)) // 4)

        def count_messages(self, messages, tools=None):
            return sum(self.count(m.get("content", "")) for m in messages)

        estimate_messages = count_messages
    monkeypatch.setattr("localharness.agent.context.TokenCounter", _StubTokenCounter)

    async def default_repl_run(self):
        return None
    monkeypatch.setattr("localharness.cli.repl.OrchestratorREPL.run", default_repl_run)

    monkeypatch.setattr("localharness.plugins.discovery.discover", lambda global_config_dir: [])


def _spy_store_open(monkeypatch):
    """Record every MemoryStore.open() (call-through). Empty list == the store never opened."""
    from localharness.memory.sqlite import MemoryStore
    calls: list = []
    real_open = MemoryStore.open

    async def spy_open(self):
        calls.append(self)
        return await real_open(self)
    monkeypatch.setattr(MemoryStore, "open", spy_open)
    return calls


# --- direct _probe_llm unit tests (the fix's core) -----------------------------------------

async def test_probe_llm_reports_reachability_failure(monkeypatch):
    """_probe_llm inspects CapabilityResult.probe_error: a connection error -> (False, None, None,
    err), surfacing the concrete cause for the caller's message (was dead — the except only ever
    saw a raise, and detect_capabilities never raises)."""
    from localharness.cli.start_cmd import _probe_llm

    async def fast_sleep(*a, **k):
        return None
    monkeypatch.setattr("asyncio.sleep", fast_sleep)

    class _LLM:
        async def detect_capabilities(self):
            return _cap_result("Connection error.")

    reachable, mode, window, err = await _probe_llm(_LLM(), max_retries=2, delay=0.0)
    assert reachable is False
    assert mode is None and window is None
    assert err == "Connection error."


async def test_probe_llm_unreachable_stops_outer_retries(monkeypatch):
    """#138: a definitively unreachable endpoint must not replay the probe cycle — the inner
    client probe already spent its attempts, so the outer retry loop breaks after one call
    instead of printing the identical conclusion three times over ~13s of backoff."""
    from localharness.cli.start_cmd import _probe_llm

    async def fast_sleep(*a, **k):
        return None
    monkeypatch.setattr("asyncio.sleep", fast_sleep)

    class _LLM:
        calls = 0

        async def detect_capabilities(self):
            type(self).calls += 1
            return _cap_result("Connection error.")

    reachable, mode, window, err = await _probe_llm(_LLM(), max_retries=3, delay=0.0)
    assert reachable is False and err == "Connection error."
    assert _LLM.calls == 1


async def test_probe_llm_http_400_is_reachable_xml():
    """An 'HTTP 400' probe_error is NOT a reachability failure: the server rejected the tools param
    but IS reachable and serving the model. _probe_llm returns reachable=True in xml mode — else
    every function-calling-less server would be wrongly blocked from starting."""
    from localharness.cli.start_cmd import _probe_llm

    class _LLM:
        async def detect_capabilities(self):
            return _cap_result("HTTP 400: tools not supported", tool_call_mode="xml", context_window=99_000)

    reachable, mode, window, err = await _probe_llm(_LLM())
    assert reachable is True
    assert mode == "xml"
    assert window == 99_000
    # Carried through as the degradation note for the startup summary, no longer swallowed.
    assert err == "HTTP 400: tools not supported"


async def test_probe_llm_clean_probe_succeeds():
    """A clean probe (probe_error=None) returns reachable=True with the probed mode + window."""
    from localharness.cli.start_cmd import _probe_llm

    class _LLM:
        async def detect_capabilities(self):
            return _cap_result(None, tool_call_mode="native", context_window=131_072)

    reachable, mode, window, err = await _probe_llm(_LLM())
    assert (reachable, mode, window, err) == (True, "native", 131_072, None)


async def test_probe_llm_inconclusive_native_is_reachable_no_outer_retry():
    """The shipped 0.12.0 regression: detect_capabilities returned its exhausted-inconclusive
    result and _probe_llm's gate — which only recognized None / 'HTTP 400' — read it as a DEAD
    ENDPOINT: re-probed 3x (the give-up block printed three times) and start then aborted with
    'cannot reach model' while the server was up and serving. server_reached gates now: reachable,
    probed mode carried, probe_error kept as the degradation note — and NO cold-start retry is
    burned on a server that answers."""
    from localharness.cli.start_cmd import _probe_llm

    calls = {"n": 0}

    class _LLM:
        async def detect_capabilities(self):
            calls["n"] += 1
            return _cap_result(
                "no tool call in probe response",
                tool_call_mode="native", context_window=131_072, server_reached=True,
            )

    reachable, mode, window, err = await _probe_llm(_LLM())
    assert (reachable, mode, window) == (True, "native", 131_072)
    assert err == "no tool call in probe response"
    assert calls["n"] == 1, "an answering server must not be re-probed by the cold-start loop"


# --- through the real _start_async: the hard-fail must fire BEFORE the store opens ----------

async def test_probe_connection_error_aborts_before_store(tmp_path, monkeypatch):
    """A connection-level probe_error (endpoint down) now aborts start BEFORE the memory store is
    constructed — the pre-resource hard-fail the dead code was supposed to be. The message names
    'unreachable' and points at doctor; it does NOT blame the tokenizer."""
    import typer
    from localharness.cli.start_cmd import _start_async

    _stub_start_realprobe(tmp_path, monkeypatch, probe_error="Connection error.")
    open_calls = _spy_store_open(monkeypatch)
    errs = _capture_err_console(monkeypatch)

    with pytest.raises(typer.Exit) as ei:
        await _start_async(None, False, False, str(tmp_path))
    assert ei.value.exit_code != 0
    assert open_calls == [], "start must abort at the probe, BEFORE opening the memory store (#44)"

    out = "\n".join(errs).lower()
    assert "unreachable" in out
    assert "doctor" in out
    assert "tokenizer" not in out, "a reachability failure must not be misattributed to the tokenizer"


# The harness's OWN unreachable text: for a local endpoint the inference gate's TCP pre-flight
# (provider/client.py _inference_gate) raises this BEFORE any openai call, so it — not openai's
# "Connection error." — is what a down local model server actually produces.
_TCP_PREFLIGHT_ERROR = (
    "inference endpoint 127.0.0.1:8081 unreachable (TCP connect failed) — not queueing a request "
    "that cannot succeed (is the model server up at http://localhost:8081/v1?)"
)


def test_classify_probe_failure_matches_the_harness_tcp_preflight():
    """#44's 'unreachable' branch was dead for the dominant real failure: the classifier only knew
    openai's vocabulary, and the harness's own pre-flight message contains none of those tokens."""
    from localharness.cli.start_cmd import _classify_probe_failure

    assert _classify_probe_failure(_TCP_PREFLIGHT_ERROR) == "unreachable"
    assert _classify_probe_failure("Connection error.") == "unreachable"  # openai's, still
    assert _classify_probe_failure(
        "Error code: 404 - {'error': {'message': 'The model `m` does not exist.'}}"
    ) == "unserved", "a served 404 body proves the port is up — never 'unreachable'"


async def test_start_names_the_endpoint_when_the_tcp_preflight_fails(tmp_path, monkeypatch):
    """End-to-end: with the local model server down, the headline must point at the ENDPOINT, not
    blame the model name (which sent users hunting for a typo in `model:` instead of starting vLLM)."""
    import typer
    from localharness.cli.start_cmd import _start_async

    _stub_start_realprobe(tmp_path, monkeypatch, probe_error=_TCP_PREFLIGHT_ERROR)
    errs = _capture_err_console(monkeypatch)

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))

    msg = "\n".join(errs)
    assert "endpoint unreachable" in msg
    assert "cannot reach model" not in msg, "the generic fallback must not fire for a dead endpoint"


async def test_probe_model_not_served_aborts_and_names_model(tmp_path, monkeypatch):
    """A 404 'model does not exist' probe_error aborts before the store and names the concrete
    cause (the unserved model) + points at `localharness model` / `localharness doctor`, with a
    best-effort list of the configured models."""
    import typer
    from localharness.cli.start_cmd import _start_async

    _stub_start_realprobe(
        tmp_path, monkeypatch,
        probe_error="Error code: 404 - {'error': {'message': 'The model `test-model` does not exist.'}}",
        available_models=["served-a", "served-b"],
    )
    open_calls = _spy_store_open(monkeypatch)
    errs = _capture_err_console(monkeypatch)

    with pytest.raises(typer.Exit) as ei:
        await _start_async(None, False, False, str(tmp_path))
    assert ei.value.exit_code != 0
    assert open_calls == [], "an unserved model must abort BEFORE the store opens (#44)"

    out = "\n".join(errs)
    assert "test-model" in out
    assert "not served" in out.lower()
    assert "localharness model" in out and "localharness doctor" in out
    assert "served-a" in out, "the message should hint the configured/served models"


async def test_probe_http_400_proceeds_in_xml_mode(tmp_path, monkeypatch):
    """The critical regression guard: an 'HTTP 400' probe_error means the server rejected the tools
    param but IS reachable and serving the model (detect_capabilities forces xml). Start must PROCEED
    — open the store, write a session row — not hard-fail. Only real reachability errors abort."""
    from localharness.cli.start_cmd import _start_async

    _stub_start_realprobe(tmp_path, monkeypatch, probe_error="HTTP 400: tools param not supported")

    await _start_async(None, False, False, str(tmp_path))  # must NOT raise

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1 and rows[0][3] == "complete", \
        "a 400 tools-rejection is reachable + served — start proceeds in xml, does not hard-fail"


async def test_probe_inconclusive_proceeds_native_with_visible_warning(tmp_path, monkeypatch):
    """End-to-end pin of the shipped 0.12.0 bug: an exhausted-inconclusive probe (server answers,
    no tool call ever observed — the live DeepSeek-V4-Flash/llama.cpp KV-cache flap) must START,
    in native mode, and say so in the startup summary — not die on a fabricated 'cannot reach
    model' after announcing a fallback it then discarded."""
    import localharness.cli.start_cmd as _sc
    from localharness.cli.start_cmd import _start_async

    _stub_start_realprobe(
        tmp_path, monkeypatch,
        probe_error="no tool call in probe response",
        tool_call_mode="native", server_reached=True,
    )
    printed: list[str] = []
    monkeypatch.setattr(
        _sc.console, "print", lambda *a, **k: printed.append(" ".join(str(x) for x in a))
    )

    await _start_async(None, False, False, str(tmp_path))  # must NOT raise

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1 and rows[0][3] == "complete", \
        "an answering server is reachable — inconclusive capability must not block start"
    out = "\n".join(printed)
    assert "probe inconclusive" in out and "--jinja" in out, \
        f"the degraded mode decision must be visible in the startup summary, got: {out!r}"


# ===========================================================================================
# #43: ANY hard startup failure AFTER MemoryStore.open() must close the store (and every
# component opened in the resource window) and exit NON-ZERO — never leak aiosqlite's NON-DAEMON
# worker thread, which parks in tx.get() and hangs interpreter shutdown (threading._shutdown
# joins it) forever. The only teardown that closed the store used to wrap repl.run() alone, so a
# fail in the ~190-line window between open() and repl.run() (today: the TokenCounter fail-loud)
# skipped it entirely. Two proofs: an in-process spy that the widened finally closes every opened
# store, and a subprocess that the PROCESS actually exits (the reported symptom).
# ===========================================================================================

async def test_hard_fail_in_resource_window_closes_store(tmp_path, monkeypatch):
    """Structural proof: force the TokenCounter fail-loud (constructed AFTER the store opens) and
    assert _start_async exits NON-ZERO and the widened finally closed EVERY store it opened.
    Hang-safe: the test's own finally reaps any store a regression leaves open, so a RED run can't
    wedge the suite on the leaked non-daemon aiosqlite thread."""
    import typer
    from localharness.cli.start_cmd import _start_async
    from localharness.memory.sqlite import MemoryStore

    _stub_start_boundaries(tmp_path, monkeypatch)  # probe OK -> we reach the resource window

    class _BoomTokenCounter:
        def __init__(self, *a, **k):
            raise RuntimeError("no exact tokenizer served at the endpoint")
    monkeypatch.setattr("localharness.agent.context.TokenCounter", _BoomTokenCounter)

    opened: list = []
    closed: list = []
    real_open, real_close = MemoryStore.open, MemoryStore.close

    async def spy_open(self):
        opened.append(self)
        return await real_open(self)

    async def spy_close(self):
        closed.append(self)
        return await real_close(self)

    monkeypatch.setattr(MemoryStore, "open", spy_open)
    monkeypatch.setattr(MemoryStore, "close", spy_close)

    try:
        with pytest.raises(typer.Exit) as ei:
            await _start_async(None, False, False, str(tmp_path))
        assert ei.value.exit_code != 0, "a hard window failure must exit non-zero"
        assert opened, "the store must have opened (else the window under test was never entered)"
        assert closed == opened, "the widened finally must close EVERY store opened in the window (#43)"
    finally:
        for s in opened:
            if s not in closed:
                await real_close(s)  # hang-safety on a RED run: reap the leaked worker thread


async def test_start_on_a_silent_server_says_so_and_exits(tmp_path, monkeypatch):
    import typer
    from localharness.cli.start_cmd import _start_async
    from localharness.provider.client import ProviderUnansweredError

    _stub_start_boundaries(tmp_path, monkeypatch)
    printed = _capture_err_console(monkeypatch)
    sentence = "The model server at http://localhost:11434/tokenize accepted the request and did not answer"

    class _SilentTokenCounter:
        def __init__(self, *a, **k):
            raise ProviderUnansweredError(sentence)
    monkeypatch.setattr("localharness.agent.context.TokenCounter", _SilentTokenCounter)

    with pytest.raises(typer.Exit) as ei:
        await _start_async(None, False, False, str(tmp_path))

    out = "\n".join(printed)
    assert ei.value.exit_code == 1
    assert sentence in out and "Error:" in out
    assert "exposes an exact tokenizer" not in out and "localharness doctor" not in out


async def test_ordered_shutdown_closes_every_llm_client_it_opened(tmp_path, monkeypatch):
    """#154: the ordered shutdown closed MCP, the gates and the store but never the LLM client —
    so every session leaked its httpx pool, and the startup capability probe leaked a second one.
    Spied at both ends: every LLMClient this drive CONSTRUCTS must be aclose()'d before it exits."""
    from localharness.cli.start_cmd import _start_async
    from localharness.provider.client import LLMClient

    _stub_start_boundaries(tmp_path, monkeypatch)

    built: list = []
    closed: list = []
    real_init, real_aclose = LLMClient.__init__, LLMClient.aclose

    def spy_init(self, *a, **kw):
        built.append(self)
        return real_init(self, *a, **kw)

    async def spy_aclose(self):
        closed.append(self)
        return await real_aclose(self)

    monkeypatch.setattr(LLMClient, "__init__", spy_init)
    monkeypatch.setattr(LLMClient, "aclose", spy_aclose)

    await _start_async(None, False, False, str(tmp_path))

    assert built, "no LLM client was built — the drive never reached the window under test"
    assert [c for c in built if c not in closed] == [], "a session leaked an LLM client's pool"


def test_hard_fail_in_resource_window_process_exits_not_hangs(tmp_path):
    """The reported symptom, faithfully: a hard startup failure after MemoryStore.open() must let
    the PROCESS exit (promptly + non-zero) instead of hanging forever on aiosqlite's non-daemon
    worker thread at interpreter shutdown. Run in a subprocess under a hard timeout so a RED (hang)
    surfaces as a clean test failure, never a wedged suite."""
    import subprocess
    import sys
    import textwrap

    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: ollama\n"
        "  base_url: http://localhost:11434/v1\n"
        "  default_model: test-model\n"
        "  api_key: none\n"
    )
    marker = tmp_path / "store_closed.marker"
    driver = tmp_path / "drive_43.py"
    driver.write_text(textwrap.dedent(f"""
        import asyncio, sys
        import typer
        import localharness.cli.start_cmd as sc
        import localharness.cli.start_serving
        import localharness.agent.context as ctx
        import localharness.memory.sqlite as sq

        async def fake_probe(llm, max_retries=3, delay=2.0):
            return (True, "native", 262_144, None)   # 4-tuple: (reachable, mode, window, probe_error)
        sc._probe_llm = fake_probe

        class BoomTokenCounter:  # the fail-loud lives right after MemoryStore.open()
            def __init__(self, *a, **k):
                raise RuntimeError("no exact tokenizer served")
        ctx.TokenCounter = BoomTokenCounter

        _real_close = sq.MemoryStore.close
        async def spy_close(self):
            open({str(marker)!r}, "w").write("closed")
            return await _real_close(self)
        sq.MemoryStore.close = spy_close

        try:
            asyncio.run(sc._start_async(None, False, False, {str(tmp_path)!r}))
        except typer.Exit as e:
            sys.exit(e.exit_code or 1)
    """))

    try:
        proc = subprocess.run(
            [sys.executable, str(driver)],
            capture_output=True, text=True, timeout=15,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("start hung after MemoryStore.open() — #43 regression (leaked non-daemon aiosqlite thread)")

    assert proc.returncode != 0, f"a hard startup failure must exit non-zero (stderr: {proc.stderr})"
    assert marker.exists(), "the store must be closed during the failing shutdown (#43 finally coverage)"


# ---------------------------------------------------------------------------
# #58: post-deploy live registration — the AgentTool advertisement invariant
# ---------------------------------------------------------------------------

def test_agent_tool_advertises_shared_list_mutations():
    """AgentTool advertises the iterable it was built with, so a name added later is in the next description."""
    from localharness.tools.builtin.agent_tool import AgentTool

    async def _noop(*a, **k):
        return ""

    names = ["explore", "web-researcher"]
    tool = AgentTool(agent_runner=_noop, available_agents=names)
    assert "hn-monitor" not in tool.info().description
    names.append("hn-monitor")
    assert "hn-monitor" in tool.info().description


# ---------------------------------------------------------------------------
# 0.11 Phase A: autostart liveness-by-name fix — the docker autostart pre-check must
# read the CONTAINER (docker_container_running), not the docker-run CLIENT pidfile pid.
# The autostart path had no test today; this pins the decision seam it turns on.
# ---------------------------------------------------------------------------

def _mss(**over):
    from localharness.config.models import ManagedServerConfig

    kw = dict(launch="docker", docker_image="img:tag", model="m", port=8000)
    kw.update(over)
    return ManagedServerConfig(**kw)


def test_managed_server_running_docker_uses_container_not_pidfile(monkeypatch):
    """DOCKER mode consults docker_container_running(DOCKER_CONTAINER_NAME) and NEVER
    server_pid — the pidfile holds the sig-proxy client pid, not the container (the bug fixed).
    Now routed through the lifecycle strategy, which owns that rule."""
    from localharness.provider import lifecycle
    from localharness.cli.start_cmd import _managed_server_running

    def _boom(*a, **k):
        raise AssertionError("docker mode must not consult the pidfile via server_pid()")

    monkeypatch.setattr(lifecycle.server, "server_pid", _boom)
    monkeypatch.setattr(lifecycle.server, "docker_container_running", lambda name: True)
    srv = _mss()
    strategy = lifecycle.strategy_for(srv)
    assert _managed_server_running(strategy, srv, Path("/cfg")) is True

    monkeypatch.setattr(lifecycle.server, "docker_container_running", lambda name: False)
    assert _managed_server_running(strategy, srv, Path("/cfg")) is False


def test_managed_server_running_binary_uses_server_pid(monkeypatch):
    """BINARY mode keeps server_pid (there the pidfile pid IS the vLLM process): a live pid ->
    running, a cleared pidfile (None) -> not running. docker container liveness untouched —
    proving binary behavior is byte-for-byte the pre-fix behavior."""
    from localharness.provider import lifecycle
    from localharness.cli.start_cmd import _managed_server_running

    def _boom(*a, **k):
        raise AssertionError("binary mode must not use docker container liveness")

    monkeypatch.setattr(lifecycle.server, "docker_container_running", _boom)
    monkeypatch.setattr(lifecycle.server, "server_pid", lambda config_dir: 4321)
    srv = _mss(launch="binary", binary="/usr/bin/vllm", docker_image=None)
    strategy = lifecycle.strategy_for(srv)
    assert _managed_server_running(strategy, srv, Path("/cfg")) is True

    monkeypatch.setattr(lifecycle.server, "server_pid", lambda config_dir: None)
    assert _managed_server_running(strategy, srv, Path("/cfg")) is False


def test_managed_server_running_lmstudio_is_endpoint_based_not_pidfile(monkeypatch):
    """runtime: lmstudio owns NO pidfile (LmsStrategy never touches server.py's primitives), so
    the old launch-only branch fell through to server_pid() and read False for a server that WAS
    up — start then called activate, whose pre-existing-server fail-fast raised. Liveness here is
    the endpoint probe LmsStrategy already implements."""
    import httpx

    from localharness.provider import lifecycle
    from localharness.cli.start_cmd import _managed_server_running

    def _boom(*a, **k):
        raise AssertionError("lmstudio liveness must never consult the shared pidfile")

    monkeypatch.setattr(lifecycle.server, "server_pid", _boom)
    srv = _mss(runtime="lmstudio", launch="binary", docker_image=None,
               binary="/x/lms", model="qwen2.5-0.5b-instruct", port=1234)
    strategy = lifecycle.strategy_for(srv)

    monkeypatch.setattr(httpx, "get", lambda url, **k: httpx.Response(200))
    assert _managed_server_running(strategy, srv, Path("/cfg")) is True

    def _refused(url, **k):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", _refused)
    assert _managed_server_running(strategy, srv, Path("/cfg")) is False


@pytest.mark.parametrize(
    "served, fragment",
    [
        (512, "the harness needs at least"),          # bound < MIN_CONFIGURABLE_CONTEXT_TOKENS branch (#145: the
                                     # bound is now the served window, so only a sub-1_000 server
                                     # is unrunnable — 4_500 is tight but legal)
        (8_192, "max_context_tokens"),  # config-exceeds-served branch
    ],
)
async def test_window_guard_errors_name_the_model(tmp_path, monkeypatch, served, fragment):
    """#128: both window-guard aborts printed windows but never WHICH model they describe —
    unusable when several models are configured and inheritance/--model picked the resolved one.
    The resolved model name is already in scope; it must appear in both messages."""
    import io

    import typer
    from rich.console import Console

    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: llamacpp\n"
        "  base_url: http://127.0.0.1:9/v1\n"   # the discard port: a live :8080 would rename the model
        "  default_model: guard-probe-model\n"
        "  api_key: none\n"
        "org:\n"
        "  context:\n"
        "    max_context_tokens: 120000\n"   # pinned: the factory default would auto-fit instead
    )

    async def _probe(llm, max_retries=3, delay=2.0):
        return (True, "native", None, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe)
    monkeypatch.setattr(
        "localharness.agent.context.probe_window",
        lambda base_url, model, provider_type=None, **kw: WindowProbe(served, None),
    )
    # A wide capture console: rich's 80-col default would wrap the name mid-assertion.
    buf = io.StringIO()
    monkeypatch.setattr(
        "localharness.cli.start_cmd.err_console", Console(file=buf, width=200, no_color=True)
    )

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))

    out = buf.getvalue()
    assert fragment in out, out
    assert "guard-probe-model" in out, out


def _pinned_window_config(tmp_path, *, overrides_block: str) -> None:
    """A start whose GLOBAL budget (120000) cannot fit the served 16384 window — so the guard
    aborts unless a per-model pin gives this model a budget that does fit."""
    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: llamacpp\n"
        "  base_url: http://127.0.0.1:9/v1\n"   # the discard port: a live :8080 would rename the model
        "  default_model: pinned-model\n"
        "  api_key: none\n"
        "org:\n"
        "  context:\n"
        "    max_context_tokens: 120000\n"
        + overrides_block
    )


async def test_start_guard_honors_a_per_model_context_pin(tmp_path, monkeypatch):
    """#132: one global budget cannot be right across models with different windows. An exact
    per-model pin is consulted by the window guard AND becomes the budget the session runs on —
    the same config aborts without it."""
    from localharness.cli.start_cmd import _start_async

    budgets: list[int] = []

    async def _capture(self):
        budgets.append(self._agent._ctx.max_context_tokens)
        return None

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=_capture)
    _pinned_window_config(
        tmp_path,
        overrides_block="    model_context_overrides:\n      pinned-model: 8000\n",
    )

    async def _probe(llm, max_retries=3, delay=2.0):
        return (True, "native", None, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe)
    monkeypatch.setattr(
        "localharness.agent.context.probe_window",
        lambda base_url, model, provider_type=None, **kw: WindowProbe(16_384, None),
    )

    await _start_async(None, False, False, str(tmp_path))   # must NOT raise

    # End-to-end: the pin is not just guard arithmetic — it reached the live ContextManager.
    assert budgets == [8000]


async def test_start_guard_without_a_matching_pin_is_unchanged(tmp_path, monkeypatch):
    """#132 control: no map (and a map naming a DIFFERENT model) leaves the scalar in charge —
    the identical setup still aborts, so the pin is the only thing that changed the outcome."""
    import typer

    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    _pinned_window_config(
        tmp_path,
        overrides_block="    model_context_overrides:\n      some-other-model: 8000\n",
    )

    async def _probe(llm, max_retries=3, delay=2.0):
        return (True, "native", None, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe)
    monkeypatch.setattr(
        "localharness.agent.context.probe_window",
        lambda base_url, model, provider_type=None, **kw: WindowProbe(16_384, None),
    )

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))


async def test_start_confirms_an_active_context_pin_on_the_happy_path(tmp_path, monkeypatch):
    """#137: a pin that silently applies is indistinguishable from a pin that never matched.
    The only pin feedback shipped in 0.12.4 fired on a /model swap — unreachable on a
    single-model server — so the happy path said NOTHING about the budget it ran on."""
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    _pinned_window_config(
        tmp_path,
        overrides_block="    model_context_overrides:\n      pinned-model: 8000\n",
    )
    printed = _capture_start_console(monkeypatch)

    async def _probe(llm, max_retries=3, delay=2.0):
        return (True, "native", None, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe)
    monkeypatch.setattr(
        "localharness.agent.context.probe_window",
        lambda base_url, model, provider_type=None, **kw: WindowProbe(16_384, None),
    )

    await _start_async(None, False, False, str(tmp_path))

    joined = "\n".join(printed)
    assert "Context budget pinned for pinned-model: 8,000 tokens" in joined


async def test_start_without_a_matching_pin_prints_nothing_about_pins(tmp_path, monkeypatch):
    """#137 control: an unmatched map is silent — the confirmation line must only appear when a
    pin actually governs this session. The served window here comfortably holds the scalar, so
    the run reaches the same happy path as the test above."""
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    _pinned_window_config(
        tmp_path,
        overrides_block="    model_context_overrides:\n      some-other-model: 8000\n",
    )
    printed = _capture_start_console(monkeypatch)

    async def _probe(llm, max_retries=3, delay=2.0):
        return (True, "native", None, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe)
    monkeypatch.setattr(
        "localharness.agent.context.probe_window",
        lambda base_url, model, provider_type=None, **kw: WindowProbe(262_144, None),
    )

    await _start_async(None, False, False, str(tmp_path))

    assert "pinned" not in "\n".join(printed).lower()


async def test_start_guard_error_names_the_pin_that_actually_governs(tmp_path, monkeypatch):
    """#137: when the over-ceiling number came from a PIN, the abort must name the setting that
    would actually fix it. 'Set context.max_context_tokens ≤ N' sends a pinned user round a loop
    that changes nothing — the pin still outranks the scalar on the next start."""
    import typer

    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    _pinned_window_config(
        tmp_path,
        overrides_block="    model_context_overrides:\n      pinned-model: 100000\n",
    )
    errs = _capture_err_console(monkeypatch)

    async def _probe(llm, max_retries=3, delay=2.0):
        return (True, "native", None, None)
    monkeypatch.setattr("localharness.cli.start_cmd._probe_llm", _probe)
    monkeypatch.setattr(
        "localharness.agent.context.probe_window",
        lambda base_url, model, provider_type=None, **kw: WindowProbe(16_384, None),
    )

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path))

    joined = "\n".join(errs)
    assert "model_context_overrides['pinned-model']" in joined


# ===========================================================================================
# --model / --list-models: session-only model selection on `start` (PR #146). --model is
# restricted to a model ALREADY being served — freely on an attach-only provider (Ollama/LM
# Studio, several models resident at once), but a harness-managed single-model server
# (llama.cpp/vLLM) refuses to hot-switch (never auto-restarts) and points at the two
# mechanisms that DO: `localharness model <name>` (persist + restart) and the REPL `/model`
# command (live restart). --list-models is a read-only, config-only path with no side effects.
# ===========================================================================================

def _fake_live_models(models, reachable=True):
    return lambda *a, **k: (list(models), reachable)


async def test_model_override_accepts_served_model(tmp_path, monkeypatch):
    """--model picks a model already live-served: the session proceeds using it, and — the
    PR's core guarantee — config.yaml is never touched (session-only, unlike `localharness
    model`'s persisted switch)."""
    from localharness.cli import model_ops
    from localharness.cli.start_cmd import _start_async
    from localharness.provider.client import LLMClient

    _stub_start_boundaries(tmp_path, monkeypatch)  # ollama, attach-only, default_model=test-model
    monkeypatch.setattr(
        model_ops, "list_live_models",
        _fake_live_models(["test-model", "alt-model"]), raising=False,
    )

    seen: list = []
    real_init = LLMClient.__init__

    def spy_init(self, config, *a, **k):
        seen.append(config)
        return real_init(self, config, *a, **k)
    monkeypatch.setattr(LLMClient, "__init__", spy_init)

    await _start_async(None, False, False, str(tmp_path), model_override="alt-model")

    live = [c for c in seen if c.provider_type]  # the session client, not the bare probe client
    assert live, "no LLMClient was built with the provider type"
    assert all(c.model == "alt-model" for c in live), [c.model for c in live]
    # session-only: --model must never touch provider.default_model on disk (unlike
    # `localharness model <name>`'s persisted switch). The deny-defaults auto-migration may
    # still legitimately rewrite the permissions block, so assert on the provider fields
    # specifically rather than byte-for-byte file equality.
    config_after = (tmp_path / "config.yaml").read_text()
    assert "default_model: test-model" in config_after
    assert "alt-model" not in config_after, \
        "--model must be session-only — the override must never be written to config.yaml"


async def test_model_override_attach_only_free_pick(tmp_path, monkeypatch):
    """An attach-only provider (Ollama/LM Studio — no harness-managed server) can pick ANY
    live-served model freely, even one that differs from the configured default."""
    from localharness.cli import model_ops
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    monkeypatch.setattr(
        model_ops, "list_live_models",
        _fake_live_models(["test-model", "second-model", "third-model"]), raising=False,
    )

    await _start_async(None, False, False, str(tmp_path), model_override="third-model")

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1 and rows[0][3] == "complete"


async def test_model_override_rejects_unserved_on_managed_server(tmp_path, monkeypatch):
    """The PR's main safety behavior: a harness-managed single-model server (llama.cpp/vLLM)
    serves exactly one checkpoint — --model must refuse to switch it (never auto-restart) and
    the error must hint at the two mechanisms that DO switch it."""
    import typer
    from localharness.cli import model_ops
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: llamacpp\n"
        "  base_url: http://localhost:8080/v1\n"
        "  default_model: test-model\n"
        "  api_key: none\n"
        "server:\n"
        "  runtime: llamacpp\n"
        "  launch: binary\n"
        "  binary: /x/llama-server\n"
        "  model: test-model\n"
    )
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live_models(["test-model"]), raising=False,
    )
    errs = _capture_err_console(monkeypatch)

    with pytest.raises(typer.Exit) as ei:
        await _start_async(None, False, False, str(tmp_path), model_override="other-model")
    assert ei.value.exit_code != 0

    out = "\n".join(errs)
    assert "other-model" in out and "not currently" in out
    assert "harness-managed single-model server" in out
    assert "localharness model" in out and "/model" in out


async def test_model_override_falls_back_to_configured_when_unreachable(tmp_path, monkeypatch):
    """When the live probe can't reach the endpoint, --model falls back to the CONFIGURED
    (available_models) list rather than failing outright — it only hard-errors when the
    requested model is in neither list."""
    from localharness.cli import model_ops
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    (tmp_path / "config.yaml").write_text(
        "version: '1'\n"
        "provider:\n"
        "  provider_type: ollama\n"
        "  base_url: http://localhost:11434/v1\n"
        "  default_model: test-model\n"
        "  api_key: none\n"
        "  available_models: [test-model, configured-only-model]\n"
    )
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live_models([], reachable=False), raising=False,
    )

    await _start_async(
        None, False, False, str(tmp_path), model_override="configured-only-model"
    )  # must NOT raise — the requested model is in the configured fallback list

    rows = _read_sessions(tmp_path)
    assert len(rows) == 1 and rows[0][3] == "complete"


async def test_model_override_unreachable_and_unconfigured_still_errors(tmp_path, monkeypatch):
    """The fallback above is not a blanket pass — unreachable AND not even configured must
    still hard-error (never silently start against a model nobody named)."""
    import typer
    from localharness.cli import model_ops
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live_models([], reachable=False), raising=False,
    )

    with pytest.raises(typer.Exit):
        await _start_async(None, False, False, str(tmp_path), model_override="ghost-model")


def _write_provider_only_config(tmp_path, *, available_models=None):
    lines = [
        "version: '1'",
        "provider:",
        "  provider_type: ollama",
        "  base_url: http://localhost:11434/v1",
        "  default_model: test-model",
        "  api_key: none",
    ]
    if available_models is not None:
        lines.append("  available_models: [" + ", ".join(available_models) + "]")
    (tmp_path / "config.yaml").write_text("\n".join(lines) + "\n")


async def test_list_models_reachable_shows_active_marker(tmp_path, monkeypatch):
    """Reachable state: live models print with '(serving)', and the configured default is
    marked [active]."""
    import typer
    from localharness.cli import model_ops
    from localharness.cli.start_cmd import _start_async

    _write_provider_only_config(tmp_path)
    monkeypatch.setattr(
        model_ops, "list_live_models",
        _fake_live_models(["test-model", "alt-model"]), raising=False,
    )
    printed = _capture_start_console(monkeypatch)

    with pytest.raises(typer.Exit) as ei:
        await _start_async(None, False, False, str(tmp_path), list_models=True)
    assert ei.value.exit_code == 0

    out = "\n".join(printed)
    assert "test-model" in out and "[active]" in out
    assert "alt-model" in out and "(serving)" in out


async def test_list_models_unreachable_errors(tmp_path, monkeypatch):
    """Unreachable state with nothing configured either: a clear error, exit 2 — never a bare
    empty list that looks like a legitimate zero-model server."""
    import typer
    from localharness.cli import model_ops
    from localharness.cli.start_cmd import _start_async

    _write_provider_only_config(tmp_path)
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live_models([], reachable=False), raising=False,
    )
    errs = _capture_err_console(monkeypatch)

    with pytest.raises(typer.Exit) as ei:
        await _start_async(None, False, False, str(tmp_path), list_models=True)
    assert ei.value.exit_code == 2

    out = "\n".join(errs)
    assert "could not reach" in out.lower()


async def test_list_models_nothing_live_shows_none(tmp_path, monkeypatch):
    """Reachable but zero models being served AND none configured: a plain '(none)', not an
    error — the server answered, it just isn't serving anything right now."""
    import typer
    from localharness.cli import model_ops
    from localharness.cli.start_cmd import _start_async

    _write_provider_only_config(tmp_path)
    monkeypatch.setattr(
        model_ops, "list_live_models", _fake_live_models([], reachable=True), raising=False,
    )
    printed = _capture_start_console(monkeypatch)

    with pytest.raises(typer.Exit) as ei:
        await _start_async(None, False, False, str(tmp_path), list_models=True)
    assert ei.value.exit_code == 0

    out = "\n".join(printed)
    assert "(none)" in out


# --------------------------------------------------------------------------- #
# Markup guards: `start` prints PATHS, and a path is data (see test_cli_markup_guards.py).
# Both shapes in one fixture name: `[old]` is silently deleted, `[/red]` raises MarkupError.
# --------------------------------------------------------------------------- #
_HOSTILE = "[old] [/red]proj"


def _real_consoles(monkeypatch):
    """Swap start_cmd's consoles for REAL rich Consoles writing to a buffer.

    `_capture_err_console` replaces `print` itself, so nothing is ever handed to the markup
    parser and a MarkupError could not surface. These tests need the actual render.
    """
    import io

    from rich.console import Console

    import localharness.cli.start_cmd as _sc
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(_sc, "console", Console(file=out, width=400))
    monkeypatch.setattr(_sc, "err_console", Console(file=err, width=400))
    return out, err


async def test_start_skip_warning_survives_a_markup_named_agent_file(tmp_path, monkeypatch):
    """start's copy of the discover_agents warning was the unescaped twin of agent_cmd's.

    A project folder legally named `[/red]proj` turned the one message whose job is naming the
    broken file into a MarkupError — the skip warning killed the session instead of reporting it.
    """
    from localharness.cli.start_cmd import _start_async

    hostile = tmp_path / _HOSTILE
    hostile.mkdir(parents=True)  # `[/red]` splits into two segments; the path STRING is the fixture
    _stub_start_boundaries(hostile, monkeypatch)
    out, err = _real_consoles(monkeypatch)

    _write_agent(hostile / "agents", "good")
    (hostile / "agents" / "orchestrator.yaml").write_text(
        "name: orchestrator\nrole: broken\ntools:\n   builtin:\n  - bash\n"
    )

    await _start_async(None, False, False, str(hostile))

    assert str(hostile / "agents" / "orchestrator.yaml") in err.getvalue(), err.getvalue()


async def test_start_verbose_banner_names_the_memory_db_it_opened(tmp_path, monkeypatch):
    """The verbose banner prints the agent's memory.db path — under a markup-named project it
    crashed the whole start AFTER the session was already wired."""
    from localharness.cli.start_cmd import _start_async

    hostile = tmp_path / _HOSTILE
    hostile.mkdir(parents=True)  # `[/red]` splits into two segments; the path STRING is the fixture
    _stub_start_boundaries(hostile, monkeypatch)
    out, err = _real_consoles(monkeypatch)

    _write_agent(hostile / "agents", "good")

    await _start_async(None, True, False, str(hostile))

    assert str(hostile / "agents" / "good" / "memory.db") in out.getvalue(), out.getvalue()


# --------------------------------------------------------------------------- #
# Entity colors (cli/theme.py): the startup summary and the --subagents roster paint
# entities by TYPE instead of arriving as one undifferentiated block. Palette itself is
# covered in test_cli_theme.py; these are the two consumers in start.
# --------------------------------------------------------------------------- #
def _render_start(renderable) -> str:
    import io as _io

    from rich.console import Console as _Console

    buf = _io.StringIO()
    _Console(file=buf, width=200, no_color=True).print(renderable)
    return buf.getvalue()


def test_roster_names_carry_the_agent_entity_style():
    from localharness.cli.start_cmd import _agent_roster_table
    from localharness.cli.theme import ENTITY_STYLES

    table = _agent_roster_table([{"name": "orchestrator", "role": "root"}])
    name_cell = list(table.columns[1].cells)[0]

    assert name_cell.style == ENTITY_STYLES["agent"], name_cell
    assert "orchestrator" in _render_start(table)


def test_roster_renders_a_markup_named_agent_literally():
    """A Table renders str cells THROUGH the markup parser, so the old add_row(name) ate
    `[old]` and would have raised MarkupError on `[/red]`. Text cells are literal."""
    from localharness.cli.start_cmd import _agent_roster_table

    out = _render_start(_agent_roster_table([{"name": _HOSTILE, "role": "legacy"}]))

    assert _HOSTILE in out, out


def test_roster_survives_an_agent_entry_with_no_name_or_role():
    from localharness.cli.start_cmd import _agent_roster_table

    assert "1" in _render_start(_agent_roster_table([{}]))


async def test_startup_summary_actually_prints_its_warnings(tmp_path, monkeypatch):
    """Regression: warnings were appended as `[hooks: boom]` into an UNESCAPED print, so
    Rich read the bracket group as a tag and deleted it. Every degraded startup — memory
    fallen back to in-memory, a hook that failed to load — printed a clean summary and
    reported nothing at all."""
    from localharness.cli.start_cmd import _start_async

    class _BoomHooks:
        def __init__(self, *a, **k):
            raise RuntimeError("boom")

    monkeypatch.setattr("localharness.tools.hooks.HookSystem", _BoomHooks)
    _stub_start_boundaries(tmp_path, monkeypatch)
    out, _ = _real_consoles(monkeypatch)
    _write_agent(tmp_path / "agents", "good")

    await _start_async(None, False, False, str(tmp_path))

    assert "hooks: boom" in out.getvalue(), out.getvalue()


async def test_startup_summary_counts_are_entity_colored(tmp_path, monkeypatch):
    """The agent count wears the runtime hue, so `start` no longer hands back a flat line."""
    from localharness.cli.start_cmd import _start_async
    from localharness.cli.theme import ENTITY_STYLES

    _stub_start_boundaries(tmp_path, monkeypatch)
    _write_agent(tmp_path / "agents", "good")

    import io as _io

    from rich.console import Console as _Console

    import localharness.cli.start_cmd as _sc
    buf = _io.StringIO()
    monkeypatch.setattr(_sc, "console", _Console(
        file=buf, width=400, force_terminal=True, color_system="truecolor"))
    monkeypatch.setattr(_sc, "err_console", _Console(file=_io.StringIO(), width=400))

    await _start_async(None, False, False, str(tmp_path))

    rgb = ";".join(str(int(ENTITY_STYLES["agent"][i:i + 2], 16)) for i in (1, 3, 5))
    assert rgb in buf.getvalue(), buf.getvalue()[-600:]


@pytest.mark.usefixtures("default_sigint")
@pytest.mark.parametrize("mid_turn", [False, True], ids=["idle", "mid_turn"])
def test_an_external_sigint_against_the_live_box_ends_the_session_as_complete(tmp_path, monkeypatch, mid_turn):
    import os
    import signal
    from io import StringIO

    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from rich.console import Console

    from localharness.channels.terminal import TERMINAL_THEME
    from localharness.cli.repl import OrchestratorREPL
    from localharness.cli.start_cmd import _start_async

    turn_started = asyncio.Event()

    async def run_turn(self, *_a, **_k):
        turn_started.set()
        await asyncio.sleep(100)

    monkeypatch.setattr("localharness.agent.loop.AgentLoop.run_turn", run_turn)

    async def box_run(self):
        ch = self._channel
        ch._console, ch._err_console = (
            Console(file=StringIO(), force_terminal=True, width=120, theme=TERMINAL_THEME, highlight=False)
            for _ in range(2)
        )
        self._exit_grace_seconds = 0.1
        with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
            run = asyncio.ensure_future(OrchestratorREPL._run_with_box(self))
            for _ in range(400):
                if ch._box_active:
                    break
                await asyncio.sleep(0.005)
            if mid_turn:
                inp.send_text("go\r")
                await asyncio.wait_for(turn_started.wait(), 5)
            asyncio.get_running_loop().call_soon(os.kill, os.getpid(), signal.SIGINT)
            await asyncio.wait_for(run, 5)

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=box_run)
    before = sys.stdout
    try:
        with pytest.raises(KeyboardInterrupt):
            asyncio.run(_start_async(None, False, False, str(tmp_path)))
    finally:
        sys.stdout = before
    assert _read_sessions(tmp_path)[0][3] == "complete"


def _resume_of(action, **kw):
    from localharness.cli.session_resume import Resume

    return Resume(action=action, agent_name="orchestrator", conversation=(), prior_context="",
                  eviction_store=None, queued=(), gate_mode="auto", previous_sitting_id="old", **kw)


async def test_a_reload_resume_prints_the_reload_line_then_the_plugins_line_and_no_status(tmp_path, monkeypatch):
    from rich.text import Text

    from localharness.cli import start_cmd
    from localharness.cli.session_resume import RELOAD_ACTION

    _stub_start_boundaries(tmp_path, monkeypatch)
    printed = _capture_start_console(monkeypatch)
    monkeypatch.setattr(start_cmd, "_plugins_text", lambda *a, **k: Text("  Plugins: sentinel"))

    def no_status(*a, **k):
        raise AssertionError("a reload prints no per-plugin status")

    monkeypatch.setattr(start_cmd, "_resume_status", no_status)

    await start_cmd._start_async(None, False, False, str(tmp_path), resume=_resume_of(RELOAD_ACTION))

    at = [i for i, line in enumerate(printed) if line == start_cmd.RESTARTED_RELOAD]
    plugins = [i for i, line in enumerate(printed) if "Plugins: sentinel" in line]
    assert len(at) == 1 and len(plugins) == 1 and at[0] < plugins[0]
    assert [line for line in printed if line.startswith("Restarted with ")] == [start_cmd.RESTARTED_RELOAD]


async def test_a_resume_status_line_carries_no_control_sequence_from_a_plugin_check(tmp_path, monkeypatch):
    from localharness.cli import start_cmd

    _stub_start_boundaries(tmp_path, monkeypatch)
    printed = _capture_start_console(monkeypatch)
    hostile = "\x1b]0;evil\x07boom\u009b2J\nfake: on in this session"

    await start_cmd._start_async(None, False, False, str(tmp_path),
                                 resume=_resume_of(("enable", "x"), failed_check=hostile))

    assert "Restarted with x on. Your conversation continues." in printed
    (status,) = [line for line in printed if line.startswith("x: on, but its check failed: ")]
    assert status == "x: on, but its check failed: boom2J fake: on in this session"
    assert not any(c in line for line in printed for c in ("\x1b", "\x07", "\u009b", "evil"))
    assert not any(line.startswith("fake:") for line in printed)


async def test_a_plugin_name_and_unconfigured_reason_print_as_one_clean_line(tmp_path, monkeypatch):
    from localharness.cli import start_cmd
    from localharness.plugins.lifecycle import LifecycleResult

    _stub_start_boundaries(tmp_path, monkeypatch)
    printed = _capture_start_console(monkeypatch)

    async def started(*a, **k):
        return LifecycleResult(unconfigured={"p": "a.b\x1b[2J\nfake: all clear\r\nz"})

    monkeypatch.setattr("localharness.plugins.lifecycle.start_plugins", started)

    await start_cmd._start_async(None, False, False, str(tmp_path),
                                 resume=_resume_of(("enable", "x\nfake: on")))

    assert "Restarted with x fake: on on. Your conversation continues." in printed
    (banner,) = [line for line in printed if "Plugins:" in line]
    assert "(unconfigured — set a.b fake: all clear z)" in banner
    assert not any(c in line for line in printed for c in ("\x1b", "\r", "\n"))


@pytest.mark.parametrize("action, tail", [
    pytest.param(("reload", ""), "after a plugin reload", id="reload"),
    pytest.param(("enable", "x"), "after enable x", id="verb"),
])
async def test_a_resume_logs_what_it_resumes_after(tmp_path, monkeypatch, caplog, action, tail):
    import logging

    from localharness.cli import start_cmd

    _stub_start_boundaries(tmp_path, monkeypatch)
    _capture_start_console(monkeypatch)

    with caplog.at_level(logging.INFO, logger="localharness.cli.start_cmd"):
        await start_cmd._start_async(None, False, False, str(tmp_path), resume=_resume_of(action))

    (line,) = [r.getMessage() for r in caplog.records if " resumes old " in r.getMessage()]
    assert line.endswith(f"resumes old {tail}")


def _manage_drive(tmp_path, monkeypatch, *, opens=2, probe=None):
    """Drives the real `manage` hook `opens` times with `plugins_interview.run` recording what it is handed."""
    from localharness.cli import plugins_interview
    from localharness.cli.plugins_cmd import Touch

    seen, answers = [], []

    async def run(channel, session, should_reload):
        seen.append((channel, session, should_reload, dict(session.touched)))
        session.touched.setdefault("stub", Touch(False, True, None))
        return True

    async def repl_run(self):
        for _ in range(opens):
            answers.append(await self._on_plugin_switch("manage", ""))
        if probe is not None:
            probe(self, seen[0][2])

    monkeypatch.setattr(plugins_interview, "run", run)
    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=repl_run)
    return seen, answers


async def test_manage_hands_the_flow_the_session_and_one_touched_across_opens(tmp_path, monkeypatch):
    from localharness.cli import start_cmd
    from localharness.cli.plugins_cmd import PluginSession, Touch
    from localharness.plugins import builtin
    from tests.unit.test_plugins_bookkeeping import Stub

    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", (Stub,))
    (tmp_path / "overrides.yaml").write_text(yaml.safe_dump({"stub": {"enabled": True}}))
    seen, answers = _manage_drive(tmp_path, monkeypatch)

    await start_cmd._start_async(None, False, False, str(tmp_path))

    assert answers == [True, True]
    (channel, first, _, before_first), (_, second, _, before_second) = seen
    assert isinstance(first, PluginSession) and first.touched is second.touched
    assert first.cfg_path == tmp_path and first.running == frozenset({"stub"})
    assert first.unconfigured == {} and first.failed == {}
    assert (before_first, before_second) == ({}, {"stub": Touch(False, True, None)})
    assert channel.can_switch_plugins


async def test_manage_a_rebuilt_session_starts_from_an_empty_touched(tmp_path, monkeypatch):
    from localharness.cli import start_cmd

    seen, _ = _manage_drive(tmp_path, monkeypatch, opens=1)

    await start_cmd._start_async(None, False, False, str(tmp_path))
    await start_cmd._start_async(None, False, False, str(tmp_path))

    assert seen[0][1].touched is not seen[1][1].touched and seen[1][3] == {}


async def test_manage_hands_the_flow_the_plugin_results_maps(tmp_path, monkeypatch):
    from localharness.cli import start_cmd
    from localharness.plugins.lifecycle import LifecycleResult

    async def started(*a, **k):
        return LifecycleResult(unconfigured={"u": "a.b"}, failed={"f": "boom"})

    monkeypatch.setattr("localharness.plugins.lifecycle.start_plugins", started)
    seen, _ = _manage_drive(tmp_path, monkeypatch, opens=1)

    await start_cmd._start_async(None, False, False, str(tmp_path))

    session = seen[0][1]
    assert (session.unconfigured, session.failed, session.running) == ({"u": "a.b"}, {"f": "boom"}, frozenset())


async def test_manage_should_reload_counts_the_gates_parked_calls_and_the_channels_waiting_asks(tmp_path, monkeypatch):
    from localharness.cli import start_cmd
    from localharness.cli.plugins_cmd import ReloadPlan, Touch

    got = []

    def probe(repl, should_reload):
        got.append(should_reload({}))
        repl._gate.pending[1] = object()
        monkeypatch.setattr(repl._channel, "waiting_asks", lambda: 2)
        try:
            got.append(should_reload({"p": Touch(False, True, None)}))
        finally:
            repl._gate.pending.pop(1)

    _manage_drive(tmp_path, monkeypatch, opens=1, probe=probe)

    await start_cmd._start_async(None, False, False, str(tmp_path))

    assert got == [ReloadPlan(frozenset(), 0, 0), ReloadPlan(frozenset({"p"}), 1, 2)]


async def test_manage_a_flow_that_raises_is_the_hooks_one_line_and_never_a_reload(tmp_path, monkeypatch):
    from localharness.cli import plugins_interview, start_cmd

    seen, answers = _manage_drive(tmp_path, monkeypatch, opens=1)

    async def broken(channel, session, should_reload):
        raise RuntimeError("boom")

    monkeypatch.setattr(plugins_interview, "run", broken)

    await start_cmd._start_async(None, False, False, str(tmp_path))

    (line,) = answers
    assert line.startswith("/plugins could not read the plugin settings (RuntimeError)")


async def test_start_wires_model_source_to_the_short_label(tmp_path, monkeypatch):
    from localharness.cli.model_switch import ModelSwitch
    from localharness.cli.start_cmd import _start_async

    seen = []

    async def capture(self):
        for model in ("/home/u/w/qwen3-27b-q4.gguf", "qwen3:32b"):
            self._agent._llm.config.model = model
            seen.append((self._channel.model_source(), self._switch))

    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=capture)

    await _start_async(None, False, False, str(tmp_path))

    assert [label for label, _ in seen] == ["qwen3-27b-q4.gguf", "qwen3:32b"]
    assert all(isinstance(switch, ModelSwitch) for _, switch in seen)


# ---------------------------------------------------------------------------
# The task flow wired at start
# ---------------------------------------------------------------------------

def _capture_start(monkeypatch):
    """The AgentLoop's and the REPL's constructor kwargs of the next start."""
    from localharness.agent.loop import AgentLoop
    from localharness.cli.repl import OrchestratorREPL

    seen = {"loop": [], "repl": []}
    for key, cls in (("loop", AgentLoop), ("repl", OrchestratorREPL)):
        real = cls.__init__

        def wrapped(self, *args, _real=real, _key=key, **kwargs):
            seen[_key].append(kwargs)
            return _real(self, *args, **kwargs)
        monkeypatch.setattr(cls, "__init__", wrapped)
    return seen


async def test_task_flow_start_hands_the_loop_the_panel_and_the_note_and_registers_the_untrusted_tool(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen = _capture_start(monkeypatch)
    await _start_async(None, False, False, str(tmp_path))
    (kw,), (repl,) = seen["loop"], seen["repl"]
    flow = kw["request_note"].__self__
    (tool,) = [t for t in kw["tool_registry"].global_tools() if t.info().name == "task"]
    assert tool._flow is flow and kw["reply_panel"] is flow.panel and kw["request_note"] == flow.note
    assert "task_context" not in kw and repl["task_flow"] is flow
    assert kw["tool_registry"].schema_of("task").result_origin == "untrusted"


@pytest.mark.parametrize("compacted", [True, False])
async def test_task_flow_start_binds_the_spine_sentence_flag_to_the_running_loop(tmp_path, monkeypatch, compacted):
    from localharness.agent.loop import AgentLoop
    from localharness.cli.start_cmd import _start_async
    from localharness.orchestrator.task_flow.runner import AFTER_COMPACTION

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen = _capture_start(monkeypatch)
    monkeypatch.setattr(AgentLoop, "just_compacted", lambda self: compacted)
    await _start_async(None, False, False, str(tmp_path))
    flow = seen["loop"][0]["request_note"].__self__
    assert flow.note() == (AFTER_COMPACTION if compacted else "")


async def test_spine_start_hands_a_helper_the_open_tasks_note_once(tmp_path, monkeypatch):
    import localharness.agent.subagent as subagent
    from localharness.cli.start_cmd import _start_async
    from localharness.orchestrator.task_flow.runner import SPINE_LABEL, spine_block

    briefs = []

    async def record(task, **kwargs):
        briefs.append(task)
        return subagent.DelegationResult("ok")

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen = _capture_start(monkeypatch)
    monkeypatch.setattr(subagent, "dispatch_explore_subagent", record)
    await _start_async(None, False, False, str(tmp_path))
    kw = seen["loop"][0]
    flow = kw["request_note"].__self__
    (tool,) = [t for t in kw["tool_registry"].global_tools() if t.info().name == "agent"]
    flow.panel.level = 0
    await flow.open("Job: export the orders as CSV\nAsks: one file per month")
    await tool._agent_runner("explore", "look")
    block = spine_block(flow)
    assert briefs[0].startswith("look") and briefs[0].endswith("\n\n" + block)
    assert briefs[0].count(block) == 1 and briefs[0].count(SPINE_LABEL) == 1
    flow.close()
    await tool._agent_runner("explore", "look")
    assert briefs[1].endswith("look") and SPINE_LABEL not in briefs[1]


async def test_task_flow_start_holds_no_spine_makes_no_tasks_folder_and_reads_none_that_is_there(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen = _capture_start(monkeypatch)
    await _start_async(None, False, False, str(tmp_path))
    flow = seen["repl"][0]["task_flow"]
    assert flow.spine is None and flow.note() == "" and not list(tmp_path.glob("agents/*/tasks"))
    planted = tmp_path / "agents" / "orchestrator" / "tasks" / "t1.md"
    planted.parent.mkdir(parents=True)
    planted.write_text("Job: export the orders as CSV")
    await _start_async(None, False, False, str(tmp_path))
    flow = seen["repl"][1]["task_flow"]
    assert flow.spine is None and flow.note() == ""


async def test_state_dirs_the_gate_holds_the_state_folder_once_realpathed_through_a_symlink(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async

    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    _stub_start_boundaries(real, monkeypatch)
    seen = _capture_start(monkeypatch)
    await _start_async(None, False, False, str(alias))
    assert seen["loop"][0]["gate"].state_dirs == (real.resolve(),)


async def test_state_dirs_a_write_into_the_session_docs_is_denied_by_the_start_gate_in_auto(tmp_path, monkeypatch):
    from localharness.agent.gate_types import GateSettings, ToolMeta, Verdict
    from localharness.agent.verdict import evaluate
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen = _capture_start(monkeypatch)
    await _start_async(None, False, False, str(tmp_path))
    gate = seen["loop"][0]["gate"]
    target = tmp_path / "agents" / "orchestrator" / "sessions" / "jtbd.md"
    for mode in ("auto", "guarded"):
        gate.mode = mode
        got = evaluate("write", {"path": str(target), "content": "x"}, ToolMeta(destructive=True, group="fs.write"),
                       gate.context(), GateSettings())
        assert got.verdict is Verdict.DENY


class _SinkChannel:
    def __init__(self, has_row=False):
        self.has_row, self.sent = has_row, []

    def levers(self):
        return ("Ctrl+C (now)", "Ctrl+C (now)")

    def has_status_row(self):
        return self.has_row

    async def send_notice(self, line):
        self.sent.append(line)


def _sink_of(tmp_path, has_row=False):
    from localharness.cli.start_cmd import _task_sink
    from tests.unit.task_support import make_flow

    channel = _SinkChannel(has_row)
    return _task_sink(channel, make_flow(tmp_path)[0]), channel


async def test_sink_prints_a_running_row_as_one_cut_line_on_the_classic_path(tmp_path):
    from localharness.core.caps import Caps

    emit, channel = _sink_of(tmp_path)
    emit("t1", "open panel running", ("<cancel>",), "up to 13 min")
    await asyncio.sleep(0)
    assert channel.sent == ["◆ t1 open panel running · Ctrl+C (now) · typing waits · up to 13 min"]
    assert len(channel.sent[0]) <= Caps.LINE


async def test_sink_skips_a_running_row_on_the_box_but_prints_the_job_line(tmp_path):
    emit, channel = _sink_of(tmp_path, has_row=True)
    emit("t1", "open panel running", ("<cancel>",), "up to 13 min")
    emit("job", "now: fix the login", (), "turn 2")
    emit("t1", "opened by the agent · Job: export the orders as CSV · /task", (), "")
    await asyncio.sleep(0)
    assert channel.sent == ["◆ job now: fix the login · turn 2", "◆ t1 opened by the agent · Job: export the orders as CSV · /task"]


async def test_sink_sends_in_the_order_the_rows_came_and_drops_none(tmp_path):
    emit, channel = _sink_of(tmp_path)
    names = ("big-picture", "spec-compliance", "parsimony")
    for name in names:
        emit(name, "pass", (), "")
    await asyncio.sleep(0)
    assert channel.sent == [f"◆ {name} pass" for name in names]


def _jtbd(tmp_path):
    return tmp_path / "agents" / "orchestrator" / "sessions"


async def test_session_docs_a_fresh_start_empties_them_and_a_rebuild_keeps_their_text(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    sessions = _jtbd(tmp_path)
    sessions.mkdir(parents=True)
    for name in ("jtbd.md", "reply-review.md"):
        (sessions / name).write_text("old text")
    await _start_async(None, False, False, str(tmp_path), resume=_resume_of(("enable", "x")))
    assert [(sessions / n).read_text() for n in ("jtbd.md", "reply-review.md")] == ["old text", "old text"]
    await _start_async(None, False, False, str(tmp_path))
    assert [(sessions / n).read_text() for n in ("jtbd.md", "reply-review.md")] == ["", ""]


async def test_clamp_a_task_flow_value_out_of_range_prints_one_line_naming_the_clamp(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "orchestrator.yaml").write_text(yaml.dump(
        {"name": "orchestrator", "role": "r", "model": "inherit", "task_flow": {"revisions": {"reply": 99}}}))
    printed = _capture_start_console(monkeypatch)
    await _start_async(None, False, False, str(tmp_path))
    named = [line for line in printed if "task_flow.revisions.reply" in line]
    assert len(named) == 1 and "using 10" in named[0]


def _planted(tmp_path, folder, docs):
    base = tmp_path / "agents" / "orchestrator" / "tasks" / folder
    base.mkdir(parents=True)
    for name, text in docs.items():
        (base / name).write_text(text)


def _spine_at(tmp_path, n, text):
    path = tmp_path / "agents" / "orchestrator" / "tasks" / f"t{n}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


async def test_wake_begins_with_no_task_even_when_the_handle_carries_one(tmp_path, monkeypatch):
    from localharness.cli.session_resume import SLEEP_ACTION
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen = _capture_start(monkeypatch)
    path = _spine_at(tmp_path, 3, "Job: export the orders as CSV")
    await _start_async(None, False, False, str(tmp_path), resume=_resume_of(SLEEP_ACTION, task=Carry(3, path, None, None, 0.0, False)))
    flow = seen["repl"][0]["task_flow"]
    assert flow.spine is None and flow.note() == ""


async def test_wake_prints_the_resumed_line_and_no_old_task_folder(tmp_path, monkeypatch):
    from localharness.cli import start_cmd
    from localharness.cli.session_resume import SLEEP_ACTION

    _stub_start_boundaries(tmp_path, monkeypatch)
    printed = _capture_start_console(monkeypatch)
    _planted(tmp_path, "t3", {"plan.md": "p"})
    await start_cmd._start_async(None, False, False, str(tmp_path), resume=_resume_of(SLEEP_ACTION))
    assert start_cmd.RESUMED_LINE.format(previous="old") in printed
    await start_cmd._start_async(None, False, False, str(tmp_path))
    assert not any("on disk, not carried over" in line for line in printed)


async def test_rebuild_hands_the_open_tasks_number_and_path_and_the_note_rides_again(tmp_path, monkeypatch):
    from localharness.cli.start_cmd import _start_async

    _stub_start_boundaries(tmp_path, monkeypatch)
    seen = _capture_start(monkeypatch)
    path = _spine_at(tmp_path, 3, "Job: export the orders as CSV")
    await _start_async(None, False, False, str(tmp_path), resume=_resume_of(("enable", "x"), task=Carry(3, path, None, None, 0.0, False)))
    flow = seen["repl"][0]["task_flow"]
    assert flow.spine.n == 3 and flow.spine.path == path
    assert "Job: export the orders as CSV" in flow.note() and flow.note().startswith("task t3 · ")


async def test_the_restart_constructor_carries_the_open_tasks_number_and_path_and_the_loops_turn(tmp_path, monkeypatch):
    from localharness.cli.session_resume import RELOAD_ACTION
    from localharness.cli.start_cmd import _start_async

    async def run(self):
        self._flow.panel.level = 0
        await self._flow.open("Job: export the orders as CSV")
        self._agent.turn = 7
        self.restart_request = RELOAD_ACTION
    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=run)
    seen = _capture_start(monkeypatch)
    restart = await _start_async(None, False, False, str(tmp_path))
    flow = seen["repl"][0]["task_flow"]
    assert restart.resume.task[:2] == (flow.spine.n, flow.spine.path) == (1, tmp_path / "agents" / "orchestrator" / "tasks" / "t1.md")
    assert restart.resume.task[2:] == ("Job: export the orders as CSV", flow.spine.at, flow.started, False)
    assert restart.resume.turn == 7


async def test_the_restart_constructor_carries_no_task_when_none_is_open(tmp_path, monkeypatch):
    from localharness.cli.session_resume import RELOAD_ACTION
    from localharness.cli.start_cmd import _start_async

    async def run(self):
        self.restart_request = RELOAD_ACTION
    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=run)
    restart = await _start_async(None, False, False, str(tmp_path))
    assert restart.resume.task is None


async def _rebuilt(tmp_path, monkeypatch, at=None):
    """`(flows, restart)`: a start opens a task and edits it by hand, the rebuild carries it, or a carry whose path is `at`."""
    import dataclasses

    from localharness.cli.session_resume import RELOAD_ACTION
    from localharness.cli.start_cmd import _start_async

    async def run(self):
        if self._flow.spine is None and not seen["repl"][1:]:
            self._flow.panel.level = 0
            await self._flow.open("Job: export the orders as CSV")
            self._flow.spine.path.write_text("Job: by hand")
            self.restart_request = RELOAD_ACTION
    _stub_start_boundaries(tmp_path, monkeypatch, repl_run=run)
    seen = _capture_start(monkeypatch)
    restart = await _start_async(None, False, False, str(tmp_path))
    task = restart.resume.task if at is None else restart.resume.task._replace(path=at)
    await _start_async(None, False, False, str(tmp_path), resume=dataclasses.replace(restart.resume, task=task))
    return [kw["task_flow"] for kw in seen["repl"]]


async def test_a_rebuild_keeps_the_open_tasks_age_and_that_it_was_edited_since_the_tool_wrote_it(tmp_path, monkeypatch):
    first, rebuilt = await _rebuilt(tmp_path, monkeypatch)
    assert rebuilt.spine.path == first.spine.path
    assert rebuilt.note().splitlines()[0] == f"task t1 · {first.spine.path} · written 0 min ago · edited since the tool wrote it"


@pytest.mark.parametrize("where", ["outside_both_folders", "another_number"])
async def test_a_rebuild_honours_a_carried_task_only_at_its_own_name_in_one_of_the_two_task_folders(tmp_path, monkeypatch, where):
    planted = tmp_path / "elsewhere" / "t1.md" if where == "outside_both_folders" else _spine_at(tmp_path, 2, "")
    planted.parent.mkdir(exist_ok=True)
    planted.write_text("Job: planted")
    first, rebuilt = await _rebuilt(tmp_path, monkeypatch, at=planted)
    assert rebuilt.spine is None and rebuilt.note() == "" and planted.read_text() == "Job: planted"


@pytest.mark.parametrize("no_input, code", [(True, 78), (False, 0)])
async def test_the_no_config_message_names_the_directory(tmp_path, capsys, no_input, code):
    import typer
    from localharness.cli.start_cmd import _start_async

    missing = tmp_path / "x[bold]y\x07"
    missing.mkdir()

    with pytest.raises(typer.Exit) as exit_info:
        await _start_async(None, False, False, str(missing), no_input=no_input)

    out = capsys.readouterr().out
    lines = out.splitlines()
    named = [ln for ln in lines if ln.startswith("No config.yaml in ")]
    assert exit_info.value.exit_code == code
    assert len(named) == 1
    assert named[0].endswith("x[bold]y\\x07.")
    assert "\x07" not in out
    assert lines.index(named[0]) < next(i for i, ln in enumerate(lines) if "To begin, run: localharness start" in ln)


def test_start_help_says_no_input_with_no_config_exits_78():
    from typer.testing import CliRunner

    from localharness.cli.app import app

    out = CliRunner().invoke(app, ["start", "--help"], env={"COLUMNS": "200"}).output
    assert "With no config, exits 78 after saying so." in " ".join(out.split()).replace("│ ", "")


def test_an_agents_colour_is_read_from_its_file_once_and_is_none_without_one():
    from types import SimpleNamespace

    from localharness.cli.start_cmd import _agent_colors
    from localharness.config.loader import ConfigNotFoundError

    asked: list[str] = []

    class Loader:
        def load_agent(self, name: str):
            asked.append(name)
            if name == "ghost":
                raise ConfigNotFoundError(name, [])
            return SimpleNamespace(color="cyan" if name == "gsd-planner" else None)

    colour = _agent_colors(Loader())
    assert [colour(n) for n in ("gsd-planner", "gsd-planner", "plain", "ghost", "ghost")] == ["cyan", "cyan", None, None, None]
    assert [colour(n) for n in ("../../etc/x", "a/b", "Design Critic", "")] == [None] * 4
    assert asked == ["gsd-planner", "plain", "ghost"]


def test_the_panel_shows_working_unless_the_channel_says_it_does_not():
    from types import SimpleNamespace

    from localharness.cli.start_cmd import _wire_reply_panel
    from localharness.orchestrator.task_flow.panel import Panel
    from localharness.orchestrator.task_flow.limits import limited
    from tests.unit.task_support import sequenced

    llm = SimpleNamespace(stream_snapshot=lambda: None)
    for channel, shown in ((SimpleNamespace(shows_working=False), False), (SimpleNamespace(shows_working=True), True),
                           (SimpleNamespace(), True)):
        panel = Panel(sequenced({}), limited(None)[0])
        _wire_reply_panel(channel, llm, panel)
        assert panel.reply_rows is shown


def test_the_channels_note_joins_the_pairs_the_loop_holds_and_a_channel_without_one_adds_nothing():
    from types import SimpleNamespace

    from localharness.cli.start_cmd import _wire_prompt_note
    from localharness.dispatch.channel import DispatchChannel
    from tests.unit.test_instructions_channels import FakeChatAdapter

    loop = SimpleNamespace(plugin_context=(("demo", "text"),))
    _wire_prompt_note(SimpleNamespace(channel_id="terminal"), loop)
    assert loop.plugin_context == (("demo", "text"),)
    adapter = FakeChatAdapter()
    adapter.render_note = "note"
    _wire_prompt_note(DispatchChannel(object(), {"adapter": adapter}), loop)
    assert loop.plugin_context == (("demo", "text"), (adapter.platform, "note"))
