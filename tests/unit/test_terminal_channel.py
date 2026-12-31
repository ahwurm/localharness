"""Tests for ChannelAdapter ABC, channel errors, and TerminalChannel."""
from __future__ import annotations

import asyncio
import re
from io import StringIO
from typing import Any, AsyncIterator

import pytest

from localharness.channels.errors import (
    ChannelError,
    ChannelInputError,
    ChannelOutputError,
    ChannelStartError,
    NotInteractiveError,
)


# ---------------------------------------------------------------------------
# Task 1: ABC enforcement and error hierarchy
# ---------------------------------------------------------------------------


class TestChannelErrors:
    def test_channel_error_is_exception(self):
        assert issubclass(ChannelError, Exception)

    def test_start_error_is_channel_error(self):
        assert issubclass(ChannelStartError, ChannelError)

    def test_output_error_is_channel_error(self):
        assert issubclass(ChannelOutputError, ChannelError)

    def test_input_error_is_channel_error(self):
        assert issubclass(ChannelInputError, ChannelError)

    def test_not_interactive_error_is_channel_error(self):
        assert issubclass(NotInteractiveError, ChannelError)

    def test_output_error_stores_channel_id_and_underlying(self):
        cause = ValueError("disk full")
        err = ChannelOutputError("terminal", cause)
        assert err.channel_id == "terminal"
        assert err.underlying is cause

    def test_input_error_stores_channel_id_and_underlying(self):
        cause = OSError("read error")
        err = ChannelInputError("terminal", cause)
        assert err.channel_id == "terminal"
        assert err.underlying is cause

    def test_not_interactive_stores_channel_id(self):
        err = NotInteractiveError("file")
        assert err.channel_id == "file"


class TestChannelAdapterABC:
    def test_cannot_instantiate_abc_directly(self):
        from localharness.channels.base import ChannelAdapter
        from localharness.core.bus import EventBus

        with pytest.raises(TypeError):
            ChannelAdapter(EventBus(), {})  # type: ignore[abstract]

    def test_incomplete_subclass_raises_type_error(self):
        from localharness.channels.base import ChannelAdapter

        class Incomplete(ChannelAdapter):
            channel_id = "incomplete"
            # Missing all abstract methods

        with pytest.raises(TypeError):
            Incomplete(None, {})  # type: ignore

    def test_complete_subclass_can_be_instantiated(self):
        from localharness.channels.base import ChannelAdapter
        from localharness.core.bus import EventBus

        class Complete(ChannelAdapter):
            channel_id = "complete"

            async def start(self): pass
            async def stop(self): pass
            async def send_message(self, content, agent_id=None, metadata=None): pass
            async def send_streaming(self, token_stream, agent_id=None) -> str: return ""
            async def send_tool_call(self, tool_name, arguments, agent_id=None): pass
            async def send_tool_result(self, tool_name, result, is_error, agent_id=None): pass
            async def send_error(self, error, detail=None, agent_id=None): pass
            async def read_input(self, prompt="> ") -> str: return ""

        ch = Complete(EventBus(), {})
        assert ch.bus is not None


# ---------------------------------------------------------------------------
# Task 2: TerminalChannel tests
# ---------------------------------------------------------------------------


_SGR = re.compile(r"\x1b\[[\d;]*m")
"""A style code: what a test strips to read the rows a console printed."""


def make_terminal_channel(
    out: StringIO | None = None, err_out: StringIO | None = None, force_terminal: bool = True,
):
    """Helper: create TerminalChannel with captured consoles for testing.

    force_terminal=False gives a non-TTY console (is_terminal False) — the capture/pipe
    path, where live spinners must be skipped and only frozen lines printed."""
    from rich.console import Console
    from localharness.channels.terminal import TerminalChannel, TERMINAL_THEME
    from localharness.core.bus import EventBus

    bus = EventBus()
    ch = TerminalChannel(bus, {})

    if out is not None:
        ch._console = Console(file=out, force_terminal=force_terminal, width=120, theme=TERMINAL_THEME, highlight=False)
    if err_out is not None:
        ch._err_console = Console(file=err_out, stderr=False, force_terminal=force_terminal, width=120, theme=TERMINAL_THEME, highlight=False)
    return ch


class TestTerminalChannelBasics:
    def test_channel_id_is_terminal(self):
        from localharness.channels.terminal import TerminalChannel
        assert TerminalChannel.channel_id == "terminal"

    @pytest.mark.asyncio
    async def test_send_message_with_agent_id_prints_panel(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_message("Hello world", agent_id="myagent")
        rendered = out.getvalue()
        assert "myagent" in rendered
        assert "Hello world" in rendered

    @pytest.mark.asyncio
    async def test_send_message_without_agent_id_prints_plain(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_message("Just plain text")
        rendered = out.getvalue()
        assert "Just plain text" in rendered
        # No Panel border chars — no title visible
        assert "╭" not in rendered  # panel top-left corner

    @pytest.mark.asyncio
    async def test_send_tool_call_uses_diamond(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_tool_call("file_read", {"path": "src/main.py"})
        rendered = out.getvalue()
        assert "\u25c6" in rendered  # diamond ◆
        assert "file_read" in rendered

    @pytest.mark.asyncio
    async def test_send_tool_call_includes_key_arg(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_tool_call("bash", {"command": "pytest tests/"})
        rendered = out.getvalue()
        assert "pytest tests/" in rendered

    @pytest.mark.asyncio
    async def test_send_tool_result_success_uses_checkmark(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_tool_result("file_read", "line1\nline2\nline3", is_error=False)
        rendered = out.getvalue()
        assert "\u2713" in rendered  # checkmark ✓
        assert "file_read" in rendered

    @pytest.mark.asyncio
    async def test_send_tool_result_error_uses_cross(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_tool_result("bash", "TypeError: expected str", is_error=True)
        rendered = out.getvalue()
        assert "\u2717" in rendered  # cross ✗
        assert "bash" in rendered

    @pytest.mark.asyncio
    async def test_send_error_writes_to_err_console(self):
        err_out = StringIO()
        ch = make_terminal_channel(err_out=err_out)
        await ch.send_error("Something went wrong", detail="line1\nline2")
        rendered = err_out.getvalue()
        assert "Something went wrong" in rendered

    @pytest.mark.asyncio
    async def test_send_streaming_returns_full_text(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)

        async def token_gen() -> AsyncIterator[str]:
            for t in ["Hello", " ", "world"]:
                yield t

        result = await ch.send_streaming(token_gen())
        assert result == "Hello world"

    @pytest.mark.asyncio
    async def test_send_streaming_acquires_output_lock(self):
        """Verify lock is held: a concurrent send_message should queue behind streaming."""
        out = StringIO()
        ch = make_terminal_channel(out=out)
        lock_held_during_stream = False

        async def slow_stream() -> AsyncIterator[str]:
            nonlocal lock_held_during_stream
            # After first token, check if lock is locked
            yield "token"
            lock_held_during_stream = ch._output_lock.locked()

        await ch.send_streaming(slow_stream())
        assert lock_held_during_stream is True

    @pytest.mark.asyncio
    async def test_read_input_raises_channel_start_error_if_not_started(self):
        ch = make_terminal_channel()
        with pytest.raises(ChannelStartError):
            await ch.read_input()

    @pytest.mark.asyncio
    async def test_heartbeat_captures_context_pct_for_input_bubble(self):
        from localharness.core.events import Heartbeat
        ch = make_terminal_channel()
        assert ch._context_pct is None  # nothing shown before the first measurement
        await ch.on_heartbeat(Heartbeat(
            agent_id="a", session_id="s", iteration=1, context_utilization_pct=42.0,
        ))
        assert ch._context_pct == 42.0

    @pytest.mark.asyncio
    async def test_conversation_cleared_resets_context_pct(self):
        from localharness.core.events import ConversationCleared
        ch = make_terminal_channel()
        ch._context_pct = 42.0
        await ch.on_conversation_cleared(ConversationCleared(agent_id="a", session_id="s"))
        assert ch._context_pct is None


class TestThinkingIndicator:
    """REPL-02: a rich console.status spinner runs while the model generates and is torn
    down the instant any real output lands — never over the input bubble or a stream."""

    @staticmethod
    def _channel():
        # force_terminal (via make_terminal_channel) so rich Status renders headlessly
        return make_terminal_channel(out=StringIO())

    @staticmethod
    def _heartbeat():
        from localharness.core.events import Heartbeat
        return Heartbeat(
            agent_id="a", session_id="s", iteration=1,
            context_utilization_pct=10.0, last_tool=None,
        )

    @pytest.mark.asyncio
    async def test_heartbeat_starts_thinking_indicator(self):
        ch = self._channel()
        assert ch._state == "IDLE"
        await ch.on_heartbeat(self._heartbeat())
        assert ch._thinking is not None      # spinner live the moment generation begins
        assert ch._context_pct == 10.0       # existing utilization tracking preserved
        ch._stop_thinking()                  # tidy the daemon refresh thread

    @pytest.mark.asyncio
    async def test_send_message_stops_thinking_indicator(self):
        ch = self._channel()
        await ch.on_heartbeat(self._heartbeat())
        assert ch._thinking is not None
        await ch.send_message("hello")
        assert ch._thinking is None

    @pytest.mark.asyncio
    async def test_tool_output_stops_thinking_indicator(self):
        ch = self._channel()
        await ch.on_heartbeat(self._heartbeat())
        await ch.send_tool_call("bash_exec", {"command": "ls"})  # itemized tool: no burst opens
        assert ch._thinking is None
        await ch.on_heartbeat(self._heartbeat())   # per-iteration rhythm: restarts
        assert ch._thinking is not None
        await ch.send_tool_result("glob", "ok", is_error=False)
        assert ch._thinking is None

    @pytest.mark.asyncio
    async def test_thinking_never_starts_outside_idle(self):
        for state in ("WAITING_INPUT", "STREAMING"):
            ch = self._channel()
            ch._state = state
            await ch.on_heartbeat(self._heartbeat())
            assert ch._thinking is None, f"indicator must not start while {state}"

    @pytest.mark.asyncio
    async def test_stop_cleans_up_thinking(self):
        ch = self._channel()
        await ch.on_heartbeat(self._heartbeat())
        assert ch._thinking is not None
        await ch.stop()
        assert ch._thinking is None          # stop() must not leak a running Status thread


class TestDreamingIndicator:
    """#20: a quiet '· dreaming…' console.status runs while a background memory
    consolidation/mining pass is in flight and is torn down the instant it ends, the
    user starts typing, or a turn begins. Extends the REPL-02 thinking machinery (same
    console.status, IDLE-only start, stop-first) — the dot can never draw over the input
    bubble because WAITING_INPUT is not IDLE. Terminal-only, driven by bus events."""

    @staticmethod
    def _channel():
        # force_terminal so rich Status renders headlessly (mirrors the thinking tests)
        return make_terminal_channel(out=StringIO())

    @staticmethod
    def _started():
        from localharness.core.events import ConsolidationStarted
        return ConsolidationStarted(agent_id="a")

    @staticmethod
    def _finished():
        from localharness.core.events import ConsolidationFinished
        return ConsolidationFinished(agent_id="a")

    def test_dreaming_label_is_exact(self):
        """The official label is exactly '· dreaming…' (middle-dot + ellipsis)."""
        from localharness.channels.terminal import _DREAMING_LABEL
        assert _DREAMING_LABEL == "· dreaming…"
        assert [hex(ord(c)) for c in _DREAMING_LABEL[:1]] == ["0xb7"]  # leading middle-dot

    @pytest.mark.asyncio
    async def test_pass_start_shows_dreaming_when_idle(self):
        ch = self._channel()
        assert ch._state == "IDLE"
        await ch.on_consolidation_started(self._started())
        assert ch._dreaming is not None      # the dot appears the moment the pass starts
        ch._stop_dreaming()                  # tidy the daemon refresh thread

    @pytest.mark.asyncio
    async def test_pass_end_clears_dreaming(self):
        ch = self._channel()
        await ch.on_consolidation_started(self._started())
        assert ch._dreaming is not None
        await ch.on_consolidation_finished(self._finished())
        assert ch._dreaming is None          # cleared instantly when the pass ends

    @pytest.mark.asyncio
    async def test_dreaming_never_starts_over_the_prompt_or_a_stream(self):
        # WAITING_INPUT (bubble up) and STREAMING (mid-generation): a pass-start must
        # never draw the dot — this is the "never disturb the input prompt" guarantee.
        for state in ("WAITING_INPUT", "STREAMING"):
            ch = self._channel()
            ch._state = state
            await ch.on_consolidation_started(self._started())
            assert ch._dreaming is None, f"dreaming must not start while {state}"

    @pytest.mark.asyncio
    async def test_output_path_stops_dreaming_first(self):
        # _stop_thinking is the stop-first primitive every output path calls BEFORE it
        # prints — it must tear the dreaming dot down too (no dot bleeding into output).
        ch = self._channel()
        await ch.on_consolidation_started(self._started())
        assert ch._dreaming is not None
        ch._stop_thinking()
        assert ch._dreaming is None

    @pytest.mark.asyncio
    async def test_send_message_clears_dreaming(self):
        ch = self._channel()
        await ch.on_consolidation_started(self._started())
        assert ch._dreaming is not None
        await ch.send_message("hello")       # real output landing clears the dot first
        assert ch._dreaming is None

    @pytest.mark.asyncio
    async def test_turn_begin_replaces_dreaming_with_thinking(self):
        from localharness.core.events import Heartbeat
        ch = self._channel()
        await ch.on_consolidation_started(self._started())
        assert ch._dreaming is not None
        await ch.on_heartbeat(Heartbeat(
            agent_id="a", session_id="s", iteration=1, context_utilization_pct=10.0,
        ))
        assert ch._dreaming is None          # a turn beginning clears the dreaming dot…
        assert ch._thinking is not None      # …and the thinking spinner takes the slot
        ch._stop_thinking()

    @pytest.mark.asyncio
    async def test_stop_cleans_up_dreaming(self):
        ch = self._channel()
        await ch.on_consolidation_started(self._started())
        assert ch._dreaming is not None
        await ch.stop()
        assert ch._dreaming is None          # stop() must not leak a running Status thread

    @pytest.mark.asyncio
    async def test_terminal_subscribes_via_bus_and_discord_ignores(self, tmp_path):
        # Terminal wires the dreaming dot through its bus subscription in start(); a
        # representative non-interactive channel (Discord) has no such surface at all —
        # the dot is REPL-terminal-only (the 33.3 thinking-spinner precedent).
        from localharness.dispatch.channel import DispatchChannel
        ch = self._channel()
        ch._history_file = str(tmp_path / ".repl_history")
        await ch.start()
        try:
            await ch.bus.publish(self._started())
            assert ch._dreaming is not None  # delivered via the real bus subscription
        finally:
            await ch.stop()
        assert not hasattr(DispatchChannel, "on_consolidation_started")
        assert not hasattr(DispatchChannel, "on_consolidation_finished")


class TestContextMeter:
    def test_levels_step_with_usage(self):
        from localharness.channels.terminal import _ctx_segments
        levels = {p: _ctx_segments(p)[0][0][0] for p in (20, 55, 72, 88)}
        assert levels == {
            20: "class:ctx-low", 55: "class:ctx-mid",
            72: "class:ctx-high", 88: "class:ctx-crit",
        }

    def test_crit_at_compaction_threshold(self):
        from localharness.channels.terminal import _ctx_segments
        assert _ctx_segments(80)[0][0][0] == "class:ctx-crit"  # summary compaction fires at 80%

    def test_bar_fills_and_width_matches_plaintext(self):
        from localharness.channels.terminal import _ctx_segments
        for pct in (0, 5, 50, 100):
            frags, width = _ctx_segments(pct)
            plain = "".join(text for _, text in frags)
            assert plain.count("█") == min(10, pct // 10)  # filled cells
            assert len(plain) == width  # width must match for border alignment

    def test_clamps_out_of_range(self):
        from localharness.channels.terminal import _ctx_segments
        assert "120%" not in "".join(t for _, t in _ctx_segments(120.0)[0])
        assert _ctx_segments(120.0)[0][0][1].count("█") == 10
        assert _ctx_segments(-5.0)[0][0][1] == ""  # no filled cells below zero


class TestFormatArgsCompact:
    def test_string_truncation(self):
        from localharness.channels.terminal import _format_args_compact
        long_str = "a" * 80
        result = _format_args_compact({"path": long_str})
        assert "..." in result or "\u2026" in result  # ellipsis

    def test_boolean_lowercase(self):
        from localharness.channels.terminal import _format_args_compact
        result = _format_args_compact({"flag": True, "other": False})
        assert "true" in result
        assert "false" in result

    def test_list_compact_when_long(self):
        from localharness.channels.terminal import _format_args_compact
        result = _format_args_compact({"items": [1, 2, 3, 4, 5]})
        assert "[5 items]" in result

    def test_dict_compact(self):
        from localharness.channels.terminal import _format_args_compact
        result = _format_args_compact({"opts": {"a": 1, "b": 2}})
        assert "{2 keys}" in result

    def test_none_becomes_null(self):
        from localharness.channels.terminal import _format_args_compact
        result = _format_args_compact({"val": None})
        assert "null" in result


class TestBurstConsolidation:
    """Consecutive same-family tool calls collapse into ONE live counter line — the
    localharness.dev demo line (`◆ web_search · web_fetch — the open web, a fresh
    window each · 30/30`) becomes real product output instead of a line per call
    (the run-run-run scrollback the site demos had to consolidate by hand; owner
    call 2026-07-02 "consolidate — keep true behavior"). Per-call truth stays on
    the bus ledger (bus-events.jsonl); the channel change is display-only."""

    WEB_FROZEN = "◆ web_search · web_fetch · 3/3"

    @staticmethod
    def _pipe_channel():
        """Non-TTY console: no live frames in the capture, only frozen lines —
        assertions can count occurrences exactly."""
        out = StringIO()
        return make_terminal_channel(out=out, force_terminal=False), out

    @pytest.mark.asyncio
    async def test_web_burst_prints_nothing_until_closed(self):
        ch, out = self._pipe_channel()
        await ch.send_tool_call("web_search", {"query": "DGX Spark specs"})
        await ch.send_tool_result("web_search", "r1\nr2", is_error=False)
        await ch.send_tool_call("web_fetch", {"url": "https://nvidia.com"})
        await ch.send_tool_result("web_fetch", "page", is_error=False)
        assert out.getvalue() == ""  # burst open: no per-call spam, no partial line

    @pytest.mark.asyncio
    async def test_web_burst_freezes_to_demo_line_on_next_tool(self):
        ch, out = self._pipe_channel()
        for tool, arg in (
            ("web_search", {"query": "a"}),
            ("web_fetch", {"url": "b"}),
            ("web_search", {"query": "c"}),  # repeat tool: first-use order kept, no dup
        ):
            await ch.send_tool_call(tool, arg)
            await ch.send_tool_result(tool, "ok", is_error=False)
        await ch.send_tool_call("bash_exec", {"command": "ls"})
        rendered = out.getvalue()
        assert rendered.count(self.WEB_FROZEN) == 1
        assert "✓ web results — UNTRUSTED, treated as data only" in rendered
        assert "✓ web_search" not in rendered  # per-call results absorbed
        assert rendered.index(self.WEB_FROZEN) < rendered.index("bash_exec")

    @pytest.mark.asyncio
    async def test_errors_absorbed_and_annotated(self):
        ch, out = self._pipe_channel()
        for i in range(3):
            await ch.send_tool_call("web_fetch", {"url": f"u{i}"})
            await ch.send_tool_result(
                "web_fetch", "429 Too Many Requests" if i == 1 else "ok", is_error=(i == 1),
            )
        await ch.send_message("done")
        rendered = out.getvalue()
        assert "◆ web_fetch · 3/3 · 1 error" in rendered
        assert "✗" not in rendered      # no red per-call line mid-burst
        assert "429" not in rendered    # detail lives in the bus ledger, not scrollback

    @pytest.mark.asyncio
    async def test_section_reads_burst_has_own_label_and_no_untrusted_note(self):
        ch, out = self._pipe_channel()
        for h in ("5613cfd00330", "695bb3032f1f"):
            await ch.send_tool_call("tool_result_get", {"handle": h})
            await ch.send_tool_result("tool_result_get", "section text", is_error=False)
        await ch.send_message("combined")
        rendered = out.getvalue()
        assert "◆ tool_result_get · 2/2" in rendered
        assert "UNTRUSTED" not in rendered

    @pytest.mark.asyncio
    async def test_interposed_call_splits_bursts(self):
        """The demo sequence: researcher's web burst → ◆ agent search-verifier → the
        verifier's own burst. Each burst freezes with its own honest count."""
        ch, out = self._pipe_channel()
        for i in range(2):
            await ch.send_tool_call("web_search", {"query": f"q{i}"})
            await ch.send_tool_result("web_search", "ok", is_error=False)
        await ch.send_tool_call("agent", {"agent_name": "search-verifier"})
        await ch.send_tool_call("web_fetch", {"url": "docs.nvidia.com"})
        await ch.send_tool_result("web_fetch", "ok", is_error=False)
        await ch.send_message("verdict")
        rendered = out.getvalue()
        assert "◆ web_search · 2/2" in rendered
        assert "◆ web_fetch · 1/1" in rendered
        assert "◆ agent search-verifier" in rendered

    @pytest.mark.asyncio
    async def test_burst_closes_before_streaming(self):
        """send_streaming opens a rich Live — an open burst spinner must freeze first
        (rich allows one live display per console)."""
        out = StringIO()
        ch = make_terminal_channel(out=out)  # force_terminal: exercises the real Status path

        async def tokens() -> AsyncIterator[str]:
            yield "answer"

        await ch.send_tool_call("web_search", {"query": "q"})
        await ch.send_tool_result("web_search", "ok", is_error=False)
        result = await ch.send_streaming(tokens())
        assert result == "answer"
        rendered = out.getvalue()
        assert "· 1/1" in rendered
        assert ch._burst is None

    @pytest.mark.asyncio
    async def test_burst_flushes_on_stop(self):
        ch, out = self._pipe_channel()
        await ch.send_tool_call("web_search", {"query": "q"})
        await ch.stop()
        assert "◆ web_search · 0/1" in out.getvalue()
        assert ch._burst is None

    @pytest.mark.asyncio
    async def test_thinking_indicator_suppressed_during_burst(self):
        """The burst spinner IS the live indicator — a Heartbeat mid-burst must not
        start a second rich live display."""
        from localharness.core.events import Heartbeat
        ch = make_terminal_channel(out=StringIO())
        hb = Heartbeat(agent_id="a", session_id="s", iteration=1, context_utilization_pct=10.0)
        await ch.send_tool_call("web_search", {"query": "q"})
        await ch.on_heartbeat(hb)
        assert ch._thinking is None
        assert ch._context_pct == 10.0  # meter tracking still updates
        await ch.send_message("bye")    # closes burst, stops spinner thread
        assert ch._burst is None

    @pytest.mark.asyncio
    async def test_live_counter_ticks_calls_and_done(self):
        ch, _ = self._pipe_channel()
        await ch.send_tool_call("web_search", {"query": "a"})
        await ch.send_tool_result("web_search", "ok", is_error=False)
        await ch.send_tool_call("web_fetch", {"url": "b"})
        b = ch._burst
        assert b is not None and (b.done, b.calls) == (1, 2)
        assert "· 1/2" in ch._burst_text(b, final=False)
        await ch.stop()

    @pytest.mark.asyncio
    async def test_orphan_family_result_prints_legacy_line(self):
        """A family result with no open burst (shouldn't happen in the sequential
        loop) must never be dropped — falls back to the per-call line."""
        ch, out = self._pipe_channel()
        await ch.send_tool_result("web_fetch", "late result", is_error=False)
        assert "✓ web_fetch" in out.getvalue()

    @pytest.mark.asyncio
    async def test_side_effecting_tools_keep_per_call_lines(self):
        """bash_exec / write / edit / python_exec / agent stay itemized: each command, write and
        hand-off is the user's audit trail, never folded into a counter."""
        ch, out = self._pipe_channel()
        await ch.send_tool_call("bash_exec", {"command": "ls -la"})
        await ch.send_tool_result("bash_exec", "a.py", is_error=False)
        await ch.send_tool_call("write", {"path": "x.py", "content": "a\nb"})
        await ch.send_tool_result("write", "Written 4 bytes", is_error=False)
        rendered = out.getvalue()
        assert "◆ bash_exec ls -la" in rendered
        assert "✓ bash_exec (1 lines)" in rendered
        assert "◆ write x.py (2 lines)" in rendered
        assert "· 1/1" not in rendered

    @pytest.mark.asyncio
    async def test_local_read_walk_is_one_line(self):
        """Owner 2026-09-11: a glob/grep/read walk was two purple lines per call — the
        'all blue/purple eyesore'. Read-only local tools burst like the web family."""
        ch, out = self._pipe_channel()
        for tool, arg in (
            ("glob", {"pattern": "*.py"}), ("glob", {"pattern": "**/*.py"}),
            ("grep", {"pattern": "import"}), ("read", {"path": "a.py"}),
        ):
            await ch.send_tool_call(tool, arg)
            await ch.send_tool_result(tool, "hit", is_error=False)
        await ch.send_message("done")
        rendered = out.getvalue()
        assert "◆ glob · grep · read · 4/4" in rendered
        assert "✓ glob" not in rendered and "◆ glob *.py" not in rendered
        assert "UNTRUSTED" not in rendered  # local reads carry no ingest disclosure

    @pytest.mark.asyncio
    async def test_memory_family_bursts_in_the_memory_hue(self):
        ch, out = self._pipe_channel()
        await ch.send_tool_call("memory_search", {"query": "spark"})
        await ch.send_tool_result("memory_search", "3 facts", is_error=False)
        await ch.send_tool_call("memory_get", {"id": "abc"})
        burst = ch._burst
        assert burst is not None and burst.style == "memory.call"
        assert "[memory.call]◆ memory_search · memory_get[/memory.call]" in ch._burst_text(burst, final=False)
        await ch.send_message("done")
        assert "◆ memory_search · memory_get · 1/2" in out.getvalue()

    @pytest.mark.asyncio
    async def test_verbose_itemizes_every_call_with_its_arguments(self):
        """Owner 2026-09-11: the base UI stays clean; --verbose / /verbose is the breakdown —
        one line per call with its arguments and its own result, no family counters."""
        ch, out = self._pipe_channel()
        ch.verbose = True
        for tool, arg in (
            ("glob", {"pattern": "*.py"}), ("grep", {"pattern": "import"}),
            ("web_search", {"query": "spark"}), ("memory_search", {"query": "gpu"}),
        ):
            await ch.send_tool_call(tool, arg)
            await ch.send_tool_result(tool, "hit\nhit2", is_error=False)
        rendered = out.getvalue()
        for line in ("◆ glob *.py", "✓ glob (2 lines)", "◆ grep import", "◆ web_search spark",
                     "✓ web_search (2 lines)", "◆ memory_search gpu"):
            assert line in rendered
        assert "· 4/4" not in rendered and "· 1/1" not in rendered
        assert ch._burst is None

    @pytest.mark.asyncio
    async def test_verbose_keeps_the_untrusted_disclosure_once_per_turn(self):
        ch, out = self._pipe_channel()
        ch.verbose = True
        for _ in range(2):
            await ch.send_tool_call("web_fetch", {"url": "u"})
            await ch.send_tool_result("web_fetch", "page", is_error=False)
        rendered = out.getvalue()
        assert rendered.count("✓ web results — UNTRUSTED, treated as data only") == 1
        assert rendered.index("✓ web_fetch") < rendered.index("UNTRUSTED")  # after the first result

    @pytest.mark.asyncio
    async def test_verbose_toggled_mid_burst_freezes_the_open_counter_first(self):
        ch, out = self._pipe_channel()
        await ch.send_tool_call("glob", {"pattern": "a"})
        await ch.send_tool_result("glob", "x", is_error=False)
        ch.verbose = True  # /verbose on while a family burst is open
        await ch.send_tool_call("grep", {"pattern": "b"})
        rendered = out.getvalue()
        assert "◆ glob · 1/1" in rendered
        assert "◆ grep b" in rendered
        assert rendered.index("◆ glob · 1/1") < rendered.index("◆ grep b")

    @pytest.mark.asyncio
    async def test_untrusted_note_prints_once_per_user_turn(self):
        """Narration splits one research burst into several; the disclosure prints under the
        first of them only, and again after the next user prompt (a new turn)."""
        ch, out = self._pipe_channel()
        note = "✓ web results — UNTRUSTED, treated as data only"
        for _ in range(3):
            await ch.send_tool_call("web_search", {"query": "q"})
            await ch.send_tool_result("web_search", "ok", is_error=False)
            await ch.send_message("narration")  # closes the burst
        assert out.getvalue().count(note) == 1
        await ch.box_echo_prompt("next question")
        await ch.send_tool_call("web_fetch", {"url": "u"})
        await ch.send_tool_result("web_fetch", "ok", is_error=False)
        await ch.send_message("answer")
        assert out.getvalue().count(note) == 2


class TestMarkupSafetyAndCompactCalls:
    """FIX A/B/C — regression for the dogfood report where a `write` tool call dumped a
    237-line file body into the chat view AND markup-injection silently ate the code:
    lowercase-leading `[..]` spans are parsed as Rich style tags, so `[j]`/`[i]` vanished
    and `projs = [calc(p) for p in M_DATA]` rendered as `projs =`.

    A: every dynamic value interpolated into a markup-enabled print is escaped, so user/
       model content can never be interpreted as a style tag (our own `[tool.call]` etc.
       stay literal).
    B: content-bearing tool calls collapse to one summary line — write/edit show
       `<tool> <path> (<n> lines)`, every other tool caps its arg preview to one line.
    C: the result label never claims a line count it can't back up."""

    @staticmethod
    def _pipe():
        # non-TTY: plain text, no ANSI, no live frames — exact substring assertions
        out = StringIO()
        return make_terminal_channel(out=out, force_terminal=False), out

    @pytest.mark.asyncio
    async def test_write_call_collapses_to_one_summary_line_body_absent(self):
        # content BEFORE path — the arg ordering that made _get_key_arg dump the body
        body = "\n".join(
            ["import data", "projs = [calc(p) for p in M_DATA]"]
            + [f"row[{i}] = x[j] + y[i]  # line {i}" for i in range(198)]
        )
        assert body.count("\n") == 199  # exactly 200 lines
        ch, out = self._pipe()
        await ch.send_tool_call("write", {"content": body, "path": "docs/sim.py"})
        rendered = out.getvalue()
        assert rendered.strip().count("\n") == 0                # ONE line, not 200
        assert "◆ write docs/sim.py (200 lines)" in rendered    # path + honest size hint
        assert "calc(p) for p in M_DATA" not in rendered        # body never dumped
        assert "# line 150" not in rendered

    @pytest.mark.asyncio
    async def test_dynamic_brackets_render_verbatim_not_swallowed(self):
        # the exact corruption from the report: lowercase-leading [..] are parsed as
        # style tags and eaten unless escaped. A non-write tool's arg IS rendered.
        cmd = "projs = [calc(p) for p in M_DATA]; a = x[j]; b = y[i]"
        ch, out = self._pipe()
        await ch.send_tool_call("bash", {"command": cmd})
        rendered = out.getvalue()
        assert "[calc(p) for p in M_DATA]" in rendered   # survived verbatim
        assert "x[j]" in rendered
        assert "y[i]" in rendered

    @pytest.mark.asyncio
    async def test_long_non_write_arg_truncated_to_one_line(self):
        cmd = "echo " + "A" * 200
        ch, out = self._pipe()
        await ch.send_tool_call("bash", {"command": cmd})
        rendered = out.getvalue()
        assert rendered.strip().count("\n") == 0     # one line
        assert "…" in rendered                  # ellipsis marks the truncation
        assert "A" * 200 not in rendered             # full arg body not shown
        assert "echo AAAA" in rendered               # prefix preserved

    @pytest.mark.asyncio
    async def test_write_result_label_omits_misleading_count(self):
        ch, out = self._pipe()
        # write returns a status line ("Written N bytes"), NOT the file body — old code
        # printed "(1 lines)", implying one line was written.
        await ch.send_tool_result(
            "write", "Written 5678 bytes to /abs/docs/sim.py", is_error=False,
        )
        rendered = out.getvalue()
        assert "✓ write" in rendered      # ✓ write
        assert "lines)" not in rendered        # never a fabricated line count

    @pytest.mark.asyncio
    async def test_model_text_markup_prints_literally(self):
        ch, out = self._pipe()
        await ch.send_message("Result: [bold]not-a-style[/bold] and score[42]")
        rendered = out.getvalue()
        assert "[bold]not-a-style[/bold]" in rendered   # printed, not applied as a style
        assert "score[42]" in rendered


# ---------------------------------------------------------------------------
# #73: agent delegation-outcome receipts. Every `agent` completion prints a
# truthful, harness-rendered line whose status comes from the TOOL RESULT
# (is_error) — so the model can't pass its own prose off as the subagent's
# ("the joke-writer gave me that one!") when the delegation actually failed.
# Driven through the real on_action/on_observation dispatch seam (base.py).
# ---------------------------------------------------------------------------


def _agent_action(delegate: str, task: str = "Write three puns about databases.", tc: str = "tc1", **extra):
    from localharness.core.events import Action
    return Action(
        agent_id="orchestrator", session_id="s1", action_type="tool_call",
        tool_call_id=tc, tool_name="agent",
        tool_params={"agent_id": delegate, "task": task, **extra},
    )


def _agent_observation(output: str, error: str | None, tc: str = "tc1", **extra):
    from localharness.core.events import Observation
    return Observation(
        agent_id="orchestrator", session_id="s1", observation_type="tool_result",
        tool_call_id=tc, tool_name="agent", output=output, error=error, **extra,
    )


# loop.py sets BOTH Observation fields to '[tool error] <msg>' on a tool failure.
_FAIL_MSG = "[tool error] Agent 'joke-writer' failed: boom"


class TestAgentDelegationReceipt:
    def _pipe(self):
        out = StringIO()
        return make_terminal_channel(out=out, force_terminal=False), out

    @pytest.mark.asyncio
    async def test_success_receipt_names_delegate_and_says_completed(self):
        ch, out = self._pipe()
        await ch.on_action(_agent_action("joke-writer"))
        await ch.on_observation(_agent_observation(output="Three puns: ...", error=None))
        rendered = out.getvalue()
        assert "◆ agent joke-writer — completed" in rendered  # ◆ … — completed
        assert "FAILED" not in rendered

    @pytest.mark.asyncio
    async def test_failure_receipt_says_failed_with_first_line_detail(self):
        ch, out = self._pipe()
        await ch.on_action(_agent_action("joke-writer"))
        await ch.on_observation(_agent_observation(output=_FAIL_MSG, error=_FAIL_MSG))
        rendered = out.getvalue()
        assert "◆ agent joke-writer — FAILED:" in rendered
        assert "Agent 'joke-writer' failed: boom" in rendered  # honest detail from the result
        assert "[tool error]" not in rendered  # loop-internal prefix stripped from the receipt
        assert "completed" not in rendered

    @pytest.mark.asyncio
    async def test_failure_is_error_styled_success_is_not(self):
        # TTY mode: a dropped delegation must be visually unmissable — the failure line
        # carries the error style (bold red, \x1b[1;31m); success does not.
        so, fo = StringIO(), StringIO()
        cs = make_terminal_channel(out=so, force_terminal=True)
        cf = make_terminal_channel(out=fo, force_terminal=True)
        await cs.on_action(_agent_action("joke-writer"))
        await cs.on_observation(_agent_observation(output="done", error=None))
        await cf.on_action(_agent_action("joke-writer"))
        await cf.on_observation(_agent_observation(output=_FAIL_MSG, error=_FAIL_MSG))
        assert "\x1b[1;31m" in fo.getvalue()      # bold red on failure
        assert "\x1b[1;31m" not in so.getvalue()  # success is not error-styled

    @pytest.mark.asyncio
    async def test_status_comes_from_result_flag_not_prose(self):
        # The honesty spine (#73): status is a function of is_error, never of the text.
        # A SUCCESS whose text is full of doom still reads 'completed'.
        ch, out = self._pipe()
        await ch.on_action(_agent_action("joke-writer"))
        await ch.on_observation(_agent_observation(
            output="could not find one, this failed to amuse anybody", error=None))
        rendered = out.getvalue()
        assert "— completed" in rendered
        assert "FAILED" not in rendered

    @pytest.mark.asyncio
    async def test_a_narrowed_delegation_shows_its_tools_on_both_receipts(self):
        ch, out = self._pipe()
        await ch.on_action(_agent_action("web-researcher", tools=["web_fetch", "mcp:X"]))
        await ch.on_observation(_agent_observation(output="done", error=None))
        await ch.on_action(_agent_action("web-researcher", tools=["web_fetch"]))
        await ch.on_observation(_agent_observation(output=_FAIL_MSG, error=_FAIL_MSG))
        rendered = out.getvalue()
        assert "◆ agent web-researcher (tools: web_fetch, X) — completed" in rendered
        assert "◆ agent web-researcher (tools: web_fetch) — FAILED:" in rendered

    @pytest.mark.asyncio
    async def test_a_long_tool_list_is_cut_with_an_ellipsis(self):
        ch, out = self._pipe()
        names = [f"tool_number_{i}" for i in range(8)]
        await ch.on_action(_agent_action("coder", tools=names))
        await ch.on_observation(_agent_observation(output="done", error=None))
        label = out.getvalue().split("agent coder (")[1].split(")")[0]
        assert len(label) == 60 and label.endswith("…") and label.startswith("tools: tool_number_0, ")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("extra", [{}, {"tools": []}])
    async def test_no_tools_prints_todays_line(self, extra):
        ch, out = self._pipe()
        await ch.on_action(_agent_action("joke-writer", **extra))
        await ch.on_observation(_agent_observation(output="done", error=None))
        assert "◆ agent joke-writer — completed" in out.getvalue()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status,words", [
        ("stuck", "it kept repeating a call"), ("budget_exhausted", "out of budget"), ("killed", "kill file"),
        ("error", "it errored"), ("failed", "no tool calls")])
    async def test_a_child_that_did_not_complete_says_it_stopped_early_and_why(self, status, words):
        ch, out = self._pipe()
        await ch.on_action(_agent_action("web-researcher"))
        await ch.on_observation(_agent_observation(output="SUBAGENT RUN COMPLETE (agent_id=web-researcher, "
                                                   "tool calls: 3).", error=None, delegation_status=status))
        assert f"◆ agent web-researcher — stopped early — {words}" in out.getvalue()
        assert "— completed" not in out.getvalue()

    @pytest.mark.asyncio
    async def test_each_receipt_reads_its_own_call_and_the_text_never_moves_it(self):
        ch, out = self._pipe()
        for output, status in [("partial", "stuck"),
                               ("SUBAGENT RUN STOPPED (agent_id=joke-writer, tool calls: 1, status: stuck).", None),
                               ("done", "completed")]:
            await ch.on_action(_agent_action("joke-writer"))
            await ch.on_observation(_agent_observation(output=output, error=None, delegation_status=status))
        receipts = [line.split(" — ", 1)[-1] for line in out.getvalue().splitlines() if " — " in line]
        assert receipts == ["stopped early — it kept repeating a call", "completed", "completed"]
        assert ch._delegates == {}

    @pytest.mark.asyncio
    async def test_a_nested_delegation_names_each_delegate_on_its_own_receipt(self):
        ch, out = self._pipe()
        await ch.on_action(_agent_action("web-researcher", tc="root"))
        await ch.on_action(_agent_action("search-verifier", tc="child"))
        await ch.on_observation(_agent_observation(output="x", error=None, tc="child", delegation_status="stuck"))
        await ch.on_observation(_agent_observation(output="y", error=None, tc="root", delegation_status="completed"))
        receipts = [line.strip() for line in out.getvalue().splitlines() if " — " in line]
        assert receipts == ["◆ agent search-verifier — stopped early — it kept repeating a call",
                            "◆ agent web-researcher — completed"]


# ---------------------------------------------------------------------------
# In-turn narration: an interstitial llm_response (content alongside tool calls)
# carries the model's progress narration ("pulling the data…"). The terminal
# renders it as one dim line opening the coming chunk of tool activity — cropped,
# capped, and paced so it never walls the turn or double-prints the final answer.
# Driven through the real on_action/on_observation dispatch seam (base.py).
# ---------------------------------------------------------------------------


def _narration_action(content, has_tool_calls=True):
    from localharness.core.events import Action
    return Action(
        agent_id="orchestrator", session_id="s1", action_type="llm_response",
        content=content, has_tool_calls=has_tool_calls,
    )


def _burst_call(tool_name="tool_result_get", tc_id="t1"):
    from localharness.core.events import Action
    return Action(
        agent_id="orchestrator", session_id="s1", action_type="tool_call",
        tool_call_id=tc_id, tool_name=tool_name, tool_params={},
    )


def _burst_result(tool_name="tool_result_get", tc_id="t1", output="data"):
    from localharness.core.events import Observation
    return Observation(
        agent_id="orchestrator", session_id="s1", observation_type="tool_result",
        tool_call_id=tc_id, tool_name=tool_name, output=output,
    )


class TestNarrationLineHelper:
    """_narration_line: first non-empty line, hard-capped, ellipsized; '' when empty."""

    def test_first_nonempty_line_only(self):
        from localharness.channels.terminal import _narration_line
        assert _narration_line("Pulling the data…\nnow building the model") == "Pulling the data…"

    def test_leading_blank_lines_skipped(self):
        from localharness.channels.terminal import _narration_line
        assert _narration_line("\n\n   \nreal content here") == "real content here"

    def test_hard_cap_160_with_ellipsis(self):
        from localharness.channels.terminal import _narration_line
        out = _narration_line("x" * 500)
        assert len(out) == 160
        assert out.endswith("…")
        assert out[:159] == "x" * 159

    def test_short_line_unchanged(self):
        from localharness.channels.terminal import _narration_line
        assert _narration_line("brief") == "brief"

    def test_empty_and_whitespace_return_empty(self):
        from localharness.channels.terminal import _narration_line
        assert _narration_line("") == ""
        assert _narration_line(None) == ""
        assert _narration_line("   \n\t  ") == ""


class TestTurnNarration:
    def _pipe(self, force_terminal=False):
        out = StringIO()
        return make_terminal_channel(out=out, force_terminal=force_terminal), out

    @pytest.mark.asyncio
    async def test_interstitial_narration_renders_dim_line(self):
        ch, out = self._pipe()
        await ch.on_action(_narration_action("Pulling the data…", has_tool_calls=True))
        rendered = out.getvalue()
        assert "· Pulling the data…" in rendered  # · <content>

    @pytest.mark.asyncio
    async def test_final_answer_never_rendered_as_narration(self):
        # THE regression that matters: a tool-less llm_response IS the final answer
        # (rendered by the TaskComplete panel). It must NEVER also print here.
        ch, out = self._pipe()
        await ch.on_action(_narration_action("Here is the final answer.", has_tool_calls=False))
        assert "Here is the final answer." not in out.getvalue()

    @pytest.mark.asyncio
    async def test_empty_content_skipped(self):
        # Reasoning-parser turns legitimately return content="" — nothing to narrate.
        ch, out = self._pipe()
        await ch.on_action(_narration_action("", has_tool_calls=True))
        await ch.on_action(_narration_action("   \n  ", has_tool_calls=True))
        assert out.getvalue().strip() == ""

    @pytest.mark.asyncio
    async def test_long_content_cropped_in_render(self):
        ch, out = self._pipe()
        await ch.on_action(_narration_action("A" * 400, has_tool_calls=True))
        rendered = out.getvalue()
        assert "…" in rendered              # ellipsis present
        assert "A" * 400 not in rendered         # never the full wall of text

    STEP = "### GSD ► QUESTIONING\n\n**Round 1** what exists\n- one command\n\n| Dimension | Score |\n|---|---|\n| Goal | 0.9 |"

    @pytest.mark.asyncio
    async def test_a_step_prints_whole_as_markdown_under_the_narration_mark(self):
        ch, out = self._pipe()
        await ch.on_action(_narration_action(self.STEP))
        rows = [row.rstrip() for row in out.getvalue().splitlines() if row.strip()]
        assert rows[:3] == ["  · GSD ► QUESTIONING", "    Round 1 what exists", "     • one command"]
        assert "Dimension  Score" in out.getvalue() and "Goal       0.9" in out.getvalue()
        assert "###" not in out.getvalue() and "**" not in out.getvalue() and out.getvalue().count("·") == 1

    @pytest.mark.asyncio
    async def test_a_step_wraps_inside_a_narrow_terminal_and_loses_no_word(self):
        from rich.console import Console

        from localharness.channels.terminal import TERMINAL_THEME

        out = StringIO()
        ch = make_terminal_channel()
        ch._console = Console(file=out, force_terminal=False, width=40, theme=TERMINAL_THEME, highlight=False)
        words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november"
        await ch.on_action(_narration_action(f"### Stage\n\n- {words}\n- second"))
        rows = out.getvalue().splitlines()
        assert all(len(row.rstrip()) <= 40 for row in rows) and rows[0].rstrip() == "  · Stage"
        assert " ".join(" ".join(rows).split()).count(words) == 1

    @pytest.mark.asyncio
    async def test_two_lines_are_narration_and_show_their_first(self):
        ch, out = self._pipe()
        await ch.on_action(_narration_action("first phase line\nsecond hidden line"))
        assert out.getvalue().splitlines() == ["  · first phase line"]

    @pytest.mark.asyncio
    async def test_a_delegates_text_stays_one_line_however_long(self):
        from localharness.core.events import Action

        ch, out = self._pipe()
        await ch.on_action(Action(agent_id="design-critic", session_id="s1", parent_id="p1", action_type="llm_response",
                                  content=self.STEP, has_tool_calls=True))
        assert out.getvalue().splitlines() == ["  · ### GSD ► QUESTIONING"]

    @pytest.mark.asyncio
    async def test_a_step_prints_even_straight_after_a_narration_line(self):
        ch, out = self._pipe()
        await ch.on_action(_narration_action("Scouting the code."))
        await ch.on_action(_narration_action("Round 2\n- locked\n- scoped"))
        await ch.on_action(_narration_action("a second line of narration"))
        assert [row.strip() for row in out.getvalue().splitlines() if row.strip()] == [
            "· Scouting the code.", "· Round 2", "• locked", "• scoped"]

    @pytest.mark.asyncio
    async def test_a_steps_markup_and_control_characters_are_shown_not_obeyed(self):
        ch, out = self._pipe()
        await ch.on_action(_narration_action("[bold red]not a style[/bold red]\nline two \x1b[31mred\x1b[0m \x07\nline three"))
        shown = out.getvalue()
        assert "[bold red]not a style[/bold red]" in shown and "\x1b" not in shown and "\x07" not in shown

    @pytest.mark.asyncio
    async def test_a_steps_mark_takes_the_agents_declared_colour(self):
        from localharness.cli.theme import AGENT_HUES

        ch = make_terminal_channel()
        ch._console = _recording()
        ch.agent_color = {"orchestrator": "purple"}.get
        await ch.on_action(_narration_action(self.STEP))
        assert _in_colour(ch._console, AGENT_HUES["purple"]) == ["·"]

    @pytest.mark.asyncio
    async def test_no_two_narration_lines_in_a_row(self):
        # Cadence: at most ONE narration line per tool chunk. With no tool result
        # between them, the second narration is suppressed (never two dim lines in a row).
        ch, out = self._pipe()
        await ch.on_action(_narration_action("first phase", has_tool_calls=True))
        await ch.on_action(_narration_action("second phase", has_tool_calls=True))
        rendered = out.getvalue()
        assert "first phase" in rendered
        assert "second phase" not in rendered

    @pytest.mark.asyncio
    async def test_tool_result_reopens_narration(self):
        # Once a tool result has rendered since the last narration, the next narration prints.
        ch, out = self._pipe()
        await ch.on_action(_narration_action("first phase", has_tool_calls=True))
        await ch.on_observation(_burst_result())
        await ch.on_action(_narration_action("second phase", has_tool_calls=True))
        rendered = out.getvalue()
        assert "first phase" in rendered
        assert "second phase" in rendered

    @pytest.mark.asyncio
    async def test_burst_interleaving_order(self):
        # Cadence reads: dim narration → ◆ burst counter → dim narration. The narration
        # opening chunk 2 first freezes chunk 1's open burst counter into scrollback.
        ch, out = self._pipe()
        await ch.on_action(_narration_action("first phase", has_tool_calls=True))
        await ch.on_action(_burst_call())            # opens a burst (silent until close, non-TTY)
        await ch.on_observation(_burst_result())     # ticks the counter + re-opens narration
        await ch.on_action(_narration_action("second phase", has_tool_calls=True))
        rendered = out.getvalue()
        i_n1 = rendered.index("first phase")
        i_burst = rendered.index("tool_result_get")
        i_n2 = rendered.index("second phase")
        assert i_n1 < i_burst < i_n2                 # narration · tools · narration

    @pytest.mark.asyncio
    async def test_narration_is_dim_styled_on_tty(self):
        ch, out = self._pipe(force_terminal=True)
        await ch.on_action(_narration_action("Pulling the data…", has_tool_calls=True))
        assert "\x1b[2m" in out.getvalue()  # muted == dim


@pytest.mark.asyncio
async def test_discord_renders_nothing_for_narration():
    """Non-terminal channels stay silent on interstitial narration: Discord inherits the
    base on_action (tool_call only) — an llm_response reaches NO send path there."""
    from localharness.core.bus import EventBus
    from tests.dispatch_support import build_dispatch_discord

    ch = build_dispatch_discord(EventBus(), allow=(), channels=(), ack="✅")
    calls: list = []

    async def _spy(*a, **k):
        calls.append((a, k))

    ch.send_tool_call = _spy
    ch.send_tool_result = _spy
    ch.send_message = _spy
    ch._send = _spy

    await ch.on_action(_narration_action("Pulling the data…", has_tool_calls=True))
    await ch.on_action(_narration_action("final answer", has_tool_calls=False))
    assert calls == []


@pytest.mark.asyncio
async def test_terminal_subscribes_parse_failed_end_to_end(tmp_path):
    """WIRING, not just the handler: publish ParseFailed on a real bus and require it to
    reach the terminal.

    The 2026-08-05 failure was NOT a missing handler — the loop published ParseFailed the
    whole time and no channel subscribed, so a correct signal died on the bus while the user
    watched a model appear to lie about creating files. Asserting only the handler would
    reproduce exactly that bug: green test, nothing wired."""
    from localharness.core.events import ParseFailed

    out = StringIO()
    ch = make_terminal_channel(out=out, force_terminal=False)
    ch._history_file = str(tmp_path / "hist")
    await ch.start()
    try:
        await ch.bus.publish(ParseFailed(
            agent_id="default", session_id="s1", iteration=2,
            parse_retry_count=2,
            raw_content_preview='<｜DSML｜tool invoke="create_file">',
        ))
    finally:
        await ch.stop()

    printed = out.getvalue()
    assert "not parsed" in printed, printed
    assert "2/3" in printed


async def test_terminal_subscribes_compaction_end_to_end(tmp_path):
    """WIRING, not just the handler — same doctrine as the ParseFailed test above. On
    2026-08-13 a real interactive compaction fired with zero telemetry (ContextManager had
    no bus), so the user watched the model 'forget' with no explanation. Publish the event
    on a real bus and require the terminal to say what the harness did."""
    from localharness.core.events import CompactionTriggered

    out = StringIO()
    ch = make_terminal_channel(out=out, force_terminal=False)
    ch._history_file = str(tmp_path / "hist")
    await ch.start()
    try:
        await ch.bus.publish(CompactionTriggered(
            agent_id="default", session_id="s1", iteration=21,
            pre_usage_fraction=0.743, post_usage_fraction=0.288,
            stages_modified=[],
        ))
    finally:
        await ch.stop()

    printed = out.getvalue()
    assert "context compacted" in printed, printed
    assert "74%" in printed and "29%" in printed


@pytest.mark.asyncio
async def test_discord_subscribes_parse_failed(monkeypatch):
    """WIRING for the Discord half — a dispatch run has nobody at a terminal, so if this
    subscription is dropped the failure goes silent exactly the way it did on 2026-08-05.

    Drives the real DispatchChannel.start() against the shared fake discord module so the assertion
    is about the SUBSCRIPTION LIST, not the handler. An earlier version of this test called
    on_parse_failed() directly: it passed with the subscribe line deleted, which is the same
    green-test-nothing-wired failure this whole change exists to stop."""
    from localharness.core.events import ParseFailed
    from localharness.core.bus import EventBus
    from tests.dispatch_support import build_dispatch_discord, install_fake_discord

    install_fake_discord(monkeypatch)

    bus = EventBus()
    subscribed: list = []
    real_subscribe = bus.subscribe
    def _spy(event_type, handler, **kw):
        subscribed.append(event_type)
        return real_subscribe(event_type, handler, **kw)
    monkeypatch.setattr(bus, "subscribe", _spy)

    ch = build_dispatch_discord(bus, allow=("1",), channels=(), ack="✅")
    await ch.start()
    try:
        assert ParseFailed in subscribed, subscribed
    finally:
        await ch.stop()


# ---------------------------------------------------------------------------
# Rate-note colorizing (/model listings + swap messages)
# ---------------------------------------------------------------------------


class TestRateNoteColorizing:
    def test_colorize_helper_styles_each_note_by_band(self):
        """Text SPANS carry the band styles; everything else stays literal (no markup
        parsing — brackets and model names cannot inject styles)."""
        from localharness.channels.terminal import _colorize_rate_notes

        t = _colorize_rate_notes(
            "1. fast [31.0 t/s measured]  2. mid [~25 t/s measured]  3. slow [17.0 t/s measured]"
        )
        styles = [s.style for s in t.spans]
        assert styles == ["green", "yellow", "bold red"]
        assert t.plain.count("t/s measured") == 3
        assert "[31.0 t/s measured]" in t.plain  # literal brackets survive

    def test_colorize_helper_passes_plain_text_through(self):
        from localharness.channels.terminal import _colorize_rate_notes

        t = _colorize_rate_notes("no rates here [active] (serving)")
        assert t.plain == "no rates here [active] (serving)"
        assert t.spans == []

    @pytest.mark.asyncio
    async def test_send_message_colorize_metadata_emits_ansi_color(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_message("deepseek [17.0 t/s measured]",
                              metadata={"style": "system.info", "colorize": "rates"})
        rendered = out.getvalue()
        assert "17.0 t/s measured" in rendered
        assert "\x1b[" in rendered  # force_terminal console emitted a color code

    @pytest.mark.asyncio
    async def test_send_message_without_flag_is_dim_with_no_rate_band(self):
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_message("deepseek [17.0 t/s measured]",
                              metadata={"style": "system.info"})
        rendered = out.getvalue()
        assert "17.0 t/s measured" in rendered
        # the substring alone proves nothing (it survives BOTH branches) — the opt-in gate is
        # what this guards: no colorize flag → the one dim style of system.info and no rate band,
        # on a rate-shaped line (one style run, so the note is not cut out of it).
        assert re.fullmatch(r"\x1b\[2;[\d;]+mdeepseek \[17\.0 t/s measured\]\x1b\[0m\n", rendered), rendered

    @pytest.mark.asyncio
    async def test_send_message_without_flag_keeps_markup_literal(self):
        """The un-flagged path must stay literal text: arbitrary agent/tool text goes to the
        terminal as characters, never as rich markup that could style (or hide) itself, and its
        control sequences never reach the terminal."""
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await ch.send_message("[bold red]not markup[/bold red] \x1b[2J\x1b]52;c;aGk=\x07 17.0 t/s measured",
                              metadata={"style": "system.info"})
        rendered = out.getvalue()
        assert "[bold red]not markup[/bold red]" in rendered
        assert "\x1b[1;31m" not in rendered  # the bold red the markup asks for was not applied
        assert "\x1b[2J" not in rendered and "\x1b]52" not in rendered  # sanitised before it prints
        assert _SGR.sub("", rendered).count("\x1b") == 0


class TestHarnessInfoLines:
    """What the harness's own lines look like: dim, and wrapped under themselves (the REPL's `style` is honoured)."""

    @staticmethod
    async def _printed(content: str, metadata: dict | None = None, *, notice: bool = False) -> list[str]:
        out = StringIO()
        ch = make_terminal_channel(out=out)
        await (ch.send_notice(content, metadata) if notice else ch.send_message(content, metadata=metadata))
        return out.getvalue().splitlines()

    @pytest.mark.asyncio
    async def test_a_200_character_info_line_prints_two_rows_the_second_two_columns_in_and_both_dim(self):
        text = " ".join(["word"] * 40)  # 199 characters
        rows = await self._printed(text, {"style": "system.info"})
        assert len(rows) == 2
        assert all(row.startswith("\x1b[2;") for row in rows)
        first, second = (_SGR.sub("", row) for row in rows)
        assert len(first) <= 120 and first == text[:len(first)].rstrip()
        assert second.startswith("  word") and not second.startswith("   ")
        assert (first + " " + second.strip()) == text  # nothing lost, nothing added

    @pytest.mark.asyncio
    async def test_an_indented_row_hangs_at_its_indent_plus_two(self):
        text = "  1. " + " ".join(["word"] * 40)
        rows = [_SGR.sub("", row) for row in await self._printed(text, {"style": "system.info"})]
        assert rows[0].startswith("  1. word") and rows[1].startswith("    word") and not rows[1].startswith("     ")

    @pytest.mark.asyncio
    async def test_every_line_of_a_message_hangs_on_its_own_and_a_blank_line_stays(self):
        short, long_ = "Models:", "▸ " + " ".join(["word"] * 40)
        rows = [_SGR.sub("", row) for row in await self._printed(f"{short}\n\n{long_}\n{short}", {"style": "system.info"})]
        assert rows[:2] == [short, ""]
        assert rows[2].startswith("▸ word") and rows[3].startswith("  word") and rows[4] == short

    @pytest.mark.asyncio
    async def test_a_path_wider_than_the_console_folds_at_the_edge_and_loses_nothing(self):
        path = "/" + "/".join(["a-long-directory-name"] * 12)  # 265 characters, no space to wrap at
        rows = [_SGR.sub("", row) for row in await self._printed(f"wrote {path}", {"style": "system.info"})]
        assert all(len(row) <= 120 for row in rows)
        assert rows[0] == "wrote" and "".join(row.strip() for row in rows[1:]) == path

    @pytest.mark.asyncio
    async def test_wide_characters_count_as_two_cells(self):
        text = "界" * 70  # 140 cells in 70 characters
        rows = [_SGR.sub("", row) for row in await self._printed(text, {"style": "system.info"})]
        assert len(rows) == 2 and rows[0] == "界" * 60 and rows[1] == "  " + "界" * 10

    @pytest.mark.asyncio
    async def test_a_rate_note_keeps_its_band_and_is_not_dim(self):
        (row,) = await self._printed("deepseek [31.0 t/s measured]", {"style": "system.info", "colorize": "rates"})
        assert row.startswith("\x1b[2;") and "\x1b[32m31.0 t/s measured\x1b[0m" in row  # green, no dim code

    @pytest.mark.asyncio
    async def test_a_name_the_sender_gives_prints_neutral_on_the_dim_line_and_only_as_a_whole_word(self):
        content = "  1. qwen-27b · serving · a data model a · 125.4 t/s measured"
        (row,) = await self._printed(content, {"style": "system.info", "colorize": "rates", "names": ["1. qwen-27b", "a", "(.*)"]})
        assert row.startswith("\x1b[2;") and "\x1b[39m1. qwen-27b\x1b[0m" in row  # normal intensity, the terminal's own colour
        assert row.count("\x1b[39m") == 3 and "\x1b[39ma\x1b[0m" in row  # the name, and the two lone `a`s but not the `a` inside `data`
        assert _SGR.sub("", row) == content and "\x1b[32m125.4 t/s measured" in row  # the band is not dimmed by it

    @pytest.mark.asyncio
    async def test_a_name_that_is_not_a_string_is_still_a_name(self):
        """A model id is whatever the server sent: `[123]` made `re.escape` raise after a launch had landed."""
        (row,) = await self._printed("◆ model ready 123 · 50.9 t/s measured", {"names": [123, None, ""]}, notice=True)
        assert "\x1b[39m123\x1b[0m" in row and _SGR.sub("", row) == "◆ model ready 123 · 50.9 t/s measured"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("colorize", [{}, {"colorize": "rates"}], ids=["plain", "rates"])
    @pytest.mark.parametrize("hostile", [
        "[bold red]x[/bold red]", "[link=http://evil.example]c[/link]", "ev\x1b[2Jil\x1b]52;c;aGk=\x07x",
        "evil\n◆ model switched · pwned", "(?s).*"])
    async def test_a_model_name_a_server_sent_prints_inert_in_a_notice_and_in_the_names_that_bright_it(self, hostile, colorize):
        """The name rides a `notice()` line (sanitised there) and the `names` list (matched, never read as markup, a control
        sequence or a second harness line): one row, the text as `notice()` made it, no style the name asked for."""
        from localharness.channels.base import notice
        line = notice("model", f"ready {hostile}", [f"1 window · {hostile}"], limit=None)
        (row,) = await self._printed(line, {**colorize, "names": [hostile, f"ready {hostile}"]}, notice=True)
        plain = _SGR.sub("", row)
        assert plain == line and plain.count("◆") == 1 and "\x1b" not in plain and "\x07" not in plain
        assert "\x1b[1;31m" not in row and "\x1b]8" not in row  # not the bold red, not the link the markup asked for

    @pytest.mark.asyncio
    async def test_a_notice_prints_dim_and_bands_a_rate_when_asked(self):
        (plain,) = await self._printed("◆ task t1 · /task show", notice=True)
        assert plain.startswith("\x1b[2;") and _SGR.sub("", plain) == "◆ task t1 · /task show"
        (rate,) = await self._printed("◆ model ready x · 50.9 t/s measured", {"colorize": "rates"}, notice=True)
        assert rate.startswith("\x1b[2;") and "\x1b[32m50.9 t/s measured\x1b[0m" in rate

    @pytest.mark.asyncio
    async def test_an_error_line_is_bold_red_and_hangs(self):
        rows = await self._printed("Could not " + " ".join(["word"] * 40), {"style": "system.error"})
        assert len(rows) == 2 and all(row.startswith("\x1b[1;31m") for row in rows)
        assert _SGR.sub("", rows[1]).startswith("  word")

    @pytest.mark.asyncio
    async def test_a_message_with_no_style_prints_without_one_and_a_style_the_theme_lacks_is_ignored(self):
        assert await self._printed("plain text") == ["plain text"]
        assert await self._printed("plain text", {"style": "link http://evil.example"}) == ["plain text"]


def test_suite_pins_terminal_color_env():
    """#131: the color-rendering assertions in this file are only meaningful if the suite owns
    its terminal environment. An ambient NO_COLOR (1 failure) or TERM=dumb (3 failures) used to
    strip the escape codes and redden a correct build. The autouse conftest fixture pins it —
    this test fails if that pinning is ever dropped."""
    import os

    assert os.environ.get("TERM") == "xterm-256color"
    assert "NO_COLOR" not in os.environ
    assert "FORCE_COLOR" not in os.environ


@pytest.mark.parametrize("switch, printed", [({}, True), ({"cannot_ask_notice": False}, False)])
async def test_the_cannot_ask_notice_prints_by_default_and_not_when_switched_off(monkeypatch, tmp_path, switch, printed):
    from rich.console import Console

    from localharness.channels import terminal as terminal_mod
    from localharness.channels.terminal import TerminalChannel
    from localharness.core.bus import EventBus

    monkeypatch.setattr(terminal_mod, "cannot_ask_reason", lambda: "stdin is not a terminal")
    ch = TerminalChannel(EventBus(), {}, history_file=str(tmp_path / "hist"), **switch)
    err = StringIO()
    ch._err_console = Console(file=err, force_terminal=False, width=200)
    await ch.start()
    await ch.stop()

    assert ("permission prompts are disabled on this channel" in err.getvalue()) is printed


async def test_a_link_planted_at_the_history_name_is_not_written_through_and_the_prompt_says_so_once(
        tmp_path, monkeypatch):
    from rich.console import Console

    from localharness.channels import terminal as terminal_mod
    from localharness.channels.terminal import TerminalChannel
    from localharness.core.bus import EventBus
    from localharness.core.private_files import link_refusal

    class _FakeApp:
        async def run_async(self):
            return "typed"

    monkeypatch.setattr(terminal_mod, "_build_input_app", lambda *a, **k: _FakeApp())
    victim = tmp_path / "victim"
    victim.write_text("keep\n")
    link = tmp_path / ".repl_history"
    link.symlink_to(victim)
    ch = TerminalChannel(EventBus(), {}, history_file=str(link))
    err = StringIO()
    ch._err_console = Console(file=err, force_terminal=False, width=400)
    await ch.start()
    assert "is a link" not in err.getvalue(), "a one-shot run shows no prompt, so it says nothing"
    await ch.read_input()
    await ch.read_input()
    ch._history.append_string("what I typed")
    await ch.stop()

    assert victim.read_text() == "keep\n"
    said = link_refusal(link, ", so what you type is not saved", "remove the link, or link the whole config folder instead")
    assert err.getvalue().count(said) == 1


def _recording():
    from rich.console import Console

    from localharness.channels.terminal import TERMINAL_THEME

    return Console(file=StringIO(), force_terminal=False, record=True, width=120, theme=TERMINAL_THEME, highlight=False)


def _in_colour(console, hue: str) -> list[str]:
    """Each run of text the console recorded in this colour, in order. Read from the recorded styles: an escape code depends on the terminal and on what rich rendered first."""
    drawn = console.export_html(inline_styles=True, code_format="{code}", clear=False)
    return re.findall(rf'<span style="color: {hue.lower()}[^"]*">([^<]*)</span>', drawn)


class TestAgentColours:
    """An agent that declares a colour shows it on its name and on the mark of each line it prints; the text is unchanged."""

    @staticmethod
    async def _session(colours: dict[str, str]):
        from localharness.core.events import Action

        ch = make_terminal_channel()
        ch._console = _recording()
        ch.agent_color = colours.get
        await ch.send_tool_call("bash_exec", {"command": "pwd"}, agent_id="orchestrator")
        await ch.send_tool_result("bash_exec", "/x", is_error=False, agent_id="orchestrator")
        await ch.on_action(_agent_action("gsd-planner"))
        await ch.send_tool_call("read", {"path": "ROADMAP.md"}, agent_id="gsd-planner")
        await ch.send_tool_result("read", "x", is_error=False, agent_id="gsd-planner")
        await ch.on_action(Action(agent_id="gsd-planner", session_id="s1", action_type="llm_response",
                                  content="Drafting the plan.", has_tool_calls=True))
        await ch.send_tool_call("bash_exec", {"command": "ls"}, agent_id="gsd-planner")
        await ch.send_tool_result("bash_exec", "a\nb", is_error=False, agent_id="gsd-planner")
        await ch.on_observation(_agent_observation(output="done", error=None))
        return ch._console

    @pytest.mark.asyncio
    async def test_the_text_is_the_same_with_and_without_declared_colours(self):
        plain = (await self._session({})).export_text()
        assert plain == (await self._session({"gsd-planner": "purple", "orchestrator": "cyan"})).export_text()
        assert [row.rstrip() for row in plain.splitlines()] == [
            "  ◆ bash_exec pwd", "  ✓ bash_exec (1 lines)", "  ◆ agent gsd-planner", "  ◆ read · 1/1", "  · Drafting the plan.",
            "  ◆ bash_exec ls", "  ✓ bash_exec (2 lines)", "  ◆ agent gsd-planner — completed"]

    @pytest.mark.asyncio
    async def test_a_delegates_name_and_the_marks_of_its_lines_take_its_colour(self):
        from localharness.cli.theme import AGENT_HUES

        drawn = await self._session({"gsd-planner": "purple"})
        assert _in_colour(drawn, AGENT_HUES["purple"]) == ["gsd-planner", "◆", "·", "◆", "◆"]

    @pytest.mark.asyncio
    async def test_no_declared_colour_or_one_outside_the_palette_paints_nothing(self):
        from localharness.cli.theme import AGENT_HUES

        for colours in ({}, {"gsd-planner": "[bold red]"}):
            drawn = await self._session(colours)
            assert _in_colour(drawn, AGENT_HUES["purple"]) == [] and "◆ agent gsd-planner" in drawn.export_text()

    @pytest.mark.asyncio
    async def test_one_family_of_calls_from_two_agents_is_a_counter_line_each(self):
        out = StringIO()
        ch = make_terminal_channel(out=out, force_terminal=False)
        ch.agent_color = {"gsd-planner": "purple"}.get
        for agent in ("orchestrator", "orchestrator", "gsd-planner"):
            await ch.send_tool_call("read", {"path": "a"}, agent_id=agent)
            await ch.send_tool_result("read", "x", is_error=False, agent_id=agent)
        await ch.send_tool_call("bash_exec", {"command": "ls"}, agent_id="orchestrator")
        assert out.getvalue().splitlines()[:2] == ["  ◆ read · 2/2", "  ◆ read · 1/1"]


class TestArtifactLine:
    """After a result with a tag the terminal says where the file is, once it was checked."""

    @staticmethod
    def _stored(state, data: bytes = b"a,b\n1,2\n"):
        from localharness.core.artifacts import core_roots, write_artifact

        out = StringIO()
        ch = make_terminal_channel(out=out, force_terminal=False)
        ch.artifact_roots = core_roots(state)
        ref = write_artifact(ch.artifact_roots["core"], "core", data, "text/csv")
        path = ch.artifact_roots["core"] / f"{ref.id}.csv"
        return ch, out, ref, path.absolute()

    @pytest.mark.asyncio
    async def test_the_line_holds_the_whole_path_however_narrow_the_console(self, tmp_path):
        ch, out, ref, path = self._stored(tmp_path / ("long-folder-name-" * 8))
        assert len(str(path)) > ch._console.width
        await ch.on_observation(_burst_result("export", output="made").model_copy(update={"artifact": ref}))
        lines = out.getvalue().splitlines()
        assert lines[-1] == f"  artifact: {path}", lines
        assert any("export" in line for line in lines[:-1]), lines  # after the result's own line

    @pytest.mark.asyncio
    async def test_a_call_folded_into_a_burst_closes_it_and_still_says_where(self, tmp_path):
        ch, out, ref, path = self._stored(tmp_path)
        await ch.on_action(_burst_call("read"))
        await ch.on_observation(_burst_result("read").model_copy(update={"artifact": ref}))
        assert [line for line in out.getvalue().splitlines() if line] == ["  ◆ read · 1/1", f"  artifact: {path}"]

    @pytest.mark.asyncio
    async def test_an_agent_result_with_a_tag_says_where_and_its_helpers_tags_are_not_read(self, tmp_path):
        ch, out, ref, path = self._stored(tmp_path)
        await ch.on_action(_agent_action("gsd-planner"))
        await ch.on_observation(_agent_observation("done", None, delegation_artifacts=(ref,)))
        assert "artifact" not in out.getvalue()
        await ch.on_action(_agent_action("gsd-planner", tc="tc2"))
        await ch.on_observation(_agent_observation("done", None, tc="tc2", artifact=ref))
        assert out.getvalue().count(f"  artifact: {path}\n") == 1

    @pytest.mark.parametrize("spoil, why", [
        (lambda path: path.write_bytes(b"other\n"), "it does not match the exported copy"),
        (lambda path: path.unlink(), "it is not there"),
    ], ids=["replaced", "gone"])
    @pytest.mark.asyncio
    async def test_a_copy_that_cannot_be_used_is_said_without_a_path(self, tmp_path, spoil, why):
        ch, out, ref, path = self._stored(tmp_path)
        spoil(path)
        await ch.on_observation(_burst_result("export").model_copy(update={"artifact": ref}))
        printed = out.getvalue()
        assert printed.splitlines()[-1] == f"  artifact {ref.id} could not be delivered: {why}", printed
        assert str(tmp_path) not in printed

    @pytest.mark.asyncio
    async def test_a_bracket_in_the_path_is_printed_as_it_is(self, tmp_path):
        ch, out, ref, path = self._stored(tmp_path / "[red]drafts[0]")
        await ch.on_observation(_burst_result("export").model_copy(update={"artifact": ref}))
        assert out.getvalue().splitlines()[-1] == f"  artifact: {path}"

    @pytest.mark.asyncio
    async def test_an_escape_sequence_in_the_path_is_shown_and_not_sent_to_the_terminal(self, tmp_path):
        try:
            ch, out, ref, path = self._stored(tmp_path / "drafts\x1b[2J")
        except OSError:
            pytest.skip("this filesystem takes no such name")
        await ch.on_observation(_burst_result("export").model_copy(update={"artifact": ref}))
        assert "\x1b" not in out.getvalue()
        assert out.getvalue().splitlines()[-1] == "  artifact: " + str(path).replace("\x1b", "\\x1b")

    @pytest.mark.asyncio
    async def test_a_result_with_no_tag_prints_no_line(self, tmp_path):
        ch, out, _, _ = self._stored(tmp_path)
        await ch.on_observation(_burst_result("export"))
        assert "artifact" not in out.getvalue()
