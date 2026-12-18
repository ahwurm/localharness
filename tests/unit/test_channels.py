

import pytest


@pytest.mark.asyncio
async def test_child_task_complete_not_posted_to_channel():
    """Child-turn completions (parent_id set) must stay internal — their summaries
    return via the agent tool; posting them reads as a premature final answer."""
    from localharness.channels.base import ChannelAdapter
    from localharness.core.events import TaskComplete

    sent = []

    class _Chan(ChannelAdapter):
        async def read_input(self): return None
        async def send_message(self, content, agent_id=None, **kw): sent.append(content)
        async def send_error(self, error, detail=None, agent_id=None, **kw): pass
        async def send_streaming(self, *a, **kw): pass
        async def send_tool_call(self, *a, **kw): pass
        async def send_tool_result(self, *a, **kw): pass
        async def start(self): pass
        async def stop(self): pass

    chan = _Chan(bus=object(), config=object())
    await chan.on_task_complete(TaskComplete(
        agent_id="youtube-summarizer", session_id="s-child", parent_id="parent-sess",
        success=True, summary="child apology", duration_seconds=1.0, iterations=1))
    await chan.on_task_complete(TaskComplete(
        agent_id="default", session_id="s-parent", parent_id=None,
        success=True, summary="the real answer", duration_seconds=1.0, iterations=1))
    assert sent == ["the real answer"]


def _capture_chan():
    """Stub adapter capturing send_message / send_error calls."""
    from localharness.channels.base import ChannelAdapter

    sent, errors = [], []

    class _Chan(ChannelAdapter):
        async def read_input(self): return None
        async def send_message(self, content, agent_id=None, **kw): sent.append(content)
        async def send_error(self, error, detail=None, agent_id=None, **kw): errors.append((error, detail))
        async def send_streaming(self, *a, **kw): pass
        async def send_tool_call(self, *a, **kw): pass
        async def send_tool_result(self, *a, **kw): pass
        async def start(self): pass
        async def stop(self): pass

    return _Chan(bus=object(), config=object()), sent, errors


@pytest.mark.asyncio
async def test_root_turn_failed_posts_error_to_channel():
    """A failed root turn must surface as an error — silence is indistinguishable
    from progress (observed live: 3 llm_error deaths the user never saw)."""
    from localharness.core.events import TurnFailed

    chan, sent, errors = _capture_chan()
    await chan.on_turn_failed(TurnFailed(
        agent_id="default", session_id="s1", parent_id=None,
        reason="llm_error", detail="61441 input tokens exceed max 61440",
        iterations=6, duration_seconds=12.0))
    assert len(errors) == 1
    assert "llm_error" in errors[0][0]
    assert "61441" in (errors[0][1] or "")
    assert sent == []


@pytest.mark.asyncio
async def test_parse_failed_surfaces_to_channel():
    """An unparsed tool call must reach the USER, not just a log.

    Observed 2026-08-05: DeepSeek-V4-Flash emitted correct native tool calls (DSML) for a
    whole session, the harness parsed none of them and rendered each as an assistant message,
    no file was ever created, and the model read as though it had lied about its work. The
    loop already published ParseFailed — nothing in any channel subscribed to it, so the one
    signal that would have explained it went nowhere."""
    from localharness.core.events import ParseFailed

    chan, sent, errors = _capture_chan()
    await chan.on_parse_failed(ParseFailed(
        agent_id="default", session_id="s1", iteration=3,
        parse_retry_count=1,
        raw_content_preview='<｜DSML｜tool invoke="create_file">',
    ))
    assert errors == []          # recoverable: the loop nudges and retries, run continues
    assert len(sent) == 1
    assert "not parsed" in sent[0]
    assert "1/3" in sent[0]      # tells the user this is retry 1, not a dead run
    assert "--jinja" in sent[0]  # names the actual fix, not just the symptom


@pytest.mark.asyncio
async def test_child_turn_failed_posts_status_note_not_error():
    """Child (delegated) failures get a one-line status note: the parent continues
    and still owes the real answer, so no fatal-looking error — but no silence either."""
    from localharness.core.events import TurnFailed

    chan, sent, errors = _capture_chan()
    await chan.on_turn_failed(TurnFailed(
        agent_id="frontend-designer", session_id="s-child", parent_id="parent-sess",
        reason="budget_exceeded", detail="ran out of time",
        iterations=32, duration_seconds=1200.0))
    assert errors == []
    assert len(sent) == 1
    assert "frontend-designer" in sent[0]
    assert "budget_exceeded" in sent[0]


@pytest.mark.parametrize("content,tools,parent,step", [
    ("### Stage\n\n- one\n- two", True, None, True),
    ("first\nsecond\n\n   \n", True, None, False),
    ("one long line " * 40, True, None, False),
    ("### Stage\n\n- one\n- two", True, "p1", False),
    ("### Stage\n\n- one\n- two", False, None, False),
    (None, True, None, False),
])
def test_a_step_is_three_or_more_lines_of_mid_turn_text_from_the_agent_the_person_talks_to(content, tools, parent, step):
    from localharness.channels.base import is_step
    from localharness.core.events import Action

    event = Action(agent_id="orchestrator", session_id="s1", parent_id=parent, action_type="llm_response",
                   content=content, has_tool_calls=tools)
    assert is_step(event) is step


@pytest.mark.asyncio
@pytest.mark.parametrize("shows, kw, sent", [
    (False, dict(verdict="pass", notes=2), False),
    (False, dict(verdict="pass"), False),
    (False, dict(verdict="pass", ending="fixed", blockers=1), False),
    (False, dict(verdict="blocked", ending="asked", blockers=1, finding="x"), False),
    (False, dict(verdict="blocked", blockers=2, finding="x"), True),
    (False, dict(verdict="unreviewed", finding="the critics did not answer"), True),
    (True, dict(verdict="pass", notes=2), True),
    (True, dict(verdict="pass", ending="fixed", blockers=1), True),
    (True, dict(verdict="blocked", ending="asked", blockers=1, finding="x"), True),
    (True, dict(verdict="unreviewed", finding="the critics did not answer"), True),
])
async def test_a_channel_that_hides_review_rows_closes_only_a_reply_that_went_out_unchecked(shows, kw, sent):
    from localharness.channels.base import ChannelAdapter
    from localharness.core.events import TaskComplete

    lines = []

    class _Chan(ChannelAdapter):
        shows_working = shows
        async def read_input(self): return None
        async def send_message(self, content, agent_id=None, **kw): pass
        async def send_error(self, error, detail=None, agent_id=None, **kw): pass
        async def send_streaming(self, *a, **kw): pass
        async def send_tool_call(self, *a, **kw): pass
        async def send_tool_result(self, *a, **kw): pass
        async def send_notice(self, line, metadata=None): lines.append(line)
        async def start(self): pass
        async def stop(self): pass

    await _Chan(bus=object(), config=object()).on_task_complete(TaskComplete(
        agent_id="default", session_id="s", parent_id=None, success=True, summary="the answer",
        duration_seconds=1.0, iterations=1, **kw))
    assert bool(lines) is sent


async def test_the_base_handler_sends_an_unproven_line_before_the_reply_and_a_quiet_channel_after_it():
    from localharness.channels.base import ChannelAdapter
    from localharness.core.events import TaskComplete

    def chan(shows, sent):
        class _Chan(ChannelAdapter):
            shows_working = shows
            async def read_input(self): return None
            async def send_message(self, content, agent_id=None, **kw): sent.append(content)
            async def send_error(self, error, detail=None, agent_id=None, **kw): pass
            async def send_streaming(self, *a, **kw): pass
            async def send_tool_call(self, *a, **kw): pass
            async def send_tool_result(self, *a, **kw): pass
            async def send_notice(self, line, metadata=None): sent.append(line)
            async def start(self): pass
            async def stop(self): pass
        return _Chan(bus=object(), config=object())

    def done(**kw):
        return TaskComplete(agent_id="default", session_id="s", parent_id=None, success=True, summary="the answer",
                            duration_seconds=1.0, iterations=1, **kw)

    line = "◆ reply · unproven: x · say fix, or /task show reply"
    sent = []
    await chan(True, sent).on_task_complete(done(verdict="blocked", blockers=1, finding="x"))
    await chan(True, sent).on_task_complete(done(verdict="pass"))
    assert sent == [line, "the answer", "the answer", "◆ reply pass · /task show reply"]
    sent = []
    await chan(False, sent).on_task_complete(done(verdict="blocked", blockers=1, finding="x"))
    assert sent == ["the answer", line]


def test_the_base_channel_shows_working_and_dispatch_does_not():
    from localharness.channels.base import ChannelAdapter
    from localharness.dispatch.channel import DispatchChannel

    assert ChannelAdapter.shows_working is True and DispatchChannel.shows_working is False


def _failed(parent_id):
    from localharness.core.events import TurnFailed

    return TurnFailed(agent_id="web-researcher", session_id="s", parent_id=parent_id, reason="budget_exceeded",
                      detail="private detail", iterations=2, duration_seconds=1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("shows", [False, True])
async def test_a_childs_failure_line_is_sent_only_where_the_working_shows_and_a_roots_always(shows, caplog):
    chan, sent, errors = _capture_chan()
    chan.shows_working = shows
    with caplog.at_level("INFO", logger="localharness.channels.base"):
        await chan.on_turn_failed(_failed("parent-sess"))
    assert bool(sent) is shows and errors == []
    logged = [r.getMessage() for r in caplog.records if "web-researcher" in r.getMessage()]
    assert logged == ([] if shows else ["subagent web-researcher failed (budget_exceeded) after 2 iterations"])
    assert "private detail" not in caplog.text
    await chan.on_turn_failed(_failed(None))
    assert len(errors) == 1
