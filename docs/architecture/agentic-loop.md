# The agentic loop: how localharness runs a turn

A local model answers one request at a time, so something has to feed it context, read its reply, run the tools it asked for, and decide when it is done. localharness runs that cycle in `AgentLoop`: a turn builds a request, calls the model, runs the tool calls it returns, and repeats until the model answers without a tool call or a limit stops the turn.

On the site: [the loop](https://localharness.dev/architecture/#loop). Part of the [localharness architecture](README.md).

## The problem

A model reply may carry tool calls in a native field or as tags, may be cut off, and may be empty. Without a loop that handles each shape, a turn stalls, runs a half-written call, or reports success on nothing.

## How it works

**Start** (`AgentLoop.run_turn`, `_run_turn`): localharness creates a `Session` that holds the messages and counters, and publishes `TurnStarted` with a snapshot of the limits. A model error does not raise: it becomes a summary string and a `TurnFailed` event. A tool error becomes the tool result. Esc cancels the turn.

**Prompt** (`base_system_prompt`): localharness builds one leading system message from the role, the date, the working directory, the guardrails, the skills listing, and the index. `_execute_loop` adds the project instructions, plugin sections, and the memory slot, and refreshes that message each turn so no second system message exists. The task goes in as a user message.

**One iteration** (`_execute_loop`), in this order:

1. Messages a user typed during the turn join the history.
2. The kill file is checked, then the budget ([guards](guards.md)).
3. `ContextManager.build_messages` repairs tool-call pairing, evicts large old results, and compacts, so the request fits the context window.
4. A `Heartbeat` event reports context utilization.
5. `LLMClient.stream_complete` calls the model and streams tokens.
6. Thinking tags are stripped, native calls with broken JSON are repaired or dropped, the reply joins the history, and an `Action` (`llm_response`) is published.
7. With no tool call, the reply must pass the checks in [guards](guards.md); if it does, the turn ends.
8. With tool calls, identical ones in one reply run once, and the rest run in order. The registry and the [permission gate](permission-gate.md) are asked first, and a refusal reaches the model as the tool result. Otherwise `ToolRegistry.dispatch` validates the arguments and runs the tool. Each call publishes an `Action` (`tool_call`) and an `Observation` (`tool_result`).
9. The stuck rule reads the new results, and the next iteration starts.

**Reading a tool call** (`_extract_tool_calls`): the mode is the client's `tool_call_mode`, which `LLMClient.detect_capabilities` sets by probing the server. It is `native` when the server returns structured tool calls, and `xml` when the reply holds `<tool_call>` text, the server rejects the `tools` parameter, or the server cannot be reached. A server that accepts `tools` but never calls one gets a second probe with the tag format taught, and stays `native` unless the model answers in tags. In `native` mode the loop reads the `tool_calls` field, and parses tags only when that field is empty and the text contains `<tool_call`. In `xml` mode `FnCallConverter` parses the text: Qwen `<function=...>` blocks, JSON in `<tool_call>`, or the legacy `<name>`/`<parameters>` form. A `text` mode sends no tool schemas.

**Ending**: `run_turn` returns a summary string and sets `last_terminated_reason`:

| `terminated_reason` | Cause | Event |
| --- | --- | --- |
| `complete` | a reply without tool calls is accepted | `TaskComplete`, `TurnCompleted` |
| `budget_actions`, `budget_time` | a limit was reached | `TurnFailed` (`budget_exceeded`) |
| `stuck` | a call repeated a result it held | `Escalation`, `TurnFailed` (`stuck_detected`) |
| `kill_file` | the kill file exists | `TurnFailed` (`kill_file`) |
| `server_unavailable` | the model server is gone | `TurnFailed` (`server_unavailable`) |
| `error` | an API error, timeout, unparseable or empty reply, or repeated degenerate output | `TurnFailed` (`llm_error`; `internal_error` for an unhandled exception) |
| `active_step_blocked` | a pinned active step cannot fit the window | `TurnFailed` (`internal_error`) |

## What a user sees

- [Bus events](event-bus.md): `TurnStarted`, `Heartbeat`, `Action`, `Observation`, `ParseFailed`, `StuckRecovered`, `Escalation`, `ProviderLost`, `TaskComplete`, `TurnCompleted`, `TurnFailed`.
- Built-in tools: `read`, `write`, `edit`, `glob`, `grep`, `bash_exec`, `web_search`, `web_fetch`, `web_page_query`, `chunk`, `load_document`, `export`. `tool_result_get` and `git_read` register only when their store or repository exists.

## Settings

| Key | Default | What it changes |
| --- | --- | --- |
| `permissions.budget.max_actions` | none | tool calls per turn; an interactive terminal runs unbounded |
| `channels.unattended_max_actions` | `100` | the same limit with no local operator attached |
| `permissions.budget.max_duration_minutes` | none | wall-clock minutes per turn |
| `permissions.budget.max_tool_calls` | none | ceiling on dispatched calls; refuses more without ending the turn |
| `permissions.budget.kill_file` | `KILL` | file whose presence stops the turn |
| `max_tokens` (agent) | none | output cap per request; none is sent when unset |
| `provider.reconnect_wait_seconds` | `1800.0` | wait for a lost server; `0` keeps one short retry |

## In the code

- [`agent/loop.py`](../../src/localharness/agent/loop.py): `AgentLoop`, `Session`, `base_system_prompt`, tool-call extraction, reconnect.
- [`agent/context.py`](../../src/localharness/agent/context.py): `ContextManager.build_messages`, compaction, the repeat check.
- [`provider/client.py`](../../src/localharness/provider/client.py): `LLMClient.stream_complete`, the capability probe.
- [`agent/gate.py`](../../src/localharness/agent/gate.py): the check before a tool runs.
- [`tools/registry.py`](../../src/localharness/tools/registry.py): `ToolRegistry.dispatch`.
- [`tools/builtin/__init__.py`](../../src/localharness/tools/builtin/__init__.py): built-in tools.
- [`core/events.py`](../../src/localharness/core/events.py): the events a turn publishes.

## Questions

**How does an AI agentic loop work?** The loop builds a request from the history, calls the model, runs the tool calls in the reply, and appends the results. A reply with no tool call is the answer.

**How does localharness tell a tool call from plain text?** In `native` mode it reads the structured `tool_calls` field. In `xml` mode it parses tags in the text.

**What stops an agent from running forever?** An action limit, a minute limit, a kill file, and the stuck rule, all in [the guards](guards.md).

**What happens if the model server goes down mid-turn?** The loop publishes `ProviderLost` and waits up to `reconnect_wait_seconds` for the server. If it does not return, the turn ends as `server_unavailable`.

## Related

- Previous: [localharness architecture](README.md)
- Next: [the guards](guards.md)
- Then: [the permission gate](permission-gate.md)
