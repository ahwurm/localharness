# The event bus: how localharness records every step

Without a record, an agent session is a chat window: what the model asked for, what a tool returned and what the gate decided disappear when the screen scrolls. localharness publishes every step of a turn as a typed, numbered event on one event bus and appends each event to a log on the user's disk, so the terminal, a phone, an editor, memory and the bench all read the same stream and a session can be read back later.

On the site: [the bus](https://localharness.dev/architecture/#bus). Part of the [localharness architecture](README.md).

## The problem

An agentic loop that calls the terminal, memory and a phone page directly has to know all three, and nothing records what happened in one place a user can inspect.

## How it works

**An event** (`BaseEvent` in `core/events.py`): a frozen Pydantic model with an `id`, a `seq`, a `timestamp`, and optional `agent_id`, `session_id` and `parent_id`. An event is immutable; the bus returns a copy with `seq` filled in.

**The event families**: events cover the turn (`TurnStarted`, `TurnCompleted`, `TurnFailed`), the user's input and the answer (`UserMessage`, `TaskComplete`), tool use (`Action` for a call, `Observation` for its result), delegation (`DelegationRequest`, `DelegationResult`, `Escalation`), the permission gate (`PermissionAsked`, `PermissionStaged`, `PermissionResolved`), context (`CompactionTriggered`, `InstructionsChanged`, `ConversationCleared`) and health (`Heartbeat`, `ProviderLost`, `ParseFailed`, `StuckRecovered`).

**Publish** (`EventBus.publish`): assigns the next sequence number under a lock, keeps the event in an in-memory history (at most 10,000 events), appends it to the log, then delivers it. An event that already has a `seq` is refused with `ValueError`. Sequence numbers start at 0 for each bus and rise by one.

**Subscribe** (`EventBus.subscribe`, `EventBus.on`): a handler registers for one event class, matched by class name, optionally filtered by `agent_id` or `session_id`. A handler may be sync or async. A handler that raises is logged and the next one still runs; a handler that runs past `handler_timeout_seconds` (30 seconds by default) is logged and abandoned.

**During a turn**: the agentic loop publishes `TurnStarted`, then an `Action` for each tool call and an `Observation` for each result, `Heartbeat` while it runs, and `TurnCompleted` or `TurnFailed` at the end. The REPL publishes `UserMessage` when the user sends input. The loop still calls the tool registry and the permission gate directly: a tool runs because the loop asked the registry, and a call is allowed because the gate said so. The bus is how the other parts learn what happened, not how the loop gets work done.

**The log**: the bus appends one JSON line per event to `bus-events.jsonl` in the agent's folder, and a second copy to `sessions/<session_id>.jsonl` beside it. Files are created with mode 0600, and a symbolic link at the path is refused rather than followed. A failed append is logged and the turn goes on, unless the caller passed `strict=True`.

**Replay** (`EventBus.replay`): reads `bus-events.jsonl` back as typed events in file order, filtered by `session_id`, `from_seq`, `to_seq` or `event_types`. A line that cannot be parsed, such as a torn write, is skipped rather than raised. `replay_and_resubmit` delivers a session's logged events to the current subscribers, and `wait_for` awaits the next matching event.

**Who reads the stream**: the terminal channel (`TerminalChannel`) renders it; `AcpChannel` turns it into Agent Client Protocol messages for an editor such as Zed; `MobileChannel` forwards every event type to the phone page; `DispatchChannel` posts it to Discord; the memory plugin records `Action`, `Observation` and `UserMessage`; the bench subscribes metric counters to a bus of its own. None of them is named in the loop, so a new reader subscribes and needs no change to it.

**Channels** (`ChannelAdapter` in `channels/base.py`): a channel subscribes to events to present them and hands the REPL the user's input, which the REPL publishes as `UserMessage`. `terminal` and `acp` are core channels; `mobile` and `discord` come from the bundled `mobile` and `dispatch` plugins, which are off by default (`plugins/channels.py`).

## What a user sees

- `bus-events.jsonl` in `agents/<agent>/` under the state folder, one JSON event per line, and `sessions/<session_id>.jsonl` beside it. They are plain text: `jq`, `grep` and a script can read them.
- A session started with `localharness start --private` keeps its state in a run folder that is deleted when the session ends, and the bus stops persisting. The README says a private session keeps no logs; [private sessions](../private-sessions.md) lists what it does not hide.
- The phone page receives the same bytes the session log gets, with `seq` as the stream's event id ([mobile](../mobile.md)).
- Where the rest of a user's data lives: [data residency](../data-residency.md).

## In the code

- [`core/bus.py`](../../src/localharness/core/bus.py): `EventBus`, publish, subscribe, `wait_for`, `replay`, the JSONL append.
- [`core/events.py`](../../src/localharness/core/events.py): the event models, `EVENT_TYPE_MAP` and `deserialize_event`.
- [`channels/base.py`](../../src/localharness/channels/base.py): `ChannelAdapter`.
- [`channels/terminal.py`](../../src/localharness/channels/terminal.py), [`channels/acp.py`](../../src/localharness/channels/acp.py): the terminal and ACP channels.
- [`plugins/channels.py`](../../src/localharness/plugins/channels.py): the names `start --channel` accepts.
- [`cli/start_cmd.py`](../../src/localharness/cli/start_cmd.py): builds a session's bus on `bus-events.jsonl`.

## Questions

**Where does localharness store the event log?** In `bus-events.jsonl` inside the agent's folder, with one file per session under `sessions/`. Both are on the user's disk.

**How do I replay a session?** Build an `EventBus` with the log's path and iterate `replay(session_id=...)`; it yields typed events in file order.

**What happens if the process dies mid-write?** `replay` skips a line it cannot parse and returns the rest.

**Does the agentic loop depend on the bus to run tools?** No. The loop calls the tool registry and the permission gate directly. The bus carries the record of what they did.

**Can a plugin read events?** Yes. A plugin receives the session's bus as `ctx.bus` and subscribes to the event classes it needs.

## Related

- Previous: [helpers](helpers.md)
- Next: [plugins](plugins.md)
- [Mobile plugin](../plugins/mobile.md), [dispatch plugin](../plugins/dispatch.md), [Zed and ACP](../zed.md)
