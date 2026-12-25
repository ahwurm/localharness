# The guards: how localharness keeps an agentic loop in bounds

A local model can repeat itself, announce work and stop, emit a half-written tool call, or loop on one result. localharness checks each of these in the loop, so a turn ends, recovers, or refuses a bad call instead of spinning or acting on garbled input.

On the site: [the guards](https://localharness.dev/architecture/#guards). Part of the [localharness architecture](README.md).

## The problem

An agentic loop has no natural brake. A model that repeats one call, or one line hundreds of times, looks like progress to a loop that only counts tool calls. A call cut off at the output limit can parse into valid but wrong arguments, such as a file that ends mid-table. The loop that runs the guards is in [the agentic loop](agentic-loop.md).

## How it works

**Kill file** (`KillWatcher`): checked at the top of every iteration. If the file exists, the turn ends as `kill_file` with the summary "Agent stopped by kill signal after N iterations." The harness never removes the file.

**Budget** (`BudgetTracker`): checked before each model call. At the action or minute limit, the turn makes one last model call with no tools, asking it to sum up, and ends as `budget_actions` or `budget_time`. The summary ends with "[Budget limit reached: ...]". Tool results carry a "[budget: ...]" line that says "wrap up NOW" near a limit. A refused or denied call spends no action.

**Grace finish** (`BudgetTracker.finish_grace`): at the first time limit in a root turn, localharness extends the deadline by 60 seconds or a tenth of the limit, whichever is less, allows three more tool calls, turns thinking off, and tells the model time is up. The next time limit ends the turn.

**Tool-call ceiling** (`max_tool_calls`): a call over this dispatch limit gets a refusal as its tool result, and the turn goes on so the model can answer without more tools.

**Act-guard** (`_ACT_GUARD_NUDGE`): a first reply with zero actions and no tool call is usually "I'll research X" followed by a stop. The loop pushes one nudge, "Execute your plan NOW", once per turn and only for an agent with tools. The nudge offers the word `CONFIRMED` for a task that needs no tools. With `tools_required`, it offers no escape and says the run will be discarded.

**Parse-repair** (`_sanitize_raw_tool_calls`): a native call with truncated argument JSON is closed and re-serialized, and an unrepairable one is dropped with a `ParseFailed` event. When reply text looks like a tool call but none parsed, localharness publishes `ParseFailed` and pushes `_PARSE_FAILURE_NUDGE` with the correct format, up to three times. The fourth failure ends the turn as `error`, with the unparsed text labeled as such, never as an answer.

**Truncation guard** (`_TRUNCATED_TOOL_CALL_FEEDBACK`): when `finish_reason` is `length` and the reply holds tool calls, none run. Each call gets a tool result saying the reply was cut off and to work in smaller pieces, and a configured output cap grows for the retry. A final answer cut the same way gets one re-prompt, if the cap can grow.

**Empty and degenerate replies**: an empty reply gets one re-prompt, then ends the turn as `error`. A generation the provider aborts for repetition is retried once with a presence penalty of 1.5. A bare `CONFIRMED` with nothing to confirm gets one re-prompt.

**Repetition guard** (`detect_degenerate_repetition`): a tool-less reply whose non-empty lines number at least `min_lines` and whose unique-line ratio is at or below `max_unique_ratio` is not accepted. It gets one nudge, and a second such reply ends the turn as `error` with one sample line. Matching is exact.

**Baton gate** (`_baton_closing_announce`): a tool-less reply whose final sentence announces more work ("Now let me read X") gets a nudge to act or answer. A reply ending in a question is skipped, and `max_nudges` bounds the nudges per turn. Later nudges quote the model's sentence.

**Duplicate calls**: identical calls (same name and arguments) in one reply run once. The loop sets no cap on the number of different calls in a reply.

**Stuck rule** (`repeats` in `agent/context.py`): when a call returns a result the model still holds, the request carries `[same result as your identical call N tool results above]` and `StuckRecovered` is published. The next repeat ends the turn as `stuck`: an `Escalation` event, then one no-tools reply summarizing partial work. Not counted: evicted-result stubs, a result that returns after the same call gave another (a cycle, which only gets the pointer), the same result after a successful write-family call, and anything before the user's last message.

## What a user sees

`ParseFailed`, `StuckRecovered`, and `Escalation` events, the budget line, and a `TurnFailed` reason of `budget_exceeded`, `stuck_detected`, or `kill_file`. A guard that ends a turn as `error` sends `TurnFailed` with `llm_error`.

## Settings

| Key | Default | What it changes |
| --- | --- | --- |
| `permissions.budget.max_actions` | none; `channels.unattended_max_actions` is `100` | action limit |
| `permissions.budget.max_duration_minutes` | none | minute limit |
| `permissions.budget.max_tool_calls` | none | dispatch ceiling |
| `permissions.budget.kill_file` | `KILL` | kill file path; `null` turns it off |
| `act_guard` | `true` | the act-guard |
| `tools_required` | `false` | removes the act-guard's `CONFIRMED` escape |
| `baton_gate.enabled`, `baton_gate.max_nudges` | `true`, `1` (1 to 3) | the baton gate |
| `repetition_guard.enabled` | `true` | the repetition guard |
| `repetition_guard.min_lines`, `.max_unique_ratio` | `10`, `0.15` | its thresholds |

## In the code

- [`agent/loop.py`](../../src/localharness/agent/loop.py): `BudgetTracker`, `KillWatcher`, the nudges, and the detectors.
- [`agent/context.py`](../../src/localharness/agent/context.py): `repeats` and the pointer text.
- [`config/models.py`](../../src/localharness/config/models.py): the keys above.

## Questions

**How do I stop a running agent?** Create the kill file (`KILL` in the config directory by default). The turn ends at the next iteration.

**What does "same result as your identical call" mean?** The model repeated a call and got the same result. localharness swaps the copy for a pointer once, and a further repeat ends the turn.

**Can the agent act on a half-written tool call?** Not one cut off at the output limit: that call is not run. An unrepairable call is dropped.

**How do I turn a guard off?** Set `act_guard`, `baton_gate.enabled`, or `repetition_guard.enabled` to `false`. The budget, kill file, and stuck rule have no such switch.

## Related

- Previous: [the agentic loop](agentic-loop.md)
- Next: [the agent harness](agent-harness.md)
