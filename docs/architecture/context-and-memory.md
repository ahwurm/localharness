# Context and memory: how localharness manages a small context window

A long session produces more tool output than a local model's context window holds, and an overflowing request fails or loses history without warning. localharness counts every request against the served window, moves bulky tool results behind handles the model can reopen, summarizes old history before the window fills, and carries facts across sessions through a memory plugin that fills a core slot.

On the site: [the window](https://localharness.dev/architecture/#window). Part of the [localharness architecture](README.md).

## The problem

The window holds the system prompt, the tool schemas, the conversation, and room for the reply. Cutting history blindly loses the task, and a session that ends loses what the model learned.

## How it works

**Counting** (`TokenCounter`): counts with the served model's own tokenizer so budgets match the server. vLLM and llama.cpp answer through `/tokenize`; Ollama and LM Studio are counted from the model's local GGUF vocabulary. Otherwise a labeled approximate estimate, inflated by `APPROX_TOKENIZE_SAFETY_FACTOR` (1.5), makes compaction fire early, not late. A local model server can hold a count while it loads a model. LocalHarness waits up to 90 seconds, and with someone at the terminal it then ends the turn and says that the server did not answer.

**The budget** (`TokenBudget`): history may fill the window minus a reply reserve, 4,096 tokens on a normal window. Every trigger below is a fraction of that usable space. `probe_window` reads the served window from the runtime, and `ContextManager.window_overflow` lowers the window for the session if the server refuses a request as too large.

**Packing** (`ContextManager.build_messages`): runs on every request, in this order.

1. **Web eviction** (`_evict_stale_web_results`), at 50% usage: all but the newest two `web_fetch` and `web_search` results become a stub naming the call. The model runs it again to re-read.
2. **Eviction to handles** (`_evict_large_tool_results`): a result over a size threshold, past the newest three, becomes a stub and its body moves to the `ContentStore`. A file the model read gives way at any usage. While the window is under half full, a file read again the same way stays whole. Every other result waits for 50%, when the newest three also give way if they would take over a quarter of the window. The stub names the tool, its first argument, an approximate token count, and a handle; a file's stub adds its type, size, line count, time, path, and first and last words. A big text the model wrote with `write` or `edit` follows the same rule (`_evict_written_bodies`): the request carries a stub in that argument, and the history keeps the text.
3. **Summary compaction** (`SummaryCompactionStage`), at 80%: the model summarizes the middle of the history, keeping the first 4 and last 8 messages, widening the span until usage lands at 60%. At most three summaries fire per turn. The summary replaces the old messages in the session's history and is written to `compact.md`.
4. **Full compaction** (`FullAutoCompactStage`), at 95%: the same summarizer, keeping only the first message and the last two.
5. **Emergency floor** (`_hard_truncate_to_budget`): if the request still does not fit, localharness drops the oldest user exchanges whole, then shrinks the largest bodies to head and tail. The final exchange is never emptied.

**What stays reachable** (`ContentStore`, `tool_result_get`): a handle is a hash of the body, so an unchanged body keeps its handle and the prompt prefix stays stable. The model calls `tool_result_get` with the handle to get the full body back, and a body it restores is not evicted again that turn. A compaction can remove a stub while the model still needs what it named, so localharness ends the last message with one `[out of view: ...]` line: evicted results, big texts the model wrote, loaded documents and pictures or files a tool made whose result has left the window, and pictures or files a helper made (older ones past a size cap are only counted). localharness keeps each entry after a compaction removes its stub.

**Why an open task survives compaction** (`_pack_request`): the task note is not part of the summarized history. After `build_messages` finishes every lossy step, the loop appends the current note as a last, request-local message: one note, not a growing log. [The metaharness](../metaharness.md) explains the note.

**Memory** (`MemorySlot`): core holds one slot of kind `memory` with at most one occupant, and every call into it is contained, so a failing occupant costs a turn its memory section, never the turn. The bundled `memory` plugin fills it by default. Each turn it adds `Division Context` and `Agent Memory` sections to the system prompt, by default a one-line index of facts (`index_mode`). The model reads a body with `memory_get`, searches by meaning with `memory_search`, and saves a fact with `remember` to SQLite, where a new value supersedes the old with history kept. Idle consolidation strengthens what proved relevant; archiving unused facts is off by default. See [the memory plugin page](../plugins/memory.md).

**With memory off**, the slot is empty: no store opens, and no memory tool, `/memory` command, or memory section exists. Eviction, compaction, and `compact.md` are core and keep working.

**The 'cruncher'** answers a question over a document far larger than the window by combining extracts that smaller helpers pulled through granted handles; see [helpers](helpers.md).

## What a user sees

- `context compacted: 91% → 58% of the usable budget (older detail summarized; recent messages kept verbatim)` after a summary fires, and also after an emergency cut.
- `/clear` starts a fresh conversation and empties the content store; settings, memory, and an open task stay. `/task` prints the task's note, and `/memory` browses memory when the plugin is on. There is no `/compact` or `/context`.
- `compact.md` in the agent's state folder holds the latest summary. A new sitting with an empty conversation loads it as prior-session context.
- In the interactive terminal, `context.log` in that folder records emergency cuts and compaction commits.

## Settings

| Key | Default | What it changes |
|---|---|---|
| `agent.context.max_context_tokens` | 131072 | The window planned against; match the served window. |
| `agent.context.compaction_threshold_pct` | 80.0 | Where summary compaction starts. |
| `agent.context.tool_result_eviction` | true | Eviction of bulky results to handles: a file the model read, or a big text it wrote, at any usage, every other result from 50%. |
| `agent.memory.archival.enabled` | false | Archiving unused facts. |

## In the code

- [`agent/context.py`](../../src/localharness/agent/context.py): counting, budget, store, eviction, compaction stages, the floor.
- [`agent/loop.py`](../../src/localharness/agent/loop.py): `_build_request` and `_pack_request`.
- [`tools/builtin/tool_result_get_tool.py`](../../src/localharness/tools/builtin/tool_result_get_tool.py): reopens a handle.
- [`plugins/slot.py`](../../src/localharness/plugins/slot.py): `MemorySlot`.
- [`memory/`](../../src/localharness/memory/): the plugin, store, router, consolidation.

## Questions

**What happens when the context window fills up?** localharness stubs big files the model read and big texts it wrote earlier at any usage, evicts other bulky tool results at 50%, summarizes old history at 80% by default, runs a heavier summary at 95%, and as a last resort drops the oldest exchanges.

**Can the model get back an evicted tool result?** Yes: it calls `tool_result_get` with the handle in the stub. A web result has no handle, so it calls the web tool again.

**Does compaction lose the task the model is on?** No. The task note is attached to each request after compaction, outside the summarized history.

**Does the model remember between sessions?** With the memory plugin on, facts saved with `remember` are recalled later, and the last summary in `compact.md` loads when a sitting starts empty.

## Related

- Previous: [the permission gate](permission-gate.md)
- Next: [helpers](helpers.md)
- Deeper: [the memory plugin](../plugins/memory.md), [the metaharness](../metaharness.md)
