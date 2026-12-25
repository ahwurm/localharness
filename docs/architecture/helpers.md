# The helpers: how localharness delegates work and isolates untrusted content

One agent that fetches pages, reads documents, and edits files fills its context window with raw text, and a page it reads can carry instructions aimed at its shell. localharness hands such work to a helper, a child agent with a fresh context window and a narrowed tool set that returns a summary, and refuses any agent that would hold an ingesting tool beside a host-changing one.

On the site: [the helpers](https://localharness.dev/architecture/#helpers). Part of the [localharness architecture](README.md).

## The problem

Text from outside the machine is also attacker-controllable: an agent that reads it and holds `bash_exec`, `write`, or `edit` turns injected text into a host action. [`SECURITY.md`](../../SECURITY.md) states the rule: "An agent that ingests untrusted content never holds host-mutating tools", and such content "crosses agents only as opaque handles, granted only to agents without host-mutating tools."

## How it works

**Delegation** (`AgentTool`): the model calls `agent` with `agent_id` and `task`. The runner starts a child `AgentLoop` with a fresh `ContextManager`, its own `ContentStore`, and its own tool registry. The child shares the parent's event bus (each child event carries `parent_id`), model client, and permission gate, described in [permission-gate.md](permission-gate.md).

**What comes back** (`DelegationResult`): the child's summary under a `SUBAGENT RUN COMPLETE` header, never its transcript plus the runtime's `status` and tool-call count. A child that did not finish gets a `SUBAGENT RUN STOPPED` header.

**Built-in helpers** (`BUILTIN_AGENT_NAMES`):

- `explore`: reads with `read`, `glob`, `grep`, and `skill`; it cannot write, execute, or delegate.
- `web-researcher`: searches and reads pages with `web_search`, `web_fetch`, and `web_page_query`. The root agent holds no ingesting tool, so web work goes here.
- `search-verifier`: a blind checker given a claim, an entity, and a source URL. It re-fetches the source, returns a JSON verdict, and appends a row to `verification-ledger.jsonl`.
- 'cruncher': answers over a document larger than the window.

**The cruncher** (`dispatch_cruncher_subagent`): the parent calls `load_document`, which keeps the text in its store and returns a handle, then `agent('cruncher', ..., grant_handles=[handle])`. The harness splits the body with `split_lossless` (blank lines, then newlines) and runs a one-handle 'chunk-summarizer' leaf over each piece. The cruncher combines the extracts, in batches first when they exceed a character budget, so no window overflows.

**Granted handles** (`ContentStore`): a child's store reads only the handles in `grant_handles`, through its parent. Origin is sticky: an untrusted body, and anything derived from it, stays untrusted. `assert_grant_target_safe` refuses a grant to a target holding a host-dangerous tool, and only the root agent may grant.

**The capability floor** (`tools/capabilities.py`): `assert_no_coresidence` refuses a toolset holding a tool that declares `ingest: untrusted` beside one that declares `host: dangerous`. It runs wherever a toolset is resolved (`get_tools_for_agent`, `from_allowed`), for every agent. A violating config is not trimmed: the delegation is refused with a message naming both sides. `assert_mcp_isolation` refuses a tool whose declared `group` differs from its server's, floor or not. An MCP tool is held only by its server's agent, `mcp-<server>`, and a specialist that lists one is refused.

**Declarations** (`ToolSchema`): each tool declares `ingest`, `host`, `result_origin`, and `gate_family`. Defaults fail closed: `untrusted`, `dangerous`, `untrusted`, and none, so a tool that declares nothing sits on both sides and no agent may hold it.

**Taint** (`Taint`): reading a saved page under `.localharness/downloads` or an MCP server agent's reply marks the agent. A subagent started inside a marked agent's tool call inherits the mark until its run ends. A marked agent is asked before destructive shell, code execution, an unconfirmed tool script, and edits outside the project. The mark clears on a context reset, or when the person answers "always" on such an ask.

**Depth and budgets**: only `web-researcher` gets its own `agent` tool, to start a `search-verifier`, and only under `max_subagent_depth`. Each child runs on its `org.children_budget` entry; under a finite parent it takes a share of what is left.

**The task note**: an open task's note goes to every helper except the cruncher, search-verifier, and web-researcher ([metaharness](../metaharness.md)).

## Adding your own helper

A user writes `agents/<name>.yaml` in `~/.localharness/agents/` or a project's `.localharness/agents/`; the file name is the agent name (lowercase letters, digits, hyphens). It declares `name`, `role`, `tools`, and `permissions.budget`. Without `tools.add` it holds `read`, `glob`, `grep`, and `git_read`. `agent`, `task`, and `skill` entries are stripped from `tools.add`, so such a helper never delegates. `localharness agent create <name>` writes the file.

## What a user sees

- A call line `◆ agent web-researcher`, then a receipt: `completed`, `stopped early — <reason>` such as `out of budget`, or `FAILED`.
- A refused delegation names the two conflicting tool lists.

## Settings

| key | default | what it changes |
| --- | --- | --- |
| `agent.max_subagent_depth` | `2` (1 to 4) | Nesting depth; `1` disables it |
| `org.children_budget.<entry>` | `explore` 8 actions and 3 min; `web_researcher` 56 and 20 | Each child's ceiling; a project may only lower it |
| `org.enforce_capability_floor` | `true` | The floor; machine-level only |

## In the code

- [`agent/subagent.py`](../../src/localharness/agent/subagent.py): runner, built-in helpers, budgets, cruncher.
- [`tools/builtin/agent_tool.py`](../../src/localharness/tools/builtin/agent_tool.py): `AgentTool`, `BUILTIN_AGENT_NAMES`.
- [`tools/builtin/chunk_tool.py`](../../src/localharness/tools/builtin/chunk_tool.py): `split_lossless`.
- [`tools/capabilities.py`](../../src/localharness/tools/capabilities.py): floor and grant checks.
- [`tools/base.py`](../../src/localharness/tools/base.py): `ToolSchema`.
- [`agent/taint.py`](../../src/localharness/agent/taint.py): `Taint`, the marks.

## Questions

**Why does localharness use helpers?** A helper reads pages in its own window and returns a summary, and the split keeps ingesting tools away from host-changing ones.

**Can a helper run `bash` after reading a web page?** Not by default: the web helpers hold no host-changing tool, and a mixed toolset is refused. Only machine-level `org.enforce_capability_floor: false` turns the check off.

**How does localharness answer over a document bigger than the window?** The cruncher splits it, extracts from each piece in a fresh window, and combines the extracts.

**Does a helper see the parent's conversation?** No. It sees its brief, its tools, and the handles it was granted.

## Related

- Previous: [context-and-memory.md](context-and-memory.md)
- Next: [event-bus.md](event-bus.md)
- Deeper: [`SECURITY.md`](../../SECURITY.md)
