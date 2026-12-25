# The permission gate: how localharness decides a tool call

A model that runs shell commands can be steered by text it read, so a tool call is a request, not an order. localharness passes every call an agent holds through one gate before it runs: pure code decides deny, ask or allow, and only a person answers an ask.

On the site: [the gate](https://localharness.dev/architecture/#gate). Part of the [localharness architecture](README.md).

## The problem

Without a gate, a prompt-injected page becomes a host action, such as a `curl ... | sh`. Asking about everything fails too: a person who answers hundreds of prompts stops reading them. localharness asks rarely, judges by what a call does and what a tool declares, and fails closed.

## How it works

**Registry check** (`ToolRegistry.refusal`): a call to a tool the agent does not hold is refused before the gate.

**The gate** (`PermissionGate.check`): every other call of every agent, subagents included, passes through one gate per session. Read-tier tools get ALLOW at once. If the verdict raises, the call is denied and the traceback is logged.

**The verdict** (`evaluate`): pure code, with no prompt and no write. The order is fixed: DENY, ungrantable ASK, recorded refusal, grant, grantable ASK, ALLOW. The ungrantable checks (destructive shell, protected path, no boundary) run before any grant lookup, so an old grant cannot cover a destructive variant.

**Deny** (`PermissionEvaluator`): `permissions.deny_patterns` take the form `tool_name(arg_glob)` and match with `fnmatch`. A match refuses outright, and no grant or mode overrides it.

**Declarations** (`ToolSchema`): a tool declares `gate_family`, `ingest`, `host` and `result_origin`. The gate classifies by declaration, and by name only for builtins such as `bash_exec` whose parameter it must read. A tool that declares nothing asks and counts as ingesting untrusted content and able to change the host.

**Shell by structure** (`classify_shell`): a command is split into segments. Each segment gets a signature that keeps the flags that change what it does, so a grant on `rm` cannot cover `rm -rf`. A command name computed at runtime asks every time.

**Modes** (`Mode`): `unattended`, `auto`, `trusted`, `guarded` and `read-only`. The default is `auto`, which runs everything except a short blacklist of irreversible actions. A deny pattern or a recorded refusal outranks every mode.

**Grants** (`GrantStore`): an "always" answer is written to `grants.yaml` in the global config folder, keyed by workspace and by a shell signature, directory or tool. It covers that workspace and the folders under it, and lasts until deleted from the file. "Never" is stored as a refusal and denies without asking. Ungrantable requests never write a grant, and `auto` neither reads nor writes grants.

**The asker**: on an ASK the channel's `ask_permission` renders the question. A terminal or Zed dialog waits with no deadline; a channel that cannot hold the question open denies after a timeout. In `auto` and `unattended` the call is parked instead: the model continues without it, and a person answers later. An approval buys one run of that exact call.

**Nobody can answer**: with no asker (a bench run, cron, a pipe), every ASK becomes a DENY the model receives as the tool result.

**The card** (`agent/card.py`): a held call is shown as a card built once and rendered at two sizes. The brief card is three lines, with a fourth when part of the call is cut; the full card adds the whole call, what a yes covers and an edit's diff. `Agent says` is the model's own line, which no verdict reads.

**Helpers and taint**: an agent that read saved pages or an MCP reply is marked, and its severe asks stay asks in every mode. By default an agent that reads untrusted content holds no host-changing tool. See [helpers](helpers.md).

## What a user sees

- A terminal offers `[y]es once   [a]lways here   [n]o   [N]ever here`, or only yes and no when the ask cannot be remembered. Enter, Escape and Ctrl+C mean no, once.
- `/pending` lists parked calls, `/approve N` lets one run once, `/deny N` refuses one.

## What a cloned project can and cannot change

A project's `.localharness/` loads after a once-per-workspace trust question (a no runs `guarded`) and can only tighten the gate: its mode can be stricter than yours, never looser, and its `grants.yaml` is never read. Keys in `HARNESS_GLOBAL_ONLY_FIELDS` (such as `provider.base_url`) and `ASK_GLOBAL_ONLY_FIELDS` (such as `permissions.ask.mcp_trusted_servers`) are dropped with a warning.

Before it loads a project, `localharness start` calls `decide_project_trust`: a project's MCP servers start only when it is trusted, and only the set you approved. `decide_machine_trust` asks once before a launch setting or looser permission in the machine's own files applies.

## Settings

| Key | Default | What it changes |
|---|---|---|
| `permissions.mode` | `auto` | The session mode. |
| `permissions.deny_patterns` | shipped list | Calls refused outright. |
| `permissions.ask.network_hosts` | `false` | Asks on a first fetch from each host. |
| `permissions.ask.timeout_s` | unset | How long a channel that cannot hold the question waits. |

## In the code

- [`agent/gate.py`](../../src/localharness/agent/gate.py): `PermissionGate.check`, parking, grants, the asker.
- [`agent/verdict.py`](../../src/localharness/agent/verdict.py): `evaluate`.
- [`agent/permissions.py`](../../src/localharness/agent/permissions.py): deny patterns.
- [`agent/shell_classify.py`](../../src/localharness/agent/shell_classify.py) and [`agent/card.py`](../../src/localharness/agent/card.py): shell parsing and the card.
- [`tools/base.py`](../../src/localharness/tools/base.py) and [`tools/capabilities.py`](../../src/localharness/tools/capabilities.py): declarations and the capability floor.
- [`config/loader.py`](../../src/localharness/config/loader.py): the global-only key lists.

## Questions

**Does every tool call go through the permission gate?**
Every call to a tool the agent holds does, subagents included. The registry refuses the rest first.

**What happens when no one is there to approve a call?**
The call is denied with `needs human approval; this channel cannot ask`. `permissions.mode: unattended` allows most asks for such runs and is never a default.

**Why does the gate judge a tool by declaration and not by name?**
A name is chosen by whoever wrote the tool, and a missing declaration fails closed.

**Can a cloned repository switch off the gate?**
It cannot loosen the mode or pre-approve a command. [SECURITY.md](../../SECURITY.md) lists what is not covered.

## Related

- Previous: [the agent harness](agent-harness.md)
- Next: [context and memory](context-and-memory.md)
- Deeper: [SECURITY.md](../../SECURITY.md)
