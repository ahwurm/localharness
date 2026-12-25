# The agent harness: how localharness defines an agent and holds it to its limits

An agent that is only a prompt has no limits: nothing says which tools it holds, how long it runs, or whether a cloned repository may widen its permissions. localharness defines an agent in a YAML file with a closed schema, resolves it into the tools, permission policy, and budgets the agent runs under, and refuses what the machine does not allow. The 'agent harness' is the part of the core harness that does this: it defines what an agent is, in config, and holds the agent to its limits through the security machinery.

On the site: [the agent harness](https://localharness.dev/architecture/#agent). Part of the [localharness architecture](README.md).

## The problem

A misspelled key is silently ignored, so a limit the author thought they set never applies. A cloned project carries agent files that loosen the session or send requests to another server. An agent that reads web pages also holds a shell, so injected page text becomes a host action.

## How it works

**An agent file** (`AgentConfig`): one YAML file per agent. The schema sets `extra="forbid"`, so an unknown key is a validation error.

| Field | What it sets |
| --- | --- |
| `name`, `role` | The id (lowercase letters, digits, hyphens) and what the agent does; `role` is the base of its prompt and the description on its card. |
| `model`, `effort`, `temperature`, `max_tokens`, `timeout_seconds` | Model and sampling. `model` and `effort` default to `inherit`; the rest are unset, so the server's defaults apply. |
| `tools` (`ToolConfig`) | `inherit` (default `["global"]`), `add`, `deny`, `mcp_servers`. `deny` always wins. |
| `permissions` (`PermissionConfig`) | `mode` (default `auto`), `deny_patterns`, `workspace_root`, `ask`, `budget`. |
| `skills`, `delegates` | Skills the agent may load; agents its `agent` tool may call. |
| `schedule`, `channel` | A cron schedule (machine-level file only); where results go (default `terminal`). |
| `division`, `context`, `purpose`, `color`, `capabilities`, `tags` | Inherited defaults, window settings, and roster and card labels. |
| `act_guard`, `tools_required`, `baton_gate`, `repetition_guard`, `task_flow`, `max_subagent_depth`, `cruncher`, `role_sections` | Loop guards, critics, and delegation depth (default `2`); see [guards](guards.md). |

**Where files live** (`ConfigLoader.agent_winners`): a project's are in `.localharness/agents/`, a user's in `~/.localharness/agents/`, and plugin agents sit below both. For a shared name the project's file wins, then the machine's, then the plugin's. `agent list` and the loader read the same files in the same order.

**When a project's config loads** (`resolve_workspace_layer`): a `.localharness/` in the current folder or the same git repository loads with no question. One from outside that project loads only after a one-time trust question; with no terminal, it is ignored. An explicit `--config-dir` skips project discovery.

**From file to running agent** (`ConfigLoader.load_agent_file`): localharness validates the YAML, resolves values through agent, division, and org layers, and unions deny patterns from every layer, so an agent never removes an inherited entry.

**Tools** (`ToolRegistry.get_tools_for_agent`): an agent gets the global built-ins plus `tools.add`, minus `tools.deny`. An MCP tool belongs to its server's own agent, `mcp-<server>`, and a specialist that lists one is refused.

**The capability floor** (`assert_no_coresidence`): localharness refuses a toolset that holds a tool declaring `ingest: untrusted` beside one declaring `host: dangerous`, so injected page text cannot reach a shell. The check reads each tool's declaration, never its name, and the loop re-raises the error and does not fall back to an empty toolset. Only machine-level config may switch it off (`org.enforce_capability_floor`).

**Permissions and budgets**: the gate checks every call against the agent's `deny_patterns` and `mode` ([the permission gate](permission-gate.md)). The loop builds a `BudgetTracker` from `permissions.budget.max_actions` and `max_duration_minutes` and stops the turn at either ([guards](guards.md)).

**What a project cannot set**: `HARNESS_GLOBAL_ONLY_FIELDS` lists keys only machine-level config may set, among them `provider.base_url`, `provider.api_key`, `server`, and `extra_endpoints`. An address alone leaks what the agent reads. A project's file may only tighten: `permissions.mode` may only be stricter, `workspace_root` must sit inside the project, `schedule` and `task_flow` are restored from the machine's file, and budgets may only be lowered. A dropped value earns a warning naming the key and file.

**Agent cards** (`AgentCard`, `AgentCardRegistry`): a card holds an agent's name, description, model, and budget. The registry returns one problem per file that did not load. A user's agent file can also start as a helper ([helpers](helpers.md)).

## What a user sees

- `localharness agent create <name> --role "..." --model <m>` writes a file with those three keys. `--global` or `--project` picks the folder, and without either it asks.
- In a session, asking to create an agent starts a conversation that validates the YAML before it asks to save.
- `localharness agent list` prints name, role, and origin (`project`, `machine`, `plugin`); `/agents` lists them in a session.
- `localharness validate` reports parse and field errors per file, with line numbers.
- A file that does not load shows in `agent list` as a line `<path>: <reason>; <fix>` and is left out of the roster.
- A forbidden tool combination raises a `CoResidenceError` naming the tools on each side and advising a split: an agent that ingests, handing results to an agent that acts.

## In the code

- [`config/models.py`](../../src/localharness/config/models.py): `AgentConfig`, `ToolConfig`, `PermissionConfig`.
- [`config/loader.py`](../../src/localharness/config/loader.py): `ConfigLoader`, discovery, layer resolution, global-only and tighten-only rules.
- [`cli/workspace.py`](../../src/localharness/cli/workspace.py): `resolve_workspace_layer`, the trust questions.
- [`cli/agent_cmd.py`](../../src/localharness/cli/agent_cmd.py): `agent create` and `agent list`.
- [`tools/registry.py`](../../src/localharness/tools/registry.py): `get_tools_for_agent`.
- [`tools/capabilities.py`](../../src/localharness/tools/capabilities.py): the capability floor.
- [`orchestrator/cards.py`](../../src/localharness/orchestrator/cards.py): `AgentCard`, `AgentCardRegistry`.

## Questions

**Where do I put an agent's YAML file?** In `.localharness/agents/` in the project, or `~/.localharness/agents/` for every project.

**What happens if an agent file has a typo in a key?** The schema forbids unknown keys, so the file fails validation, and `localharness validate` shows the line.

**Can a cloned repository change my model server or loosen my permissions?** No. `provider.base_url` is read only from machine-level config, and a project's `permissions.mode` may only be stricter.

**Why can one agent not hold both web access and a shell?** Page text could steer the shell, so the capability floor refuses the combination.

## Related

- Previous: [guards](guards.md)
- Next: [the permission gate](permission-gate.md)
- Deeper: [SECURITY.md](../../SECURITY.md)
