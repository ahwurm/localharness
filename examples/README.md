# Examples

Runnable, validated examples of LocalHarness configuration, and a plugin to copy.

## `agents/hn-monitor.yaml`

A small read-only agent that turns raw Hacker News items into a tight,
link-preserving digest. It demonstrates the anatomy of every agent: identity
and role, model knobs, inherited tool access with a `deny` (no shell),
deny-first permissions, and capability keywords for orchestrator routing.

Validate it any time — no model server needed:

```bash
uv run localharness validate examples/agents/hn-monitor.yaml
```

To run it for real, point LocalHarness at your local model and make the agent
available to your config directory:

```bash
uv run localharness init                              # detect your endpoint + model
cp examples/agents/hn-monitor.yaml ~/.localharness/agents/
uv run localharness start                             # interactive session
```

See [`orchestrator/`](../src/localharness/orchestrator/) for how agents, divisions, and the orchestrator
fit together, and [`tools/`](../src/localharness/tools/) for the tool model used by `tools.add` / `tools.mcp_servers`.

## Limiting an agent: `tools` and `delegates`

An agent holds the tools its `tools` section gives it and may call the agents its `delegates` list names. Both are enforced, not advice: a call to a tool the agent does not hold, or to an agent that is not on the list, is refused. Leave `delegates` out and the agent may call any agent; list some and it may call only those; `[]` leaves it without the `agent` tool.

```yaml
delegates: [web-researcher, cruncher]   # may call these two agents and no other
```

```yaml
delegates: []                           # holds no `agent` tool, so it calls no agent
```

Only the agent a session starts reads `delegates`. A project's `.localharness/agents/<name>.yaml` replaces your file of that name, its role included, but can only narrow what your file sets for `tools` and `delegates`:

- A project's file that sets no `tools` keeps your file's `inherit`, `add` and `deny`.
- One that sets any `tools` key (`mcp_servers` alone included) keeps only the scopes your file lists and, unless yours inherits `global`, only the `add` entries yours lists.
- One that sets no `delegates` keeps your list.

`localharness start` says what it dropped.

## `plugin-template/`

The copyable plugin. It adds one of each thing a plugin can add: a declared tool that saves an image
artifact, a command, a slash command, a `doctor` check and its own settings. It is also a fixture:
the development install includes it and LocalHarness's tests exercise it, so it cannot drift from the
plugin API.

Install it and see it listed — no model server needed:

```bash
uv sync --extra dev                          # installs the example plugin with the dev tools
uv run localharness plugins list             # "example" shows as available, not yet on
```

To turn it on and use it:

```bash
uv run localharness plugins enable example   # a machine-level setting
uv run localharness init                     # first time on this machine: needs your model server
uv run localharness start                    # ask for a swatch
```

The agent can tell you where the swatch was saved: the tool's result names the file.

See [plugin-template/README.md](plugin-template/README.md) for what each part does and a checklist
for copying it.
