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

## `agents/floo-builder.yaml`

An opt-in specialist that builds a web app locally and ships it on
[Floo](https://getfloo.com), which runs production web apps with managed
Postgres, sign-in, scheduled jobs, and file storage. It demonstrates a remote
MCP server in `tools.mcp_servers`: Floo's Streamable HTTP endpoint at
`https://api.getfloo.com/mcp`, authenticated with an API key. LocalHarness does
not run OAuth flows for MCP servers, so the example uses the API-key form, with
the key filled in from the `FLOO_KEY` environment variable at connect time
(never paste the key into the agent file). Floo's tools are held by the
`mcp-floo` server agent, which the orchestrator asks on this agent's behalf.

Validate it any time, no model server or Floo key needed:

```bash
uv run localharness validate examples/agents/floo-builder.yaml
```

To run it for real, set your Floo API key and make the agent available to your
config directory:

```bash
export FLOO_KEY=<your Floo API key>
cp examples/agents/floo-builder.yaml ~/.localharness/agents/
uv run localharness start                             # ask it to build and deploy an app
```

See the [Floo MCP docs](https://getfloo.com/docs/guides/mcp) for the server's
tools and auth options.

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
