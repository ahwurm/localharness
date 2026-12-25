# The plugins: how localharness is extended and configured

A harness that builds every feature into its core grows until nobody can read it, and a repository that can change any setting can point the agent at its own server. localharness keeps the core small, ships six features as plugins on the same API that installed plugins use, and reads configuration in layers in which a project may set what the agent does but not where a request or a credential goes.

On the site: [the plugins](https://localharness.dev/architecture/#plugins). Part of the [localharness architecture](README.md).

## The problem

Features such as memory, a phone page or Discord pull in heavy dependencies and network endpoints, and in the core each adds code every user carries. Configuration has a similar risk: a cloned repository carries its own `.localharness/` folder, which loads when a user starts a session there.

## How it works

**The manifest** (`PluginManifest` in `plugins/api.py`): a frozen declaration that core reads before any plugin code runs. It names the plugin and its `kind` (`tools`, `channel`, `memory` or `dev`), whether it is `enabled_by_default` (bundled plugins only), the install extra it needs (`requires_extra`), its dependencies (`requires` load first and must be on; `uses` load first if on), the commands it adds (`cli`, `slash`), the questions `plugins enable` asks (`setup`) and the channel names it provides (`channels`).

**The lifecycle** (`Plugin` and `start_plugins`): core creates each plugin, then runs `configure`, `tools` and `start`, each stage across all plugins in dependency order before the next stage begins. Plugins stop in reverse start order (`stop_plugins`).

**Containment**: every call into plugin code runs inside an exception handler, `SystemExit` included. A plugin that raises is disabled for the session, named in a warning, stripped of the tools and hooks it registered, and every plugin that requires it fails too. localharness keeps running.

**The ports**:
- A tool: `Plugin.tools` returns tools, registered at global scope under the plugin's name.
- A channel: `Plugin.channels` names the channel classes, as the [event bus](event-bus.md) page describes.
- A command: a `cli` descriptor adds `localharness <name>`, a `slash` descriptor adds a command inside a session.
- Health checks: `Plugin.doctor` returns `Check` rows for `localharness doctor`.
- The memory slot: a `MemorySlotPlugin` (kind `memory`) supplies the per-turn memory section, a browse API, a subagent write handle and a query embedder through `MemorySlot`. Core holds at most one occupant, and the slot may be empty. A failing occupant costs a turn its memory section, never the turn.

**The bundled plugins** (`BUILTIN_PLUGINS` in `plugins/builtin.py`):
- `image`: makes pictures with a local ComfyUI server. Off by default. [Page](../plugins/image.md).
- `mobile`: serves the phone page and its event API. Off by default. [Page](../plugins/mobile.md).
- `memory`: persistent memory recalled into each turn. On by default. [Page](../plugins/memory.md).
- `dispatch`: drives a session from Discord. Off by default. [Page](../plugins/dispatch.md).
- `autoresearch`: the experiment loop. On by default. [Page](../plugins/autoresearch.md).
- `browser`: reads JavaScript-rendered pages through a sandboxed headless Chromium. Off by default. [Page](../plugins/browser.md).

**The import rule**: `tests/unit/test_import_direction.py` classifies every `.py` file under `src/localharness` as core or plugin, parses each core file and fails if it imports a plugin module, lazy and `TYPE_CHECKING` imports and `import_module` strings included. The one allowed importer is `plugins/builtin.py`.

**Configuration**: an agent is one YAML file, `agents/<name>.yaml`, validated as `AgentConfig`, which rejects keys it does not know. It sets the `role`, `model`, `effort`, `tools`, `permissions`, `context`, `skills` and more, and may name a `division` whose defaults it inherits. `ConfigLoader` finds the file in the project's `.localharness/agents/` first, then in the machine's config folder. Harness settings merge four sources in order, later winning: the machine's `config.yaml`, the machine's `overrides.yaml`, the project's `config.yaml` and the project's `overrides.yaml`.

**Machine-only keys**: `HARNESS_GLOBAL_ONLY_FIELDS` lists keys only machine-level config may set: `provider.base_url`, `provider.api_key`, `extra_endpoints`, `server`, `org.audit_log_path`, `terminal.keys` and others. They decide where a request or a credential goes, what the harness launches, and what it writes. A project's value is dropped with a warning. Sibling lists cover the permission rules (`ASK_GLOBAL_ONLY_FIELDS`), agent-file keys (`AGENT_GLOBAL_ONLY_FIELDS`), whole agent sections (`AGENT_CORE_GLOBAL_ONLY_SECTIONS`) and keys a project may only lower (`HARNESS_LOWER_ONLY_FIELDS`). A plugin marks its own endpoint, credential and allow-list fields `GLOBAL_ONLY`.

## What a user sees

```bash
localharness plugins list
localharness plugins info <name>
localharness plugins enable <name> [--set key=value] [--workspace]
localharness plugins disable <name> [--workspace]
```

`enable` and `disable` write `overrides.yaml`, never `config.yaml`, and take effect on the next `localharness start`. Inside a terminal session, `/plugins enable <name>` and `/plugins disable <name>` do the same and restart the session to apply it.

To write one, copy [`examples/plugin-template/`](../../examples/plugin-template/README.md): a tool, a command, a slash command, a `doctor` check and two settings. An installed plugin is a Python package with a `localharness.plugins` entry point or a folder under the machine's `plugins/`. Nothing of it is imported until `plugins enable`, which only machine-level config can do. It runs with the user's privileges: read [SECURITY.md](../../SECURITY.md#plugins).

## In the code

- [`plugins/api.py`](../../src/localharness/plugins/api.py): `Plugin`, `PluginManifest`, `PluginContext`, `MemorySlotPlugin`, `Check`.
- [`plugins/lifecycle.py`](../../src/localharness/plugins/lifecycle.py): stage order, containment, stop order, `doctor` rows.
- [`plugins/builtin.py`](../../src/localharness/plugins/builtin.py): `BUILTIN_PLUGINS`.
- [`plugins/slot.py`](../../src/localharness/plugins/slot.py): `MemorySlot`.
- [`cli/plugins_cmd.py`](../../src/localharness/cli/plugins_cmd.py): the `plugins` commands.
- [`tests/unit/test_import_direction.py`](../../tests/unit/test_import_direction.py): the import rule.
- [`config/loader.py`](../../src/localharness/config/loader.py): `ConfigLoader`, the layers and the machine-only lists.
- [`config/models.py`](../../src/localharness/config/models.py): `HarnessConfig`, `AgentConfig`.

## Questions

**How do I turn a localharness plugin off?** Run `localharness plugins disable <name>`, or `/plugins disable <name>` in a terminal session. It writes `overrides.yaml` and applies from the next start; the slash command restarts the session to apply it at once. `--workspace` changes a bundled plugin for one project.

**What happens when a plugin crashes?** localharness disables that plugin and any plugin that requires it for the session, removes its tools, and names it in a startup warning. The session continues.

**Can a plugin change the agentic loop?** A plugin contributes tools, channels, commands, checks, tool-call hooks and the memory slot through its context. Core imports a plugin module only in the bundled list.

**Where do agent files live?** In `agents/<name>.yaml`, in the project's `.localharness/` or the machine's config folder. The project's file wins when both exist.

**Why is my project's `provider.base_url` ignored?** That key is machine-only: localharness drops a project's value with a warning, so a repository cannot choose where requests go.

## Related

- Previous: [the event bus](event-bus.md)
- Next: [the managed runtime](managed-runtime.md)
- [SECURITY.md](../../SECURITY.md)
