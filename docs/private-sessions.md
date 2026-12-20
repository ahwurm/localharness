# Private sessions

`localharness start --private` keeps nothing of itself when it ends (no record naming the project or answer to its questions); files you had the agent write into the project are yours and stay. It reads config, agent files, skills and the project's instructions as any session does, but no learned memory, and the harness makes nothing in the project but `.localharness/run/` and, with a project layer loaded, an agent file you confirm saving.

**What stays** (on a start with nothing to migrate):

- config migration and backups, the config folder's mode, and the seeded script (`config.yaml`, `config.yaml.bak-*`, `tools/design-screenshot.js`, `tools`)
- the model server with its state and logs, and the model library (`server`, `server/*`, `models/*`, `launch/*`)
- the window floor, the speed ledger, the skill-cue calibration and the inference lock (`server-floor.json`, `speed_stats.json`, `skill_cues.json`, `inference.lock`)
- the machine trust record, and declined offers keyed by binary, digest, posture or host (`trusted_workspaces.yaml`, `declined_workspace_offers.yaml`)
- the `grants.yaml.lock` and `project_records.yaml.lock` sidecars (`grants.yaml.lock`, `project_records.yaml.lock`)
- the embedding model and tiktoken caches, and phone pairing (`embeddings/*`, `tiktoken/*`, `mobile/*`)
- `/model`, `/effort`, `/plugins` and `/mcp`, with their audit rows (`audit.jsonl`, `plugins/*`, `mcp/*`)
- an agent you ask the session to create, saved in the config folder (`agents/*.yaml`)

**The gate's row.** In every mode, before any ask, a private session refuses the agent's writes, edits, removals, moves and links aimed at what a later session would load: an instructions file, anything under `.agents/` or `.localharness/`, and the config folder, except its own scratch. It cannot see where a script, a variable-held path, an extraction or `make` lands a file, so each can leave a file a later session loads.

**What a private session does not hide.** A crash, kill or power cut, or a plugin outliving its stop timeout, leaves the run folder until the next session there removes it; a folder that had no `.localharness/` keeps `.localharness/run/` and its `.gitignore`. That a session ran shows in the model server's log and cache, the speed ledger and file access times; an agent you ask it to create (also in the project's `.localharness/agents/`), a browser sign-in's files and audit line, settings rows and an upgrade's rewrite of agent files, division files and `overrides.yaml` stay; outside the harness remain a command's own leftovers, MCP-server and plugin storage, fetched sites and terminal scrollback; nothing else it ran is recorded, and deleted is not wiped.
