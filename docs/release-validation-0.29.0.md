# LocalHarness 0.29.0 validation

Gate build: the release tree, which is 0.28.4 plus external plugins in the Claude Code layout, MCP servers that connect
when you add them, and the version bump. The runs below were made on commit `ec8a96e0f`.

## Unit tests

The gate was `tests/unit` plus `tests/integration` on a clean checkout of `ec8a96e0f`, a detached worktree without
uncommitted files. It printed `25097 passed, 66 skipped, 4 xfailed, 0 failed` in 10:54.

The feature-relevant tests, by slice, each from its own finished run:

| Slice | Files | Result |
| --- | --- | --- |
| MCP client and `/mcp add` trust | eight files | 370 passed, 1 skipped |
| Results from a server's agent | ten files | 543 passed, 2 skipped |
| The plugin unit after review | eight plugin files | 434 passed |
| The MCP, trust and start files of that unit | | 480 passed, 1 skipped |
| Agents, commands and tool names | nine files | 248 passed |
| Session-start commands | twelve files, run twice | 584 passed both times |

## Review

A code review and a security review after each of the five slices. Every critical, major and warning finding was
fixed, each with a failing-first test.

- One security review passed outright: agents and tool names.
- The others asked for changes, and they were made: a server that never answers could hang the start; a reply relayed
  by another agent reached the main agent unmarked; a plugin's folder name could reach the model as harness text; a
  server not shown at the yes could start later; an expanded secret was not masked; a pasted or typed `${VAR}` entry
  connected before its question; the env file's refused names were too few and case-sensitive.

## Goal verification

One per slice, with an end-to-end probe in temporary directories:

- A real stdio server spawned with planted secrets in the environment received neither.
- A 30,000-character result left one saved file and a 2,000-character one none.
- A plugin was installed, enabled, started, changed by one byte (not loaded) and reinstalled (asked again only when a
  server command changed), and nothing of it ran at install.
- A converted agent's tools passed the capability floor.
- A session-start command that slept 300 seconds was killed at its 2-second timeout with no process left.

## Live check

One pass, a person at the terminal driven by an emulator on the served local model, with Context7 over streamable
HTTP, on the final build:

- The add dialog took five answers and no restart.
- The line before `Save?` named the server and its address.
- The server connected on the yes.
- `/mcp` listed it connected with its two tools and the agent that holds them.
- The request ran through that agent, both tools succeeded first time, and the answer carried code from the docs.
- `/mcp remove` left no server in any agent file and no confirmation record.

Verdict of the run: usable. Observed in that run: the remove question appeared only after a key press, which the
changelog's known limitations name.

## Not run

An external plugin on the live `/plugins` screen in a real terminal; an install from a real git remote over the
network; the first-steps run of a third-party plugin on the served model; Ctrl-C during a session-start command at a
real terminal. These are the owner's.

The routing score was not run and gates nothing.

## Privacy

A privacy review of the range found nothing personal.
