# LocalHarness 0.28.4 validation

Gate build: the release tree, which is 0.28.3 plus the change that gives each MCP server an agent of its own, and the
version bump. The runs below were made on commit `e0a172204`.

## Unit tests

The feature-relevant unit tests, on `e0a172204`:

| Files | Result |
| --- | --- |
| `test_mcp.py`, `test_mcp_cmd.py`, `test_registry.py`, `test_capabilities.py`, `test_tool_result_eviction.py`, `test_agent_tool.py`, `test_child_window.py`, `test_routing_gate.py`, `test_core_fence.py`, `test_skills_tool.py`, `test_docs_convergence.py` | 403 passed |

The gate was `tests/unit` plus `tests/integration` on a clean checkout of `e0a172204`, a detached worktree without
uncommitted files. It printed `24341 passed, 66 skipped, 4 xfailed, 0 failed` in 10:55.

## Review

- A code review: 0 critical, 6 warnings, all fixed, each with a failing-first test.
- A security review of the isolation guarantee: one major and three minor findings, all fixed.
- A goal verification: the named tests exist and pass. An end-to-end probe with two fake servers showed that the root
  holds no MCP tool, that each server's agent holds exactly its server's tools plus `skill`, that an agent file
  claiming a server agent's name is refused, and that a server agent's reply reads as outside content.

## Live check

One pass, a person at the terminal driven by an emulator on the served local model, with Context7 over streamable
HTTP:

- `/mcp add` connected and found 2 tools.
- The server connected after one restart and a yes to the changed-configuration question.
- The request ran through `agent mcp-context7`: `context7__resolve-library-id`, then `context7__query-docs`, which was
  rejected twice for null optional arguments and then succeeded. The reply was an answer sourced from the docs.
- `/mcp remove` left no server in any agent file.

Verdict of the run: usable. The rejected `query-docs` calls are in the changelog's known limitations.

## Not run

The routing score (the first-delegation scorer and its twenty prompts) was not run and gates nothing.

## Privacy

A privacy review of the range found nothing personal.
