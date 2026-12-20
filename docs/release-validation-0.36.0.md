# LocalHarness 0.36.0 validation

Gate build: the release tree, which is 0.35.0 plus the changes that were waiting on `main`, the refusal of a call to a
tool outside an agent's `tools` list before the permission gate, `delegates` in an agent file, the narrowing of a
project's file for one of your agents to your files' `tools` and `delegates`, the corrected `hn-monitor` example, and
the version bump.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_tool_list_rule.py` (the one rule that answers for the list and for the call) | 29 passed |
| `test_shipped_agents_tool_lists.py` (the tool lists of the agents the harness ships) | 18 passed |
| `test_narrowed_root_tool_list.py` (a root that lists only some tools) | 6 passed |
| `test_config_child_tool_list.py` (a helper started from an agent file) | 12 passed |
| `test_gate_loop_wiring.py` (the refusal before the permission gate, in every mode) | 74 passed |
| `test_agent_delegates.py` (`delegates`: the roster, the refusal, the start's notice) | 42 passed |
| `test_project_agent_held_to_machine.py` (a project's file held to your files) | 65 passed |
| `test_tool_list_docs.py` (the changelog entry, the descriptions and the examples against the code) | 11 passed |
| `test_registry.py`, `test_tools.py`, `test_agent_loop.py`, `test_config_loader.py` (beside them) | 14 passed; 98 passed, 2 skipped; 126 passed; 49 passed |
| `test_version_source.py`, `test_docs_convergence.py`, `test_release_docs.py`, `test_tool_list_docs.py` (the tests that pin a release) | 206 passed, 1 skipped |

The backdrop is the whole `tests/` directory on the release tree after the edits: 9 failed, 26,837 passed, 70 skipped,
4 xfailed. The nine failures are seven in `test_skills_cli.py`, `test_agent_cmd.py::test_agent_list_json_output` and
`test_plugins_external.py::test_staged_walk_shows_the_installed_path`. All nine were already failing on the previous
release's tree in this environment and are not in code this release touches.

## Live

- Nothing in this release was run against a live model. The refusal, `delegates` and the held project file are tested
  with scripted models and the real registry. How a model reads the refusal line is decided in use.

## Not run

- A bench: no scenario was run to claim a number, and the sealed holdout was not opened.
- A real phone, a real Discord server and Zed.
- Windows.
