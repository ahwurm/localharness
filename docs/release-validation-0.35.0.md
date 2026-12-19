# LocalHarness 0.35.0 validation

Gate build: the release tree, which is 0.34.2 plus the changes that were waiting on `main`, the task note the agent
keeps (the `task` tool's `open`, `check` and `close`, the note in every request, in each reader's brief and in the
brief of `explore` and configured helpers), the removal of the stage pipeline and its `/task` verbs, the higher line a
reply is held at with every fix read again and what is unproven said first, the sentence after a compaction, the first
start's drop of the retired `task_flow` keys, and the version bump.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_spine.py`, `test_spine_readers.py`, `test_task_tool.py`, `test_task_flow_filer.py`, `test_repl_task.py` (where a note is kept and read, the three calls, the readers, `/task`) | 394 passed, 3 skipped |
| `tests/unit -k "scorer or reply_panel or reply_line"` (the line a reply must reach, every fix read again, the line before an unproven reply) | 181 passed |
| `test_subagent_children.py -k spine` (which helpers are given the note, and that a helper's result does not carry it) | 16 passed |
| `test_config_migrate.py` (the first start's drop of the retired keys, the backup, the rewrite that keeps text readable, a file that cannot be written) | 60 passed |
| `test_bench_runner.py` (a task-flow bench run carries the note; scenarios 27 and 28 with a scripted model) | 79 passed |
| `test_docs_convergence.py`, `test_version_source.py` (SECURITY.md, the metaharness page and this changelog entry against the code; one version number) | 190 passed, 1 skipped |

`tests/integration/test_private_session_e2e.py` drives whole sessions with a scripted model: 9 passed.

The backdrop is the whole `tests/` directory on the release tree before the version edits: 26,580 passed, 75 skipped,
4 xfailed, 1 failed. The failure is `test_plugins_external.py::test_staged_walk_shows_the_installed_path`: its expected
line depends on the length of the temporary folder's path, it fails on the build machine on the previous release's
tree as well, and it passes on CI. After the version edits, the tests that pin a release (`test_version_source.py`,
`test_docs_convergence.py`, `test_release_docs.py`) give 192 passed, 1 skipped, and every test that reads the version
(`-k "version or release or changelog or about or banner"` over `tests/`) gives 365 passed, 1 skipped.

## Live

- Nothing in this release was run against a live model. The `task` calls, the readers at `open` and `check`, the
  sentence after a compaction, the note in a helper's brief and bench scenarios 27 and 28 are tested with scripted
  models only. Whether a model opens a task by itself, and whether it acts on the sentence after a compaction, is
  decided in use.

## Not run

- A bench: no scenario was run to claim a number, and the sealed holdout was not opened.
- A real phone, a real Discord server and Zed: the `/task` forms, the lines a task and a held reply print and the
  push titles are tested through the channels' own test doubles.
- The first start's rewrite against a real config folder: temporary folders only.
- Windows.
