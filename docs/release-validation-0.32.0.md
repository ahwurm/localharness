# LocalHarness 0.32.0 validation

Gate build: the release tree, which is 0.31.0 plus `localharness run` (one task with nobody to ask, the reply alone
on standard output, an exit status for each way the turn can end), the `server_unavailable` reason,
`--disposable-machine`, mobile protocol 14, and the version bump. The clean-checkout run below was made on commit
`318075e68`. One commit sits between it and the release commit: a clean install of the built wheel showed the usage
line of `run --help` as `[[TASK]]` on a newer typer. That commit drops the argument's own metavar, so the line reads
`[TASK]` on the locked typer and `[task]` on a newer one, as the other commands' arguments do.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_run_cmd.py`, `test_run_exit_status.py`, `test_disposable_machine.py`, `test_reconnect_loop.py`, `test_reconnect_e2e.py`, `test_client_transport_errors.py`, `test_session_trust.py`, `test_coauthor_consent.py`, `test_context.py`, `test_human_subtype.py`, `test_autoresearch_cli_golden.py`, `test_docs_convergence.py`, `channels/test_mobile_protocol.py`, `test_image_hygiene.py`, `test_deny_union_layers.py`, `test_bench_permission_mode.py`, `integration/test_dispatch_background_start_e2e.py` | 698 passed, 1 skipped |

The backdrop is the whole `tests/` directory on a clean clone of `318075e68`, made the way CI makes it
(`uv sync --extra dev --extra dispatch --extra mobile`, then `pytest -q`). It printed
`1 failed, 26829 passed, 71 skipped, 4 xfailed` in 16:13. The failure is not in this release's code:
`test_plugins_external.py::test_staged_walk_shows_the_installed_path` failed the same way in the 0.31.0 validation
run on this machine. The line it reads is cut when pytest's temporary directory has a long name, and this release
does not touch `plugins/`.

## Live runs against a local model server

`localharness run` was started from the two files in [run.md](run.md), in an empty directory, without
`--disposable-machine`:

- A task that finishes exited 0, and standard output held the reply and nothing else. The same held with the task
  on standard input, and with a reader that closed the pipe at once.
- With `channels.unattended_max_actions: 3` the run exited 3, standard output was empty and standard error named
  the key. The model had sent six tool calls together, and all six ran before the bound stopped the turn.
- In a project nobody had opened, the line named `--trust-project`.
- Behind a proxy that refused connections in the middle of the turn, the run exited 69 in 8 seconds.
- Behind a proxy that accepted the chat request and never answered, it exited 4: after 601 seconds when no response
  headers came, and after 301 when they had.
- Behind a proxy that never answered the token count request, it exited 69. That was wrong, since the server had
  accepted the request; it was fixed before release, and the same run then exited 4 in 22 seconds.

## Not run

- Anything with `--disposable-machine` on a live machine: the waived deny list, the answered asks, the first line.
- The two timings: launch to the first model call of the turn, and one task with reply review on and off.
- A program that drives `run` in a container.
- A first Ctrl-C while a plugin's start-up hook runs.
- Windows.
