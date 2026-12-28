# LocalHarness 0.41.2 validation

Gate build: the release tree, which is 0.41.1 plus one fix: a model server the harness started on a Mac can be
stopped and switched (#199), with the macOS guide and the bug log saying so, and the version bump.

## How it was found

While #182 to #188 were checked for 0.41.1, reading `provider/server.py` showed that the proof that a pidfile's process
is the harness's own launch came only from `/proc`, which macOS does not have. It is in `BUGS.md` under "Found while
checking, not in any issue". It was found by reading the code, not on a Mac.

## Tests

Every test-suite run this page claims is on GitHub. The `test` check of `.github/workflows/ci.yml` runs
`uv run pytest -q` on `ubuntu-latest`. #199 was merged after that check passed on the pull request's last commit:

| Pull request | Commit tested | Run | Result |
| --- | --- | --- | --- |
| #199 | `e52d93e36` | 52293048084 | passed |

That commit sat directly on 0.41.1's release commit, `667b6ef1b`, so the tree it tested is the tree `main` had after
the merge (`04d485b9d`). The run that covers the release tree with its version bump is the release pull request's own
`test` check; its result is on that pull request.

On macOS, scratch run 52293124930 ran on a throwaway branch: #199 at `e52d93e36` with the open #205 merged in, for its
macOS test support and its list of tests that fail on macOS. It ran `tests/unit/test_macproc.py`,
`tests/unit/test_managed_server.py`, `tests/unit/test_plugins_hooks_ui.py` and `tests/unit/test_serve_cmd.py` on
CPython 3.14:

- `macos-latest`: 104 tests. 95 passed, all 16 of `test_macproc.py` among them. 5 are on #205's list and now pass, which
  that list reports as failures: `test_managed_server.py::test_start_stop_lifecycle`,
  `test_managed_server.py::test_stop_binary_confirms_death_after_sigkill`,
  `test_managed_server.py::test_server_pid_zombie_is_dead`,
  `test_serve_cmd.py::test_serve_writes_its_own_pid_into_the_pidfile_before_the_exec` and
  `test_serve_cmd.py::test_serve_lands_on_the_pending_preset_the_ladder_names`. 4 on the list, in
  `test_plugins_hooks_ui.py`, still fail: they read a session's start time in `config/session_presence.py`, which reads
  `/proc` itself and which #199 does not change.
- `ubuntu-latest`: 104 tests. 99 passed, 5 skipped (the tests in `test_macproc.py` that need macOS), 0 failed.

The whole suite passed on Python 3.12 on the 0.41.1 tree before its version bump: run 52256498070 on `41f64eca9`,
28,855 passed, 0 failed, 231 skipped. The 0.41.1 page was written before that run existed.

## Not run

- The local test suite was not run on the machine this release was prepared on; the runs above are the only test runs
  this page claims.
- No hand test on a real Mac with a real model server. The macOS tests start Python processes that stand in for one.
- Only the four files above ran on macOS. The whole suite was not run on macOS or Windows for this release.
- The holdout scenarios under `bench/scenarios/holdout/` were not run.
- On macOS the harness still cannot tell which process or model file is behind a server that is already running.
- The known limitations of 0.41.1 stand, except the one about stopping a model server on macOS.
