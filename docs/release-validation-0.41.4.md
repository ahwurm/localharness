# LocalHarness 0.41.4 validation

Gate build: the release tree, which is 0.41.3 plus the CI change of #205 and one fix for a local model server that is
still loading a model (#215, for issue #214): a token count waits for it, and the context budget is not fitted to a model
that is still warming up, with the architecture page saying so, and the version bump.

## How it was found

Reported in #214 by @carlos1112-afk, with the cause (the token counter's fixed 10 second timeout), a patch, and a
controlled reproduction. The reporter measured loads of 11 to 14 seconds on their own server; the 30 and 90 seconds a
count now waits, and the 15 seconds the window probe waits, are the numbers that issue proposed.

Before the fix, a stand-in server that holds `/tokenize` until a wall-clock mark, and lists the model with
`loaded: false` until then, showed the report and three more cases on the 0.41.0 tree, whose counter is the same file
as 0.41.3's:

- A count during a 14 second load failed at 10.0 seconds with "it may have been stopped; restart it".
- A start during a 25 second load raised "`/tokenize` unreachable" after 20 seconds for a server set up as vLLM, and
  settled on approximate counting for the session for one of unknown type.
- A load that began between the counter's two probes switched message-level counting off for the session.
- The window probe read nothing from the entry that said `loaded: false`.

The stand-in was not run against the fixed code. The fixed code is tested by the unit tests below.

## Tests

The `test` check of `.github/workflows/ci.yml` runs `uv run pytest -q` on `ubuntu-latest`, and four shards run the
suite on `windows-latest`. #215 was merged after every required check passed on its last commit:

| Pull request | Commit tested | Run | Result |
| --- | --- | --- | --- |
| #215 | `3f70bc763` | 53032528247 | `test`: 28,936 passed, 0 failed, 276 skipped, 4 xfailed; the four Windows shards passed |
| #215 | `3f70bc763` | 53032528202 | `locked-paths` passed |

That commit sat directly on `4e5324d1f`, the head of `main`, so the tree it tested is the tree `main` had after the
merge (`217e8c046`). The run that covers the release tree with its version bump is the release pull request's own
`test` check; its result is on that pull request.

The suite was also run on the machine this release was prepared on, on the tree of #215 before its last commit, which
changes one comment:

- The eight test files the fix touches (`test_context.py`, `test_reconnect_loop.py`, `test_probe_window.py`,
  `test_repl_model_cmd.py`, `test_startup_egress.py`, `test_start_cmd.py`, `test_doctor_cmd.py`,
  `test_docs_convergence.py`), before the two review commits: 795 passed, 2 skipped.
- The whole suite, as six shards side by side: 28,875 passed, 36 failed, 301 skipped, 4 xfailed. No failure was in a
  file the fix touches. 28 of them failed identically on an untouched `main` checked out beside the branch, and the
  other 8 failed only in the six-way run and passed when their files ran alone. On GitHub the same suite had no
  failure.

The new tests drive a fake clock and a fake opener. None of them sleeps or opens a connection.

## Not run

- Nothing was run against a real model server: not the reporter's, and no llama.cpp router, llama-swap, Ollama or
  LM Studio. The reporter says the failure cannot be forced by timing on their server.
- How those servers hold `/tokenize` while a model loads was not looked up.
- The 28 tests that fail on this machine on `main` as well were not looked into.
- macOS: the suite runs there on push to `main`; that run was still queued when this page was written.
- The holdout scenarios under `bench/scenarios/holdout/` were not run.
- The known limitations of 0.41.3 stand.
