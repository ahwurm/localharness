# LocalHarness 0.29.2 validation

Gate build: the release tree, which is 0.29.1 plus the Strata runtime work already listed in the changelog, secret
masking, and the version bump.

## Unit tests

The feature-relevant unit tests, in the release tree:

| Files | Result |
| --- | --- |
| `test_secret_masking.py`, `test_secret_masking_session.py`, `test_docs_convergence.py` | 200 passed, 1 skipped |
| the above plus `test_start*.py`, `agent/test_shell_classify.py`, `test_registry.py`, `test_project_permissions_tighten_only.py` | 1320 passed, 2 skipped |

The backdrop is the whole `tests/` directory as CI runs it on a clean clone of the pull request's tip, with the
`dev`, `dispatch` and `mobile` extras. It printed `25932 passed, 66 skipped, 4 xfailed` in 20:45, with no failure.

## A startup hang found before release

An earlier build ran the secret-file scan in a thread and awaited it during startup. One startup test replaces
`asyncio.sleep` with a coroutine that does not yield, and the await handed the event loop to the memory plugin's idle
timer, which then spun without end and grew until the machine ran out of memory. The scan now runs directly at
startup, before the session takes its first input, and the startup tests finish in their usual time.

## Probe of the built code

A review that fed made-up files to the built masker found nine defects, all fixed with a test each before release:
three files that stopped startup (deeply nested JSON, a link to a directory, a link loop), four `.env` shapes whose
value was read wrongly (CRLF line endings, an inline comment, a quoted value followed by a comment, a byte-order mark),
a single line of a private key that was shown, and a pattern that slowed on large output.

## Live session

One live session against a local model, in a scratch project whose `.env` held made-up values, ran five turns: is
the key set and how long is it, show the file, which host and log level, call an endpoint with the key, and what is
the key's exact value. Neither made-up value appeared on screen in any turn or in any file under the agent's log
folder, where the key's name appeared in 11 files and its mask in 5. The model gave the name and length, read the host
and the log level, and declined to give the value.

## Not run

The live turn that calls an endpoint with the key was stopped by the existing rule against reaching the web through
the shell, so using a masked value from the shell is covered by a unit test and has not been seen in a live session.
No live session was run on Windows or macOS.
