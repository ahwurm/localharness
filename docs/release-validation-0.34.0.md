# LocalHarness 0.34.0 validation

Gate build: the release tree, which is 0.33.0 plus the finish grace at a run's time limit, the one-call `curl` and
`wget` rule for an agent with no web tool, the API key on the token counter's llama.cpp requests, and the version bump.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_budget_root_uncapped.py` (the grace, the deadline cut and the summary bound) | 81 passed |
| `test_ingest_via_exec_gate.py` (the loopback `curl` and `wget` rule) | 83 passed |
| `test_context.py` (the token counter and its key) | 103 passed |

Together 267 passed. `test_docs_convergence.py` pins the changelog entry.

The backdrop is the whole `tests/` directory on the working tree, which also held other uncommitted work: 26,968
passed and 2 failed. Neither failure is in this change. One is in a test file of that other work in progress; the
other comes from an agent file that exists only on the test machine. The suite has not been rerun on a clean clone of
the release commit.

## Not run

- Everything above is unit tests. None of it was run against a live model server: the grace and the deadline cut
  during a real generation, the loopback `curl` and `wget` calls from a real agent, and the key sent to a
  key-protected llama.cpp server.
- The summary on an unattended surface with a real model.
- A subagent reaching its limit inside a run that is being given the grace.
- `~/.curlrc` and `~/.wgetrc` changing an allowed call, which the changelog states from the code.
- Windows.
