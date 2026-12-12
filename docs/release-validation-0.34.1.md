# LocalHarness 0.34.1 validation

Gate build: the release tree, which is 0.34.0 plus the wall-clock time limit for a run with nobody at the machine, the
cut of a running tool call and of a reply review at that limit, the thinking-off finish grace, the reconnect wait for
every outage, the resend of a reply whose stream was dropped, and the version bump.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_budget_root_uncapped.py` (the wall-clock limit, the cuts, the grace) | 85 passed |
| `test_reconnect_loop.py` (the reconnect wait and the resend) | 71 passed |
| `test_reply_panel.py` (the review cut and the unreviewed reply) | 106 passed |
| `test_loop_effort.py` (thinking off and no reasoning budget) | 86 passed |
| `test_agent_loop.py -k budget_note` (the wrap-up warning) | 6 passed |
| `test_lean_error_texts.py` (the error texts) | 26 passed |
| `test_ingest_via_exec_gate.py` (the shell gate and its network refusal) | 83 passed |

Together 463 passed. `test_docs_convergence.py` pins the changelog entry.

The backdrop is the whole `tests/` directory on the release tree: 26,989 passed, 74 skipped, 4 xfailed, none failed.

## Live

Against a real model server in throwaway containers:

- A run with a 3-minute limit that could not finish ended at 182 s with its partial result on disk, and the reply was
  marked unreviewed for lack of time.
- A model server killed 40 s into a run was back 7 s later. The run logged one connection error, sent the request
  again, and ended with status 0 and its full result.
- Over a long unattended series the model server was lost several times and every run but one went on. The one
  that did not met two outages a few minutes apart under the old once-per-turn wait, which is the change to the
  reconnect wait.
- The finish grace was seen in two runs: the limit line in the log, then tool calls, then a normal ending before the
  outer limit.

## Not run

- A task-flow call cut at the limit, and whether its record is left complete.
- The single-step API when the count cannot reach the server.
- A model whose server refuses the thinking-off key.
- Windows.
