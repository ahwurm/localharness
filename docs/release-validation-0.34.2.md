# LocalHarness 0.34.2 validation

Gate build: the release tree, which is 0.34.1 plus the reconnect wait for every outage of the model server with nobody
at the machine, also one that comes before any call has gone through, the clearer ending after 50 outages, and the
version bump.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_reconnect_loop.py` (the reconnect wait, the second loss in a row, the cap, the wait-off guard) | 74 passed |

`test_docs_convergence.py` pins the changelog entry.

The backdrop is the whole `tests/` directory on the release tree: 26,995 passed, 74 skipped, 4 xfailed, none failed.

## Live

- In a long unattended series against a real model server, the server was lost twice a little over a minute apart;
  0.34.1 waited out the first loss and ended the run at the second. With this change the same series met several
  more losses, some two minutes apart, and no run ended on an unavailable server.

## Not run

- The terminal path live (unchanged, unit tests only).
- A server LocalHarness launched itself dying twice in a row with nobody at the machine (unit tests only).
- Windows.
