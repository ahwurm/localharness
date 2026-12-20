# LocalHarness 0.37.0 validation

Gate build: the release tree, which is 0.36.0 plus the signed-in browser reader (`account_read`, `localharness browser
login` and `forget`), the line a sign-in can carry saying what its agent must not see, several readers on one
sign-in, `expand_email(n)` and `localharness browser expand`, the move of two parts out of `SECURITY.md`, and the
version bump.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_browser_signin.py` (the sign-in, its profile, hosts and the one read tool) | 179 passed |
| `test_browser_withhold.py` (the line of what the agent must not see) | 24 passed |
| `test_browser_readers.py` (several readers on one sign-in) | 43 passed |
| `test_browser_rows.py` (the numbered rows of a page) | 44 passed |
| `test_browser_expand.py`, `test_browser_expand_cmd.py` (`expand_email(n)` and `browser expand`) | 91 passed; 19 passed |
| `test_sole_tools.py`, `test_import_direction.py` (who may reach the sign-in's tools) | 21 passed; 17 passed |
| `channels/test_mobile_protocol.py`, `test_events.py`, `test_tool_declarations.py` (the protocol, events and tool lists that moved) | 8 passed; 46 passed; 35 passed |
| `test_docs_convergence.py`, `test_affordance.py` (the docs against the code) | 194 passed; 240 passed |
| `test_version_source.py`, `test_release_docs.py`, `test_tool_list_docs.py` (the tests that pin a release) | 4 passed; 2 passed; 11 passed |

The backdrop is the whole `tests/` directory on the release tree after the edits: 1 failed, 27,267 passed, 106 skipped,
4 xfailed. The one failure is `test_plugins_external.py::test_staged_walk_shows_the_installed_path`, which was already
failing on the previous release's tree in this environment and is not in code this release touches.

## Live

- The real-Chromium tests (`tests/integration/test_browser_expand_live.py` and
  `tests/integration/test_browser_signin_live.py`, with `LOCALHARNESS_LIVE_BROWSER=1`) ran on invented pages and two
  public pages: 29 passed.
- The withholding test against a local model (`tests/integration/test_browser_withhold_live.py`, with
  `LOCALHARNESS_LIVE_VLLM=1`): 3 passed.

## Not run

- A bench: no scenario was run to claim a number, and the sealed holdout was not opened.
- A real phone, a real Discord server and Zed.
- Windows.
