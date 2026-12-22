# LocalHarness 0.40.1 validation

Gate build: the release tree, which is 0.40.0 plus a page turn that works on a site whose list address carries a `#`
fragment once the list has loaded, an entry's list address that may end in that fragment (`#` and letters, digits and
`/ _ . -`, the whole address at most 80 characters), a plain address from a reader's model that pages when it is the
path of one of the entry's lists, a page turn that finds the page at no list address the entry names and says so before
it clicks, and the version bump.

## How it was found

The page turn was found not to work on a list whose address gains a `#` fragment after the page loads: the released
code stopped before its first click. The fix is exercised by the tests' own invented pages. Every address in the code,
the tests and the docs is invented.

## Unit tests

The feature-relevant tests, at `07da1e136`, the release tree before the version edits.

| Group | Result |
| --- | --- |
| the browser sign-in's unit tests and the tests that pin its docs and config: `tests/unit/test_browser*.py`, `test_docs_convergence.py`, `test_import_direction.py`, `test_sole_tools.py`, `test_plugin_resolve.py`, `test_gate_own_cli.py`, `test_declared_dependencies.py` | 1886 passed, 1 skipped |
| the click in a real browser, against the test's own invented pages, with a temporary profile and config folder: `tests/integration/test_browser_pages_live.py` (opt-in, `LOCALHARNESS_LIVE_BROWSER=1`), which now holds a list whose address gets a fragment on load and keeps it on each turn | 31 passed in 570 s; a run at the commit before the last tidy-up gave 31 passed in 571 s |

The backdrop is the whole `tests/` directory:

- An environment with the extras CI installs (dev, dispatch and mobile, no browser extra), in a worktree, at
  `07da1e136`: 14 failed, 28014 passed, 153 skipped, 4 xfailed. None of the 14 comes from this change: 7 fail in any
  checkout on this machine (`test_agent_cmd.py` 1, `test_extra_install.py` 2, `test_mode_narrow_only_layers.py` 1,
  `test_plugins_external.py` 1, `test_plugins_fit.py` 2) and 7 are `tests/unit/test_skills_cli.py`, which fails in every
  worktree of this machine and passes in the main checkout. The same 14 failed in this environment in two worktree runs
  before this change (one before 0.39.0, one on a branch that stands on 0.40.0). CI is green on 0.40.0 with these tests
  in it.
- The whole directory was not run in this machine's own environment for this release; the browser group and the
  real-browser file above were.

## Not run

- Only the tests' own invented pages have been exercised, so other sites' behaviour is unknown. A site that changes its fragment on a turn is stopped at its first turn, as before.
- An entry written for 0.40.0 on a site whose list address has a fragment has to be given the `#` part by hand. The
  reader's reply says so when a turn finds the page at no listed address; `doctor` does not.
- The known limitations of 0.40.0 stand: one display language for each entry; a list whose control adds rows never
  proves a turn; a row whose text changes between two reads can make a repeated page look new.
