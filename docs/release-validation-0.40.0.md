# LocalHarness 0.40.0 validation

Gate build: the release tree, which is 0.39.0 plus `account_read` with `next_page` for a reader you let open rows, the
machine-level `browser.site_entries` that names the control a list's next page is turned by, `doctor`'s row for each
entry, the stop of a click that opens a window, leaves the list or asks for another document, `pydantic-core` declared
as a dependency, and the version bump.

## Unit tests

The feature-relevant tests, at `4c387d222`, in the release tree before the version edits.

| Group | Result |
| --- | --- |
| the browser sign-in's unit tests and the tests that pin its docs and config: `tests/unit/test_browser*.py`, `test_docs_convergence.py`, `test_import_direction.py`, `test_sole_tools.py`, `test_plugin_resolve.py`, `test_gate_own_cli.py` | 1827 passed, 1 skipped |
| the click in a real browser, against the test's own invented pages, with a temporary profile and config folder: `tests/integration/test_browser_pages_live.py` (opt-in, `LOCALHARNESS_LIVE_BROWSER=1`) | 27 passed in 504 s; a second run at the same commit gave 27 passed in 509 s |

Replay time, measured in that real-browser test with the wait for a turn at 8 s: the visit that reads pages 2 to 6 took
6.8, 7.8, 8.8, 10.0 and 11.0 s when the page answered a click after 0.2 s; 7.2, 8.8, 10.4, 12.0 and 13.6 s at 1 s; 9.2,
12.9, 16.4, 20.1 and 23.8 s at 3 s. Page 6 on the slowest page is under the visit's 48 s deadline, and no limit was
raised.

The backdrop is the whole `tests/` directory:

- Before this release, `main` at `e76dab974` on the same machine: 8 failed, 27715 passed, 121 skipped, 4 xfailed. CI is
  green on that commit; the eight fail on this machine only, and are the line the run below is read against.
- An environment with the extras CI installs (dev, dispatch and mobile, no browser extra), at `4c387d222`: 10 failed,
  27970 passed, 146 skipped, 4 xfailed. Eight are the same eight. One,
  `tests/unit/test_declared_dependencies.py::test_every_third_party_import_in_src_is_declared`, was a real failure: the
  entry's validation imports `pydantic_core`, which was installed with `pydantic` and not declared. It is fixed in
  `93616f864` by declaring it. The other, `tests/unit/test_plugins_install.py::test_install_refuses_symlink_and_dotdot`,
  passes when run alone (three times) and with its whole file (72 passed); in the full run its expected line and the
  printed one differ inside the long temporary path the run was given.
- After the fix, at `93616f864`, in both environments: `tests/unit/test_declared_dependencies.py`, 8 passed in each; the
  browser group of the table above, 1828 passed in this machine's environment and 1827 passed, 1 skipped in the CI-like
  one.
- The whole directory was not run again in this machine's own environment for this release; the browser group and the
  real-browser file above were.

## Not run

- No real site. Nothing here was run against a real mailbox or any real site: which control turns a real list's page,
  whether its page loads under the visit's host rules, and whether turning changes anything in an account are all
  unmeasured. The harness ships no site's entry for that reason.
- An entry written for a display language other than the one the account uses, a list whose control adds rows to the
  page where it does not replace them, and a row whose text changes between two reads.
