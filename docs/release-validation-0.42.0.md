# LocalHarness 0.42.0 validation

Gate build: the release tree, which is 0.41.4 plus one change, `browser_search` in the browser plugin (#217): a search
of Bing in the headless browser, offered to the web researcher and the search verifier, with the security page, the
data residency page and the browser plugin page saying so, and the version bump.

## What the change is and why

A second search route, so that search does not rest on one. `web_search` is unchanged. With the browser plugin on and
`LOCALHARNESS_SEARXNG_URL` unset, `browser_search` opens Bing's results page in the plugin's headless Chromium and
returns titles, addresses and snippets, marked as untrusted web content. Searches run one at a time, and a search that
cannot finish in time says so.

## Tests

The `test` check of `.github/workflows/ci.yml` runs `uv run pytest -q` on `ubuntu-latest`, and four shards run the
suite on `windows-latest`. #217 was merged after every required check passed on its one commit:

| Pull request | Commit tested | Run | Result |
| --- | --- | --- | --- |
| #217 | `bce8e86e7` | 53197760942 | `test`: 28,967 passed, 0 failed, 277 skipped, 4 xfailed; the four Windows shards passed |
| #217 | `bce8e86e7` | 53197760996 | `locked-paths` passed |

That commit sat directly on `b15437a98`, the head of `main`, so the tree it tested is the tree `main` had after the
merge (`d86c3c5f3`). The run that covers the release tree with its version bump is the release pull request's own
`test` check; its result is on that pull request.

The suite was also run on the machine this release was prepared on, on `bce8e86e7`:

- The feature-relevant files (`tests/unit/test_browser_search.py`, the other `tests/unit/test_browser*.py`,
  `test_tool_declarations.py`, `test_import_direction.py`, `test_docs_convergence.py`): 1749 passed.
- The whole suite: 28,937 passed, 28 failed, 279 skipped, 4 xfailed. All 28 fail identically on an untouched `main`
  checked out beside the branch, and none is in a file the change touches.

Live, against Bing, through the built tool, on one network on one day, on Linux:

- Ten queries at `max_results=10`, one at a time: 10 of 10 returned results with 10 entries each, median 10.8 s,
  maximum 12.8 s.
- Nine result lists were on topic and one was not: `python pathlib rglob documentation` got general Python pages. The
  tool returned exactly what the page showed, and `web_search` answered that query on topic.
- Two searches started together both returned results, in both of two pairs.
- With both page slots held, the tool returned its "browser was busy" line and sent Bing nothing.
- The gated live test passed.
- An earlier ten-query run, taken while a full test suite loaded the same machine, returned results on 6 of 10.

Three runs with a local model, with `web_search` made to fail or to return nothing: each role called `browser_search`
when it needed a search, and fetched a page it already knew when it did not. In one run the researcher called it nine
times.

## Not run

- Windows and macOS: nothing was run live on either. The plugin supports Linux and macOS.
- arm64.
- Any search site other than Bing.
- More than one network or day.
- The holdout scenarios under `bench/scenarios/holdout/`.
- The 28 tests that fail on this machine on `main` as well were not looked into.
- The known limitations of 0.41.4 stand.
