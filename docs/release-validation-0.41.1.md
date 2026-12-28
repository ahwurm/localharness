# LocalHarness 0.41.1 validation

Gate build: the release tree, which is 0.41.0 plus the fixes for #182 to #188 and two found while checking them on
Windows: every command starts on Windows again (#189), a tool's declared limits hold for every call (#190), a
`cruncher_exec` cell never outlives its call (#191), `bash_exec` keeps the start of a long output instead of holding
all of it (#192), a deny pattern can name an MCP tool with hyphens, capitals or dots (#193), at most 100 calls wait for
approval (#194), `read`, `load_document` and `glob` stop at a limit, off the event loop (#195), phone push goes only to
public addresses (#196), the phone server bounds request bodies, log reads and clients (#197), `python_exec` is removed
(#198), a `cd` into the config folder does not get a removal past the config-file rule (#200), a schedule can name a
time zone on Windows (#201), and the version bump.

## How it was found

Two Windows users filed #182 to #188 against 0.41.0. #200 and #201 were found while checking those on Windows; each
pull request's body says how.

## Tests

Every test-suite run this page claims is on GitHub: the `test` check of `.github/workflows/ci.yml`, which runs
`uv run pytest -q` on `ubuntu-latest`. Each fix was merged after that check passed on its pull request's last commit,
listed below. Most of those commits sit on an older `main` than the one they joined, so the run that covers the whole
release tree is the release pull request's own `test` check; its result is on that pull request.

| Pull request | Commit tested | Run | Result |
| --- | --- | --- | --- |
| #189 | `b13a5588f` | 52224419453 | passed |
| #190 | `bca1db47b` | 52224431258 | passed |
| #191 | `3bc37cade` | 52224854600 | passed |
| #192 | `e12690074` | 52224452691 | passed |
| #193 | `e5d409150` | 52224463231 | passed |
| #194 | `5dd246df5` | 52224475245 | passed |
| #195 | `181826a44` | 52224486588 | passed |
| #196 | `0d617c833` | 52224496247 | passed |
| #197 | `fc1a89580` | 52224506678 | passed |
| #198 | `a5a606096` | 52227397746 | passed |
| #200 | `cc5429637` | 52233162881 | passed |
| #201 | `5e221e6a5` | 52232131732 | passed |
| #204 | `cfc37c009` | 52249893102 | passed |

## Not run

- The local test suite was not run on the machine this release was prepared on; the runs above are the only test runs
  this page claims.
- No hand test on a real Windows console, on a Mac desktop, or with a real model.
- The Ubuntu `test` job pins no Python version and ran on CPython 3.14. Python 3.12 and 3.13 were checked by importing
  every module locally (250 modules, 0 failures on 3.12, 3.13 and 3.14 on the fix branch of #204), not by running the
  suite on them.
- The holdout scenarios under `bench/scenarios/holdout/` were not run.
- The runs above are on Ubuntu only, so CI did not run the Windows fixes (#189, #201) on Windows. No Windows or macOS
  CI run is claimed here.
- Stopping a model server from the harness does not work on macOS yet. The fix is #199, for the next release, and is
  not in this tree.
- `cruncher_exec` has no memory limit on Windows.
- The phone server's inbound queue has no cap.
- `cruncher_exec` keeps its exception from the rule that code execution asks after untrusted input, on purpose (the
  second point of #183).
- The config-file rule reads what the gate already reads; the routes `SECURITY.md` says bypass it still do.
- The known limitations of 0.41.0 stand.
