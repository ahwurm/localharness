# LocalHarness 0.41.3 validation

Gate build: the release tree, which is 0.41.2 plus two Windows fixes, one macOS fix and one Windows documentation
change, and the version bump:

- #209: on Windows the permission gate and the file tools read Git Bash's drive, temp and home spellings (`/c/…`,
  `/proc/cygdrive/c/…`, `/tmp`, a shell command's `~`) as the folders they name.
- #211: on Windows the file tools refuse a path with a stream name or a device prefix, the gate refuses a write or an
  edit to one, and a shell word through a device prefix is asked about.
- #212: on a Mac, a process younger than about a second whose command line cannot be read yet, because it is in the
  middle of an exec, is read again instead of being refused, so a stop that lands in that window is no longer
  refused; a refusal with no process record shows its reason in place of `(?)`, on Linux too.
- #210: five Windows limitations the guide did not name, documented in `docs/platforms/windows.md`.

#206 and #208, also merged since 0.41.2, change CI only.

## How it was found

The two Windows fixes were found on a Windows 11 machine, with scripts that checked which file each path spelling
reaches in Git's bash, in Python and in the gate. The scripts used made-up folders and temp files only.

## Tests

Every test-suite run this page claims is on GitHub. The `test` check of `.github/workflows/ci.yml` runs
`uv run pytest -q` on `ubuntu-latest` with Python 3.12. Each pull request was merged after that check passed on its last
commit:

| Pull request | Commit tested | Run | Result |
| --- | --- | --- | --- |
| #209 | `5ec18efd8` | 52356486248 | passed |
| #210 | `09645a9f7` | 52355756653 | passed |
| #211 | `1da5ca118` | 52363013732 | passed |
| #212 | `b77d5ceb5` | 52367192517 | passed |

#209's first commit tested, `f979f3001`, failed that check (run 52353938541) on one test only: SECURITY.md had grown
past the 60,000 bytes `test_security_md_stays_short_enough_to_read_whole` allows. `5ec18efd8` shortened the sentence
#209 added, and #211's own sentence was shortened the same way. `main` after #209's merge, `bfd4a51e7`, has the same
tree as `5ec18efd8`. #211 and #212 were each tested on Ubuntu without the other: `1da5ca118` sits on `d4866699d`,
and so does `b77d5ceb5`. They first ran together in `main`'s own push run on `df32008d7` (52375618863, still running
when this page was written) and in the release pull request's own `test` check, which also covers the version bump;
its result is on that pull request.

On Windows and macOS, the suite ran on two throwaway branches built on the open #205 at `0469640d4`, which adds
Windows (four shards) and macOS (two shards) jobs, each with a list of tests known to fail on that system. A listed test
that passes fails the run, so each branch deletes the lines its change makes pass:

- `scratch/gate-plus-a` (`69c7e857c`): #205 plus #209's commits, with 7 Windows list lines deleted, the tests #209
  makes pass. Run 52357587192: Ubuntu passed, both macOS shards passed, Windows shards 2 and 3 passed, Windows
  shards 0 and 1 failed as below.
- `scratch/gate-plus-ab` (`e4e8e28f9`): the same plus #211's commit. No list line deleted: no listed test newly passed.
  Run 52357592412: Ubuntu passed, macOS shard 1 passed and shard 0 never started (GitHub cancelled it after no macOS
  runner took it), Windows shards 2 and 3 passed, Windows shards 0 and 1 failed as below.

In both runs Windows shards 0 and 1 failed on six listed tests that pass, and on nothing else. #205's own run on
`0469640d4` (52355565403), without #209 or #211, fails on the same six; they belong to #205's list, not to these
changes. No test that is not on a list failed on Windows.

## The macOS stop fix (#212)

#212 was found from an intermittent failure of `test_managed_server.py::test_start_stop_lifecycle` on GitHub's macOS
runner (run 52335295959). Its evidence comes from dispatches of a throwaway branch, `scratch/mac-stop-race`, on
`macos-latest` with Homebrew's Python 3.14.11, a framework build, as #212's description records:

- Before the fix, run 52354296874: 1 refusal in 600 start-and-stop tries, unloaded.
- The fix's first version, a flat 0.5 s retry, run 52357889788: 0 refusals in 1200 tries; `test_managed_server.py`
  0 failed in 80 runs, `test_macproc.py` 0 failed in 40 runs.
- The new real-process test with the retry taken out failed 20 of 20 runs unloaded and 4 of 20 with the CPUs kept
  busy.
- #212's revised version, `b77d5ceb5`, run 52367224139, was run under CPU load only (job 161973921244): 0 refusals
  in 600 tries; `test_managed_server.py` 0 failed in 40 runs; `test_macproc.py` with `test_stop_server_expect.py`
  0 failed in 20 runs. The new real-process test with the re-read turned off failed 5 of 20 runs.
- The unloaded run of the revised version never got a macOS runner: both attempts were cancelled while queued
  (jobs 161973920751 and 161992469196). The revised code was not run unloaded on macOS.
- #212's Ubuntu `test` check on `b77d5ceb5` passed (run 52367192517).

Not measured: a python.org framework build, a real model server, a real Mac.

## Replay script

On one Windows 11 machine, a script replayed outside pytest the assertions of every test #209 and #211 add or change,
plus the existing sign-in wildcard tables whose code path #209 touches, against the code on `PYTHONPATH`. It used fresh
temp folders with a fake home and ran no shell command. As pass / fail / skip:

| Code | All rows | #211's 14 rows |
| --- | --- | --- |
| released 0.41.2 | 280 / 41 / 10 | 0 / 14 / 0 |
| #209 | 315 / 6 / 10 | 0 / 14 / 0 |
| #209 and #211 | not counted | 14 / 0 / 0 |

The 10 skips need the symlink privilege. The 6 failures left with #209 are older rows that put an unquoted `C:\…` path
into a shell command; they fail the same way on 0.41.2.

## Not run

- The local test suite was not run on the machine this release was prepared on; the runs above are the only test runs
  this page claims.
- No real Windows console session and no real model. On Windows only GitHub's runners and the replay script ran.
- No real Mac. On macOS only GitHub's runners ran, with Homebrew's Python, not a python.org build, and with no real
  model server.
- Linux and macOS behaviour for the two Windows fixes rests on reading the code, whose new checks return early off
  Windows, and on the CI runs above.
- The holdout scenarios under `bench/scenarios/holdout/` were not run.
- The known limitations of 0.41.2 stand.
