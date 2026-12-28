# Bugs

The seven GitHub issues open on 2026-12-27 (#182 to #188), checked against commit `590c75bfd` (v0.41.0).
Between them they make 20 separate claims. All 20 hold up: one is worse than reported, two are narrower.

- **Ran** means reproduced by running the real code in a clean clone, on Windows 11 with Python 3.14.3.
- **Read** means confirmed in the code but not run. None of these checks were run on Linux or macOS.
- **Both reporters were on Windows.** @XORandom (#182) installed v0.41.0 from PyPI. @siweina (#183 to #188)
  names "Windows CPython 3.14" in #185 and no system in the other five.

Paths below are under `src/localharness/` unless they start with a dot, and name the code as it was before the fixes.

**Status:** all but one are fixed in 0.41.1. 183b is kept on purpose; see [the log](#the-log).

## Thank you

Thanks to @XORandom and @siweina for these reports. LocalHarness is developed mainly on Linux, so Windows users are
often the first to see what breaks there, and I appreciate you taking the time to write it up. These should now be
resolved. If something still works on Linux but not on Windows, please open another issue. I'll try to keep the two
in step, and reports like these are how I find out when they aren't.

## What they add up to

**The larger fault: the project's safety rules are habits, and nothing enforces them.** Each tool has to remember to
check its own limits, stop its own child process, cap its own output and avoid Linux-only imports. When one forgets,
neither the shared code nor CI notices.

Five causes cover 13 of the 20 claims. The other seven stand alone.

| Cause | Claims | What shows it is only a habit | Where to enforce it |
|---|---|---|---|
| 1. Nothing runs on Windows before users do | 182 | `cli/init_cmd.py:969` and `provider/units.py:366` import `pwd` inside the function, with a comment saying why. `cli/model_cmd.py:16` didn't, and nothing failed. | CI |
| 2. Limits a tool declares are dropped | 185b, and the `write` bug below | The shared argument check keeps each argument's type and drops `minimum`, `maximum` and `enum`. Some tools re-check their own; `bash_exec` and `write` don't. | `_build_validator_model` (`tools/registry.py:61`) |
| 3. Each tool that runs code cleans up its own way | 183a, 184a, 184b, 185a | #153 fixed a child left running after a cancel, but only in `bash_exec` and `provider/lifecycle.py`. `cruncher_exec` kept the same fault. | the three code tools |
| 4. Files and requests are read with no limit | 187a, 187b, 188.2a, 188.2b, 188.4 | `grep` checks the size first and reads in a worker (`tools/builtin/grep_tool.py:64`). `read`, `load_document` and `glob` don't do both. | one bounded reader for user files |
| 5. Lists that only grow | 188.3, 188.6a | Each phone client's queue is capped (`channels/mobile/channel.py:111`). The list of clients isn't. | each list |

**On cause 1.** Development testing is mostly on Linux and CI ran on Ubuntu only (`.github/workflows/ci.yml:13`), so
users were the first to run a release on Windows. There, 261 of the 801 test files failed to import, 209 of them
because of the one line in #182. It was the third Windows start-up failure in two months: 0.27.x crashed at start
(fixed in 0.27.3, 2 November), `localharness run` and private sessions could not start (PR #181, 16 December), and
`import pwd` was added four days after that.

## The log

| ID | Problem | Checked | Where | Cause | Fix |
|---|---|---|---|---|---|
| 182 | Every `localharness` command crashes on Windows in every release since v0.38.0 (20 December): `No module named 'pwd'` | Ran on v0.41.0 | `cli/model_cmd.py:16` | 1 | #189 |
| 183a | Cancelling `cruncher_exec` leaves its child process and a waiting thread alive | Ran, worse than reported | `tools/builtin/cruncher_exec.py:148` | 3 | #191 |
| 183b | `cruncher_exec` skips the extra approval that `python_exec` needs after untrusted input | Read | `agent/verdict.py:1779` | alone | kept |
| 183c | The harness unpickles what the `cruncher_exec` child sends back | Read | `tools/builtin/cruncher_exec.py:94` | alone | #191 |
| 184a | A timed-out `python_exec` call keeps running in its thread | Ran | `tools/builtin/python_tool.py:96` | 3 | #198 |
| 184b | `python_exec` captures `sys.stdout` for the whole process, not just its own call | Ran | `tools/builtin/python_tool.py:89` | 3 | #198 |
| 185a | `bash_exec` holds all output in memory, with no limit | Ran | `tools/builtin/bash_tool.py:368` | 3 | #192 |
| 185b | `bash_exec` accepts a negative or NaN timeout | Ran, narrower than reported | `tools/registry.py:61`, `tools/builtin/bash_tool.py:330` | 2 | #190 |
| 186 | `deny_patterns` can't name an MCP tool with a hyphen, capital letter or dot | Ran, narrower than reported | `config/models.py:758`, `agent/permissions.py:60` | alone | #193 |
| 187a | `load_document` checks the size, then reads with no limit on the event loop | Read | `tools/builtin/load_document_tool.py:61` | 4 | #195 |
| 187b | `read` loads any file whole, without checking its size or that it is a regular file | Read | `tools/builtin/read_tool.py:140` | 4 | #195 |
| 188.1 | Phone push accepts private and loopback `https://` addresses | Ran (address check only) | `channels/mobile/push.py:276` | alone | #196 |
| 188.2a | The phone server reads a whole request body before checking its size | Read | `channels/mobile/server.py:381` | 4 | #197 |
| 188.2b | Backfill reads a whole session log on the event loop | Read | `channels/mobile/server.py:646` | 4 | #197 |
| 188.2c | Backfill compares `seq` without checking that it is a number | Read | `channels/mobile/server.py:657` | alone | #197 |
| 188.3 | Pending approvals have no cap or expiry; only an answer removes one | Read | `agent/gate.py:852` | 5 | #194 |
| 188.4 | `glob` finds and sorts every match before applying `limit`, on the event loop | Ran | `tools/builtin/glob_tool.py:73` | 4 | #195 |
| 188.5 | `write` never explicitly closes its file (harmless on CPython) | Read | `tools/builtin/write_tool.py:143` | alone | #190 |
| 188.6a | No cap on the number of connected phone clients | Read | `channels/mobile/channel.py:599` | 5 | #197 |
| 188.6b | Two trashed chats can get the same name within one second | Read | `channels/mobile/server.py:1167` | alone | #197 |

**183b is kept.** `cruncher_exec` is off by default and refuses untrusted text as its input. The owner decided
to keep its exception. Every other code tool, a plugin's included, asks after untrusted input.

### What the runs showed before the fixes

- **183a:** eight seconds after the cancel the child was still running, past its own five-second limit. The
  harness process then never exited by itself and was killed after 40 seconds. `cruncher_exec` is off by default
  (`config/models.py:1197`).
- **184a, 184b:** while the dead call's thread runs, anything the harness prints to `sys.stdout` goes into that
  call's buffer, and the marker for "an agent ran this" stays set for the whole harness.
- **185a:** 200 MB of command output took 401 MB of memory in the harness.
- **185b:** `-1` kills the command at once. The report says NaN crashes the event loop, but two runs through the
  real tool did not. One ran normally; with another timer active, the command was killed early.
- **186:** the config refuses to load and says `Invalid deny pattern`, so the rule isn't silently ignored in normal
  use. The silent skip in `agent/permissions.py` needs a rule that bypassed that check, and no such path was found.
- **188.4:** `limit=1` over about 12,000 files froze the event loop for half a second.

## Found while checking, not in any issue

| Problem | Cause | Fix |
|---|---|---|
| **`write` wiped the file unless `mode` was exactly `append`.** `"a"`, `"Append"` and `"nonsense"` each replaced the contents and reported success (`tools/builtin/write_tool.py:129`). Ran. | 2 | #190 |
| Two more places read whole session logs: `channels/mobile/server.py:681` and `channels/mobile/replay.py:246`. Read. | 4 | #197 |
| **On a Mac, the harness could not stop or switch a model server it started** (`provider/server.py:1211`). The proof that a process is its own came only from `/proc`, which macOS lacks. Read. | 1 | #199, fixed in 0.41.2 |
| **Finding the items of the longest page takes 4 to 7 s on arm64, against 1 to 3 s on x86** (`tools/builtin/browser_rows.py:259`). With 2,000 rows none of which is on a 100,000-line page, `placed()` runs `str.find` over the whole page once per row, and `str.find` is several times slower on arm64 CI runners (macOS and Linux) than on x86 ones. This is why `test_browser_rows.py` times it against a 15 s bound, twice the slowest run, not 5 s. Measured on CI runners, runs 52295821943 and 52302108611. | alone | open |
| `cruncher_exec` has no memory limit on Windows, which lacks the `resource` module (`tools/builtin/cruncher_exec.py:68`). Read. | 1 | Open; in the [Windows guide](docs/platforms/windows.md) |
| **The rule that protects the harness's own config file did not follow a `cd`.** `cd <config folder> && rm config.yaml` got past it: allowed in `unattended` mode, only asked about in `auto`. On every operating system, not only Windows. Ran. | alone | #200 |
| **On Windows, a named time zone in the config, such as `Europe/Berlin`, was refused.** Windows has no system time-zone database, and the `tzdata` package was not a dependency. Ran. | 1 | #201 |
| The phone's queue of incoming messages has no cap (`channels/mobile/channel.py:313`). Read. | 5 | Open |
| **The locked-paths check had never run.** Every run since 2026-12-02 ended in `startup_failure`: GitHub restricts `pull_request_target` on public repositories by default (`.github/workflows/locked-paths.yml`). Read the run annotations. | alone | This pull request |
