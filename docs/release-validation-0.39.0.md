# LocalHarness 0.39.0 validation

Gate build: the release tree, which is 0.38.0 plus a direct-message line when a scheduled run finds no model server and
a warning at `start --channel discord --autostart on` for the same case; a long reply cut inside a code block closing
and reopening the block; `localharness browser apparmor`; `localharness model --status`; `start` no longer warning that
the `agent` tool is unknown; and the version bump.

## Unit tests

The feature-relevant tests, at `76b459d0d`, in the release tree before the version edits. Each group was its own pytest
call.

| Group | Result |
| --- | --- |
| a scheduled run with no model server: `test_schedule_keeper.py`, `test_session_autostart.py`, `test_dispatch_owner.py` | 338 passed, 1 skipped |
| the code-fence cut: `test_dispatch_owner.py`, `test_dispatch_owner_docs.py`, `test_discord_pending_notice.py`, `integration/test_dispatch_discord_golden.py` | 114 passed, 1 skipped |
| `browser apparmor`: `test_browser_signin.py`, `test_browser_plugin.py`, `test_browser_expand_cmd.py`, `test_gate_own_cli.py` | 1089 passed (1091 at `90b8fd38e`, after the last fix) |
| `model --status`: `test_model_cmd.py`, `test_init_plan.py`, `test_autostart_status.py`, `test_model_cmd_setup.py`, `test_model_cmd_script.py` | 180 passed |
| the unknown-tool warning: `test_launch_floor_unknown_tool.py`, `test_told_line.py`, `test_plan_launch_floor.py` | 58 passed |
| the tests that pin the docs: `test_docs_convergence.py`, `test_release_docs.py`, `test_tool_list_docs.py`, `test_import_direction.py` | 233 passed |

The code-fence cut was also run against random replies: 6,000 random replies at message limits of 40, 200 and 2,000
characters gave no hang, no empty message and no message over the limit. In 12,000 more, the cut left a message holding
only an empty code block 18 times at a limit of 40, once at 200 and never at 2,000.

The backdrop is the whole `tests/` directory:

- Before this release, `main` at `e76dab974` on the same machine: 8 failed, 27715 passed, 121 skipped, 4 xfailed. CI is
  green on that commit; the eight fail on this machine only, and are the line every run below is read against.
- This machine's environment, at `40027b78f`: 8 failed (the same eight), 27333 passed, 121 skipped, 4 xfailed, and 485
  errors in 23 test files at the end of the run. All 485 came from the machine's temporary volume running out of file
  slots while the run was in progress (earlier test runs had filled it). After the space was freed, those 23 files and
  `tests/unit/test_model_cmd.py` were run again at `76b459d0d`: 570 passed.
- An environment with the extras CI installs (dev, dispatch and mobile, no browser extra), at `76b459d0d`: 10 failed,
  27819 passed, 119 skipped, 4 xfailed. Eight are the same eight. The other two,
  `tests/unit/test_launch_tail_scrub.py::test_recovery_ending_on_a_dead_process_carries_the_scrubbed_tail` and
  `tests/unit/test_plugins_install.py::test_install_refuses_symlink_and_dotdot`, passed when run again: three times as a
  pair, and once with their whole files (93 passed). Neither is in code this release touches.
- After those runs one more fix went in (`90b8fd38e`, a first sign-in's `browser apparmor`). Its group and the docs
  group were run again at `90b8fd38e` in both environments: 1091 passed and 233 passed in each.

## Live

- On one Linux machine, by hand and not by a test, once each:
  - `localharness model --status` with a model server answering on a default port printed its `served: yes` line and
    exited 0.
  - `localharness model --status` with a config that could not be loaded printed the line that points to `doctor`.
  - `localharness model --status` with another option was refused with exit 2.
  - `localharness browser apparmor`, on a machine where a profile for the browser was already in `/etc/apparmor.d/`,
    printed the line that says so and exited 0.

## Not run

- A real Discord server: the owner line for a missing model server and the cut of a long code block were tested against
  the stand-in for the Discord library only.
- The profile `browser apparmor` prints was not installed or loaded by any test, and the command was not run on a
  machine that needs a profile and has none, on a machine without AppArmor, or outside Linux.
- `model --status` against a configured endpoint that answers, an endpoint that needs a key, or a machine with an
  autostart unit.
- The warning at `--autostart on` against a real model server or a real unit.
