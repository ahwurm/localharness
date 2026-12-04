# LocalHarness 0.30.0 validation

Gate build: the release tree, which is 0.29.2 plus the background Discord session (the owner, the single-session lock,
`--autostart`, the schedule and its approval, the locked mode of a session no person started), the exit codes of
`start`, and the version bump. The clean-checkout run below was made on commit `baedfc36f`, the tip the release commit
sits on.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_dispatch_owner.py`, `test_gate_background_lock.py`, `test_dispatch_background_notice.py`, `test_filelock.py`, `test_session_autostart.py`, `test_units_session_unit.py`, `test_cron.py`, `test_schedule_keeper.py`, `test_schedule_loop.py`, `test_docs_convergence.py`, `integration/test_dispatch_schedule_e2e.py`, `integration/test_dispatch_discord_golden.py`, `integration/test_start_exit_codes_e2e.py` | 618 passed, 1 skipped |

The one skip is the test of discord.py's own API, which skips where discord.py is absent; the main environment does not
install it.

The backdrop is the whole `tests/` directory on a clean clone of `baedfc36f`, made the way CI makes it
(`uv sync --extra dev --extra dispatch --extra mobile`, then `pytest -q`), a checkout without uncommitted files. It
printed `26522 passed, 71 skipped, 4 xfailed` in 15:54, with no failure.

## A live run of the refusals

A scripted person ran `doctor`, `start --channel discord --autostart status` and `--autostart on` against throwaway
config directories (no config, dispatch off, no token, no allowed account, no owner, a config directory that is not
`~/.localharness`), an agent file with an invalid schedule, and a session in which the agent was asked to run the
harness's own commands. Every refusal said what to type, and nothing was installed: no unit file, no folder, no
approval record. The run found three messages that were unclear, and all three were fixed before release.

## Not run

- The live Discord checks: replies, the owner's direct messages, a held call approved by reaction, and the five
  bot-alone tests that need a token.
- The reboot check of the unit: a start at boot with linger on and nobody logged in.
- A scheduled run against a real model server.
- The approval question of `--autostart on` at a real terminal.
