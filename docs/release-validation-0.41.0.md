# LocalHarness 0.41.0 validation

Gate build: the release tree, which is 0.40.1 plus `move_email` for a browser sign-in's reader (one mail at a time of a
list it has read, to `archive` or a label of the person's, by the keys the person's own config entry names for a site,
told done only when a fresh load of the list shows the mail gone), `localharness browser move`, `moves` and `put-back`,
an owner's approval on the Discord channel for each move, no approval card for a call the run will not make, a refusal
of an agent's write at or below a browser sign-in's folder in every mode, a schedule entry's `quiet: nothing`, a
sign-in's read that no longer needs the page's load event, a sign-in or a reader that was not made saying how its check
read ended, and the version bump.

## How it was found

The move was built against the tests' own invented pages: the keys, the menu, the check, the fresh look and the approval
card. Every address, key and name in the code, the tests and the docs is invented.

## Unit tests

The feature-relevant tests, at `73d41339d`, the release tree before the version edits.

| Group | Result |
| --- | --- |
| the browser sign-in's unit tests, the gate's tests (the owner's review and the sign-in folder among them), the schedule's and the Discord channel's tests, and the tests that pin their docs and config: `tests/unit/test_browser*.py`, `test_docs_convergence.py`, `test_release_docs.py`, `test_import_direction.py`, `test_sole_tools.py`, `test_plugin_resolve.py`, `test_declared_dependencies.py`, `test_gate*.py`, `test_config_file_deny.py`, `test_channel_permission_asks.py`, `test_third_party_gate_clamp.py`, `test_events.py`, `tests/unit/agent/test_card.py`, `tests/unit/agent/test_gate.py`, `test_schedule*.py`, `test_dispatch*.py`, `test_session_autostart.py`, `test_config_models.py`, `test_registry_catalogue.py` | 3992 passed, 2 skipped |
| the move in a real browser, against the test's own invented pages, with a temporary profile and config folder: `tests/integration/test_browser_move_live.py` (opt-in, `LOCALHARNESS_LIVE_BROWSER=1`), which now holds a page that shows a row leaving and has it again on a fresh load, a page that holds a request open after the key, and new rows arriving while a move is proved | 78 passed in 454 s |
| the page turn in a real browser, the same way: `tests/integration/test_browser_pages_live.py` | 31 passed in 572 s |

The backdrop is the whole `tests/` directory:

- An environment with the extras CI installs (dev, dispatch and mobile, no browser extra), in a worktree, at
  `73d41339d`: 14 failed, 28764 passed, 231 skipped, 4 xfailed. None of the 14 comes from this change: 7 fail in any
  checkout on this machine (`test_agent_cmd.py` 1, `test_extra_install.py` 2, `test_mode_narrow_only_layers.py` 1,
  `test_plugins_external.py` 1, `test_plugins_fit.py` 2) and 7 are `tests/unit/test_skills_cli.py`, which fails in every
  worktree of this machine and passes in the main checkout. The same 14 failed in this environment before this change
  (0.40.1's page says so).
- The whole directory was not run in this machine's own environment for this release; the groups above were.

## Not run

- `tests/integration/test_browser_signin_live.py` (the sign-in window and its first read in a real browser) was not run
  for this release: its set-up refuses the test browser on this machine. The read it covers changed in this release (it
  no longer waits for the page's load event); the unit tests hold the change.
- This repository's tests exercise only their own invented pages (the keys, the menu, the check, the fresh look and the
  approval card), so they do not show how a real site behaves. No site's keys are in the build: write the entry's move
  part from the site's own help page.
- A site may need hosts to send a change that it does not need to show a list. A move then ends "not kept";
  `localharness browser moves <name>` names the hosts the page was refused, and the sign-in is made again with the ones
  you recognise. It can take more than one round.
- The move needs the site's keyboard shortcuts on. `--check` tries the menu key only.
- A move to a label and `put-back` work only where the site's move menu opens for the ticked row in that view and shows
  exactly one entry equal to the typed name. On a site that offers a button of its own there instead, they stop and
  nothing is moved; put the mail back by hand.
- `put-back` looks at the first page of the place: recent mail only.
- A move is slower than a read: the list is loaded twice. A sign-in's read waits at most 8 seconds for a page's load
  event; a page that draws its content later than that is read as it stood.
- With the review on, a reader's move runs only in a session whose Discord channel can reach you; any other session
  refuses it. The card waits 30 minutes unless the ask timeout is set, and after a refusal or an unanswered card no
  more are asked in that run.
- A quiet scheduled run is silent also when the model judged wrongly, and a run steered by text it read can make the
  calls its mode allows and still stay quiet; `status` and the session's log show that it ran. It is kept quiet on the
  Discord channel only.
- The sign-in folder rule reads what the gate already reads; the routes `SECURITY.md` lists as not read are not closed
  by it.
- The known limitations of 0.40.1 and 0.40.0 stand: a site that changes its fragment on a turn is stopped at its first
  turn; an entry written for 0.40.0 on a site whose list address has a fragment has to be given the `#` part by hand;
  one display language for each entry; a list whose control adds rows never proves a turn; a row whose text changes
  between two reads can make a repeated page look new.
