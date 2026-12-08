# LocalHarness 0.31.0 validation

Gate build: the release tree, which is 0.30.0 plus the approval card (the agent's line, the harness's reason, the
whole call and its diff on request, on the terminal and Discord), the Ctrl+G skip key, the end of the length refusal
in a background session, and the version bump. The clean-checkout run below was made on commit `8dd021a16`, the tip
the release commit sits on.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `agent/test_card.py`, `agent/test_purpose.py`, `agent/test_verdict.py`, `agent/test_gate.py`, `test_gate_background_lock.py`, `test_terminal_permission_prompt.py`, `test_terminal_input_box.py`, `test_terminal_keys.py`, `test_channel_permission_asks.py`, `test_dispatch_background_notice.py`, `test_discord_pending_notice.py`, `channels/test_mobile_protocol.py`, `channels/test_acp.py`, `test_docs_convergence.py`, `integration/test_dispatch_discord_golden.py` | 857 passed |

The backdrop is the whole `tests/` directory on a clean clone of `8dd021a16`, made the way CI makes it
(`uv sync --extra dev --extra dispatch --extra mobile`, then `pytest -q`). It printed
`2 failed, 26592 passed, 71 skipped, 4 xfailed` in 16:20. Neither failure is in this release's code:

- `test_plugins_external.py::test_staged_walk_shows_the_installed_path` fails the same way on a clean clone of
  0.30.0 on this machine: the line it reads is cut when pytest's temporary directory has a long name.
- `test_memory_activation.py::test_staged_reads_keep_injected_block_byte_stable` failed once in the whole run and
  passed in three runs of its file alone, on the same clone; the release does not touch `memory/`.

## A live run at a terminal

A scripted person ran a session against a local model in `auto` and in `guarded`, and asked for an edit to a skill
file. The held call printed `Agent says:`, `Held because: it edits a skill: instructions every later session follows`
and the call with `+1 −0 lines`; `/pending 1` printed the whole card with the diff and what a yes covers, also while
a turn ran; Ctrl+G skipped a call, Ctrl+Y ran one, and Ctrl+N did nothing; at a blocking question `e` printed the
whole card and asked again. The run found a pending row that lost the size of the change when it was cut, which was
fixed before release.

## Not run

- The live Discord checks: the card in a notice, 🔎, and the file it sends for a long call.
- A held call in a background session against a real Discord account.
- The phone app and Zed with the new text.
- A destructive shell call at a live terminal; the live run held only edits.
