# LocalHarness 0.29.1 validation

Gate build: the release tree, which is 0.29.0 plus the change that keeps the agent from running the harness's own
commands, the change that stops Discord replies from unfurling links, and the version bump. The clean-checkout run
below was made on commit `920a94254`, the tip the release commit sits on.

## Unit tests

The feature-relevant unit tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_gate_own_cli.py`, `test_discord_hardening.py`, `test_channel_permission_asks.py`, `test_docs_convergence.py`, `test_config_file_deny.py`, `test_skills_cli.py`, `channels/test_acp.py` | 1165 passed, 1 skipped |

The one skip is the test of discord.py's keywords, which skips where discord.py is absent; the main environment does not
install it. `test_app.py` printed 2 passed.

The backdrop is the whole `tests/` directory on a clean clone of `920a94254`, made the way CI makes it
(`uv sync --extra dev --extra dispatch --extra mobile`, then `pytest -q`), a checkout without uncommitted files. It
printed `25663 passed, 66 skipped, 4 xfailed, 0 failed` in 10:58.

## discord.py keywords

The keyword spelling of the suppress-embeds flag on send, edit and reply is confirmed by a test that runs against the
installed discord.py 2.7.1, which the `dispatch` extra installs. That test passed in the clean environment above.

## Not run

The live check of link previews is not yet run: a bare URL, an angle-bracket URL and a masked link sent through a real
Discord bot, with the receiving host's access log read to see whether Discord fetched the link.
