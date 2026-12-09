# LocalHarness 0.33.0 validation

Gate build: the release tree, which is 0.32.0 plus the fix that lets a real plugin repository install (five root
folders left out of the copy, the clone bounded at 256 MiB and 10,000 files), an agent's declared colour in the
terminal, the step display, the hint that starts a named plugin's command, a plugin command's `@` includes pointed at
its installed files, and the version bump. The clean-checkout run below was made on commit `4918bf64f`, the tip the
release commit sits on.

## Unit tests

The feature-relevant tests, in the release tree after the edits:

| Files | Result |
| --- | --- |
| `test_affordance.py`, `test_skills_slash.py`, `test_plugin_skills.py`, `test_plugin_skill_arguments.py`, `test_agent_loop.py`, `test_terminal_channel.py`, `test_channels.py`, `test_cli_theme.py`, `test_start_cmd.py`, `test_plugins_convert.py`, `test_plugins_fit.py`, `test_plugins_install.py`, `test_plugins_external.py`, `test_registry_catalogue.py`, `test_docs_convergence.py`, `channels/test_mobile_protocol.py`, `test_import_direction.py` | 1172 passed |

The backdrop is the whole `tests/` directory on a clean clone of `4918bf64f`, made the way CI makes it
(`uv sync --extra dev --extra dispatch --extra mobile`, then `pytest -q`). It printed
`26904 passed, 71 skipped, 4 xfailed` in 16:27.

## Live runs against a local model server

All with one third-party workflow plugin, GSD, installed from `https://github.com/open-gsd/gsd-core`.

- **Install.** `localharness plugins install https://github.com/open-gsd/gsd-core` into an empty config directory. On
  0.32.0 it was refused at the caps. With the fix it exited 0 in about 6 seconds with 1,649 files and about 29 MiB
  installed, and the report ended `left out, not installed: .changeset/ (547 files), .github/ (53), docs/ (762),
  tests/ (1,724).`
- **The plugin in a session.** With the plugin turned on, the start line named it, `/gsd-help` listed its commands in
  22 seconds, and `/gsd-fast` wrote one HTML file and committed it in 37 seconds. This run was made on the tree with
  the install fix, before the other changes.
- **Naming the plugin.** On the release build, in a small git repository, the message `use gsd to add a one-line
  footer to index.html that says Tea served all day` produced `hint to the model: plugin gsd-core`. The model listed
  the plugin's commands, loaded `gsd-fast`, read its workflow file from the installed copy, made the edit and
  committed it as the workflow says, in 27 seconds. With the hint and without the include fix, a message of the
  same shape loaded the command, did not find its workflow file and skipped the commit.
- **Naming it without asking for it.** The message `don't use gsd for this, just add a one-line footer to index.html
  that says Cash only` produced the hint line and no plugin command: the model made the edit directly, and neither
  the reminder nor the end-of-turn line followed. This run was made on the tree that became `bbd19f3f7`.
- **A workflow that starts the plugin's own agent.** The message `use gsd to map this codebase`, in a twelve-file
  repository, on `9aa4d467d`. The model loaded the plugin's map command, which started the plugin's mapper agent four
  times, each drawn with its name and line marks in cyan. The agents wrote seven documents, 944 lines, and the
  plugin's own tool committed them. The turn took about seven and a half minutes. In that run the plugin's node tool
  did not run from the installed copy, because the repository does not ship its built library. The model ran
  `npm install` in the installed copy, which nothing asked about, and afterwards the plugin did not load until the
  274 added paths were removed.
- **Colours.** In a session with the plugin on, two of its agents were called by name; their files declare red and
  purple. Each name was drawn in its colour on the line that called it, and the mark of each line the agent printed,
  and of the line where it returned, took the same colour. All 36 of the plugin's converted agents carry a colour,
  and its fit report no longer lists `color` as ignored. On the tree before the display changes, with three of the
  plugin's agents copied in as agent files, the same kind of prompt drew every line in one colour. This run was made
  on `ffc80b21c` with the version bump.
- **Steps.** In that same run the prompt asked for three stages, each announced by a heading and two bullets before
  its tool calls. Before the display changes the screen showed one dim line for a stage, the first of them
  `· ### REVIEW ► STRUCTURE`. With them each stage printed whole under the `·` mark: the heading without its hashes,
  then both bullets. A delegated agent's text stayed one dim line.

## Not run

- A plugin workflow that starts several different agents of its own, such as a planning or an execution phase.
- The reminder for a command list the model asked for and then left. It is unit-tested and was not seen live.
- A request that does not name the plugin and should still reach one of its commands.
- A session left open on the older code while a newer one starts. The limitation in the changelog is read from the
  code: the older code refuses an agent file that carries `color`.
- The phone page and the ACP channel, which this release does not change.
- A terminal without colour. The tests pin that the text is the same with and without a declared colour.
- A step longer than one screen, and a terminal narrower than 40 columns.
- Windows.
