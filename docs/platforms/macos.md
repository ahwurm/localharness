# LocalHarness on macOS

LocalHarness is developed mainly on Linux. On a Mac with Apple silicon most of it works the same way. Intel Macs can use
a model server you start yourself, but `localharness init --plan` offers them no model setup.

## Install

1. Install [uv](https://docs.astral.sh/uv/).
2. Run `uv tool install 'localharness[embeddings,mobile]'`, or plain `localharness` without memory search and the phone page.
3. Get llama.cpp with `brew install llama.cpp` or `localharness runtime install llamacpp`, or start Ollama or LM Studio.
4. Run `localharness start`.

**Working on LocalHarness itself with Python 3.15?** `uv sync` fails there, because some of the locked packages have no
build for 3.15 yet. Use `uv sync --extra dev --python 3.14`.

## What is different on macOS

| Part | On macOS |
|---|---|
| Stopping a model server | Works from 0.41.2: the harness can stop and switch a server it started. In 0.41.1 it refused with `pidfile names pid … which is not a harness launch`; there, stop the server yourself, then start again. Fixed by PR #199. |
| vLLM | The harness does not set it up here. Use llama.cpp, Ollama or LM Studio. |
| Autostart | Not available, because it needs systemd. |
| Finding a server that is already running | The harness can use one by its address, but cannot tell which process or model file is behind it. |
| Browser plugin | Supported. It looks for Chrome in `/Applications`. |
| Pasting an image | Supported. It uses `pngpaste` when you have it, and otherwise what macOS ships. |
| Names in other letters | A Mac's disk takes `.GIT` and `.git` as one name, and so does the permission gate. It does not recognise a program named in capitals (`CP`, `RM`), so such a command gets past its refusals and its asks. `permissions.deny_patterns` match the text as typed, so `write(*/.env)` does not stop a write to `.ENV`. |

## What to test in an update

CI runs the test suite on macOS, on Python 3.14, on `main` after a merge and on manual dispatch
(`gh workflow run ci.yml --ref <branch>`), not on a pull request. So a macOS-only failure first shows on `main`: whoever
merged owns the fix, and listing the test does not fix it.
[`tests/known_failures/darwin.txt`](../../tests/known_failures/darwin.txt) is the inventory of what failed when testing on macOS
began on 28 December 2026 (26 tests), not a place for new failures. It has no real model or login session, so check those by hand.

| Do this | It should |
|---|---|
| Install the new build and run `localharness --version` and `localharness init --plan` | Print the version and a plan that names Apple silicon |
| Run `localharness start` with llama.cpp installed and no server running | Start a server and answer |
| Switch models with `/model` | From 0.41.2, stop the old server and start the new one. In 0.41.1 it refuses, as the table above says |
| Press Ctrl-C while it answers, and again while it runs `sleep 60` | Stop and take your next message, with no `sleep` left in Activity Monitor |
| Run `localharness start --private`, say hello, then `/exit` | Leave no folder for the session under `.localharness/run` |
| Copy an image and paste it into the prompt | Attach it |
| Turn on the browser plugin and ask it to read a page | Read the page |
| Run `localharness update` from the previous release, then `localharness --version` | Print the new version |

No release notes record a check by hand on a Mac so far, so a first pass through this list is worth more than usual.

## Reporting a problem

Please [open an issue](https://github.com/ahwurm/localharness/issues/new/choose) when something works on Linux and not
on a Mac. Include your macOS version, the chip and the output of `localharness doctor`.
