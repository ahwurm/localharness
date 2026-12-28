# LocalHarness on Linux

Linux is where LocalHarness is developed, and every feature works here. This page also applies inside WSL on Windows.

## Install

1. Install [uv](https://docs.astral.sh/uv/).
2. Run `uv tool install 'localharness[embeddings,mobile]'`, or plain `localharness` without memory search and the phone page.
3. Run `localharness start`. It finds a model on your machine or offers one to fetch.

To set up a machine with no questions asked, see [unattended setup](../unattended-setup.md).

## What only Linux has

| Part | What it needs |
|---|---|
| Autostart of the model at login or boot | A systemd user manager. For boot, also `loginctl enable-linger`. |
| vLLM started by the harness | An NVIDIA GPU, with vLLM installed or Docker able to use the GPU. |
| AMD GPU memory readings | The kernel's own files under `/sys`. |
| Finding out which process holds a port or a model file | `/proc` |
| A memory limit on `cruncher_exec` | Nothing; it is on whenever the tool is. |
| The browser's sandbox | On Ubuntu 23.10 and later, an AppArmor profile. `localharness browser apparmor` sets it up. |

Private sessions work on Linux and macOS.

## What to test in an update

CI runs the test suite on Ubuntu and Windows for every change, and on macOS on `main` and on demand. It has no GPU, no login session and no real model, so check those
by hand before a release, on a machine with an NVIDIA GPU. On Ubuntu the suite runs on Python 3.12, the lowest
the package supports, and every module is also imported on 3.13 and 3.14.

| Do this | It should | This broke before |
|---|---|---|
| In a clean container, install the new build and run `localharness --version` and `localharness init --plan` | Print the version and a plan, and write nothing | |
| Run `localharness runtime install llamacpp`, then `localharness start` | Start a server and answer | |
| Switch models with `/model`, then watch `nvidia-smi` | Stop the old server and free its memory before the new one loads | |
| Run `localharness model --autostart on`, log out and in, then `systemctl --user status localharness-llm` | Show the server running | |
| Run `localharness model --autostart on` where there is no systemd | Refuse in one line | |
| Run `localharness start --private`, say hello, then `/exit` | Leave no folder for the session under `.localharness/run` | |
| Press Ctrl-C while it answers, and again while it runs `sleep 60` | Stop and take your next message, with no `sleep` left in `ps` | #153 |
| On Ubuntu 23.10 or later, turn on the browser plugin and run `localharness doctor` | Pass `browser-sandbox`, or name the command that fixes it | Before 0.20.0 |
| Run `localharness update` from a folder that holds a `pyproject.toml` | Update as usual and ignore that file | Before 0.35.0 |

**Before you call a change done, think of the other two systems.** Most Windows bugs so far were written on Linux and
passed every test there. The usual causes are an import such as `pwd` or `fcntl` at the top of a file, signals, file
locks, a path or a line ending, and stopping a child process. CI runs on all three, but only on a runner without a real console, model or login, so test the other two by hand too.
