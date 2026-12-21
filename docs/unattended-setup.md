# Setup with nobody at the terminal

A script, or a coding agent you asked to do the setup, can take a clean Linux machine to a working localharness with six commands and no terminal. Each command either does what it says or stops with a line that says what you do instead. Nothing here lets the model of a running session arm autostart, accept a download or approve a schedule: the flags below are your answer given ahead of time, and a command the agent runs under `LOCALHARNESS_COMMIT` does not get them.

## The script

```
uv tool install 'localharness==<version>'
localharness init --plan
localharness runtime install llamacpp
localharness init --no-input --accept-offer
localharness model --autostart on --yes
localharness doctor --json --wait 120
```

Every command exits 0 on a clean supported machine. Run it as an ordinary user with no `--config-dir`, and with no `XDG_CONFIG_HOME` or `HOME` that points elsewhere: `--yes` arms the account's own default config folder and user unit folder only.

A **clean supported machine** is:

- neither `LOCALHARNESS_ENDPOINT` nor `LOCALHARNESS_MODEL` set;
- no `config.yaml` in the config folder, no GGUF under the model roots and no user unit that names a model;
- no model server answering on the ports `init --plan` lists;
- Linux x86-64 (or arm64 on a GB10) with an NVIDIA driver of CUDA 12.8 or later, a user service manager, and linger on if the model should start at boot;
- 16 GB or more of free disk, and network to github.com and huggingface.co.

On a GB10 the script ends on the `rtx-4060` row, a 9B llama.cpp model, not on the tested `dgx-spark` row: that one is a vLLM row, and its install has questions (`localharness init`, on a terminal). `init --plan` says `row: rtx-4060` there. A Mac runs the first four lines; there is no autostart on macOS, so the fifth exits 1 with `autostart needs the user service manager (systemctl in /usr/bin or /bin) — not found`.

## What each command prints and exits with

**`localharness init --plan`** reads and changes nothing: no file is written, no server is started, nothing is downloaded. It prints one `key: value` line each, and a key with nothing to say is left out:

```
os: linux x86_64
gpu: NVIDIA GeForce RTX 4090 · driver 570.10.01 · CUDA 12.8 · compute 8.9 · 25.8 GB
memory: 24.6 GB free of 25.8 GB, read from nvidia-smi · 22.2 GB usable after a 10% margin
server: none answering on the ports localharness probes (8000, 8080, 8081, 11434, 1234)
row: rtx-4060 — 8 GB consumer GPU — RTX 4060 class, 16 GB RAM (proposed: docs/reference-architectures/rtx-4060.md)
model: empero-ai/Qwen3.8-9B-Distill-GGUF/Qwen3.8-9B-Q4_K_M.gguf · 5.8 GB
runtime: llama-server not found
build: llama-b13368-bin-ubuntu-cuda-12.8-x64 with its CUDA libraries · 0.84 GB
autostart: off · linger off — at boot too after: loginctl enable-linger <user>
missing: llama.cpp — localharness runtime install llamacpp
missing: the model — localharness init --no-input --accept-offer
result: runs here — 2 steps missing
```

`config:` and `found:` lines say a `config.yaml` or a model is already here, and `init --plan` then names what to do instead of the script's steps. The last line is `result:`, and the exit code follows it:

| `result:` | Exit |
|---|---|
| `runs here — nothing missing`, `runs here — N step(s) missing`, or `runs here — a server already answers; localharness init uses it` | 0 |
| `does not run here — …`: no GPU localharness has a build for, an NVIDIA GPU with no working `nvidia-smi`, memory that could not be read, less usable GPU memory than the reference model for this machine, no reference row for this OS, or a server that answers and lists no model | 1 |
| a flag that writes (`--endpoint`, `--model`, `--force`, `--accept-offer`, `--workspace`) | 2 |

Each `missing:` line carries its command. localharness runs models on the GPU and offers no CPU build, so a machine with no usable GPU gets a line that says to use another machine or serve a model elsewhere: `localharness init --endpoint http://host:port/v1 --model <name>`.

**`localharness runtime install llamacpp`** fetches a pinned llama.cpp build for your GPU into `<config>/runtimes/llamacpp/`, from github.com/ggml-org/llama.cpp only, and checks it before anything points at it: the size and sha256 of each archive against the pin, a safe unpack, and `llama-server --list-devices` listing a GPU in the environment a `--yes` unit has. It uses no sudo and changes no `PATH`. Exit 0 when installed or already installed; exit 1, with nothing kept, for a failed check, an old driver, no GPU or no published build for the machine; exit 2 for a name other than `llamacpp`. Its last line says what happened to `server.binary`.

**`localharness init --no-input --accept-offer`** fetches the model of the row `init --plan` shows, at a pinned commit, checked against the pinned size and sha256, and writes the record of that fetch as confirmed. It answers the download question and no other. It stops with a line and exit 1, fetching nothing, when a `config.yaml` is already there (add `--force` to start over), when a model is already on the machine, when no row fits, when llama.cpp is not installed, or when the disk is too small. It exits 0 with `a server already answers at {url}; init uses it` when one answers and lists a model. It exits 2 with `--endpoint`, `--model` or `--workspace`, and exits 1 when `LOCALHARNESS_ENDPOINT` or `LOCALHARNESS_MODEL` is set.

**`localharness model --autostart on --yes`** arms autostart and asks nothing, and it confirms nothing: it arms only a llama.cpp record your machine already holds, on the build `runtime install` put in your config folder, in the default config folder. Before it writes the unit it checks that the binary, the model file and a listed GPU are there. Exit 0 armed; exit 1 when nothing could be armed (no `systemctl`, a missing binary or model file, no GPU listed); exit 2 when `--yes` does not cover it: no machine record, an entry the record leaves uncovered, a vLLM or Strata record, a llama.cpp binary other than the installed build (arm it on a terminal: `localharness model --autostart on`), a config folder, `HOME` or `XDG_CONFIG_HOME` that is not the account's own, and any run by an agent. The unit carries a fixed `PATH`, and no `HF_HOME` or `LD_LIBRARY_PATH` from your shell. It does not wait for the model to load. `--autostart off --yes` removes the unit the same way.

**`localharness doctor --json --wait 120`** prints the checks as one JSON document on one line of stdout, and nothing else, and never asks a question. `--wait SECONDS` (0 to 600) keeps asking the model server every 2 seconds until it answers with a 2xx, which covers a server that is still loading and answers 503. Exit 0 when `failures` is empty, 1 when it is not, 2 for a bad flag value; the exit code is the one of `doctor` without `--json`.

```json
{"schema": 1, "ok": false, "failures": ["llm-unreachable"],
 "rows": [
  {"status": "pass", "text": "Python 3.12.3 (required: >=3.12)"},
  {"status": "fail", "text": "LLM endpoint unreachable: http://localhost:8080/v1",
   "detail": ["[Errno 111] Connection refused"]},
  {"status": "info", "text": "Autostart: off — localharness model --autostart on serves the last choice at login"}
 ]}
```

`schema` is 1. `ok` is true when `failures` is empty. `failures` are the ids doctor collects, in order, each once; they are the stable part to test on. `rows` are the rows doctor prints: `status` is `pass`, `fail`, `warn` or `info`, `text` is the row's first line, and `detail` is there only when the row printed more lines. A row has no id and its text is display data, so read `ok` and `failures` and not `rows`.

**`localharness model --status`** says whether a model is served and by what, and changes nothing. It prints the `server:` line `init --plan` prints (the default ports), `model:` with the first model that server lists, an `endpoint:` line for the server your config points at, a `served:` line that answers the question, then every line of `model --autostart status`. It never prints the endpoint's user name, password or key, and no reply of a server but a model id. The exit code follows your configured endpoint: 0 when it lists a model, 1 when it does not, even if a server on a default port does (the `served:` line says so). With no readable config the default ports decide. Exit 2 when it is given another option. It dials this machine's default ports and your configured endpoint only, and waits up to 2 seconds for each.

**`localharness browser apparmor [name]`** prints and changes nothing: the profile for the sign-in browser on a machine whose AppArmor restricts unprivileged user namespaces, then two commands, one line each, that install it with `sudo`. A name with no sign-in yet gets the configured browser, with a first line that says so. A script cannot run them; hand them to the person. Exit 0 when it printed, or when no profile is needed or a profile for that browser is already in `/etc/apparmor.d/`; exit 1 when no browser passes the harness's checks or its path is not safe in a profile.

## What the flags answer, and what they cannot

- `--accept-offer` answers "Download {what}?" for the row `init --plan` shows, and adopts the record of its own fetch and nothing else: a model found on the machine, a record read from a running server, and a `llama-server` found on `PATH` are not adopted, and `model --autostart on --yes` then exits 2.
- `--yes` answers that a person is here, and nothing about what the machine runs. It does not answer the machine-trust question, so `localharness start` on a terminal still asks about anything you added after the script.
- Neither reads an environment variable or a config key. Under `LOCALHARNESS_COMMIT`, which a session's shell and python tool carry, both count as not given. The gate refuses these commands to a session's model, so a model that strips the marker is stopped only as any script is; what it can then arm is the confirmed record above, in the default folder, with the fixed `PATH`.
- A schedule's approval (`start --channel discord --autostart on`) stays a question at a terminal: it is what you approve to run with nobody watching. The script's last step is to print that command for you to run.

`start --no-input` with no config prints the welcome and exits 78, so a script that calls `start` finds out.
