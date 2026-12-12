# Running LocalHarness on Strata

*See the provider support matrix in the README for the full per-provider status.*

[Strata](https://github.com/Niko1221/Strata) is a third-party server for one model family: Swift
Qwen3.8 Flash-Next, a mixture-of-experts model. It keeps the experts pinned in RAM and the hottest
of them in VRAM, so a 40 GiB expert set runs on one 32 GB GPU. It is not a general-purpose runtime
like the other four: the harness offers it only for that model, and only for a launch you confirmed.

**Support status:** TESTED on one RTX 5090 workstation with Strata v0.2.24 (engine 0.1.72) on
2026-12-03: the set-up, the launch from a session and from the shell, tool calls, a delegated turn,
swapping to and from llama.cpp and a restart of Strata's own engine. A cold-page-cache load, the
autostart unit, vision and other quants were not exercised. Details are under [Support status](#support-status).

## Requirements

| | |
|---|---|
| Model | the Swift Flash-Next GGUF shards: `Swift-Qwen3.8-Flash-Next-GSQ-RCO-<quant>-00001-of-00002.gguf` and `-00002-of-00002.gguf` (the first is the one you point at; the header must say `qwen4exp`) |
| GPU | one NVIDIA GPU; tested on an RTX 5090 with 32 GB |
| RAM | 64 GB is the floor for the IQ3_XXS quant. The launch needs about 49.3 GiB available: the 40.0 GiB of experts plus a 10 GB headroom (more where `autosense.unified_reserve_ratio` of total RAM is larger). Below that the harness refuses and says how much more is needed |
| OS | Linux |

## Install

Strata is set up by its own installer, which the harness never runs: it can use privilege
escalation and downloads the engine binary. Once the model shards are on disk, `localharness
doctor` prints the command, with your quant and folder filled in:

```bash
git clone https://github.com/Niko1221/Strata ~/src/Strata; cd ~/src/Strata && git checkout --detach 70ac2f24647cbd6c645de9e8916ea30435aa9f86 && ./setup.sh --yes --no-start --family swift --model <quant> --gguf-dir <folder of the shards> --context 65536 --vision no
```

- `git clone … ~/src/Strata` puts the clone in `~/src/Strata`; `~/Strata` also works. For another
  place, clone there and set `autosense.strata_dir` to the clone's folder in your machine config. The
  `;` lets you paste the line again over an existing clone.
- `git checkout --detach <full hash>` is Strata v0.2.24, the version the harness was validated on.
- `./setup.sh` is Strata's installer: `--yes` answers its questions, `--no-start` stops it from
  starting a server (the harness does that), `--family swift --model <quant>` picks the Swift family
  and the quant named in your shard's file name, `--gguf-dir` is the folder holding the shards,
  `--context 65536` sets the window written into the config, and `--vision no` leaves vision out.
- The pin fixes the checkout's source and setup code. It does not fix the engine binary, which
  setup downloads, nor the pip and uv downloads or the model-side data. What binds what runs is
  your confirmation of the hashes below.

Read the command and Strata's installer before you run it. The harness accepts an install that has:

- the git-clone layout, with a `terminal/` folder inside the clone, and Strata's data folder
  (`Strata-data`) beside the clone;
- real folders and regular files, not links, owned by you and not writable by another account. A
  group-write bit is accepted when the group is yours alone: no other account is a member or has it as
  its primary group, and the path has no ACL entry. That is the stock Ubuntu and Fedora layout (umask
  002 with a private group per user). Accounts that only a network directory service would list may
  not be seen, and a filesystem without extended attributes cannot show an ACL.

Current limits: the release installer's folder (`~/.local/share/strata`) is not recognised; a
custom `--data-dir` is refused; vision is not set up; files for other quants or other model families
are not offered.

## Use

`/model` lists the Swift Flash-Next file as a llama.cpp entry with the Strata one beside it:

```
Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS · llama.cpp · experts in RAM · 262,144 window · Strata available: /model Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-strata
```

Picking the `-strata` name asks one question, `Set it up and switch?`, and your yes is also the
confirmation of the hashes. It writes a record for the entry (its `lifecycle` has `runtime: strata`,
the install's `engine_dir` and the config's `engine_config`), asks nothing on later picks, and then
launches. The ready line reads:

```
◆ model ready <name>-strata · 65,536 window · 282.4 t/s measured · Strata · experts pinned in RAM (40.0 GiB) · one request at a time
```

The speed appears once the entry has a recorded one.

Once both entries exist, each row names its twin (`· Strata: /model <name>` on the llama.cpp row,
`· llama.cpp: /model <name>` on the Strata row), and switching between them stops one server and
starts the other. `localharness start --preset <name>` starts the Strata entry from the shell and
prints `window: 65,536 · Strata · experts pinned in RAM (40.0 GiB) · one request at a time`.

## What the harness does

- **Confirms what runs.** When you answer the set-up question it records the SHA-256 of
  `serve/server.py`, `engine/strata` and the config file. Every launch, including the one retry,
  checks them again; a change is named (`Strata's engine changed since you confirmed it`) and must be
  confirmed on a terminal.
- **Passes a copy of the config.** Strata is pointed at a copy in `~/.localharness/strata/`, built
  key by key from the recorded bytes: unknown keys, flags outside the allowlist, URLs and paths outside
  the install, its data folder and the model's folder refuse the launch.
- **Keeps the server local.** It binds `127.0.0.1`, and the key reaches the server only through the
  environment, never the command line.
- **Cleans the environment.** Every `STRATA_*` variable and `HF_ENDPOINT` is dropped,
  `STRATA_NO_PRESET=1` is set so a saved tuning preset cannot change the arguments, and the server is
  launched with `--offline`.
- **Prices the window** with Strata's own cache names (`--kv fp16`, `int8`, `q4_0`, `k8v4`); with
  `--kv-resident N` only `N` tokens of cache count against VRAM.
- **Retries once.** If the load dies it launches again at half the window; the halved window is not
  remembered for later launches.
- **Counts the RAM a swap frees.** Swapping from another server counts the memory the outgoing server
  releases, up to the memory in use, so a swap that fits after the stop is not refused beforehand.

The full trust statement, with what it does not cover, is in [SECURITY.md](../../SECURITY.md).

## Support status

TESTED on 2026-12-03 on a workstation with an RTX 5090 (32 GB) and 64 GB of RAM, Strata v0.2.24,
engine 0.1.72, the IQ3_XXS quant. The machine also drives its display.

- Engine alone at a 65,536 window: decode 244.3 tokens/s mean over 9 runs (range 205.1 to 288.9);
  cold prefill 3,211 to 7,972 tokens/s from 2,000 to 58,000 tokens; load 20 to 36 s with the files in
  the page cache; engine RSS 44 to 48 GiB. The 131,072 and 262,144 windows also loaded.
- Through the harness: the set-up was one question; swapping from a serving llama.cpp model stopped it
  and printed the ready line shown under [Use](#use) about 40 s after Enter, with no retry;
  `localharness start --preset` printed the window line and served about 30 s after the engine
  started; plain, tool-calling and delegated turns and a 600-word generation completed at 238.5 to
  296.4 tokens/s on the status line; the listing then showed 258.4 tokens/s measured, against 28.1
  for the llama.cpp entry of the same model; swapping back left no Strata process and returned the
  memory. After a load, about 8.5 GiB of RAM was available and VRAM was 31,401 of 32,607 MiB used.
- If Strata's engine is killed, Strata's own server starts it again on the next request and the turn
  waits 17 to 21 s.
- A load that died with its server was relaunched once at half the window and said so
  (`(after one retry at --max-context 32,768)`); the next launch came up at 65,536.

Not exercised: a load with a cold page cache, the autostart unit, vision, a `bench/` run, a kill in
the first seconds of a load through the harness, other quants and other model families. Token
counting is estimated: Strata serves no tokenize endpoint, so the harness warns
at start and counts with a conservative estimate. Measurements and the machine are in
[the Swift Flash-Next reference page](../reference-architectures/swift-qwen3.8-flash-next.md).

## Troubleshooting

- **`… cannot run here: its experts need 40.0 GiB of RAM and only N GiB is free beside the system's
  reserve`.** The launch needs about 49.3 GiB available and says how much more it needs. Close what
  holds RAM; a model server of another runtime counts as freed when you swap from it. Each load also
  moved about 1 to 1.6 GiB into swap on the test machine, and it did not return.
- **`doctor` says `Strata: … is not usable`.** It names the first defect and how many more follow:
  `… is owned by another account`, `… can be written by other accounts — run: chmod go-w <path>` (or
  `setfacl -b` for an ACL), `… is missing or is not a regular file`, `… is a link; the harness runs
  only regular files`, or a clone with no `terminal/` folder. Fix it and run `doctor` again.
- **`… Strata config … — the harness runs Strata only as localharness doctor's command sets it up.`**
  The config has a key, flag or path the harness does not allow, or serves another file than the
  record's model. Re-run Strata's setup with the command `doctor` prints.
- **`Strata's … changed since you confirmed it — run localharness start on a terminal.`** A Strata
  update changed `serve/server.py`, `engine/strata` or the config. Start on a terminal and confirm.
- **A warning about a real-time CPU limit at every start.** Strata prints it on a desktop Linux
  session where the audio system sets the limit; it says Linux can then end the program with signal 9.
  No such exit was seen in the tests.
- **Little VRAM left.** With Strata's default reserve about 0.7 GiB of VRAM stayed free on a GPU that
  drives the display. Strata's own `--vram-reserve-mib <MiB>` in the config's `args` leaves more (run on
  Strata alone with 1500, not through the harness). The config is hashed, so the harness refuses
  until you confirm the change on a terminal.
- **A turn waits 17 to 21 s after the engine is killed.** Strata restarted its engine on the next
  request. The harness does not re-check the hashes for that restart. Until that turn, `/model` does
  not show the Strata entry as serving.
- **The launch keeps waiting after the engine alone dies just after its server started listening.**
  There is no retry then: the server answers `loaded: false` and the wait ends only at its bound of
  960 s (over 3.5 minutes observed). Interrupt and run `localharness start` again. A load that ends
  the server process is retried once at half the window.
- **Requests queue.** The server handles one request at a time; a second waits for the first.
- **Long thinking.** The model reasons by default. `/effort off`, `low`, `high` or `max` sets
  `reasoning_effort` (`max` is sent as `high`).
