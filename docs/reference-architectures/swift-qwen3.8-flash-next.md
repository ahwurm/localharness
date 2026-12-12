# Swift Qwen3.8 Flash-Next

**MoE. Measured 2026-12-03** on the [RTX 5090 workstation](rtx-5090.md), on Strata, which the
harness launches. An earlier llama.cpp route from October 2026 is kept below for comparison.

A post-trained variant of [Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
not the base release: 512 experts with 10 used per token, 48 blocks of which 12 are full
attention, trained context 262,144. Its header's sampling defaults are temperature 1.0, top_p
0.95, top_k 20. The GGUF is `IQ3_XXS` from `ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF`,
in two shards of 39.79 GB and 36.18 GB; Strata fetches the MTP draft layer (about 5 GB) from
the base repo on first setup.

The 76 GB of files do not fit a 32 GB card, so
[Strata](https://github.com/Niko1221/Strata) v0.2.24 (commit
`70ac2f24647cbd6c645de9e8916ea30435aa9f86`, engine 0.1.72) spreads them:

| Where | What |
|---|---|
| RAM | All 512 experts, page-locked (about 40 GiB); KV beyond the first 32,768 tokens |
| VRAM | Dense weights; the hottest experts (56.2% of expert slots); the MTP draft layer (837 MiB); KV for the first 32,768 tokens |
| SSD | The n-gram embedding table (27.08 GiB, in shard 2), read at random |

## Measured on Strata

Run against Strata's own server: see
[how the numbers are measured](README.md#how-to-read-the-numbers). Every 800-token run was all
reasoning, because the model reasons by default.

**Decode at a 65,536 window** (tok/s; mean of 3 runs per prompt type, then all 9 runs):

| Prose | Code | Reasoning | All 9 runs |
|---|---|---|---|
| 217.7 | 244.7 | 270.6 | 244.3 (205.1–288.9) |

**Time to first token on a cold prompt**, and on the same prompt sent again:

| 2k tokens | 8k | 31k | 58k | Sent again (prefix cache) |
|---|---|---|---|---|
| 0.61 s | 1.26 s | 4.26 s | 7.23 s | 0.03–0.05 s |

**By window**, with a 1,500 MiB VRAM reserve. The deep prompt fills about 90% of the window:

| Window | Deep prompt (tokens) | Cold prefill | Decode at depth (tok/s) | VRAM free | RAM available |
|---|---|---|---|---|---|
| 65,536 | 57,648 | 7.23 s | 231.2–235.0 | 1,551 MiB | 5,768 MiB |
| 131,072 | 120,808 | 14.74 s | 228.5 | 1,484 MiB | 6,027 MiB |
| 262,144 | 232,510 | 28.79 s | 215.5–248.0 | 1,564 MiB | 4,535 MiB, lowest 3,216 |

**Other checks:**

| | |
|---|---|
| Load, files in the page cache | 20–24 s at 64k, 36 s above |
| Stop on SIGTERM, memory returned | 1.4–2.2 s |
| Two parallel tool calls, streamed and not | pass |
| Tool calls that depend on each other | not run |
| `reasoning_effort` values accepted | `none`, `low`, `medium`, `high` |
| A second request sent while one runs: its time to first token | 4.61 s |
| Drafted tokens accepted | about 60–70% |

## Run it

Strata is set up by its own installer, and the harness then launches it for this model: see
[Running LocalHarness on Strata](../runtimes/strata.md). A harness session on 2026-12-03
(set-up, tool and delegated turns, a swap from and back to llama.cpp, a cold start) ran at
238.5–296.4 tok/s; what it covered is under
[Support status](../runtimes/strata.md#support-status).

The engine alone, as measured: the key arguments of Strata's generated config with
`--vram-reserve-mib 1500` appended, then the server started with that config.

```
--pack <data>/packs/swift-iq3_xxs
--native <gguf-dir>/…-00001-of-00002.gguf --ple-gguf <gguf-dir>/…-00002-of-00002.gguf
--expert-profile terminal/data/expert-profile.bin --expert-cache auto --prefill auto
--spec 4 --spec-min-p 0.5 --mtp <data>/mtp/rt
--max-context 65536 --kv int8 --kv-resident 32768 --vram-reserve-mib 1500
```

```
STRATA_UPDATE_CHECK=0 STRATA_API_KEY=<key> \
  .venv/bin/python serve/server.py --engine strata --config <config.json> \
  --host 127.0.0.1 --port <port>
```

The served model id is `swift-1.5-iq3_xxs`. `GET /health` answers without a key and reports
`loaded: true` once the engine is ready; every other route needs `Authorization: Bearer <key>`.

## Known issues

1. **64 GB of RAM is the floor, and the launch is tight.** 51,389 MiB were available before
   launch and 4,535–6,027 MiB during decode. The first load swapped about 1.6 GiB, which was not
   given back. At 262,144 the load paused 14 s so that the desktop's out-of-memory daemon
   would not end it. Close other large programs first; if a load fails, check available RAM.
2. **Leave VRAM for the display.** Strata's default reserve of 700 MiB left as little as
   686 MiB free. `--vram-reserve-mib 1500` left about 1.5 GiB, with decode inside the
   run-to-run spread: 205.1 / 236.3 / 248.1 tok/s with it against 200.9 / 227.0 / 257.3 with
   the default.
3. **`max_tokens` counts reasoning.** A short budget can be spent entirely on reasoning and
   return an empty `content`. Set `reasoning_effort` to `none` when a task should not reason.
4. **If the engine dies after load**, Strata's server stays up with the engine down. In a
   harness session the next turn was answered 17–21 s later, once Strata's server had started
   the engine again; until then `/model` does not show the entry as serving. Against Strata's
   own server the request sent right after the kill returned HTTP 503 and nothing restarted
   the engine in the 240 s watched. What triggers the restart was not isolated.
5. **If the engine dies just after its server starts listening**, the launch waits instead of
   retrying (bound 960 s). Interrupt it and start again. A load that ends the server process is
   retried once at half the window, and the halving is not remembered.
6. **Start-up notices.** Strata warns of a real-time CPU limit (`RLIMIT_RTTIME`, set by the
   desktop's audio system when `rtkit` is missing) under which Linux may end a program with
   signal 9; no such exit occurred. It also logs `MAP_HUGETLB unavailable` and carries on.
7. **Token counting is estimated.** Strata serves no tokenize endpoint.
8. **Upstream issue #5055** (non-finite logits on RTX 50-series cards with `IQ3_S` and
   `IQ3_XXS`) was not reproduced: the correctness prompts were coherent and no log held a
   `nan` or `non-finite` message. That is one machine and a handful of prompts.

## The earlier llama.cpp route

The same GGUF on llama.cpp, with the experts in system RAM and the rest on the GPU. The
harness launches this route as the model's llama.cpp entry.

```
llama-server -m <shard-1>.gguf -ngl 99 --n-cpu-moe 48 -t 24 --threads-batch 24 -c 32768 -fa on
```

| Measured 2026-10-07, 20 agent tasks | |
|---|---|
| Decode | 23.8 tok/s mean (22.0–27.6) |
| Prompt processing | 178.6 tok/s mean, median 202.0 |
| Server RSS | 44.8 GiB |
| GPU memory | 10.6 of 32.6 GiB |

These are 20 agent tasks read from server timing lines, not a controlled run, and were not
measured again in December. The harness's own speed record for the two entries on this machine
read 258.4 tok/s for Strata and 28.1 tok/s for llama.cpp on 2026-12-03. No ratio is printed:
the two were not run on one workload.

## Not measured

A load from a cold page cache; a `bench/` run; vision (the projector was not used); quality
beyond three correctness prompts, which passed; a dependent multi-turn tool sequence; the
autostart unit; a kill in the first seconds of a load through the harness.
