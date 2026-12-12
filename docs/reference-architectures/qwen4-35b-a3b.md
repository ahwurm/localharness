# Qwen4-35B-A3B

**MoE. Measured 2026-12-11** on the [RTX 5090 workstation](rtx-5090.md), on two engines:
llama.cpp, which the harness launches, and Strata, attached by hand.

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (released 2026-12-04) has 35B
parameters with about 3B active per token: 256 experts per block with 8 used, and 40 blocks of
which 10 are full attention, so the KV cache is small. The header declares a 1,048,576
context. An MTP draft layer is built in. A per-layer n-gram embedding table sits alone in the
second shard; it is a lookup, not compute, and stays in host RAM. That is how 36 GB of files
fit a 32 GB card: 2.31 GiB of dense weights and 20.44 GiB of experts go on the GPU, and the
11.00 GiB of token tables stay in RAM.

| File (unsloth `UD-Q4_K_XL`) | Bytes | SHA-256 starts |
|---|---|---|
| Shard 1, revision `3260a77d` | 24,719,106,144 | `df7f699db92f` |
| Shard 2, the n-gram table | 11,520,258,240 | `419b93856e79` |

## The two engines

| | llama.cpp | Strata |
|---|---|---|
| Version | build 13190 (`e43fe3ba5`) | 0.2.29 (`3f72fa282`), engine component `strata-q4-lite` 0.1.77 |
| With the harness | launched by it, from a pinned record | attached by hand |
| Decode at 64k (tok/s) | 260 (247–275) | 398 (348–444) once warm, 314 before |
| Windows run | 64k, 128k, 256k | 64k, 128k, 256k |
| Load, files in the page cache | 2.6–3.1 s | 11–20 s |
| RAM available while serving | 48–53 GiB | 29–32 GiB |

Strata decodes faster and prefills a large prompt faster. llama.cpp loads faster, leaves more
RAM and is the one the harness launches.

## Measured

Both engines were run the same way, against the engine's own server: see
[how the numbers are measured](README.md#how-to-read-the-numbers). On llama.cpp every
800-token run was all reasoning, because the model reasons by default.

**Decode at a 65,536 window** (tok/s; mean of 3 runs per prompt type, then all 9 runs):

| | llama.cpp | Strata, first pass after load | Strata, second pass |
|---|---|---|---|
| Prose | 251.6 | | 371.5 |
| Code | 259.2 | | 397.1 |
| Reasoning | 269.3 | | 424.8 |
| All 9 runs | 260.1 (246.7–275.4) | 314.0 (259.7–376.0) | 397.8 (348.1–444.0) |

**Time to first token on a cold prompt**, and on the same prompt sent again:

| Prompt | llama.cpp | Strata |
|---|---|---|
| 2k tokens | 0.39 s | 0.92 s |
| 8k | 1.08 s | 1.48 s |
| 32k | 3.96 s | 2.52 s |
| 57k | 7.10 s | 4.04 s |
| Sent again (prefix cache) | 0.04–0.07 s | 0.02–0.03 s |

**By window.** The deep prompt fills about 90% of the window. Decode at depth is the cold run
and its cached reruns, over short answers (174 to 325 tokens on llama.cpp at the larger
windows).

| Window | Deep prompt | Cold prefill, llama.cpp / Strata | Decode at depth (tok/s), llama.cpp / Strata | VRAM free, llama.cpp / Strata |
|---|---|---|---|---|
| 65,536 | 57k tokens | 7.10 s / 4.04 s | 266.1–287.0 / not measured | 5,847 / 5,209 MiB |
| 131,072 | 117k | 15.23 s / 8.69 s | 252.4–271.7 / 385.6–421.1 | 4,603 / 4,381 MiB |
| 262,144 | 232k | 33.88 s / 18.40 s | 207.2–223.4 / 359.2–368.5 | 2,235 / 2,719 MiB |

**Other checks:**

| | llama.cpp | Strata |
|---|---|---|
| Stop on SIGTERM, memory returned | 0.2–0.5 s | 0.9–1.3 s |
| Two parallel tool calls, streamed and not | pass | pass |
| Tool calls that depend on each other, 3 turns | pass | pass |
| `reasoning_effort` values accepted | `none`, `low`, `high`, `xhigh`; `medium` is HTTP 400 | `none`, `off`, `low`, `medium`, `high`, `xhigh` |
| A second request sent while one runs: its time to first token | 3.07 s | 1.94 s |
| Drafted tokens accepted | 51–60% | not reported |

## On llama.cpp

```
<llama.cpp>/build/bin/llama-server -m <gguf-dir>/…-00001-of-00002.gguf -c 65536
  -ngl 999 -fa on --jinja -np 1 -ctk q8_0 -ctv q8_0 -ot per_layer_token_embd=CPU --fit off
  --spec-type draft-mtp --spec-draft-n-max 2
```

Measured on build 13190; the October build (11435) cannot load the file. The `-ot` is not
needed on this build: the table stays in host RAM without it. Dense weights, experts, KV and
compute are all on the GPU. Each token of window costs 18.8 to 19.9 kB of VRAM, and the MTP
context about 910 MiB.

**MTP drafting at 65,536**, 9 runs each:

| Drafting | Mean (tok/s) | Range |
|---|---|---|
| off | 202.9 | 196.1–206.3 |
| `--spec-draft-n-max 1` | 243.8 | 237.5–252.9 |
| `--spec-draft-n-max 2` | 260.1 | 246.7–275.4 |
| `--spec-draft-n-max 3` (llama.cpp's default) | 257.7 | 231.3–284.3 |
| `--spec-draft-n-max 4` | 260.4 | 223.3–300.2 |
| n-max 3 with `--spec-draft-p-min 0.6` (what the harness derives) | 205.7 | 180.8–229.8 |

**With the harness.** LocalHarness 0.33.0 launches llama.cpp for this file. Its record (the
`server:` block, or the `lifecycle:` block of the model's entry) needs three fields, and
`binary:` for a build that knows Qwen4:

```yaml
context: 262144
speculative: draft-mtp
extra_args: ["--spec-draft-n-max", "2", "-np", "1"]
binary: <llama.cpp>/build/bin/llama-server
```

With its flags everything stays on the card at 262,144: 262.4 tok/s standalone (6 runs,
228.4–279.7) with 2,253 MiB of VRAM free, and 261.3 tok/s with 4,605 MiB free at 131,072.

A session was ready for input 6 s after the launch was confirmed, ran plain, tool and
delegated turns at 225.8–307.2 tok/s, and swapped to the dense
[Qwen3.8-27B](qwen3.8-27b.md) in 26 s and back in 12 s.
After `/exit` the server keeps running.

Known issues:

1. **Pin `context`.** Left alone the harness derives a 336,640 window, which llama.cpp cannot
   keep on the card: it moves the experts of 4 layers to the host, decode falls to 127.6 tok/s
   (112.6–142.0) and cold prefill of 57k tokens to 3,304 tok/s, while the start line still says
   all on the GPU.
2. **Set `speculative: draft-mtp` and n-max 2.** The `--spec-draft-p-min 0.6` the harness
   derives costs about a fifth of the speed (205.7 against 260.1 tok/s).
3. **Set `-np 1`.** The default slots cost about 1.2 GiB of VRAM at the same window.
4. **Set `binary:` to a build that knows Qwen4.** A new entry inherits the primary record's
   binary, and the October build fails with `unknown pre-tokenizer type: 'qwen4'` without
   saying it is too old. A hand-set `binary:` is held until confirmed at a terminal.
5. **`reasoning_effort: medium` is HTTP 400** with this chat template;
   `chat_template_kwargs.enable_thinking: false` turns thinking off. The server's default
   `min_p` is 0.05, where the model card says 0.0.
6. **Two wrong labels.** The set-up screen says "23.0 GB" for the 24.72 GB shard, and `doctor`
   kept printing "not planned: its record has changes you have not confirmed" after the binary
   was confirmed.

## On Strata

Strata 0.2.29 was installed beside the 0.2.24 used for
[Swift Flash-Next](swift-qwen3.8-flash-next.md), with its own data folder and
`XDG_CONFIG_HOME`. The config's arguments, with MTP on:

```
--expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8 --spec 2 --max-context 65536
```

Setup writes a 24 GB trunk view, a pack and a drafter runtime, and puts the engine component
(718 MB) in `~/.local/share/strata/components`; MTP runs with `qwen4_mtp_spec` 3. The load
reads the experts into RAM (19.92 GiB), then puts all 10,240 of them in VRAM.

**With the harness.** The managed Strata launch accepts only the Swift Flash-Next shards, so
Strata was started by hand and the harness attached. `init --endpoint` detects the server as
`vllm` and the session then refuses to start; with `provider_type: strata` set on the endpoint
it starts in 17 s with estimated token counting. Plain, tool and delegated turns ran at
385.2–441.5 tok/s.

Known issues:

1. **The engine warms up.** The first pass after load averaged 314.0 tok/s and the second
   397.8. Quote the second only with that said.
2. **RAM and swap.** The engine keeps the experts in RAM as well, and a conversation cache of
   up to 10.5 GiB: it holds 36.3–37.6 GiB, and available RAM falls from about 57 GiB to
   29–32 GiB. Swap filled, and 7.3 GiB of it was still in use after the engine stopped.
3. **A hash notice.** Strata 0.2.29 pins an older hash for shard 1 (`c70ce391c1a6`), from
   before unsloth replaced the in-file MTP block on 2026-12-07. It accepts the file with a
   notice.

**Strata's own Ultra pack** for this model (`Ultra.strata`, set up with
`--model Ultra --context 65536 --vision no --mtp on --ple q8`) was slower than the GGUF route:
197.5 against 397.8 tok/s on the second pass, 5,044 against 14,148 tok/s of cold prefill at
57k tokens, and no prompt cache, so a repeated 57k prompt took 11.31 s against 0.03 s. Strata
says it has not run this pack on RTX 50 cards yet. Its files matched the model card's SHA-256,
except `MTP-ptq-e45bb9529f2e.strata`, which the card does not list
(`33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248`).

## Not measured

A load from a cold page cache; a `bench/` or Terminal-Bench run; vision (no projector was
loaded); quality beyond three correctness prompts, which passed on both engines; the `--ple`
Q8_0 table; `UD-Q5_K_XL` (Strata's table gives it top-1 97.92% against 97.69% for
`UD-Q4_K_XL`, for 3 GB more VRAM). On Strata also: a harness-managed launch and a swap through
`/model`.
