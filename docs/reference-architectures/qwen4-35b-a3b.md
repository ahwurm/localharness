# Qwen4-35B-A3B

**MoE. Measured 2026-12-11** on the [RTX 5090 workstation](rtx-5090.md), on two engines:
llama.cpp, which the harness launches, and Strata, attached by hand. A third engine, Basalt,
was measured the same way on 2026-12-15 with its own pack of the model, attached by hand.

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

Basalt does not read these files. It runs its own pack, `Qwen4-35B-A3B-NVFP4.basalt` from
[jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt):
34,384,266,513 bytes, SHA-256 starting `09bc931b1a7b`. It is a different quantization (NVFP4
experts, int8 dense weights, an `IQ4_NL` n-gram table), so Basalt's numbers are for a whole
setup, not for the same weights on another engine.

## The engines

| | llama.cpp | Strata | Basalt |
|---|---|---|---|
| Version | build 13190 (`e43fe3ba5`) | 0.2.29 (`3f72fa282`), engine component `strata-q4-lite` 0.1.77 | 0.7.3 |
| Files | `UD-Q4_K_XL` GGUF | the same | its own NVFP4 pack |
| With the harness | launched by it, from a pinned record | attached by hand | attached by hand |
| Decode at 64k (tok/s) | 260 (247–275) | 398 (348–444) once warm, 314 before | 569 (451–716) |
| Windows run | 64k, 128k, 256k | 64k, 128k, 256k | 64k, 128k, 256k |
| Load, files in the page cache | 2.6–3.1 s | 11–20 s | 9.1–12.7 s |
| RAM available while serving | 48–53 GiB | 29–32 GiB | 27–32 GiB |

Strata decodes faster and prefills a large prompt faster. llama.cpp loads faster, leaves more
RAM and is the one the harness launches. Basalt decoded and read prompts fastest of the three,
on its own quantization of the model.

## Measured

All three engines were run the same way, against the engine's own server: see
[how the numbers are measured](README.md#how-to-read-the-numbers). On llama.cpp every
800-token run was all reasoning, because the model reasons by default. On Basalt each run was
400 to 409 tokens of reasoning and then the answer: its `answer-room` setting keeps half of
an 800-token `max_tokens` for the answer.

**Decode at a 65,536 window** (tok/s; mean of 3 runs per prompt type, then all 9 runs):

| | llama.cpp | Strata, first pass after load | Strata, second pass | Basalt, first pass after load |
|---|---|---|---|---|
| Prose | 251.6 | | 371.5 | 489.3 |
| Code | 259.2 | | 397.1 | 547.6 |
| Reasoning | 269.3 | | 424.8 | 670.9 |
| All 9 runs | 260.1 (246.7–275.4) | 314.0 (259.7–376.0) | 397.8 (348.1–444.0) | 569.3 (450.6–716.0) |

Basalt did not warm up the way Strata did: a second and a third pass gave 575.3 and 586.4
tok/s. Its server reported about 2% less than the client-side rate, and the table uses the server's
figure.

**Time to first token on a cold prompt**, and on the same prompt sent again:

| Prompt | llama.cpp | Strata | Basalt |
|---|---|---|---|
| 2k tokens | 0.39 s | 0.92 s | 0.13 s |
| 8k | 1.08 s | 1.48 s | 0.24 s |
| 32k | 3.96 s | 2.52 s | 0.88 s |
| 57k | 7.10 s | 4.04 s | 1.70 s |
| Sent again (prefix cache) | 0.04–0.07 s | 0.02–0.03 s | 0.02–0.03 s |

**By window.** The deep prompt fills about 90% of the window. Decode at depth is the cold run
and its cached reruns, over short answers (174 to 325 tokens on llama.cpp at the larger
windows, 200 to 381 on Basalt).

| Window | Deep prompt | Cold prefill, llama.cpp / Strata / Basalt | Decode at depth (tok/s), llama.cpp / Strata / Basalt | VRAM free, llama.cpp / Strata / Basalt |
|---|---|---|---|---|
| 65,536 | 57k tokens | 7.10 s / 4.04 s / 1.70 s | 266.1–287.0 / not measured / 561.0–587.5 | 5,847 / 5,209 / 7,149 MiB |
| 131,072 | 117k | 15.23 s / 8.69 s / 3.49 s | 252.4–271.7 / 385.6–421.1 / 521.8–564.5 | 4,603 / 4,381 / 6,335 MiB |
| 262,144 | 232k | 33.88 s / 18.40 s / 7.30 s | 207.2–223.4 / 359.2–368.5 / 515.2–559.3 | 2,235 / 2,719 / 4,895 MiB |

Basalt's VRAM figure is the lowest seen while the deep prompt ran, sampled every 0.5 s. With
short prompts it decoded at 577.6 tok/s (477.2–683.3) at 131,072 and 600.7 (447.8–732.0) at
262,144, 9 runs each.

**Other checks:**

| | llama.cpp | Strata | Basalt |
|---|---|---|---|
| Stop on SIGTERM, memory returned | 0.2–0.5 s | 0.9–1.3 s | 1.0–1.4 s |
| Two parallel tool calls, streamed and not | pass | pass | pass |
| Tool calls that depend on each other, 3 turns | pass | pass | pass |
| `reasoning_effort` values accepted | `none`, `low`, `high`, `xhigh`; `medium` is HTTP 400 | `none`, `off`, `low`, `medium`, `high`, `xhigh` | `none`, `off`, `low`, `medium`, `high`, `xhigh`, `max` |
| A second request sent while one runs: its time to first token | 3.07 s | 1.94 s | 0.48 s; the two ran together |
| Drafted tokens accepted | 51–60% | not reported | 59–74% |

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

## On Basalt

[Basalt](https://github.com/jesdga95/basalt) 0.7.3 is a third-party engine that runs only on
NVIDIA Blackwell GPUs. The Linux x64 release archive was unpacked into its own folder, with
the pack in its `models/`:

```
<basalt>/bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --alias qwen4-35b-a3b
  --host 127.0.0.1 --port <port> --kv int8 --max-context 65536 --ple-io ram
  --fit-max-tokens --health-loading 503
```

`--max-context` defaults to 8,192, so it has to be set. The load puts 19.1 GiB on the card,
all 10,240 experts among them, and with `--ple-io ram` page-locks the 10.7 GiB n-gram table
in RAM. It keeps a 9.7 GiB copy of experts in RAM as well, as a standby. After the deepest
prompt at each window the server's `/metrics` still reported 10,240 of 10,240 experts in the
GPU cache and no CPU offload. VRAM in use after load was 22,010 to 22,016 MiB at every window,
because the KV cache is taken as a conversation grows: the 232k-token prompt raised it to a
peak of 27,194 MiB. The server's default sampling is temperature 1.0, top-p 0.95 and top-k 20.

**Drafting at 65,536**, 9 runs each:

| Drafter | Mean (tok/s) | Range | VRAM in use after load |
|---|---|---|---|
| off (`--spec 0`) | 346.6 | 346.3–347.1 | 21,354 MiB |
| MTP (`--drafter mtp`) | 562.0 | 473.0–655.1 | 21,760 MiB |
| DFlash 2 (the default) | 569.3 | 450.6–716.0 | 22,010 MiB |

**With the harness.** LocalHarness 0.34.2 does not launch Basalt, so it was started by hand at
262,144 and the harness attached. On port 8080, Basalt's default, `localharness init` records
it as a llama.cpp server with the 262,144 window, and `doctor` reports that window and exact
token counting. Two sessions were run on another port (issue 1): each started in 2 s, and
plain, tool, file-read and delegated turns and a 600-word generation each finished within
9 s, at 427.9–669.3 tok/s on the status line.

Known issues:

1. **Serve on port 8080, or correct the record.** On another port `init --endpoint` records
   the server as `vllm`, with a 131,072 `max_context_tokens` cap under the 262,144 window. The
   session still counts tokens exactly, because it sees that `/tokenize` answers as
   llama.cpp's does, and `doctor` flags both. Set `provider_type: llamacpp` and raise the cap.
2. **The stop hint can name the wrong unit.** The start line names the systemd unit the
   server runs under as its owner and suggests `systemctl --user stop` on it. This server was
   started from a program the desktop shell had launched, so the unit named was the desktop
   shell's own. Stop a hand-started Basalt with SIGTERM.
3. **Its quantization is its own.** Quality against the GGUF files was not compared beyond
   the three correctness prompts, which passed.

## Not measured

On llama.cpp and Strata: a load from a cold page cache; a `bench/` or Terminal-Bench run;
vision (no projector was loaded); quality beyond three correctness prompts, which passed on
both engines; the `--ple` Q8_0 table; `UD-Q5_K_XL` (Strata's table gives it top-1 97.92%
against 97.69% for `UD-Q4_K_XL`, for 3 GB more VRAM). On Strata also: a harness-managed launch
and a swap through `/model`.

On Basalt: a load from a cold page cache; vision; the MXFP8 pack; `--kv nvfp4`; windows above
262,144; a harness-managed launch and a swap through `/model`.
