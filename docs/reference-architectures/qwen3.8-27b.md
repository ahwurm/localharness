# Qwen3.8-27B

**Dense. Measured 2026-12-11** on the [RTX 5090 workstation](rtx-5090.md), on llama.cpp, with
the flags the harness derives checked against llama.cpp's own server. No harness session has
run on it yet. An older, hand-launched run on a DGX Spark is on [that page](dgx-spark.md).

The dense base model of the Qwen 3.8 family: every weight runs for every token. It has a
262,144-token native context and takes images and video. The file is NVIDIA's NVFP4 quant as
a GGUF, `Qwen3.8-27B-Nvidia-NVFP4.gguf` (21,467,224,576 bytes, checksum not recorded), with
the MTP draft layer inside it.

```
<llama.cpp>/build/bin/llama-server -m <gguf-dir>/Qwen3.8-27B-Nvidia-NVFP4.gguf -c 65536
  -ngl 99 -fa on --jinja -np 1 -ctk q8_0 -ctv q8_0 --fit off --metrics
  --spec-type draft-mtp --spec-draft-n-max 3
```

llama.cpp build 13190. Dense weights, KV and compute are all on the GPU: 66 of 66 layers, 16
of them with a KV cache.

## Measured

Run against llama.cpp's own server: see
[how the numbers are measured](README.md#how-to-read-the-numbers). Rates are the server's own
timings; no client-side check was made for this model.

**Decode and MTP drafting at a 65,536 window** (tok/s; mean of 3 runs per prompt type, then
all 9 runs):

| Setting | Prose | Code | Reasoning | All 9 runs | VRAM free after |
|---|---|---|---|---|---|
| No drafting | 75.4 | 75.2 | 75.3 | 75.3 (75.2–75.5) | 10,819 MiB |
| `--spec-draft-n-max 2` | 109.4 | 116.5 | 123.0 | 116.3 (108.2–124.5) | 9,449 MiB |
| `--spec-draft-n-max 3` | 111.9 | 115.9 | 132.3 | 120.0 (106.6–135.0) | 9,445 MiB |
| n-max 3, thinking off | 125.5 | 165.0 | 168.8 | 153.1 (123.5–173.1) | 9,445 MiB |
| n-max 3 with `--spec-draft-p-min 0.6` (what the harness derives) | 99.3 | 98.1 | 111.4 | 102.9 (93.7–114.8) | 9,445 MiB |

**Time to first token on a cold prompt**, and on the same prompt sent again (n-max 3):

| 2k tokens | 8k | 32k | 57k | Sent again (prefix cache) |
|---|---|---|---|---|
| 0.61 s | 1.53 s | 6.32 s | 13.26 s | 0.08–0.14 s |

**By window** (n-max 3, `q8_0` KV, one slot). The deep prompt fills about 90% of the window;
decode at depth is the cold run and its cached reruns, over short answers (217 to 587 tokens
at the larger windows):

| Window | Deep prompt (tokens) | Cold prefill | Decode at depth (tok/s) | VRAM free |
|---|---|---|---|---|
| 65,536 | 57,222 | 13.26 s | 104.8–108.9 | 9,445 MiB |
| 131,072 | 117,133 | 35.69 s | 83.0–87.8 | 6,629 MiB |
| 196,608 | 178,808 | 68.98 s | 70.5–76.7 | 3,813 MiB |
| 229,376 | 209,867 | 89.51 s | 70.7–76.1 | 2,405 MiB |
| 245,760 | 225,063 | 100.68 s | 62.4–74.2 | 1,701 MiB |

The 65,536 VRAM figure is after the decode runs. Host RAM use was not recorded.

**Other checks:**

| | |
|---|---|
| Load, files in the page cache | 2–2.6 s |
| Two parallel tool calls, streamed and not | pass |
| Tool calls that depend on each other, 3 turns | pass |
| `reasoning_effort` values accepted | `low`, `medium`; `high` is HTTP 400; `xhigh` not sent |
| Drafted tokens accepted, n-max 3 | 38–51% |

## With the harness

For this file the harness derives `-c 243200`, `q8_0` KV and MTP drafting with p-min 0.6, and
leaves llama.cpp its default 4 slots. On build 13190 that fits: all 66 layers on the card,
1,555 MiB of VRAM free after load, 111.3 tok/s. On the October build (11435) the same launch
reported `1.5 GiB of layers on the CPU, decode will be slow`; that one `/model` swap is the
only harness evidence so far.

## Known issues

1. **Decode falls with depth**, from 120.0 tok/s on short prompts to 104.8–108.9 with 57k
   tokens in context and 62–74 with 225,063. Cold prefill falls too: 5,684 tok/s at 8k tokens,
   4,448 at 57k, 2,236 at 225k.
2. **The derived p-min 0.6 is slower** than drafting without it (102.9 against 120.0 tok/s),
   although more drafted tokens were accepted. A record with `speculative: draft-mtp`, which
   drops the threshold on [Qwen4-35B-A3B](qwen4-35b-a3b.md), was not tried on this model.
3. **`reasoning_effort: high` is HTTP 400**: this template supports low, medium and xhigh.
4. **245,760 is the largest window measured**, with 1,701 MiB of VRAM free on a card that also
   drives the display. 262,144 was not tried.

## Not measured

A load from a cold page cache; a `bench/` run; vision (no projector was loaded); quality
beyond three correctness prompts, which passed; `reasoning_effort: xhigh`; thinking off at
other settings; decode at depth without drafting; an f16 KV cache; the time to stop; a harness
session.
