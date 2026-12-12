# Reference architectures

The machines LocalHarness is developed and measured on: what to run on each, the command that
runs it, and the speed it gave. Find the machine closest to yours, then the row you want.

## Machines

| | Machine | Memory | Status | Page |
|---|---|---|---|---|
| **A** | NVIDIA DGX Spark (GB10) | 128 GB unified, 273 GB/s | TESTED | [dgx-spark.md](dgx-spark.md) |
| **B** | Apple Mac mini (M4, base model) | 16 GB unified, 120 GB/s | PROPOSED | [mac-mini.md](mac-mini.md) |
| **C** | 8 GB GPU (RTX 4060 class) with 16 GB RAM | 8 GB VRAM, 272 GB/s | PROPOSED | [rtx-4060.md](rtx-4060.md) |
| **D** | RTX 5090 with 64 GB RAM | 32 GB VRAM | TESTED | [rtx-5090.md](rtx-5090.md) |

TESTED: every number was measured on that machine. PROPOSED: the configuration fits on paper or
ran on a stand-in machine, and its page lists what a run on the real hardware still has to show.

## What runs on them

Decode is tokens per second for one stream, with the range in brackets.

| | Model | Runtime | Quant | Window | Decode (tok/s) | Measured |
|---|---|---|---|---|---|---|
| **A1** | Qwen3.8-27B, dense, takes images | llama.cpp, MTP drafting | `UD-Q4_K_XL`, 17.9 GB | 64k | 17 prose, 19.5–21.3 code | Aug 2026 |
| **A2** | Qwen3.6-35B-A3B, MoE | vLLM | NVFP4, ~22 GB | 128k | ~78 | Jul 2026 |
| **A3** | DeepSeek V4 Flash, MoE | llama.cpp, DSpark drafter | `UD-Q2_K_XL`, ~90 GB | 64k | 37–40 | Aug 2026 |
| **A4** | Qwen3.6-27B, dense | vLLM | NVFP4, ~15.6 GB | 64k | 9.5 | Jun 2026 |
| **B** | Qwen3.5-9B, dense | vLLM (vllm-metal) | MLX 4-bit, ~5.7 GB | 64k | 10–15, estimated | not yet |
| **C** | Qwen3.8-9B-Distill, dense | llama.cpp | `Q4_K_M`, 5.38 GiB | 32k, or 64k with `q8_0` KV | ~39, on a stand-in | Sep 2026 |
| **D1** | Swift Qwen3.8 Flash-Next, MoE | Strata, MTP drafting | `IQ3_XXS`, 76 GB | 64k to 256k | 244 (205–289) | 2026-12-03 |
| **D2** | the same | llama.cpp, experts in RAM | the same | 32k | 23.8 (22.0–27.6) | Oct 2026 |
| **D3** | Qwen4-35B-A3B, MoE | llama.cpp, MTP drafting | `UD-Q4_K_XL`, 36 GB | 64k to 256k | 260 (247–275) | 2026-12-11 |
| **D4** | the same | Strata, MTP drafting | the same | 64k to 256k | 398 (348–444), once warm | 2026-12-11 |
| **D5** | Qwen3.8-27B, dense | llama.cpp, MTP drafting | NVFP4 GGUF, 21.5 GB | 64k to 240k | 120 (107–135) | 2026-12-11 |

D1 and D3 to D5 are measured at the 64k window. Rows for different models are not ranked
against each other. The Qwen 3.8 MoE flagship (~2.4T parameters) fits none of these machines
at any quantization.

## How to read the numbers

- **The bar.** A configuration is listed when a 64k window fits beside the weights and one
  stream decodes at 9.5 tok/s or more. An agent waits on one stream, so batch throughput does
  not count. C reaches 64k with `q8_0` KV; D2 serves 32k and is kept to compare against D1.
- **Method.** D1, D3, D4 and D5 are 9 runs each: 3 runs for each of 3 prompt types (prose,
  code, reasoning), 800 generated tokens, one request at a time, timed by the engine's own
  server. The older rows state their method on their page.
- **In a session** speeds spread wider than these ranges, because the gain from drafting
  follows the text being generated. Each page gives session figures where a session was run.
- **Model policy.** Each machine runs the newest model that meets the bar on it. Qwen is the
  family the harness is developed against; A3 is the tested exception.

## Terms

- **Window**: the context the server is started with, in tokens. 64k is 65,536.
- **Memory bandwidth** (GB/s): how fast the machine reads its memory. One-stream decode of a
  model that fits is bound by it.
- **KV cache**: the per-token memory a model keeps for its window. It grows with the window
  and is what limits it.
- **MoE** (mixture of experts): only a few of the model's expert blocks run for each token, so a
  35B model computes like a 3B one. The experts may sit in RAM.
- **Drafting** (speculative decoding): a small head or model guesses the next few tokens and
  the main model checks them in one pass. Wrong guesses are dropped, so the text is unchanged
  and only the speed moves. MTP is a draft head that ships with the model.

## Fitting a model on other hardware

A model fits when its weights, the KV cache for the window, the compute buffers and whatever
the desktop holds all fit in VRAM. Two things may sit in RAM instead: an MoE's experts (D1,
D2) and lookup tables that do no compute (D3's token tables). When a model does not fit, take
a smaller quant, a cheaper KV type or a shorter window, never a layer on the CPU.

- **A spilled layer costs most of the speed.** On D3 a window too large for the card pushed the
  experts of 4 layers to the host, and decode fell from 260 to 128 tok/s.
- **KV grows in a straight line with the window**, at a rate set by the model: 33 KB per token
  for the 9B on C (FP16, measured), about 64 KB for Qwen3.6-27B (FP16), and 19–20 KB of VRAM
  for Qwen4-35B-A3B (`q8_0` KV with its draft context, measured).
- **`q8_0` KV is the cheap way to a larger window.** On C it fits 64k on 8 GB with no measured
  loss of speed (39.0 against 39.4 tok/s).
- **One slot.** Start llama.cpp with `--parallel 1` (`-np 1`). Some builds divide `-c` among
  their default slots (32k across 4 slots is 8k per request), and build 13190 spent about
  1.2 GiB more VRAM on them.
- **Draft when the model ships a draft head.** MTP took D3 from 203 to 260 tok/s and D5 from 75
  to 120, for about 0.9 GiB of VRAM on D3.
- **Experts in RAM need the RAM.** D1 page-locks about 40 GiB of experts, which makes 64 GB the
  floor.

## With the harness

- On a first run the harness takes the first of these it finds: a server already answering on
  port 8081, 8000, 11434, 1234 or 8080; GGUF files under `~/models` or `~/.cache/huggingface`;
  failing both, a model it offers for this machine, asking before it downloads.
- It reads the served window from the runtime, so no agent file restates it.
  `context.max_context_tokens` (in an agent's file, or under `org:` in `config.yaml`) is only a
  cap below that window, and `context.model_context_overrides` caps one served model by name.
  The name must match exactly: a mistyped one falls back to `max_context_tokens`. A cap above
  the served window stops `localharness start` with an error.
- To have `localharness start` launch the server itself, put a page's flags in the `server:`
  block of `~/.localharness/config.yaml`, as shown for [llama.cpp](../runtimes/llamacpp.md),
  [Ollama](../runtimes/ollama.md) and [LM Studio](../runtimes/lmstudio.md). vLLM's commands are
  on the [DGX Spark](dgx-spark.md) and [Mac mini](mac-mini.md) pages, and
  [Strata](../runtimes/strata.md) is set up from `/model`. Which runtime is validated where is
  in the [README](../../README.md#supported-runtimes).
- A run with nobody watching is covered in [docs/run.md](../run.md) and
  [SECURITY.md](../../SECURITY.md).

## Also here

[image-generation.md](image-generation.md): the image plugin's reference model, Qwen-Image-2.1 on
ComfyUI.
