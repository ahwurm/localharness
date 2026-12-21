# Reference architectures

Local-model setups measured with LocalHarness: for each model, the command that runs it, the
speed it gave and what to watch for.

## Models

| Kind | What that means | Model pages |
|---|---|---|
| [MoE](moe.md) | A few of the experts run for each token: fast for its size, and the experts may sit in RAM | [Qwen4-35B-A3B](qwen4-35b-a3b.md), [Swift Qwen3.8 Flash-Next](swift-qwen3.8-flash-next.md) |
| [Dense](dense.md) | Every weight runs for each token: the whole model must fit in VRAM | [Qwen3.8-27B](qwen3.8-27b.md) |

These three were measured in December 2026 on the RTX 5090 workstation. Each kind's page has
the table of speeds and what decides whether a model fits; each model's page has the command,
the numbers and the known issues.

## Machines

| Machine | Memory | Status | Models |
|---|---|---|---|
| [RTX 5090 workstation](rtx-5090.md) | 32 GB VRAM, 64 GB RAM | TESTED, Dec 2026 | Qwen4-35B-A3B, Swift Qwen3.8 Flash-Next, Qwen3.8-27B |
| [DGX Spark](dgx-spark.md) | 128 GB unified, 273 GB/s | TESTED, Jun to Aug 2026 | Qwen3.8-27B, DeepSeek V4 Flash, Qwen3.6-35B-A3B, Qwen3.6-27B |
| [8 GB GPU](rtx-4060.md) | 8 GB VRAM, 16 GB RAM, 272 GB/s | PROPOSED, Sep 2026 | Qwen3.8-9B-Distill |
| [Mac mini](mac-mini.md) | 16 GB unified, 120 GB/s | PROPOSED, Jun 2026 | Qwen3.8-9B-Distill |

TESTED: every number was measured on that machine. PROPOSED: the configuration fits on paper or
ran on a stand-in machine. The DGX Spark and 8 GB numbers come from servers started by hand,
before the harness sized the launch itself, and the Mac mini page is a proposal with nothing
measured. Those three pages are kept short.

## How to read the numbers

- **The bar.** A configuration is listed when a 64k window fits beside the weights and one
  stream decodes at 9.5 tok/s or more. An agent waits on one stream, so batch throughput does
  not count. Two configurations fall short on the window: Qwen3.8-9B-Distill on an 8 GB card
  reaches 64k only with `q8_0` KV, and Swift Flash-Next on llama.cpp serves 32k.
- **Method.** The December 2026 numbers are 9 runs each against the engine's own
  OpenAI-compatible server: 3 runs for each of 3 prompt types (prose, code, reasoning), 800
  generated tokens, one request at a time, thinking on, rates from the server's timings. The
  client-side figure agreed within 0.3% where it was checked. Older numbers state their method
  on their page.
- **In a session** speeds spread wider than these ranges, because the gain from drafting
  follows the text being generated. Each page gives session figures where a session was run.
- **Model policy.** Each machine runs the newest model that meets the bar on it. Qwen is the
  family the harness is developed against; DeepSeek V4 Flash is the tested exception.

## Terms

- **Window**: the context the server is started with, in tokens. 64k is 65,536.
- **KV cache**: the per-token memory a model keeps for its window. It grows with the window
  and is what limits it.
- **Memory bandwidth** (GB/s): how fast the machine reads its memory. One-stream decode of a
  model that fits is bound by it.
- **Drafting** (speculative decoding): a small head or model guesses the next few tokens and
  the main model checks them in one pass. Wrong guesses are dropped, so the text is unchanged
  and only the speed moves. MTP is a draft head that ships with the model.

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
  [Strata](../runtimes/strata.md) is set up from `/model`. A
  [Basalt](qwen4-35b-a3b.md#on-basalt) server is started by hand and attached with `init`.
  Which runtime is validated where is in the [README](../../README.md#supported-runtimes).
- A run with nobody watching is covered in [docs/run.md](../run.md) and
  [SECURITY.md](../../SECURITY.md).

## Also here

[image-generation.md](image-generation.md): the image plugin's reference model, Qwen-Image-2.1 on
ComfyUI.
