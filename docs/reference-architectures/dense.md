# Dense models

A dense model runs every weight for every token. That makes it simple to size and slower for
its size than an MoE.

- **All of it goes on the GPU.** The weights, the KV cache for the window and the compute
  buffers must fit in VRAM beside whatever the desktop holds. When they do not, take a smaller
  quant, a cheaper KV type or a shorter window, never a layer on the CPU.
- **Decode is bound by memory bandwidth over the whole model.** On a DGX Spark (273 GB/s) the
  17.9 GB Qwen3.8-27B gave 11.3 tok/s before drafting, and the 5.38 GiB Qwen3.8-9B-Distill
  about 39.
- **Drafting is the lever.** MTP took Qwen3.8-27B from 75.3 to 120.0 tok/s on the RTX 5090.
- **The KV cache is what limits the window, and depth costs speed.** KV grows in a straight
  line with the window: 33 KB per token for Qwen3.8-9B-Distill (FP16, measured), about 64 KB
  for Qwen3.6-27B (FP16). On Qwen3.8-27B, decode fell from 120.0 tok/s on short prompts to
  62–74 with 225,063 tokens in context.
- **`q8_0` KV buys a larger window.** For Qwen3.8-9B-Distill it is projected to fit 64k on an
  8 GB card, and it measured no loss of speed (39.0 against 39.4 tok/s). Its effect on answers
  has not been measured.

## Measured

On the [RTX 5090 workstation](rtx-5090.md): 32 GB of VRAM, 64 GB of RAM. Decode is tokens per
second for one stream at a 64k window, with the range in brackets.

| Model | Engine | Files | Windows run | Decode (tok/s) | With the harness | Measured |
|---|---|---|---|---|---|---|
| [Qwen3.8-27B](qwen3.8-27b.md) | llama.cpp, MTP drafting | NVFP4 GGUF, 21.5 GB | 64k to 240k | 120 (107–135) | derived flags checked, no session yet | 2026-12-11 |

## Older

From before the harness sized the launch itself: servers started by hand on the DGX Spark and
for the 8 GB card, and a proposal with nothing measured for the Mac mini. Each machine's page
has the command.

| Model | Machine | Runtime | Files | Window | Decode (tok/s) | Measured |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | [DGX Spark](dgx-spark.md) | llama.cpp, MTP drafting | `UD-Q4_K_XL`, 17.9 GB | 64k | 17 prose, 19.5–21.3 code | Aug 2026 |
| Qwen3.6-27B | [DGX Spark](dgx-spark.md) | vLLM | NVFP4, ~15.6 GB | 64k | 9.5 | Jun 2026 |
| Qwen3.8-9B-Distill | [8 GB GPU](rtx-4060.md) | llama.cpp | `Q4_K_M`, 5.38 GiB | 32k, or 64k with `q8_0` KV | ~39, on a stand-in machine | Sep 2026 |
| Qwen3.5-9B | [Mac mini](mac-mini.md) | vLLM (vllm-metal) | MLX 4-bit, ~5.7 GB | 64k | 10–15, estimated | not yet |
