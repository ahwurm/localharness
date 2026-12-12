# Mac mini

**Status: PROPOSED** (June 2026). The configuration fits on paper; its speeds are estimates
until the [checklist](#to-promote-it-to-tested) is run on the machine.

| | |
|---|---|
| Machine | Apple Mac mini, base model: M4, 16 GB unified, 120 GB/s |
| Model | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B), dense 9B, hybrid attention, Apache 2.0 |
| Quant | MLX 4-bit ([`mlx-community/Qwen3.5-9B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit)), or GGUF `Q4_K_M`, 5.68 GB ([`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)) |
| Runtime | vLLM through [vllm-metal](https://github.com/vllm-project/vllm-metal), OpenAI API on port 8000 |
| Window | 64k; the KV cache at 64k is about 2.1 GB |
| Decode | 22–28 tok/s at short context (published M4 figures); 10–15 estimated at 64k of context |

## Why this model

The weights, 64k of KV cache and macOS must all fit in 16 GB. KV cost per token is set by the
attention layout: the hybrid-attention Qwen 3.5 and 3.6 models keep KV on a quarter of their
layers, and classic full-attention models pay on every layer.

| Candidate | Weights, 4-bit | KV at 64k | On 16 GB |
|---|---|---|---|
| Qwen3.6-27B, dense | 16.8 GB | ~4.2 GB (64 KB/token) | No: the weights alone exceed the RAM, and a Q3 quant (~12 GB) leaves no room for KV |
| Qwen3.6-35B-A3B, MoE | 12.3 GB (`IQ3_XXS`) | ~1.3 GB (20 KB/token) | No: resident only by paging experts from disk. Ollama loaded it whole (~26 GB) and swap-froze the machine |
| Qwen3-14B, dense, older family | 8.5 GB | ~10.5 GB (160 KB/token) | No: full attention, the KV alone takes the headroom |
| **Qwen3.5-9B, dense** | **5.7 GB** | **~2.1 GB (32 KB/token)** | **Yes: about 11 GB with macOS, about 5 GB spare** |

The KV figure comes from the model's `config.json`: 8 full-attention layers of 32, 4 KV heads,
head size 256, K and V at FP16, which is 32 KB per token and 2.1 GB at 65,536 tokens. The 9B is
the newest dense model that fits: Qwen 3.6 and 3.8 ship no dense model below 27B (checked
August 2026).

| At 64k | Resident |
|---|---|
| Weights, 4-bit | ~5.7 GB |
| KV cache, FP16 | ~2.1 GB |
| Runtime buffers | ~0.5–1 GB |
| macOS | ~2.5–3 GB |
| **Spare** | **~4–5 GB** |

## Serve it

vllm-metal 0.2.0 or newer (MLX backend, native arm64 Python 3.12):

```bash
vllm serve mlx-community/Qwen3.5-9B-MLX-4bit \
  --max-model-len 65536 \
  --port 8000
```

Both alternatives keep the model fully resident:

- **llama.cpp**, port 8080:
  `llama-server --model Qwen3.5-9B-Q4_K_M.gguf --ctx-size 65536 --parallel 1 --jinja`.
  Keep `--parallel 1`: some builds divide `--ctx-size` among several slots, so 32k across 4
  slots is 8k per request. If `doctor` shows a smaller window than you launched, check the
  slot count first.
- **Ollama**, port 11434: the qwen3.5 9B library model, on the MLX backend since v0.19.

Qwen's recommended sampling is temperature 0.6, top_p 0.95, top_k 20. On a headless machine
`sudo sysctl iogpu.wired_limit_mb=13312` raises the Metal wired limit for more margin.

The estimate of 10–15 tok/s at depth: each token then reads about 7.8 GB (weights and KV)
instead of 5.7 GB, at 120 GB/s.

`localharness init` finds any of the three and needs nothing configured: see
[the index](README.md#with-the-harness).

## To promote it to TESTED

Run on a base mini. The first two decide it.

- [ ] **Decode of 9.5 tok/s or more for one stream at 48k to 64k of context**
- [ ] **A 64k session with no swap** (`memory_pressure` nominal, no swapouts in `vm_stat`)
- [ ] Time to first token at 8k, 32k and 64k, cold and with the prefix cache. Prefill is
      compute-bound on the M4 and can take minutes cold at this depth.
- [ ] Tool-call success through vllm-metal's parser and through llama.cpp `--jinja`, on the
      `bench/` scenarios. The model has no published BFCL score.
- [ ] Token accounting with thinking on
- [ ] `q8_0` KV on llama.cpp: the quality cost against about 1 GB saved
- [ ] The same agent file on vllm-metal, Ollama and llama.cpp

If decode misses the bar at depth, try llama.cpp against vllm-metal, then `q8_0` KV, then the
`UD-Q3_K_XL` weights (5.05 GB). If all three miss, the floor for this page moves to the 24 GB
mini.
