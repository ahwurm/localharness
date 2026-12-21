# Mac mini

**Status: PROPOSED** (June 2026). Nothing here was measured: the configuration fits on paper
and its speeds are estimates until the [checklist](#to-promote-it-to-tested) is run on the
machine.

| | |
|---|---|
| Machine | Apple Mac mini, base model: M4, 16 GB unified, 120 GB/s |
| Model | [`empero-ai/Qwen3.8-9B-Distill`](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill): dense, hybrid attention, Qwen3.5-9B fine-tuned on traces of the Qwen3.8 flagship, Apache 2.0. The same file as the [8 GB GPU](rtx-4060.md) page |
| Quant | GGUF `Q4_K_M`, 5.8 GB ([`empero-ai/Qwen3.8-9B-Distill-GGUF`](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill-GGUF)) |
| Runtime | llama.cpp, OpenAI API on port 8080 |
| Window | 64k; the KV cache at 64k is about 2.06 GiB at FP16, from the rate measured on the 8 GB GPU page |
| Decode | Not yet worked out for the M4. The 8 GB GPU page measured ~39 tok/s on a 273 GB/s machine, which does not carry over to 120 GB/s |

## Why this model

The weights, 64k of KV cache and macOS must all fit in 16 GB.

| Candidate | Weights, 4-bit | KV at 64k | On 16 GB |
|---|---|---|---|
| Qwen3.6-27B, dense | 16.8 GB | ~4.2 GB (64 KB/token) | No: the weights alone exceed the RAM |
| Qwen3.6-35B-A3B, MoE | 12.3 GB (`IQ3_XXS`) | ~1.3 GB (20 KB/token) | No: resident only by paging experts from disk. Ollama loaded it whole (~26 GB) and swap-froze the machine |
| Qwen3-14B, dense, older family | 8.5 GB | ~10.5 GB (160 KB/token) | No: full attention, the KV alone takes the headroom |
| **Qwen3.8-9B-Distill, dense** | **5.8 GB** | **~2.06 GiB (33.0 KB/token)** | **Yes at 64k, by the row's note; the spare with macOS is not worked out** |

The KV figure is the rate measured on the [8 GB GPU](rtx-4060.md#memory) page: only 8 of the
32 layers carry a KV cache, 33.0 KB per token at FP16.

## Serve it

```bash
llama-server \
  --model Qwen3.8-9B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 65536 \
  -ngl 99 \
  --parallel 1 \
  --jinja
```

Keep `--parallel 1`: some builds divide `-c` among several slots. Sampling is temperature 0.6,
top_p 0.95, top_k 20; do not set temperature 0, which the model card warns sends long
generations into repetition loops.

## To promote it to TESTED

Run on a base mini. The first two decide it.

- [ ] **Decode of 9.5 tok/s or more for one stream at 48k to 64k of context**
- [ ] **A 64k session with no swap** (`memory_pressure` nominal, no swapouts in `vm_stat`)
- [ ] Time to first token at 8k, 32k and 64k, cold and with the prefix cache. Prefill is
      compute-bound on the M4 and can take minutes cold at this depth.
- [ ] Tool-call success through llama.cpp `--jinja`; it was native on the 8 GB GPU page.

If decode misses the bar at depth, try `q8_0` KV (`-ctk q8_0 -ctv q8_0`). If that misses, the
floor for this page moves to the 24 GB mini.
