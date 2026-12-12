# DGX Spark

**Status: TESTED**, June to August 2026. These four configurations were measured with servers
started by hand with the command shown, before the harness sized the launch itself, and none
has been measured again since.

| | |
|---|---|
| Machine | NVIDIA DGX Spark: GB10 Grace Blackwell, SM 12.1 |
| Memory | 128 GB LPDDR5x unified (119 GiB usable), 273 GB/s |
| CPU | 20-core ARM (10 Cortex-X925, 10 Cortex-A725) |

| Model | Kind | Runtime | Files | Window | Decode (tok/s) | Measured |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | dense | llama.cpp, MTP drafting | `UD-Q4_K_XL` 17.9 GB, MTP head 4.5 GB | 64k | 17 prose, 19.5–21.3 code | Aug 2026 |
| DeepSeek V4 Flash | MoE | llama.cpp, DSpark drafter | `UD-Q2_K_XL` ~90 GB, drafter 10.9 GB | 64k | 37–40 | Aug 2026 |
| Qwen3.6-35B-A3B | MoE | vLLM | NVFP4, ~22 GB | 128k | ~78 | Jul 2026 |
| Qwen3.6-27B | dense | vLLM | NVFP4, ~15.6 GB | 64k | 9.5 | Jun 2026 |

These are controlled runs. Agent sessions in August 2026 spread wider, because the gain from
drafting follows the text being generated: 18.25–26.84 tok/s on Qwen3.8-27B and 23.75–47.45 on
DeepSeek V4 Flash. Memory figures come from process accounting at load: on this machine
`nvidia-smi` reports `N/A` and `docker stats` undercounts.

The Qwen 3.8 MoE flagship (~2.4T parameters, ~95B active) does not fit at any quantization:
from the parameter count, about 1.2 TB at NVFP4 and about 600 GB at 2 bits.

## Qwen3.8-27B on llama.cpp

Newer numbers for this model, on an RTX 5090, are on [its page](qwen3.8-27b.md). Here it ran
from two files: `Qwen3.8-27B-UD-Q4_K_XL.gguf` from `unsloth/Qwen3.8-27B-GGUF`, and the MTP head
`Qwen3.8-27B-MTP-ONLY-Q8_0.gguf` from `a4lg/Qwen3.8-27B-MTP-ONLY-GGUF`.

```bash
llama-server \
  -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -md Qwen3.8-27B-MTP-ONLY-Q8_0.gguf \
  --spec-type draft-mtp \
  -ngl 99 -ngld 99 -fa on \
  --host 127.0.0.1 --port 8000 -c 65536 --jinja -a qwen3.8-27b
```

- Decode 11.3 tok/s without MTP (`llama-bench`, prefill excluded); with it 17.0–17.1 on prose
  and 19.5–21.3 on code (wall clock, prefill included). About 34 GB resident, which leaves
  about 85 GB.
- Build llama.cpp from master, mid-August 2026 or newer. An older build loads the model as
  Qwen 3.5, passes short tests, then stops in `ggml_abort` on longer prompts.
- `-ngld 99` puts the draft head on the GPU; on the CPU most of the speedup is lost. `--jinja`
  uses the model's own chat template, which tool calling needs. Check `n_ctx_slot` in the
  startup banner: one request should get all 65,536 tokens.
- Image input through llama.cpp needs the model's projector (`--mmproj`) and was not
  exercised. vLLM could not serve this model here in August 2026.

## DeepSeek V4 Flash on llama.cpp

It fits only at about 2 bits and nearly fills the machine: about 105 GB resident with the
drafter at 64k, and about 90 GB to reload on every restart.

```bash
llama-server \
  -m DeepSeek-V4-Flash-UD-Q2_K_XL-00001-of-00003.gguf \
  -md dspark-DeepSeek-V4-Flash-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 5 --spec-draft-p-min 0.3 \
  --fit off -ngl 99 -ngld 99 -fa on \
  --host 127.0.0.1 --port 8000 -c 65536 --jinja -a deepseek-v4-flash --parallel 1
```

- Decode 17.0 tok/s without drafting and 37–40 with the drafter.
- Needs llama.cpp b10269 or newer. Use `draft-dspark`, not `draft-dflash`, which drafts one
  token off and gives wrong results.
- `--spec-draft-n-max 5`: the drafter was trained on blocks of 5, and larger blocks measured
  slower than no drafting. `--fit off`: the memory planner miscounts two resident models; if
  your build rejects the flag, drop it and read the load output.
- 64k and not 128k because of the 10.9 GB drafter and its own KV. Without drafting 128k fits.

## Qwen3.6-35B-A3B on vLLM

NVIDIA's NVFP4 checkpoint,
[`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4), on vLLM
0.22.1 or newer. Tested on `vllm/vllm-openai:nightly` at digest
`sha256:a671d5fcda70fe9ac6f245f9780821de459fb4ee22c018fd07a0f10a55279bf9`.

```bash
docker run -d --name vllm-qwen36-35b --gpus all --restart no --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v <MODEL_DIR>:/models/serving:ro \
  vllm/vllm-openai:nightly \
  --model /models/serving --host 0.0.0.0 --port 8000 \
  --quantization modelopt --moe-backend marlin --attention-backend flashinfer \
  --kv-cache-dtype fp8 --gpu-memory-utilization 0.5 \
  --max-model-len 131072 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --served-model-name qwen3.6-35b-a3b --enable-prefix-caching
```

- Decode ~78 tok/s for one stream. Time to first token ~0.09 s, and ~7.1 s to the first answer
  token with reasoning on.
- `--max-num-batched-tokens 4096` is required: vLLM's default of 2048 crashes at startup.
- `-p 127.0.0.1:8000:8000` keeps the server on this machine. Publish `-p 8000:8000` only to
  share it on purpose: anything that can reach the port can then use the server.
- With reasoning on, a `max_tokens` of 512 or less can be spent entirely on reasoning. Send
  `chat_template_kwargs: {"enable_thinking": false}` for a direct answer.

## Qwen3.6-27B on vLLM

The first configuration for this machine. There is no official NVFP4 checkpoint: quantize the
BF16 weights with NVIDIA TensorRT Model Optimizer, then serve with the ARM64 container of the
[dgx-spark-playbooks](https://github.com/NVIDIA/dgx-spark-playbooks).

```bash
vllm serve <path-to-local-nvfp4-checkpoint> \
  --quantization modelopt_fp4 \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

- Decode 9.5 tok/s. About 15.6 GB of weights and 4.2 GB of KV at 64k, which leaves about 95 GB.
- The model sometimes emits stray closing tags around a tool call
  ([QwenLM/Qwen3.6#178](https://github.com/QwenLM/Qwen3.6/issues/178)). The harness's parser
  drops them.

## With the harness

`localharness init` finds any of these servers: see [the index](README.md#with-the-harness).
With no server running, its guided setup can install and launch vLLM itself: the published
`Qwen/Qwen3.6-27B-FP8` checkpoint in the `vllm/vllm-openai:nightly` container. Docker and the
NVIDIA container toolkit must already be installed.
