# DGX Spark

**Status: TESTED.** Four configurations, each measured on this machine on the date shown.

| | |
|---|---|
| Machine | NVIDIA DGX Spark: GB10 Grace Blackwell, SM 12.1 |
| Memory | 128 GB LPDDR5x unified (119 GiB usable), 273 GB/s |
| CPU | 20-core ARM (10 Cortex-X925, 10 Cortex-A725) |

## Configurations

| | Model | Runtime | Files | Window | Decode (tok/s) | Measured | Pick it for |
|---|---|---|---|---|---|---|---|
| **A1** | Qwen3.8-27B, dense, takes images and video | llama.cpp, MTP drafting | `UD-Q4_K_XL` 17.9 GB, MTP head 4.5 GB | 64k | 17 prose, 19.5–21.3 code | Aug 2026 | The default: the newest model, the only vision model here, about 85 GB left free |
| **A2** | Qwen3.6-35B-A3B, MoE | vLLM | NVFP4, ~22 GB | 128k | ~78 | Jul 2026 | The fastest decode and the largest window; text only |
| **A3** | DeepSeek V4 Flash, MoE | llama.cpp, DSpark drafter | `UD-Q2_K_XL` ~90 GB, drafter 10.9 GB | 64k | 37–40 | Aug 2026 | The strongest reasoning model that fits; it fills the machine |
| **A4** | Qwen3.6-27B, dense | vLLM | NVFP4, ~15.6 GB | 64k | 9.5 | Jun 2026, not run since | The smallest footprint |

These are controlled runs: a fixed workload, repeated, warm-up excluded. Agent sessions in
August 2026 spread wider, because the gain from drafting follows the text being generated:
18.25–26.84 tok/s on A1 and 23.75–47.45 on A3.

**Does not fit:** the Qwen 3.8 MoE flagship (~2.4T parameters, ~95B active), at any
quantization. From the parameter count it is about 1.2 TB at NVFP4 and still about 600 GB at
2 bits. Do not start the download.

## A1: Qwen3.8-27B on llama.cpp

Dense, 64 layers, a 262,144-token native context, images and video. It publishes an MTP head,
which llama.cpp runs as the draft model.

| File | Size |
|---|---|
| `Qwen3.8-27B-UD-Q4_K_XL.gguf` from `unsloth/Qwen3.8-27B-GGUF` | 17.9 GB |
| `Qwen3.8-27B-MTP-ONLY-Q8_0.gguf` from `a4lg/Qwen3.8-27B-MTP-ONLY-GGUF` | 4.5 GB |

The MTP head is a separate file; it cannot be extracted from the main GGUF.

```bash
llama-server \
  -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -md Qwen3.8-27B-MTP-ONLY-Q8_0.gguf \
  --spec-type draft-mtp \
  -ngl 99 -ngld 99 -fa on \
  --host 127.0.0.1 --port 8000 -c 65536 --jinja -a qwen3.8-27b
```

- **Build llama.cpp from master, mid-August 2026 or newer.** An older build loads the model as
  Qwen 3.5, passes short tests, then stops in `ggml_abort` on longer prompts. Rebuild first
  and discard any number the old build gave.
- `-ngld 99` puts the draft head on the GPU. On the CPU most of the speedup is lost.
- `--jinja` uses the model's own chat template, which tool calling needs.
- `-fa on` takes a value in current builds; a bare `-fa` is not the same.
- Check `n_ctx_slot` in the startup banner: one request should get all 65,536 tokens.

| Measured August 2026 | |
|---|---|
| Decode, MTP off (`llama-bench`, no context) | 11.3 tok/s |
| Decode, MTP on, prose / code (256 tokens, wall clock with prefill) | 17.0–17.1 / 19.5–21.3 tok/s |
| Agent sessions, median of each | 19.9, 24.7, 22.3 tok/s |
| Prefill, 512 and 2048 tokens | ~816–821 tok/s |
| Mean accepted draft length | 2.45 tokens |
| Resident | ~34 GB, which leaves about 85 GB |

Not measured: decode at 32k to 64k of context, and draft acceptance rates. Image input through
llama.cpp needs the model's projector (`--mmproj`) and has not been exercised: the harness's
image input was verified live on vLLM only.

**vLLM does not serve this model here yet.** An NVFP4 checkpoint exists
(`unsloth/Qwen3.8-27B-NVFP4`, 22.6 GB and a 0.85 GB MTP head). In August 2026 the community ARM
build of vLLM 0.17 rejected its quantization config (`compressed-tensors`, `mixed-precision`)
and the NGC 26.07 container failed while starting its engine. Neither attempt kept a log.

## A3: DeepSeek V4 Flash on llama.cpp

A large MoE that fits this machine only at about 2 bits. Its attention (MLA) compresses the KV
cache, so a 128k window costs a few GB over the weights. DeepSeek publishes the DSpark draft
checkpoint (MIT) for it. It is not the daily model here: it nearly fills the machine and
reloads about 90 GB on every restart.

```bash
llama-server \
  -m DeepSeek-V4-Flash-UD-Q2_K_XL-00001-of-00003.gguf \
  -md dspark-DeepSeek-V4-Flash-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 5 --spec-draft-p-min 0.3 \
  --fit off -ngl 99 -ngld 99 -fa on \
  --host 127.0.0.1 --port 8000 -c 65536 --jinja -a deepseek-v4-flash --parallel 1
```

- Needs llama.cpp b10269 or newer (early August 2026).
- `draft-dspark`, not `draft-dflash`, which drafts one token off and gives wrong results.
- `--spec-draft-n-max 5`: the drafter was trained on blocks of 5. The default of 3 wastes it,
  and larger blocks measured slower than no drafting.
- `--fit off`: the memory planner miscounts two resident models. If your build rejects the
  flag, drop it and read the load output.
- `-ngld 99` puts the drafter on the GPU. `-devd` is documented broken.
- 64k and not 128k because of the 10.9 GB drafter and its own KV. Without drafting 128k fits.

| Measured August 2026 | |
|---|---|
| Decode, no drafting | 17.0 tok/s (8 samples, 16.75–17.13) |
| Decode with the drafter, 64k window | 37–40 tok/s, best 40.6 |
| By task, in an earlier 32k round | code ~30, structured ~36, prose ~22 tok/s |
| Agent sessions, median of each | 31.9, 33.0, 33.5, 40.8 tok/s |
| Draft acceptance in those sessions | 0.43–0.80 |
| Resident with the drafter at 64k | ~105 GB |

The spread across sessions is the spread in acceptance. Task type is a tendency, not a
predictor: one 400-token code generation ran at 26.07 tok/s.

## A2: Qwen3.6-35B-A3B on vLLM

35B parameters with about 3B active per token. NVIDIA publishes the NVFP4 checkpoint,
[`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) (~22 GB),
so nothing is quantized locally.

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

- **vLLM 0.22.1 or newer.** Tested on `vllm/vllm-openai:nightly` at digest
  `sha256:a671d5fcda70fe9ac6f245f9780821de459fb4ee22c018fd07a0f10a55279bf9`.
- `--max-num-batched-tokens 4096` is required. The checkpoint's hybrid layers assert a block
  size of 2096, and vLLM's default of 2048 crashes at startup.
- `--reasoning-parser qwen3` moves the reasoning into the `reasoning` field, so `content`
  arrives clean.
- `-p 127.0.0.1:8000:8000` keeps the server on this machine; `--host 0.0.0.0` stays inside the
  container. To share the server on purpose, publish `-p 8000:8000`. When the harness launches
  it, that is `server.bind_all: true`, and `server.require_api_key: true` makes the server
  refuse requests without your `provider.api_key`. It is off by default, so anything that can
  reach the port can use the server.

| Measured July 2026 | |
|---|---|
| Decode | ~78 tok/s (median 77.97 over 5 runs of 256 tokens; 78.3 at 512 tokens) |
| Time to first token | ~0.09 s |
| Time to first answer token, reasoning on | ~7.1 s, after about 600 reasoning tokens |
| Prefill | ~0.8 s at ~1k tokens, ~1.0–1.3 s at ~4k |
| Window | 131,072 |

Method: temperature 0, one stream, medians, warm-up excluded, every request a cache miss.

- With reasoning on, a `max_tokens` of 512 or less can be spent entirely on reasoning: empty
  `content`, `finish_reason: length`. Send `chat_template_kwargs: {"enable_thinking": false}`
  for a direct answer.
- No footprint is given: on this machine's unified memory `docker stats` undercounts and
  `nvidia-smi` reports `N/A`.

## A4: Qwen3.6-27B on vLLM

The first configuration for this machine, kept as the small one. It was measured in June 2026
and has not been run since, so its numbers predate current vLLM builds and the current harness.

Dense, a 262,144-token native context, hybrid attention that keeps KV near 64 KB per token at
FP16 (4.2 GB at 64k), 77.2% on SWE-bench Verified. There is no official NVFP4 checkpoint:
quantize the BF16 weights with NVIDIA TensorRT Model Optimizer, then serve with the ARM64
container of the [dgx-spark-playbooks](https://github.com/NVIDIA/dgx-spark-playbooks).

```bash
vllm serve <path-to-local-nvfp4-checkpoint> \
  --quantization modelopt_fp4 \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

| Measured June 2026 | |
|---|---|
| Decode | 9.5 tok/s |
| Weights, KV at 64k | ~15.6 GB, ~4.2 GB, which leaves about 95 GB |

- Qwen's recommended sampling: temperature 0.6, top_p 0.95, top_k 20.
- The model sometimes emits stray closing tags around a tool call
  ([QwenLM/Qwen3.6#178](https://github.com/QwenLM/Qwen3.6/issues/178)). The harness's parser
  drops them.
- NVFP4 kernels for this GPU generation trailed the datacenter parts in June 2026
  ([NVIDIA forum](https://forums.developer.nvidia.com/t/psa-state-of-fp4-nvfp4-support-for-dgx-spark-in-vllm/353069)),
  and reports on NVFP4 against AWQ were split
  ([one found NVFP4 about 20% faster](https://blog.avarok.net/we-unlocked-nvfp4-on-dgx-spark-and-its-20-faster-than-awq-72b0f3e58b83)).
  Measure again after a vLLM upgrade. The same holds for A2.

## With the harness

`localharness init` finds any of these servers and needs nothing configured: see
[the index](README.md#with-the-harness). With no server running, its guided setup can install
and launch vLLM itself: the published `Qwen/Qwen3.6-27B-FP8` checkpoint in the
`vllm/vllm-openai:nightly` container. Docker and the NVIDIA container toolkit must already be
installed.

To have `localharness start` launch the llama.cpp server for A1 itself, add this to
`~/.localharness/config.yaml`:

```yaml
server:
  runtime: llamacpp
  binary: /home/you/llama.cpp/build/bin/llama-server
  model: /home/you/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
  port: 8000
  extra_args: ["-md", "/home/you/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-MTP-ONLY-Q8_0.gguf",
               "--spec-type", "draft-mtp",
               "-ngl", "99", "-ngld", "99", "-fa", "on", "-c", "65536", "--jinja", "--parallel", "1"]
```

Use full paths: `~` is not expanded. A3 takes the same block with its own files and flags.

## Across all four

- No tool-call parse failure was recorded in the August 2026 sessions on A1, A2 or A3. A4 was
  not run then.
- Drafting gains depend on the text: a prose-only workload lands at the bottom of each range.
- Footprints come from process accounting at load, not from GPU counters, which this machine
  does not report.
