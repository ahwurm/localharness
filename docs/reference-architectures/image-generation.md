# Image generation: Qwen-Image-2.1 on ComfyUI

The reference model for the [image plugin](../plugins/image.md). The plugin page covers turning
it on, its settings and where pictures are saved; this page covers the model and the ComfyUI
server you run for it. LocalHarness does not install ComfyUI or download the weights.

## Model files

Put these under ComfyUI's `models/` folder:

```
models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors   (about 7.3 GB)
models/text_encoders/qwen3vl_8b_int8_convrot.safetensors          (about 9.4 GB)
models/vae/qwen_image_2.1_vae_bf16.safetensors                    (about 0.7 GB)
```

**License: Qwen Research License.** Personal, non-commercial use, with no carve-out for
outputs: do not ship its pictures commercially. The weights are not distributed with this repo.

## Run ComfyUI

```
venv/bin/python main.py --listen 127.0.0.1 --port 8188
```

On a DGX Spark (GB10) the INT8 kernels compile on first use and need the Python headers:

```
cd ~/ComfyUI
C_INCLUDE_PATH="$HOME/ComfyUI/pyheaders/python3.12:$HOME/ComfyUI/pyheaders" \
  venv/bin/python main.py --listen 127.0.0.1 --port 8188
```

Then `localharness plugins enable image` asks for the address and checks it, and `localharness
doctor` shows whether ComfyUI answers and has every file the template needs. `localharness
plugins info image` prints a prompt for your coding agent that sets all of this up for your
machine. You start and stop ComfyUI yourself (tmux, systemd); when it is down the harness says
what to start.

## Measured

On the GB10, 2026-09-21:

| | |
|---|---|
| 1024×1024, 30 steps | ~24 s |
| 512×512, 8 steps, weights warm | ~4 s |
| Peak memory | ~15–20 GB |

It runs beside the serving LLM: checked live next to vLLM on this machine, with no GPU swap and
no pause in serving.

**Keep `UNETLoader.weight_dtype` at `default`** (or plain `fp8_e4m3fn`). `fp8_e4m3fn_fast`
corrupts Qwen-Image output. The shipped template pins `default`, and a unit test pins the
template.

## Another model is another template

A template is a ComfyUI graph in API format (JSON) with placeholders: `__LH_PROMPT__`, which it
must contain, and optionally `__LH_WIDTH__`, `__LH_HEIGHT__`, `__LH_STEPS__`, `__LH_SEED__` and
`__LH_PREFIX__`. The numbers are written as quoted placeholders and substituted after parsing.
Top-level keys without a `class_type` are stripped before the request, so a template can carry
`_comment` keys. Point `image.workflow` at your template; the shipped one is
[`qwen-image-2.1.json`](../../src/localharness/tools/builtin/workflows/qwen-image-2.1.json).
