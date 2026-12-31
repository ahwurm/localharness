# The image plugin

The `image` plugin makes pictures with a ComfyUI server that you run on your own machine. It ships with LocalHarness, is off until you turn it on, and its code is [`image_plugin.py`](../../src/localharness/tools/builtin/image_plugin.py).

## Turn it on and off

```bash
localharness plugins enable image                                         # on a terminal: asks for the ComfyUI address, then checks it
localharness plugins enable image --set comfyui_url=http://127.0.0.1:8188  # in a script
localharness plugins disable image
```

The script form does not run the check; run `localharness doctor` afterwards. In a running session, type `/plugins enable image`: the first time, or while it is not set up, it asks the same question and checks it, then it restarts the session with image on, your conversation kept. From a shell it takes effect at the next `localharness start`. Until `image.comfyui_url` is set, the plugin reports itself unconfigured and adds nothing.

When the check fails, it prints six short lines (the three model files and how to start ComfyUI) and a prompt to paste into your coding agent, filled in with your address and the GPU your machine reports. `localharness plugins info image` prints that prompt any time.

## What it adds

- The `generate_image` tool, for the agent.
- `localharness generate-image "<prompt>"` with `--width`, `--height`, `--steps`, `--seed` and `--out`.
- A `doctor` check that asks ComfyUI whether it answers and has the template's model files.

Pictures are saved under `<state dir>/artifacts/image/` (the project's `.localharness/` in a project, `~/.localharness/` otherwise), named by an id LocalHarness makes (`art-YYYYMMDD-HHMMSS-xxxxxx`) and kept until you delete them. The web app serves only folders under `artifacts/` and only ids of that shape, and a new project's `.localharness/.gitignore` keeps them out of git. `localharness generate-image` writes where `--out` says, or to `./image-<YYYYmmdd-HHMMSS>-<hex6>.png` in the current folder. The phone app shows them inline and in its Pictures gallery, and the Discord bot posts them as files.

## Settings

| Setting | Meaning |
|---|---|
| `image.enabled` | Default off; a project may switch it. |
| `image.comfyui_url` | **Machine-level only.** Your ComfyUI server's address, e.g. `http://127.0.0.1:8188`. |
| `image.workflow` | **Machine-level only.** Path to your own ComfyUI workflow template; empty uses the shipped `qwen-image-2.1` one. |
| `image.timeout_s` | Seconds to wait for one picture; the first one also loads the model. Default 570. |

A project cannot set the two machine-level ones: ComfyUI runs whatever graph it is sent, so a repository you clone must never choose the server or the graph. A project can turn image on, but only against the server your machine already points at.

## Not there yet

- LocalHarness does not install or start ComfyUI and does not download its model files (about 17 GB for the shipped template, under the Qwen Research License: personal, non-commercial use). The [setup guide](../reference-architectures/image-generation.md) says what to run.
- The terminal does not display pictures; it prints where each one is stored.

## More

- [Setup guide: the model files and ComfyUI](../reference-architectures/image-generation.md)
- [README, the bundled plugins](../../README.md#plugins)
- [localharness.dev/plugins/image](https://localharness.dev/plugins/image/)
- [Write your own plugin](../../examples/plugin-template/README.md)
