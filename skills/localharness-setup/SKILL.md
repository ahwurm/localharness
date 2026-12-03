---
name: localharness-setup
description: Helper notes for a coding agent setting up localharness with a local model on this machine, so `localharness start` runs and manages it with nothing left to set up.
---

# Setting up localharness

Goal: when the person runs `localharness start`, it starts and manages an inference server with a local model that fits this machine. If they already run a server they want to keep, start uses that instead.

## A suggested order

1. Look at the machine: OS, GPU and its memory, RAM, free disk, and any engine or server already there.
2. Talk with the person about a model and engine: what fits this hardware and why, the download size, and one alternative.
3. Install the engine if it is missing.
4. Put the model where start finds it.
5. `uv tool install localharness`.
6. Check it with `localharness --version` and `localharness doctor`.
7. Tell the person to run `localharness start` in their own terminal.

## Finding a model that fits

- This repo's `docs/reference-architectures/` describes the machines localharness is tested on and what runs well on them.
- Hugging Face shows what is popular now; GGUF files suit llama.cpp.
- Ask the person what they want to do with it: coding, writing, images, a long context.
- localharness keeps the model fully on the GPU (only an MoE's experts may sit in RAM) and sizes the window to what fits, so a smaller quant or a shorter window is how a big model fits.

## How localharness picks up what you set up

- On a first run (no `~/.localharness/config.yaml`; `LOCALHARNESS_DIR` moves it), start sets itself up and writes that file.
- It looks, in order: a server already answering on port 8081, 8000, 11434, 1234 or 8080; then GGUF files under `~/models` and `~/.cache/huggingface`; then it offers a model of its own and asks before downloading.
- It starts and manages llama.cpp, vLLM (binary or Docker), Ollama and LM Studio, and attaches to any other OpenAI-compatible server it finds.
- It finds `llama-server` on PATH, or at the path in `server.binary`.
- start is interactive; with no terminal it prints a hint and exits, so leave running it to the person.

## Customizing

When a model or machine needs something special, set it in the `server:` block of `config.yaml` so start keeps managing the server: `model`, `context` (the window), `cache_type_k` and `cache_type_v`, `extra_args`, `binary`. `docs/runtimes/` shows the block for each engine.

More, at the same version as this file: `docs/reference-architectures/` (what fits what), `docs/runtimes/` (each engine), `README.md` (plugins and agents).
