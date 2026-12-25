# The managed runtime: how localharness serves a local model

A local model server must be launched with a window that fits the machine and kept up through a long task. By hand, a launch that is too large dies on load. `localharness start` senses the machine and the model file, sizes and launches the server, restarts it once if it dies, and reaches every runtime through one client.

On the site: [the runtime](https://localharness.dev/architecture/#runtime). Part of the [localharness architecture](README.md).

## The problem

Window, KV cache type, drafting, and parsers differ per model and machine. A wrong guess costs a failed load.

## How it works

| Runtime | Started and watched, or attached | Page |
|---|---|---|
| vLLM | started (docker or binary) | [reference architectures](../reference-architectures/README.md) |
| llama.cpp | started (`llama-server`) | [llamacpp](../runtimes/llamacpp.md) |
| Ollama | started (`ollama serve`) | [ollama](../runtimes/ollama.md) |
| LM Studio | started (`lms`) | [lmstudio](../runtimes/lmstudio.md) |
| Strata | started, from a confirmed install | [strata](../runtimes/strata.md) |
| Basalt | attached; no code in `src/` | [reference page](../reference-architectures/qwen4-35b-a3b.md#on-basalt) |

Any other OpenAI-compatible server is attached to. `start` runs:

1. **Trust** (`decide_project_trust`, `decide_machine_trust`): decides what the project's and machine's files may start, before any launch.
2. **Record** (`resolve_serving`): walks `--preset`, stored selections, then `server:`.
3. **Floor** (`launch_floor`): counts the system prompt and tool schemas to find the smallest window the agentic loop needs.
4. **Probe** (`_probe_llm`, `detect_capabilities`): finds which address answers and how the model calls tools: a native tool call means native, a `<tool_call>` block or an HTTP 400 on `tools` means tagged, and an inconclusive probe gets one deciding request.
5. **Decide** (`decide`): attach when the record answers; when another record answers, swap if the choice was explicit, else attach to that one; launch when nothing answers. Before a launch, `procfs` checks a pidfile's claim against `/proc`, so a stranger's process is never signaled.
6. **Lock** (`launch_lock`): one cross-process lock, so two sessions cannot launch at once.
7. **Sense** (`sense_launch`): reads the GGUF header (`gguf_header.py`, bounded), free memory from `nvidia-smi` (on unified memory, `MemAvailable` less a reserve), file sizes, a vLLM checkpoint's `config.json`, and the ledger's last retry. A reading that cannot be taken stays empty and is never guessed: the launch sends no `-c`, or refuses when a placement depends on it.
8. **Plan** (`plan_launch`, `tuning.derive`): derives the KV cache type, MTP drafting when the header declares it, and vLLM parsers from the checkpoint's `model_type`, then the window. A user's own setting (a record field, `extra_args`, `env` or `config_ini`) beats a derived one, but a window below the floor is refused.
9. **Launch** (`activate`): starts the server and polls until it serves.
10. **Retry** (`LaunchPlan.retry`): after a death, one relaunch drops the derived draft type and halves the fit window (llama.cpp) or drops derived parsers (vLLM). A timeout is not retried.
11. **Remember** (`confirm_launch`): a served retry is written to the ledger, so the next launch starts in that shape.
12. **Report**: `probe_window` reads the window back, `start` probes again, and a window line prints, with `(asked N)` when less was served.

**The GPU rule.** The fit (`place_llamacpp`, `place_vllm`) targets the GPU. A dense model that does not fit is refused with a remedy, never spilled to the CPU. An MoE model may place experts in RAM when the GPU alone misses the floor, and is refused if RAM cannot hold them or cannot be read. Tensors placed by hand (`-ngl`, `-ot`) are not priced.

**Recovery** (`ServerRecovery`): when the server drops, the loop waits up to `provider.reconnect_wait_seconds`, and relaunches once per outage a server that localharness launched and that exited. A hand-run server is only polled.

**Model management** (`/model`, `localharness model`): both list the models with the speed each one ran at, and switch between them, one inside a session and one from a shell. The start command of each server is built from its launch record and the plan. `localharness model --autostart on` writes a systemd user unit, `localharness-llm.service`, that serves the last choice at login.

**Swapping** (`/model`, `lifecycle.swap`): a cold target is planned first, counting the memory the outgoing server frees, and refused while the incumbent keeps serving. Otherwise the incumbent stops and the target launches; a failed launch or a window under the floor rolls back. Every swap probes again.

**One client** (`LLMClient`): every runtime speaks the OpenAI wire. Local requests pass an inference gateway, one request at a time per process by default and a lock file per endpoint, so concurrent prefills do not compete for GPU memory.

## What a user sees

- `Managed llama.cpp is not running`, then the derived shape, such as `kv q8_0 · mtp (1 layer)`.
- `window: ...` after a launch; `Serving <name>` on an attach.
- `<name> cannot run here: ...`, with a remedy.
- `another LocalHarness is launching the model server`, while it waits on the lock.
- In the config folder: `speed_stats.json` (the ledger), `vllm/server.pid`, `vllm/serve.log`.

## Settings

| Key | Default | What it changes |
|---|---|---|
| `server.runtime` | `vllm` | which server `start` launches |
| `server.context` | unset | a fixed window |
| `autosense.kv_cache_type` | `q8_0` | KV type if a record sets none |
| `autosense.compute_margin_ratio` | `0.10` | share of weights held back |
| `provider.reconnect_wait_seconds` | `1800.0` | wait for a dropped server |

## In the code

- [`provider/lifecycle.py`](../../src/localharness/provider/lifecycle.py): strategies, `sense_launch`, `plan_launch`, `swap`, `ServerRecovery`.
- [`provider/autosense.py`](../../src/localharness/provider/autosense.py), [`provider/tuning.py`](../../src/localharness/provider/tuning.py): the fit, `derive`.
- [`provider/client.py`](../../src/localharness/provider/client.py): `LLMClient`, probe, gateway.
- [`cli/start_cmd.py`](../../src/localharness/cli/start_cmd.py), [`cli/start_serving.py`](../../src/localharness/cli/start_serving.py): the start flow.

## Questions

**Does localharness run on the CPU if my model does not fit the GPU?** No. A dense model that does not fit is refused. Only an MoE's experts may sit in RAM.

**Does localharness start Basalt?** No. It attaches to Basalt, which a user starts.

**What if the server crashes mid-session?** The loop waits, and relaunches once a server localharness started.

**Can I set the window myself?** Yes, with `server.context`. A value below the agentic loop's floor is refused.

## Related

- Previous: [plugins](plugins.md)
- Next: [the metaharness](../metaharness.md)
- Deeper: [reference architectures](../reference-architectures/README.md), [runtimes](../runtimes/llamacpp.md)
