# MoE models

A mixture-of-experts model runs only a few of the experts in each block for a token: 8 of 256
in Qwen4-35B-A3B, 10 of 512 in Swift Qwen3.8 Flash-Next. That changes what has to fit and what
sets the speed.

- **With the experts on the GPU, speed follows the active weights, not the file.** With about
  3B of its 35B parameters active per token, Qwen4-35B-A3B decodes at 203 tok/s on llama.cpp
  before any drafting. With its experts in system RAM, Swift Flash-Next on llama.cpp gave 23.8.
- **The experts are most of the file, and they may sit in RAM.** Qwen4-35B-A3B's 20.44 GiB of
  experts fit on a 32 GB card. Swift Flash-Next's 39.97 GiB do not: they are page-locked in RAM,
  which makes 64 GB of RAM the floor.
- **Token tables stay off the GPU.** Both models carry a per-layer n-gram embedding table that
  is a lookup, not compute: Qwen4-35B-A3B keeps its 11.00 GiB of token tables in host RAM, and
  Strata reads Swift Flash-Next's 27.08 GiB from the SSD.
- **The KV cache is small**, because few blocks are full attention: 10 of 40 in Qwen4-35B-A3B.
  A 262,144 window fits on the card at 18.8 to 19.9 kB of VRAM per token (`q8_0` KV with its
  draft context, measured).
- **Experts spilled by accident are the failure to watch.** A window too large for the card
  pushed the experts of 4 layers to the host and halved Qwen4-35B-A3B's decode, from 260 to
  128 tok/s, and the harness did not flag it.
- **Three engines.** llama.cpp, which the harness launches;
  [Strata](../runtimes/strata.md), a third-party engine for these models; and
  [Basalt](https://github.com/jesdga95/basalt), a third-party engine for NVIDIA Blackwell
  cards that runs its own pack of a model. On Qwen4-35B-A3B's GGUF files Strata decoded faster
  than llama.cpp, and Basalt on its own pack decoded faster than both. The harness launches
  Strata only for Swift Flash-Next, and attaches to a Basalt server started by hand.

## Measured

On the [RTX 5090 workstation](rtx-5090.md): 32 GB of VRAM, 64 GB of RAM. Decode is tokens per
second for one stream at a 64k window (32k in the last row), with the range in brackets.

| Model | Engine | Files | Windows run | Decode (tok/s) | With the harness | Measured |
|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B](qwen4-35b-a3b.md) | llama.cpp, MTP drafting | `UD-Q4_K_XL`, 36 GB | 64k to 256k | 260 (247–275) | launched by it, from a pinned record | 2026-12-11 |
| | Strata, MTP drafting | the same | 64k to 256k | 398 (348–444), once warm | attached by hand | 2026-12-11 |
| | Basalt, DFlash 2 drafting | its own NVFP4 pack, 34 GB | 64k to 256k | 569 (451–716) | attached by hand | 2026-12-15 |
| [Swift Qwen3.8 Flash-Next](swift-qwen3.8-flash-next.md) | Strata, MTP drafting | `IQ3_XXS`, 76 GB | 64k to 256k | 244 (205–289) | launched by it | 2026-12-03 |
| | llama.cpp, experts in RAM | the same | 32k | 23.8 (22.0–27.6), agent tasks | launched by it | Oct 2026 |

The llama.cpp and Strata rows of a model are one set of weights on two engines; the Basalt
row is its own quantization of the same model. Rows for different models are not ranked
against each other.

## Older, started by hand

Measured on a [DGX Spark](dgx-spark.md) with servers started by hand, before the harness
sized the launch itself. The commands are on that page.

| Model | Runtime | Files | Window | Decode (tok/s) | Measured |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | vLLM | NVFP4, ~22 GB | 128k | ~78 | Jul 2026 |
| DeepSeek V4 Flash | llama.cpp, DSpark drafter | `UD-Q2_K_XL`, ~90 GB | 64k | 37–40 | Aug 2026 |

The Qwen 3.8 MoE flagship (~2.4T parameters) fits none of the machines here at any quantization.
