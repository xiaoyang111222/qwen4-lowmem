# qwen4-lowmem

**Run Qwen4-35B-A3B on machines that "shouldn't" be able to run it** — a 16GB Mac with Chrome open, a Windows laptop with 8GB VRAM, and an honest map of what 8GB can and cannot do.

[中文说明](README.zh-CN.md)

Qwen4-35B-A3B is a mixture-of-experts model: 35B total parameters, ~3B active per token, 256 experts per layer with 8 routed per token, plus a 20.5B-parameter n-gram table that is only ever read 16 rows at a time. That structure is unusually friendly to low-memory machines — *if* you configure the engine right. Most people fail at the first step: the engine refuses to load because its available-memory floor is higher than what a busy 16GB machine has free.

This repo contains:

- **`qwen4_lowmem.py`** — a zero-dependency Python tool that detects your RAM, currently-available memory, and GPU VRAM; recommends a concrete config (quant, context, draft head on/off); prints exact commands for [Magnitude](https://magnitude.dev) (macOS) or llama.cpp (Windows/Linux); can apply the Magnitude config and load the model; and benchmarks any OpenAI-compatible endpoint.
- **`data/benchmarks.md`** — measured numbers with sources, clearly separated into *measured by us*, *community-measured*, and *estimates*. No invented benchmarks.

## Quick start

```bash
python3 qwen4_lowmem.py check     # detect hardware, get a recommended config
python3 qwen4_lowmem.py apply     # macOS + Magnitude: preview commands
python3 qwen4_lowmem.py apply --yes
python3 qwen4_lowmem.py bench     # benchmark the local endpoint (3 runs)
```

## The three findings that matter

### 1. On a 16GB Mac, load failure is two switches, not the model size

Measured on a Mac mini M4 16GB with Magnitude 0.3.28 (UD-IQ2_XXS quant, 23.4GB on disk), four configs x three independent loads each, Chrome untouched:

| Config | Load success | Decode (median per load) |
|---|---|---|
| 64K + draft head | 1/3 | 10.27 tok/s |
| 64K, draft off | 3/3 | 11.20 / 9.94 / 9.82 tok/s |
| **32K, draft off** | **3/3** | **11.35 / 11.20 / 9.53 tok/s** |
| 32K + draft head | 2/3 | 10.41 / 10.00 tok/s |

- Magnitude's drafter `auto` is **DFlash2** (790MB download, 1.45GB resident). With it on, the load floor is **4.24 GB** of engine-reported available memory at both 64K and 32K — and on a busy 16GB machine that fails about half the time.
- The draft head is a **net negative** here: +5% at equal expert residency, but its 1.45GB pins residency at the floor. The same memory spent on resident experts is faster (11.35 vs 10.41 tok/s best).
- Experts stream from SSD; residency is decided by available memory *at load time* and never grows afterwards. Measured slope ~0.77 tok/s per GB of resident experts, saturating ~11.3 tok/s. Load when the machine is quiet — the same config varied by 1.8 tok/s between loads.
- One quirk: with draft off and a large expert bank, multi-thousand-token prompts were sometimes rejected (`context_exceeds_memory`). If you feed long inputs, 64K + draft off is the safer daily config.

Full raw data: `data/benchmarks.md`.

### 2. A Windows laptop with 8GB VRAM is the fastest low-end option

Community-measured 36–44 tok/s on 8GB VRAM + 16GB RAM with llama.cpp, using MoE-aware placement (dense layers on GPU, experts on CPU) instead of naive `-ngl`. The `check` command prints the full command line. Critical detail: `--lazy-mode on` — if the 21.8GB GGUF becomes fully mmap-resident on a 16GB machine, swapping collapses speed (observed 44 → 15.6 tok/s).

### 3. 8GB machines: possible in principle, no installable engine yet

Magnitude's floor exceeds what an 8GB Mac can offer, and Strata explicitly refuses Macs under 16GB. But an iPhone 16 Pro Max (8GB) runs this model at ~6 tok/s with a custom engine ([TensorFold](https://github.com/ThinkOffApp/tensorfold-iphone), author-measured): SSD expert streaming, ~1.5GB expert cache, 8-bit dense core, short context. Porting that approach to 8GB Macs is the obvious v2 of this project. Until then, on 8GB hardware a dense 4B–8B model is usually more usable, or use the 8GB machine as a thin client to a 16GB+ machine on your LAN.

## What does not help (checked, with reasons)

- **Expert pruning/merging** — a streaming engine rarely reads cold experts anyway, so deleting them barely changes decode speed. It only helps when the whole model must be resident.
- **AirLLM-style layer streaming** — an order of magnitude slower than expert caching for this model.
- **KV-cache quantization** — only 10 of 40 layers hold KV; at 32K it is 0.74GB. Dropping context saves the same memory with zero risk.
- **Smaller quants (IQ1)** — quality drops measurably (KLD 0.30 vs 0.19 for IQ2_XXS) to save floor you can save with switches instead.

Full analysis with sources: `data/benchmarks.md`.

## Requirements

- Python 3.9+, no dependencies.
- macOS path: [Magnitude](https://magnitude.dev) with the Qwen4-35B-A3B IQ2_XXS model downloaded from its catalog (~23GB disk).
- Windows/Linux path: recent llama.cpp master (Qwen4 support landed in PR #33626) and the [unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-IQ2_XXS + IQ4_NL n-gram table.

## License

MIT. Model weights are subject to the Qwen license; this repo contains no weights.
