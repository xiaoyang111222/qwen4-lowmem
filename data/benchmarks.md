# Benchmarks and evidence

Every number here is labeled: **measured** (by us, on the machine stated),
**community** (someone else's self-reported result, linked), or
**estimate** (derived, not measured). If it is not labeled measured, do
not quote it as measured.

## Model facts (Qwen4-35B-A3B)

- 40 layers = 10 x (3 Gated DeltaNet + 1 sparse attention). Only 10 layers
  hold KV cache.
- 256 routed experts/layer, 8 active per token + 1 shared expert.
  Each expert ~3.15M parameters.
- n-gram table: 20.5B parameters, read 16 rows per token (~1.15 KB/token
  at IQ4_NL) — negligible bandwidth, belongs on SSD.
- KV cache ~20,480 B/token (f16) + index keys ~640 B/token.
- Sources: Qwen model card / config.json; Unsloth Qwen4 docs (2026-12-08).

## Measured by us: Mac mini M4, 16GB, Magnitude 0.3.28

Machine: Mac mini M4, 16GB unified memory, macOS 15.8.3, internal SSD
(~3.15 GB/s measured by the engine's own probe). Model: unsloth
UD-IQ2_XXS, two shards, 23.4GB on disk. Chrome open with ~35 helper
processes (~4.5GB resident) during all tests unless stated.

### Load floor (available memory required, or the engine refuses)

Magnitude's drafter setting `auto` resolves to **DFlash2** (790MB
download, 1.45GB resident), not the built-in MTP head. All draft-on
numbers below are DFlash2.

| Config | Floor | Source |
|---|---|---|
| 64K + draft (DFlash2) | **4.24 GB** | measured: failed loads, required 4.24 GB vs available 4.10-4.21 GB |
| 32K + draft (DFlash2) | **4.25 GB** | measured: same required at 32K - context barely moves the floor with draft on |
| 64K/32K, draft off | unknown, < available in all tests | never failed in 6 loads; estimate ~2.8 GB / ~2.0 GB |
| DFlash2 footprint | **1.45 GB** | measured: `models show --json` memoryBytes |
| KV per token | **~22.4 KB** | measured: context bytes 1,469,690,880 / 65,536 |

An earlier failure (2026-12-11) showed required 5.44 GB at 64K with the
then-default drafter state and only 3.50 GB available; the model would
not load at all that day. Treat 5.44 as a historical data point, not the
current floor.

macOS `vm_stat` free+inactive+speculative+purgeable **overestimated**
the engine's own available figure by 2.7-3.5 GB in these tests
(estimated 6.9-7.7 GB while the engine reported 4.1-4.2 GB).
Magnitude unloads the model after ~1h idle.

### Decode speed

- Earlier session (64K, draft on, loaded when memory was freer):
  **10.3-11.6 tok/s, mean 10.9**, 3 generations. Measured.
- Engine's own estimate curve claims ~18 tok/s at 50% expert residency.
  **Not reached**: best measured median was 11.35 tok/s.
- ISTA-DASLab GSQ+RCO IQ2_S quant (13.39GB model + 21.76GB Q8 n-gram
  table): **failed to load 4 times** (2026-12-11), floor 9.49-9.62 GB
  vs 4.5-4.8 GB available. Measured. A smaller model file does not
  mean a lower floor.

### A/B: context x draft head (2026-12-13, measured)

Four configs, 3 independent loads each (stop -> load -> 3 fixed-prompt
generations, temperature 0, max_tokens 300, reasoning_effort none),
Chrome untouched throughout. Speed varies a lot between loads of the
same config because expert residency ("bank slots", 37.7MB each) is
decided by available memory at load time.

| Config | Load success | Median tok/s per load | Bank slots | Long prompt (2,540 tok) |
|---|---|---|---|---|
| A: 64K + draft | 1/3 | 10.27 | 16 (floor) | prefill 119 tok/s |
| B: 64K, no draft | 3/3 | 11.20, 9.94, 9.82 | 75, 15, 15 | 429 and 117 tok/s; 1 rejected |
| **C: 32K, no draft** | **3/3** | **11.35, 11.20, 9.53** | 56, 42, 15 | 115 tok/s; 2 rejected |
| D: 32K + draft | 2/3 | 10.41, 10.00 | 16, 16 | prefill 118-120 tok/s |

Findings:

1. **Winner: 32K + draft off.** 3/3 loads, highest median-of-medians
   (11.20 tok/s). Cost: 32K context, and long prompts were rejected
   (`context_exceeds_memory`) in 2 of 3 loads when the expert bank had
   been sized large. For stable multi-thousand-token inputs use 64K +
   no draft and accept the same rejection risk when residency is high.
2. **Draft head is a net negative on 16GB.** At equal residency it is
   ~+5% (10.23 vs 9.76 tok/s mean at floor slots), but its 1.45GB
   pinned residency at the 16-slot floor and 3 of 6 draft-on loads
   failed outright. The same memory as resident experts reached
   11.2-11.35 tok/s, above draft-on's best (10.41).
3. **Residency slope ~0.77 tok/s per GB, saturating.** Regression over
   the 6 draft-off loads: tok/s = 9.46 + 0.0289 x slots (R2=0.80).
   15->42 slots (+1.0GB) gained ~1.4 tok/s; 42->75 (+1.2GB) gained
   ~nothing. Prefill is more sensitive: 429 tok/s at 75 slots vs
   ~115-120 at floor (single high point, treat as indicative).
4. Same config, different load: up to 1.8 tok/s spread. Load when the
   machine is quiet; residency does not grow afterwards.

Not measured: built-in MTP head alone (not selectable under `auto`),
draft-off floor (never failed), answer quality differences, Chrome
memory-saver effect.

## Community-measured: Windows laptops (llama.cpp)

All self-reported by community members, 2026-12-04 to 2026-12-10, not
reproduced by us. Quant UD-IQ2_XXS unless stated.

| Machine | Decode | Source |
|---|---|---|
| RTX 5060 laptop 8GB + ~14GiB usable RAM, 32K ctx | 43.84 tok/s (naive `-ngl 10`: 13.01) | llama.cpp discussion #33665 |
| RTX 4070 laptop 8GB + 16GB DDR5, UD-IQ2_S | 36-42 tok/s warm, ~21.5 cold | r/Qwen_AI |
| RTX 4060 laptop 8GB + 16GB, UD-Q4_K_XL 34GB | 18 tok/s | X @analogalok |
| RTX 3070 8GB + 24GB | 44 tok/s; 52.9 with cache+MTP; **15.6 when RAM-starved** | digialps |
| i7-13620H CPU-only, 61GB RAM, Q4_K_M | 14.64 tok/s | community gist |

6GB VRAM: no measured data found. Estimate 25-35 tok/s by discounting
the 8GB numbers. Strata claims its packages start on 6GiB GPUs.

Key llama.cpp settings behind those numbers: dense layers on GPU,
experts per-layer on CPU (`-ot ...ffn_.*_exps.=CPU`), n-gram table on
CPU/SSD, `--lazy-mode on`, `-np 1`, q8_0 KV, large prefill batches.
MoE-aware placement alone was worth ~2.9x vs naive `-ngl` in the
5060-laptop report.

## Community-measured: 8GB devices and phones

| Route | Device | Result | Nature |
|---|---|---|---|
| TensorFold (custom Metal engine) | iPhone 16 Pro Max, 8GB | 6.0-6.1 tok/s short answers, 4.2-5.8 long chat, peak ~4.3GiB, 1.5GB expert cache | author-measured, one device |
| ramgod (llama.cpp wrapper) | M1 8GB MacBook | Qwen3-30B-A3B (not Qwen4) Q4_K_M 3.54 tok/s vs 1.12 stock | author-measured |
| oMLX community uploads | M1 16GB / M4 16GB | Qwen4 3.9 / 9.7 tok/s | community uploads |
| MobiInfer (Hexagon NPU) | Snapdragon 8 Elite class | Qwen4 support announced 2026-12-04, no Qwen4 speed published; similar 35B-A3B model 13.7-31.1 tok/s | author-measured |

Magnitude cannot load this model on 8GB (floor above usable memory);
Strata's Mac docs state Macs under 16GB are told the model does not fit.

## Checked and rejected

- **Expert pruning/merging** (REAP, HEAPr, REAM...): generation quality
  holds at ~25% pruning in papers, but a streaming engine rarely reads
  cold experts, so decode speed barely moves. Helps resident-only setups.
  No official pruned Qwen4 exists; calibration needs a big GPU.
- **AirLLM layer streaming**: BF16 experts alone are ~2.0GB read per
  token; at 3GB/s that is under 1 tok/s. Estimate.
- **KV quantization**: 32K f16 KV is 0.74GB here. q8_0 saves 0.37GB;
  dropping context saves the same with no quality risk. q4_0 KV has
  shown retrieval failures on dense models; avoid.
- **IQ1 quants**: UD-IQ1_S KLD 0.3008 vs UD-IQ2_XXS 0.1935 (Unsloth).
  Quality cost to save floor that switches save for free.
- **External draft model / distillation**: no official small Qwen4;
  built-in MTP already covers speculative decoding.

## Open questions

- Built-in MTP head alone (Magnitude `auto` picks DFlash2 instead).
- Draft-off load floor (never failed in our tests).
- Long-prompt rejection mechanism with large expert bank + no draft.
- 6GB VRAM and 16GB-RAM CPU-only measured numbers.
- 8GB Mac port of the TensorFold approach.
