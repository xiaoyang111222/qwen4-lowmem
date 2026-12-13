#!/usr/bin/env python3
"""qwen4-lowmem: run Qwen4-35B-A3B on low-memory machines.

Detects your RAM / available memory / GPU VRAM, recommends a concrete
configuration (quant, context length, draft head on/off), prints the exact
commands for Magnitude (macOS) or llama.cpp (Windows/Linux), and can apply
the Magnitude settings and benchmark any OpenAI-compatible endpoint.

Zero dependencies, Python 3.9+.

Memory model (measured on Mac mini M4 16GB, Magnitude 0.3.28, 2026-12-13;
see data/benchmarks.md for raw numbers and sources):
  - UD-IQ2_XXS with draft head on (Magnitude "auto" = DFlash2, 1.45 GB)
    needs 4.24 GB of engine-reported available memory to load; at
    4.10-4.21 GB available it failed 3 of 6 times.
  - Draft head off + 32K context loaded 3/3 and was fastest
    (median 11.2 tok/s). The draft head is a net negative on 16GB:
    +5% at equal expert residency, but it eats the memory that would
    have held resident experts and halves load reliability.
  - KV cache: ~22.4 KB/token (f16; only 10 of 40 layers hold KV).
  - Experts stream from SSD; residency is decided at load time.
    Measured slope ~0.77 tok/s per GB of resident experts, saturating
    around 11.3 tok/s on this machine.
  - macOS vm_stat "available" overestimates the engine's own available
    figure by roughly 3 GB on the test machine; we correct for that.
"""

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

MODEL_ID = "local:qwen4-35b-a3b-iq2_xxs:94f43be7289f"  # Magnitude catalog id
GB = 1e9

# --- measured constants (see data/benchmarks.md) ---
FLOOR_64K_DRAFT = 4.24 * GB    # engine-available floor, 64K ctx + DFlash2 (measured)
DRAFTER_BYTES = 1.45 * GB      # DFlash2 draft head footprint (measured)
KV_BYTES_PER_TOKEN = 22.4 * 1024


def floor_bytes(context_tokens: int, drafter: bool) -> float:
    """Available-memory floor for a Magnitude config (engine units).

    Draft-on is measured: required was 4.24-4.25 GB at both 64K and 32K
    context, so context length barely moves the floor when the draft
    head is on. Draft-off never failed in our tests, so its floor is an
    estimate (draft-on floor minus the 1.45 GB draft head, minus the KV
    saved by shorter context).
    """
    if drafter:
        return FLOOR_64K_DRAFT
    return (FLOOR_64K_DRAFT - DRAFTER_BYTES
            - (65536 - context_tokens) * KV_BYTES_PER_TOKEN)


# ---------------------------------------------------------------- detection

def total_ram() -> float:
    system = platform.system()
    if system == "Darwin":
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return float(out.strip())
    if system == "Linux":
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) * 1024
    if system == "Windows":
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemStatus()
        status.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return float(status.ullTotalPhys)
    return 0.0


def available_ram() -> float:
    """Memory an engine can actually claim right now.

    macOS: free+inactive+speculative+purgeable pages minus a ~3 GB
    correction (the raw sum overestimated Magnitude's own available
    figure by 2.7-3.5 GB in our 2026-12-13 tests).
    """
    system = platform.system()
    if system == "Darwin":
        out = subprocess.check_output(["vm_stat"], text=True)
        page_size = 16384
        pages = 0
        for line in out.splitlines():
            m = re.search(r"page size of (\d+)", line)
            if m:
                page_size = int(m.group(1))
            if re.match(r"Pages (free|inactive|speculative|purgeable):", line):
                pages += int(line.rsplit(" ", 1)[-1].rstrip("."))
        # vm_stat free+inactive+speculative+purgeable overestimated the
        # engine's own available figure by ~2.7-3.5 GB in our tests.
        return max(0.0, pages * page_size - 3.0 * GB)
    if system == "Linux":
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024
    if system == "Windows":
        import ctypes

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemStatus()
        status.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return float(status.ullAvailPhys)
    return 0.0


def gpu_vram() -> float:
    """NVIDIA VRAM in bytes, 0 if none detected."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0.0
    try:
        out = subprocess.check_output(
            [exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        return float(out.strip().splitlines()[0]) * 1024 * 1024
    except Exception:
        return 0.0


def fmt(n: float) -> str:
    return f"{n / GB:.1f} GB"


# ------------------------------------------------------------ recommendation

def recommend(total: float, avail: float, vram: float) -> dict:
    system = platform.system()
    rec = {"system": system, "total_ram": total, "available_ram": avail,
           "vram": vram}

    if vram >= 5.5 * GB and system != "Darwin":
        # Windows/Linux laptop with a discrete GPU: community-measured
        # 36-44 tok/s on 8GB VRAM + 16GB RAM (see data/benchmarks.md).
        rec.update(
            tier="gpu-laptop",
            verdict="Best case: dense layers on GPU, experts on CPU.",
            expected="36-44 tok/s on 8GB VRAM + 16GB RAM (community-measured); "
                     "6GB VRAM unmeasured, estimate 25-35 tok/s.",
            engine="llama.cpp (recent master, Qwen4 support from PR #33626)",
            quant="UD-IQ2_XXS + IQ4_NL n-gram table (unsloth/Qwen4-35B-A3B-GGUF)",
            context=32768, drafter=None,
            commands=[
                "llama-server -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \\",
                "  -ngl 99 -fa on -c 32768 -ctk q8_0 -ctv q8_0 -np 1 \\",
                '  -ot "blk.(1[3-9]|2[0-9]|3[0-9]|40).ffn_.*_exps.=CPU,per_layer_token_embd=CPU" \\',
                "  --lazy-mode on --load-mode mmap -t 12",
            ],
            notes=[
                "Adjust the -ot layer range to your VRAM: more layers of "
                "experts on CPU = less VRAM, slightly slower.",
                "--lazy-mode on is critical on 16GB RAM: if the 21.8GB GGUF "
                "gets fully mmap-resident the machine swaps and speed "
                "collapses (observed 44 -> 15.6 tok/s).",
                "-np 1: the default 4 slots allocate 4x DeltaNet state.",
                "Optional GPU expert cache: --moe-cache-mib N "
                "--moe-cache-cpu-share 0.9 (CUDA backend).",
            ],
        )
        return rec

    if system == "Darwin" and total >= 14 * GB:
        # Pick the largest context + drafter combo whose floor fits the
        # currently available memory, preferring loadability over context.
        options = [(65536, True), (65536, False), (32768, True),
                   (32768, False), (16384, False)]
        chosen = None
        for ctx, draft in options:
            if floor_bytes(ctx, draft) <= avail:
                chosen = (ctx, draft)
                break
        if chosen is None:
            chosen = (16384, False)
            verdict = ("Even the smallest config floor "
                       f"({fmt(floor_bytes(*chosen))}) exceeds currently "
                       f"available memory ({fmt(avail)}). Close heavy apps "
                       "(Chrome is usually the big one) or load the model "
                       "before opening them.")
        else:
            verdict = ("Loadable right now with the config below. Experts "
                       "stream from SSD; freeing more memory before loading "
                       "keeps more experts resident and decodes faster "
                       "(measured 9.5 tok/s at minimum residency, "
                       "saturating ~11.3 tok/s; the engine's own "
                       "18 tok/s estimate was not reached).")
        ctx, draft = chosen
        rec.update(
            tier="mac-16gb" if total < 24 * GB else "mac-32gb-plus",
            verdict=verdict,
            expected="9.5-11.4 tok/s on M4 16GB with Chrome open, "
                     "depending on expert residency at load time "
                     "(measured, see data/benchmarks.md).",
            engine="Magnitude (magnitude.dev)",
            quant="UD-IQ2_XXS (Magnitude catalog: Qwen4-35B-A3B)",
            context=ctx, drafter=draft,
            floor=floor_bytes(ctx, draft),
            commands=[
                f"magnitude models context {MODEL_ID} {ctx // 1024}k",
                f"magnitude models drafter {MODEL_ID} "
                f"{'auto' if draft else 'none'}",
                f"magnitude models load {MODEL_ID}",
            ],
            notes=[
                "Magnitude's drafter 'auto' downloads DFlash2 (790MB, "
                "1.45GB resident). Measured net effect on 16GB: negative. "
                "+5% at equal expert residency, but 3 of 6 loads failed "
                "and residency stayed pinned at the floor. Keep it off "
                "unless you have memory to spare.",
                "Load before opening heavy apps: residency is decided at "
                "load time and does not grow afterwards.",
                "Magnitude unloads after ~1h idle; a 1-token keepalive "
                "request every ~25 min avoids a reload that might fail "
                "under memory pressure.",
                "reasoning_effort=low/none cuts output tokens a lot on "
                "this model; min_p=0.01 + presence_penalty=1.5 avoids "
                "repetition loops at IQ2 quant levels.",
            ],
        )
        return rec

    if total >= 14 * GB:
        rec.update(
            tier="cpu-only",
            verdict="No discrete GPU: llama.cpp with experts on CPU/SSD.",
            expected="Estimate 8-14 tok/s on 16GB RAM with IQ2 quant "
                     "(single community data point at Q4_K_M on 61GB RAM: "
                     "14.6 tok/s). Unmeasured at 16GB.",
            engine="llama.cpp (recent master)",
            quant="UD-IQ2_XXS + IQ4_NL n-gram table",
            context=16384, drafter=False,
            commands=[
                "llama-server -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \\",
                "  -fa on -c 16384 -ctk q8_0 -ctv q8_0 -np 1 \\",
                "  --lazy-mode on --load-mode mmap",
            ],
            notes=["Keep 4-5 GB free for the OS; swapping kills MoE "
                   "streaming speed."],
        )
        return rec

    # 8GB class
    rec.update(
        tier="8gb",
        verdict=("Off-the-shelf engines will not load this model on 8GB: "
                 "Magnitude's floor exceeds usable memory and Strata "
                 "refuses Macs under 16GB. It is possible in principle - "
                 "an iPhone 16 Pro Max (8GB) runs Qwen4-35B-A3B at "
                 "~6 tok/s with a custom engine (TensorFold, author-"
                 "measured) using SSD expert streaming + 1.5GB expert "
                 "cache + 8-bit dense core + 4-8K context."),
        expected="~4-7 tok/s (estimate) with a custom/ported engine; "
                 "not available as an installable app today.",
        engine="custom (TensorFold / ramgod ports - see README)",
        quant="2-bit experts, 8-bit dense core",
        context=8192, drafter=False,
        commands=[],
        notes=[
            "Practical alternative on 8GB: a dense 4B-8B model is "
            "usually more usable than a 35B MoE at 5 tok/s.",
            "Or use this machine as a thin client: run the model on a "
            "16GB+ machine and connect over LAN/Tailscale.",
        ],
    )
    return rec


def print_recommendation(rec: dict) -> None:
    print(f"System:        {rec['system']} ({platform.machine()})")
    print(f"Total RAM:     {fmt(rec['total_ram'])}")
    print(f"Available RAM: {fmt(rec['available_ram'])}")
    if rec["vram"]:
        print(f"GPU VRAM:      {fmt(rec['vram'])}")
    print(f"Tier:          {rec['tier']}")
    print()
    print(rec["verdict"])
    print()
    print(f"Engine:   {rec['engine']}")
    print(f"Quant:    {rec['quant']}")
    print(f"Context:  {rec['context'] // 1024}K")
    if rec["drafter"] is not None:
        print(f"Draft head: {'on' if rec['drafter'] else 'off'}")
    if "floor" in rec:
        print(f"Load floor: {fmt(rec['floor'])} of available memory")
    print(f"Expected: {rec['expected']}")
    if rec["commands"]:
        print()
        print("Commands:")
        for line in rec["commands"]:
            print(f"  {line}")
    if rec["notes"]:
        print()
        print("Notes:")
        for note in rec["notes"]:
            print(f"  - {note}")


# -------------------------------------------------------------------- apply

def magnitude_cli() -> str:
    candidates = [
        os.path.expanduser("~/.magnitude/bin/magnitude"),
        shutil.which("magnitude") or "",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return ""


def apply_magnitude(rec: dict) -> int:
    cli = magnitude_cli()
    if not cli:
        print("Magnitude CLI not found (~/.magnitude/bin/magnitude). "
              "Install from https://magnitude.dev first.", file=sys.stderr)
        return 1
    ctx = f"{rec['context'] // 1024}k"
    draft = "auto" if rec["drafter"] else "none"
    for args in (["models", "context", MODEL_ID, ctx],
                 ["models", "drafter", MODEL_ID, draft],
                 ["models", "load", MODEL_ID]):
        print("+", cli, *args)
        result = subprocess.run([cli, *args])
        if result.returncode != 0:
            print(f"Command failed ({result.returncode}). If the model is "
                  "not downloaded yet, get it from the Magnitude catalog "
                  "first (Qwen4-35B-A3B, IQ2_XXS).", file=sys.stderr)
            return result.returncode
    print("Load requested. Check status with: magnitude models list")
    return 0


# -------------------------------------------------------------------- bench

BENCH_PROMPT = "Write an introduction to mixture-of-experts models, about 300 words."


def bench(endpoint: str, model: str, runs: int, max_tokens: int) -> int:
    url = endpoint.rstrip("/") + "/chat/completions"
    speeds, ttfts = [], []
    for i in range(runs):
        body = json.dumps({
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": [{"role": "user", "content": BENCH_PROMPT}],
        }).encode()
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"})
        start = time.time()
        first = None
        tokens = 0
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    if first is None:
                        first = time.time()
                    tokens += 1
        end = time.time()
        if first is None or tokens < 2:
            print(f"run {i + 1}: no streamed tokens received", file=sys.stderr)
            return 1
        gen_time = end - first
        tps = (tokens - 1) / gen_time if gen_time > 0 else 0
        speeds.append(tps)
        ttfts.append(first - start)
        print(f"run {i + 1}: {tokens} tokens, {tps:.1f} tok/s, "
              f"first token {first - start:.1f}s")
    print(f"median: {statistics.median(speeds):.1f} tok/s, "
          f"first token {statistics.median(ttfts):.1f}s "
          f"({runs} runs, max_tokens={max_tokens})")
    print("Note: token count is streamed chunks, which is 1 chunk per "
          "token for Magnitude/llama.cpp in practice.")
    return 0


# ---------------------------------------------------------------------- cli

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Qwen4-35B-A3B on low-memory machines: detect, "
                    "recommend, apply, benchmark.")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("check", help="detect hardware and recommend a config")

    p_apply = sub.add_parser(
        "apply", help="apply the recommended Magnitude config and load "
                      "(macOS)")
    p_apply.add_argument("--yes", action="store_true",
                         help="actually run the commands (default: print)")

    p_bench = sub.add_parser(
        "bench", help="benchmark an OpenAI-compatible endpoint")
    p_bench.add_argument("--endpoint",
                         default="http://127.0.0.1:10100/inference/v1",
                         help="base URL (default: Magnitude local API)")
    p_bench.add_argument("--model", default=MODEL_ID)
    p_bench.add_argument("--runs", type=int, default=3)
    p_bench.add_argument("--max-tokens", type=int, default=300)

    args = parser.parse_args()
    cmd = args.cmd or "check"

    if cmd == "bench":
        return bench(args.endpoint, args.model, args.runs, args.max_tokens)

    rec = recommend(total_ram(), available_ram(), gpu_vram())
    print_recommendation(rec)

    if cmd == "apply":
        if rec["tier"] not in ("mac-16gb", "mac-32gb-plus"):
            print("\napply only supports the macOS + Magnitude path; "
                  "use the commands above for your tier.", file=sys.stderr)
            return 1
        if not args.yes:
            print("\nDry run. Re-run with --yes to apply and load.")
            return 0
        print()
        return apply_magnitude(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
