"""Measure what runs best on this machine: which GGUF quantization and how many parallel slots.

Quality: each quantization that fits answers the same 100 checkable questions (skills.py). Speed: generated
tokens per second while doing it. The pick is the fastest quantization whose accuracy is within one standard
error of the best: differences smaller than that are noise on 100 questions, so speed decides.
Then the parallel-slot count is swept on the pick: the fewest slots within 5% of peak throughput.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from . import skills
from .common import TunerError, event, log
from .serve import ModelServer, convert_to_gguf, quantize

# Approximate size relative to f16, to skip quantizations that cannot fit without building them.
QUANTS = [("Q4_K_M", 0.31), ("Q5_K_M", 0.36), ("Q6_K", 0.42), ("Q8_0", 0.54), ("F16", 1.0)]
PROBE_SEED = 9001
SLOT_STEPS = [2, 4, 8, 16]


def suite_items() -> list[dict]:
    return skills.make_set(PROBE_SEED, None, per_skill=10, spread=True)


def profile(hf_dir: Path, out_dir: Path, vram_gb: float, log_path: Path, run_items) -> dict:
    """Returns {"quant", "gguf", "parallel", "table", "slots"}. Keeps only the chosen GGUF in out_dir.
    run_items(server, items, label) -> list[bool] answers and checks a set of items."""
    out_dir.mkdir(parents=True, exist_ok=True)
    f16 = out_dir / "model-F16.gguf"
    if not f16.exists():
        event("evolve_stage", name="hardware", detail="converting to GGUF")
        convert_to_gguf(hf_dir, f16, log_path, compat=True)
    f16_gb = f16.stat().st_size / 1024**3
    headroom = 2.0  # KV cache and CUDA buffers for the parallel slots
    fits = [(q, r) for q, r in QUANTS if f16_gb * r <= vram_gb - headroom]
    if not fits:
        raise TunerError(f"even Q4_K_M (~{f16_gb * 0.31:.1f} GB) leaves too little room in {vram_gb} GB VRAM")

    items = suite_items()
    table = []
    for q, _ in fits:
        path = f16 if q == "F16" else out_dir / f"model-{q}.gguf"
        if not path.exists():
            event("evolve_stage", name="hardware", detail=f"building {q}")
            quantize(f16, path, q, log_path)
        size = path.stat().st_size / 1024**3
        if size > vram_gb - headroom:
            log.info("  %s is %.1f GB: too big to serve with headroom; skipped", q, size)
            path.unlink() if path != f16 else None
            continue
        event("evolve_stage", name="hardware", detail=f"testing {q}")
        with ModelServer(str(path), vram_gb, log_path, ctx_per_slot=2048, label=q, parallel=4) as srv:
            t0 = time.time()
            ok = run_items(srv, items, f"hardware {q}")
            secs = time.time() - t0
            tps = srv.completion_tokens / secs if secs > 0 else 0.0
        acc = sum(ok) / len(ok)
        row = {"quant": q, "size_gb": round(size, 2), "accuracy": round(acc, 3), "tokens_per_s": round(tps, 1)}
        table.append(row)
        log.info("  %-7s %5.1f GB  accuracy %5.1f%%  %6.1f tok/s", q, size, acc * 100, tps)
        event("hardware_row", **row)

    if not table:
        raise TunerError("no quantization could be served")
    best = max(r["accuracy"] for r in table)
    se = math.sqrt(max(best * (1 - best), 0.01) / len(items))
    eligible = [r for r in table if r["accuracy"] >= best - se]
    pick = max(eligible, key=lambda r: r["tokens_per_s"])
    log.info("Chosen: %s (accuracy within one standard error, %.1f points, of the best; fastest of those)",
             pick["quant"], se * 100)
    chosen = f16 if pick["quant"] == "F16" else out_dir / f"model-{pick['quant']}.gguf"

    # Parallel slots: throughput on a 40-question batch.
    batch = items[:40]
    slots = []
    for n in SLOT_STEPS:
        event("evolve_stage", name="hardware", detail=f"testing {n} parallel slots")
        try:
            with ModelServer(str(chosen), vram_gb, log_path, ctx_per_slot=2048, label=f"{n} slots",
                             parallel=n) as srv:
                t0 = time.time()
                run_items(srv, batch, f"{n} slots")
                tps = srv.completion_tokens / max(1e-6, time.time() - t0)
        except TunerError as e:
            log.info("  %d slots: did not start (%s); stopping the sweep", n, e)
            break
        slots.append({"parallel": n, "tokens_per_s": round(tps, 1)})
        log.info("  %2d slots: %6.1f tok/s", n, tps)
    peak = max(s["tokens_per_s"] for s in slots) if slots else 0
    parallel = min((s["parallel"] for s in slots if s["tokens_per_s"] >= 0.95 * peak), default=4)
    log.info("Chosen: %d parallel slots", parallel)

    for p in out_dir.glob("model-*.gguf"):
        if p != chosen:
            p.unlink()
    return {"quant": pick["quant"], "gguf": str(chosen), "parallel": parallel, "table": table, "slots": slots,
            "standard_error": round(se, 3)}
