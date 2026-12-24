#!/usr/bin/env python3
"""Self-test: download Qwen2.5-0.5B-Instruct, tune it light, and check the outputs.
The only part of model-tuner that downloads anything."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "Qwen2.5-0.5B-Instruct"


def main() -> int:
    if not (MODEL / "config.json").exists():
        from huggingface_hub import snapshot_download
        print(f"Downloading Qwen/Qwen2.5-0.5B-Instruct to {MODEL} ...")
        snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_dir=str(MODEL),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    runs = ROOT / "runs"
    before = set(runs.glob("*")) if runs.exists() else set()
    rc = subprocess.call([sys.executable, str(ROOT / "tune.py"), str(MODEL), "answer in one short sentence",
                          "--strength", "light", "--yes", "--name", "selftest"], cwd=ROOT)
    if rc != 0:
        print(f"FAIL: tune.py exited {rc}")
        return 1
    run = max(set(runs.glob("*")) - before, key=lambda p: p.stat().st_mtime)
    st = json.loads((run / "state.json").read_text("utf-8"))
    from tuner.common import RANKING_DROP
    gguf = Path(st["gguf"])
    checks = {
        "GGUF exists": gguf.exists() and gguf.suffix == ".gguf",
        "compare.md exists": (run / "compare.md").exists(),
        f"tuned pass rate higher ({st['pass_before']:.0%} -> {st['pass_after']:.0%})":
            st["pass_after"] > st["pass_before"],
        "line in ranking-drop.txt": RANKING_DROP.exists()
            and str(gguf.resolve()) in RANKING_DROP.read_text("utf-8").splitlines(),
    }
    for k, ok in checks.items():
        print(("PASS  " if ok else "FAIL  ") + k)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
