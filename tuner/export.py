"""Merge the adapter into the base, convert to GGUF, quantize, and drop the path for the ranking job.

The merge runs as a child process on CPU: python -m tuner.export <run_dir>
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from .common import RANKING_DROP, ROOT, Run, TunerError, load_yaml, log
from .serve import convert_to_gguf, quantize


def merge_main(run_dir: str) -> int:
    import json
    import shutil

    import torch
    import transformers
    from peft import PeftModel

    run = Run(Path(run_dir))
    s = load_yaml(run.settings_path)
    dtype = torch.bfloat16 if s["dtype"] == "bfloat16" else torch.float16
    # The checkpoint's own class (e.g. a multimodal *ForConditionalGeneration), so the adapter's module
    # names line up and the GGUF converter sees the architecture it expects.
    arch = json.loads((Path(s["base_model"]) / "config.json").read_text("utf-8"))["architectures"][0]
    cls = getattr(transformers, arch, None) or transformers.AutoModelForCausalLM
    # Full-precision base on CPU, so a QLoRA adapter is merged into unquantized weights.
    base = cls.from_pretrained(s["base_model"], dtype=dtype, device_map="cpu", low_cpu_mem_usage=True)
    peft_model = PeftModel.from_pretrained(base, str(run.adapter_dir))
    n_lora = sum(1 for n, _ in peft_model.named_modules() if n.endswith("lora_A"))
    if n_lora == 0:
        print(f"merge: adapter did not attach to any module of {arch}", file=sys.stderr)
        return 1
    print(f"merge: {n_lora} LoRA modules into {arch}")
    model = peft_model.merge_and_unload()
    model.save_pretrained(str(run.merged_dir), safe_serialization=True)
    # Tokenizer, chat template and any processor configs, copied as-is from the base.
    for f in Path(s["base_model"]).iterdir():
        if f.is_file() and f.suffix in (".json", ".jinja", ".txt", ".model") and not f.name.startswith(
                ("config.json", "model.safetensors", "generation_config")):
            shutil.copy2(f, run.merged_dir / f.name)
    return 0


def run_child(args: list[str], what: str) -> int:
    """Run python -m <args> in ROOT. Ctrl-C reaches the child too; we wait for it to save and exit."""
    # stdin=DEVNULL: in the app, a thread here is blocked reading stdin, and on Windows a child that
    # inherits that pipe hangs at startup.
    proc = subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT, stdin=subprocess.DEVNULL)
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            log.info("  (waiting for %s to save and stop ...)", what)


def export(run: Run) -> Path:
    s = load_yaml(run.settings_path)
    log_path = run.dir / "export.log"
    if not (run.merged_dir / "config.json").exists():
        log.info("Merging adapter into base weights (CPU) ...")
        rc = run_child(["tuner.export", str(run.dir)], "merge")
        if rc != 0:
            raise TunerError(f"merge failed (exit {rc}); see {run.dir / 'run.log'}")
    f16 = run.dir / f"{run.name}-f16.gguf"
    final = run.dir / f"{run.name}-{s['quant']}.gguf"
    if not final.exists():
        if not f16.exists():
            convert_to_gguf(run.merged_dir, f16, log_path, compat=True)
        quantize(f16, final, s["quant"], log_path)
        f16.unlink()
    log.info("GGUF: %s (%.2f GB)", final, final.stat().st_size / 1024**3)
    return final


def drop_for_ranking(run: Run, gguf: Path) -> None:
    """Append one line (the GGUF path) to ranking-drop.txt. Never touches the ranking job itself."""
    RANKING_DROP.parent.mkdir(parents=True, exist_ok=True)
    existing = RANKING_DROP.read_text("utf-8").splitlines() if RANKING_DROP.exists() else []
    line = str(gguf.resolve())
    if line not in existing:
        with open(RANKING_DROP, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    log.info("Added to %s", RANKING_DROP)
    run.save(ranking_drop=str(RANKING_DROP), dropped_at=time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    sys.exit(merge_main(sys.argv[1]))
