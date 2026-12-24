"""Read the model folder and the GPU, and pick the training preset."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
from pathlib import Path

from .common import NO_WINDOW, STRENGTH, TunerError, log

# Projection names that are not attention/MLP (never LoRA targets).
_SKIP_MODULES = {"lm_head", "embed_tokens", "wte", "wpe", "multi_modal_projector", "visual", "vision_tower"}


def _safetensors_headers(model_dir: Path) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        for k, v in header.items():
            if k != "__metadata__":
                shapes[k] = v["shape"]
    return shapes


def gpu_info() -> dict:
    """VRAM and bf16 support from nvidia-smi (keeps torch out of the parent process)."""
    if not shutil.which("nvidia-smi"):
        raise TunerError("nvidia-smi not found: an NVIDIA GPU and driver are required")
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, creationflags=NO_WINDOW,
    ).stdout.strip().splitlines()
    if not out:
        raise TunerError("nvidia-smi found no GPU")
    name, mem_mib, cap = [x.strip() for x in out[0].split(",")]
    return {"gpu": name, "vram_gb": round(int(mem_mib) / 1024, 1), "bf16": float(cap) >= 8.0}


def detect(model_path: str) -> dict:
    p = Path(model_path).expanduser().resolve()
    if not p.is_dir():
        raise TunerError(f"model path must be a local Hugging Face model folder: {p}")
    cfg_file = p / "config.json"
    if not cfg_file.exists():
        raise TunerError(f"no config.json in {p}: not a Hugging Face model folder")
    cfg = json.loads(cfg_file.read_text("utf-8"))
    text_cfg = cfg.get("text_config", cfg)

    shapes = _safetensors_headers(p)
    if not shapes:
        raise TunerError(f"no .safetensors weights in {p}")
    params = 0
    for shape in shapes.values():
        n = 1
        for d in shape:
            n *= d
        params += n

    targets = sorted({
        k.split(".")[-2] for k, s in shapes.items()
        if k.endswith(".weight") and len(s) == 2 and ".layers." in k
        and k.split(".")[-2].endswith("proj") and k.split(".")[-2] not in _SKIP_MODULES
    })
    if not targets:
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    tok_cfg_file = p / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_file.read_text("utf-8")) if tok_cfg_file.exists() else {}
    has_template = bool(tok_cfg.get("chat_template")) or (p / "chat_template.jinja").exists() \
        or (p / "chat_template.json").exists()
    if not has_template:
        raise TunerError(f"{p} has no chat template; use an instruct/chat model")

    info = {
        "path": str(p),
        "architecture": (cfg.get("architectures") or ["unknown"])[0],
        "model_type": cfg.get("model_type", "unknown"),
        "params": params,
        "params_b": round(params / 1e9, 2),
        "hidden_layers": text_cfg.get("num_hidden_layers"),
        "max_position_embeddings": text_cfg.get("max_position_embeddings"),
        "chat_template": True,
        "lora_targets": targets,
    }
    info.update(gpu_info())
    return info


def choose_settings(info: dict, strength: str) -> dict:
    """The hidden preset. Every value lands in settings.yaml."""
    qlora = info["vram_gb"] < 16 or info["params"] > 8e9
    max_seq = 2048
    if info.get("max_position_embeddings"):
        max_seq = min(max_seq, int(info["max_position_embeddings"]))
    s = STRENGTH[strength]
    return {
        "base_model": info["path"],
        "architecture": info["architecture"],
        "params_b": info["params_b"],
        "gpu": info["gpu"],
        "vram_gb": info["vram_gb"],
        "strength": strength,
        "method": "qlora" if qlora else "lora",
        "load_in_4bit": qlora,
        "dtype": "bfloat16" if info["bf16"] else "float16",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "target_modules": info["lora_targets"],
        "learning_rate": 2e-4,
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "optim": "adamw_8bit",
        "effective_batch": 16,
        "per_device_batch": 4,
        "grad_accum": 4,
        "max_seq_length": max_seq,
        "epochs": s["epochs"],
        "examples": s["examples"],
        "seed": 42,
        "train_on": "responses_only",
        "system_prompt_in_training": False,
        "quant": "Q4_K_M",
        "adjustments": [],
    }


def describe(info: dict, settings: dict) -> None:
    log.info("Model: %s (%s, %.2fB params, %d LoRA targets)", Path(info["path"]).name,
             info["architecture"], info["params_b"], len(info["lora_targets"]))
    log.info("GPU:   %s, %.1f GB VRAM, bf16=%s", info["gpu"], info["vram_gb"], info["bf16"])
    log.info("Plan:  %s, r=%d, %d examples, %d epoch(s)", settings["method"].upper(),
             settings["lora_r"], settings["examples"], settings["epochs"])
