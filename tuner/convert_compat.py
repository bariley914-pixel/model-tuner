"""Run vendor/llama.cpp/convert_hf_to_gguf.py with output older runtimes can load (e.g. LM Studio's).

Newer converters fuse Qwen3.5-style tensor pairs (attn_qkv+attn_gate -> attn_qkv_gate,
ssm_beta+ssm_alpha -> ssm_beta_alpha). The separate layout is still supported by current llama.cpp
(it is what pre-quantized checkpoints use), but older runtimes only know that one and crash on the fused
names. Same arguments as convert_hf_to_gguf.py.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / "vendor" / "llama.cpp"


def _no_merge(self, new_name, data, bid):
    yield (new_name, data)


def main() -> None:
    sys.path.insert(0, str(VENDOR))
    sys.path.insert(0, str(VENDOR / "gguf-py"))
    import conversion.qwen as qwen  # noqa: PLC0415
    base = qwen._LinearAttentionVReorderBase
    if not hasattr(base, "_merge_shared_input"):
        raise SystemExit("convert_compat: vendor converter changed (_merge_shared_input missing); update this shim")
    base._merge_shared_input = _no_merge
    sys.argv = [str(VENDOR / "convert_hf_to_gguf.py")] + sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
