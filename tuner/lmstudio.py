"""Show tuned GGUFs in LM Studio without copying them.

Each GGUF gets a hard link at <LM Studio models>/model-tuner/<run>/<file>.gguf. A hard link is the same data on
disk under a second name, so it costs no space, needs no admin rights, and LM Studio sees only the GGUF (not the
run's merged/ safetensors, which it can't load). Deleting the model in LM Studio removes only its link.

A hard link keeps pointing at the file it was made from. When Self-improve replaces its best GGUF, call
refresh() so LM Studio's link follows the new file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .common import RUNS, log

SUBDIR = "model-tuner"


def models_dir() -> Path | None:
    """LM Studio's models folder: settings.json 'downloadsFolder', else ~/.lmstudio/models."""
    home = Path.home() / ".lmstudio"
    cfg = home / "settings.json"
    if cfg.exists():
        try:
            folder = json.loads(cfg.read_text(encoding="utf-8")).get("downloadsFolder")
        except (OSError, ValueError) as e:
            log.warning(f"Could not read {cfg}: {e}")
            folder = None
        if folder and Path(folder).is_dir():
            return Path(folder)
    return home / "models" if (home / "models").is_dir() else None


def link_path(gguf: Path, base: Path) -> Path:
    return base / SUBDIR / gguf.parent.name / gguf.name


def link(gguf: str | Path, base: Path) -> Path:
    """Make or update LM Studio's hard link for a run's GGUF. Returns the link path; raises OSError on failure."""
    src = Path(gguf)
    base_dir = base / SUBDIR
    if base_dir.exists() and os.path.normcase(os.path.realpath(base_dir)) == os.path.normcase(os.path.realpath(RUNS)):
        raise OSError(f"{base_dir} is a link to the runs folder. Remove that link (not the runs folder) first.")
    dest = link_path(src, base)
    if dest.exists() and os.path.samefile(dest, src):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".linking")
    tmp.unlink(missing_ok=True)
    os.link(os.path.realpath(src), os.path.realpath(tmp.parent) + os.sep + tmp.name)
    try:
        os.replace(tmp, dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def refresh(gguf: str | Path) -> None:
    """If LM Studio already has a link for this GGUF, point it at the current file. Never raises."""
    try:
        base = models_dir()
        if not base:
            return
        dest = link_path(Path(gguf), base)
        if not dest.exists() or os.path.samefile(dest, gguf):
            return
        link(gguf, base)
        log.info(f"LM Studio link updated: {dest}")
    except OSError as e:
        log.warning(f"Could not update LM Studio's link to {gguf} ({e}). If LM Studio has the old version "
                    "loaded, eject it, then use Send to LM Studio again.")
