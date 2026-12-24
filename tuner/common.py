"""Shared paths, run folders, state, logging and small helpers."""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CACHE = ROOT / "cache"
VENDOR = ROOT / "vendor" / "llama.cpp"
RANKING_DROP = Path(os.environ.get("MODEL_TUNER_RANKING_DROP", ROOT / "ranking-drop.txt"))

STRENGTH = {
    "light": {"examples": 300, "epochs": 1},
    "medium": {"examples": 700, "epochs": 2},
    "heavy": {"examples": 1500, "epochs": 3},
}
HELD_OUT = 10

log = logging.getLogger("tuner")

# Set by the desktop app (gui.pyw) when it runs tune.py: progress goes out as "@@{json}" lines and
# approvals come back on stdin.
GUI = os.environ.get("MODEL_TUNER_GUI") == "1"
# Child processes (llama.cpp, nvidia-smi) never open console windows of their own.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_answers: "queue.Queue[str | None]" = queue.Queue()


def event(event_type: str, /, **data) -> None:
    """A structured progress event for the desktop app; nothing in terminal mode."""
    if GUI:
        sys.stdout.write("@@" + json.dumps({"event": event_type, **data}, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def install_break_handler() -> None:
    """Windows: make Ctrl-Break (how the app cancels) raise KeyboardInterrupt like Ctrl-C does."""
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)


def interrupt_all() -> None:
    """Interrupt this process and every child sharing its console or process group."""
    if os.name == "nt":
        os.kill(0, signal.CTRL_BREAK_EVENT)
    else:
        os.killpg(os.getpgid(0), signal.SIGINT)


def start_gui_input() -> None:
    """One thread owns stdin: '@@cancel' interrupts the run, any other line answers ask()."""
    if os.name != "nt":
        os.setpgrp()  # our own group, so interrupt_all() never reaches the app itself

    def reader() -> None:
        for line in sys.stdin:
            line = line.rstrip("\r\n")
            if line == "@@cancel":
                interrupt_all()
            else:
                _answers.put(line)
        _answers.put(None)
    threading.Thread(target=reader, daemon=True).start()


class TunerError(RuntimeError):
    """A failure the user should see as one clear line, not a traceback."""


def slugify(text: str, maxlen: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (s[:maxlen].rstrip("-")) or "run"


def new_run_dir(name: str) -> Path:
    """Create runs/<name>, never reusing an existing folder."""
    RUNS.mkdir(parents=True, exist_ok=True)
    d = RUNS / name
    if d.exists():
        d = RUNS / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True)
    (d / "data").mkdir()
    return d


def setup_logging(run_dir: Path | None = None) -> None:
    log.setLevel(logging.INFO)
    for h in list(log.handlers):
        log.removeHandler(h)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(console)
    if run_dir is not None:
        fh = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(fh)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                log.warning("skipping bad JSON on line %d of %s: %s", i, path, e)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Run:
    """A run folder plus its state.json."""

    def __init__(self, path: Path):
        self.dir = Path(path)
        self.state_path = self.dir / "state.json"
        self.state: dict = json.loads(self.state_path.read_text("utf-8")) if self.state_path.exists() else {}

    @classmethod
    def find(cls, name: str) -> "Run":
        d = RUNS / name
        if not (d / "state.json").exists():
            raise TunerError(f"no run named '{name}' in {RUNS}")
        return cls(d)

    @property
    def name(self) -> str:
        return self.dir.name

    def save(self, **updates) -> None:
        self.state.update(updates)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), "utf-8")
        os.replace(tmp, self.state_path)

    def done(self, stage: str) -> bool:
        return stage in self.state.get("stages_done", [])

    def mark(self, stage: str) -> None:
        stages = self.state.setdefault("stages_done", [])
        if stage not in stages:
            stages.append(stage)
        self.save(stage=stage)

    def unmark_from(self, stage: str) -> None:
        stages = self.state.get("stages_done", [])
        if stage in stages:
            self.save(stages_done=stages[: stages.index(stage)])

    # File locations
    @property
    def settings_path(self) -> Path: return self.dir / "settings.yaml"
    @property
    def spec_path(self) -> Path: return self.dir / "spec.json"
    @property
    def prompts_path(self) -> Path: return self.dir / "data" / "prompts.jsonl"
    @property
    def eval_prompts_path(self) -> Path: return self.dir / "data" / "eval_prompts.jsonl"
    @property
    def generated_path(self) -> Path: return self.dir / "data" / "generated.jsonl"
    @property
    def graded_path(self) -> Path: return self.dir / "data" / "graded.jsonl"
    @property
    def train_path(self) -> Path: return self.dir / "data" / "train.jsonl"
    @property
    def rejected_path(self) -> Path: return self.dir / "data" / "rejected.jsonl"
    @property
    def user_examples_path(self) -> Path: return self.dir / "data" / "user_examples.jsonl"
    @property
    def adapter_dir(self) -> Path: return self.dir / "adapter"
    @property
    def checkpoint_dir(self) -> Path: return self.dir / "checkpoints"
    @property
    def merged_dir(self) -> Path: return self.dir / "merged"
    @property
    def compare_path(self) -> Path: return self.dir / "compare.md"


def load_yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text("utf-8")) or {}


def save_yaml(path: Path, data: dict) -> None:
    import yaml
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), "utf-8")


def ask(question: str, assume_yes: bool, kind: str = "confirm") -> str:
    """One-line prompt. Returns '' (accept) when --yes. In the app, the answer comes from a dialog."""
    if assume_yes:
        return ""
    if GUI:
        event("ask", kind=kind, question=question)
        while True:
            try:
                ans = _answers.get(timeout=0.2)  # a timeout keeps Ctrl-Break deliverable
                break
            except queue.Empty:
                continue
        if ans is None:
            raise TunerError("the app closed")
        return ans.strip()
    if not sys.stdin.isatty():
        raise TunerError("an approval prompt needs a terminal; pass --yes for unattended runs")
    return input(question).strip()


def word_count(text: str) -> int:
    return len(text.split())
