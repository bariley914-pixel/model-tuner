"""Serve a model behind an OpenAI-compatible HTTP API (llama.cpp server or vLLM).

Every server is a child process, so its VRAM is released as soon as it stops.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import CACHE, NO_WINDOW, VENDOR, TunerError, log


def _exe(name: str) -> str:
    """Find a llama.cpp binary: $LLAMA_CPP_BIN, vendor build, then PATH."""
    suffix = ".exe" if os.name == "nt" else ""
    dirs = [os.environ.get("LLAMA_CPP_BIN", ""), VENDOR / "build" / "bin", VENDOR / "build" / "bin" / "Release"]
    for d in dirs:
        if d and (Path(d) / (name + suffix)).exists():
            return str(Path(d) / (name + suffix))
    found = shutil.which(name)
    if found:
        return found
    raise TunerError(f"{name} not found; run setup.sh (it builds llama.cpp into {VENDOR})")


def run_logged(cmd: list[str], log_path: Path, what: str) -> None:
    log.info("  %s ...", what)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write("\n$ " + " ".join(map(str, cmd)) + "\n")
        lf.flush()
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=NO_WINDOW).returncode
    if rc != 0:
        raise TunerError(f"{what} failed (exit {rc}); see {log_path}")


def convert_to_gguf(hf_dir: Path, out: Path, log_path: Path, outtype: str = "f16", compat: bool = False) -> Path:
    """compat=True makes a GGUF that older llama.cpp runtimes (LM Studio's) can load: no MTP layers and no
    fused tensors (see tuner/convert_compat.py). Architectures without MTP export reject --no-mtp, so we
    retry without it."""
    script = VENDOR / "convert_hf_to_gguf.py"
    if not script.exists():
        raise TunerError(f"{script} missing; run setup.sh")
    entry = [sys.executable, str(Path(__file__).with_name("convert_compat.py"))] if compat else [sys.executable, str(script)]
    cmd = entry + [str(hf_dir), "--outfile", str(out), "--outtype", outtype]
    what = f"converting {hf_dir.name} to GGUF ({outtype})"
    if compat:
        start = log_path.stat().st_size if log_path.exists() else 0
        try:
            run_logged(cmd + ["--no-mtp"], log_path, what + " without MTP layers")
            return out
        except TunerError:
            with open(log_path, "rb") as f:
                f.seek(start)
                if b"not supported for" not in f.read():
                    raise
            log.info("  this architecture has no MTP export; converting normally")
    run_logged(cmd, log_path, what)
    return out


def quantize(src: Path, out: Path, qtype: str, log_path: Path) -> Path:
    run_logged([_exe("llama-quantize"), str(src), str(out), qtype], log_path, f"quantizing to {qtype}")
    return out


def ensure_gguf(model_path: str, vram_gb: float, log_path: Path) -> Path:
    """GGUF for a model folder, cached under cache/<hash>/. Quantized down until it fits in VRAM."""
    p = Path(model_path)
    if p.is_file() and p.suffix == ".gguf":
        return p
    key = hashlib.sha1(str(p.resolve()).encode()).hexdigest()[:12]
    d = CACHE / f"{p.name}-{key}"
    d.mkdir(parents=True, exist_ok=True)
    budget = vram_gb * 0.7 * 1024**3
    for name in ("model-f16.gguf", "model-Q8_0.gguf", "model-Q4_K_M.gguf"):
        if (d / name).exists() and (d / name).stat().st_size <= budget:
            return d / name
    f16 = d / "model-f16.gguf"
    if not f16.exists():
        convert_to_gguf(p, f16, log_path)
    if f16.stat().st_size <= budget:
        return f16
    for q in ("Q8_0", "Q4_K_M"):
        out = d / f"model-{q}.gguf"
        if not out.exists():
            quantize(f16, out, q, log_path)
        if out.stat().st_size <= budget:
            return out
    raise TunerError(f"{p.name} is too large for {vram_gb} GB VRAM even at Q4_K_M")


def _hf_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.glob("*.safetensors"))


def choose_backend(model_path: str, vram_gb: float) -> str:
    """vLLM batches faster when it is installed (Linux) and the weights fit; otherwise llama.cpp."""
    forced = os.environ.get("MODEL_TUNER_BACKEND")
    if forced in ("vllm", "llama.cpp"):
        return forced
    p = Path(model_path)
    if (sys.platform.startswith("linux") and p.is_dir() and importlib.util.find_spec("vllm")
            and _hf_bytes(p) < vram_gb * 0.6 * 1024**3):
        return "vllm"
    return "llama.cpp"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ModelServer:
    """Context manager: start the server, chat with it, stop it."""

    def __init__(self, model_path: str, vram_gb: float, log_path: Path, backend: str | None = None,
                 ctx_per_slot: int = 4096, label: str = "model", lazy: bool = False, parallel: int | None = None):
        self.lazy = lazy
        self._start_lock = threading.Lock()
        self.model_path = model_path
        self.vram_gb = vram_gb
        self.log_path = log_path
        self.backend = backend or choose_backend(model_path, vram_gb)
        self.ctx = ctx_per_slot
        self.label = label
        self.proc: subprocess.Popen | None = None
        self.port = _free_port()
        self.parallel = 4
        self.fixed_parallel = parallel
        self.completion_tokens = 0  # summed over all replies, for throughput measurements
        self._tok_lock = threading.Lock()

    def __enter__(self) -> "ModelServer":
        if not self.lazy:
            self.start()
        return self

    def ensure(self) -> None:
        """Start on first use (lazy servers cost nothing when every stage is already done)."""
        with self._start_lock:
            if self.proc is None:
                self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        if self.backend == "vllm":
            self.parallel = 32
            cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", self.model_path,
                   "--served-model-name", "m", "--host", "127.0.0.1", "--port", str(self.port),
                   "--gpu-memory-utilization", "0.85", "--max-model-len", str(self.ctx), "--seed", "42"]
        else:
            gguf = ensure_gguf(self.model_path, self.vram_gb, self.log_path)
            size = gguf.stat().st_size / 1024**3
            self.parallel = self.fixed_parallel or (8 if size < self.vram_gb * 0.3 else 4 if size < self.vram_gb * 0.5 else 2)
            cmd = [_exe("llama-server"), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(self.port),
                   "-c", str(self.ctx * self.parallel), "-np", str(self.parallel), "-ngl", "999",
                   "--jinja", "--seed", "42"]
        log.info("  starting %s (%s, %d parallel) ...", self.label, self.backend, self.parallel)
        self._lf = open(self.log_path, "a", encoding="utf-8")
        self._lf.write("\n$ " + " ".join(cmd) + "\n")
        self._lf.flush()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=self._lf, stderr=subprocess.STDOUT,
                                     creationflags=NO_WINDOW)
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise TunerError(f"{self.label} server exited (code {self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1)
        self.stop()
        raise TunerError(f"{self.label} server did not become ready in 15 min; see {self.log_path}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None
        if getattr(self, "_lf", None):
            self._lf.close()
            self._lf = None

    def chat(self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.7,
             seed: int | None = None) -> str | None:
        self.ensure()
        # Thinking models (Qwen3.x etc.) would spend the token budget on hidden reasoning; the behavior
        # being trained is the visible reply, so thinking is off everywhere (templates without it ignore this).
        body = {"model": "m", "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "chat_template_kwargs": {"enable_thinking": False}}
        if seed is not None:
            body["seed"] = seed
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    data = json.loads(r.read())
                msg = data["choices"][0]["message"]
                with self._tok_lock:
                    self.completion_tokens += int((data.get("usage") or {}).get("completion_tokens") or 0)
                return (msg.get("content") or "").strip()
            except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
                if self.proc is None or self.proc.poll() is not None:
                    raise TunerError(f"{self.label} server died; see {self.log_path}") from e
                log.warning("  request failed (%s), retry %d/3", e, attempt + 1)
                time.sleep(2)
        return None

    def chat_many(self, convs: list[list[dict]], on_result=None, **kw) -> list[str | None]:
        """Run many chats concurrently, in order. on_result(i, text) is called as each finishes."""
        results: list[str | None] = [None] * len(convs)
        if not convs:
            return results
        self.ensure()

        def one(i: int) -> None:
            results[i] = self.chat(convs[i], **kw)
            if on_result:
                on_result(i, results[i])

        pool = ThreadPoolExecutor(max_workers=self.parallel)
        try:
            for f in [pool.submit(one, i) for i in range(len(convs))]:
                f.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # stop fast on Ctrl-C / Cancel
            raise
        pool.shutdown()
        return results
