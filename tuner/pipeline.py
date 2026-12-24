"""The run: detect -> spec -> data -> filter -> samples -> train -> export -> test -> drop.

Every stage is recorded in state.json, so an interrupted run picks up where it stopped.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import time
from pathlib import Path

from . import spec as specmod
from .common import (HELD_OUT, STRENGTH, Run, TunerError, ask, event, load_yaml, log, new_run_dir, read_jsonl,
                     save_yaml, setup_logging, slugify, write_jsonl)
from .detect import choose_settings, describe, detect
from .evaluate import evaluate
from .export import drop_for_ranking, export, run_child
from .filter import run_filter
from .generate import make_prompts, make_responses
from .serve import ModelServer, choose_backend


def _load_user_examples(path: str) -> list[dict]:
    p = Path(path).expanduser()
    if not p.exists():
        raise TunerError(f"--examples file not found: {p}")
    out = []
    for i, r in enumerate(read_jsonl(p), 1):
        if "messages" in r:
            user = next((m["content"] for m in r["messages"] if m.get("role") == "user"), None)
            bot = next((m["content"] for m in r["messages"] if m.get("role") == "assistant"), None)
        else:
            user = r.get("prompt") or r.get("instruction") or r.get("input")
            bot = r.get("response") or r.get("output") or r.get("completion")
        if not user or not bot:
            raise TunerError(f"{p} line {i}: need prompt/response (or messages with user and assistant)")
        out.append({"prompt": user, "response": bot})
    if not out:
        raise TunerError(f"{p} has no examples")
    return out


def start(model_path: str, instruction: str, strength: str, teacher: str | None, examples: str | None,
          name: str | None, yes: bool) -> int:
    setup_logging()
    event("stage", name="model")
    info = detect(model_path)
    user_examples = _load_user_examples(examples) if examples else []
    teacher_path = str(Path(teacher).expanduser().resolve()) if teacher else info["path"]
    if teacher and not Path(teacher_path).exists():
        raise TunerError(f"teacher not found: {teacher_path}")

    run = Run(new_run_dir(slugify(name) if name else slugify(instruction)))
    setup_logging(run.dir)
    log.info("Run: %s", run.dir)
    settings = choose_settings(info, strength)
    settings.update(instruction=instruction, teacher=teacher_path,
                    teacher_backend=choose_backend(teacher_path, info["vram_gb"]))
    save_yaml(run.settings_path, settings)
    describe(info, settings)
    log.info("Teacher: %s (%s)", Path(teacher_path).name, settings["teacher_backend"])
    if user_examples:
        write_jsonl(run.user_examples_path, user_examples)
        log.info("Your examples: %d", len(user_examples))
    run.save(name=run.name, instruction=instruction, base=info["path"], teacher=teacher_path,
             strength=strength, examples_target=settings["examples"], created=time.strftime("%Y-%m-%d %H:%M"),
             vram_gb=info["vram_gb"], stages_done=[])
    event("plan", info=info, method=settings["method"], examples=settings["examples"],
          epochs=settings["epochs"], teacher=Path(teacher_path).name, backend=settings["teacher_backend"])
    return proceed(run, yes)


def retry(name: str, strength: str | None, yes: bool) -> int:
    setup_logging()
    old = Run.find(name)
    if old.state.get("kind") == "evolve":
        from . import evolve
        return evolve.resume(name)
    if strength is None or strength == old.state["strength"]:
        if old.done("done"):
            raise TunerError(f"run '{name}' already finished; pass a different --strength to retrain")
        setup_logging(old.dir)
        log.info("Resuming %s from stage after '%s' ...", old.name, old.state.get("stage", "start"))
        return proceed(old, yes)

    if not old.done("data"):
        raise TunerError(f"run '{name}' never finished making data; run 'retry {name}' without --strength first")
    run = Run(new_run_dir(f"{old.name}-{strength}"))
    setup_logging(run.dir)
    log.info("Run: %s (reusing data from %s)", run.dir, old.name)
    for f in (old.dir / "data").glob("*.jsonl"):
        if f.name not in ("train.jsonl", "rejected.jsonl"):
            shutil.copy2(f, run.dir / "data" / f.name)
    shutil.copy2(old.spec_path, run.spec_path)
    s = load_yaml(old.settings_path)
    base_settings = choose_settings(detect(s["base_model"]), strength)
    s.update({k: base_settings[k] for k in ("strength", "examples", "epochs", "max_seq_length",
                                            "per_device_batch", "grad_accum", "lora_r", "lora_alpha")})
    s["adjustments"] = []
    s.pop("versions", None)
    save_yaml(run.settings_path, s)
    keep = {k: old.state[k] for k in ("instruction", "base", "teacher", "vram_gb") if k in old.state}
    run.save(name=run.name, strength=strength, examples_target=s["examples"], retried_from=old.name,
             created=time.strftime("%Y-%m-%d %H:%M"), stages_done=["spec"], **keep)
    return proceed(run, yes)


def _data(run: Run, yes: bool) -> dict:
    s = load_yaml(run.settings_path)
    vram = run.state["vram_gb"]
    with ModelServer(run.state["teacher"], vram, run.dir / "serve.log", backend=s["teacher_backend"],
                     label="teacher", lazy=True) as teacher:
        if not run.done("spec"):
            event("stage", name="spec")
            log.info("Drafting the behavior spec ...")
            spec = specmod.approve(teacher, specmod.build(teacher, run.state["instruction"]), yes)
            run.spec_path.write_text(specmod.dumps(spec), "utf-8")
            run.mark("spec")
        spec = json.loads(run.spec_path.read_text("utf-8"))
        if not run.done("data"):
            event("stage", name="data")
            n_user = len(read_jsonl(run.user_examples_path))
            want = max(0, run.state["examples_target"] - n_user)
            n_prompts = max(len(read_jsonl(run.prompts_path)), math.ceil(want * 1.5))
            for attempt in range(3):
                make_prompts(run, teacher, n_prompts, HELD_OUT)
                make_responses(run, teacher, spec)
                run_filter(run, teacher, spec)
                short = want - run.state["survived"]
                if short <= 0 or attempt == 2:
                    break
                n_prompts += short * 2
                log.info("Short by %d examples; writing %d more prompts ...", short, short * 2)
            if run.state["train_examples"] < run.state["examples_target"]:
                log.info("Note: training on %d examples, fewer than the %d target.",
                         run.state["train_examples"], run.state["examples_target"])
            run.mark("data")
    return spec


def _samples(run: Run, yes: bool) -> None:
    rows = read_jsonl(run.train_path)
    if not rows:
        raise TunerError("no training examples survived the filter; try a larger --teacher or rephrase")
    event("stage", name="review")
    picks = random.Random(int(time.time())).sample(rows, min(5, len(rows)))
    event("samples", rows=picks, total=len(rows), survived=run.state.get("survived"),
          generated=run.state.get("generated"))
    log.info("\n=== 5 random training examples ===")
    for r in picks:
        log.info("User: %s", r["prompt"])
        log.info("Bot:  %s\n", r["response"].replace("\n", "\n      "))
    if ask("Enter = train on these, n = abort: ", yes, kind="samples").lower() in ("n", "no", "q"):
        raise TunerError("aborted at sample review")


def proceed(run: Run, yes: bool) -> int:
    try:
        return _proceed(run, yes)
    except KeyboardInterrupt:
        run.save(stage="interrupted")
        log.info("\nInterrupted. Progress is saved; resume with: python tune.py retry %s", run.name)
        event("interrupted", run=run.name)
        return 130


def _proceed(run: Run, yes: bool) -> int:
    event("run", name=run.name, dir=str(run.dir), instruction=run.state.get("instruction"),
          done=run.state.get("stages_done", []))
    spec = _data(run, yes)
    if not run.done("samples"):
        _samples(run, yes)
        run.mark("samples")

    if not run.done("train"):
        event("stage", name="train")
        resume = run.checkpoint_dir.exists() and any(run.checkpoint_dir.glob("checkpoint-*"))
        rc = run_child(["tuner.train", str(run.dir)] + (["--resume"] if resume else []), "training")
        if rc in (130, 0xC000013A, -2):  # 0xC000013A: Windows STATUS_CONTROL_C_EXIT
            run.save(stage="interrupted")
            log.info("Interrupted. Resume with: python tune.py retry %s", run.name)
            event("interrupted", run=run.name)
            return 130
        if rc == 2:
            raise TunerError("training does not fit on this GPU even after shrinking seq length, batch and r "
                             f"(see {run.settings_path})")
        if rc != 0:
            raise TunerError(f"training failed (exit {rc}); see {run.dir / 'run.log'}")
        run.mark("train")

    if not run.done("export"):
        event("stage", name="export")
        gguf = export(run)
        run.save(gguf=str(gguf))
        run.mark("export")
    gguf = Path(run.state["gguf"])

    if not run.done("test"):
        event("stage", name="test")
        s = load_yaml(run.settings_path)
        evaluate(run, spec, run.state["base"], run.state["teacher"], gguf, run.state["vram_gb"],
                 s["teacher_backend"])
        run.mark("test")

    drop_for_ranking(run, gguf)
    run.mark("done")
    event("result", run=run.name, gguf=str(gguf), compare=str(run.compare_path),
          pass_before=run.state.get("pass_before"), pass_after=run.state.get("pass_after"))
    log.info("\nDone. GGUF: %s", gguf)
    log.info("Chat with it: python tune.py chat %s", run.name)
    return 0


def list_runs() -> int:
    from .common import RUNS
    rows = []
    for d in sorted(RUNS.glob("*/state.json")) if RUNS.exists() else []:
        st = json.loads(d.read_text("utf-8"))
        pct = lambda v: "-" if v is None else f"{v:.0%}"
        rows.append((d.parent.name, st.get("instruction", "")[:40], Path(st.get("base", "")).name,
                     st.get("strength", ""), pct(st.get("pass_before")), pct(st.get("pass_after")),
                     "done" if "done" in st.get("stages_done", []) else st.get("stage", "new")))
    if not rows:
        print("No runs yet.")
        return 0
    head = ("NAME", "INSTRUCTION", "BASE", "STRENGTH", "BEFORE", "AFTER", "STATUS")
    widths = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
    for r in [head] + rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
    return 0


def chat(name: str) -> int:
    setup_logging()
    run = Run.find(name)
    gguf = run.state.get("gguf")
    if not gguf or not Path(gguf).exists():
        raise TunerError(f"run '{name}' has no GGUF yet")
    with ModelServer(gguf, run.state["vram_gb"], run.dir / "serve.log", backend="llama.cpp",
                     label=run.name) as srv:
        print(f"Chatting with {Path(gguf).name}. Empty line or Ctrl-C to quit, /reset to clear history.")
        history: list[dict] = []
        while True:
            try:
                text = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                break
            if text == "/reset":
                history = []
                continue
            history.append({"role": "user", "content": text})
            reply = srv.chat(history, max_tokens=1024, temperature=0.7) or ""
            history.append({"role": "assistant", "content": reply})
            print(f"bot> {reply}")
    return 0


__all__ = ["start", "retry", "list_runs", "chat", "STRENGTH"]
