"""Held-out prompts through base and tuned model (no system prompt), graded by the teacher."""
from __future__ import annotations

from pathlib import Path

from . import spec as specmod
from .common import Run, log, read_jsonl, word_count
from .filter import grade_many, hard_fail
from .serve import ModelServer


def _answers(server: ModelServer, prompts: list[str], spec: dict) -> list[str]:
    convs = [[{"role": "user", "content": p}] for p in prompts]
    # Generous token cap so an untuned model's long answers show up as long, not truncated.
    outs = server.chat_many(convs, max_tokens=max(512, specmod.max_tokens(spec)), temperature=0.0, seed=42)
    return [o or "" for o in outs]


def evaluate(run: Run, spec: dict, base_path: str, teacher_path: str, tuned_gguf: Path, vram_gb: float,
             backend: str) -> tuple[float, float]:
    prompts = [r["prompt"] for r in read_jsonl(run.eval_prompts_path)]
    log_path = run.dir / "serve.log"
    log.info("Testing %d held-out prompts on base and tuned model ...", len(prompts))

    with ModelServer(str(tuned_gguf), vram_gb, log_path, backend="llama.cpp", label="tuned model") as srv:
        tuned = _answers(srv, prompts, spec)

    same = Path(base_path).resolve() == Path(teacher_path).resolve()
    if same:
        with ModelServer(base_path, vram_gb, log_path, backend=backend, label="base/teacher") as srv:
            base = _answers(srv, prompts, spec)
            grades = grade_many(srv, spec, [(p, r) for p, r in zip(prompts, base)] +
                                [(p, r) for p, r in zip(prompts, tuned)])
    else:
        with ModelServer(base_path, vram_gb, log_path, label="base model") as srv:
            base = _answers(srv, prompts, spec)
        with ModelServer(teacher_path, vram_gb, log_path, label="teacher") as srv:
            grades = grade_many(srv, spec, [(p, r) for p, r in zip(prompts, base)] +
                                [(p, r) for p, r in zip(prompts, tuned)])

    n = len(prompts)
    gb, gt = grades[:n], grades[n:]
    before, after = sum(gb) / n, sum(gt) / n
    write_compare(run, spec, prompts, base, tuned, gb, gt, before, after)
    log.info("Pass rate (graded by teacher): base %d/%d (%.0f%%) -> tuned %d/%d (%.0f%%)",
             sum(gb), n, before * 100, sum(gt), n, after * 100)
    log.info("Side by side: %s", run.compare_path)
    run.save(pass_before=before, pass_after=after)
    return before, after


def _quote(text: str) -> str:
    return "\n".join("> " + line for line in (text or "(empty)").splitlines()) or "> (empty)"


def write_compare(run: Run, spec: dict, prompts, base, tuned, gb, gt, before, after) -> None:
    mark = lambda ok, r: ("PASS" if ok else "FAIL" + (f" ({hard_fail(spec, r)})" if hard_fail(spec, r) else ""))
    lines = [
        f"# {run.name}: base vs tuned", "",
        f"Instruction: **{spec['instruction']}**  ",
        f"Pass rate (graded by teacher against the spec): base **{before:.0%}**, tuned **{after:.0%}**  ",
        f"Prompts: {len(prompts)} held out (never trained on). No system prompt on either model.", "",
    ]
    for i, p in enumerate(prompts, 1):
        lines += [
            f"## {i}. {p}", "",
            f"**Base** - {mark(gb[i-1], base[i-1])}, {word_count(base[i-1])} words", "", _quote(base[i-1]), "",
            f"**Tuned** - {mark(gt[i-1], tuned[i-1])}, {word_count(tuned[i-1])} words", "", _quote(tuned[i-1]), "",
        ]
    run.compare_path.write_text("\n".join(lines), "utf-8")
