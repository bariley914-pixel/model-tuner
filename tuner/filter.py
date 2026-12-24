"""Grade responses against the spec and keep the good, unique, short-enough ones."""
from __future__ import annotations

import re
import threading

from . import spec as specmod
from .common import Run, append_jsonl, event, log, read_jsonl, word_count, write_jsonl
from .serve import ModelServer


def hard_fail(spec: dict, response: str) -> str | None:
    """Checks that need no judge."""
    if not response or not response.strip():
        return "empty"
    if word_count(response) > spec["max_words"]:
        return "too long"
    return None


def _grade_conv(spec: dict, prompt: str, response: str) -> list[dict]:
    return [
        {"role": "system", "content": "You are a strict grader. You answer only PASS or FAIL."},
        {"role": "user", "content": (
            f"RULES:\n{specmod.render(spec)}\n\n"
            f"USER MESSAGE:\n{prompt}\n\n"
            f"REPLY TO GRADE:\n{response}\n\n"
            "Does the reply follow every rule? Answer with one word: PASS or FAIL.")},
    ]


def parse_verdict(text: str | None) -> bool:
    if not text:
        return False
    m = re.search(r"\b(PASS|FAIL)\b", text.upper())
    return bool(m) and m.group(1) == "PASS"


def grade_many(teacher: ModelServer, spec: dict, pairs: list[tuple[str, str]], on_result=None) -> list[bool]:
    """Pass/fail for each (prompt, response). Hard failures skip the judge."""
    verdicts: list[bool | None] = [None] * len(pairs)
    idx, convs = [], []
    for i, (p, r) in enumerate(pairs):
        if hard_fail(spec, r):
            verdicts[i] = False
            if on_result:
                on_result(i, False, hard_fail(spec, r))
        else:
            idx.append(i)
            convs.append(_grade_conv(spec, p, r))

    def done(j: int, text: str | None) -> None:
        ok = parse_verdict(text)
        verdicts[idx[j]] = ok
        if on_result:
            on_result(idx[j], ok, None if ok else "judge: fail")

    teacher.chat_many(convs, on_result=done, max_tokens=8, temperature=0.0, seed=42)
    return [bool(v) for v in verdicts]


def run_filter(run: Run, teacher: ModelServer, spec: dict) -> None:
    """Grades generated.jsonl (resumable via graded.jsonl), then writes train.jsonl and rejected.jsonl."""
    graded = {r["prompt"]: r for r in read_jsonl(run.graded_path)}
    todo = [r for r in read_jsonl(run.generated_path) if r["prompt"] not in graded]
    if todo:
        log.info("Grading %d responses against the spec ...", len(todo))
        lock = threading.Lock()
        count = [0]

        def save(i: int, ok: bool, reason: str | None) -> None:
            row = {**todo[i], "pass": ok, "reason": reason}
            with lock:
                append_jsonl(run.graded_path, row)
                graded[row["prompt"]] = row
                count[0] += 1
                event("progress", stage="grading", done=count[0], total=len(todo))
                if count[0] % 100 == 0 or count[0] == len(todo):
                    log.info("  graded: %d/%d", count[0], len(todo))

        grade_many(teacher, spec, [(r["prompt"], r["response"]) for r in todo], on_result=save)

    kept, rejected, seen = [], [], set()
    reasons: dict[str, int] = {}
    for r in read_jsonl(run.generated_path):
        g = graded.get(r["prompt"], {})
        reason = None if g.get("pass") else (g.get("reason") or "judge: fail")
        key = re.sub(r"\W+", " ", r["response"].lower()).strip()
        if reason is None and key in seen:
            reason = "duplicate"
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
            rejected.append({**r, "reason": reason})
        else:
            seen.add(key)
            kept.append({"prompt": r["prompt"], "response": r["response"]})
    write_jsonl(run.rejected_path, rejected)

    user = read_jsonl(run.user_examples_path)
    target = run.state["examples_target"]
    train = user + kept[: max(0, target - len(user))]
    write_jsonl(run.train_path, train)
    total = len(kept) + len(rejected)
    log.info("Filter: %d of %d generated responses survived (%s).", len(kept), total,
             ", ".join(f"{v} {k}" for k, v in sorted(reasons.items())) or "none dropped")
    log.info("Training set: %d examples (%d yours, %d generated; target %d).",
             len(train), len(user), len(train) - len(user), target)
    run.save(survived=len(kept), generated=total, train_examples=len(train))
    event("filtered", survived=len(kept), generated=total, train_examples=len(train), reasons=reasons)
