"""Write diverse user prompts, then the teacher's target responses."""
from __future__ import annotations

import random
import re
import threading

from . import spec as specmod
from .common import Run, append_jsonl, event, log, read_jsonl, write_jsonl
from .serve import ModelServer

TOPICS = [
    "cooking and recipes", "home repair", "car maintenance", "personal finance and budgeting", "fitness",
    "sleep", "gardening", "pets", "parenting", "travel planning", "job hunting and resumes",
    "workplace communication", "writing emails", "basic science", "space and astronomy", "world history",
    "geography", "math homework", "programming basics", "using spreadsheets", "smartphones and apps",
    "home networking and wifi", "computer troubleshooting", "health and minor ailments", "nutrition",
    "mental wellbeing and stress", "relationships and friendship", "etiquette", "shopping decisions",
    "renting and buying a home", "taxes and paperwork", "learning a language", "music", "movies and TV",
    "books and reading", "sports", "hobbies and crafts", "photography", "weather and climate",
    "electricity and wiring basics", "plumbing", "woodworking", "camping and outdoors", "first aid",
    "cleaning and laundry", "event planning", "public speaking", "studying and exams", "philosophy questions",
    "economics in everyday life", "law and consumer rights basics", "small business", "trivia and fun facts",
    "animals and nature", "the human body", "energy saving at home", "kids' science questions",
    "word definitions and grammar", "unit conversions and quick math", "creative writing requests",
]

STYLES = [
    "a quick factual question", "a how-to request", "a request for advice on a personal situation",
    "a request to explain something simply", "a comparison question (X vs Y)", "a request for a list of ideas",
    "a troubleshooting problem with details", "a casual chatty message", "a task like 'write/rewrite/summarize this'",
    "a long, detailed question with background", "a one-line terse question", "an opinion or recommendation question",
]

# Deterministic fallback, used only if the teacher cannot write enough usable prompts.
TEMPLATES = [
    "What should I know about {t}?", "Give me three beginner tips for {t}.", "Explain the basics of {t} simply.",
    "What's a common mistake people make with {t}?", "I'm new to {t}. Where do I start?",
    "What's one thing most people get wrong about {t}?", "How much time does it take to get decent at {t}?",
    "Is {t} worth learning about? Why?", "What's a quick win I can get today with {t}?",
    "Can you recommend a good first step for {t} on a tight budget?",
]


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def _parse_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[.):]|[-*•])\s*", "", line).strip().strip('"').strip()
        if 8 <= len(line) <= 600 and not line.lower().startswith(("here are", "sure", "certainly")):
            out.append(line)
    return out


def write_prompts(teacher: ModelServer, n: int, exclude: set[str], seed: int = 42) -> list[str]:
    """n unique prompts, written by the teacher across TOPICS x STYLES."""
    rng = random.Random(seed)
    seen = set(exclude)
    prompts: list[str] = []
    rounds = 0
    while len(prompts) < n and rounds < 6:
        rounds += 1
        need = n - len(prompts)
        jobs = []
        for _ in range(max(4, need // 6 + 1)):
            topic, style = rng.choice(TOPICS), rng.choice(STYLES)
            jobs.append([{"role": "user", "content": (
                f"Write 8 different messages a person might send to an AI assistant about {topic}. "
                f"Each one should be {style}. Make them realistic and varied in wording and length. "
                "Output one message per line, numbered 1-8, and nothing else.")}])
        outs = teacher.chat_many(jobs, max_tokens=700, temperature=1.0, seed=rng.randrange(1 << 30))
        for text in outs:
            for p in _parse_lines(text or ""):
                k = _norm(p)
                if k and k not in seen:
                    seen.add(k)
                    prompts.append(p)
        log.info("  prompts: %d/%d", min(len(prompts), n), n)
        event("progress", stage="prompts", done=min(len(prompts), n), total=n)
    if len(prompts) < n:
        fill = [t.format(t=topic) for topic in TOPICS for t in TEMPLATES]
        rng.shuffle(fill)
        added = 0
        for p in fill:
            if len(prompts) >= n:
                break
            if _norm(p) not in seen:
                seen.add(_norm(p))
                prompts.append(p)
                added += 1
        log.info("  teacher wrote too few usable prompts; filled %d from templates", added)
    rng.shuffle(prompts)
    return prompts[:n]


def make_prompts(run: Run, teacher: ModelServer, n_train: int, n_eval: int) -> None:
    """Writes eval prompts (held out) and training prompts. Appends to existing ones on top-up."""
    existing = [r["prompt"] for r in read_jsonl(run.prompts_path)]
    evals = [r["prompt"] for r in read_jsonl(run.eval_prompts_path)]
    exclude = {_norm(p) for p in existing + evals}
    exclude |= {_norm(r["prompt"]) for r in read_jsonl(run.user_examples_path)}
    need_eval = max(0, n_eval - len(evals))
    need_train = max(0, n_train - len(existing))
    if need_eval + need_train == 0:
        return
    log.info("Writing %d prompts ...", need_eval + need_train)
    new = write_prompts(teacher, need_eval + need_train, exclude, seed=42 + len(existing))
    if need_eval:
        write_jsonl(run.eval_prompts_path, [{"prompt": p} for p in evals + new[:need_eval]])
    write_jsonl(run.prompts_path, [{"prompt": p} for p in existing + new[need_eval:]])


def make_responses(run: Run, teacher: ModelServer, spec: dict) -> None:
    """Teacher answers every training prompt with the spec as system prompt. Resumable."""
    done = {r["prompt"] for r in read_jsonl(run.generated_path)}
    todo = [r["prompt"] for r in read_jsonl(run.prompts_path) if r["prompt"] not in done]
    if not todo:
        return
    log.info("Generating %d responses with the teacher ...", len(todo))
    sys_prompt = specmod.render(spec)
    lock = threading.Lock()
    count = [0]

    def save(i: int, text: str | None) -> None:
        with lock:
            if text:
                append_jsonl(run.generated_path, {"prompt": todo[i], "response": text})
            count[0] += 1
            event("progress", stage="responses", done=count[0], total=len(todo))
            if count[0] % 50 == 0 or count[0] == len(todo):
                log.info("  responses: %d/%d", count[0], len(todo))

    convs = [[{"role": "system", "content": sys_prompt}, {"role": "user", "content": p}] for p in todo]
    teacher.chat_many(convs, on_result=save, max_tokens=specmod.max_tokens(spec), temperature=0.7, seed=42)
