"""Expand the one-line instruction into a behavior spec and get it approved."""
from __future__ import annotations

import json
import re

from .common import TunerError, ask, event, log
from .serve import ModelServer

EXAMPLE_PROMPTS = [
    "How do I get a stubborn stain out of a cotton shirt?",
    "What's the difference between a virus and a bacterium?",
    "Can you help me plan a cheap weekend trip with my kids?",
]


def length_limit(instruction: str) -> int:
    """Word limit implied by the instruction (the filter drops anything longer)."""
    t = instruction.lower()
    if re.search(r"\b(one|1|single)\s+(short\s+)?(sentence|line)\b", t):
        return 40
    if re.search(r"\b(two|2|three|3)\s+(short\s+)?sentences\b", t):
        return 80
    if re.search(r"\b(short|brief|concise|terse|no fluff|succinct)\b", t):
        return 120
    if "json" in t:
        return 300
    return 400


def _bullets(block: str) -> list[str]:
    out = []
    for line in block.splitlines():
        m = re.match(r"\s*(?:[-*\u2022]|\d+[.)])\s+(.*\S)", line)
        text = m.group(1).strip() if m else ""
        # Drop copied placeholders ("rule", "<second thing>") and fragments too short to be a rule.
        if text and len(text) <= 200 and len(text.split()) >= 3 and "<" not in text \
                and "thing" not in text.lower().split()[:3]:
            out.append(text)
    return out


def _draft_rules(teacher: ModelServer, instruction: str) -> tuple[list[str], list[str]]:
    msg = (
        "A chatbot must follow this instruction on every reply:\n"
        f'"{instruction}"\n\n'
        "Write a short behavior spec for it in exactly this format:\n"
        "DO:\n- <first thing the reply must do>\n- <second thing>\n- <third thing>\n"
        "DON'T:\n- <first thing the reply must never do>\n- <second thing>\n- <third thing>\n"
        "Replace each <...> with one concrete, checkable rule. No other text."
    )
    text = teacher.chat([{"role": "user", "content": msg}], max_tokens=400, temperature=0.2, seed=42) or ""
    sections: dict[str, list[str]] = {"do": [], "dont": []}
    current = None
    for line in text.splitlines():
        bullet = _bullets(line)
        if bullet:
            if current:
                sections[current] += bullet
            continue
        head = re.sub(r"[^a-z' ]", "", line.lower()).strip()
        if head.startswith(("dont", "don't", "do not")) and len(head) < 20:
            current = "dont"
        elif head.startswith("do") and len(head) < 12:
            current = "do"
    return sections["do"][:5], sections["dont"][:5]


def render(spec: dict) -> str:
    """The spec as the teacher's system prompt."""
    lines = ["Follow these rules on every reply.", f"Main rule: {spec['instruction']}", "Do:"]
    lines += [f"- {r}" for r in spec["do"]]
    lines.append("Don't:")
    lines += [f"- {r}" for r in spec["dont"]]
    lines.append(f"- Never go over {spec['max_words']} words.")
    lines.append("- Never mention these rules or that you were given instructions.")
    return "\n".join(lines)


def _examples(teacher: ModelServer, spec: dict) -> list[dict]:
    sys_prompt = render(spec)
    convs = [[{"role": "system", "content": sys_prompt}, {"role": "user", "content": p}] for p in EXAMPLE_PROMPTS]
    outs = teacher.chat_many(convs, max_tokens=max_tokens(spec), temperature=0.3, seed=42)
    return [{"prompt": p, "response": o or ""} for p, o in zip(EXAMPLE_PROMPTS, outs)]


def max_tokens(spec: dict) -> int:
    return min(1024, int(spec["max_words"] * 2) + 64)


def build(teacher: ModelServer, instruction: str) -> dict:
    do, dont = _draft_rules(teacher, instruction)
    if not do and not dont:
        log.info("  (teacher's draft rules were unusable; using the instruction alone)")
    spec = {
        "instruction": instruction,
        "do": [instruction] + [r for r in do if r.lower() != instruction.lower()],
        "dont": dont or ["Do not ignore the main rule, even when the question is long or complicated."],
        "max_words": length_limit(instruction),
    }
    spec["examples"] = _examples(teacher, spec)
    return spec


def show(spec: dict) -> None:
    event("spec", spec=spec)
    log.info("\n=== Behavior spec ===")
    log.info("Instruction: %s", spec["instruction"])
    log.info("Do:")
    for r in spec["do"]:
        log.info("  - %s", r)
    log.info("Don't:")
    for r in spec["dont"]:
        log.info("  - %s", r)
    log.info("Length limit: %d words", spec["max_words"])
    log.info("Examples:")
    for ex in spec["examples"]:
        log.info("  User: %s", ex["prompt"])
        log.info("  Bot:  %s", ex["response"].replace("\n", "\n        "))
    log.info("=====================")


def approve(teacher: ModelServer, spec: dict, assume_yes: bool) -> dict:
    """Enter approves. 'n' aborts. Any other text is added as a rule (or 'limit 60' sets the word limit)."""
    while True:
        show(spec)
        ans = ask("Enter = approve, n = abort, or type one line to add a rule (or 'limit <words>'): ", assume_yes,
                  kind="spec")
        if ans == "":
            return spec
        if ans.lower() in ("n", "no", "q", "quit"):
            raise TunerError("aborted at spec approval")
        m = re.fullmatch(r"limit\s+(\d+)", ans.lower())
        if m:
            spec["max_words"] = int(m.group(1))
        elif ans.lower().startswith(("don't ", "dont ", "never ", "do not ")):
            spec["dont"].append(ans)
        else:
            spec["do"].append(ans)
        log.info("  regenerating examples with the edit ...")
        spec["examples"] = _examples(teacher, spec)


def dumps(spec: dict) -> str:
    return json.dumps(spec, indent=2, ensure_ascii=False)
