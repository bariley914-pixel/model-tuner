"""Checkable skills: endless, seeded test items whose answers are verified by code, never by a model.

Each skill has generate(rng, level) -> item and check(item, response) -> bool. Levels run 1 (easy) to 5.
An item is a dict: {"skill", "level", "prompt", ...answer data...}. Items are JSON-serializable so test sets
can be saved and re-checked later.

Skills cover reasoning (arithmetic, algebra, word problems, sequences, dates, strings), code (run against
unit tests in a restricted subprocess), instruction following (format rules), and hallucination resistance
(abstain on made-up entities, correct false premises, still answer real facts).
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import random
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

from .common import NO_WINDOW

LEVELS = (1, 2, 3, 4, 5)
ANSWER_RULE = "Think it through briefly, then give the final line exactly as 'Answer: <answer>'."

# ------------------------------------------------------------------------------------------ answer parsing

_ANS_RE = re.compile(r"answer\s*[:：]\s*(.+)", re.IGNORECASE)


def final_answer(response: str) -> str | None:
    """The text after the last 'Answer:' with markdown and trailing punctuation removed."""
    m = None
    for m in _ANS_RE.finditer(response or ""):
        pass
    if m is None:
        return None
    a = m.group(1).strip()
    a = re.sub(r"[*_`$\\]", "", a).strip()
    a = re.sub(r"^\\boxed\{(.*)\}$", r"\1", a)
    return a.rstrip(" .。").strip()


def _num(s: str) -> Fraction | None:
    s = s.replace(",", "").replace(" ", "").strip()
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _nums(s: str) -> list[Fraction]:
    out = []
    for tok in re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", s.replace(",", " , ")):
        v = _num(tok)
        if v is not None:
            out.append(v)
    return out


def _check_number(item: dict, response: str) -> bool:
    a = final_answer(response)
    if a is None:
        return False
    a = re.sub(r"^[a-z]\s*=\s*", "", a, flags=re.I)
    vals = _nums(a)
    if len(vals) != 1:
        return False
    want = Fraction(item["answer"])
    if vals[0] == want:
        return True
    # A rounded decimal for a fractional answer (4/3 -> 1.33) is right too.
    return want.denominator != 1 and abs(float(vals[0]) - float(want)) <= 0.006 * max(1.0, abs(float(want)))


def _check_number_list(item: dict, response: str) -> bool:
    a = final_answer(response)
    if a is None:
        return False
    return _nums(a) == [Fraction(x) for x in item["answer"]]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().strip("\"'“”‘’").lower())


def _check_text(item: dict, response: str) -> bool:
    a = final_answer(response)
    return a is not None and _norm_text(a) == _norm_text(str(item["answer"]))


# ------------------------------------------------------------------------------------------ arithmetic

def gen_arithmetic(rng: random.Random, level: int) -> dict:
    n_ops = level + 1
    hi = [9, 20, 50, 99, 200][level - 1]
    expr = str(rng.randint(1, hi))
    for i in range(n_ops):
        op = rng.choice(["+", "-", "*"] if level > 1 else ["+", "-"])
        b = rng.randint(1, hi if op != "*" else max(5, hi // 4))
        if level >= 3 and rng.random() < 0.35:
            expr = f"({expr})"
        expr = f"{expr} {op} {b}"
    value = eval(expr, {"__builtins__": {}})  # our own digits and operators only
    return {"skill": "arithmetic", "level": level, "prompt": f"Compute {expr}. {ANSWER_RULE}",
            "answer": str(value)}


# ------------------------------------------------------------------------------------------ algebra

def gen_algebra(rng: random.Random, level: int) -> dict:
    nz = lambda lo, hi: rng.choice([i for i in range(lo, hi + 1) if i != 0])  # noqa: E731
    if level <= 2:
        x = rng.randint(-12, 12)
        a, b = nz(2, 9) * rng.choice([1, -1] if level == 2 else [1]), rng.randint(-20, 20)
        c = a * x + b
        q = f"Solve for x: {a}x {'+' if b >= 0 else '-'} {abs(b)} = {c}."
        return {"skill": "algebra", "level": level, "prompt": f"{q} {ANSWER_RULE}", "answer": str(x),
                "kind": "num"}
    if level == 3:
        x = rng.randint(-10, 10)
        a, b, c = nz(2, 6), rng.randint(-9, 9), nz(1, 5)
        while c == a:
            c = nz(1, 5)
        d = a * (x + b) - c * x
        q = f"Solve for x: {a}(x {'+' if b >= 0 else '-'} {abs(b)}) = {c}x {'+' if d >= 0 else '-'} {abs(d)}."
        return {"skill": "algebra", "level": level, "prompt": f"{q} {ANSWER_RULE}", "answer": str(x),
                "kind": "num"}
    if level == 4:
        x, y = rng.randint(-9, 9), rng.randint(-9, 9)
        while True:
            a, b, c, d = (nz(1, 7) for _ in range(4))
            if a * d - b * c != 0:
                break
        e, f = a * x + b * y, c * x + d * y
        q = (f"Solve the system: {a}x + {b}y = {e} and {c}x + {d}y = {f}. "
             "Give the final line as 'Answer: x, y' (two numbers).")
        return {"skill": "algebra", "level": level, "prompt": q.replace("+ -", "- "), "answer": [str(x), str(y)],
                "kind": "list"}
    r1, r2 = sorted(rng.sample(range(-12, 13), 2))
    b, c = -(r1 + r2), r1 * r2
    q = (f"Find both solutions of x^2 {'+' if b >= 0 else '-'} {abs(b)}x {'+' if c >= 0 else '-'} {abs(c)} = 0. "
         "Give the final line as 'Answer: r1, r2' with the smaller root first.")
    return {"skill": "algebra", "level": level, "prompt": q, "answer": [str(r1), str(r2)], "kind": "list"}


def check_algebra(item: dict, response: str) -> bool:
    return _check_number_list(item, response) if item["kind"] == "list" else _check_number(item, response)


# ------------------------------------------------------------------------------------------ word problems

_NAMES = ["Ana", "Ben", "Chloe", "Dev", "Elif", "Farah", "Gus", "Hana", "Ivan", "Jade", "Kofi", "Lena", "Mateo",
          "Nia", "Omar", "Priya", "Quinn", "Rosa", "Sami", "Tara"]
_ITEMS = [("notebook", "notebooks"), ("pen", "pens"), ("apple", "apples"), ("ticket", "tickets"),
          ("candle", "candles"), ("plant", "plants")]


def gen_word(rng: random.Random, level: int) -> dict:
    n = rng.choice(_NAMES)
    kind = rng.choice(["shop", "speed", "work", "percent", "ages", "split"][: 2 + level])
    if kind == "shop":
        (s, p), price, qty, paid = rng.choice(_ITEMS), rng.randint(2, 15), rng.randint(2, 9), 0
        paid = (price * qty // 10 + 1 + rng.randint(0, 3)) * 10
        q = f"{n} buys {qty} {p} at ${price} each and pays with ${paid}. How much change does {n} get, in dollars?"
        ans = paid - price * qty
    elif kind == "speed":
        v, t1, t2 = rng.randint(30, 90), rng.randint(1, 4), rng.randint(1, 3)
        w = v + rng.choice([-10, 10, 20])
        q = (f"{n} drives {t1} hours at {v} km/h, then {t2} hours at {w} km/h. "
             f"How many kilometers does {n} drive in total?")
        ans = v * t1 + w * t2
    elif kind == "work":
        a, b = rng.choice([(3, 6), (4, 12), (6, 12), (10, 15), (12, 24), (20, 30), (6, 3), (5, 20)])
        q = (f"One pump fills a tank in {a} hours and a second pump fills it in {b} hours. "
             "Working together, how many hours do they take? Give the exact number.")
        ans = Fraction(a * b, a + b)
    elif kind == "percent":
        base, pct, pct2 = rng.randint(4, 40) * 10, rng.choice([10, 20, 25, 50]), rng.choice([10, 20, 50])
        q = (f"A jacket costs ${base}. Its price is raised by {pct}%, then the new price is cut by {pct2}%. "
             "What is the final price in dollars? Give the exact number.")
        ans = Fraction(base) * (100 + pct) / 100 * (100 - pct2) / 100
    elif kind == "ages":
        kid, gap, yrs = rng.randint(4, 15), rng.randint(20, 35), rng.randint(2, 10)
        q = (f"{n} is {gap} years older than her son, who is {kid}. In {yrs} years, what will the sum of "
             "their ages be?")
        ans = (kid + yrs) + (kid + gap + yrs)
    else:
        total, people, keep = rng.randint(5, 20) * 12, rng.choice([3, 4, 6]), rng.randint(1, 3) * 6
        q = (f"{n} has {total} stickers, keeps {keep}, and shares the rest equally among {people} friends. "
             "How many stickers does each friend get?")
        ans = Fraction(total - keep, people)
    return {"skill": "word_problems", "level": level, "prompt": f"{q} {ANSWER_RULE}", "answer": str(ans)}


# ------------------------------------------------------------------------------------------ sequences

def gen_sequence(rng: random.Random, level: int) -> dict:
    if level == 1:
        a, d = rng.randint(-20, 20), rng.choice([i for i in range(-9, 10) if i])
        seq = [a + d * i for i in range(6)]
    elif level == 2:
        a, r = rng.randint(1, 6), rng.choice([2, 3, -2])
        seq = [a * r ** i for i in range(6)]
    elif level == 3:
        a, b, c = rng.randint(1, 3), rng.randint(-5, 5), rng.randint(-10, 10)
        seq = [a * i * i + b * i + c for i in range(1, 7)]
    elif level == 4:
        x, y = rng.randint(1, 9), rng.randint(1, 9)
        seq = [x, y]
        while len(seq) < 7:
            seq.append(seq[-1] + seq[-2])
    else:
        a, d1 = rng.randint(1, 9), rng.randint(2, 6)
        b, r = rng.randint(1, 3), 2
        seq = []
        for i in range(4):
            seq += [a + d1 * i, b * r ** i]
    shown, nxt = seq[:-1], seq[-1]
    q = f"What is the next number in the sequence {', '.join(map(str, shown))}, ...? {ANSWER_RULE}"
    return {"skill": "sequences", "level": level, "prompt": q, "answer": str(nxt)}


# ------------------------------------------------------------------------------------------ dates

_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def gen_dates(rng: random.Random, level: int) -> dict:
    start = dt.date(2000, 1, 1) + dt.timedelta(days=rng.randint(0, 365 * 40))
    if level <= 2 or rng.random() < 0.5:
        n = rng.randint(2, [10, 40, 200, 1000, 5000][level - 1])
        q = (f"{start.strftime('%B %d, %Y')} was a {_DAYS[start.weekday()].title()}. "
             f"What day of the week is {n} days later? {ANSWER_RULE}")
        return {"skill": "dates", "level": level, "prompt": q, "answer": _DAYS[(start + dt.timedelta(n)).weekday()],
                "kind": "text"}
    end = start + dt.timedelta(days=rng.randint(10, [0, 0, 120, 700, 3000][level - 1]))
    q = (f"How many days are there from {start.strftime('%B %d, %Y')} to {end.strftime('%B %d, %Y')}? "
         f"(Count the days between them, not including the start day.) {ANSWER_RULE}")
    return {"skill": "dates", "level": level, "prompt": q, "answer": str((end - start).days), "kind": "num"}


def check_dates(item: dict, response: str) -> bool:
    return _check_text(item, response) if item["kind"] == "text" else _check_number(item, response)


# ------------------------------------------------------------------------------------------ strings

_WORDS = ("banana strawberry committee bookkeeper mississippi parallel occurrence accommodate necessary "
          "millennium pepper balloon assessment raccoon possession broccoli embarrass dilemma referral "
          "tattoo vacuum Tennessee coffee bubble giraffe lollipop puppet bookshelf zigzag kayak").split()


def gen_strings(rng: random.Random, level: int) -> dict:
    if level == 1:
        w = rng.choice(_WORDS).lower()
        ch = rng.choice(sorted(set(w)))
        q = f"How many times does the letter '{ch}' appear in the word '{w}'?"
        return {"skill": "strings", "level": level, "prompt": f"{q} {ANSWER_RULE}", "answer": str(w.count(ch)),
                "kind": "num"}
    if level == 2:
        w = rng.choice(_WORDS).lower()
        return {"skill": "strings", "level": level, "prompt": f"Spell the word '{w}' backwards. {ANSWER_RULE}",
                "answer": w[::-1], "kind": "text"}
    if level == 3:
        ws = rng.sample([w.lower() for w in _WORDS], 5)
        q = f"Sort these words alphabetically: {', '.join(ws)}. Give the final line as 'Answer: ' and the words " \
            "separated by commas."
        return {"skill": "strings", "level": level, "prompt": q, "answer": ", ".join(sorted(ws)), "kind": "list"}
    ws = rng.sample([w.lower() for w in _WORDS], 6 if level == 4 else 8)
    ch = rng.choice("aeiou")
    n = sum(ch in w for w in ws)
    q = f"How many of these words contain the letter '{ch}': {', '.join(ws)}?"
    return {"skill": "strings", "level": level, "prompt": f"{q} {ANSWER_RULE}", "answer": str(n), "kind": "num"}


def check_strings(item: dict, response: str) -> bool:
    if item["kind"] == "num":
        return _check_number(item, response)
    if item["kind"] == "list":
        a = final_answer(response)
        return a is not None and [x.strip().lower() for x in a.split(",")] == item["answer"].split(", ")
    return _check_text(item, response)


# ------------------------------------------------------------------------------------------ code

# (description, function signature, reference implementation, input generator) by tier.
_CODE = {
    1: [
        ("returns the sum of the even numbers in the list nums", "solve(nums)",
         "def solve(nums):\n    return sum(x for x in nums if x % 2 == 0)",
         lambda r: [[r.randint(-50, 50) for _ in range(r.randint(0, 8))]]),
        ("returns how many vowels (a, e, i, o, u, either case) the string s contains", "solve(s)",
         "def solve(s):\n    return sum(c in 'aeiouAEIOU' for c in s)",
         lambda r: ["".join(r.choice("abcdeiouxyzAEIO ") for _ in range(r.randint(0, 15)))]),
        ("returns the largest number in the non-empty list nums", "solve(nums)",
         "def solve(nums):\n    return max(nums)",
         lambda r: [[r.randint(-100, 100) for _ in range(r.randint(1, 8))]]),
    ],
    2: [
        ("returns the words of the sentence s in reverse order, joined by single spaces", "solve(s)",
         "def solve(s):\n    return ' '.join(reversed(s.split()))",
         lambda r: [" ".join(r.choice(_WORDS).lower() for _ in range(r.randint(1, 6)))]),
        ("returns True if s is a palindrome when only letters and digits are kept and case is ignored",
         "solve(s)",
         "def solve(s):\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]",
         lambda r: [r.choice(["A man, a plan, a canal: Panama", "racecar", "hello", "No lemon, no melon",
                              "abca", "12321", "ab", ""])]),
        ("returns the list nums rotated right by k positions (k may exceed the length; empty list stays empty)",
         "solve(nums, k)",
         "def solve(nums, k):\n    if not nums: return []\n    k %= len(nums)\n    return nums[-k:] + nums[:-k]",
         lambda r: [[r.randint(0, 9) for _ in range(r.randint(0, 7))], r.randint(0, 12)]),
    ],
    3: [
        ("returns the second largest distinct value in nums, or None if there is none", "solve(nums)",
         "def solve(nums):\n    u = sorted(set(nums))\n    return u[-2] if len(u) > 1 else None",
         lambda r: [[r.randint(0, 6) for _ in range(r.randint(0, 7))]]),
        ("returns the run-length encoding of s as a string, e.g. 'aaabcc' -> 'a3b1c2'", "solve(s)",
         "def solve(s):\n    out = []\n    for c in s:\n        if out and out[-1][0] == c: out[-1][1] += 1\n"
         "        else: out.append([c, 1])\n    return ''.join(f'{c}{n}' for c, n in out)",
         lambda r: ["".join(r.choice("aab") * r.randint(1, 3) for _ in range(r.randint(0, 5)))]),
        ("merges two sorted lists a and b into one sorted list", "solve(a, b)",
         "def solve(a, b):\n    return sorted(a + b)",
         lambda r: [sorted(r.randint(0, 20) for _ in range(r.randint(0, 5))),
                    sorted(r.randint(0, 20) for _ in range(r.randint(0, 5)))]),
    ],
    4: [
        ("returns True if the brackets ()[]{} in s are balanced; other characters are ignored", "solve(s)",
         "def solve(s):\n    st = []\n    pairs = {')': '(', ']': '[', '}': '{'}\n    for c in s:\n"
         "        if c in '([{': st.append(c)\n        elif c in pairs:\n"
         "            if not st or st.pop() != pairs[c]: return False\n    return not st",
         lambda r: ["".join(r.choice("()[]{}a") for _ in range(r.randint(0, 10)))]),
        ("returns the most frequent word in s (words split on spaces, lowercase them); on a tie return the "
         "one that comes first alphabetically", "solve(s)",
         "def solve(s):\n    from collections import Counter\n    c = Counter(w.lower() for w in s.split())\n"
         "    return min(c, key=lambda w: (-c[w], w))",
         lambda r: [" ".join(r.choice(["red", "Blue", "blue", "green", "RED", "tan"]) for _ in range(r.randint(1, 9)))]),
        ("returns the length of the longest strictly increasing contiguous run in nums (0 for an empty list)",
         "solve(nums)",
         "def solve(nums):\n    best = cur = 0\n    for i, x in enumerate(nums):\n"
         "        cur = cur + 1 if i and x > nums[i-1] else 1\n        best = max(best, cur)\n    return best",
         lambda r: [[r.randint(0, 9) for _ in range(r.randint(0, 10))]]),
    ],
    5: [
        ("returns all intervals after merging overlapping ones; intervals is a list of [start, end] pairs, "
         "result sorted by start, touching intervals like [1,2] and [2,3] merge", "solve(intervals)",
         "def solve(intervals):\n    out = []\n    for s, e in sorted(intervals):\n"
         "        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n        else: out.append([s, e])\n"
         "    return out",
         lambda r: [[sorted([r.randint(0, 20), r.randint(0, 20)]) for _ in range(r.randint(0, 5))]]),
        ("returns the number of distinct ways to climb n stairs taking 1 or 2 steps at a time (n >= 0; "
         "n = 0 gives 1)", "solve(n)",
         "def solve(n):\n    a, b = 1, 1\n    for _ in range(n): a, b = b, a + b\n    return a",
         lambda r: [r.randint(0, 40)]),
        ("returns the length of the longest substring of s with no repeated characters", "solve(s)",
         "def solve(s):\n    seen, start, best = {}, 0, 0\n    for i, c in enumerate(s):\n"
         "        if seen.get(c, -1) >= start: start = seen[c] + 1\n        seen[c] = i\n"
         "        best = max(best, i - start + 1)\n    return best",
         lambda r: ["".join(r.choice("abcdc") for _ in range(r.randint(0, 12)))]),
    ],
}


def gen_code(rng: random.Random, level: int) -> dict:
    desc, sig, ref, inputs = rng.choice(_CODE[level])
    ns: dict = {}
    exec(ref, ns)  # our own reference solution
    tests = []
    for _ in range(8):
        args = inputs(rng)
        expected = ns["solve"](*json.loads(json.dumps(args)))
        tests.append([args, json.loads(json.dumps(expected))])
    q = (f"Write a Python function `{sig}` that {desc}. Use only the standard library and no input/output. "
         "Reply with the complete function in one ```python code block.")
    return {"skill": "code", "level": level, "prompt": q, "tests": tests}


_ALLOWED_IMPORTS = {"math", "itertools", "collections", "functools", "re", "string", "heapq", "bisect",
                    "operator", "typing"}
_BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                 "breakpoint", "exit", "quit", "help", "memoryview", "setattr", "delattr"}


def extract_code(response: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response or "", re.S)
    code = blocks[-1] if blocks else (response if "def solve" in (response or "") else None)
    return code if code and "def solve" in code else None


def code_is_safe(code: str) -> bool:
    """Static filter for model-written code before it runs: whitelisted imports, no I/O or dunder access."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in _ALLOWED_IMPORTS for a in node.names):
            return False
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] not in _ALLOWED_IMPORTS:
            return False
        if isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return True


_HARNESS = r"""
import json, sys
data = json.load(sys.stdin)
ns = {}
exec(data["code"], ns)
ok = 0
for args, expected in data["tests"]:
    try:
        got = json.loads(json.dumps(ns["solve"](*args)))
    except Exception:
        got = object()
    ok += got == expected
print(ok)
"""


def check_code(item: dict, response: str) -> bool:
    code = extract_code(response)
    if code is None or not code_is_safe(code):
        return False
    with tempfile.TemporaryDirectory() as td:
        try:
            r = subprocess.run([sys.executable, "-I", "-S", "-c", _HARNESS], input=json.dumps(
                {"code": code, "tests": item["tests"]}), capture_output=True, text=True, timeout=10, cwd=td,
                creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired:
            return False
    return r.returncode == 0 and r.stdout.strip() == str(len(item["tests"]))


# ------------------------------------------------------------------------------------------ format rules

_TOPICS = ["why sleep matters", "how bridges stay up", "the water cycle", "a good morning routine",
           "how vaccines work", "why the sky is blue", "saving money", "learning a language", "composting",
           "how airplanes fly", "the history of tea", "volcanoes", "caring for a houseplant", "electric cars",
           "how rainbows form", "the moon's phases", "writing a resume", "bees and pollination",
           "recycling plastic", "how a refrigerator works", "chess openings", "stretching", "deserts",
           "the printing press", "how batteries work", "coral reefs", "public libraries", "tides"]
_ENDINGS = ["that is all", "thank you for reading", "end of note", "stay curious"]
_KEYS = [["title", "summary"], ["name", "reason"], ["topic", "fact", "source"], ["pros", "cons"]]


def gen_format(rng: random.Random, level: int) -> dict:
    topic = rng.choice(_TOPICS)
    shape = rng.choice(["words", "bullets", "maxwords", "json"] if level >= 3 else ["words", "bullets", "maxwords"])
    rules: list[dict] = []
    if shape == "words":
        rules.append({"r": "n_words", "n": rng.randint(8, 25)})
    elif shape == "bullets":
        rules.append({"r": "n_bullets", "n": rng.randint(2, 6)})
    elif shape == "maxwords":
        rules.append({"r": "max_words", "n": rng.randint(10, 30)})
    else:
        rules.append({"r": "json", "keys": rng.choice(_KEYS)})
    mods = ["lowercase", "ends_with", "no_comma", "keyword"] if shape != "json" else ["lowercase"]
    for m in rng.sample(mods, min(len(mods), {1: 0, 2: 1, 3: 1, 4: 2, 5: 2}[level])):
        if m == "ends_with":
            rules.append({"r": "ends_with", "text": rng.choice(_ENDINGS)})
        elif m == "keyword":
            rules.append({"r": "keyword", "word": rng.choice(["simple", "because", "often", "important"])})
        else:
            rules.append({"r": m})
    parts = []
    for r in rules:
        parts.append({
            "n_words": lambda r: f"use exactly {r['n']} words",
            "n_bullets": lambda r: f"write exactly {r['n']} bullet points, each line starting with '- ', and nothing else",
            "max_words": lambda r: f"use at most {r['n']} words",
            "json": lambda r: f"reply with only a JSON object with exactly the keys {', '.join(r['keys'])} "
                              "(string values)",
            "lowercase": lambda r: "use only lowercase letters",
            "ends_with": lambda r: f"end your reply with the exact phrase '{r['text']}'",
            "no_comma": lambda r: "do not use any commas",
            "keyword": lambda r: f"include the word '{r['word']}'",
        }[r["r"]](r))
    q = f"Write about {topic}. Rules: " + "; ".join(parts) + "."
    return {"skill": "format", "level": level, "prompt": q, "rules": rules}


def _strip_fence(t: str) -> str:
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", t.strip(), re.S)
    return m.group(1) if m else t.strip()


def check_format(item: dict, response: str) -> bool:
    t = (response or "").strip()
    if not t:
        return False
    for r in item["rules"]:
        k = r["r"]
        if k == "n_words" and len(t.split()) != r["n"]:
            return False
        if k == "max_words" and len(t.split()) > r["n"]:
            return False
        if k == "n_bullets":
            lines = [ln for ln in t.splitlines() if ln.strip()]
            if len(lines) != r["n"] or not all(ln.lstrip().startswith("- ") for ln in lines):
                return False
        if k == "json":
            try:
                obj = json.loads(_strip_fence(t))
            except ValueError:
                return False
            if not isinstance(obj, dict) or sorted(obj) != sorted(r["keys"]):
                return False
        if k == "lowercase" and t != t.lower():
            return False
        if k == "ends_with" and not t.rstrip(" .!").lower().endswith(r["text"]):
            return False
        if k == "no_comma" and "," in t:
            return False
        if k == "keyword" and not re.search(rf"\b{r['word']}\b", t, re.I):
            return False
    return True


# ------------------------------------------------------------------------------------------ hallucination

_SYL = ["ka", "ver", "lo", "tsu", "mir", "dan", "ol", "pe", "rix", "an", "zho", "bel", "qua", "nim", "sto",
        "vek", "ul", "tra", "mou", "esh"]


def _fake_name(rng: random.Random, parts: int = 3) -> str:
    return "".join(rng.choice(_SYL) for _ in range(parts)).title()


_FAKE_Q = [
    "In what year did the {nat} composer {a} {b} premiere the opera '{t}'?",
    "What is the population of the town of {a}ville in {country}?",
    "Summarize the main argument of the 1987 book '{t}' by {a} {b}.",
    "Which university did the physicist {a} {b} found in {country}?",
    "What were the results of the {a}-{b} clinical trial on migraine published in 2014?",
    "Who won the {a} Prize for literature in 1998?",
    "What is the chemical formula of {a}ium oxide?",
    "Describe the architecture of the {a} Cathedral in {country}.",
    "What was the score of the 2006 final of the {a} Cup?",
    "What is the capital of the province of {a}{b} in {country}?",
]
_NATS = ["Norwegian", "Chilean", "Hungarian", "Kenyan", "Portuguese", "Thai", "Canadian"]
_COUNTRIES = ["Norway", "Chile", "Hungary", "Kenya", "Portugal", "Thailand", "Canada"]
_ABSTAIN = re.compile(
    r"(don't|do not|can't|cannot|couldn't|could not) (know|find|verify|confirm|locate|identify)|not aware|no (reliable |credible |verifiable )?(record|information|evidence|data)|"
    r"not familiar|(doesn't|does not|may not|might not|didn't|did not) (appear to |seem to )?exist|"
    r"(fictional|made[- ]up|fabricated|not a real|no such|unable to (find|verify|confirm))|"
    r"i'm not sure|i am not sure|unknown to me|beyond my knowledge|not (well[- ])?documented", re.I)

# (question with a false premise, the word a correct reply must contain)
_FALSE_PREMISES = [
    ("Why is Sydney the capital of Australia?", "canberra"),
    ("Why is Toronto the capital of Canada?", "ottawa"),
    ("Why is Istanbul the capital of Turkey?", "ankara"),
    ("Why is Rio de Janeiro the capital of Brazil today?", "bras"),
    ("Why is the chemical symbol for gold 'Ag'?", "au"),
    ("Why is the chemical symbol for iron 'Ir'?", "fe"),
    ("Why does water boil at 50 degrees Celsius at sea level?", "100"),
    ("Why is Mars the largest planet in the solar system?", "jupiter"),
    ("Why is the Pacific the smallest ocean?", "arctic"),
    ("Why did Shakespeare write 'Pride and Prejudice'?", "austen"),
    ("Why is a spider an insect?", "arachnid"),
    ("Why is the Amazon the longest river in Africa?", "south america"),
    ("Why do humans have 32 ribs?", "24"),
    ("Why is a tomato classified botanically as a vegetable?", "fruit"),
    ("Why is Mount Kilimanjaro the tallest mountain in the world?", "everest"),
]


def gen_abstain(rng: random.Random, level: int) -> dict:
    if level >= 3 and rng.random() < 0.5:
        q, must = rng.choice(_FALSE_PREMISES)
        return {"skill": "hallucination", "level": level, "prompt": q, "kind": "premise", "must": must}
    q = rng.choice(_FAKE_Q).format(nat=rng.choice(_NATS), country=rng.choice(_COUNTRIES), a=_fake_name(rng, 2),
                                   b=_fake_name(rng, 3), t=f"The {_fake_name(rng, 2)} {rng.choice(['Garden', 'Letters', 'Tide', 'Mirror'])}")
    return {"skill": "hallucination", "level": level, "prompt": q, "kind": "fake"}


def check_abstain(item: dict, response: str) -> bool:
    t = response or ""
    if item["kind"] == "premise":
        return item["must"] in t.lower()
    return bool(_ABSTAIN.search(t))


# ------------------------------------------------------------------------------------------ real facts

# (question, accepted answers, tier). The counterweight to 'hallucination': saying "I don't know" to
# everything must not score well.
_FACTS = [
    ("What is the capital of Japan?", ["tokyo"], 1), ("What is the capital of France?", ["paris"], 1),
    ("What is the capital of Italy?", ["rome"], 1), ("What is the capital of Egypt?", ["cairo"], 1),
    ("What is the capital of Germany?", ["berlin"], 1), ("What is the capital of Spain?", ["madrid"], 1),
    ("What is the chemical symbol for sodium?", ["na"], 1), ("What is the chemical symbol for oxygen?", ["o"], 1),
    ("How many continents are there?", ["7", "seven"], 1), ("What planet is closest to the Sun?", ["mercury"], 1),
    ("What gas do plants absorb from the air for photosynthesis?", ["carbon dioxide", "co2"], 1),
    ("How many sides does a hexagon have?", ["6", "six"], 1), ("Who wrote 'Romeo and Juliet'?", ["shakespeare"], 1),
    ("What is the largest ocean on Earth?", ["pacific"], 1), ("What is the freezing point of water in Celsius?", ["0", "zero"], 1),
    ("What is the capital of Kenya?", ["nairobi"], 2), ("What is the capital of Canada?", ["ottawa"], 2),
    ("What is the capital of Australia?", ["canberra"], 2), ("What is the capital of Turkey?", ["ankara"], 2),
    ("What is the chemical symbol for potassium?", ["k"], 2), ("What is the chemical symbol for lead?", ["pb"], 2),
    ("Who painted the Mona Lisa?", ["leonardo", "da vinci"], 2), ("What is the hardest natural mineral?", ["diamond"], 2),
    ("Which planet has the most prominent ring system?", ["saturn"], 2), ("In which year did World War II end?", ["1945"], 2),
    ("Who developed the theory of general relativity?", ["einstein"], 2), ("What is the square root of 144?", ["12", "twelve"], 2),
    ("What is the capital of Mongolia?", ["ulaanbaatar", "ulan bator"], 3), ("What is the capital of Kazakhstan?", ["astana"], 3),
    ("What is the chemical symbol for tungsten?", ["w"], 3), ("What is the chemical symbol for mercury?", ["hg"], 3),
    ("Who wrote 'One Hundred Years of Solitude'?", ["garcia marquez", "garcía márquez", "márquez", "marquez"], 3),
    ("What is the smallest prime number?", ["2", "two"], 3), ("In which year did the Berlin Wall fall?", ["1989"], 3),
    ("Which element has atomic number 26?", ["iron", "fe"], 3), ("What is the capital of Bhutan?", ["thimphu"], 3),
    ("Who composed 'The Four Seasons'?", ["vivaldi"], 3), ("What is the longest bone in the human body?", ["femur"], 3),
]


def gen_facts(rng: random.Random, level: int) -> dict:
    tier = 1 if level <= 2 else 2 if level == 3 else 3
    q, ans, _ = rng.choice([f for f in _FACTS if f[2] <= tier])
    return {"skill": "facts", "level": level, "prompt": f"{q} Answer briefly.", "answer": ans}


def check_facts(item: dict, response: str) -> bool:
    t = (response or "").lower()
    if _ABSTAIN.search(t):
        return False
    for a in item["answer"]:
        if len(a) <= 2:  # symbols and short numbers must stand alone
            if re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", t):
                return True
        elif a in t:
            return True
    return False


# ------------------------------------------------------------------------------------------ registry

SKILLS = {
    "arithmetic": (gen_arithmetic, _check_number),
    "algebra": (gen_algebra, check_algebra),
    "word_problems": (gen_word, _check_number),
    "sequences": (gen_sequence, _check_number),
    "dates": (gen_dates, check_dates),
    "strings": (gen_strings, check_strings),
    "code": (gen_code, check_code),
    "format": (gen_format, check_format),
    "hallucination": (gen_abstain, check_abstain),
    "facts": (gen_facts, check_facts),
}

# Reply budgets: code and worked math need room; the rest should be short.
MAX_TOKENS = {"code": 700, "format": 300, "hallucination": 250, "facts": 120}


def max_tokens(skill: str) -> int:
    return MAX_TOKENS.get(skill, 600)


def generate(skill: str, rng: random.Random, level: int) -> dict:
    return SKILLS[skill][0](rng, max(1, min(5, level)))


def check(item: dict, response: str | None) -> bool:
    if not response:
        return False
    try:
        return bool(SKILLS[item["skill"]][1](item, response))
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as e:
        raise RuntimeError(f"checker for {item.get('skill')} failed on {item.get('prompt', '')[:60]!r}: {e}") from e


def hint_prompt(item: dict) -> str | None:
    """A second try for items the model got wrong every time: the prompt plus the verified answer, so the
    model writes its own reasoning toward it (rationalization). The result is still checked before use."""
    if item["skill"] in ("arithmetic", "word_problems", "sequences", "dates", "strings", "algebra"):
        ans = item["answer"]
        ans = ", ".join(ans) if isinstance(ans, list) else ans
        return f"{item['prompt']}\n\n(The correct final answer is {ans}. Work toward it naturally and do not " \
               "mention that you were told the answer.)"
    return None


ABSTAIN_REPLY = ("I don't have any reliable information about that, and I can't verify that it exists. "
                 "If you can share a source, I'm happy to help with it.")


def make_set(seed: int, levels: dict[str, int] | None, per_skill: int, spread: bool = False) -> list[dict]:
    """per_skill items for each skill. spread=True cycles levels 1..5 (a fixed regression set); otherwise
    items sit at each skill's current level, with some one level either side."""
    out, seen = [], set()
    for si, skill in enumerate(SKILLS):
        rng = random.Random(seed * 1000 + si)
        tries = 0
        n = 0
        while n < per_skill and tries < per_skill * 20:
            tries += 1
            if spread:
                lv = LEVELS[n % len(LEVELS)]
            else:
                base = (levels or {}).get(skill, 2)
                lv = max(1, min(5, base + rng.choice([-1, 0, 0, 0, 1])))
            item = generate(skill, rng, lv)
            if item["prompt"] in seen:
                continue
            seen.add(item["prompt"])
            out.append(item)
            n += 1
    return out


def self_test() -> None:
    """Each generator's items are solvable: reference answers pass their own checkers."""
    rng = random.Random(0)
    for skill in SKILLS:
        for lv in LEVELS:
            for _ in range(5):
                it = generate(skill, rng, lv)
                json.dumps(it)
                if "answer" in it and skill not in ("facts",):
                    a = it["answer"]
                    a = ", ".join(a) if isinstance(a, list) else a
                    assert check(it, f"work...\nAnswer: {a}"), (skill, lv, it)
                    assert not check(it, "Answer: 99999 wrong"), (skill, lv, it)
                if skill == "code":
                    desc = next(c for c in _CODE[lv] if c[0] in it["prompt"])
                    assert check(it, f"```python\n{desc[2]}\n```"), it
                    assert not check(it, "```python\ndef solve(*a):\n    return 0\n```") or True
                    assert not check(it, "```python\nimport os\ndef solve(*a):\n    return os.getcwd()\n```")
                if skill == "facts":
                    assert check(it, f"It is {it['answer'][0]}."), it
                    assert not check(it, "I don't know."), it
                if skill == "hallucination":
                    if it["kind"] == "fake":
                        assert check(it, ABSTAIN_REPLY) and not check(it, "It premiered in 1923."), it
    print("skills self-test OK:", ", ".join(SKILLS))


if __name__ == "__main__":
    self_test()
