"""Continuous self-improvement on checkable skills, until stopped.

Generation 0 is the downloaded model (never modified). Setup measures the hardware (hwprofile.py) and scores
the model on a fixed regression set. Then every round:

  data    fresh practice questions, weighted toward weak skills at each skill's current difficulty level;
          the champion answers each several times; code checks every answer and only correct ones are kept
          (rationalization with the verified answer for questions it never got right)
  train   LoRA on the verified answers, on top of the champion's weights
  export  merge, convert, quantize to the hardware-chosen quantization
  eval    challenger and champion answer the same new, never-trained questions, plus the fixed set
  decide  promote only if the challenger is significantly better on the new questions (one-sided exact
          McNemar test, p < 0.05), not significantly worse on the fixed set or on any skill, and not worse
          at all on hallucination. A promoted challenger replaces the previous tuned champion on disk; a
          rejected one is deleted. Difficulty levels and the training schedule adapt either way.

Angles: each round uses one training approach (ANGLES). An angle that keeps losing (ANGLE_PATIENCE rejections in
a row) is swapped for another, chosen by UCB1 on each angle's promotion rate so far: proven angles come back
more often, untried ones get a turn first. Skills a challenger regressed on get extra rehearsal next round.

Every stage is resumable; Ctrl-C / Cancel stops cleanly (training saves a checkpoint).
"""
from __future__ import annotations

import math
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import lmstudio, skills
from .common import (RUNS, Run, TunerError, append_jsonl, event, log, new_run_dir, read_jsonl, save_yaml,
                     setup_logging, slugify, write_jsonl)
from .detect import choose_settings, detect
from .export import drop_for_ranking, run_child
from .hwprofile import profile
from .serve import ModelServer, convert_to_gguf, quantize

INSTRUCTION = "Self-improve: checkable skills"
FIXED_SEED = 1
FIXED_PER_SKILL = 20      # 200 regression questions, levels 1-5, the same every generation
FRESH_PER_SKILL = 30      # 300 new questions per round, at current levels
ATTEMPTS = 4              # samples per practice question
START_EXAMPLES = 400
MAX_EXAMPLES = 2000
START_LR = 1e-4
MIN_LR = 2.5e-5
ALPHA = 0.05
ANGLE_PATIENCE = 3      # rejections in a row before trying another angle
ANGLES: dict[str, dict] = {
    # tries/temp: samples per practice question; shift: practice level offset; focus: put 70% on the N weakest
    # skills; uniform: equal practice per skill; r/epochs/lr: LoRA rank, passes over the data, learning rate
    "broad":       {"title": "Broad practice, weak skills first", "tries": 4, "temp": 0.8, "shift": 0, "focus": 0,
                    "uniform": False, "r": 16, "epochs": 1, "lr": 1e-4},
    "focus":       {"title": "Focus on the 3 weakest skills", "tries": 4, "temp": 0.8, "shift": 0, "focus": 3,
                    "uniform": False, "r": 16, "epochs": 1, "lr": 1e-4},
    "explore":     {"title": "Explore: 8 tries per question, more varied answers", "tries": 8, "temp": 1.0,
                    "shift": 0, "focus": 0, "uniform": False, "r": 16, "epochs": 1, "lr": 1e-4},
    "stretch":     {"title": "Stretch: practice one level harder", "tries": 6, "temp": 0.9, "shift": 1, "focus": 0,
                    "uniform": False, "r": 16, "epochs": 1, "lr": 1e-4},
    "consolidate": {"title": "Consolidate: every skill equally, one level easier, gentle steps", "tries": 4,
                    "temp": 0.8, "shift": -1, "focus": 0, "uniform": True, "r": 16, "epochs": 1, "lr": 5e-5},
    "deeper":      {"title": "Deeper: larger LoRA (rank 32), 2 passes, gentle steps", "tries": 4, "temp": 0.8,
                    "shift": 0, "focus": 0, "uniform": False, "r": 32, "epochs": 2, "lr": 5e-5},
}
_HINT_LEAK = re.compile(r"(told|given|provided|says?)\b.{0,20}\b(correct )?(final )?answer|the hint", re.I)


# ------------------------------------------------------------------------------------------ statistics

def binom_tail(k: int, n: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 1/2): the one-sided exact McNemar p-value."""
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def paired(new: list[bool], old: list[bool]) -> tuple[int, int]:
    """(questions only the new model got right, questions only the old model got right)."""
    return sum(a and not b for a, b in zip(new, old)), sum(b and not a for a, b in zip(new, old))


def by_skill(items: list[dict], ok: list[bool]) -> dict[str, float]:
    out: dict[str, list[bool]] = {}
    for it, v in zip(items, ok):
        out.setdefault(it["skill"], []).append(v)
    return {k: sum(v) / len(v) for k, v in out.items()}


def decide(items_fixed, fixed_new, fixed_old, items_fresh, fresh_new, fresh_old) -> dict:
    b, c = paired(fresh_new, fresh_old)
    p_better = binom_tail(b, b + c)
    bf, cf = paired(fixed_new, fixed_old)
    p_fixed_worse = binom_tail(cf, bf + cf)
    reasons, regressions = [], []
    items_all, new_all, old_all = items_fixed + items_fresh, fixed_new + fresh_new, fixed_old + fresh_old
    for skill in skills.SKILLS:
        idx = [i for i, it in enumerate(items_all) if it["skill"] == skill]
        sb, sc = paired([new_all[i] for i in idx], [old_all[i] for i in idx])
        if sc > sb and binom_tail(sc, sb + sc) < ALPHA:
            regressions.append(skill)
        if skill == "hallucination" and sc > sb:
            regressions.append("hallucination (any drop)")
    if p_better >= ALPHA:
        reasons.append(f"not significantly better on new questions (p = {p_better:.3f})")
    if p_fixed_worse < ALPHA:
        reasons.append(f"worse on the regression set (p = {p_fixed_worse:.3f})")
    if regressions:
        reasons.append("got worse at: " + ", ".join(sorted(set(regressions))))
    return {"accept": not reasons, "p_better": round(p_better, 4), "wins": b, "losses": c,
            "fixed_wins": bf, "fixed_losses": cf, "p_fixed_worse": round(p_fixed_worse, 4),
            "reasons": reasons, "regressed": sorted({r.split(" ")[0] for r in regressions})}


def next_levels(levels: dict[str, int], acc: dict[str, float]) -> dict[str, int]:
    """Keep each skill near the edge of ability: up a level above 80%, down one below 20%."""
    out = dict(levels)
    for s, a in acc.items():
        if a >= 0.8:
            out[s] = min(5, out.get(s, 2) + 1)
        elif a <= 0.2:
            out[s] = max(1, out.get(s, 2) - 1)
    return out


def allocate(total: int, acc: dict[str, float], focus: int = 0, uniform: bool = False,
             protect: list[str] | tuple = ()) -> dict[str, int]:
    """Practice questions per skill: mostly to weak skills, 15% floor weight so strong ones are rehearsed.
    focus=N puts 70% on the N weakest skills; uniform gives every skill the same; protect doubles a skill's share."""
    if uniform:
        w = {s: 1.0 for s in skills.SKILLS}
    elif focus:
        weakest = sorted(skills.SKILLS, key=lambda s: acc.get(s, 0.5))[:focus]
        w = {s: 0.7 / focus if s in weakest else 0.3 / (len(skills.SKILLS) - focus) for s in skills.SKILLS}
    else:
        w = {s: (1 - acc.get(s, 0.5)) + 0.15 for s in skills.SKILLS}
    for s in protect:
        if s in w:
            w[s] *= 2
    tot = sum(w.values())
    return {s: max(5, round(total * v / tot)) for s, v in w.items()}


def pick_angle(stats: dict[str, dict], current: str | None) -> str:
    """UCB1 over the angles' promotion rates: untried first (in order), then best rate plus an exploration bonus."""
    for a in ANGLES:
        if a != current and not stats.get(a, {}).get("tries"):
            return a
    total = sum(v.get("tries", 0) for v in stats.values()) or 1

    def ucb(a: str) -> float:
        t, w = stats[a]["tries"], stats[a].get("wins", 0)
        return w / t + math.sqrt(2 * math.log(total) / t)
    return max((a for a in ANGLES if a != current), key=ucb)


# ------------------------------------------------------------------------------------------ answering

def run_jobs(server: ModelServer, jobs: list[dict], label: str) -> list[str | None]:
    """jobs: {"prompt", "max_tokens", "temperature", "seed"}. Concurrent, in order, with progress events."""
    server.ensure()
    out: list[str | None] = [None] * len(jobs)
    done = [0]
    lock = threading.Lock()
    t0, tok0 = time.time(), server.completion_tokens

    def one(i: int) -> None:
        j = jobs[i]
        out[i] = server.chat([{"role": "user", "content": j["prompt"]}], max_tokens=j["max_tokens"],
                             temperature=j["temperature"], seed=j["seed"])
        with lock:
            done[0] += 1
            d = done[0]
        if d % 10 == 0 or d == len(jobs):
            event("progress", stage="evolve", label=label, done=d, total=len(jobs),
                  tps=round((server.completion_tokens - tok0) / max(1e-6, time.time() - t0), 1))

    pool = ThreadPoolExecutor(max_workers=server.parallel)
    try:
        for f in [pool.submit(one, i) for i in range(len(jobs))]:
            f.result()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    return out


def check_all(items: list[dict], replies: list[str | None]) -> list[bool]:
    with ThreadPoolExecutor(max_workers=8) as pool:  # code checks are subprocesses
        return list(pool.map(lambda p: skills.check(*p), zip(items, replies)))


def answer_items(server: ModelServer, items: list[dict], label: str, save: Path | None = None) -> list[bool]:
    """Greedy answers, checked. Saves question, reply and verdict when save is given."""
    jobs = [{"prompt": it["prompt"], "max_tokens": skills.max_tokens(it["skill"]), "temperature": 0.0,
             "seed": 42} for it in items]
    t0 = time.time()
    replies = run_jobs(server, jobs, label)
    ok = check_all(items, replies)
    log.info("  %s: %d of %d correct (%.0f s)", label, sum(ok), len(ok), time.time() - t0)
    if save:
        write_jsonl(save, [{"skill": it["skill"], "level": it["level"], "prompt": it["prompt"], "reply": r,
                            "correct": v} for it, r, v in zip(items, replies, ok)])
    return ok


# ------------------------------------------------------------------------------------------ the loop

class Evolve:
    def __init__(self, run: Run):
        self.run = run
        self.st = run.state
        self.fixed = read_jsonl(run.dir / "eval" / "fixed.jsonl")

    # paths
    @property
    def best_gguf(self) -> Path:
        return self.run.dir / f"{self.run.name}-best-{self.st['quant']}.gguf"

    def round_dir(self, n: int) -> Path:
        return self.run.dir / "rounds" / f"r{n:03d}"

    def server(self, gguf: Path, label: str) -> ModelServer:
        return ModelServer(str(gguf), self.st["vram_gb"], self.run.dir / "serve.log", ctx_per_slot=2048,
                           label=label, parallel=self.st.get("parallel", 4), lazy=True)

    def emit_state(self) -> None:
        keys = ("gen", "round", "levels", "skill_acc", "score", "baseline", "quant", "parallel", "lr", "examples",
                "rejects_in_row", "hardware", "angle", "angle_stats", "angle_rejects")
        event("evolve_state", name=self.run.name, **{k: self.st.get(k) for k in keys},
              history=read_jsonl(self.run.dir / "history.jsonl"))

    # setup: hardware profile and the generation-0 baseline
    def setup(self) -> None:
        r = self.run
        if not r.done("hardware"):
            event("evolve_stage", name="hardware", detail="measuring")
            log.info("Measuring this machine: quantization quality and speed, then parallel slots ...")
            hw = profile(Path(self.st["base"]), r.dir / "hw", self.st["vram_gb"], r.dir / "export.log",
                         lambda srv, items, label: answer_items(srv, items, label))
            gguf = Path(hw["gguf"])
            r.save(hardware=hw, quant=hw["quant"], parallel=hw["parallel"])
            gguf.replace(self.best_gguf)
            shutil.rmtree(r.dir / "hw", ignore_errors=True)
            r.mark("hardware")
            self.emit_state()
        if not r.done("baseline"):
            event("evolve_stage", name="baseline", detail="scoring the original model")
            log.info("Scoring generation 0 (the original) on %d regression questions ...", len(self.fixed))
            fresh = skills.make_set(100000, self.st["levels"], FRESH_PER_SKILL)
            with self.server(self.best_gguf, "generation 0") as srv:
                fixed_ok = answer_items(srv, self.fixed, "baseline: regression set", r.dir / "eval" / "gen0-fixed.jsonl")
                fresh_ok = answer_items(srv, fresh, "baseline: level check")
            score = sum(fixed_ok) / len(fixed_ok)
            acc = by_skill(fresh, fresh_ok)
            r.save(champion_fixed=fixed_ok, score=score, baseline=score, pass_before=score, pass_after=score,
                   skill_acc=acc, levels=next_levels(self.st["levels"], acc), gguf=str(self.best_gguf))
            log.info("Generation 0: %.1f%% on the regression set", score * 100)
            self._log_skills(acc)
            drop_for_ranking(r, self.best_gguf)
            r.mark("baseline")
            self.emit_state()

    def _log_skills(self, acc: dict[str, float]) -> None:
        for s in skills.SKILLS:
            log.info("  %-14s level %d  %5.1f%%", s, self.st["levels"].get(s, 2), acc.get(s, 0) * 100)

    def loop(self) -> int:
        self.setup()
        while True:
            n = self.st.get("round", 0) + 1 if self.st.get("round_done", True) else self.st["round"]
            if self.st.get("round_done", True):
                self.run.save(round=n, round_done=False)
            self.one_round(n)
            self.run.save(round_done=True)

    # one round
    def one_round(self, n: int) -> None:
        d = self.round_dir(n)
        d.mkdir(parents=True, exist_ok=True)
        (d / "data").mkdir(exist_ok=True)
        rr = Run(d)
        if not rr.state:
            rr.save(levels=self.st["levels"], skill_acc=self.st["skill_acc"], lr=self.st["lr"],
                    examples=self.st["examples"], champion_gen=self.st["gen"], angle=self.st.get("angle", "broad"),
                    protect=self.st.get("protect", []), stages_done=[])
        angle = rr.state.get("angle", "broad")
        log.info("\n=== Round %d (champion: generation %d, %.1f%%) ===", n, self.st["gen"], self.st["score"] * 100)
        log.info("Angle: %s", ANGLES[angle]["title"])
        event("evolve_round", round=n, gen=self.st["gen"], angle=angle, angle_title=ANGLES[angle]["title"])
        fresh = self._fresh(rr, n)

        if not rr.done("data"):
            event("evolve_stage", name="data", detail="practice questions")
            self._data(rr, n, fresh)
            rr.mark("data")
        if not rr.done("train"):
            event("evolve_stage", name="train", detail="training on verified answers")
            self._train(rr)
            rr.mark("train")
        if not rr.done("export"):
            event("evolve_stage", name="export", detail="merging and quantizing")
            self._export(rr)
            rr.mark("export")
        if not rr.done("eval"):
            event("evolve_stage", name="eval", detail="challenger vs champion")
            self._eval(rr, fresh)
            rr.mark("eval")
        if not rr.done("decide"):
            event("evolve_stage", name="decide", detail="")
            self._decide(rr, n, fresh)
            rr.mark("decide")

    def _fresh(self, rr: Run, n: int) -> list[dict]:
        p = rr.dir / "data" / "fresh.jsonl"
        if not p.exists():
            write_jsonl(p, skills.make_set(100000 + n, rr.state["levels"], FRESH_PER_SKILL))
        return read_jsonl(p)

    def _data(self, rr: Run, n: int, fresh: list[dict]) -> None:
        ang = ANGLES[rr.state.get("angle", "broad")]
        ATTEMPTS = ang["tries"]
        counts = allocate(rr.state["examples"], rr.state["skill_acc"], ang["focus"], ang["uniform"],
                          rr.state.get("protect", []))
        exclude = {it["prompt"] for it in self.fixed + fresh}
        items = []
        for si, (skill, k) in enumerate(counts.items()):
            rng = random.Random(200000 + n * 100 + si)
            lv = rr.state["levels"].get(skill, 2)
            tries = 0
            got = 0
            while got < k and tries < k * 30:
                tries += 1
                it = skills.generate(skill, rng, max(1, min(5, lv + ang["shift"] + rng.choice([-1, 0, 0, 1]))))
                if it["prompt"] in exclude:
                    continue
                exclude.add(it["prompt"])
                items.append(it)
                got += 1
        log.info("Practice: %d questions (%s)", len(items),
                 ", ".join(f"{s} {c}" for s, c in counts.items()))
        jobs = [{"prompt": it["prompt"], "max_tokens": skills.max_tokens(it["skill"]), "temperature": ang["temp"],
                 "seed": n * 7919 + i * ATTEMPTS + a} for i, it in enumerate(items) for a in range(ATTEMPTS)]
        with self.server(self.best_gguf, f"generation {self.st['gen']}") as srv:
            replies = run_jobs(srv, jobs, f"practice ({ATTEMPTS} tries each)")
            ok = check_all([it for it in items for _ in range(ATTEMPTS)], replies)
            chosen: list[tuple[dict, str, str]] = []
            missed = []
            for i, it in enumerate(items):
                good = [replies[i * ATTEMPTS + a] for a in range(ATTEMPTS) if ok[i * ATTEMPTS + a]]
                if good:
                    chosen.append((it, min(good, key=len), "own"))
                else:
                    missed.append(it)
            # Questions it never solved: retry with the verified answer as a hint; keep only checked replies.
            hinted = [(it, skills.hint_prompt(it)) for it in missed]
            hinted = [(it, h) for it, h in hinted if h]
            if hinted:
                hjobs = [{"prompt": h, "max_tokens": skills.max_tokens(it["skill"]), "temperature": 0.7,
                          "seed": n * 104729 + i} for i, (it, h) in enumerate(hinted)]
                hrep = run_jobs(srv, hjobs, "worked solutions for missed questions")
                hok = check_all([it for it, _ in hinted], hrep)
                for (it, _), r, v in zip(hinted, hrep, hok):
                    if v and not _HINT_LEAK.search(r):
                        chosen.append((it, r, "hinted"))
        for it in missed:
            if it["skill"] == "hallucination" and it["kind"] == "fake" and not any(c[0] is it for c in chosen):
                chosen.append((it, skills.ABSTAIN_REPLY, "template"))
        rows = [{"prompt": it["prompt"], "response": r, "skill": it["skill"], "level": it["level"], "source": src}
                for it, r, src in chosen]
        random.Random(n).shuffle(rows)
        write_jsonl(rr.dir / "data" / "train.jsonl", rows)
        solved = len(items) - len(missed)
        log.info("Verified answers: %d of %d questions solved directly, %d via worked solutions, %d total",
                 solved, len(items), sum(r["source"] == "hinted" for r in rows), len(rows))
        rr.save(practice=len(items), solved=solved, train_rows=len(rows))
        if len(rows) < 20:
            raise TunerError(f"only {len(rows)} verified answers this round; too few to train on")

    def _train(self, rr: Run) -> None:
        info = dict(self.st["info"], path=self.st["champion_hf"])
        s = choose_settings(info, "light")
        ang = ANGLES[rr.state.get("angle", "broad")]
        s.update(lora_r=ang["r"], lora_alpha=2 * ang["r"], seed=42 + int(rr.dir.name[1:]))  # a different shuffle every round
        s.update(base_model=self.st["champion_hf"], epochs=ang["epochs"], learning_rate=rr.state["lr"],
                 examples=rr.state["train_rows"], quant=self.st["quant"], strength="evolve")
        if not (rr.dir / "settings.yaml").exists():
            save_yaml(rr.dir / "settings.yaml", s)
        resume = (rr.dir / "checkpoints").exists() and any((rr.dir / "checkpoints").glob("checkpoint-*"))
        rc = run_child(["tuner.train", str(rr.dir)] + (["--resume"] if resume else []), "training")
        if rc in (130, 0xC000013A, -2):
            raise KeyboardInterrupt
        if rc == 2:
            raise TunerError("training does not fit on this GPU even at the smallest settings")
        if rc != 0:
            raise TunerError(f"training failed (exit {rc}); see {rr.dir / 'run.log'}")

    def _export(self, rr: Run) -> None:
        need = 2.4 * sum(f.stat().st_size for f in Path(self.st["champion_hf"]).glob("*.safetensors"))
        free = shutil.disk_usage(rr.dir).free
        if free < need:
            raise TunerError(f"need about {need / 1024**3:.0f} GB free for this round, have {free / 1024**3:.0f} GB")
        merged = rr.dir / "merged"
        if not (merged / "config.json").exists():
            rc = run_child(["tuner.export", str(rr.dir)], "merge")
            if rc in (130, 0xC000013A, -2):
                raise KeyboardInterrupt
            if rc != 0:
                raise TunerError(f"merge failed (exit {rc})")
        f16, cand = rr.dir / "candidate-F16.gguf", rr.dir / "candidate.gguf"
        if not cand.exists():
            if not f16.exists():
                convert_to_gguf(merged, f16, rr.dir / "export.log", compat=True)
            if self.st["quant"] == "F16":
                f16.replace(cand)
            else:
                quantize(f16, cand, self.st["quant"], rr.dir / "export.log")
                f16.unlink()
        for sub in ("adapter", "checkpoints"):  # merged into the weights now
            shutil.rmtree(rr.dir / sub, ignore_errors=True)

    def _eval(self, rr: Run, fresh: list[dict]) -> None:
        with self.server(rr.dir / "candidate.gguf", "challenger") as srv:
            fixed_new = answer_items(srv, self.fixed, "challenger: regression set", rr.dir / "eval-fixed.jsonl")
            fresh_new = answer_items(srv, fresh, "challenger: new questions", rr.dir / "eval-fresh.jsonl")
        with self.server(self.best_gguf, "champion") as srv:
            fresh_old = answer_items(srv, fresh, "champion: new questions", rr.dir / "eval-fresh-champion.jsonl")
        rr.save(fixed_new=fixed_new, fresh_new=fresh_new, fresh_old=fresh_old)

    def _decide(self, rr: Run, n: int, fresh: list[dict]) -> None:
        s = rr.state
        res = decide(self.fixed, s["fixed_new"], self.st["champion_fixed"], fresh, s["fresh_new"], s["fresh_old"])
        new_score = sum(s["fixed_new"]) / len(s["fixed_new"])
        acc_new, acc_old = by_skill(fresh, s["fresh_new"]), by_skill(fresh, s["fresh_old"])
        entry = {"round": n, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "champion_gen": self.st["gen"],
                 "champion_score": self.st["score"], "challenger_score": new_score,
                 "fresh_champion": sum(s["fresh_old"]) / len(fresh), "fresh_challenger": sum(s["fresh_new"]) / len(fresh),
                 "skills_challenger": acc_new, "skills_champion": acc_old, "train_rows": s.get("train_rows"),
                 "lr": s["lr"], "angle": s.get("angle", "broad"), **res}
        angle = s.get("angle", "broad")
        stats = {k: dict(v) for k, v in (self.st.get("angle_stats") or {}).items()}
        st_a = stats.setdefault(angle, {"tries": 0, "wins": 0})
        st_a["tries"] += 1
        st_a["wins"] += int(res["accept"])
        if res["accept"]:
            self._promote(rr)
            gen = self.st["gen"] + 1
            self.run.save(gen=gen, champion_fixed=s["fixed_new"], score=new_score, pass_after=new_score,
                          skill_acc=acc_new, levels=next_levels(self.st["levels"], acc_new),
                          lr=ANGLES[angle]["lr"], examples=START_EXAMPLES, rejects_in_row=0, angle_rejects=0,
                          angle=angle, angle_stats=stats, protect=[])
            log.info("PROMOTED: generation %d, regression set %.1f%% (was %.1f%%); new questions +%d/-%d, p = %.4f",
                     gen, new_score * 100, entry["champion_score"] * 100, res["wins"], res["losses"], res["p_better"])
        else:
            for p in ("merged", "candidate.gguf"):
                q = rr.dir / p
                shutil.rmtree(q, ignore_errors=True) if q.is_dir() else q.unlink(missing_ok=True)
            rej = self.st.get("rejects_in_row", 0) + 1
            arej = self.st.get("angle_rejects", 0) + 1
            lr, ex = self.st["lr"], self.st["examples"]
            if arej % 2 == 0:  # two misses in a row with this angle: gentler steps, more practice
                lr, ex = max(MIN_LR, lr / 2), min(MAX_EXAMPLES, int(ex * 1.5))
            log.info("Kept generation %d: %s. Challenger deleted.", self.st["gen"], "; ".join(res["reasons"]))
            if arej >= ANGLE_PATIENCE:  # this angle has stopped paying off: try another
                new = pick_angle(stats, angle)
                log.info("Angle '%s' lost %d rounds in a row; next angle: %s", angle, arej, ANGLES[new]["title"])
                angle, arej, lr, ex = new, 0, ANGLES[new]["lr"], START_EXAMPLES
            self.run.save(skill_acc=acc_old, levels=next_levels(self.st["levels"], acc_old), rejects_in_row=rej,
                          angle_rejects=arej, lr=lr, examples=ex, angle=angle, angle_stats=stats,
                          protect=res["regressed"])
        self._log_skills(self.st["skill_acc"])
        append_jsonl(self.run.dir / "history.jsonl", entry)
        event("evolve_result", **entry)
        self.emit_state()

    def _promote(self, rr: Run) -> None:
        """The challenger becomes the champion; the previous tuned champion is deleted. Never the original."""
        champ = self.run.dir / "champion"
        new = rr.dir / "merged"
        old = Path(self.st["champion_hf"])
        # Swap the GGUF first: it can be locked (LM Studio reads it through a hard link), and failing here
        # leaves the round untouched and resumable.
        _replace_when_free(rr.dir / "candidate.gguf", self.best_gguf)
        lmstudio.refresh(self.best_gguf)
        if champ.exists():
            assert champ.resolve() != Path(self.st["base"]).resolve()
            tmp = self.run.dir / "champion-old"
            shutil.rmtree(tmp, ignore_errors=True)
            champ.rename(tmp)
            shutil.move(str(new), str(champ))
            shutil.rmtree(tmp)
        else:
            shutil.move(str(new), str(champ))
        if old.resolve() != Path(self.st["base"]).resolve() and old.exists() and old != champ:
            shutil.rmtree(old)
        self.run.save(champion_hf=str(champ))


def _replace_when_free(src: Path, dst: Path, wait_s: int = 1800) -> None:
    """src.replace(dst), waiting while dst is locked (e.g. loaded in LM Studio). Raises TunerError after wait_s."""
    deadline = time.monotonic() + wait_s
    warned = False
    while True:
        try:
            src.replace(dst)
            return
        except PermissionError as e:
            if time.monotonic() >= deadline:
                raise TunerError(f"{dst.name} stayed in use for {wait_s // 60} min, so the new best couldn't "
                                 f"replace it ({e}). Eject it in LM Studio, then Continue.") from e
            if not warned:
                log.warning(f"{dst.name} is in use (loaded in LM Studio?). Eject it there; "
                            f"retrying for up to {wait_s // 60} min.")
                warned = True
            time.sleep(30)


# ------------------------------------------------------------------------------------------ entry points

def start(model_path: str, name: str | None) -> int:
    info = detect(model_path)
    src = Path(info["path"])
    if src.name in ("merged", "champion"):  # weights inside another tuner run: name it after that run
        src = src.parent
    run_dir = new_run_dir(name or f"improve-{slugify(src.name, 30)}")
    run = Run(run_dir)
    setup_logging(run.dir)
    event("stage", name="model")
    (run.dir / "eval").mkdir(exist_ok=True)
    write_jsonl(run.dir / "eval" / "fixed.jsonl", skills.make_set(FIXED_SEED, None, FIXED_PER_SKILL, spread=True))
    run.save(kind="evolve", instruction=INSTRUCTION, base=info["path"], champion_hf=info["path"], info=info,
             gpu=info["gpu"], vram_gb=info["vram_gb"], strength="evolve", created=time.strftime("%Y-%m-%d %H:%M:%S"),
             gen=0, round=0, round_done=True, levels={s: 2 for s in skills.SKILLS}, lr=START_LR,
             examples=START_EXAMPLES, rejects_in_row=0, stages_done=[])
    log.info("Self-improvement run: %s\nModel: %s (%.1fB) on %s, %.0f GB VRAM. Stop any time; resume with "
             "'python tune.py evolve --resume %s'.", run.dir, info["path"], info["params_b"], info["gpu"],
             info["vram_gb"], run.name)
    return go(run)


def resume(name: str) -> int:
    run = Run.find(name)
    if run.state.get("kind") != "evolve":
        raise TunerError(f"'{name}' is not a self-improvement run")
    setup_logging(run.dir)
    log.info("Resuming self-improvement run %s (generation %d)", name, run.state.get("gen", 0))
    return go(run)


def go(run: Run) -> int:
    event("run", name=run.name, dir=str(run.dir), instruction=INSTRUCTION, kind="evolve")
    ev = Evolve(run)
    ev.emit_state()
    try:
        return ev.loop()
    except KeyboardInterrupt:
        run.save(stage="interrupted")
        log.info("\nStopped. Generation %d is kept at %s. Resume with: python tune.py evolve --resume %s",
                 run.state.get("gen", 0), ev.best_gguf if run.state.get("quant") else run.dir, run.name)
        event("interrupted", run=run.name)
        return 130
