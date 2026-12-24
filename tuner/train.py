"""Unsloth LoRA/QLoRA training. Runs as a child process: python -m tuner.train <run_dir> [--resume]

Exit codes: 0 done, 2 does not fit in VRAM, 130 interrupted (checkpoint saved).
"""
from __future__ import annotations

import signal
import sys

# Before the slow imports below, so a Cancel (Ctrl-Break) during loading is a clean KeyboardInterrupt.
if hasattr(signal, "SIGBREAK"):
    signal.signal(signal.SIGBREAK, signal.default_int_handler)

import unsloth  # noqa: F401,E402  (must be imported before transformers)
from unsloth import FastLanguageModel

import gc
import json
from pathlib import Path

import torch
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from transformers import TrainerCallback

from tuner.common import Run, event, install_break_handler, load_yaml, log, read_jsonl, save_yaml, setup_logging


class _Progress(TrainerCallback):
    """Step progress and loss for the desktop app."""

    def on_step_end(self, args, state, control, **kw):
        event("progress", stage="train", done=state.global_step, total=state.max_steps)

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            event("loss", step=state.global_step, loss=float(logs["loss"]))

SEQ_STEPS = [2048, 1024, 512]
BATCH_STEPS = [4, 2, 1]
R_STEPS = [16, 8, 4]


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def load_model(s: dict):
    dtype = torch.bfloat16 if s["dtype"] == "bfloat16" else torch.float16
    model, tok = FastLanguageModel.from_pretrained(
        model_name=s["base_model"], max_seq_length=s["max_seq_length"], dtype=dtype,
        load_in_4bit=s["load_in_4bit"],
    )
    model = FastLanguageModel.get_peft_model(
        model, r=s["lora_r"], lora_alpha=s["lora_alpha"], lora_dropout=s["lora_dropout"],
        target_modules=s["target_modules"], bias="none", use_gradient_checkpointing="unsloth",
        random_state=s["seed"],
    )
    tok = getattr(tok, "tokenizer", tok)  # multimodal processors wrap the text tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def probe(model, seq: int, batch: int) -> None:
    """One forward/backward at the worst-case shape."""
    model.train()
    ids = torch.full((batch, seq), 1, dtype=torch.long, device=model.device)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
    out.loss.backward()
    model.zero_grad(set_to_none=True)
    del out, ids
    torch.cuda.empty_cache()


def fit(s: dict):
    """Load and probe; on OOM drop seq length, then batch, then r. Records every change."""
    plan = []
    for seq in [x for x in SEQ_STEPS if x <= s["max_seq_length"]] or [s["max_seq_length"]]:
        plan.append((seq, s["per_device_batch"], s["lora_r"]))
    seq_min = plan[-1][0]
    plan += [(seq_min, b, s["lora_r"]) for b in BATCH_STEPS if b < s["per_device_batch"]]
    plan += [(seq_min, 1, r) for r in R_STEPS if r < s["lora_r"]]

    model = tok = None
    loaded_r = None
    first = plan[0]
    for seq, batch, r in plan:
        if (seq, batch, r) != first:
            msg = f"did not fit; trying max_seq={seq}, per_device_batch={batch}, r={r}"
            log.info("  %s", msg)
            s["adjustments"].append(msg)
        s.update(max_seq_length=seq, per_device_batch=batch, grad_accum=max(1, s["effective_batch"] // batch),
                 lora_r=r, lora_alpha=2 * r)
        try:
            if model is None or loaded_r != r:
                model = tok = None
                gc.collect()
                torch.cuda.empty_cache()
                model, tok = load_model(s)
                loaded_r = r
            probe(model, seq, batch)
            return model, tok
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            # Reload after an OOM so no half-built activations or grads linger.
            model = tok = None
            loaded_r = None
            gc.collect()
            torch.cuda.empty_cache()
    return None, None


def tokenize(tok, rows: list[dict], max_seq: int) -> list[dict]:
    """Chat-template each pair with no system prompt; mask everything but the response."""
    out, skipped = [], 0
    for r in rows:
        user = [{"role": "user", "content": r["prompt"]}]
        full = user + [{"role": "assistant", "content": r["response"]}]
        # enable_thinking=False matches how serve.py prompts the model (ignored by templates without it).
        prompt_text = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
        full_text = tok.apply_chat_template(full, tokenize=False, enable_thinking=False)
        if not full_text.startswith(prompt_text):
            cut = full_text.rfind(r["response"])
            if cut < 0:
                skipped += 1
                continue
            prompt_text = full_text[:cut]
        ids = tok(full_text, add_special_tokens=False)["input_ids"]
        n_prompt = len(tok(prompt_text, add_special_tokens=False)["input_ids"])
        ids = ids[:max_seq]
        labels = [-100] * min(n_prompt, len(ids)) + ids[n_prompt:]
        if all(x == -100 for x in labels):
            skipped += 1
            continue
        out.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    if skipped:
        log.info("  skipped %d examples that left no response tokens after truncation", skipped)
    return out


class _List(torch.utils.data.Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def main() -> int:
    install_break_handler()
    run = Run(Path(sys.argv[1]))
    resume = "--resume" in sys.argv
    setup_logging(run.dir)
    s = load_yaml(run.settings_path)
    s.setdefault("adjustments", [])
    torch.manual_seed(s["seed"])

    model, tok = fit(s)
    if model is None:
        log.error("Training does not fit in %.1f GB VRAM even at max_seq=%d, batch=1, r=%d. Stopping.",
                  s["vram_gb"], s["max_seq_length"], s["lora_r"])
        save_yaml(run.settings_path, s)
        return 2
    import peft
    import transformers
    s["versions"] = {"torch": str(torch.__version__), "transformers": str(transformers.__version__),
                     "peft": str(peft.__version__), "unsloth": str(getattr(unsloth, "__version__", "?"))}
    save_yaml(run.settings_path, s)
    if s["adjustments"]:
        log.info("  settings changed to fit: %s", "; ".join(s["adjustments"]))

    rows = read_jsonl(run.train_path)
    data = tokenize(tok, rows, s["max_seq_length"])
    if not data:
        log.error("No usable training examples.")
        return 1
    log.info("Training on %d examples for %d epoch(s) (%s, r=%d, batch %dx%d) ...", len(data), s["epochs"],
             s["method"].upper(), s["lora_r"], s["per_device_batch"], s["grad_accum"])

    steps = max(1, len(data) * s["epochs"] // s["effective_batch"])
    args = TrainingArguments(
        output_dir=str(run.checkpoint_dir), num_train_epochs=s["epochs"],
        per_device_train_batch_size=s["per_device_batch"], gradient_accumulation_steps=s["grad_accum"],
        learning_rate=s["learning_rate"], lr_scheduler_type=s["lr_scheduler"],
        warmup_steps=max(1, round(steps * s["warmup_ratio"])),  # transformers 5 has no warmup_ratio
        weight_decay=s["weight_decay"], optim=s["optim"], seed=s["seed"], data_seed=s["seed"],
        bf16=s["dtype"] == "bfloat16", fp16=s["dtype"] == "float16",
        logging_steps=max(1, steps // 20), save_strategy="steps", save_steps=max(10, steps // 5),
        save_total_limit=2, report_to="none", remove_unused_columns=False, dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=_List(data),
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100,
                                                           pad_to_multiple_of=8),
                      callbacks=[_Progress()])
    ckpt = get_last_checkpoint(str(run.checkpoint_dir)) if resume and run.checkpoint_dir.exists() else None
    if ckpt:
        log.info("  resuming from %s", ckpt)
    try:
        result = trainer.train(resume_from_checkpoint=ckpt)
    except KeyboardInterrupt:
        log.info("\nInterrupted: saving checkpoint ...")
        try:
            trainer._save_checkpoint(trainer.model, trial=None)
            trainer.save_state()
        except Exception as e:  # noqa: BLE001
            log.error("  could not save checkpoint: %s", e)
            return 130
        log.info("  saved under %s. Resume with: python tune.py retry %s", run.checkpoint_dir, run.name)
        return 130

    model.save_pretrained(str(run.adapter_dir))
    tok.save_pretrained(str(run.adapter_dir))
    (run.dir / "train_metrics.json").write_text(json.dumps(result.metrics, indent=2), "utf-8")
    log.info("  final train loss %.4f", result.metrics.get("train_loss", float("nan")))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:  # stopped before training began: nothing to checkpoint yet
        print("Interrupted before training started.")
        sys.exit(130)
