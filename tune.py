#!/usr/bin/env python3
"""model-tuner: describe how a model should behave; get a fine-tuned GGUF.

  python tune.py <model_path> "answer in one short sentence, no fluff" [--strength light|medium|heavy]
                 [--teacher <path>] [--examples <file.jsonl>] [--name <name>] [--yes]
  python tune.py list
  python tune.py retry <name> [--strength ...] [--yes]
  python tune.py chat <name>
  python tune.py evolve <model_path> [--name <name>]   # self-improve on checkable skills until stopped
  python tune.py evolve --resume <name>
"""
from __future__ import annotations

import argparse
import sys

if sys.version_info < (3, 11):
    sys.exit("model-tuner needs Python 3.11+")

from tuner.common import GUI, STRENGTH, TunerError, event, install_break_handler, log, start_gui_input  # noqa: E402


def main(argv: list[str]) -> int:
    install_break_handler()
    if GUI:
        start_gui_input()
    from tuner import pipeline

    cmd = argv[0] if argv else ""
    if cmd == "list":
        return pipeline.list_runs()
    if cmd == "chat":
        p = argparse.ArgumentParser(prog="tune.py chat")
        p.add_argument("name")
        return pipeline.chat(p.parse_args(argv[1:]).name)
    if cmd == "evolve":
        from tuner import evolve
        p = argparse.ArgumentParser(prog="tune.py evolve",
                                    description="Improve a model on checkable skills in a loop until stopped.")
        p.add_argument("model_path", nargs="?", help="local Hugging Face model folder (never modified)")
        p.add_argument("--name", help="run name (default: improve-<model>)")
        p.add_argument("--resume", metavar="NAME", help="continue an existing self-improvement run")
        a = p.parse_args(argv[1:])
        if a.resume:
            return evolve.resume(a.resume)
        if not a.model_path:
            p.error("give a model path, or --resume NAME")
        return evolve.start(a.model_path, a.name)
    if cmd == "retry":
        p = argparse.ArgumentParser(prog="tune.py retry")
        p.add_argument("name")
        p.add_argument("--strength", choices=list(STRENGTH))
        p.add_argument("--yes", action="store_true")
        a = p.parse_args(argv[1:])
        return pipeline.retry(a.name, a.strength, a.yes)

    p = argparse.ArgumentParser(prog="tune.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_path", help="local Hugging Face model folder")
    p.add_argument("instruction", help="how the model should behave, in plain English")
    p.add_argument("--strength", choices=list(STRENGTH), default="medium")
    p.add_argument("--teacher", help="larger local model that writes the examples (default: the base model)")
    p.add_argument("--examples", help="your own prompt/response pairs (.jsonl), used ahead of generated ones")
    p.add_argument("--name", help="run and output name (default: slug of the instruction)")
    p.add_argument("--yes", action="store_true", help="skip both approval prompts")
    a = p.parse_args(argv)
    return pipeline.start(a.model_path, a.instruction, a.strength, a.teacher, a.examples, a.name, a.yes)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except TunerError as e:
        log.error("Error: %s", e) if log.handlers else print(f"Error: {e}", file=sys.stderr)
        event("error", message=str(e))
        sys.exit(1)
    except Exception as e:  # noqa: BLE001  (the app needs to hear about crashes too)
        event("error", message=f"{type(e).__name__}: {e}")
        raise
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is saved; resume with: python tune.py retry <name>", file=sys.stderr)
        sys.exit(130)
