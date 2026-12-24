# Model Tuner

A **PySide6 desktop app** and **CLI** for automated local LLM fine-tuning and continuous self-improvement loops—no cloud APIs, no manual dataset wrangling.

Point it at any local Hugging Face chat/instruct model (`safetensors` + chat template), describe the behavior you want in one line, or launch an unattended self-improvement loop. Model Tuner handles hardware profiling, synthetic data generation and filtering, Unsloth LoRA/QLoRA training, statistical evaluation, GGUF export, and zero-copy LM Studio hard-linking.

## Features

- **One-Line Behavior Tuning (`tune.py` / Desktop App):** Describe how a model should behave in plain English. Model Tuner drafts a behavior spec, generates and grades synthetic training pairs, fine-tunes with Unsloth (auto-selecting QLoRA 4-bit or LoRA bf16 with automatic OOM backoff), evaluates against held-out prompts, and exports a `Q4_K_M` GGUF.
- **Automated Self-Improvement Loop (`tune.py evolve`):** Continuously improves a local model on code-verified skills (arithmetic, algebra, word problems, sequences, dates, letter/word reasoning, Python executed against unit tests in a restricted subprocess, format following, hallucination refusal, and factual QA). No LLM-as-a-judge.
  - **Hardware Profiling (`tuner/hwprofile.py`):** Benchmarks fitting GGUF quantizations on 100 questions (picking the fastest within 1 SE of peak accuracy) and sweeps 2/4/8/16 parallel server slots to find optimal local throughput.
  - **Statistical Promotion:** Evaluates challengers on 300 fresh questions using a one-sided exact McNemar test ($p < 0.05$), blocks regressions on a fixed 200-question baseline or any individual skill, and rejects any increase in hallucination.
  - **UCB1 Angle Rotation:** Cycles through training strategies (*Broad*, *Focus*, *Explore*, *Stretch*, *Consolidate*, *Deeper*) via UCB1 after consecutive losses.
- **PySide6 Desktop App (`gui.pyw`):** Native Windows 11-styled GUI covering behavior tuning, self-improvement, interactive spec/sample approval dialogs, live stage progress, run management (resume, retrain, compare, chat), and graceful cancellation.
- **LM Studio Hard-Linking (`tuner/lmstudio.py`):** **Send to LM Studio** hard-links the exported GGUF into `<LM Studio models>/model-tuner/<run>/` (read from `~/.lmstudio/settings.json`) with zero extra disk space. Self-improve automatically refreshes the link on promotion (waiting if LM Studio has the file loaded).

## Quickstart

Requires **Python 3.11+** and an **NVIDIA GPU** with CUDA drivers.

### 1. Setup

**Windows (PowerShell):**
```powershell
.\setup.ps1
# Optional: add "Model Tuner" to the Start Menu
.\install-shortcut.ps1
```
Creates a venv at `%USERPROFILE%\.venvs\model-tuner`, installs pinned PyTorch/Unsloth/PySide6 dependencies, and downloads the prebuilt CUDA `llama.cpp` release (`llama.cpp.tag`) into `vendor\llama.cpp`.

**Linux (requires `git`, `cmake`, and `nvcc`):**
```bash
./setup.sh
source .venv/bin/activate
```
Creates `.venv` (override with `VENV=/path/to/venv`), installs dependencies, and builds `llama-server` and `llama-quantize` with CUDA into `vendor/llama.cpp`.

### 2. Run the Desktop App

```powershell
# Windows (or launch "Model Tuner" from Start Menu)
%USERPROFILE%\.venvs\model-tuner\Scripts\pythonw.exe gui.pyw
```
```bash
# Linux
python gui.pyw
```

### 3. Run via CLI

**Behavior tuning:**
```bash
python tune.py <model_folder> "answer in one short sentence, no fluff"
python tune.py <model_folder> "always reply as JSON with keys summary and action" --strength heavy
python tune.py <model_folder> "concise technical tone" --teacher <larger_model> --yes
```

| Flag | Default | Description |
|---|---|---|
| `--strength light\|medium\|heavy` | `medium` | 300 / 700 / 1500 examples and 1 / 2 / 3 epochs |
| `--teacher <path>` | base model | Larger local model to generate and grade examples |
| `--examples <file.jsonl>` | none | Custom `{"prompt", "response"}` or `{"messages"}` pairs |
| `--name <name>` | slug | Custom run and output GGUF name |
| `--yes` | off | Skip interactive spec and sample approval prompts |

**Self-improvement loop:**
```bash
python tune.py evolve <model_folder>
python tune.py evolve --resume <run_name>
```

**Manage runs:**
```bash
python tune.py list             # List past runs and before/after pass rates
python tune.py retry <name>     # Resume interrupted run (or retrain with --strength)
python tune.py chat <name>      # Interactive terminal chat with a tuned GGUF
```

### 4. Self-Test

```bash
python selftest.py
```
Downloads `Qwen/Qwen2.5-0.5B-Instruct` into `models/` (the only command that downloads a model) and runs a light end-to-end tune + verification check.

## Outputs & Environment Variables

- Runs are stored in `runs/<name>/` (never overwritten; timestamps are appended on collision) with `settings.yaml`, `compare.md`, logs, checkpoints, and the exported `.gguf`.
- `MODEL_TUNER_BACKEND`: Force inference backend (`vllm` on Linux or `llama.cpp`).
- `MODEL_TUNER_RANKING_DROP`: Override the file path where exported GGUF paths are appended (default: `ranking-drop.txt`).

## License

MIT License — see [LICENSE](LICENSE).
