#!/usr/bin/env bash
# model-tuner setup (Linux, Python 3.11+, NVIDIA GPU).
# Makes the venv, installs pinned packages, and builds llama.cpp into vendor/llama.cpp.
#   VENV=<dir>        venv location (default: model-tuner/.venv)
#   CUDA_ARCH=<sm>    e.g. 86 for RTX 30xx; default: native
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
VENV="${VENV:-$ROOT/.venv}"
LLAMA_TAG="$(cat llama.cpp.tag)"
PY="${PYTHON:-python3}"

say() { printf '\n== %s\n' "$*"; }

"$PY" - <<'EOF' || { echo "Python 3.11+ required"; exit 1; }
import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)
EOF
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: NVIDIA driver required"; exit 1; }
for tool in git cmake; do command -v "$tool" >/dev/null || { echo "$tool not found (apt install $tool)"; exit 1; }; done
command -v nvcc >/dev/null || [ -x /usr/local/cuda/bin/nvcc ] || {
  echo "nvcc not found: install the CUDA toolkit (apt install nvidia-cuda-toolkit) to build llama.cpp with GPU"; exit 1; }
export PATH="/usr/local/cuda/bin:$PATH"

say "venv: $VENV"
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
# torch first, from the CUDA index, so nothing later swaps in another build.
mapfile -t TORCH_PINS < <(grep -E '^(torch|torchvision)==' requirements.txt)
"$VENV/bin/python" -m pip install -q "${TORCH_PINS[@]}" --index-url "$(cat torch.index)"
"$VENV/bin/python" -m pip install -q -r requirements.txt
"$VENV/bin/python" -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

say "llama.cpp $LLAMA_TAG"
if [ ! -d vendor/llama.cpp/.git ]; then
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp vendor/llama.cpp
else
  git -C vendor/llama.cpp fetch --depth 1 origin tag "$LLAMA_TAG"
  git -C vendor/llama.cpp checkout -q "$LLAMA_TAG"
fi
cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_CURL=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-native}" -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build vendor/llama.cpp/build -j"$(nproc)" --target llama-server llama-quantize >/dev/null
test -x vendor/llama.cpp/build/bin/llama-server
test -x vendor/llama.cpp/build/bin/llama-quantize
"$VENV/bin/python" -c "import sys; sys.path.insert(0, 'vendor/llama.cpp/gguf-py'); import gguf; print('gguf-py ok')"

say "done. Activate with: source $VENV/bin/activate"
