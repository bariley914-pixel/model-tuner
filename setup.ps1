# model-tuner setup for Windows (uses the official prebuilt CUDA release of llama.cpp
# for the same tag setup.sh builds). Linux: use setup.sh.
#   $env:VENV  venv location (default: %USERPROFILE%\.venvs\model-tuner)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$Venv = if ($env:VENV) { $env:VENV } else { "$env:USERPROFILE\.venvs\model-tuner" }
$Tag = (Get-Content llama.cpp.tag -Raw).Trim()
$Py = "$Venv\Scripts\python.exe"

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw 'nvidia-smi not found: NVIDIA driver required' }
if (-not (Test-Path $Py)) { py -3.12 -m venv $Venv; if (-not $?) { throw 'could not create venv (need Python 3.11+)' } }
& $Py -m pip install -q --upgrade pip
$torchPins = (Select-String -Path requirements.txt -Pattern '^(torch|torchvision)==').Line
& $Py -m pip install -q @torchPins --index-url (Get-Content torch.index -Raw).Trim()
if ($LASTEXITCODE) { throw 'torch install failed' }
& $Py -m pip install -q -r requirements.txt
if ($LASTEXITCODE) { throw 'requirements install failed' }
& $Py -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE) { throw 'torch/GPU check failed' }

$src = 'vendor\llama.cpp'
if (-not (Test-Path "$src\.git")) { git clone -q --depth 1 --branch $Tag https://github.com/ggml-org/llama.cpp $src }
else { git -C $src fetch -q --depth 1 origin tag $Tag; git -C $src checkout -q $Tag }
if ($LASTEXITCODE) { throw "could not check out llama.cpp $Tag" }

$bin = "$src\build\bin"
if (-not (Test-Path "$bin\llama-server.exe")) {
    New-Item -ItemType Directory -Force $bin | Out-Null
    $tmp = Join-Path $env:TEMP "llama-$Tag"
    New-Item -ItemType Directory -Force $tmp | Out-Null
    foreach ($z in "llama-$Tag-bin-win-cuda-12.4-x64.zip", 'cudart-llama-bin-win-cuda-12.4-x64.zip') {
        $url = "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/$z"
        Invoke-WebRequest $url -OutFile "$tmp\$z"
        Expand-Archive "$tmp\$z" -DestinationPath $bin -Force
    }
    Remove-Item -Recurse -Force $tmp
}
foreach ($exe in 'llama-server.exe', 'llama-quantize.exe') {
    if (-not (Get-ChildItem -Recurse $bin -Filter $exe)) { throw "$exe missing from $bin" }
}
& $Py -c "import sys; sys.path.insert(0, r'$src\gguf-py'); import gguf; print('gguf-py ok')"
Write-Host "done. Run with: $Py tune.py ..."
