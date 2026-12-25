# Installs what make_room.py needs, all inside this folder (about 10 GB with the models).
# Needs: Windows, an NVIDIA GPU with 6 GB or more, git, and uv (https://docs.astral.sh/uv/).
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
if (-not $env:UV_CACHE_DIR) { $env:UV_CACHE_DIR = "$here\cache\uv" }
$env:UV_PYTHON_INSTALL_DIR = "$here\python"
New-Item -ItemType Directory -Force "$here\tmp", "$here\repos" | Out-Null
$env:TMP = $env:TEMP = "$here\tmp"
$py = "$here\.venv\Scripts\python.exe"
$da3 = "$here\repos\Depth-Anything-3"
$da3Commit = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"

function Invoke-Step($what, [scriptblock]$cmd) {
    Write-Host "== $what"
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path $py)) { Invoke-Step "Python 3.12" { uv venv --python 3.12 --managed-python "$here\.venv" } }
# Which PyTorch depends on the graphics card, see gpu_config.py
Invoke-Step "Graphics card" { & $py -B "$here\gpu_config.py" }
$torch, $vision, $cuda = "torch_win", "vision_win", "cuda_win" | ForEach-Object { & $py -B "$here\gpu_config.py" --get $_ }
Invoke-Step "PyTorch for the GPU" { uv pip install --python $py "torch==$torch" "torchvision==$vision" --index-url "https://download.pytorch.org/whl/$cuda" }
Invoke-Step "Other packages" { uv pip install --python $py -r "$here\requirements.txt" }
if (-not (Test-Path $da3)) { Invoke-Step "Depth Anything 3" { git clone -q https://github.com/ByteDance-Seed/Depth-Anything-3 $da3 } }
Invoke-Step "Depth Anything 3 version" { git -C $da3 checkout -q $da3Commit }
Invoke-Step "Depth Anything 3 install" { uv pip install --python $py --no-deps -e $da3 }
Invoke-Step "Check" { & $py -W ignore -c "import torch, transformers, depth_anything_3.api; assert torch.cuda.is_available(), 'No NVIDIA GPU found'; print('Ready:', torch.cuda.get_device_name(0))" }
