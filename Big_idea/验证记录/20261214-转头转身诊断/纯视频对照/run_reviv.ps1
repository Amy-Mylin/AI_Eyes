# 只在本次实验的 PowerShell 进程中借用当前电脑的 PyTorch 环境。
$ErrorActionPreference='Stop'
$w=$PSScriptRoot
$cache=Join-Path $env:TEMP 'ai_eyes_vision_20261214'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$torch="$(Resolve-Path "$w/../../../..")\Moxing\perception_lab\.venv\Lib\site-packages"
$env:PYTHONPATH="$cache/revdeps;$torch;$cache/revsrc/reviv4d-main"
$env:WANDB_MODE="disabled"
$env:HF_HUB_OFFLINE="1"
$env:PYTHONNOUSERSITE="1"
$env:JOBLIB_MULTIPROCESSING="0"
$env:USE_TF="0"

py -3.11 -B -u "$w/replay_reviv.py" encode generate decode
if ($LASTEXITCODE) { throw 'ReViV 推断失败' }

