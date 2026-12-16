param(
    [ValidateSet('image', 'video', 'evaluate', 'compare')]
    [string]$Action = 'compare',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Arguments
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot '.cache\ultralytics'
$env:TORCH_HOME = Join-Path $PSScriptRoot '.cache\torch'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
& '.\.venv\Scripts\python.exe' "app\$Action.py" @Arguments
if ($LASTEXITCODE -ne 0) { throw '运行失败，查看上方真实错误信息' }
