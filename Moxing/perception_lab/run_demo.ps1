param(
    [ValidateSet('corridor', 'classroom')]
    [string]$Scene = 'corridor',
    [ValidateRange(0.5, 30)]
    [double]$DurationSeconds = 8,
    [switch]$Show,
    [switch]$Record,
    [string]$Out
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

# 使用现有原片与已验证候选，不打开摄像头，不在此启动训练。
$presets = @{
    corridor = @{ File = 'VID_20261101_170324.mp4'; Start = '35' }
    classroom = @{ File = 'VID_20261101_175019.mp4'; Start = '0' }
}
$preset = $presets[$Scene]
$source = Join-Path $PSScriptRoot ('data\xiamen_capture_incoming\phone_originals_20261101\' + $preset.File)
if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
    throw "本地演示原片不存在：$source"
}
if (-not $Out) {
    $name = 'demo_' + $Scene + '_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + [guid]::NewGuid().ToString('N').Substring(0, 6)
    $Out = Join-Path $PSScriptRoot ('results\' + $name)
}
if (Test-Path -LiteralPath $Out) { throw '输出目录已存在，请使用新的目录名。' }

$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot '.cache\ultralytics'
$env:TORCH_HOME = Join-Path $PSScriptRoot '.cache\torch'
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$runArgs = @(
    (Join-Path $PSScriptRoot 'app\video.py'), $source,
    '--profile', 'e10-dev', '--model', 'yolo', '--backend', 'torch', '--precision', 'fp32',
    '--mode', 'realtime', '--start-seconds', $preset.Start,
    '--duration-seconds', $DurationSeconds.ToString([System.Globalization.CultureInfo]::InvariantCulture),
    '--diagnostics', 'sampled', '--postprocess', 'cuda', '--warmup-frames', '1', '--out', $Out
)
if ($Show) { $runArgs += '--show' }
if ($Record) { $runArgs += '--record' }
Write-Host '准备本地文件感知演示。模型加载和一次预热结束后，才开始回放计时。'
Write-Host "结果目录：$Out"
& (Join-Path $PSScriptRoot '.venv\Scripts\python.exe') @runArgs
$candidateExitCode = $LASTEXITCODE
$statePath = Join-Path $Out 'startup_status.json'
if ($candidateExitCode -ne 0) {
    Write-Error "候选失败（退出码$candidateExitCode），请查看本次startup_status.json/summary.json；不沿用旧结果。" -ErrorAction Continue
    exit $candidateExitCode
}
if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) {
    Write-Error '本次没有终止状态，不能当作正常完成。' -ErrorAction Continue
    exit 1
}
$candidateState = Get-Content -LiteralPath $statePath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($candidateState.current_state -eq 'stopped') {
    Write-Host "本次由用户停止：$Out"
} elseif ($candidateState.current_state -eq 'completed') {
    Write-Host "本次文件回放正常完成：$Out"
} else {
    Write-Error "本次退出状态异常：$($candidateState.current_state)，不沿用旧ready。" -ErrorAction Continue
    exit 1
}
