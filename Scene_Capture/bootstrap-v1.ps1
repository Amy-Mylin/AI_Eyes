param([switch]$Rebuild)
$ErrorActionPreference = 'Stop'
$base = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = Join-Path $base '.venv-v1'
if ($Rebuild -and (Test-Path -LiteralPath $venv)) {
    $resolved = [IO.Path]::GetFullPath($venv)
    $expected = [IO.Path]::GetFullPath((Join-Path $base '.venv-v1'))
    if ($resolved -ne $expected -or -not $resolved.StartsWith([IO.Path]::GetFullPath($base))) { throw '虚拟环境目标路径异常' }
    Remove-Item -LiteralPath $venv -Recurse -Force
}
if (-not (Test-Path -LiteralPath (Join-Path $venv 'Scripts/python.exe'))) {
    py -3.11 -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw '创建独立环境失败' }
}
& (Join-Path $venv 'Scripts/python.exe') -m pip install -r (Join-Path $base 'requirements-v1.txt')
if ($LASTEXITCODE -ne 0) { throw '安装离线回放依赖失败' }
& (Join-Path $venv 'Scripts/python.exe') (Join-Path $base 'check_surface_v1.py')
if ($LASTEXITCODE -ne 0) { throw '三态内核检查失败' }
Write-Host '离线回放入口： .venv-v1\Scripts\python.exe replay_v1.py'
