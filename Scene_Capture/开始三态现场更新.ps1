$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv-v1/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw '先运行 bootstrap-v1.ps1 建立独立离线核心环境，并另装设备依赖。' }
& $python (Join-Path $PSScriptRoot 'live_update.py') --source device --start --seconds 70
if ($LASTEXITCODE -ne 0) { throw '三态设备入口执行失败；未将现场项记为通过。' }
