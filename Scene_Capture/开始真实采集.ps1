$ErrorActionPreference = 'Stop'
# 历史单帧采集入口；三态现场更新请使用“开始三态现场更新.ps1”。
# 手动运行此入口即启动本轮60秒取流与录制，Q或Esc提前结束。
& (Join-Path $PSScriptRoot '.venv/Scripts/python.exe') (Join-Path $PSScriptRoot 'capture_windows.py') --start --seconds 60
