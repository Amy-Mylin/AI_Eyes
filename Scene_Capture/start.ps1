$ErrorActionPreference = 'Stop'
# 历史走廊模型动态查看入口；不是三态现场更新入口。
$pythonPath = Join-Path $env:LOCALAPPDATA 'Temp/ai-eyes-local-3d-nov09/venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $pythonPath)) { throw '原重建 Python 环境缺失。请配置 numpy scipy numba pillow plyfile 后运行 server.py；静态对照页仍可直接打开。' }
& $pythonPath (Join-Path $PSScriptRoot 'server.py')
