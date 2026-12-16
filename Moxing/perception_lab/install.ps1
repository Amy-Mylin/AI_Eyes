$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.cache\pip'
$env:TEMP = Join-Path $PSScriptRoot '.cache'
$env:TMP = $env:TEMP
$wheel = Join-Path $PSScriptRoot '.cache\wheels\torch-2.9.1+cu128-cp311-cp311-win_amd64.whl'
$deadline = (Get-Date).AddMinutes(25)
# 只等待本工程下载文件；校验失败时绝不安装残缺权重或依赖。
while (!(Test-Path -LiteralPath $wheel) -or (Get-Item -LiteralPath $wheel).Length -ne 2862053760) {
    if ((Get-Date) -gt $deadline) { throw 'PyTorch下载未在时限内完成' }
    Start-Sleep -Seconds 3
}
$hash = (Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne '633005a3700e81b5be0df2a7d3c1d48aced23ed927653797a3bd2b144a3aeeb6') {
    throw 'PyTorch官方SHA256校验失败'
}
$visionWheel = 'https://download.pytorch.org/whl/cu128/torchvision-0.24.1%2Bcu128-cp311-cp311-win_amd64.whl'
# 锁定全部间接依赖；torchvision也明确使用相同CUDA发行版。
& '.\.venv\Scripts\python.exe' -m pip install $wheel $visionWheel `
    --requirement requirements-lock.txt `
    --index-url https://pypi.org/simple --disable-pip-version-check `
    --report results\evidence\installed-dependencies.json
if ($LASTEXITCODE -ne 0) { throw '依赖安装失败' }
& '.\.venv\Scripts\python.exe' -m pip freeze | Set-Content -Encoding utf8 requirements-lock.txt
& '.\.venv\Scripts\python.exe' -m pip check
