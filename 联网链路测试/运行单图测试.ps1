$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
py -3.11 "$PSScriptRoot/ask_image.py" --silent
if ($LASTEXITCODE -ne 0) {
    Write-Host '本轮未取得完整联网回答，具体原因已记录到 数据 下的 result.json。'
}
exit $LASTEXITCODE
