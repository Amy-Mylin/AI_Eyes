$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
py -3.11 "$PSScriptRoot/qwen_realtime.py" --vad
exit $LASTEXITCODE
