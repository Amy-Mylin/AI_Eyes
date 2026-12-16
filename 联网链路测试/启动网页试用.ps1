$ErrorActionPreference = 'Stop'
$webRoot = Join-Path $PSScriptRoot '网页试用'
$webUrl = 'http://127.0.0.1:18777/'
$running = $false
try {
    $status = Invoke-RestMethod ($webUrl + 'api/status') -TimeoutSec 2
    $running = $status.model -eq 'qwen3.8-omni-flash-realtime'
} catch {}
if (-not $running) {
    $pythonBin = py -3.11 -c 'import sys; print(sys.executable)'
    $serverFile = Join-Path $webRoot 'server.py'
    $serverProcess = Start-Process -FilePath $pythonBin -ArgumentList @('-u', ('"' + $serverFile + '"')) -WorkingDirectory $webRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $webRoot 'server.stdout.log') -RedirectStandardError (Join-Path $webRoot 'server.stderr.log') -PassThru
    $serverProcess.Id | Set-Content (Join-Path $webRoot 'server.pid')
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try { Invoke-RestMethod ($webUrl + 'api/status') -TimeoutSec 1 | Out-Null; break } catch { Start-Sleep -Milliseconds 100 }
    }
}
Start-Process $webUrl
