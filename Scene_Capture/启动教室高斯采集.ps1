[CmdletBinding()]
param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$port = 34726
$route = 'room_1794393062230'
$url = "http://127.0.0.1:$port/$route"
function Get-RoomState {
    try { return Invoke-RestMethod -Uri "$url/state" -TimeoutSec 2 }
    catch { return $null }
}
$state = Get-RoomState
if ($state -and -not $state.room_recovery) {
    throw '这个端口仍在运行旧采集页面，请先结束旧页面服务。'
}
if (-not $state) {
    $ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
    $session = 'room_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
    $remote = "cd /home/mylin/Desktop/Eyes/classroom_scan && OPENBLAS_NUM_THREADS=1 python3 -B app/room_recovery/box_scan_preview.py $session $port $route room"
    $arguments = @('-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-L',"127.0.0.1:${port}:127.0.0.1:${port}",'ai-eyes',('"'+$remote+'"'))
    $previewProcess = Start-Process -FilePath $ssh -ArgumentList $arguments -WindowStyle Hidden -PassThru
    foreach ($attempt in 1..12) {
        $state = Get-RoomState
        if ($state -and $state.room_recovery) { break }
        if ($previewProcess.HasExited) { break }
        Start-Sleep -Milliseconds 300
    }
    if (-not $state -or -not $state.room_recovery) {
        if (-not $previewProcess.HasExited) { $previewProcess.Kill() }
        throw '未连上计算盒的教室采集服务，请确认电脑与盒子网络连通。'
    }
}
$python = (Get-Command py.exe -ErrorAction Stop).Source
$worker = Join-Path $PSScriptRoot 'room_refine_worker.py'
$workerArguments = @('-3.11','-B',('"'+$worker+'"'),'--base',('"'+$url+'"'))
Start-Process -FilePath $python -ArgumentList $workerArguments -WindowStyle Hidden | Out-Null
if (-not $NoBrowser) { Start-Process $url }
Write-Output $url
