[CmdletBinding()]
param([switch]$NoBrowser,[switch]$StandingSweep)
$ErrorActionPreference='Stop'
$port=34742
if($StandingSweep){$port=34746}
$url="http://127.0.0.1:$port/"
function Get-ScanState {
    try { Invoke-RestMethod ($url+'state') -TimeoutSec 2 }
    catch { $null }
}
$state=Get-ScanState
if (-not $state) {
    $remote='cd /home/mylin/Desktop/Eyes/classroom_scan/app/online_connected; OPENBLAS_NUM_THREADS=1 python3 -B scan_server.py --port 34742 --capture /home/mylin/Desktop/Eyes/classroom_scan/results/room_20261114_123857_20261114_162657_e741b6d8 --results /home/mylin/Desktop/Eyes/classroom_scan/results/online_connected'
    if($StandingSweep){
        $remote='cd /home/mylin/Desktop/Eyes/classroom_scan/app/wearable_routes_preview && OPENBLAS_NUM_THREADS=1 python3 -B sweep_server.py --standing-sweep --port 34746 --capture /home/mylin/Desktop/Eyes/classroom_scan/results/online_connected --results /home/mylin/Desktop/Eyes/classroom_scan/results/standing_sweep'
    }
    $arguments=@('-T','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-L',"127.0.0.1:${port}:127.0.0.1:${port}",'ai-eyes',('"'+$remote+'"'))
    $process=Start-Process -FilePath (Get-Command ssh.exe).Source -ArgumentList $arguments -WindowStyle Hidden -PassThru
    foreach($attempt in 1..30) {
        Start-Sleep -Milliseconds 300
        $state=Get-ScanState
        if($state){break}
        if($process.HasExited){break}
    }
    if(-not $state){throw '连续建图服务未启动，请检查计算盒开机状态及电脑到ai-eyes的连接。'}
}
if($StandingSweep -and -not $state.standing_sweep){throw '该端口并非原地环扫服务。'}
if(-not $NoBrowser){Start-Process $url}
Write-Output $url
