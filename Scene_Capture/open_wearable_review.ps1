[CmdletBinding()]
param([switch]$NoBrowser)
$ErrorActionPreference='Stop'
$port=34748
$server="http://127.0.0.1:$port"
function Get-ReviewState {
    try { Invoke-RestMethod -Uri ($server+'/state') -TimeoutSec 2 } catch { $null }
}
$state=Get-ReviewState
if (-not $state) {
    $base='/home/mylin/Desktop/Eyes/classroom_scan'
    $config='/home/mylin/Downloads/peizhi/classroom_scan_offline_preview'
    $remote="cd $base/app/wearable_routes_preview && OPENBLAS_NUM_THREADS=1 python3 -B scan_server.py --port $port --results $base/results/wearable_routes_preview --archive $base/results/online_connected --capture $base/results/online_connected --parameters $config/parameters.txt --shared-parameters $config/shared-replay.txt"
    $argsList=@('-T','-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-L',"127.0.0.1:${port}:127.0.0.1:${port}",'ai-eyes',('"'+$remote+'"'))
    $client=Start-Process -FilePath (Get-Command ssh.exe).Source -ArgumentList $argsList -WindowStyle Hidden -PassThru
    for ($i=0;$i -lt 60;$i++) {
        Start-Sleep -Milliseconds 350
        $state=Get-ReviewState
        if ($state -or $client.HasExited) { break }
    }
}
if (-not $state.offline_preview) { throw 'Offline review on port 34748 is unavailable. Check the compute box and SSH connection.' }
$url=$server+'/routes.html'
if (-not $NoBrowser) {Start-Process $url}
Write-Output $url
