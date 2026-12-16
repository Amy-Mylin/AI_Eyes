[CmdletBinding()]
param([switch]$NoBrowser)
$ErrorActionPreference='Stop'
$port=34747
$url="http://127.0.0.1:$port"
function Get-Library {
    try { (Invoke-RestMethod -Uri ($url+'/state') -TimeoutSec 2).pc_library } catch { $false }
}
if (-not (Get-Library)) {
    $python=(Get-Item -LiteralPath (Join-Path $PSScriptRoot '.venv-reconstruction/Scripts/python.exe')).FullName
    $entry=(Get-Item -LiteralPath (Join-Path $PSScriptRoot 'online_connected/local_review_server.py')).FullName
    $proc=Start-Process $python -ArgumentList @('-B',('"'+$entry+'"'),'--port',"$port") -WindowStyle Hidden -PassThru
    for ($i=0;$i -lt 32;$i++) { Start-Sleep -Milliseconds 250; if ((Get-Library) -or $proc.HasExited){break} }
}
if (-not (Get-Library)) {throw 'Local review library is unavailable.'}
$page=$url+'/routes.html'
$saved=Invoke-RestMethod -Uri ($url+'/notebook/catalog') -TimeoutSec 4
$latest=$saved | Where-Object {$_.mode -eq 'pc_refined'} | Select-Object -First 1
if ($latest -and $latest.id -match '^\d{8}_\d{6}_pc_refined_[0-9a-f]{8}$') {$page=$url+'/gaussian.html?id='+$latest.id}
if (-not $NoBrowser) {Start-Process $page}
Write-Output $page
