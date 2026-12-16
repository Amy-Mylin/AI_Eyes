param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$projectRoot = Split-Path -Parent $PSScriptRoot
$existingStart = Join-Path $projectRoot 'AI_Visualization\start.ps1'
$baseUrl = 'http://127.0.0.1:4321'
$pageUrl = "$baseUrl/classroom.html"

function Get-ClassroomState {
    $response = Invoke-RestMethod "$baseUrl/api/classroom" -TimeoutSec 3
    if ($response -is [string]) { return ($response | ConvertFrom-Json) }
    return $response
}

try {
    if (-not (Test-Path -LiteralPath $existingStart)) {
        throw '找不到现有教室启动脚本，请把本文件保留在项目的“启动”文件夹中。'
    }
    foreach ($command in @('node', 'npm.cmd', 'ssh', 'powershell.exe')) {
        $null = Get-Command $command -ErrorAction Stop
    }
    if ($CheckOnly) {
        Write-Host "检查通过：项目路径与启动依赖齐全，入口 $pageUrl。未启动相机。"
        exit 0
    }

    Write-Host '正在打开计算盒 D435i 实时画面……'
    # 复用当前主控入口，版本及声音设置跟随现行教室程序。
    $previousPort = $env:PORT
    try {
        $env:PORT = '4321'
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $existingStart -Classroom -NoBrowser
        if ($LASTEXITCODE -ne 0) { throw '教室服务启动失败，请查看上方提示。' }
    } finally {
        $env:PORT = $previousPort
    }

    $state = Get-ClassroomState
    if ($state.processActive) {
        # 已有轮次仅打开页面，不重启、停止或改变正在进行的测试。
        Write-Host '当前已有会话，正在打开该会话页面；如已暂停，可在页面点“继续”。'
        Start-Process $pageUrl
        exit 0
    }

    $null = Invoke-RestMethod "$baseUrl/api/classroom/control" -Method Post `
        -Headers @{ Origin = $baseUrl } -ContentType 'application/json' `
        -Body '{"action":"start","mode":"live"}' -TimeoutSec 5
    Start-Process $pageUrl

    # 只接受盒端报告或实时帧作为启动结果，不把请求成功写成设备已出图。
    for ($attempt = 0; $attempt -lt 25; $attempt++) {
        Start-Sleep -Milliseconds 400
        $state = Get-ClassroomState
        if ($state.current) {
            Write-Host '实时画面已收到。结束使用时，请点页面上的“结束”释放相机。'
            exit 0
        }
        if ($state.phase -in @('error', 'ended') -or -not $state.processActive) {
            throw "相机尚未启动：$($state.message)。请查看页面状态，并确认计算盒已联网、相机未被其他程序占用。"
        }
    }
    Write-Host '启动请求已发送，尚未确认收到实时画面，请查看页面状态。'
    Write-Host '结束使用时请点“结束”；只关闭网页不会停止相机。'
} catch {
    Write-Host "启动失败：$($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
