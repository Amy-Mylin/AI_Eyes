param(
    [switch]$NoBrowser,
    [switch]$Stop,
    [switch]$Campus,
    [switch]$Classroom,
    [switch]$Competition
)

$ErrorActionPreference = 'Stop'
$codeRoot = Join-Path $PSScriptRoot 'View_Code'
$localRoot = Join-Path $codeRoot '.local'
$serverEntry = Join-Path $codeRoot 'server\main.ts'
$pidFile = Join-Path $localRoot $(if ($Competition) { 'competition-server.pid' } elseif ($Classroom) { 'classroom-server.pid' } else { 'server.pid' })
$dashboardPort = if ($env:PORT) { [int]$env:PORT } elseif ($Classroom) { 4321 } elseif ($Competition) { 4322 } else { 4317 }
$dashboardUrl = "http://127.0.0.1:$dashboardPort"
if (([int]$Campus.IsPresent + [int]$Classroom.IsPresent + [int]$Competition.IsPresent) -gt 1) {
    throw '一次只能选择一个大屏入口。'
}
$openUrl = if ($Competition) { "$dashboardUrl/competition.html" } elseif ($Classroom) { "$dashboardUrl/classroom.html" } elseif ($Campus) { "$dashboardUrl/campus.html" } else { $dashboardUrl }

if ($Stop) {
    if (-not (Test-Path -LiteralPath $pidFile)) {
        Write-Host '没有由启动脚本记录的服务进程。'
        exit 0
    }
    $dashboardProcessId = [int](Get-Content -LiteralPath $pidFile -Raw)
    $dashboardProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $dashboardProcessId"
    if ($dashboardProcess -and $dashboardProcess.CommandLine.Contains($serverEntry)) {
        Stop-Process -Id $dashboardProcessId
        Write-Host '大屏服务已停止。'
    } else {
        Write-Host '记录的进程已经退出，未停止其他进程。'
    }
    Remove-Item -LiteralPath $pidFile
    exit 0
}

$nodePath = (Get-Command node -ErrorAction Stop).Source
$npmPath = (Get-Command npm.cmd -ErrorAction Stop).Source
$version = [version]((& $nodePath -p 'process.versions.node').Trim())
if ($version -lt [version]'22.12.0') {
    throw '此项目使用 Node.js 22.12 或更新版本，请先安装对应运行环境。'
}

# 比赛页使用独立本机端口，重复启动复用新版服务，旧服务占用时选下一个。
if ($Competition) {
    $candidatePorts = @($dashboardPort) + @(4322..4332) | Select-Object -Unique
    $selectedPort = $null
    foreach ($candidatePort in $candidatePorts) {
        try {
            $candidateHealth = Invoke-RestMethod "http://127.0.0.1:$candidatePort/api/health" -TimeoutSec 1
        } catch {
            $candidateHealth = $null
        }
        if ($candidateHealth.role -eq 'visualization-only' -and $candidateHealth.competitionVersion -eq 1) {
            $selectedPort = $candidatePort
            break
        }
        $probe = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $candidatePort)
        try {
            $probe.Start()
            $selectedPort = $candidatePort
        } catch {
            # 端口属于其他进程，继续寻找可用的本机端口。
        } finally {
            $probe.Stop()
        }
        if ($null -ne $selectedPort) { break }
    }
    if ($null -eq $selectedPort) { throw '比赛展示端口暂不可用，请查看当前运行的本机服务。' }
    $dashboardPort = $selectedPort
    $dashboardUrl = "http://127.0.0.1:$dashboardPort"
    $openUrl = "$dashboardUrl/competition.html"
}

try {
    $health = Invoke-RestMethod "$dashboardUrl/api/health" -TimeoutSec 2
} catch {
    $health = $null
}
if ($health -and $health.role -eq 'visualization-only') {
    if ($Campus -and $health.campusDetailsVersion -ne 1) {
        throw '当前端口运行旧版大屏。请先手动停止大屏，再启动校园入口。'
    }
    if ($Classroom -and $health.classroomVersion -ne 1) {
        throw '当前端口运行旧版大屏。请先手动停止大屏，再启动教室入口。'
    }
    if ($Competition -and $health.competitionVersion -ne 1) {
        throw '当前端口运行旧版大屏。请先手动停止大屏，再启动比赛展示入口。'
    }
    Write-Host "大屏已经运行：$dashboardUrl"
    if (-not $NoBrowser) { Start-Process $openUrl }
    exit 0
}

Push-Location $codeRoot
try {
    if (-not (Test-Path -LiteralPath (Join-Path $codeRoot 'node_modules\tsx'))) {
        Write-Host '首次启动，按锁定版本安装依赖……'
        & $npmPath ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw '依赖安装失败，请检查网络后重试。' }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $codeRoot 'dist\index.html')) -or
        ($Competition -and -not (Test-Path -LiteralPath (Join-Path $codeRoot 'dist\competition.html')))) {
        & $npmPath run build
        if ($LASTEXITCODE -ne 0) { throw '前端构建失败，请检查输出。' }
    }
    New-Item -ItemType Directory -Force $localRoot | Out-Null
    $previousDashboardPort = $env:PORT
    try {
        $env:PORT = [string]$dashboardPort
        $previousDashboardHost = $env:HOST
        if ($Competition) { $env:HOST = '127.0.0.1' }
        $serverProcess = Start-Process -FilePath $nodePath `
        -ArgumentList @('--import', 'tsx', ('"' + $serverEntry + '"')) `
        -WorkingDirectory $codeRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $localRoot $(if ($Competition) { 'competition-server.log' } elseif ($Classroom) { 'classroom-server.log' } else { 'server.log' })) `
        -RedirectStandardError (Join-Path $localRoot $(if ($Competition) { 'competition-server-error.log' } elseif ($Classroom) { 'classroom-server-error.log' } else { 'server-error.log' }))
    } finally {
        $env:PORT = $previousDashboardPort
        if ($Competition) { $env:HOST = $previousDashboardHost }
    }
    Set-Content -LiteralPath $pidFile -Value $serverProcess.Id -Encoding Ascii
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        Start-Sleep -Milliseconds 200
        if ($serverProcess.HasExited) { break }
        try {
            $health = Invoke-RestMethod "$dashboardUrl/api/health" -TimeoutSec 1
            if ($health.role -eq 'visualization-only') {
                $ready = $true
                break
            }
        } catch {
            # 服务初始化期间继续等待，不把短暂的连接失败当作硬件故障。
        }
    }
    if (-not $ready) {
        throw '大屏未就绪，请查看 View_Code\.local\server-error.log。'
    }
    if ($Campus -and $health.campusDetailsVersion -ne 1) {
        throw '当前端口运行旧版大屏。请先手动停止大屏，再启动校园入口。'
    }
    if ($Classroom -and $health.classroomVersion -ne 1) {
        throw '当前端口运行旧版大屏。请先手动停止大屏，再启动教室入口。'
    }
    if ($Competition -and $health.competitionVersion -ne 1) {
        throw '当前端口运行旧版大屏。请先手动停止大屏，再启动比赛展示入口。'
    }
    Write-Host "大屏已启动：$dashboardUrl"
    Write-Host '当前等待真实设备数据；关闭网页不会关闭服务。'
    if (-not $NoBrowser) { Start-Process $openUrl }
} finally {
    Pop-Location
}
