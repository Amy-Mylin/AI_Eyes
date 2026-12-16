param([switch]$End)
$ErrorActionPreference = 'Stop'
$baseUrl = 'http://127.0.0.1:18861'
$storageRoot = Join-Path (Split-Path -Parent $PSScriptRoot) 'experience_stage1'

function Get-StageState {
    try {
        $value = Invoke-RestMethod "$baseUrl/state" -TimeoutSec 2
        if ($value.schema -ne 'eyes-stage1-panel.v1') {
            throw '端口被其他程序占用。'
        }
        return $value
    } catch {
        return $null
    }
}

function Find-StageBox {
    $addresses = @('192.168.2.72', '10.59.209.90')
    $hotspot = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -like '10.59.209.*' }
    if ($hotspot) { $addresses = @('10.59.209.90', '192.168.2.72') }
    foreach ($address in $addresses) {
        $probe = New-Object System.Diagnostics.Process
        $probe.StartInfo.FileName = 'ssh'
        $probe.StartInfo.Arguments = "-o HostName=$address -o BatchMode=yes -o ConnectTimeout=3 ai-eyes hostname"
        $probe.StartInfo.UseShellExecute = $false
        $probe.StartInfo.CreateNoWindow = $true
        $probe.StartInfo.RedirectStandardOutput = $true
        $probe.StartInfo.RedirectStandardError = $true
        try {
            $null = $probe.Start()
            if (-not $probe.WaitForExit(5000)) {
                $probe.Kill()
                continue
            }
            $name = $probe.StandardOutput.ReadToEnd().Trim()
            if ($probe.ExitCode -eq 0 -and $name -eq 'ai-eyes') {
                return $address
            }
        } finally {
            $probe.Dispose()
        }
    }
    throw '两个已知地址均无法连接，请确认计算盒已开机并与电脑连接同一网络。'
}

try {
    $state = Get-StageState
    if ($null -eq $state) {
        $address = Find-StageBox
        $null = & ssh -o "HostName=$address" -o BatchMode=yes -o ConnectTimeout=4 ai-eyes 'python3 -B /home/mylin/Desktop/Eyes/experience_stage1/start_panel_remote.py'
        if ($LASTEXITCODE -ne 0) { throw '无法连接计算盒，请确认同一网络。' }
        $bridge = Start-Process -FilePath ssh -WindowStyle Hidden -PassThru -ArgumentList @(
            '-N', '-L', '18861:127.0.0.1:18861',
            '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes',
            '-o', "HostName=$address",
            '-o', 'ServerAliveInterval=15', 'ai-eyes'
        )
        New-Item -ItemType Directory -Force -Path "$storageRoot/results" | Out-Null
        @{ pid = $bridge.Id; endpoint = $baseUrl; boxAddress = $address } | ConvertTo-Json |
            Set-Content -LiteralPath "$storageRoot/results/local_bridge.json" -Encoding utf8
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            Start-Sleep -Milliseconds 250
            $state = Get-StageState
            if ($null -ne $state) { break }
            if ($bridge.HasExited) { throw '连接通道已退出，请检查本机18861端口。' }
        }
        if ($null -eq $state) { throw '待机页尚未收到响应。' }
    }
    if ($End) {
        $page = (Invoke-WebRequest $baseUrl -UseBasicParsing -TimeoutSec 3).Content
        $match = [regex]::Match($page, "const token='([^']+)'")
        if (-not $match.Success) { throw '未取得本轮结束入口。' }
        $null = Invoke-RestMethod "$baseUrl/action" -Method Post -ContentType 'application/json' `
            -Headers @{ Origin = $baseUrl; 'X-Stage1-Token' = $match.Groups[1].Value } `
            -Body '{"action":"end"}' -TimeoutSec 3
        for ($attempt = 0; $attempt -lt 60; $attempt++) {
            $state = Get-StageState
            if ($state.phase -in @('standby', 'ended', 'error')) {
                Write-Host $state.text
                exit 0
            }
            Start-Sleep -Milliseconds 250
        }
        throw '结束请求已送达，尚待设备释放确认，请查看验收页面。'
    }
    Start-Process $baseUrl
    Write-Host '小鹿已打开。连接耳机，站定并由旁人保护后，点页面上的“开始”。'
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
