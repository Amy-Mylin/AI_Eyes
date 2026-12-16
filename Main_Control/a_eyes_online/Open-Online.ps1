param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$url = 'http://127.0.0.1:18779'
$sshOptions = @('-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5')
function Test-OnlineBox {
    try {
        $s = Invoke-RestMethod ($url + '/api/status') -TimeoutSec 2
        return $s.app -eq 'ai-eyes-box-online'
    } catch { return $false }
}
try {
    if (-not (Test-OnlineBox)) {
        $target = @('ai-eyes')
        $start = '/home/mylin/Desktop/A_Eyes_Online/start.sh --server'
        & ssh.exe @sshOptions @target $start
        if ($LASTEXITCODE -eq 255) {
            # 地址变化时使用局域网名称，仍沿用 ai-eyes 的既有主机密钥校验。
            $target = @('-o','HostName=ai-eyes.local','ai-eyes')
            & ssh.exe @sshOptions @target $start
        }
        if ($LASTEXITCODE -eq 255) {
            throw '连不上计算盒。请确认盒子已开机，并和电脑接入同一个能互通的网络。'
        }
        if ($LASTEXITCODE -ne 0) { throw "已连接计算盒，但联网服务启动失败（退出码 $LASTEXITCODE）。" }
        $forward = @('-N','-T','-L','127.0.0.1:18779:127.0.0.1:18779',
            '-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=2')
        $tunnel = Start-Process -FilePath ssh.exe -WindowStyle Hidden -PassThru -ArgumentList ($forward + $sshOptions + $target)
        for ($i=0; $i -lt 25; $i++) {
            if (Test-OnlineBox) { break }
            if ($tunnel.HasExited) { throw '盒端服务已启动，但本机网页连接没有建立。' }
            Start-Sleep -Milliseconds 180
        }
        if (-not (Test-OnlineBox)) {
            if (-not $tunnel.HasExited) { $tunnel.Kill() }
            throw '盒端服务已启动，但本机网页未响应。'
        }
    }
    if (-not $NoBrowser) { Start-Process ($url + '/') }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
