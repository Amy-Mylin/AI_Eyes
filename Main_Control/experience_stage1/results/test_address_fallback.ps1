$ErrorActionPreference = 'Stop'
function Get-NetIPAddress { @() }
function Find-StageBox {
    $addresses = @('10.59.209.90', '192.168.2.72')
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
Find-StageBox