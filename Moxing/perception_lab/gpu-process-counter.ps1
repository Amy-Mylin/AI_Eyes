$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# 只读本工程长测进程的WDDM计数器，作为NVML单进程缺失时的辅助观测。
$candidates = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -like '*video.py*--out results\stability_30min*'
})
$candidateIds = @($candidates.ProcessId)
$targetProcess = $candidates | Where-Object { $_.ParentProcessId -in $candidateIds } | Select-Object -First 1
if (!$targetProcess) { throw '没有找到本工程正在运行的长测进程' }
$targetProcessId = $targetProcess.ProcessId
$paths = (Get-Counter -ListSet 'GPU Process Memory').PathsWithInstances | Where-Object {
    $_ -like "*pid_${targetProcessId}_*" -and ($_ -like '*Dedicated Usage' -or $_ -like '*Shared Usage')
}
if (!$paths) { throw '该进程没有可读的GPU内存计数器' }
$writer = [System.IO.StreamWriter]::new((Join-Path $PSScriptRoot 'results\stability_30min\wddm_process_memory.jsonl'))
$writer.AutoFlush = $true
$started = Get-Date
$deadline = $started.AddMinutes(15)
$allSamples = [System.Collections.Generic.List[object]]::new()
try {
    while ((Get-Date) -lt $deadline -and (Get-Process -Id $targetProcessId -ErrorAction SilentlyContinue)) {
        $sample = Get-Counter -Counter $paths -ErrorAction SilentlyContinue
        if ($sample) {
            $row = [ordered]@{
                time = (Get-Date).ToString('o')
                process_id = $targetProcessId
                samples = @($sample.CounterSamples | Select-Object Path,CookedValue)
            }
            $writer.WriteLine(($row | ConvertTo-Json -Depth 5 -Compress))
            $allSamples.Add($row)
        }
        Start-Sleep -Seconds 1
    }
}
finally {
    $writer.Dispose()
}
$dedicated = @($allSamples | ForEach-Object { $_.samples } | Where-Object { $_.Path -like '*dedicated usage' } | ForEach-Object CookedValue)
$shared = @($allSamples | ForEach-Object { $_.samples } | Where-Object { $_.Path -like '*shared usage' } | ForEach-Object CookedValue)
[ordered]@{
    started = $started.ToString('o')
    finished = (Get-Date).ToString('o')
    process_id = $targetProcessId
    snapshots = $allSamples.Count
    peak_observed_dedicated_bytes = ($dedicated | Measure-Object -Maximum).Maximum
    peak_observed_shared_bytes = ($shared | Measure-Object -Maximum).Maximum
    scope = 'Late steady-state only; not cold-start or whole-run peak; WDDM counters are auxiliary'
    counter_caveat_source = 'https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/gpu-process-memory-counters-report-wrong-value'
} | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 results\stability_30min\wddm_summary.json
