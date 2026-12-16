[CmdletBinding()]
param([Parameter(Mandatory)][string]$Dataset,[Parameter(Mandatory)][string]$Output,
      [int]$Steps=8000,[int]$SplatLimit=500000,[int]$ShDegree=1)
$ErrorActionPreference='Stop'
$data=(Resolve-Path -LiteralPath $Dataset).Path
if (Test-Path -LiteralPath $Output) {throw 'Choose a new result directory.'}
$folder=(New-Item -ItemType Directory -Path $Output).FullName
$brush=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../vendor/brush/brush_app.exe')).Path
$arguments=@(('"'+$data+'"'),'--seed','42','--total-steps',"$Steps",'--sh-degree',"$ShDegree",
  '--max-splats',"$SplatLimit",'--refine-every','100','--growth-select-fraction','.2','--export-every',"$Steps",
  '--export-path',('"'+$folder+'"'),'--eval-split-every','10','--eval-every','2000','--eval-save-to-disk')
$timer=[Diagnostics.Stopwatch]::StartNew()
$info=New-Object Diagnostics.ProcessStartInfo
$info.FileName=$brush
$info.Arguments=$arguments -join ' '
$info.UseShellExecute=$false
$info.CreateNoWindow=$true
$info.RedirectStandardOutput=$true
$info.RedirectStandardError=$true
$process=[Diagnostics.Process]::Start($info)
$stdout=$process.StandardOutput.ReadToEndAsync()
$stderr=$process.StandardError.ReadToEndAsync()
$records=[System.Collections.Generic.List[object]]::new()
$gpuReadable=$true
while (-not $process.HasExited) {
    $process.Refresh()
    $dedicated=$null
    $shared=$null
    if ($gpuReadable) {
        try {
            $rows=Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -Filter ("Name LIKE 'pid_"+$process.Id+"_%'") | Where-Object {$_.Name -like ("pid_"+$process.Id+"_*")}
            if ($rows) {
                $dedicated=[long](($rows | Measure-Object -Property DedicatedUsage -Sum).Sum)
                $shared=[long](($rows | Measure-Object -Property SharedUsage -Sum).Sum)
            }
        } catch {$gpuReadable=$false}
    }
    $records.Add([pscustomobject]@{seconds=$timer.Elapsed.TotalSeconds;working_set_bytes=$process.WorkingSet64;
        private_bytes=$process.PrivateMemorySize64;gpu_dedicated_bytes=$dedicated;gpu_shared_bytes=$shared})
    [void]$process.WaitForExit(1400)
}
$process.WaitForExit()
$stdout.Result | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $folder 'stdout.log')
$stderr.Result | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $folder 'stderr.log')
$summary=[ordered]@{pid=$process.Id;exit_code=$process.ExitCode;seconds=$timer.Elapsed.TotalSeconds;
  data=$data;steps=$Steps;max_splats=$SplatLimit;sh_degree=$ShDegree;
  peak_working_set_bytes=($records | Measure-Object -Property working_set_bytes -Maximum).Maximum;
  peak_gpu_dedicated_bytes=($records | Where-Object {$null -ne $_.gpu_dedicated_bytes} | Measure-Object -Property gpu_dedicated_bytes -Maximum).Maximum;
  gpu_counter_readable=$gpuReadable;samples=$records}
$summary | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 -LiteralPath (Join-Path $folder 'profile.json')
Write-Output ("Brush exit "+$process.ExitCode+"; seconds "+[math]::Round($timer.Elapsed.TotalSeconds,1))
exit $process.ExitCode
