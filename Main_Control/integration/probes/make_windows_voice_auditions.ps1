param([Parameter(Mandatory=$true)][string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$awaitMethod = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
    $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
if (-not $awaitMethod) { throw 'WinRT异步读取接口不可用' }
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$results = @()
foreach ($voiceInfo in [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices) {
    if ($voiceInfo.Language -ne 'zh-CN') { continue }
    $synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
    try {
        $synth.Voice = $voiceInfo
        $operation = $synth.SynthesizeTextToStreamAsync([string][char]0x505c + [char]0x4e0b + [char]0x3002)
        $task = $awaitMethod.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null, @($operation))
        $task.Wait()
        $speechStream = $task.Result
        $reader = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($speechStream)
        $name = 'windows_' + ($results.Count + 1) + '_raw.wav'
        $path = Join-Path $OutputDirectory $name
        $file = [System.IO.File]::Create($path)
        try { $reader.CopyTo($file) } finally { $file.Dispose(); $reader.Dispose() }
        $results += [pscustomobject]@{ Name=$voiceInfo.DisplayName; VoiceId=$voiceInfo.Id; Language=$voiceInfo.Language; Gender=[string]$voiceInfo.Gender; File=$name }
    } finally { $synth.Dispose() }
}
$results | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $OutputDirectory 'windows_voices.json') -Encoding UTF8
$results | ConvertTo-Json -Depth 4
