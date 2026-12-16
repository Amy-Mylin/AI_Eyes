Add-Type -AssemblyName System.Speech
$target='E:/AI_Eyes/Main_Control/spatial_check/assets/observation_recovery_v3'
New-Item -ItemType Directory -Path $target -Force | Out-Null
Copy-Item -Path 'E:/AI_Eyes/Main_Control/spatial_check/assets/observation_recovery_v2/*' -Destination $target
$phrases=[ordered]@{
 ground_seen='前下方看到一段平整表面，脚前到那里还没看全。'
 ground_blocked='前下方有凸起，请停下。'
 ground_restored='前下方这段表面重新露出，脚前到那里还没看全。'
}
$voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.SelectVoice('Microsoft Huihui Desktop')
$format=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
foreach($key in $phrases.Keys){$voice.SetOutputToWaveFile((Join-Path $target ($key+'.wav')),$format);$voice.Speak($phrases[$key]);$voice.SetOutputToNull()}
$voice.Dispose()
$phrases | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $target 'new_ground_phrases.json') -Encoding utf8
Write-Output 'offline_audio_generated_no_playback'