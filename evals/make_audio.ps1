# Synthesizes evals/audio/*.wav from manifest.json with Windows SAPI (16 kHz mono).
# Synthetic speech is cleaner than real calls, so WER from it is optimistic.
Add-Type -AssemblyName System.Speech
$dir = Join-Path $PSScriptRoot "audio"
$items = Get-Content (Join-Path $dir "manifest.json") -Raw | ConvertFrom-Json
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
foreach ($i in $items) {
    $s.SetOutputToWaveFile((Join-Path $dir $i.file), $fmt)
    $s.Speak($i.text)
    $s.SetOutputToNull()
}
$s.Dispose()
"wrote $($items.Count) files"
