Add-Type -AssemblyName System.Speech
$dir = Join-Path (Split-Path $PSScriptRoot) "data\samples\wer"
$refs = Get-Content (Join-Path $dir "refs.json") -Raw | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
foreach ($p in $refs.PSObject.Properties) {
  $s.SetOutputToWaveFile((Join-Path $dir "$($p.Name).wav"))
  $s.Speak($p.Value)
}
$s.Dispose()
