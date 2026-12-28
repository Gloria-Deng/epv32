param(
    [Parameter(Mandatory = $true)][string]$Work,
    [Parameter(Mandatory = $true)][string]$MixedRecording,
    [string]$CredentialPath
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$runner = Join-Path $root '02_验证与工具/tools/run_shared_inference.ps1'
$plan = Get-Content (Join-Path $PSScriptRoot 'meeting_plan.json') -Raw | ConvertFrom-Json
$wavs = @($plan.ami.test | ForEach-Object { Join-Path $Work "audio/$_.Array1-01.wav" })
$wavs += $MixedRecording

foreach ($model in 'official', 'dense', 'uniform') {
    $options = @{}
    if ($CredentialPath) { $options.CredentialPath = $CredentialPath }
    if ($model -eq 'official') {
        $options.SpeechProfile = 'official'
    } else {
        $layout = if ($model -eq 'dense') { 'short-reply' } else { 'original' }
        $options.SpeechEvents = $true
        $options.SpeechBundle = (Get-Content (Join-Path $Work "${layout}_selected.txt") -Raw).Trim()
        $options.OverlayDirectory = Join-Path $Work "$model/shared"
    }
    for ($i = 0; $i -lt $wavs.Count; $i++) {
        $capture = Join-Path $Work "${model}_$($i + 1).txt"
        $complete = (Test-Path -LiteralPath $capture) -and
            ((Get-Content -LiteralPath $capture -Tail 1) -eq 'EPV32_PYNQ_OK')
        if (!$complete) {
            & $runner -SpeechBatchSize 128 -SpeechReplay $wavs[$i] -Capture $capture @options
        }
    }
}
