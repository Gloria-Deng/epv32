param(
    [string[]]$InputPath,
    [string]$SpeechTestRoot,
    [string]$OverlayDirectory,
    [ValidateSet('true','false')]
    [string]$PreferResident,
    [string]$BoardAddress = '192.168.2.99',
    [string]$CredentialPath,
    [switch]$HighResolution,
    [switch]$SinglePass,
    [string]$Python = 'python',
    [int]$SpeechBatchSize = 16,
    [switch]$Balanced,
    [switch]$Timings,
    [string[]]$SpeechReplay,
    [string]$TriggerConfig,
    [string]$Capture,
    [switch]$SpeechEvents,
    [string]$SpeechBundle,
    [switch]$OnDevice,
    [switch]$VerifyDevice,
    [string]$ImageTestPath,
    [string]$ImageResults,
    [string]$ImageModelDirectory,
    [string]$ImageReplayModelDirectory,
    [string]$SpeechProfile,
    [ValidateSet('Context','Tight','Detail','Aerial')]
    [string]$RoadFraming,
    [int]$RoadLocatorDevice,
    [switch]$RoadNoImageCache,
    [double[]]$RoadBox,
    [ValidateSet('Replay','Legacy')]
    [string]$RoadBoxMode = 'Replay',
    [string]$RoadLocatorModel,
    [ValidateSet('Legacy','Located')]
    [string]$RoadOutput = 'Legacy',
    [ValidateSet(1,2,3)]
    [int]$RoadMaxObjects = 1,
    [ValidateSet('Sequential','Batch')]
    [string]$RoadSubmit = 'Batch',
    [string]$AerialVisDroneModel,
    [ValidateSet('Car','Truck')]
    [string]$AerialTarget
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$repo = Split-Path -Parent $PSScriptRoot
if ([bool]$ImageTestPath -ne [bool]$ImageResults) {
    throw '运行图像测试集时，请同时指定 -ImageTestPath 和 -ImageResults。'
}
if ($ImageTestPath -and $SinglePass -and $Balanced) {
    throw '一次图像测试请选择 -Balanced 或 -SinglePass。'
}
$credentialFile = & (Join-Path $repo '02_验证与工具/板卡构建/resolve_board_credential.ps1') -CredentialPath $CredentialPath
$credential = Import-Clixml -LiteralPath $credentialFile
$options = @((Join-Path $PSScriptRoot 'run_shared_inference.py'))
if ($OverlayDirectory) { $options += @('--overlay-dir', $OverlayDirectory) }
if ($PreferResident) { $options += @('--prefer-resident', $PreferResident) }
if ($HighResolution) { $options += '--image-10' }
if ($ImageTestPath) { $options += @('--image-test', $ImageTestPath, '--image-results', $ImageResults) }
if ($ImageModelDirectory) { $options += @('--image-model-dir', $ImageModelDirectory) }
if ($ImageReplayModelDirectory) { $options += @('--image-replay-model-dir', $ImageReplayModelDirectory) }
if ($SinglePass) { $options += '--single' }
if ($Balanced) { $options += '--balanced' }
if ($Timings) { $options += '--timings' }
if ($SpeechTestRoot) { $options += @('--speech-test', $SpeechTestRoot) }
foreach ($recording in $SpeechReplay) { $options += @('--speech-replay', $recording) }
if ($OnDevice) { $options += '--on-device' }
if ($VerifyDevice) { $options += '--verify-device' }
if ($SpeechEvents) { $options += '--speech-events' }
if ($SpeechProfile) { $options += @('--speech-profile', $SpeechProfile) }
if ($RoadFraming) { $options += @('--road-framing', $RoadFraming.ToLowerInvariant()) }
if ($RoadNoImageCache) { $options += '--road-no-image-cache' }
if ($RoadLocatorModel) { $options += @('--road-locator-model', $RoadLocatorModel) }
if ($RoadOutput) { $options += @('--road-output', $RoadOutput.ToLowerInvariant()) }
if ($PSBoundParameters.ContainsKey('RoadMaxObjects')) { $options += @('--road-max-objects', "$RoadMaxObjects") }
if ($PSBoundParameters.ContainsKey('RoadSubmit')) { $options += @('--road-submit', $RoadSubmit.ToLowerInvariant()) }
if ($AerialVisDroneModel) { $options += @('--aerial-visdrone-model', $AerialVisDroneModel) }
if ($AerialTarget) { $options += @('--aerial-target', $AerialTarget.ToLowerInvariant()) }
if ($RoadBox) {
    if ($RoadBox.Count -ne 4) { throw '-RoadBox 依次接收左、上、宽、高四个像素值。' }
    $options += '--road-box'
    $options += @($RoadBox | ForEach-Object { $_.ToString([Globalization.CultureInfo]::InvariantCulture) })
    $options += @('--road-box-mode', $RoadBoxMode.ToLowerInvariant())
}
if ($PSBoundParameters.ContainsKey('RoadLocatorDevice')) {
    $options += @('--road-locator-device', "$RoadLocatorDevice")
}
if ($SpeechBundle) { $options += @('--speech-bundle', $SpeechBundle) }
if ($SpeechReplay -or $SpeechTestRoot) { $options += @('--speech-batch', "$SpeechBatchSize") }
if ($TriggerConfig) { $options += @('--trigger-config', $TriggerConfig) }
if ($Capture) { $options += @('--capture', $Capture) }
if ($InputPath) { $options += $InputPath }

$saved = @{}
foreach ($name in 'EPV32_DEMO_HOST', 'EPV32_DEMO_USER', 'EPV32_DEMO_PASSWORD') {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    $env:EPV32_DEMO_HOST = $BoardAddress
    $env:EPV32_DEMO_USER = $credential.UserName
    $env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
    & $Python -X utf8 -B @options
    if ($LASTEXITCODE) { throw "推理失败，退出码 $LASTEXITCODE。" }
} finally {
    foreach ($name in $saved.Keys) {
        if ($null -eq $saved[$name]) {
            Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
        }
    }
}
