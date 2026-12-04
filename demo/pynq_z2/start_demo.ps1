param(
    [string]$BoardAddress = '192.168.2.99',
    [int]$Port,
    [switch]$Open,
    [switch]$SamplesOnly,
    [switch]$AutoTile,
    [switch]$Quadrants,
    [double]$LiveImageClock,
    [string]$LiveImageFolder,
    [string]$OverlayDirectory,
    [string]$CredentialPath
)

$ErrorActionPreference = 'Stop'
$credentialFile = & (Join-Path $PSScriptRoot '../../flow/pynq_z2/resolve_board_credential.ps1') -CredentialPath $CredentialPath
$credential = Import-Clixml -LiteralPath $credentialFile
$env:EPV32_DEMO_HOST = $BoardAddress
$env:EPV32_DEMO_USER = $credential.UserName
$env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
$options = @()
if ($PSBoundParameters.ContainsKey('Port')) { $options += @('--port', $Port) }
if ($Open) { $options += '--open' }
if ($SamplesOnly) { $options += '--samples-only' }
if ($AutoTile) { $options += '--autotile' }
if ($Quadrants) { $options += '--quadrants' }
if ($PSBoundParameters.ContainsKey('LiveImageClock')) {
    $options += @('--live-image-clock', $LiveImageClock.ToString('G', [Globalization.CultureInfo]::InvariantCulture))
}
if ($LiveImageFolder) { $options += @('--live-image-folder', $LiveImageFolder) }
if ($OverlayDirectory) {
    $options += @('--overlay-dir', (Resolve-Path -LiteralPath $OverlayDirectory).Path)
}

try {
    & python (Join-Path $PSScriptRoot 'server.py') @options
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
} finally {
    Remove-Item Env:EPV32_DEMO_HOST,Env:EPV32_DEMO_USER,Env:EPV32_DEMO_PASSWORD -ErrorAction SilentlyContinue
}
