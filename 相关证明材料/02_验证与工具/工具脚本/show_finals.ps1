param([switch]$Single12, [int]$Sample = 0, [string]$CredentialPath)
$ErrorActionPreference = 'Stop'
$oldUser = $env:EPV32_DEMO_USER
$oldPassword = $env:EPV32_DEMO_PASSWORD
try {
    $file = & "$PSScriptRoot/../flow/pynq_z2/resolve_board_credential.ps1" -CredentialPath $CredentialPath
    $credential = Import-Clixml -LiteralPath $file
    $env:EPV32_DEMO_USER = $credential.UserName
    $env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
    $selection = if ($Single12) { "--single12" } else { $Sample }
    $python = Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) { $python = 'python' }
    & $python "$PSScriptRoot/finals_show.py" $selection
    exit $LASTEXITCODE
} finally {
    $env:EPV32_DEMO_USER = $oldUser
    $env:EPV32_DEMO_PASSWORD = $oldPassword
}
