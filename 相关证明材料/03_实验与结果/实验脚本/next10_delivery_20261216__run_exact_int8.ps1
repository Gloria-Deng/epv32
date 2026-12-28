param(
    [Parameter(Mandatory = $true)][string]$InputNpz,
    [Parameter(Mandatory = $true)][string]$Output,
    [Parameter(Mandatory = $true)][string]$OverlayDirectory,
    [string]$CredentialPath,
    [string]$Python = 'python',
    [int]$BatchSize = 32
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$credentialFile = & (Join-Path $repo '02_验证与工具/flow/pynq_z2/resolve_board_credential.ps1') -CredentialPath $CredentialPath
$credential = Import-Clixml -LiteralPath $credentialFile
$saved = @{}
foreach ($name in 'EPV32_DEMO_HOST', 'EPV32_DEMO_USER', 'EPV32_DEMO_PASSWORD') {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    $env:EPV32_DEMO_HOST = '192.168.2.99'
    $env:EPV32_DEMO_USER = $credential.UserName
    $env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
    & $Python -B (Join-Path $PSScriptRoot 'run_exact_int8.py') --input $InputNpz --output $Output --overlay-dir $OverlayDirectory --batch-size $BatchSize
    if ($LASTEXITCODE) { throw "道路 INT8 实板复核失败，退出码 $LASTEXITCODE。" }
} finally {
    foreach ($name in $saved.Keys) {
        if ($null -eq $saved[$name]) {
            Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
        }
    }
}
