param(
    [Parameter(Mandatory = $true)][string]$Data,
    [string]$CredentialPath,
    [string]$Python = 'python',
    [string]$OutputDirectory,
    [int]$PairedSamples = 64,
    [int]$BatchSize = 32,
    [int]$Limit
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = (Resolve-Path (Join-Path $here '../../../../..')).Path
if (-not $CredentialPath) { $CredentialPath = Join-Path $repoRoot '../04_本机运行/本机配置/board-ssh.xml' }
$credentialFile = & (Join-Path $repoRoot '02_验证与工具/flow/pynq_z2/resolve_board_credential.ps1') -CredentialPath $CredentialPath
$credential = Import-Clixml -LiteralPath $credentialFile
$names = @('EPV32_DEMO_HOST', 'EPV32_DEMO_USER', 'EPV32_DEMO_PASSWORD')
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $env:EPV32_DEMO_HOST = '192.168.2.99'
    $env:EPV32_DEMO_USER = $credential.UserName
    $env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
    $arguments = @('-X', 'utf8', '-B', (Join-Path $here 'measure_eight_sources.py'), '--data', $Data,
                   '--paired-samples', "$PairedSamples", '--batch-size', "$BatchSize")
    if ($OutputDirectory) { $arguments += @('--out', $OutputDirectory) }
    if ($Limit) { $arguments += @('--limit', "$Limit") }
    & $Python @arguments
    if ($LASTEXITCODE) { throw "八来源测量失败，退出码 $LASTEXITCODE。" }
} finally {
    foreach ($name in $names) {
        if ($null -eq $saved[$name]) { Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($saved[$name], $name, 'Process') }
    }
}
