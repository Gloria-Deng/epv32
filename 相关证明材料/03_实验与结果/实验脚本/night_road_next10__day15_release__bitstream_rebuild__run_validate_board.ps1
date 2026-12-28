param(
    [string]$Data,
    [string]$CredentialPath,
    [string]$Python = 'python',
    [string]$OutputDirectory,
    [string]$WorkRoot
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../../../..')).Path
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
    $arguments = @('-X', 'utf8', '-B', (Join-Path $PSScriptRoot 'validate_board.py'))
    if ($Data) { $arguments += @('--data', $Data) }
    if ($OutputDirectory) { $arguments += @('--out', $OutputDirectory) }
    if ($WorkRoot) { $arguments += @('--work-root', $WorkRoot) }
    & $Python @arguments
    if ($LASTEXITCODE) { throw "新位流板端核对失败，退出码 $LASTEXITCODE。" }
} finally {
    foreach ($name in $names) {
        if ($null -eq $saved[$name]) { Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($saved[$name], $name, 'Process') }
    }
}
