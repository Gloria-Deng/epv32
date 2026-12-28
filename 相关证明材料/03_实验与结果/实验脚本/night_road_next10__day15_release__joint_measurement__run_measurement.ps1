param(
    [string]$CredentialPath,
    [string]$Python = 'python',
    [string]$OutputDirectory,
    [string]$DataRoot,
    [string]$Workspace,
    [string[]]$Config,
    [int]$Repeats = 5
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
    $arguments = @('-X', 'utf8', '-B', (Join-Path $here 'measure.py'), '--repeats', "$Repeats")
    if ($OutputDirectory) { $arguments += @('--out', $OutputDirectory) }
    if ($DataRoot) { $arguments += @('--data-root', $DataRoot) }
    if ($Workspace) { $arguments += @('--workspace', $Workspace) }
    if ($Config) {
        foreach ($item in $Config) { $arguments += @('--config', $item) }
    }
    & $Python @arguments
    if ($LASTEXITCODE) { throw "联合测量失败，退出码 $LASTEXITCODE。" }
} finally {
    foreach ($name in $names) {
        if ($null -eq $saved[$name]) { Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($saved[$name], $name, 'Process') }
    }
}
