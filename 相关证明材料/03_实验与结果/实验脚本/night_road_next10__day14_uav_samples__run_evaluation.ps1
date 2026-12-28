param(
    [string]$CredentialPath = 'D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\04_本机运行\本机配置\board-ssh.xml',
    [string]$Python = 'python',
    [string]$DataRoot,
    [string]$Workspace,
    [switch]$HostOnly
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = (Resolve-Path (Join-Path $here '../../../../..')).Path
$credentialFile = & (Join-Path $workspace '01_项目源库_整合版/flow/pynq_z2/resolve_board_credential.ps1') -CredentialPath $CredentialPath
$credential = Import-Clixml -LiteralPath $credentialFile
$names = @('EPV32_DEMO_HOST', 'EPV32_DEMO_USER', 'EPV32_DEMO_PASSWORD')
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $env:EPV32_DEMO_HOST = '192.168.2.99'
    $env:EPV32_DEMO_USER = $credential.UserName
    $env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
    $arguments = @('-X', 'utf8', '-B', (Join-Path $here 'evaluate.py'))
    if ($HostOnly) {
        $arguments += '--host-only'
        $arguments += '--out'
        $arguments += (Join-Path $here 'evaluation_host')
    } else {
        $arguments += '--out'
        $arguments += (Join-Path $here 'evaluation_board')
    }
    if ($DataRoot) {
        $arguments += '--data-root'
        $arguments += $DataRoot
    }
    if ($Workspace) {
        $arguments += '--workspace'
        $arguments += $Workspace
    }
    & $Python @arguments
    if ($LASTEXITCODE) { throw "道路评估失败，退出码 $LASTEXITCODE。" }
} finally {
    foreach ($name in $names) {
        if ($null -eq $saved[$name]) { Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process') }
    }
}
