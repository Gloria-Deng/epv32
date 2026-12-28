param(
    [string]$CredentialPath = 'D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\04_本机运行\本机配置\board-ssh.xml',
    [string]$Python = 'C:\Users\lenovo\AppData\Local\Programs\Python\Python311\python.exe',
    [int]$Repeat = 12
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$credentialFile = & (Join-Path (Split-Path -Parent $here) '../../../flow/pynq_z2/resolve_board_credential.ps1') -CredentialPath $CredentialPath
$credential = Import-Clixml -LiteralPath $credentialFile
$names = @('EPV32_DEMO_HOST', 'EPV32_DEMO_USER', 'EPV32_DEMO_PASSWORD')
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $env:EPV32_DEMO_HOST = '192.168.2.99'
    $env:EPV32_DEMO_USER = $credential.UserName
    $env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
    & $Python -X utf8 -B (Join-Path $here 'run_board_validation.py') --repeat $Repeat 2>&1 |
        Tee-Object -FilePath (Join-Path $here 'board_validation.log')
    if ($LASTEXITCODE) { throw "板端验证失败，退出码 $LASTEXITCODE。" }
} finally {
    foreach ($name in $names) {
        if ($null -eq $saved[$name]) { Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process') }
    }
}
