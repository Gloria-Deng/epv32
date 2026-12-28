param(
    [string]$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path,
    [string]$CredentialPath = (Join-Path $Repo '../04_本机运行/本机配置/board-ssh.xml'),
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$credential = Import-Clixml -LiteralPath $CredentialPath
$env:EPV32_DEMO_USER = $credential.UserName
$env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
try {
    Push-Location $Repo
    try {
        & $Python -X utf8 -B results/bench/night_road_next10/day14_resident_weight_buffer/run_board_validation.py 2>&1 |
            Tee-Object -FilePath results/bench/night_road_next10/day14_resident_weight_buffer/logs/board.txt
        if ($LASTEXITCODE) { throw "板端验证失败，退出码 $LASTEXITCODE" }
    } finally { Pop-Location }
} finally {
    Remove-Item Env:EPV32_DEMO_USER,Env:EPV32_DEMO_PASSWORD -ErrorAction SilentlyContinue
}
