param(
    [string]$Repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path,
    [string]$FirmwareRoot = 'E:/codexproject/epv32_enhanced_rebuild_20261207/current12',
    [string]$Current10Root = 'E:/codexproject/day14_current10',
    [string]$WorkRoot = 'E:/codexproject/day14_resident_weight_buffer',
    [string]$Base = 'E:/codexproject/epv32_day8_night12_base/image12',
    [string]$Vivado = 'E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat',
    [string]$Toolchain = '',
    [string]$Verilator = '',
    [string]$Bash = '',
    [string]$Python = 'python',
    [string]$CredentialPath = (Join-Path $Repo '../04_本机运行/本机配置/board-ssh.xml'),
    [switch]$SkipBoard,
    [switch]$SkipVivado
)
$ErrorActionPreference = 'Stop'
if (-not $Toolchain) {
    $Toolchain = & $Python -X utf8 -B -c "import sys; sys.path.insert(0, r'$Repo/flow'); import toolchain_env as t; print(t.find_toolchain_dir() or '')"
}
if (-not $Verilator) {
    $Verilator = & $Python -X utf8 -B -c "import sys; sys.path.insert(0, r'$Repo/flow'); import toolchain_env as t; print(t.find_verilator_bin())"
}
if (-not $Bash) {
    $Bash = & $Python -X utf8 -B -c "import sys; sys.path.insert(0, r'$Repo/flow'); import toolchain_env as t; print(t.find_bash())"
}
$Result = Join-Path $Repo '03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer'
function Invoke-Python([string[]]$Arguments) {
    & $Python -X utf8 -B @Arguments
    if ($LASTEXITCODE) { throw "命令失败，退出码 $LASTEXITCODE：$Arguments" }
}
Push-Location $Repo
try {
    if (!(Test-Path -LiteralPath (Join-Path $Current10Root 'shared/resident.bin'))) {
        pwsh -NoProfile -File tools/build_shared_inference.ps1 -PrepareOnly -OutputDirectory $Current10Root -Python $Python -WeightBuffer resident
        if ($LASTEXITCODE) { throw "current10 固件构建失败" }
    }
    if (!(Test-Path -LiteralPath (Join-Path $Repo 'build/sim/epv32sim.exe'))) {
        & $Bash flow/build_sim.sh
        if ($LASTEXITCODE) { throw "默认仿真器构建失败" }
    }
    Invoke-Python @((Join-Path $Repo '02_验证与工具/flow/pynq_z2/build_resident.py'), $FirmwareRoot, '--gcc-bin', $Toolchain, '--image10-balanced-margin', '10')
    Invoke-Python @((Join-Path $Result 'verify_layout.py'), '--work', $FirmwareRoot, '--toolchain', $Toolchain)
    Invoke-Python @((Join-Path $Result 'verify_layout.py'), '--work', $Current10Root, '--toolchain', $Toolchain, '--output', (Join-Path $Result 'layout_verification_current10.json'), '--independent-address', '0x80006680', '--independent-unaligned')
    Invoke-Python @((Join-Path $Result 'run_resident_sim.py'), '--source', (Join-Path $FirmwareRoot 'shared'), '--work-root', (Join-Path $WorkRoot 'sim'), '--verilator', $Verilator)
    Invoke-Python @((Join-Path $Result 'run_current10_sim.py'), '--source', (Join-Path $Current10Root 'shared'), '--work-root', (Join-Path $WorkRoot 'sim_current10'), '--verilator', $Verilator)
    Invoke-Python @((Join-Path $Result 'lint_candidate.py'), '--tag', 'candidate')
    Invoke-Python @((Join-Path $Result 'prepare_encoding_rtl.py'), '--output', (Join-Path $WorkRoot 'encoding_rtl'))
    Invoke-Python @((Join-Path $Result 'verify_encoding.py'), '--rtl', (Join-Path $WorkRoot 'encoding_rtl'), '--work', (Join-Path $WorkRoot 'encoding_work'))
    $stageArgs = @((Join-Path $Result 'build_candidate.py'), '--firmware', (Join-Path $FirmwareRoot 'shared'),
        '--current10', (Join-Path $Current10Root 'shared'), '--work-root', $WorkRoot)
    if ($SkipVivado) {
        Invoke-Python ($stageArgs + @('--stage-only'))
    } else {
        Invoke-Python ($stageArgs + @('--base', $Base, '--vivado', $Vivado, '--target', 'all'))
    }
    if (!$SkipBoard) {
        $credential = Import-Clixml -LiteralPath $CredentialPath
        $env:EPV32_DEMO_USER = $credential.UserName
        $env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
        try {
            Invoke-Python @((Join-Path $Result 'run_board_validation.py'), '--work-root', $WorkRoot, '--sim', (Join-Path $WorkRoot 'sim'))
        } catch {
            Invoke-Python @((Join-Path $Result 'make_report.py'), '--allow-incomplete')
            throw
        } finally {
            Remove-Item Env:EPV32_DEMO_USER,Env:EPV32_DEMO_PASSWORD -ErrorAction SilentlyContinue
        }
    }
    $reportArgs = @()
    if ($SkipBoard) { $reportArgs += '--allow-incomplete' }
    Invoke-Python @((Join-Path $Result 'make_report.py')) + $reportArgs
} finally { Pop-Location }
