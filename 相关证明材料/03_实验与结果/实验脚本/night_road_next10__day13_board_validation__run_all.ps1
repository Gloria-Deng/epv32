param(
    [string]$Python = 'C:\Users\lenovo\AppData\Local\Programs\Python\Python311\python.exe',
    [string]$CredentialPath = 'D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\04_本机运行\本机配置\board-ssh.xml',
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (!$SkipBuild) {
    & $Python -X utf8 -B (Join-Path $here 'build_candidate.py') --force
    if ($LASTEXITCODE) { throw "候选位流构建失败，退出码 $LASTEXITCODE。" }
}
& (Join-Path $here 'run_board_validation.ps1') -CredentialPath $CredentialPath -Python $Python
& $Python -X utf8 -B (Join-Path $here 'summarize_board.py')
if ($LASTEXITCODE) { throw "板端结果汇总失败，退出码 $LASTEXITCODE。" }
& $Python -X utf8 -B (Join-Path $here 'make_report.py')
if ($LASTEXITCODE) { throw "资源比较生成失败，退出码 $LASTEXITCODE。" }
& $Python -X utf8 -B (Join-Path $here 'make_manifest.py')
if ($LASTEXITCODE) { throw "交付清单生成失败，退出码 $LASTEXITCODE。" }
