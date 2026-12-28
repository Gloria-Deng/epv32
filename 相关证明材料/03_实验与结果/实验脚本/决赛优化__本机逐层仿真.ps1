param(
    [Parameter(Mandatory)][string]$Work,
    [Parameter(Mandatory)][string]$Data,
    [string]$Source = (Get-Location).Path,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Work = (Resolve-Path -LiteralPath $Work).Path
$Data = (Resolve-Path -LiteralPath $Data).Path
$Source = (Resolve-Path -LiteralPath $Source).Path
# 让 Make 读取不含中文的 C++ 文件名，构建内容仍在指定的 Work 目录。
$drive = 86..73 | ForEach-Object { [string][char]$_ + ':' } |
    Where-Object { ![IO.DriveInfo]::GetDrives().Name.Contains($_ + '\') } | Select-Object -First 1
if (!$drive) { throw '没有可用的临时盘符。' }
subst.exe $drive $Work
if ($LASTEXITCODE -ne 0) { throw "无法为 $Work 分配临时盘符" }
try {
    $program = @'
import os, sys
from argparse import Namespace
from pathlib import Path

source, work, data = map(Path, sys.argv[1:])
os.environ.update(TMP=str(work), TEMP=str(work), TMPDIR=str(work))
sys.path.insert(0, str(source / 'tools'))
import finals_profile as profile
names = 'row 4x2 4x4 fixed 3x3 6x3 3x6 6x2 2x6 fuse packed packf pack2 pack4 pack16 mir1 mir2 mir4 final'.split()
args = Namespace(build=work, data=data, names=names, out=work/'stats',
                 nm=profile.sim.tc_env.find_tool('riscv64-unknown-elf-nm') or 'riscv64-unknown-elf-nm')
profile.simulate(args)
profile.analyse(args)
'@
    & $Python -X utf8 -B -u -c $program $Source ($drive + '\') $Data
    if ($LASTEXITCODE -ne 0) { throw '逐层仿真未完成。' }
}
finally {
    subst.exe $drive /d
}
