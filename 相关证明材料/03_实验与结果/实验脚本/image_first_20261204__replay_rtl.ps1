param(
    [Parameter(Mandatory)]
    [string]$Dataset,
    [Parameter(Mandatory)]
    [string]$Work,
    [int]$Limit = 10000,
    [int]$Jobs = 4,
    [string]$Msys = 'E:/msys64',
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$Dataset = (Resolve-Path -LiteralPath $Dataset).Path
$Work = (Resolve-Path -LiteralPath $Work).Path
$oldPath = $env:Path
$oldVerilator = $env:VERILATOR_ROOT
$env:Path = "$Msys/ucrt64/bin;$Msys/usr/bin;$oldPath"
$env:VERILATOR_ROOT = "$Msys/ucrt64/share/verilator"
Push-Location $Work
try {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'pynq_image_first.sv') -Destination .
    $sources = Get-Item control/image10/src/*.v | ForEach-Object { 'control/image10/src/' + $_.Name }
    & verilator_bin.exe --binary --timing -j $Jobs -Wno-fatal -CFLAGS '-O2 -std=c++23' `
        --Mdir obj_final --top-module pynq_image_first -Icontrol/image10/src pynq_image_first.sv @sources
    if ($LASTEXITCODE) { throw "Verilator 编译失败，退出码 $LASTEXITCODE。" }

    & $Python -B (Join-Path $PSScriptRoot 'prepare_cifar.py') $Dataset data --limit $Limit
    if ($LASTEXITCODE) { throw "图像参考计算失败，退出码 $LASTEXITCODE。" }
    @'
from pathlib import Path
from struct import iter_unpack

for variant in ("control", "after"):
    sim = Path(variant, "sim")
    sim.mkdir(exist_ok=True)
    image = Path(variant, "shared", "resident.bin").read_bytes().ljust(49152, b"\0")
    for bank, contents in (("lo", image[:32768]), ("hi", image[32768:])):
        words = iter_unpack("<I", contents)
        (sim / f"firmware_{bank}.mem").write_text(
            "".join(f"{word:08x}\n" for word, in words), encoding="ascii")
    for name in ("images.mem", "scores.mem"):
        link = sim / name
        if not link.exists():
            link.hardlink_to(Path("data", name).resolve())
'@ | & $Python -B -
    if ($LASTEXITCODE) { throw "固件存储文件生成失败，退出码 $LASTEXITCODE。" }

    $simulator = Join-Path $Work 'obj_final/Vpynq_image_first.exe'
    foreach ($variant in 'control', 'after') {
        Push-Location "$variant/sim"
        try {
            & $simulator "+limit=$Limit" > ../rtl_replay.txt
            if ($LASTEXITCODE) { throw "$variant 实图复测失败，见 rtl_replay.txt。" }
            Get-Content ../rtl_replay.txt | Where-Object { $_ -match '^(image,|\d+,)' } |
                Set-Content ../rtl_replay.csv -Encoding ascii
        } finally { Pop-Location }

        Push-Location "$variant/image10/src"
        try {
            & $simulator '+builtin' > ../../rtl_builtin.txt
            if ($LASTEXITCODE) { throw "$variant 内置图复测失败，见 rtl_builtin.txt。" }
        } finally { Pop-Location }
    }
} finally {
    Pop-Location
    $env:Path = $oldPath
    $env:VERILATOR_ROOT = $oldVerilator
}
