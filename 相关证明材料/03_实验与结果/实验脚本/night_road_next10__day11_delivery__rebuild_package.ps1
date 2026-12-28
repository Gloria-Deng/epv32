param(
    [string]$Archive = 'D:/Desktop/全国RISC-V高水平创新及应用大赛-高校赛道/02_正式提交/端侧神经网络加速芯片_高校赛道_第11天研发复核版_20261207.zip',
    [string]$Unpack = 'E:/codexproject/epv32_day11_unpack',
    [string]$Rebuild = 'E:/codexproject/epv32_day11_rebuild',
    [string]$Python = 'C:/Users/lenovo/AppData/Local/Programs/Python/Python311/python.exe'
)

$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Unpack) { throw "Unpack directory already exists: $Unpack" }
if (Test-Path -LiteralPath $Rebuild) { throw "Rebuild directory already exists: $Rebuild" }
Expand-Archive -LiteralPath $Archive -DestinationPath $Unpack
$repo = $Unpack
$bundle = "$repo/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
$build = "$repo/tools/build_shared_inference.ps1"
& $build -PrepareOnly -ImageHighBundle $bundle -OutputDirectory "$Rebuild/current12" -Python $Python
if ($LASTEXITCODE) { throw "current12 build failed: $LASTEXITCODE" }
& $build -PrepareOnly -ImageHighBundle $bundle -Conv1WideTile off -OutputDirectory "$Rebuild/legacy12" -Python $Python
if ($LASTEXITCODE) { throw "legacy12 build failed: $LASTEXITCODE" }
& $build -PrepareOnly -OutputDirectory "$Rebuild/current10" -Python $Python
if ($LASTEXITCODE) { throw "current10 build failed: $LASTEXITCODE" }
& $build -PrepareOnly -ImageHighBundle $bundle -ReuseWideConv2Bias off -OutputDirectory "$Rebuild/preceding5x3" -Python $Python
if ($LASTEXITCODE) { throw "preceding5x3 build failed: $LASTEXITCODE" }
Push-Location $repo
try {
    & $Python -B -m pytest -q -p no:cacheprovider tools/autotile/tests 2>&1 | Tee-Object -FilePath "$Rebuild/autotile.txt"
    if ($LASTEXITCODE) { throw "AutoTile tests failed: $LASTEXITCODE" }
} finally {
    Pop-Location
}
