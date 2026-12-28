param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [Parameter(Mandatory = $true)][string]$Unpack,
    [Parameter(Mandatory = $true)][string]$Rebuild,
    [string]$Python = 'python',
    [string]$Bash = 'E:/msys64/usr/bin/bash.exe',
    [string]$Verification,
    [string]$CredentialPath,
    [string]$UavDataRoot,
    [switch]$RunBoard
)

$ErrorActionPreference = 'Stop'
$Archive = (Resolve-Path -LiteralPath $Archive).Path
if (Test-Path -LiteralPath $Unpack) { throw "Unpack directory already exists: $Unpack" }
if (Test-Path -LiteralPath $Rebuild) { throw "Rebuild directory already exists: $Rebuild" }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Unpack), (Split-Path -Parent $Rebuild) | Out-Null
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
} finally { Pop-Location }
if (-not $Verification) { $Verification = "$Rebuild/package_verification.json" }
& $Python -X utf8 -B "$repo/results/bench/night_road_next10/day14_delivery/verify_package.py" `
    --archive $Archive --unpack $repo --source $repo --rebuild $Rebuild --out $Verification
if ($LASTEXITCODE) { throw "package verification failed: $LASTEXITCODE" }

$resident = "$repo/results/bench/night_road_next10/day14_resident_weight_buffer/run_all.ps1"
$residentArgs = @{
    Repo = $repo
    FirmwareRoot = "$Rebuild/current12"
    Current10Root = "$Rebuild/current10"
    WorkRoot = "$Rebuild/resident_work"
    Python = $Python
    Bash = $Bash
    SkipVivado = $true
}
if ($RunBoard) {
    if (-not $CredentialPath) { $CredentialPath = "$repo/../04_本机运行/本机配置/board-ssh.xml" }
    $residentArgs.CredentialPath = $CredentialPath
} else {
    $residentArgs.SkipBoard = $true
}
& $resident @residentArgs
if ($LASTEXITCODE) { throw "resident validation failed: $LASTEXITCODE" }

& $Python -X utf8 -B "$repo/results/bench/night_road_next10/day14_road_scoring/score_road.py" `
    --recompute --out "$Rebuild/road_scoring"
if ($LASTEXITCODE) { throw "road scoring failed: $LASTEXITCODE" }
if ($UavDataRoot) {
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day14_uav_samples/evaluate.py" `
        --host-only --data-root $UavDataRoot --out "$Rebuild/uav_host"
    if ($LASTEXITCODE) { throw "UAV host evaluation failed: $LASTEXITCODE" }
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day14_uav_samples/verify.py" `
        --evaluation "$Rebuild/uav_host" --data-root $UavDataRoot
    if ($LASTEXITCODE) { throw "UAV host evaluation verification failed: $LASTEXITCODE" }
} else {
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day14_uav_samples/verify.py" `
        --evaluation "$repo/results/bench/night_road_next10/day14_uav_samples/evaluation_host"
    if ($LASTEXITCODE) { throw "UAV host evaluation verification failed: $LASTEXITCODE" }
}
