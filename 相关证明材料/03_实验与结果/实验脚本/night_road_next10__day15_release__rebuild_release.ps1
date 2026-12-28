param(
    [Parameter(Mandatory = $true)][string]$Archive,
    [Parameter(Mandatory = $true)][string]$Unpack,
    [Parameter(Mandatory = $true)][string]$Rebuild,
    [string]$Python = 'python',
    [string]$Bash = '',
    [string]$UavDataRoot,
    [string]$EightSourcesData,
    [string]$CredentialPath,
    [switch]$RunBoard,
    [switch]$RunBitstreams
)

$ErrorActionPreference = 'Stop'
if (-not $Bash) {
    $Bash = if ($env:EPV32_BASH -and (Test-Path -LiteralPath $env:EPV32_BASH)) {
        $env:EPV32_BASH
    } else {
        @('E:/msys64/usr/bin/bash.exe', 'C:/msys64/usr/bin/bash.exe', 'D:/msys64/usr/bin/bash.exe', 'C:/Program Files/Git/bin/bash.exe') |
            Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    }
    if (-not $Bash) { $Bash = 'bash' }
}
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
if ($RunBoard -and $RunBitstreams -and !$EightSourcesData) {
    throw '-RunBoard -RunBitstreams 需要通过 -EightSourcesData 指定 all_sources.npz。'
}
$Archive = (Resolve-Path -LiteralPath $Archive).Path
$receipt = $Archive.Replace('.zip', '.receipt.json')
if (Test-Path -LiteralPath $Unpack) { throw "Unpack directory already exists: $Unpack" }
if (Test-Path -LiteralPath $Rebuild) { throw "Rebuild directory already exists: $Rebuild" }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Unpack), (Split-Path -Parent $Rebuild), $Rebuild | Out-Null
Expand-Archive -LiteralPath $Archive -DestinationPath $Unpack
$repo = $Unpack
$bitstreamRoot = "$Rebuild/bitstream_rebuild"
$runRecord = [ordered]@{ rebuild = $Rebuild; repo = $repo; run_board = [bool]$RunBoard; run_bitstreams = [bool]$RunBitstreams; board_entry_validation_completed = $false; joint_measurement_completed = $false; bitstream_board_validation_completed = $false }
$runRecord | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 -LiteralPath "$Rebuild/rebuild_run.json"
$archiveVerify = @('-X', 'utf8', '-B', "$repo/results/bench/night_road_next10/day15_release/verify_archive.py",
                    '--archive', $Archive, '--unpack', $repo, '--source', $repo,
                    '--out', "$Rebuild/archive_verification.json")
if (Test-Path -LiteralPath $receipt) { $archiveVerify += @('--receipt', $receipt) }
& $Python @archiveVerify
if ($LASTEXITCODE) { throw "archive verification failed: $LASTEXITCODE" }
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
    & $Python -X utf8 -B -m pytest -q -p no:cacheprovider tools/autotile/tests 2>&1 | Tee-Object -Encoding utf8 -FilePath "$Rebuild/autotile.txt"
    if ($LASTEXITCODE) { throw "AutoTile tests failed: $LASTEXITCODE" }
} finally { Pop-Location }

$verifyArgs = @('-X', 'utf8', '-B', "$repo/results/bench/night_road_next10/day14_delivery/verify_package.py",
                '--archive', $Archive, '--unpack', $repo, '--source', $repo, '--rebuild', $Rebuild,
                '--out', "$Rebuild/package_verification.json", '--skip-input-manifest')
if (Test-Path -LiteralPath $receipt) { $verifyArgs += @('--receipt', $receipt) }
& $Python @verifyArgs
if ($LASTEXITCODE) { throw "package verification failed: $LASTEXITCODE" }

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
} else { $residentArgs.SkipBoard = $true }
& "$repo/results/bench/night_road_next10/day14_resident_weight_buffer/run_all.ps1" @residentArgs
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
    if ($LASTEXITCODE) { throw "UAV host verification failed: $LASTEXITCODE" }
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/scoring/validate_scoring.py" `
        --nat-evaluation "$Rebuild/uav_host" --data-root $UavDataRoot --out "$Rebuild/day15_scoring"
    if ($LASTEXITCODE) { throw "day-15 scoring validation failed: $LASTEXITCODE" }
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/multi_object/evaluate_multi_object.py" `
        --data-root $UavDataRoot --out "$Rebuild/multi_object"
    if ($LASTEXITCODE) { throw "multi-object evaluation failed: $LASTEXITCODE" }
} else {
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day14_uav_samples/verify.py" `
        --evaluation "$repo/results/bench/night_road_next10/day14_uav_samples/evaluation_host"
    if ($LASTEXITCODE) { throw "packaged UAV host verification failed: $LASTEXITCODE" }
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/scoring/validate_scoring.py" `
        --road-only --skip-real-candidates --out "$Rebuild/day15_scoring"
    if ($LASTEXITCODE) { throw "day-15 road validation failed: $LASTEXITCODE" }
}

& $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/scoring/evaluate_frozen_night.py" `
    --out "$Rebuild/night_frozen_evaluation"
if ($LASTEXITCODE) { throw "frozen night evaluation failed: $LASTEXITCODE" }
$requestOutputArgs = @('-X', 'utf8', '-B', "$repo/results/bench/night_road_next10/day15_release/request_optimization/validate_outputs.py",
                       '--out', "$Rebuild/request_optimization/results")
if ($UavDataRoot) { $requestOutputArgs += @('--data-root', $UavDataRoot) }
& $Python @requestOutputArgs
if ($LASTEXITCODE) { throw "request output validation failed: $LASTEXITCODE" }

& $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/entry_validation/validate_entries.py"
if ($LASTEXITCODE) { throw "entry configuration validation failed: $LASTEXITCODE" }
New-Item -ItemType Directory -Force -Path "$Rebuild/entry_validation" | Out-Null
Copy-Item -LiteralPath "$repo/results/bench/night_road_next10/day15_release/entry_validation/summary.json" -Destination "$Rebuild/entry_validation/summary.json"

if ($RunBitstreams) {
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/bitstream_rebuild/rebuild_bitstreams.py" --prepare-only --output-root $bitstreamRoot
    if ($LASTEXITCODE) { throw "bitstream preparation failed: $LASTEXITCODE" }
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/bitstream_rebuild/rebuild_bitstreams.py" --target all --output-root $bitstreamRoot
    if ($LASTEXITCODE) { throw "bitstream build failed: $LASTEXITCODE" }
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/bitstream_rebuild/run_simulation.py" --tier all --output-root $bitstreamRoot
    if ($LASTEXITCODE) { throw "bitstream simulation failed: $LASTEXITCODE" }
    & $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/bitstream_rebuild/verify_rebuild.py" --output-root $bitstreamRoot
    if ($LASTEXITCODE) { throw "bitstream verification failed: $LASTEXITCODE" }
}

if ($RunBoard) {
    if (-not $UavDataRoot) { throw "-RunBoard requires -UavDataRoot for the NAT joint measurement" }
    & "$repo/results/bench/night_road_next10/day15_release/entry_validation/run_board_entries.ps1" -CredentialPath $CredentialPath -OutputDirectory "$Rebuild/entry_validation"
    if ($LASTEXITCODE) { throw "board entry validation failed: $LASTEXITCODE" }
    $runRecord.board_entry_validation_completed = $true
    & "$repo/results/bench/night_road_next10/day15_release/joint_measurement/run_measurement.ps1" `
        -DataRoot $UavDataRoot -OutputDirectory "$Rebuild/joint_measurement" -Repeats 5 -CredentialPath $CredentialPath
    if ($LASTEXITCODE) { throw "board joint measurement failed: $LASTEXITCODE" }
    $runRecord.joint_measurement_completed = $true
    if ($RunBitstreams) {
        & "$repo/results/bench/night_road_next10/day15_release/bitstream_rebuild/run_validate_board.ps1" `
            -Data $EightSourcesData -CredentialPath $CredentialPath -WorkRoot $bitstreamRoot `
            -OutputDirectory "$Rebuild/bitstream_board_validation"
        if ($LASTEXITCODE) { throw "new bitstream board comparison failed: $LASTEXITCODE" }
        $runRecord.bitstream_board_validation_completed = $true
    }
    $runRecord | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 -LiteralPath "$Rebuild/rebuild_run.json"
}

& $Python -X utf8 -B "$repo/results/bench/night_road_next10/day15_release/verify_release.py" --rebuild $Rebuild --out "$Rebuild/verification.json"
if ($LASTEXITCODE) { throw "day-15 release verification failed: $LASTEXITCODE" }
Write-Host "当前交付包干净重建完成：$Rebuild"
