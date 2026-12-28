param(
    [string]$CredentialPath,
    [string]$Photo,
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '03_实验与结果/results/board_outputs')
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../../..')).Path
if (-not $Photo) {
    $Photo = Join-Path (Split-Path -Parent $repo) '03_开发复现/第14天航拍样本_20261208/final_images/00967_NAT2021_test_N01008_0_t0000.jpg'
}
$empty = Join-Path $repo '03_实验与结果/results/bench/night_road_next10/day15_release/night_sequences/raw_frames/day15_N04014_0000.jpg'
$wav = Join-Path $repo '03_实验与结果/results/bench/kws/samples/demo_replay.wav'
$overlay = Join-Path $repo '03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz'
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$entry = Join-Path $repo '02_验证与工具/tools/run_shared_inference.ps1'
$common = @{
    HighResolution = $true
    SinglePass = $true
    OverlayDirectory = $overlay
    RoadFraming = 'Aerial'
    RoadOutput = 'Located'
    Timings = $true
    CredentialPath = $CredentialPath
}
& $entry @common -RoadMaxObjects 1 -InputPath $Photo 2>&1 |
    Tee-Object -FilePath (Join-Path $OutputDirectory 'single.log') -Encoding utf8
if ($LASTEXITCODE) { throw "single-box output failed: $LASTEXITCODE" }
& $entry @common -RoadMaxObjects 3 -RoadSubmit Sequential -InputPath $Photo 2>&1 |
    Tee-Object -FilePath (Join-Path $OutputDirectory 'multi_sequential.log') -Encoding utf8
if ($LASTEXITCODE) { throw "sequential multi-box output failed: $LASTEXITCODE" }
& $entry @common -RoadMaxObjects 3 -RoadSubmit Batch -InputPath $Photo 2>&1 |
    Tee-Object -FilePath (Join-Path $OutputDirectory 'multi_batch.log') -Encoding utf8
if ($LASTEXITCODE) { throw "batch multi-box output failed: $LASTEXITCODE" }
& $entry @common -RoadMaxObjects 3 -RoadSubmit Batch -InputPath $empty 2>&1 |
    Tee-Object -FilePath (Join-Path $OutputDirectory 'unlocated.log') -Encoding utf8
if ($LASTEXITCODE) { throw "unlocated output failed: $LASTEXITCODE" }
& $entry @common -RoadMaxObjects 3 -RoadSubmit Batch -InputPath @($Photo, $wav, $Photo) 2>&1 |
    Tee-Object -FilePath (Join-Path $OutputDirectory 'image_keyword_image.log') -Encoding utf8
if ($LASTEXITCODE) { throw "image-keyword-image output failed: $LASTEXITCODE" }
