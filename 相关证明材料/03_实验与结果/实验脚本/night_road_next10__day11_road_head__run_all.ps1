param(
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
Push-Location $repo
try {
    & $Python -X utf8 -B results/bench/night_road_next10/day11_road_head/prepare_data.py
    & $Python -X utf8 -B results/bench/night_road_next10/day11_road_head/run_experiment.py --stage all
    & $Python -X utf8 -B results/bench/night_road_next10/day11_road_head/export_scores.py
    & $Python -X utf8 -B results/bench/night_road_next10/day11_road_head/evaluate_crops.py
    & ./tools/build_shared_inference.ps1 -PrepareOnly `
        -ImageHighBundle results/bench/image_cifar102_adaptation_20261205/vehicle_selected `
        -ReuseClassifierInput -FuseConv2RequantRelu -PairConv2Chunks `
        -OutputDirectory E:/codexproject/day11_road_head/build
    & $Python -X utf8 -B results/bench/night_road_next10/day11_road_head/build_variant.py
    & $Python -X utf8 -B results/bench/night_road_next10/day11_road_head/verify.py
    & $Python -X utf8 -B results/bench/night_road_next10/day11_road_head/summarize.py
}
finally {
    Pop-Location
}
