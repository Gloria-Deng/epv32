param(
    [Parameter(Mandatory = $true)][string]$DataRoot,
    [string]$MioTar,
    [string]$Out,
    [string]$WorkDir = 'E:/codexproject/day12_road_work',
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path
if (-not $Out) { $Out = "$repo/results/bench/night_road_next10/day12_road_entry/combinations_road_head" }
$script = "$repo/results/bench/night_road_next10/day12_road_entry/compare_combinations.py"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
if (-not $MioTar) { $MioTar = Join-Path $DataRoot 'mio-official.tar' }
foreach ($dataset in @('dev', 'bdd_final', 'dronevehicle', 'uavdt')) {
    Write-Output "START $dataset $(Get-Date -Format o)"
    & $Python -X utf8 -B $script --dataset $dataset --road-head --data-root $DataRoot `
        --mio-tar $MioTar --work-dir $WorkDir --out "$Out/$dataset" *> "$Out/$dataset.log"
    if ($LASTEXITCODE) { throw "$dataset failed: $LASTEXITCODE" }
    Write-Output "DONE $dataset $(Get-Date -Format o)"
}
& $Python -X utf8 -B "$repo/results/bench/night_road_next10/day12_road_entry/summarize_road.py" --results $Out --out $Out
if ($LASTEXITCODE) { throw "road summary failed: $LASTEXITCODE" }
