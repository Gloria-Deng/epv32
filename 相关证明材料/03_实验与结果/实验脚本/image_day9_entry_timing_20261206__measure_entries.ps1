param(
    [Parameter(Mandatory = $true)][string]$OutputCsv,
    [string]$CredentialPath,
    [string]$NightPhoto = 'E:/codexproject/epv32_night_vehicle_20261205/traffic/photos/DJI_20231031220350_0017_V.JPG',
    [double[]]$RoadBox = @(1376.685, 811.0, 154.641, 54.0),
    [ValidateRange(1,1000)][int]$WarmRequests = 20
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$entry = Join-Path $repo '02_验证与工具/tools/run_shared_inference.ps1'
$image = Join-Path $repo 'demo/pynq_z2/deer_test26.png'
$speech = Join-Path $repo '03_实验与结果/results/bench/kws/samples/wavs/yes/004ae714_nohash_0.wav'
$ten = @{ HighResolution = $true; Balanced = $true }
$road = @{ HighResolution = $true; SinglePass = $true; RoadFraming = 'Aerial'
    OverlayDirectory = Join-Path $repo '03_实验与结果/results/pynq_z2/image_night12_wide_vrf_30mhz' }
$known = $road.Clone()
$known.RoadBox = $RoadBox
$known.RoadBoxMode = 'Legacy'
$count = $WarmRequests + 1

function Measure-Entry([string]$Name, [string[]]$Files, [hashtable]$Options) {
    $index = 0
    & $entry @Options -InputPath $Files -Timings -CredentialPath $CredentialPath | ForEach-Object {
        if ($_ -like '{*') {
            $result = $_ | ConvertFrom-Json
            $index++
            [pscustomobject]@{
                entry = $Name; request = $index; input = $result.input; model = $result.model
                label = $result.label; passes = $result.passes; cycles = $result.cycles
                elapsed_ms = $result.elapsed_ms; prepare_ms = $result.prepare_ms
                board_request_ms = $result.board_request_ms; axi_upload_ms = $result.axi_upload_ms
                arm_wait_ms = $result.arm_wait_ms; axi_read_ms = $result.axi_read_ms
            }
        }
    }
    if ($index -ne $Files.Count) { throw "Expected $($Files.Count) replies for $Name, received $index." }
}

$rows = @(
    Measure-Entry 'photo' (@($image) * $count) $ten
    Measure-Entry 'known_box' (@($NightPhoto) * $count) $known
    Measure-Entry 'auto_aerial' (@($NightPhoto) * $count) $road
    Measure-Entry 'alternating' (@($image, $speech) * $count) $ten
)
$rows | Export-Csv -LiteralPath $OutputCsv -NoTypeInformation -Encoding utf8
