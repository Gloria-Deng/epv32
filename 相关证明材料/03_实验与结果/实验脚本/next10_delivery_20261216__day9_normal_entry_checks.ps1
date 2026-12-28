param(
    [string]$CredentialPath,
    [string]$OverlayDirectory = '03_实验与结果/results/pynq_z2/image_night12_vrf20_compat_30mhz',
    [string]$OutputDirectory = 'E:/codexproject/epv32_20vrf_next10/day9_normal_entries'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
$cases = Import-Csv -LiteralPath (Join-Path $PSScriptRoot 'day9_normal_entry_cases.csv')
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
Push-Location $repo
try {
    foreach ($case in $cases) {
        $name = "$($case.road_target_id)_$($case.mode)"
        $log = Join-Path $OutputDirectory "$name.log"
        $arguments = @{
            HighResolution = $true
            SinglePass = $true
            RoadFraming = 'Aerial'
            OverlayDirectory = $OverlayDirectory
            ImageModelDirectory = '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected'
            InputPath = $case.photo
            CredentialPath = $CredentialPath
        }
        if ($case.mode -eq 'manual') {
            $arguments.RoadBox = @([double]$case.left, [double]$case.top, [double]$case.width, [double]$case.height)
        }
        Write-Host "RUN $name"
        & ./tools/run_shared_inference.ps1 @arguments 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE) { throw "正常入口失败：$name，退出码 $LASTEXITCODE。" }
    }
} finally {
    Pop-Location
}
