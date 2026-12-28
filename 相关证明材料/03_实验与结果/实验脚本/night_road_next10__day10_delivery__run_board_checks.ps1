param(
    [Parameter(Mandatory = $true)][string]$Repo,
    [Parameter(Mandatory = $true)][string]$OverlayDirectory,
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [Parameter(Mandatory = $true)][string]$CredentialPath,
    [string]$Python = 'C:\Users\lenovo\AppData\Local\Programs\Python\Python311\python.exe'
)

$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path -LiteralPath $Repo).Path
$OverlayDirectory = (Resolve-Path -LiteralPath $OverlayDirectory).Path
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$CredentialPath = (Resolve-Path -LiteralPath $CredentialPath).Path
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$packagedOverlay = Join-Path $Repo '03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz'
foreach ($name in @('epv32_pynq.bit', 'epv32_pynq.hwh')) {
    Copy-Item -LiteralPath (Join-Path $packagedOverlay $name) -Destination (Join-Path $OverlayDirectory $name) -Force
}
Push-Location $Repo
try {
    $imageLog = Join-Path $OutputDirectory 'image.log'
    & ./tools/run_shared_inference.ps1 -HighResolution -SinglePass -OverlayDirectory $OverlayDirectory -InputPath './demo/pynq_z2/deer_test26.png' -CredentialPath $CredentialPath -Python $Python 2>&1 | Tee-Object -FilePath $imageLog
    if ($LASTEXITCODE) { throw "普通图片入口失败，退出码 $LASTEXITCODE。" }
    $roadLogs = Join-Path $OutputDirectory 'road'
    & ./results/bench/next10_delivery_20261216/day9_normal_entry_checks.ps1 -CredentialPath $CredentialPath -OverlayDirectory $OverlayDirectory -OutputDirectory $roadLogs
    if ($LASTEXITCODE) { throw "道路入口失败，退出码 $LASTEXITCODE。" }
} finally {
    Pop-Location
}
