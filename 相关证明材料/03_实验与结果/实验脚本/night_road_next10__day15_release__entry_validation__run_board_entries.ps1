param([string]$CredentialPath, [string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../../..')).Path
$here = $PSScriptRoot
if ($OutputDirectory) { $here = $OutputDirectory }
New-Item -ItemType Directory -Force -Path $here | Out-Null
$env:PYTHONUTF8 = '1'
$image = Join-Path $repo 'demo/pynq_z2/deer_test26.png'
$dataset = Join-Path $PSScriptRoot 'labelled_32.npz'
$configs = [ordered]@{
    current12_resident = '03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz'
    current12_independent = '03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz'
    current10_resident = '03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz'
}
Push-Location $repo
try {
    foreach ($name in $configs.Keys) {
        & (Join-Path $repo '02_验证与工具/tools/run_shared_inference.ps1') `
            -HighResolution -SinglePass -OverlayDirectory $configs[$name] `
            -InputPath $image -ImageTestPath $dataset `
            -ImageResults (Join-Path $here "board_${name}.csv") -Timings -CredentialPath $CredentialPath 2>&1 |
            Tee-Object -Encoding utf8 -FilePath (Join-Path $here "board_${name}.log")
        if ($LASTEXITCODE) { throw "$name normal entry failed: $LASTEXITCODE" }
    }
} finally { Pop-Location }
$summary = [ordered]@{ all_passed = $true; board_connected = $true; configs = [ordered]@{} }
foreach ($name in $configs.Keys) {
    $rows = @(Import-Csv -LiteralPath (Join-Path $here "board_${name}.csv") -Encoding utf8)
    $summary.configs[$name] = [ordered]@{ rows = $rows.Count; csv = "board_${name}.csv" }
    if ($rows.Count -ne 32) { $summary.all_passed = $false }
}
$summary | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $here 'board_validation_summary.json')
if (-not $summary.all_passed) { throw 'board entry row count validation failed' }
