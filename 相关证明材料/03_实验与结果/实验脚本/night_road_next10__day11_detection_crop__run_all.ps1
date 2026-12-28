$ErrorActionPreference = 'Stop'
$env:PYTHONPATH = 'E:/codexproject/yolox_deps'
$env:OMP_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
$env:OPENBLAS_NUM_THREADS = '1'
$here = $PSScriptRoot
New-Item -ItemType Directory -Force -Path "$here/logs" | Out-Null
$stages = @(
    @{ name = 'measure'; script = 'measure_train_errors.py'; args = @() },
    @{ name = 'error_summary'; script = 'summarize_train_errors.py'; args = @() },
    @{ name = 'inputs'; script = 'train_perturbed.py'; args = @('--stage', 'inputs') },
    @{ name = 'train'; script = 'train_perturbed.py'; args = @('--stage', 'train') },
    @{ name = 'evaluate'; script = 'evaluate_crops.py'; args = @() },
    @{ name = 'retained'; script = 'evaluate_retained.py'; args = @() },
    @{ name = 'verify'; script = 'verify_results.py'; args = @() }
)
foreach ($stage in $stages) {
    Write-Host "Running $($stage.name)"
    $arguments = @('-X', 'utf8', '-B', "$here/$($stage.script)") + $stage.args
    python @arguments 2>&1 | Tee-Object -FilePath "$here/logs/$($stage.name).txt"
    if ($LASTEXITCODE -ne 0) { throw "Stage $($stage.name) failed with exit code $LASTEXITCODE" }
}
