param(
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [ValidateSet('exact', 'smooth')][string]$Mode = 'exact',
    [string]$DataDirectory = 'E:/codexproject',
    [int]$Threads = 6
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
$base = Join-Path $repo '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected'
$shift = Join-Path $DataDirectory 'epv32_cifar102_adaptation_20261205'
$coco = Join-Path $DataDirectory 'epv32_source_robustness_20261205'
$newCoco = Join-Path $DataDirectory 'epv32_coco_truck_sources_20261205'
$bdd = Join-Path $DataDirectory 'epv32_domain_train_20261205/sets'
$vis = Join-Path $DataDirectory 'epv32_aerial_vehicle_20261205'
$oblique = Join-Path $DataDirectory 'epv32_oblique_vehicles_20261205'
$diverse = Join-Path $DataDirectory 'epv32_diverse_truck_sources_20261205'
$data = @(
    '--cifar', (Join-Path $DataDirectory 'epv32_firmware_inference/cifar10-train.parquet'),
    '--cifar102-train', "$shift/cifar102_split_train.npz", '--cifar102-dev', "$shift/cifar102_split_dev.npz",
    '--stl', (Join-Path $DataDirectory 'epv32_image_20261205/stl10-train-cifar9.npz'),
    '--coco-train', "$coco/coco_train.npz", '--coco-dev', "$coco/coco_dev.npz",
    '--coco_new-train', "$newCoco/coco_truck_train.npz", '--coco_new-dev', "$newCoco/coco_truck_dev.npz",
    '--bdd-train', "$bdd/training.npz", '--bdd-dev', "$bdd/development.npz",
    '--visdrone-train', "$vis/training/inputs.npz", '--visdrone-dev', "$vis/development/inputs.npz",
    '--uavdt-train', "$oblique/uavdt_train/inputs.npz", '--uavdt-dev', "$oblique/uavdt_dev/inputs.npz",
    '--drone-train', "$oblique/drone_train/inputs.npz",
    '--mio-train', "$diverse/mio_train.npz", '--mio-dev', "$diverse/mio_dev.npz",
    '--traffic-train', "$diverse/traffic_train.npz", '--traffic-dev', "$diverse/traffic_dev.npz",
    '--base', $base, '--threads', "$Threads"
)
$seed = if ($Mode -eq 'exact') { 20261442 } else { 20261443 }
$studyOut = Join-Path $out $Mode
$trials = Join-Path $studyOut 'training'
$selection = Join-Path $studyOut 'selection'
if (Test-Path -LiteralPath $studyOut) { throw "结果目录已存在，请指定新的输出位置：$studyOut" }
New-Item -ItemType Directory -Path $studyOut | Out-Null
& python -B (Join-Path $repo '02_验证与工具/tools/train_truck_accuracy_constrained.py') @data --initial $base --car-anchor $base --seed $seed --gate $Mode --out $trials
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& python -B (Join-Path $repo '02_验证与工具/tools/select_truck_diverse_retained.py') @data --trials $trials --out $selection
exit $LASTEXITCODE
