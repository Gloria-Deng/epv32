param(
    [string]$OutputDirectory,
    [string]$MatchOverlay,
    [ValidateSet('row','4x2','4x4','auto')]
    [string]$Image8Tile = 'row',
    [ValidateSet('off','auto','3x3','6x2','2x6','6x3','3x6')]
    [string]$Image8Conv1 = 'off',
    [ValidateSet('plain','fuse','packed','packf','pack2','pack4','pack16')]
    [string]$Image8FirstMode = 'plain',
    [ValidateSet(0,1,2,4)]
    [int]$Image8Flip = 0,
    [int]$Image8Margin = 2,
    [string]$BoardFiles,
    [string]$KwsBundle,
    [string]$ImageHighBundle,
    [ValidateSet('auto', 'sliding', 'wide')]
    [string]$Image10Kernel = 'auto',
    [int]$Jobs = 2,
    [switch]$PrepareOnly,
    [string]$Python = 'python',
    [string]$KwsEventsBundle,
    [switch]$WideScalarMac = $true,
    [switch]$UnrollWideConv2,
    [ValidateSet('auto', 'row', 'persistent', 'two-rows', 'three-rows', 'four-rows', '4x4', '6x3')]
    [string]$WideConv2Tile,
    [ValidateSet('auto', 'off', '4x3', '4x4', '5x2', '5x3')]
    [string]$Conv1WideTile = 'auto',
    [ValidateSet('auto', 'off', 'on')]
    [string]$ReuseWideConv2Bias = 'auto',
    [int]$Image10BalancedMargin = 10,
    [string]$ImageReplayBundle,
    [string]$ImageReplayCalibration,
    [switch]$ReuseClassifierInput,
    [switch]$FuseConv2RequantRelu,
    [switch]$PairConv2Chunks,
    [ValidateSet('resident', 'independent', 'none')]
    [string]$WeightBuffer = 'resident'
)

$ErrorActionPreference = 'Stop'
$kernelOptions = 'Image10Kernel', 'WideScalarMac', 'UnrollWideConv2', 'WideConv2Tile', 'Conv1WideTile', 'ReuseWideConv2Bias',
    'ImageReplayBundle', 'ImageReplayCalibration', 'ReuseClassifierInput', 'FuseConv2RequantRelu', 'PairConv2Chunks'
$specifiedKernels = @($PSBoundParameters.Keys | Where-Object { $_ -in $kernelOptions })
$otherKernelOptions = @($specifiedKernels | Where-Object { $_ -notin @('Conv1WideTile', 'ReuseWideConv2Bias') })
$releaseConv1 = -not $PSBoundParameters.ContainsKey('Conv1WideTile') -or $Conv1WideTile -in @('off', '4x4', '5x2', '5x3')
if ($otherKernelOptions.Count -eq 0 -and $releaseConv1) {
    $WideConv2Tile = 'auto'
    $ReuseClassifierInput = $true
    $FuseConv2RequantRelu = $true
    $PairConv2Chunks = $true
}
if (!$WideConv2Tile) {
    $WideConv2Tile = if ($WideScalarMac) { 'three-rows' } else { 'row' }
}
if (!$PSBoundParameters.ContainsKey('UnrollWideConv2')) {
    $UnrollWideConv2 = $WideConv2Tile -eq 'row'
}
$repo = Split-Path -Parent $PSScriptRoot
$build = Join-Path $repo '02_验证与工具/板卡构建/build.py'
$models = Join-Path $repo '03_实验与结果/results/bench'
if (!$KwsBundle) { $KwsBundle = Join-Path $models 'kws/wuzhen_50487971_pool2' }
if (!$KwsEventsBundle) { $KwsEventsBundle = Join-Path $models 'kws/continuous_noise_20261204' }
$image8 = Join-Path $models 'cifar_mean_20261204'
if (!$ImageHighBundle) { $ImageHighBundle = Join-Path $models 'cifar10x10_20261204' }
if (!$PSBoundParameters.ContainsKey('OutputDirectory')) {
    $buildFolder = if ($ImageReplayBundle) { 'shared_inference_replay' } else { 'shared_inference' }
    $OutputDirectory = Join-Path $repo "build/$buildFolder"
}
$shared = Join-Path $OutputDirectory 'shared'
$high = Join-Path $OutputDirectory 'image10'
$speech = Join-Path $OutputDirectory 'speech'
$weights = Join-Path $OutputDirectory 'speech_weights'
$events = Join-Path $OutputDirectory 'speech_events'
$eventWeights = Join-Path $OutputDirectory 'speech_event_weights'

function Invoke-Python([string[]]$Arguments) {
    & $Python -B @Arguments
    if ($LASTEXITCODE) { throw "构建失败，退出码 $LASTEXITCODE。" }
}

$common = @($build, '--autotile', '--prepack-rgb', '--rowwise-conv2', '--unroll-conv2',
            '--live-image', '--axi-word-input', '--continuous-image', '--adaptive-image', '--clock-mhz', '30')
$highOptions = $common + @('--prepare-only', '--mirror-margin', '3', '--conv-kernel', $Image10Kernel, '--out', $high,
    '--cifar-weights', (Join-Path $ImageHighBundle 'cifar_int8.h'), '--quadrant-head', (Join-Path $ImageHighBundle 'cifar_quadrants.npz'),
    '--image10-balanced-margin', "$Image10BalancedMargin")
if ($UnrollWideConv2) { $highOptions += "--unroll-wide-conv2" }
if ($PairConv2Chunks) { $highOptions += '--pair-conv2-chunks' }
if ($WideScalarMac) { $highOptions += '--wide-scalar-mac' }
$highOptions += @('--wide-conv2-tile', $WideConv2Tile)
$highOptions += @('--conv1-wide-tile', $Conv1WideTile)
$highOptions += @('--reuse-wide-conv2-bias', $ReuseWideConv2Bias)
if ($ImageReplayBundle) { $highOptions += @('--image-replay-bundle', $ImageReplayBundle) }
if ($ImageReplayCalibration) { $highOptions += @('--image-replay-calibration', $ImageReplayCalibration) }
if ($ReuseClassifierInput) { $highOptions += '--reuse-classifier-input' }
if ($FuseConv2RequantRelu) { $highOptions += '--fuse-conv2-requant-relu' }
Invoke-Python $highOptions
Invoke-Python @((Join-Path $repo '02_验证与工具/工具脚本/train_kws.py'), 'export', '--bundle', $KwsBundle, '--out', $weights)
Invoke-Python @($build, '--prepare-only', '--kws', $weights, '--kws-sliding-first', '--clock-mhz', '30', '--out', $speech)

$options = $common + @('--shared-overlay', '--out', $shared, '--jobs', "$Jobs",
    '--cifar-weights', (Join-Path $image8 'cifar_int8.h'), '--quadrant-head', (Join-Path $image8 'cifar_quadrants.npz'),
    '--weight-buffer', $WeightBuffer)
if (Test-Path -LiteralPath (Join-Path $KwsEventsBundle 'suffix_model.json') -PathType Leaf) {
    $options += '--suffix-input'
}
if ($Image8Tile -eq 'auto') {
    $Image8Tile = & $Python -c "import sys;sys.path.insert(0,sys.argv[1]);from autotile.search import rank_image8_tiles;print(rank_image8_tiles(buffer=sys.argv[2]=='resident')[0]['tile'])" "$repo/tools" $WeightBuffer
    if ($LASTEXITCODE) { throw "8×8 方案选择失败" }
}
if ($Image8Tile -ne 'row') { $options += @('--wide-scalar-mac', '--wide-conv2-tile', $Image8Tile) }
if ($Image8Conv1 -eq 'auto') {
    $Image8Conv1 = & $Python -c "import sys;sys.path.insert(0,sys.argv[1]);from autotile.search import rank_image8_first;print(rank_image8_first()[0]['tile'])" "$repo/tools"
    if ($LASTEXITCODE) { throw "8×8 第一层分块选择失败" }
}
if ($Image8Conv1 -ne 'off') { $options += @('--conv1-wide-tile', $Image8Conv1) }
if ($Image8FirstMode -ne 'plain') { $options += @('--image8-first-mode', $Image8FirstMode) }
if ($BoardFiles) { $options += @('--board-files', $BoardFiles) }
if ($FuseConv2RequantRelu) { $options += '--fuse-conv2-requant-relu' }
if ($PrepareOnly) { $options += '--prepare-only' }
Invoke-Python $options
Copy-Item -LiteralPath (Join-Path $high 'src/firmware.bin') -Destination (Join-Path $shared 'image10.bin')
Copy-Item -LiteralPath (Join-Path $high 'cifar_input.txt') -Destination (Join-Path $shared 'cifar_input10.txt')
Copy-Item -LiteralPath (Join-Path $speech 'src/firmware.bin') -Destination (Join-Path $shared 'kws.bin')
Invoke-Python @((Join-Path $repo '02_验证与工具/工具脚本/train_kws.py'), 'export', '--bundle', $KwsEventsBundle, '--out', $eventWeights)
$eventOptions = @($build, '--prepare-only', '--kws', $eventWeights, '--kws-sliding-first',
    '--clock-mhz', '30', '--out', $events)
$eventProfile = Join-Path $KwsEventsBundle 'trigger_profile.json'
if (Test-Path -LiteralPath $eventProfile -PathType Leaf) {
    $eventOptions += @('--kws-trigger-profile', $eventProfile)
}
Invoke-Python $eventOptions
Copy-Item -LiteralPath (Join-Path $events 'src/firmware.bin') -Destination (Join-Path $shared 'kws_events.bin')
$residentOptions = @((Join-Path $repo '02_验证与工具/板卡构建/build_resident.py'), $OutputDirectory,
    '--image10-balanced-margin', "$Image10BalancedMargin", '--image8-margin', "$Image8Margin", '--image8-flip', "$Image8Flip")
if ($MatchOverlay) { $residentOptions += @('--match-overlay', $MatchOverlay) }
Invoke-Python $residentOptions
Write-Host "图像与语音工程目录 $shared"
