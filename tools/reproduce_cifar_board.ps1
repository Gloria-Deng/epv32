param(
    [ValidateSet('Build', 'Sample', 'Full', 'Browser')]
    [string]$Stage = 'Sample',
    [ValidateSet('original', 'original_paired', 'joint', 'improved', 'sliding', 'auto', 'sliding_axi32', 'continuous', 'mean_continuous', 'all')]
    [string]$Variant = 'improved',
    [string]$BoardAddress = '192.168.2.99',
    [string]$BoardFiles,
    [string]$CredentialPath,
    [string]$Dataset,
    [int]$Limit,
    [int]$RequestBatch = 1,
    [string]$OverlayRoot,
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '../build/cifar_joint_reproduction'),
    [int]$Jobs = 2,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$useBundledOverlays = !$OverlayRoot
if (!$OverlayRoot) { $OverlayRoot = Join-Path $OutputDirectory 'overlays' }

$originalWeights = Join-Path $repo 'results/bench/cifar_live_20261202/cifar_retrained_int8.h'
$originalHead = Join-Path $repo 'results/bench/cifar_quadrants_20261203/cifar8_quadrants.npz'
$jointResult = Join-Path $repo 'results/bench/cifar_joint_20261203'
$jointWeights = Join-Path $jointResult 'cifar_int8.h'
$jointHead = Join-Path $jointResult 'cifar_quadrants.npz'
$meanResult = Join-Path $repo 'results/bench/cifar_mean_20261204'
$variants = [ordered]@{
    original = @{ Weights = $originalWeights; Head = $originalHead; Paired = $false }
    original_paired = @{ Weights = $originalWeights; Head = $originalHead; Paired = $true }
    joint = @{ Weights = $jointWeights; Head = $jointHead; Paired = $false }
    improved = @{ Weights = $jointWeights; Head = $jointHead; Paired = $true }
    sliding = @{ Weights = $jointWeights; Head = $jointHead; Paired = $true; SlidingWindow = $true }
    auto = @{ Weights = $jointWeights; Head = $jointHead; Automatic = $true }
    sliding_axi32 = @{ Weights = $jointWeights; Head = $jointHead; Automatic = $true; Axi32 = $true }
    continuous = @{ Weights = $jointWeights; Head = $jointHead; Automatic = $true; Axi32 = $true; Continuous = $true }
    mean_continuous = @{ Weights = (Join-Path $meanResult 'cifar_int8.h'); Head = (Join-Path $meanResult 'cifar_quadrants.npz'); Automatic = $true; Axi32 = $true; Continuous = $true }
}
$overlays = @{}
foreach ($name in $variants.Keys) { $overlays[$name] = Join-Path $OverlayRoot $name }
$names = if ($Variant -eq 'all') { @('original', 'original_paired', 'joint', 'improved', 'sliding') } else { @($Variant) }

function Invoke-Python([string[]]$Arguments) {
    & $Python -B @Arguments
    if ($LASTEXITCODE) { throw "$Stage 执行失败，退出码 $LASTEXITCODE。" }
}

if ($Stage -eq 'Build') {
    $common = @((Join-Path $repo 'flow/pynq_z2/build.py'), '--autotile', '--prepack-rgb',
        '--rowwise-conv2', '--unroll-conv2', '--live-image', '--clock-mhz', '30', '--jobs', "$Jobs")
    if ($BoardFiles) { $common += @('--board-files', (Resolve-Path -LiteralPath $BoardFiles).Path) }
    foreach ($name in $names) {
        $configuration = $variants[$name]
        $options = $common + @('--cifar-weights', $configuration.Weights,
            '--quadrant-head', $configuration.Head, '--out', $overlays[$name])
        if ($configuration.Paired) { $options += @('--paired-conv1', '--paired-conv2') }
        elseif (!$configuration.Automatic) { $options += @('--conv-kernel', 'single') }
        if ($configuration.SlidingWindow) { $options += '--sliding-window' }
        if ($configuration.Axi32) { $options += '--axi-word-input' }
        if ($configuration.Continuous) { $options += '--continuous-image' }
        Write-Host "构建 $name"
        Invoke-Python $options
    }
    return
}

$bundled = Join-Path $repo 'results/pynq_z2/cifar_joint_30mhz'
foreach ($name in $variants.Keys) {
    if (!$useBundledOverlays -or (Test-Path -LiteralPath (Join-Path $overlays[$name] 'epv32_pynq.bit') -PathType Leaf)) { continue }
    if ($name -eq 'improved') {
        $overlays[$name] = $bundled
    } elseif ($name -in @('sliding', 'auto')) {
        $overlays[$name] = Join-Path $repo 'results/pynq_z2/cifar_sliding_30mhz'
    } elseif ($name -in @('sliding_axi32', 'continuous', 'mean_continuous')) {
        $overlays[$name] = Join-Path $repo "results/pynq_z2/cifar_${name}_30mhz"
    } else {
        $overlays[$name] = Join-Path $bundled "comparison/$name"
    }
}
if ($Stage -eq 'Browser') {
    $names = @('original', 'improved')
} else {
    if (!$Dataset -and $env:EPV32_DATA_ROOT) {
        $Dataset = Join-Path $env:EPV32_DATA_ROOT 'CIFAR-10/cifar10-test.parquet'
    }
    if (!$Dataset) { throw '请通过 -Dataset 指定 CIFAR-10 测试集 Parquet 文件。' }
    $testData = (Resolve-Path -LiteralPath $Dataset).Path
}
foreach ($name in $names) {
    if (!(Test-Path -LiteralPath (Join-Path $overlays[$name] 'epv32_pynq.bit') -PathType Leaf)) {
        throw "找不到 $name 的 FPGA 配置 $($overlays[$name])。请先执行 -Stage Build，或用 -OverlayRoot 指向构建目录。"
    }
}

$credentialFile = & (Join-Path $repo 'flow/pynq_z2/resolve_board_credential.ps1') -CredentialPath $CredentialPath
$credential = Import-Clixml -LiteralPath $credentialFile
$savedEnvironment = @{}
foreach ($name in 'EPV32_DEMO_HOST', 'EPV32_DEMO_USER', 'EPV32_DEMO_PASSWORD') {
    $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

try {
    $env:EPV32_DEMO_HOST = $BoardAddress
    $env:EPV32_DEMO_USER = $credential.UserName
    $env:EPV32_DEMO_PASSWORD = $credential.GetNetworkCredential().Password
    New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
    $output = (Resolve-Path -LiteralPath $OutputDirectory).Path

    if ($Stage -eq 'Browser') {
        $images = @(Get-ChildItem -LiteralPath (Join-Path $repo 'demo/pynq_z2/static/samples') -Filter '*.png' -File |
            Sort-Object Name | ForEach-Object { $_.FullName })
        $images += Join-Path $repo 'demo/pynq_z2/deer_test26.png'
        Invoke-Python (@((Join-Path $repo 'tools/bench_cifar_web.py')) + $images + @(
            '--overlay', 'original', $overlays.original, '--overlay', 'improved', $overlays.improved,
            '--overlay', 'improved', $overlays.improved, '--overlay', 'original', $overlays.original,
            '--expected-clock-mhz', '30.30303', '--out', (Join-Path $output 'web.csv')))
    } else {
        $sampleOptions = @()
        if ($Stage -eq 'Sample') {
            $indexFile = Join-Path $output 'sample_indices.csv'
            @('index', '0', '1', '2', '3', '4', '9', '16', '26') |
                Set-Content -LiteralPath $indexFile -Encoding ASCII
            $sampleOptions = @('--indices', $indexFile)
        } elseif ($Limit) {
            $sampleOptions = @('--limit', "$Limit")
        }
        foreach ($name in $names) {
            $configuration = $variants[$name]
            $filename = if ($Stage -eq 'Sample') { "${name}_sample.csv" } else { "$name.csv" }
            Write-Host "测量 $name"
            $options = @((Join-Path $repo 'tools/eval_cifar_board.py'), $testData,
                '--clock-mhz', '30', '--expected-clock-mhz', '30.30303',
                '--live-image-folder', ('epv32-cifar-live-research-' + $name.Replace('_', '-')),
                '--overlay-dir', $overlays[$name], '--weights', $configuration.Weights,
                '--quadrant-head', $configuration.Head, '--output', (Join-Path $output $filename),
                '--request-batch', "$RequestBatch")
            Invoke-Python ($options + $sampleOptions)
        }
    }

    if ($Stage -ne 'Sample' -and !$Limit) {
        $missing = @('original', 'original_paired', 'joint', 'improved' | Where-Object { !(Test-Path -LiteralPath (Join-Path $output "$_.csv")) })
        $hasKernelPair = (Test-Path -LiteralPath (Join-Path $output 'improved.csv')) -and
                         (Test-Path -LiteralPath (Join-Path $output 'sliding.csv'))
        if (!$missing -or $hasKernelPair) { Invoke-Python @((Join-Path $repo 'tools/summarize_cifar_research.py'), $output) }
    }
} finally {
    foreach ($name in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name], 'Process')
    }
}
