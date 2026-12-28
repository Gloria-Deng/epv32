param(
    [ValidateSet('Sample', 'Full', 'Browser')]
    [string]$Stage = 'Sample',
    [ValidateSet('original', 'original_paired', 'joint', 'improved', 'all')]
    [string]$Variant = 'improved',
    [string]$BoardAddress = '192.168.2.99',
    [string]$Dataset,
    [string]$OverlayRoot,
    [string]$OutputDirectory = (Join-Path (Split-Path -Parent $PSScriptRoot) '03_实验与结果/experiments/联合训练实板复测'),
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
if (!$OverlayRoot) { $OverlayRoot = Join-Path $workspace '03_实验与结果/experiments/PYNQ-Z2/cifar_joint_comparison' }
if (!$Dataset) {
    $dataRoot = $env:EPV32_DATA_ROOT
    if (!$dataRoot) {
        $localData = Join-Path $workspace '04_数据与参考/整理输入'
        if (Test-Path -LiteralPath (Join-Path $localData 'CIFAR-10/cifar10-test.parquet')) {
            $dataRoot = $localData
        } else {
            $dataRoot = 'G:/我的云端硬盘/CIE高校/01_复现数据'
        }
    }
    $Dataset = Join-Path $dataRoot 'CIFAR-10/cifar10-test.parquet'
}

$runner = Join-Path $workspace '02_验证与工具/工具脚本/reproduce_cifar_board.ps1'
# 通用程序的 all 还包括滑动窗口。此处沿用联合训练实验的四种配置。
$variants = if ($Variant -eq 'all' -and $Stage -ne 'Browser') {
    'original', 'original_paired', 'joint', 'improved'
} else { $Variant }
foreach ($name in $variants) {
    & $runner -Stage $Stage -Variant $name -BoardAddress $BoardAddress -Dataset $Dataset `
        -OverlayRoot $OverlayRoot -OutputDirectory $OutputDirectory -Python $Python
}
