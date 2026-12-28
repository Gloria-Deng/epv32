param(
    [Parameter(Mandatory)] [string]$Work,
    [string[]]$Names = @('row','fixed','final','mid'),
    [switch]$AllCandidates
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$overlay = Join-Path $root '03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz'
$model = Join-Path $root '03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected'
$shapes = '3x3','6x3','3x6','6x2','2x6'
$modes = 'fuse','packed','packf','pack2','pack4','pack16'
$flips = 'mir1','mir2','mir4'
if ($AllCandidates) {
    $Names = @('row','4x2','4x4','fixed') + $shapes + $modes + $flips + @('final','mid')
}
$Work = [IO.Path]::GetFullPath($Work, (Get-Location).Path)
foreach ($name in $Names) {
    $options = @{
        PrepareOnly = $true
        OutputDirectory = Join-Path $Work $name
        ImageHighBundle = $model
        Image8Tile = 'auto'
    }
    if ($name -in 'row','4x2','4x4') {
        $options.Image8Tile = $name
    } else {
        $options.MatchOverlay = $overlay
        if ($name -in $shapes) {
            $options.Image8Conv1 = $name
        } elseif ($name -in $modes) {
            $options.Image8Conv1 = '6x3'
            $options.Image8FirstMode = $name
        } elseif ($name -in $flips -or $name -in 'final','mid') {
            $options.Image8Conv1 = 'auto'
            $options.Image8FirstMode = 'pack4'
            $options.Image8Flip = if ($name -in $flips) { [int]$name.Substring(3) } else { 1 }
            if ($name -eq 'mid') { $options.Image8Margin = 4 }
        } elseif ($name -ne 'fixed') {
            throw "Unknown candidate $name"
        }
    }
    Write-Output "Building $name"
    & "$PSScriptRoot/build_shared_inference.ps1" @options
}
