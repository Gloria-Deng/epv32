param(
    [string]$Work = $(if ($env:EPV32_WORK_DIR) { Join-Path $env:EPV32_WORK_DIR 'day12_vreq4_work' } elseif (Test-Path -LiteralPath 'E:/codexproject') { 'E:/codexproject/day12_vreq4_work' } else { Join-Path ([System.IO.Path]::GetTempPath()) 'day12_vreq4_work' })
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Resolve-Path (Join-Path $here '../../../..')
Push-Location $root
$log = Join-Path $here 'logs_all.txt'
$utf8 = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($log, '', $utf8)
try {
    python -X utf8 -B (Join-Path $here 'run_vreq4_relu.py') --mode all --work $Work 2>&1 |
        ForEach-Object {
            $line = $_.ToString()
            $line | Write-Host
            [System.IO.File]::AppendAllText($log, ($line + [Environment]::NewLine), $utf8)
        }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
