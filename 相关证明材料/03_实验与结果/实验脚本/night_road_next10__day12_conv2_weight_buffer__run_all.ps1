param(
  [Parameter(Mandatory = $true)]
  [string]$FirmwareSrc,
  [switch]$ForceVivado
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "../../../../")).Path
$day = Join-Path $root "03_实验与结果/results/bench/night_road_next10/day12_conv2_weight_buffer"
$work = "E:/codexproject/day12_chip_work"
if (-not (Test-Path -LiteralPath (Join-Path $FirmwareSrc "firmware.elf") -PathType Leaf)) {
  throw "FirmwareSrc must contain firmware.elf: $FirmwareSrc"
}
New-Item -ItemType Directory -Force -Path $work | Out-Null
Push-Location $root
try {
  python -X utf8 -B "$day/run_weight_buffer.py" --src $FirmwareSrc --out "$day/sim"
  if ($LASTEXITCODE) { throw "Icarus A/B failed" }
  $rtl = Join-Path $day "research_rtl"
  iverilog -g2012 -DEPV_WBUF36_ENABLE -s wbuf36_epv_testbench -I $rtl -o "$work/wbuf36_epv_test.vvp" "$day/wbuf36_epv_testbench.v" "$rtl/epv32_epv.v" "$rtl/epv32_wbuf36.v"
  if ($LASTEXITCODE) { throw "EPV directed test compile failed" }
  vvp "$work/wbuf36_epv_test.vvp"
  if ($LASTEXITCODE) { throw "EPV directed test failed" }
  if ($ForceVivado) {
    python -X utf8 -B "$day/run_module_synth.py" --force
    if ($LASTEXITCODE) { throw "module synthesis failed" }
    python -X utf8 -B "$day/run_vivado.py" --firmware $FirmwareSrc --force
    if ($LASTEXITCODE) { throw "Vivado A/B failed" }
    python -X utf8 -B "$day/make_report.py"
    if ($LASTEXITCODE) { throw "report generation failed" }
    python -X utf8 -B "$day/verify_artifacts.py"
    if ($LASTEXITCODE) { throw "artifact verification failed" }
  }
}
finally {
  Pop-Location
}
