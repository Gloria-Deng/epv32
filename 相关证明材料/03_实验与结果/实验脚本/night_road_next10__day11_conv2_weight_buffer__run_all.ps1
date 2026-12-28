param(
  [string]$Firmware = "E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src",
  [switch]$ForceVivado
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "../../../../..")).Path
$day = Join-Path $root "相关证明材料/results/bench/night_road_next10/day11_conv2_weight_buffer"
Push-Location $root
try {
  python -X utf8 -B "相关证明材料/tools/分析第二层读取复用.py"
  if ($LASTEXITCODE) { throw "read reuse analysis failed" }
  python -X utf8 -B "$day/prepare_research.py"
  if ($LASTEXITCODE) { throw "research preparation failed" }
  python -X utf8 -B "$day/run_weight_buffer.py" --src $Firmware --out "$day/sim"
  if ($LASTEXITCODE) { throw "Icarus A/B failed" }
  $rtl = Join-Path $day "research_rtl"
  iverilog -g2012 -DEPV_WBUF36_ENABLE -s wbuf36_epv_testbench -I $rtl -o "E:/codexproject/day11_wbuf36_epv_test.vvp" "$day/wbuf36_epv_testbench.v" "$rtl/epv32_epv.v" "$rtl/epv32_wbuf36.v"
  if ($LASTEXITCODE) { throw "EPV directed test compile failed" }
  vvp "E:/codexproject/day11_wbuf36_epv_test.vvp"
  if ($LASTEXITCODE) { throw "EPV directed test failed" }
  $vivadoArgs = @("-X", "utf8", "-B", "$day/run_vivado.py")
  if ($ForceVivado) { $vivadoArgs += "--force" }
  python @vivadoArgs
  if ($LASTEXITCODE) { throw "Vivado A/B failed" }
  python -X utf8 -B "$day/make_report.py"
  if ($LASTEXITCODE) { throw "report generation failed" }
  python -X utf8 -B "$day/verify_artifacts.py"
  if ($LASTEXITCODE) { throw "artifact verification failed" }
}
finally {
  Pop-Location
}
