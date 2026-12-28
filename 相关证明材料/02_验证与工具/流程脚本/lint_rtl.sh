#!/bin/bash
# lint_rtl.sh -- 用 Verilator 对 01_设计源码/处理器RTL/ 全量做语法/语义检查 (只 lint 不综合)

set -u
_add_path() {
  if [ -d "$1" ]; then
    case ":$PATH:" in
      *":$1:"*) ;;
      *) export PATH="$1:$PATH" ;;
    esac
  fi
}
if ! command -v verilator_bin.exe >/dev/null 2>&1 && ! command -v verilator_bin >/dev/null 2>&1; then
  for _base in "${EPV32_TOOLCHAIN_DIR:-}" "${MSYS2_ROOT:-}/ucrt64/bin" "/e/msys64/ucrt64/bin" "/c/msys64/ucrt64/bin" "/d/msys64/ucrt64/bin"; do
    if [ -n "$_base" ]; then _add_path "$_base"; fi
  done
fi
VSIM=${VSIM:-${VERILATOR_BIN:-$(command -v verilator_bin.exe || command -v verilator_bin || echo verilator_bin.exe)}}
if [ -z "${VERILATOR_ROOT:-}" ]; then
  _vpath="$(command -v "$VSIM" 2>/dev/null || echo "$VSIM")"
  _vroot="$(cd "$(dirname "$_vpath")/.." 2>/dev/null && pwd)/share/verilator"
  if [ -d "$_vroot" ]; then export VERILATOR_ROOT="$_vroot"; fi
fi
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/03_实验与结果/results/lint"
mkdir -p "$OUT"
RTL=$(ls "$ROOT"/01_设计源码/处理器RTL/*.v)

"$VSIM" --lint-only -Wall -Wno-UNUSED -Wno-DECLFILENAME -Wno-fatal \
  -I"$ROOT/01_设计源码/处理器RTL" --top-module epv32_core $RTL > "$OUT/lint_core.log" 2>&1
rc_core=$?

"$VSIM" --lint-only -Wall -Wno-UNUSED -Wno-DECLFILENAME -Wno-fatal \
  -I"$ROOT/01_设计源码/处理器RTL" --top-module epv32_core -GEPV_ENABLE=0 $RTL > "$OUT/lint_noepv.log" 2>&1
rc_noepv=$?

echo "LINT_CORE_RC=$rc_core"
echo "LINT_NOEPV_RC=$rc_noepv"
if [ "${1:-}" != "--quiet" ]; then
  sed -n '1,80p' "$OUT/lint_core.log"
fi
[ $rc_core -eq 0 ]
