#!/bin/bash
# build_sim_noepv.sh -- EPV_ENABLE=0 的仿真器 (任务包 4 号: 陷入回退)

set -eu
_add_path() {
  if [ -d "$1" ]; then
    case ":$PATH:" in
      *":$1:"*) ;;
      *) export PATH="$1:$PATH" ;;
    esac
  fi
}
_append_path() {
  if [ -d "$1" ]; then
    case ":$PATH:" in
      *":$1:"*) ;;
      *) export PATH="$PATH:$1" ;;
    esac
  fi
}
if ! command -v verilator_bin.exe >/dev/null 2>&1 && ! command -v verilator_bin >/dev/null 2>&1; then
  for _base in "${EPV32_TOOLCHAIN_DIR:-}" "${MSYS2_ROOT:-}/ucrt64/bin" "/e/msys64/ucrt64/bin" "/c/msys64/ucrt64/bin" "/d/msys64/ucrt64/bin"; do
    if [ -n "$_base" ]; then _add_path "$_base"; fi
  done
fi
for _usr in "${MSYS2_ROOT:-}/usr/bin" "/e/msys64/usr/bin" "/c/msys64/usr/bin" "/d/msys64/usr/bin"; do
  if [ -n "$_usr" ]; then _append_path "$_usr"; fi
done
VSIM=${VSIM:-${VERILATOR_BIN:-$(command -v verilator_bin.exe || command -v verilator_bin || echo verilator_bin.exe)}}
if [ -z "${VERILATOR_ROOT:-}" ]; then
  _vpath="$(command -v "$VSIM" 2>/dev/null || echo "$VSIM")"
  _vroot="$(cd "$(dirname "$_vpath")/.." 2>/dev/null && pwd)/share/verilator"
  if [ -d "$_vroot" ]; then export VERILATOR_ROOT="$_vroot"; fi
fi
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
mkdir -p build 03_实验与结果/results/sim

MDIR=build/sim_noepv
OUTNAME=epv32sim_noepv
BUILDLOG=03_实验与结果/文本与日志/sim__build_noepv.log

if [ "${FORCE:-0}" = "1" ]; then
  echo "BUILD_SIM_NOEPV_FORCE_CLEAN MDIR=$MDIR"
  rm -rf "$MDIR"
fi
if [ ! -x "$MDIR/$OUTNAME" ] && [ ! -f "$MDIR/$OUTNAME.exe" ]; then
  rm -rf "$MDIR"
fi
mkdir -p "$MDIR"

"$VSIM" --cc --exe --build -j 4 \
  --Mdir "$MDIR" \
  -I"$ROOT/01_设计源码/处理器RTL" \
  -CFLAGS "-O2 -std=c++17 -I$ROOT/01_设计源码/处理器RTL" \
  -Wall -Wno-DECLFILENAME -Wno-UNUSED -Wno-fatal \
  --top-module epv32_trace_top \
  --x-assign 0 --x-initial 0 --trace \
  -GEPV_ENABLE=0 \
  01_设计源码/处理器RTL/epv32_soc.v 01_设计源码/处理器RTL/epv32_core.v 01_设计源码/处理器RTL/epv32_alu.v 01_设计源码/处理器RTL/epv32_rf.v \
  01_设计源码/处理器RTL/epv32_muldiv.v 01_设计源码/处理器RTL/epv32_epv.v 01_设计源码/处理器RTL/epv32_csr.v 01_设计源码/处理器RTL/epv32_ram.v \
  02_验证与工具/仿真平台/epv32_trace_top.v \
  02_验证与工具/仿真平台/sim_main.cpp \
  -o "$OUTNAME" 2>&1 | tee "$BUILDLOG" | tail -8

if [ -f "$MDIR/$OUTNAME.exe" ] || [ -x "$MDIR/$OUTNAME" ]; then
  find "$MDIR" -name "*.gch" -type f -print -delete 2>/dev/null || true
  echo "BUILD_SIM_NOEPV_OK MDIR=$MDIR BIN=$MDIR/$OUTNAME"
else
  echo "BUILD_SIM_NOEPV_FAIL"; exit 1
fi
