#!/bin/bash
# build_sim_noepv.sh -- EPV_ENABLE=0 的仿真器 (任务包 4 号: 陷入回退)
# 与 build_sim.sh 同一文件集与顶层 (epv32_trace_top), 只多 -GEPV_ENABLE=0;
# 独立目录与可执行名, 不覆盖认证臂 build/sim/epv32sim.exe。
set -eu
export PATH="/e/msys64/ucrt64/bin:/e/msys64/usr/bin:$PATH"
export VERILATOR_ROOT="E:/msys64/ucrt64/share/verilator"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build results/sim

VSIM=${VSIM:-verilator_bin.exe}
MDIR=build/sim_noepv
OUTNAME=epv32sim_noepv
BUILDLOG=results/sim/build_noepv.log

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
  -I"$ROOT/rtl" \
  -CFLAGS "-O2 -std=c++17 -I$ROOT/rtl" \
  -Wall -Wno-DECLFILENAME -Wno-UNUSED -Wno-fatal \
  --top-module epv32_trace_top \
  --x-assign 0 --x-initial 0 --trace \
  -GEPV_ENABLE=0 \
  rtl/epv32_soc.v rtl/epv32_core.v rtl/epv32_alu.v rtl/epv32_rf.v \
  rtl/epv32_muldiv.v rtl/epv32_epv.v rtl/epv32_csr.v rtl/epv32_ram.v \
  tb/epv32_trace_top.v \
  tb/sim_main.cpp \
  -o "$OUTNAME" 2>&1 | tee "$BUILDLOG" | tail -8

if [ -f "$MDIR/$OUTNAME.exe" ] || [ -x "$MDIR/$OUTNAME" ]; then
  find "$MDIR" -name "*.gch" -type f -print -delete 2>/dev/null || true
  echo "BUILD_SIM_NOEPV_OK MDIR=$MDIR BIN=$MDIR/$OUTNAME"
else
  echo "BUILD_SIM_NOEPV_FAIL"; exit 1
fi
