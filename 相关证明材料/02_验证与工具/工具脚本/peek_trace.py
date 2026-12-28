"""读一份退休轨迹的尾部若干条, 打印 pc/inst/rd/rd_wdata/mem 字段。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "03_实验与结果/results/trace/rv32mi__instret_overflow.txt"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
lines = io.open(path, encoding="utf-8", errors="replace").read().splitlines()
print("FILE %s  LINES=%d" % (path, len(lines)))
print("FIRST-LINE %r" % (lines[0] if lines else ""))
print("SECOND-LINE %r" % (lines[1] if len(lines) > 1 else ""))
print("--- tail %d ---" % n)
out = io.open("03_实验与结果/results/tmp_trace_tail.txt", "w", encoding="utf-8")
for ln in lines[-n:]:
    out.write(ln + "\n")
out.close()
print("WROTE results/tmp_trace_tail.txt")
