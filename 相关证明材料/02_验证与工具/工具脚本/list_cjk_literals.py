"""列出 sw/bench/micro_bisect.c 里**含非 ASCII 的字符串字面量** (不含注释)。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "01_设计源码/基准程序/micro_bisect.c"
t = io.open(path, encoding="utf-8").read()


out = []
i, n = 0, len(t)
while i < n:
    c = t[i]
    if c == "/" and i + 1 < n and t[i + 1] == "/":
        j = t.find("\n", i)
        i = n if j < 0 else j
        continue
    if c == "/" and i + 1 < n and t[i + 1] == "*":
        j = t.find("*/", i + 2)
        i = n if j < 0 else j + 2
        continue
    out.append(c)
    i += 1
code = "".join(out)

lits = []
i, n = 0, len(code)
while i < n:
    if code[i] == '"':
        j = i + 1
        buf = []
        while j < n:
            if code[j] == "\\":
                buf.append(code[j:j + 2])
                j += 2
                continue
            if code[j] == '"':
                break
            buf.append(code[j])
            j += 1
        lits.append("".join(buf))
        i = j + 1
        continue
    i += 1


def nonascii_count(s):
    return sum(1 for ch in s if ord(ch) > 127)


bad = [l for l in lits if nonascii_count(l)]
print("STRING-LITERALS %d   NON-ASCII-BEARING %d" % (len(lits), len(bad)))
for l in bad:
    print("  [%3d] %r" % (nonascii_count(l), l))
