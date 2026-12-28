"""改动前快照: 给包内每个受版本控制的文本/二进制文件记 sha256 与字节数。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import os
import io
import json
import hashlib
import sys

ROOTS = ["docs", "01_设计源码/处理器RTL", "03_实验与结果/results", "02_验证与工具/流程脚本", "02_验证与工具/工具脚本", "02_验证与工具/仿真平台", "01_设计源码/sw", "demo"]
SKIP_DIR = ("backup", "__pycache__", ".git")


def sha_of(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        "results", "backup", "preM9", "manifest.json")
    man = {}
    for r in ROOTS:
        for dp, dn, fn in os.walk(r):
            if any(s in dp for s in SKIP_DIR):
                continue
            for f in fn:
                p = os.path.join(dp, f)
                key = p.replace(os.sep, "/")
                if key == out.replace(os.sep, "/"):
                    continue
                try:
                    man[key] = [sha_of(p), os.path.getsize(p)]
                except Exception as e:
                    print("SKIP %s (%s)" % (key, e))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"n_files": len(man), "files": man},
                            ensure_ascii=False, indent=1))
    print("SNAPSHOT-FILES %d -> %s" % (len(man), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
