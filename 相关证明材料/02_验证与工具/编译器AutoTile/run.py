#!/usr/bin/env python3
"""Run the complete EPV-AutoTile pipeline from the repository root."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.autotile.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
