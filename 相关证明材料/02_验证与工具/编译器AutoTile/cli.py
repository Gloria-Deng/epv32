"""Command-line entry point for EPV-AutoTile."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import os
import sys

from .runner import build_arg_parser, run


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    manifest = run(args)
    return 0 if manifest.get("gate") == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
