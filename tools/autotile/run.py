#!/usr/bin/env python3
"""Run the complete EPV-AutoTile pipeline from the repository root."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.autotile.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
