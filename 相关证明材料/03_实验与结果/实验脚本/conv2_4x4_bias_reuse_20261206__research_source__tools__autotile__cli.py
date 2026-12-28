"""Command-line entry point for EPV-AutoTile."""
from __future__ import annotations

import os
import sys

from .runner import build_arg_parser, run


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    manifest = run(args)
    return 0 if manifest.get("gate") == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
