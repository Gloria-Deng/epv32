#!/usr/bin/env python3
"""Create a complete RTL tree with the candidate files overlaid."""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FILES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
         "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh", "epv32_wbuf36.v")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("E:/codexproject/day14_encoding_rtl"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(ROOT / "rtl", output)
    for name in FILES:
        shutil.copy2(HERE / "rtl" / name, output / name)
    shutil.copy2(HERE / "01_设计源码/rtl/board/epv32_pynq_top.v", output / "board/epv32_pynq_top.v")
    print(output)


if __name__ == "__main__":
    main()
