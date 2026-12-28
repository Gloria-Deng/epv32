"""Compare single-pass scalar, hand-written EPV and AutoTile cycles on identical built-in images."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import os
from pathlib import Path
from statistics import median

from eval_cifar_board import Board
from eval_cifar_flip import SHARED_OVERLAY
from run_shared_inference import require_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay-dir", type=Path, default=SHARED_OVERLAY)
    parser.add_argument("--size", type=int, choices=(8, 10, 12), default=10)
    args = parser.parse_args()
    model = "image10" if args.size > 8 else "image"
    layout = "cifar_input10.txt" if args.size > 8 else "cifar_input.txt"
    size, samples = map(int, (args.overlay_dir / layout).read_text(encoding="ascii").split())
    if size != args.size:
        raise ValueError(f"The packaged {model} layout specifies {size} pixels")
    board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                  os.environ.get("EPV32_DEMO_USER") or "xilinx", os.environ.pop("EPV32_DEMO_PASSWORD"),
                  live_image_clock=30, folder="epv32-shared", prefer_resident=False, overlay_dir=args.overlay_dir, shared=True)
    rows = []
    try:
        status = require_result(board.run())
        for sample in range(samples):
            result = require_result(board.run(sample=sample, model=model))
            rows.append((sample, result["label"], result["prediction"], result["scalar_cycles"],
                         result["epv_cycles"], result["autotile_cycles"], *result["autotile_layers"], *result["scores"]))
    finally:
        board.close()
    columns = ("sample", "true_label", "prediction", "scalar_cycles", "epv_cycles", "autotile_cycles",
               "conv1_cycles", "conv2_cycles", "pool_fc_cycles", *(f"score_{i}" for i in range(10)))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    print(f"{samples} built-in {size}x{size} images matched at {status['clock_mhz']:.5f} MHz")
    for index, name in enumerate(columns[3:9], start=3):
        print(f"{name}: {median(row[index] for row in rows):,.1f} median cycles")
    ratios = [row[3] / row[5] for row in rows]
    print(f"Single-pass scalar / AutoTile: {median(ratios):.3f}x median, {min(ratios):.3f}x to {max(ratios):.3f}x")


if __name__ == "__main__":
    main()
