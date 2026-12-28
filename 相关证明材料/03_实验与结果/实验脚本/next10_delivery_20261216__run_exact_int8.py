#!/usr/bin/env python3
"""Send saved 12x12x3 INT8 road views to PYNQ without resizing or requantizing."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from eval_cifar_board import Board, request_images


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        pixels = data["pixels"]
        expected = data["expected_scores"]
        ids = data["ids"] if "ids" in data else np.arange(len(pixels))
    if pixels.dtype != np.int8 or pixels.ndim != 4 or pixels.shape[1:] != (12, 12, 3):
        raise ValueError("pixels must be int8 with shape N,12,12,3")
    if expected.shape != (len(pixels), 10):
        raise ValueError("expected_scores must have shape N,10")
    if len(ids) != len(pixels):
        raise ValueError("ids and pixels must have the same length")
    board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                  os.environ.get("EPV32_DEMO_USER") or "xilinx",
                  os.environ.pop("EPV32_DEMO_PASSWORD"), live_image_clock=30,
                  live_image_folder="epv32-shared", overlay_dir=args.overlay_dir, shared=True)
    try:
        ready = board.run()
        if not ready["shared_firmware"] or ready["image_sizes"].get("image10") != 12:
            raise RuntimeError(f"unexpected board firmware: {ready}")
        selected = board.select_model("image10")
        if selected.get("error"):
            raise RuntimeError(selected["error"])
        print(f"EPV32 FCLK0={ready['clock_mhz']:.3f} MHz, exact INT8 inputs={len(pixels)}", flush=True)
        rows = []
        different_scores = 0
        different_predictions = 0
        inputs = [image.tobytes() for image in pixels]
        responses = request_images(board, inputs, args.batch_size, adaptive=False)
        for index, (target_id, want, (reply, request_ms)) in enumerate(zip(ids, expected, responses, strict=True)):
            if reply.get("error"):
                raise RuntimeError(f"row {index}: {reply['error']}")
            actual = np.asarray(reply["scores"], dtype=np.int16)
            differences = int(np.count_nonzero(actual != want))
            prediction_difference = int(reply["prediction"] != int(np.argmax(want)))
            different_scores += differences
            different_predictions += prediction_difference
            rows.append({
                "row": index, "id": str(target_id), "prediction": reply["prediction"],
                "expected_prediction": int(np.argmax(want)), "score_differences": differences,
                "prediction_difference": prediction_difference,
                "conv1_cycles": reply["autotile_layers"][0],
                "conv2_cycles": reply["autotile_layers"][1],
                "pool_fc_cycles": reply["autotile_layers"][2],
                "image_cycles": reply["image_cycles"], "request_ms": f"{request_ms:.3f}",
                "image_id": reply["image_id"], **{f"score_{i}": int(value) for i, value in enumerate(actual)},
            })
            if (index + 1) % 32 == 0 or index + 1 == len(pixels):
                print(f"{index + 1}/{len(pixels)}, differing scores={different_scores}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            "input": str(args.input), "rows": len(rows), "clock_mhz": ready["clock_mhz"],
            "score_differences": different_scores, "prediction_differences": different_predictions,
            "mean_conv1_cycles": float(np.mean([row["conv1_cycles"] for row in rows])),
            "mean_image_cycles": round(float(np.mean([row["image_cycles"] for row in rows])), 6),
            "p95_image_cycles": float(np.percentile([row["image_cycles"] for row in rows], 95)),
        }
        args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return int(bool(different_scores or different_predictions))
    finally:
        board.close()


if __name__ == "__main__":
    raise SystemExit(main())
