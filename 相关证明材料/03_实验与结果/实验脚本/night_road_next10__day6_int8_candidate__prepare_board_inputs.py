#!/usr/bin/env python3
"""Create small exact-INT8 board inputs for both new candidates."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY5 = ROOT / "03_实验与结果/results/bench/night_road_next10/day5_crop_aspect"
sys.path.insert(0, str(ROOT / "tools"))
from train_truck_diverse_retained import as_pixels


def main():
    with np.load(DAY5 / "corrected_pixel_training_1p24_views.npz", allow_pickle=False) as stored:
        rgb, labels, ids = stored["rgb"], stored["labels"], stored["ids"]
    night = np.asarray([int(str(item)[1:]) >= 109 for item in ids])
    selected = np.concatenate((np.flatnonzero(night)[:32], np.flatnonzero(~night)[:16]))
    pixels = np.rint(as_pixels(rgb[selected]).numpy() * 127).astype(np.int8).transpose(0, 2, 3, 1)
    with np.load(HERE / "integer_results.npz", allow_pickle=False) as stored:
        for model in ("ordinary", "teacher"):
            scores = stored[f"road333_all_{model}_scores"][selected].astype(np.int16)
            np.savez_compressed(HERE / f"board_inputs_{model}.npz", pixels=pixels,
                                expected_scores=scores, ids=ids[selected].astype(np.str_),
                                labels=labels[selected])
            print(model, pixels.shape, scores.shape)


if __name__ == "__main__":
    main()
