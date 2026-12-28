"""Freeze a mirror threshold from training and validation images before board testing."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from eval_cifar_class_margin import score_images
from eval_cifar_flip import margins
from train_cifar_quadrants import split_indices, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--single-cycles", type=int, required=True)
    parser.add_argument("--double-cycles", type=int, required=True)
    parser.add_argument("--mean-limit", type=float, default=62836.43)
    parser.add_argument("--reference-threshold", type=int, default=5)
    parser.add_argument("--all-margins", action="store_true", help="compare every distinct observed cutoff")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = pq.read_table(args.train, columns=["img", "label"])
    validation, training = split_indices(len(table))
    calibration = table["img"].take(training[:2048].tolist())
    calibration_gaps = margins(score_images(calibration)[:, 0])
    images = table.take(validation.tolist())
    labels = images["label"].to_numpy()
    first, mirror = score_images(images["img"]).transpose(1, 0, 2)
    gaps = margins(first)
    ordinary_ok = first.argmax(axis=1) == labels
    mirrored_ok = (first + mirror).argmax(axis=1) == labels
    baseline = np.where(gaps <= args.reference_threshold, mirrored_ok, ordinary_ok)
    rows = []
    gain = args.double_cycles - args.single_cycles
    thresholds = (np.unique(np.r_[0, args.reference_threshold, calibration_gaps, gaps])
                  if args.all_margins else range(3, 14))
    for threshold in thresholds:
        cal_rate = float(np.mean(calibration_gaps <= threshold))
        use_mirror = gaps <= threshold
        correct = np.where(use_mirror, mirrored_ok, ordinary_ok)
        cal_cycles = args.single_cycles + gain * cal_rate
        val_cycles = args.single_cycles + gain * float(use_mirror.mean())
        rows.append((threshold, int(correct.sum()), int(use_mirror.sum()), int((correct & ~baseline).sum()),
                     int((baseline & ~correct).sum()), cal_cycles, val_cycles,
                     max(cal_cycles, val_cycles) <= args.mean_limit))
    write_csv(args.out, ("threshold", "correct", "mirrors", "corrected", "regressed", "calibration_mean_cycles",
                         "validation_mean_cycles", "within_budget"), rows)
    winner = max((row for row in rows if row[-1]), key=lambda row: (row[1], -row[6]))
    print(f"Selected {winner[0]} before official test: {winner[1]}/{len(labels)}, "
          f"{winner[6]:.1f} estimated mean cycles, {winner[3]} corrected, {winner[4]} regressed")


if __name__ == "__main__":
    main()
