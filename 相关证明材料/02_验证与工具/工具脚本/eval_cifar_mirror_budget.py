"""Choose a global INT8 mirror threshold from unlabeled timing calibration."""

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

from eval_cifar_class_margin import BENCH, load_images, score_images
from eval_cifar_flip import margins
from eval_cifar_resolution_cascade import compare_board, write_csv
from train_cifar_quadrants import split_indices


BASE = 3
SINGLE, DOUBLE = 46_726, 94_754
CLOCK = 30_303.03
BUDGET_MS = 2.1191
LIMIT = CLOCK * BUDGET_MS
CALIBRATION_SIZE = 2_048
HEADING = ("split", "threshold", "images", "correct", "mirrors", "corrected_vs_3",
           "regressed_vs_3", "mean_cycles", "p95_cycles", "mean_ms", "p95_ms")


def calibrate(gaps):
    rows = []
    for threshold in range(-1, int(gaps.max()) + 1):
        count = int((gaps <= threshold).sum())
        mean = SINGLE + (DOUBLE - SINGLE) * count / len(gaps)
        rows.append((threshold, len(gaps), count, f"{mean:.3f}", f"{mean / CLOCK:.6f}",
                     mean <= LIMIT))
        if mean > LIMIT:
            return threshold - 1, rows


def evaluate(split, scores, labels, threshold):
    original, mirror = scores.transpose(1, 0, 2)
    gaps = margins(original)
    first_ok = original.argmax(axis=1) == labels
    mirror_ok = (original + mirror).argmax(axis=1) == labels
    base_ok = np.where(gaps <= BASE, mirror_ok, first_ok)

    rows = []
    for cutoff in (BASE, threshold):
        selected = gaps <= cutoff
        correct = np.where(selected, mirror_ok, first_ok)
        cycles = np.where(selected, DOUBLE, SINGLE)
        mean = cycles.mean()
        p95 = int(np.quantile(cycles, 0.95, method="inverted_cdf"))
        rows.append((split, cutoff, len(gaps), int(correct.sum()), int(selected.sum()),
                     int((correct & ~base_ok).sum()), int((base_ok & ~correct).sum()),
                     f"{mean:.3f}", p95, f"{mean / CLOCK:.6f}", f"{p95 / CLOCK:.6f}"))
    return rows


def within_budget(row):
    _, _, images, _, mirrors, *_ = row
    return SINGLE * images + (DOUBLE - SINGLE) * mirrors <= LIMIT * images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train_images = pq.read_table(args.train, columns=["img"])["img"]
    if len(train_images) != 50_000:
        parser.error("train must contain the 50,000 CIFAR-10 training images")
    validation_indices, training_indices = split_indices(len(train_images))
    calibration = train_images.take(training_indices[:CALIBRATION_SIZE].tolist())
    threshold, calibration_rows = calibrate(margins(score_images(calibration)[:, 0]))
    write_csv(args.out / "calibration.csv",
              ("threshold", "images", "mirrors", "mean_cycles", "mean_ms", "within_budget"),
              calibration_rows)
    write_csv(args.out / "fixed_rule.csv",
              ("threshold", "budget_ms", "clock_mhz", "single_cycles", "double_cycles"),
              [(threshold, BUDGET_MS, CLOCK / 1000, SINGLE, DOUBLE)])
    print(f"Fixed threshold before loading any labels: {threshold}", flush=True)

    indices = validation_indices.tolist()
    labels = pq.read_table(args.train, columns=["label"])["label"].take(indices).to_numpy()
    validation = evaluate("validation", score_images(train_images.take(indices)), labels, threshold)
    validation_ok = within_budget(validation[1]) and validation[1][3] > validation[0][3]
    write_csv(args.out / "validation.csv", HEADING, validation)
    print(f"Validation decision before opening official test: {'accept' if validation_ok else 'reject'}",
          flush=True)

    test = load_images(args.test, 10_000)
    test_scores, test_labels = score_images(test["img"]), test["label"].to_numpy()
    official = evaluate("test", test_scores, test_labels, threshold)
    board = BENCH / "cifar10_conv2_20261204" / "optimized_full.csv"
    _, images, scores = compare_board(board, {10: test_scores}, test_labels, 10)
    write_csv(args.out / "board_match.csv", ("images", "matched_scores"), [(images, scores)])
    write_csv(args.out / "summary.csv", HEADING, [*validation, *official])
    print(f"Official test: {official[1][3]} correct, {official[1][4]} mirrors, "
          f"{official[1][9]} ms estimated mean")


if __name__ == "__main__":
    main()
