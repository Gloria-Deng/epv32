"""Calibrate ten INT8 mirror thresholds on training images, then evaluate the fixed rule."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from functools import partial
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from eval_cifar_board import ROOT, image_features, int8_parameters, load_head, load_model, reference_scores
from eval_cifar_flip import CLASSES, margins
from eval_cifar_resolution_cascade import compare_board, write_csv
from train_cifar_quadrants import split_indices


BENCH = ROOT / "03_实验与结果/results/bench"
BASE = 3
CUTOFFS = range(-1, 13)
CLOCK = 30_303.03
SINGLE, DOUBLE = 52_203, 105_708


def score_images(images):
    directory = BENCH / "cifar10x10_20261204"
    model = load_model(str(directory / "cifar_int8.h"), str(ROOT))
    infer = partial(reference_scores, parameters=int8_parameters(model.graph),
                    head=load_head(directory / "cifar_quadrants.npz"))
    batches = []
    for start in range(0, len(images), 256):
        rows = images.slice(start, 256).to_pylist()
        pixels = np.stack([image_features(BytesIO(row["bytes"]), 10) for row in rows])
        batches.append(np.stack((infer(pixels), infer(pixels[:, :, ::-1, :])), axis=1))
    return np.concatenate(batches).astype(np.int16)


def outcomes(scores, labels):
    original, mirror = scores.transpose(1, 0, 2)
    first = original.argmax(axis=1)
    return first, margins(original), first == labels, (original + mirror).argmax(axis=1) == labels


def fit_thresholds(first, gaps, original_ok, mirrored_ok):
    budget = int(np.count_nonzero(gaps <= BASE))
    improvement = mirrored_ok.astype(np.int8) - original_ok
    states = {0: (0, 0, ())}
    for label in range(len(CLASSES)):
        class_gaps = gaps[first == label]
        class_gain = improvement[first == label]
        options = []
        for cutoff in CUTOFFS:
            selected = class_gaps <= cutoff
            options.append((int(selected.sum()), int(class_gain[selected].sum()), cutoff))

        next_states = {}
        for used, (negative_gain, distance, thresholds) in states.items():
            for count, gain, cutoff in options:
                total = used + count
                if total <= budget:
                    candidate = (negative_gain - gain, distance + abs(cutoff - BASE), (*thresholds, cutoff))
                    if total not in next_states or candidate < next_states[total]:
                        next_states[total] = candidate
        states = next_states

    _, (_, _, winner) = min(states.items(), key=lambda item: (item[1][0], item[0], *item[1][1:]))
    return np.array(winner)


def comparisons(split, data, labels, thresholds):
    first, gaps, original_ok, mirrored_ok = data
    standard = gaps <= BASE
    adaptive = gaps <= thresholds[first]
    standard_ok = np.where(standard, mirrored_ok, original_ok)
    adaptive_ok = np.where(adaptive, mirrored_ok, original_ok)

    diff = adaptive_ok.astype(np.int8) - standard_ok
    mean_pp = 100 * diff.mean()
    radius = 196 * diff.std(ddof=1) / np.sqrt(len(labels))
    rows = []
    for method, selected, correct in (("original", np.zeros_like(standard), original_ok),
                                      ("uniform_3", standard, standard_ok),
                                      ("per_class", adaptive, adaptive_ok)):
        count = int(selected.sum())
        cycles = SINGLE + (DOUBLE - SINGLE) * count / len(labels)
        fixed = int((correct & ~standard_ok).sum())
        broken = int((standard_ok & ~correct).sum())
        rows.append((split, method, len(labels), int(correct.sum()), count, f"{cycles:.3f}",
                     f"{cycles / CLOCK:.6f}", fixed, broken))

    by_class = []
    for scheme, groups in (("true", labels), ("first_prediction", first)):
        for label, name in enumerate(CLASSES):
            idx = groups == label
            by_class.append((split, scheme, name, int(idx.sum()), int(standard[idx].sum()),
                             int(adaptive[idx].sum()), int(standard_ok[idx].sum()),
                             int(adaptive_ok[idx].sum()), int((diff[idx] == 1).sum()),
                             int((diff[idx] == -1).sum()), int((adaptive_ok[idx] & ~original_ok[idx]).sum()),
                             int((~adaptive_ok[idx] & original_ok[idx]).sum())))
    paired = (split, int(diff.sum()), f"{mean_pp:.3f}",
              f"{mean_pp - radius:.3f}", f"{mean_pp + radius:.3f}")
    return rows, by_class, paired


def load_images(path, expected):
    table = pq.read_table(path, columns=["img", "label"])
    if len(table) != expected:
        raise ValueError(f"{path} has {len(table)} images. Expected {expected}.")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = load_images(args.train, 50_000)
    validation_indices, training_indices = split_indices(len(train))
    calibration = train.take(training_indices[:2048].tolist())
    validation = train.take(validation_indices.tolist())
    del train
    calibration_labels = calibration["label"].to_numpy()
    calibration_data = outcomes(score_images(calibration["img"]), calibration_labels)
    thresholds = fit_thresholds(*calibration_data)
    write_csv(args.out / "fixed_rule.csv", ("first_prediction", "mirror_if_margin_at_most"),
              zip(CLASSES, thresholds))
    print(f"Fixed rule: {thresholds.tolist()}", flush=True)

    validation_labels = validation["label"].to_numpy()
    validation_data = outcomes(score_images(validation["img"]), validation_labels)
    test = load_images(args.test, 10_000)
    test_labels = test["label"].to_numpy()
    test_scores = score_images(test["img"])
    board = BENCH / "cifar10_conv2_20261204" / "optimized_full.csv"
    _, board_images, board_scores = compare_board(board, {10: test_scores}, test_labels, 10)
    write_csv(args.out / "board_match.csv", ("images", "matched_scores"), [(board_images, board_scores)])

    summary, by_class, pairs = [], [], []
    for split, data, labels in (("calibration", calibration_data, calibration_labels),
                                 ("validation", validation_data, validation_labels),
                                 ("test", outcomes(test_scores, test_labels), test_labels)):
        rows, counts, paired = comparisons(split, data, labels, thresholds)
        summary.extend(rows)
        by_class.extend(counts)
        pairs.append(paired)
        for row in rows:
            _, method, images, correct, mirrors, _, latency, *_ = row
            print(f"{split} {method}: {correct}/{images}, {mirrors} mirrors, {latency} ms estimated")

    write_csv(args.out / "summary.csv",
              ("split", "method", "images", "correct", "mirrors", "mean_cycles", "mean_ms",
               "fixed_vs_uniform", "broken_vs_uniform"), summary)
    write_csv(args.out / "by_class.csv",
              ("split", "class_basis", "class", "images", "uniform_mirrors", "per_class_mirrors",
               "uniform_correct", "per_class_correct", "fixed_vs_uniform", "broken_vs_uniform",
               "fixed_vs_original", "broken_vs_original"), by_class)
    write_csv(args.out / "paired.csv", ("split", "net_correct", "gain_pp", "ci95_lower_pp", "ci95_upper_pp"), pairs)


if __name__ == "__main__":
    main()
