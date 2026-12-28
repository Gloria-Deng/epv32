"""Evaluate a second model for images already selected for the release replay."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from cifar_pixels import area_pixels
from eval_cifar_flip import image_batches, margins
from train_cifar_int8 import forward_int8
from train_cifar_multiview import (
    RELEASE, RELEASE_MARGIN, quantize, read_bundle, write_csv,
)
from train_cifar_quadrants import QuadrantNet, int8_scores, split_indices
from train_cifar_retrained import dataset
from tools.cifar_quadrants import quadrant_features


FRACTION_BITS = 16
DENOMINATOR = 1 << FRACTION_BITS
TRIAL = Path(__file__).resolve().parent
SECOND_PASS = {"candidate_original": False, "candidate_mirror": True}


def training_scale(directory, calibration):
    net = QuadrantNet(directory / "model.pt", include_mean=True).eval()
    parameters, head = quantize(net, calibration)
    exported, exported_head = read_bundle(directory)
    for name, stored in exported.items():
        np.testing.assert_array_equal(parameters[name], stored, err_msg=name)
    for computed, stored in zip(head, exported_head, strict=True):
        np.testing.assert_array_equal(computed, stored)
    _, layers = forward_int8(calibration.numpy(), parameters, want_layers=True)
    pooled = quadrant_features(layers["l2"], include_mean=True)
    weights, bias, _, _ = head
    accumulator = pooled.astype(np.int64) @ weights.astype(np.int64).T + bias
    weight_scale = np.abs(net.head.weight.detach().numpy()).max(axis=1) / 127
    accumulator_scale = parameters["S"]["l2"] * weight_scale
    return float(np.abs(accumulator * accumulator_scale).max() / 127)


def compare(pixels, release, candidate, numerator, directions):
    first = int8_scores(pixels, *release).astype(np.int16)
    selected = margins(first) <= RELEASE_MARGIN
    selected_pixels = pixels[selected]
    base = first.copy()
    if selected.any():
        base[selected] += int8_scores(selected_pixels.flip(-1), *release)
    outcomes = {"released": base.argmax(axis=1)}
    for name in directions:
        fused = first.copy()
        if selected.any():
            images = selected_pixels.flip(-1) if SECOND_PASS[name] else selected_pixels
            logits = int8_scores(images, *candidate)
            extra = (logits.astype(np.int32) * numerator + DENOMINATOR // 2) >> FRACTION_BITS
            fused[selected] += extra.astype(np.int16)
        outcomes[name] = fused.argmax(axis=1)
    return first.argmax(axis=1), selected, outcomes


def validate(args, release, candidate):
    raw, labels = dataset(args.train, raw=True)
    valid, train = split_indices(len(labels))
    calibration = torch.from_numpy(area_pixels(raw[train[:2048]].numpy(), 10) / 127.5 - 1)
    pixels = torch.from_numpy(area_pixels(raw[valid].numpy(), 10) / 127.5 - 1)
    release_scale = training_scale(args.primary, calibration)
    candidate_scale = training_scale(args.candidate, calibration)
    numerator = round(candidate_scale / release_scale * DENOMINATOR)
    original, repeated, scores = compare(pixels, release, candidate, numerator, SECOND_PASS)
    expected = labels[valid].numpy()
    base_correct = scores["released"] == expected
    records = []
    for name, predictions in scores.items():
        correct = predictions == expected
        records.append((name, len(valid), int(correct.sum()), int(repeated.sum()),
                        int((correct & ~base_correct).sum()), int((~correct & base_correct).sum())))
    records.sort(key=lambda row: row[2], reverse=True)
    write_csv(args.out / "fusion_selection.csv",
              ("model", "total", "correct", "repeated", "corrected", "new_errors"),
              records)
    write_csv(args.out / "fusion_scale.csv",
              ("release_scale", "candidate_scale", "numerator", "denominator"),
              [(release_scale, candidate_scale, numerator, DENOMINATOR)])
    write_csv(args.out / "fusion_validation.csv",
              ("index", "label", "first", "repeated", *scores),
              zip(valid.tolist(), expected, original, repeated.astype(int), *scores.values()))
    for row in records:
        print(row)


def review(args, release, candidate):
    with (args.out / "fusion_selection.csv").open(newline="") as stream:
        direction = next(csv.DictReader(stream))["model"]
    with (args.out / "fusion_scale.csv").open(newline="") as stream:
        numerator = int(next(csv.DictReader(stream))["numerator"])
    summary = []
    for path in args.test:
        name = path.stem.removesuffix("_data")
        chunks = []
        for pixels, labels in image_batches(path, None, 10):
            inputs = torch.from_numpy(pixels.transpose(0, 3, 1, 2).astype(np.float64) / 127)
            directions = () if direction == "released" else (direction,)
            first, repeated, scores = compare(inputs, release, candidate, numerator, directions)
            chunks.append(np.column_stack((labels, first, repeated, scores["released"], scores[direction])))
        rows = np.concatenate(chunks)
        expected, _, repeated, old, new = rows.T
        write_csv(args.out / f"fusion_{name}_images.csv",
                  ("index", "label", "first", "repeated", "released", "candidate"),
                  zip(range(len(rows)), *rows.T))
        for label in ("all", *range(10)):
            selected = np.ones(len(expected), dtype=bool) if label == "all" else expected == label
            old_correct = old[selected] == expected[selected]
            new_correct = new[selected] == expected[selected]
            summary.append((name, direction, label, int(selected.sum()), int(old_correct.sum()),
                            int(new_correct.sum()), int((~old_correct & new_correct).sum()),
                            int((old_correct & ~new_correct).sum()), int(repeated[selected].sum())))
    write_csv(args.out / "fusion_test_summary.csv",
              ("dataset", "direction", "class", "total", "release_correct", "candidate_correct",
               "corrected", "new_errors", "repeated"),
              summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train", type=Path)
    source.add_argument("--test", type=Path, nargs="+")
    parser.add_argument("--primary", type=Path, default=RELEASE)
    parser.add_argument("--candidate", type=Path, default=TRIAL / "candidate")
    parser.add_argument("--out", type=Path, default=TRIAL)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    release, candidate = read_bundle(args.primary), read_bundle(args.candidate)
    if args.train:
        validate(args, release, candidate)
    else:
        review(args, release, candidate)


if __name__ == "__main__":
    main()
