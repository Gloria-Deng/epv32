"""Select a two-weight image replay rule, then compare it on frozen test inputs."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from io import BytesIO
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch

from cifar_pixels import area_pixels, quantized_pixels
from eval_cifar_board import image_features, reference_scores
from eval_cifar_flip import CLASSES, array_batches, image_batches, margins
from train_cifar_multiview import RELEASE, RELEASE_MARGIN, read_bundle
from train_cifar_quadrants import split_indices, write_csv
from train_cifar_retrained import dataset


BENCH = Path(__file__).resolve().parents[2] / "03_实验与结果/results/bench"
LEARNING = BENCH / "image_learning_20261204"
TRIAL = BENCH / "image_transfer_20261204"
sys.path.insert(0, str(LEARNING))
from compare_second_pass import DENOMINATOR, FRACTION_BITS, training_scale


WEIGHTS = ((1, 1), (2, 1), (1, 2))
RUNS = ("single", "release", "dual", "fixed_first", "fixed_mirror", "chosen")
RULE_HEADER = ("comparison", "threshold", "if_true", "if_false")


def prepare_stl(source, output, split="test"):
    names = (source / "class_names.txt").read_text().split()
    count = 800 if split == "test" else 500
    labels = np.fromfile(source / f"{split}_y.bin", dtype=np.uint8)
    np.testing.assert_array_equal(np.bincount(labels, minlength=11), [0] + [count] * 10)
    category = ["automobile" if name == "car" else name for name in names]
    mapped = np.array([-1] + [CLASSES.index(name) if name != "monkey" else -1 for name in category])
    if len(names) != 10 or sorted(mapped[1:]) != [-1, 0, 1, 2, 3, 4, 5, 7, 8, 9]:
        raise ValueError("STL-10 class names do not map to the expected nine classes")
    indices = np.flatnonzero(mapped[labels] >= 0)
    side = 96
    channel_bytes = side * side
    image_bytes = 3 * channel_bytes
    raw = np.memmap(source / f"{split}_X.bin", dtype=np.uint8, mode="r").reshape(len(labels), image_bytes)
    planes = raw.reshape(len(labels), 3, side, side)
    images = np.empty((len(indices), 32, 32, 3), dtype=np.uint8)
    for output_index, source_index in enumerate(indices):

        rgb = np.asarray(planes[source_index].transpose(2, 1, 0))
        file_row = raw[source_index]
        for y, x in ((0, 1), (17, 63), (95, 0)):
            np.testing.assert_array_equal(rgb[y, x], file_row[x * side + y::channel_bytes])
        photo = Image.fromarray(rgb)
        images[output_index] = ImageOps.fit(photo, (32, 32), method=Image.Resampling.LANCZOS)
        png = BytesIO()
        photo.save(png, format="PNG")
        png.seek(0)
        expected_pixels = image_features(png, size=10)
        batch, _ = next(array_batches(images[output_index:output_index + 1],
                                      mapped[labels[source_index:source_index + 1]], None, 10))
        np.testing.assert_array_equal(batch[0], expected_pixels, err_msg=f"STL-10 row {source_index}")
    np.savez(output, images=images, labels=mapped[labels[indices]], source_indices=indices,
             source_labels=labels[indices])
    print(f"{output}: {len(indices)} images, {len(indices) * 300} signed input bytes match PNG", flush=True)


def input_bytes(raw):
    return quantized_pixels(area_pixels(raw.numpy(), 10)).transpose(0, 2, 3, 1)


def scores(pixels, primary, secondary, numerator):
    first = reference_scores(pixels, *primary).astype(np.int32)
    first_margin = margins(first)
    selected = first_margin <= RELEASE_MARGIN
    flip = pixels[selected, :, ::-1, :]
    mirrored = np.empty((len(flip), len(CLASSES)), dtype=np.int32)
    extra = np.empty_like(mirrored)
    if len(flip):
        mirrored[:] = reference_scores(flip, *primary)
        raw = reference_scores(flip, *secondary).astype(np.int32)
        extra[:] = (raw * numerator + DENOMINATOR // 2) >> FRACTION_BITS
    return first, first_margin, selected, mirrored, extra


def chosen_scores(first, first_margin, extra, rule):
    comparison, threshold, if_true, if_false = rule
    if comparison == "first_margin":
        prefer = first_margin <= threshold
    else:
        prefer = margins(extra) - first_margin >= threshold
    chosen = np.where(prefer, if_true, if_false)
    first_weight, extra_weight = np.asarray(WEIGHTS)[chosen].T
    return (first_weight[:, None] * first + extra_weight[:, None] * extra).argmax(axis=1), chosen


def controls(first, selected, mirrored, extra):
    source = first.argmax(axis=1)
    predictions = {"single": source}
    for name, (a, b), second in (("release", (1, 1), mirrored),
                                 ("dual", WEIGHTS[0], extra),
                                 ("fixed_first", WEIGHTS[1], extra),
                                 ("fixed_mirror", WEIGHTS[2], extra)):
        predictions[name] = source.copy()
        predictions[name][selected] = (a * first[selected] + b * second).argmax(axis=1)
    return predictions


def rule_candidates():
    for name, thresholds in (("first_margin", (0, 2, 4, 6, 8)),
                             ("relative_margin", (0, 4, 8))):
        for threshold in thresholds:
            for if_true, if_false in permutations(range(len(WEIGHTS)), 2):
                yield name, threshold, if_true, if_false


def choose(args, primary, secondary):
    raw, labels = dataset(args.train, raw=True)
    valid, train = split_indices(len(labels))
    calibration_raw = raw[train[:2048]]
    calibration = torch.from_numpy(area_pixels(calibration_raw.numpy(), 10) / 127.5 - 1)
    primary_scale = training_scale(RELEASE, calibration)
    secondary_scale = training_scale(LEARNING / "candidate", calibration)
    numerator = round(secondary_scale / primary_scale * DENOMINATOR)
    cal = sum(int((margins(reference_scores(pixels, *primary).astype(np.int32)) <= RELEASE_MARGIN).sum())
              for pixels in np.array_split(input_bytes(calibration_raw), 8))
    parts = [scores(pixels, primary, secondary, numerator)
             for pixels in np.array_split(input_bytes(raw[valid]), 16)]
    first, gaps, selected, mirror, extra = [np.concatenate(arrays) for arrays in zip(*parts, strict=True)]
    expected = labels[valid].numpy()
    predictions = controls(first, selected, mirror, extra)
    control_correct = {name: int((result == expected).sum()) for name, result in predictions.items()}
    records = []
    for rule in rule_candidates():
        adaptive, chosen = chosen_scores(first[selected], gaps[selected], extra, rule)
        correct = (predictions["single"][~selected] == expected[~selected]).sum()
        correct += (adaptive == expected[selected]).sum()
        records.append((*rule, int(correct), *np.bincount(chosen, minlength=len(WEIGHTS))))
    records.sort(key=lambda row: -row[4])
    winner = records[0]
    write_csv(args.out / "rule.csv", (*RULE_HEADER, "correct", "best_control_correct", "valid_total",
                                     "valid_replays", "calibration_replays", "calibration_total",
                                     "primary_scale", "secondary_scale", "numerator"),
              [(*winner[:5], max(control_correct.values()), len(valid), int(selected.sum()), cal,
                len(calibration_raw), primary_scale, secondary_scale, numerator)])
    write_csv(args.out / "validation_rules.csv", (*RULE_HEADER, "correct", "equal_weight", "more_first",
                                                   "more_mirror"), records)
    write_csv(args.out / "validation_controls.csv", ("method", "correct", "total", "replays"),
              [(name, count, len(valid), 0 if name == "single" else int(selected.sum()))
               for name, count in control_correct.items()])
    print(f"Calibration {cal}/{len(calibration_raw)} replays, validation {int(selected.sum())}/{len(valid)} replays")
    print(f"Validation: {control_correct}, adaptive {winner}", flush=True)


def frozen_rule(directory):
    with (directory / "rule.csv").open(newline="") as stream:
        frozen = next(csv.DictReader(stream))
    rule = (frozen["comparison"], *(int(frozen[name]) for name in RULE_HEADER[1:]))
    return rule, int(frozen["numerator"])


def compare(args, primary, secondary):
    rule, numerator = frozen_rule(args.out)
    summary = []
    for source in args.test:
        name = source.stem.removesuffix("_data")
        parts = []
        for pixels, labels in image_batches(source, None, 10):
            first, gaps, selected, mirror, extra = scores(pixels, primary, secondary, numerator)
            predictions = controls(first, selected, mirror, extra)
            chosen = predictions["single"].copy()
            weight = np.full(len(labels), -1)
            chosen[selected], weight[selected] = chosen_scores(first[selected], gaps[selected], extra, rule)
            mirror_margin = np.full(len(labels), -1)
            mirror_margin[selected] = margins(extra)
            parts.append(np.column_stack((labels, gaps, selected, mirror_margin, weight,
                                          *predictions.values(), chosen)))
        rows = np.concatenate(parts)
        labels, _, repeated, _, _, *results = rows.T
        indices = np.arange(len(rows))
        if source.name == "stl10-test-cifar9.npz":
            with np.load(source) as prepared:
                indices = prepared["source_indices"]
        write_csv(args.out / f"{name}_images.csv", ("source_index", "label", "first_margin", "repeated",
                                                    "mirror_margin", "weight", *RUNS), zip(indices, *rows.T))
        for label in ("all", *range(len(CLASSES))):
            take = np.ones(len(labels), dtype=bool) if label == "all" else labels == label
            correct = [pred[take] == labels[take] for pred in results]
            for method, right in zip(RUNS, correct, strict=True):
                summary.append((name, label, method, int(take.sum()), int(right.sum()),
                                0 if method == "single" else int(repeated[take].sum()),
                                int((right & ~correct[1]).sum()), int((~right & correct[1]).sum()),
                                int((right & ~correct[2]).sum()), int((~right & correct[2]).sum())))
        print(name, len(labels), dict(zip(RUNS, [int((r == labels).sum()) for r in results])),
              int(repeated.sum()), flush=True)
    write_csv(args.out / "test_summary.csv", ("source", "class", "method", "total", "correct", "replayed",
                                              "improved_vs_release", "worsened_vs_release",
                                              "improved_vs_dual", "worsened_vs_dual"), summary)


def read_board(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    fields = ("index", "label", "margin", "flipped", "original_prediction", "final_prediction", "image_cycles")
    record = np.array([[int(row[name]) for name in fields] for row in rows]).T
    result = [np.array([[int(row[f"{part}_{label}"] or 0) for label in CLASSES] for row in rows])
              for part in ("original", "flip", "final")]
    return record, result


def compare_board(args, primary, secondary):
    source, default_path, dual_path = args.board
    rule, numerator = frozen_rule(args.out)
    default, default_scores = read_board(default_path)
    dual, dual_scores = read_board(dual_path)
    indices, labels, gaps, repeated, singles, release, default_cycles = default
    np.testing.assert_array_equal(indices, np.arange(len(indices)))
    np.testing.assert_array_equal(default[:5], dual[:5])
    np.testing.assert_array_equal(default_scores[0], dual_scores[0])
    selected = repeated.astype(bool)
    parts = []
    for pixels, expected in image_batches(source, None, 10):
        first, first_margin, used, mirror, extra = scores(pixels, primary, secondary, numerator)
        parts.append((np.asarray(expected), first, first_margin, used, mirror, extra))
    expected, first, first_margin, used, mirror, extra = [np.concatenate(group) for group in zip(*parts, strict=True)]
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(gaps, first_margin)
    np.testing.assert_array_equal(selected, used)
    np.testing.assert_array_equal(default_scores[0], first)
    chosen = singles.copy()
    chosen[selected], _ = chosen_scores(first[selected], first_margin[selected], dual_scores[1][selected], rule)
    for record, submitted, contribution in ((default, default_scores, mirror), (dual, dual_scores, extra)):
        np.testing.assert_array_equal(submitted[1][selected], contribution)
        np.testing.assert_array_equal(submitted[1][~selected], 0)
        np.testing.assert_array_equal(submitted[2], first + submitted[1])
        np.testing.assert_array_equal(record[4], first.argmax(axis=1))
        np.testing.assert_array_equal(record[5], submitted[2].argmax(axis=1))
    name = source.stem.removesuffix("_data")
    with (args.out / f"{name}_images.csv").open(newline="") as stream:
        software = list(csv.DictReader(stream))
    np.testing.assert_array_equal(chosen, [int(row["chosen"]) for row in software])
    _, _, _, _, _, dual_result, dual_cycles = dual
    summary = []
    for label in ("all", *np.unique(labels)):
        take = np.ones(len(labels), dtype=bool) if label == "all" else labels == label
        actual = labels[take]
        correct = [int((pred[take] == actual).sum()) for pred in (singles, release, dual_result, chosen)]
        summary.append((label, len(actual), int(repeated[take].sum()), *correct,
                        float(default_cycles[take].mean()), float(dual_cycles[take].mean())))
    write_csv(args.out / f"{name}_board_summary.csv",
              ("class", "total", "replays", "single_correct", "release_correct", "dual_correct",
               "chosen_from_board_scores_correct", "release_mean_cycles", "dual_mean_cycles"),
              summary)
    print(f"{name}: {len(indices)} images match the references across both board captures; "
          f"{int((chosen == labels).sum())} correct with the new rule evaluated on the board's scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-stl", type=Path, help="directory containing the original STL-10 files")
    action.add_argument("--train", type=Path, help="CIFAR-10 official training parquet")
    action.add_argument("--test", type=Path, nargs="+", help="prepared STL-10 or prior CIFAR test files")
    action.add_argument("--board", type=Path, nargs=3, metavar=("BATCH", "DEFAULT_CSV", "DUAL_CSV"),
                        help="verify captures and apply the chosen rule to the board's scores")
    parser.add_argument("--out", type=Path, default=TRIAL, help="directory for frozen rule and results")
    parser.add_argument("--stl-output", type=Path, help="path for the 32-by-32 batch NPZ")
    parser.add_argument("--stl-split", choices=("train", "test"), default="test")
    args = parser.parse_args()
    if args.prepare_stl:
        output = args.stl_output or args.prepare_stl / f"stl10-{args.stl_split}-cifar9.npz"
        prepare_stl(args.prepare_stl, output, split=args.stl_split)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    primary, secondary = read_bundle(RELEASE), read_bundle(LEARNING / "candidate")
    command = choose if args.train else compare_board if args.board else compare
    command(args, primary, secondary)


if __name__ == "__main__":
    main()
