"""Select an INT8 CIFAR-10 resolution cascade on validation, then score it on test."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from functools import partial
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from eval_cifar_board import ROOT, image_features, int8_parameters, load_head, load_model, reference_scores
from eval_cifar_flip import CLASSES, margins
from train_cifar_quadrants import split_indices


BENCH = ROOT / "03_实验与结果/results/bench"
MODELS = {8: BENCH / "cifar_mean_20261204", 10: BENCH / "cifar10x10_20261204"}
CLOCK = 30_303
CAP_CYCLES = 45_454
SINGLE = {8: 27_855, 10: 60_025}
DOUBLE = {8: 56_525, 10: 121_351}


def score_images(images):
    results = {}
    for size, directory in MODELS.items():
        model = load_model(str(directory / "cifar_int8.h"), str(ROOT))
        infer = partial(reference_scores, parameters=int8_parameters(model.graph),
                        head=load_head(directory / "cifar_quadrants.npz"))
        batches = []
        for start in range(0, len(images), 256):
            rows = images.slice(start, 256).to_pylist()
            pixels = np.stack([image_features(BytesIO(row["bytes"]), size) for row in rows])
            batches.append(np.stack((infer(pixels), infer(pixels[:, :, ::-1, :])), axis=1))
        results[size] = np.concatenate(batches).astype(np.int16)
    return results


def standard(scores, size, cutoff):
    original, mirror = scores[size].transpose(1, 0, 2)
    selected = margins(original) <= cutoff
    combined = original + selected[:, None] * mirror
    cycles = np.where(selected, DOUBLE[size], SINGLE[size])
    return combined, cycles, selected


def cascade(scores, start, cutoff, weight8, weight10):
    first, cycles, mirrored = standard(scores, 8, start)
    passes = 1 + mirrored.astype(np.int16)
    selected = margins(first) <= cutoff * passes
    fused = weight8 * first + weight10 * scores[10][:, 0] * passes[:, None]
    return np.where(selected[:, None], fused, first), cycles + selected * SINGLE[10], selected


def metrics(predictions, cycles, selected, labels, original):
    correct = predictions.argmax(axis=1) == labels
    fixed = int(np.count_nonzero(correct & ~original))
    broken = int(np.count_nonzero(original & ~correct))
    differences = correct.astype(np.int8) - original
    half_width = 196 * differences.std(ddof=1) / np.sqrt(len(labels))
    gain = 100 * differences.mean()
    return (int(correct.sum()), f"{correct.mean():.6f}", int(selected.sum()),
            f"{cycles.mean():.3f}", f"{cycles.mean() / CLOCK:.6f}",
            int(np.quantile(cycles, .95, method="higher")), int(cycles.max()),
            fixed, broken, f"{gain:.3f}", f"{gain-half_width:.3f}", f"{gain+half_width:.3f}")


METRICS = ("correct", "accuracy", "extra_stage_images", "mean_cycles", "mean_ms",
           "p95_cycles", "max_cycles", "fixed", "broken", "gain_pp", "ci95_low_pp", "ci95_high_pp")


def write_csv(path, heading, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(heading)
        writer.writerows(rows)


def choose_rule(scores, labels, out):
    base = standard(scores, 8, 2)[0].argmax(axis=1) == labels
    routing = []
    for start in (-1, 2):
        first, _, mirrored = standard(scores, 8, start)
        limits = margins(first) // (1 + mirrored)
        for cutoff in range(int(limits.max()) + 1):
            for weight8, weight10 in ((0, 1), (1, 2), (1, 1), (2, 1)):
                predictions, cycles, chosen = cascade(scores, start, cutoff, weight8, weight10)
                if cycles.mean() <= CAP_CYCLES:
                    routing.append((start, cutoff, weight8, weight10,
                                    *metrics(predictions, cycles, chosen, labels, base)))

    routing.sort(key=lambda row: (-row[4], float(row[7])))
    route = routing[0][:4]

    mirror_only = []
    for cutoff in range(int(margins(scores[8][:, 0]).max()) + 1):
        predictions, cycles, chosen = standard(scores, 8, cutoff)
        if cycles.mean() <= CAP_CYCLES:
            mirror_only.append((cutoff, *metrics(predictions, cycles, chosen, labels, base)))
    mirror_only.sort(key=lambda row: (-row[1], float(row[4])))
    mirror = mirror_only[0][0]
    write_csv(out / "validation_cascade.csv", ("initial_mirror_cutoff", "route_cutoff", "weight8", "weight10",
                                               *METRICS), routing)
    write_csv(out / "validation_mirror.csv", ("mirror_cutoff", *METRICS), mirror_only)
    write_csv(out / "fixed_rule.csv", ("budget_cycles", "initial_mirror_cutoff", "route_cutoff",
                                      "weight8", "weight10", "mirror_control_cutoff"),
              [(CAP_CYCLES, *route, mirror)])
    return route, mirror


def results(scores, labels, rule, mirror):
    methods = {
        "8_single": standard(scores, 8, -1),
        "8_deployed": standard(scores, 8, 2),
        "8_budget_mirror": standard(scores, 8, mirror),
        "10_single": standard(scores, 10, -1),
        "10_deployed": standard(scores, 10, 3),
        "cascade": cascade(scores, *rule),
    }
    base = methods["8_deployed"][0].argmax(axis=1) == labels
    rows = [(name, *metrics(*result, labels, base)) for name, result in methods.items()]
    for name in ("8_budget_mirror", "10_single", "10_deployed"):
        control = methods[name][0].argmax(axis=1) == labels
        rows.append((f"cascade_vs_{name}", *metrics(*methods["cascade"], labels, control)))
    first = methods["8_single"][0].argmax(axis=1) == labels
    high = methods["10_single"][0].argmax(axis=1) == labels
    routed = methods["cascade"][2]
    overlap = [(name, int(group.sum()), int((group & first & high).sum()),
                int((group & first & ~high).sum()), int((group & ~first & high).sum()),
                int((group & ~first & ~high).sum()))
               for name, group in (("all", np.ones(len(labels), dtype=bool)), ("routed", routed))]
    return rows, overlap


def compare_board(path, scores, labels, size):
    original = scores[size][:, 0]
    final, _, chosen = standard(scores, size, 2 if size == 8 else 3)
    with path.open(encoding="utf-8", newline="") as stream:
        board = list(csv.DictReader(stream))
    expected = np.column_stack((np.arange(len(labels)), labels, chosen, original, final))
    columns = ("index", "label", "flipped", *(f"original_{name}" for name in CLASSES),
               *(f"final_{name}" for name in CLASSES))
    observed = np.array([[int(row[name]) for name in columns] for row in board])
    np.testing.assert_array_equal(expected, observed)
    return (size, len(labels), 20 * len(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = pq.read_table(args.train, columns=["img", "label"])
    if len(train) != 50_000:
        parser.error("train must contain the 50,000 CIFAR-10 training images")
    indices, _ = split_indices(len(train))
    validation = train.take(indices.tolist())
    validation_scores = score_images(validation["img"])
    validation_labels = validation["label"].to_numpy()
    rule, mirror = choose_rule(validation_scores, validation_labels, args.out)
    print(f"Validation rule saved before reading test data: {rule}, mirror control {mirror}", flush=True)

    test = pq.read_table(args.test, columns=["img", "label"])
    if len(test) != 10_000:
        parser.error("test must contain the 10,000 CIFAR-10 test images")
    test_scores = score_images(test["img"])
    test_labels = test["label"].to_numpy()
    board = BENCH / "shared_inference_20261204"
    matches = [compare_board(board / f"firmware_adaptive{suffix}.csv", test_scores, test_labels, size)
               for size, suffix in ((8, ""), (10, "10"))]
    write_csv(args.out / "board_match.csv", ("size", "images", "matched_scores"), matches)
    for name, scores, labels in (("validation", validation_scores, validation_labels),
                                 ("test", test_scores, test_labels)):
        rows, overlap = results(scores, labels, rule, mirror)
        write_csv(args.out / f"{name}_summary.csv", ("mode", *METRICS), rows)
        write_csv(args.out / f"{name}_overlap.csv",
                  ("scope", "images", "both_correct", "only_8_correct", "only_10_correct", "both_wrong"), overlap)
        for mode, correct, _, count, _, mean_ms, *_ in rows[:6]:
            print(f"{name} {mode}: {correct}/{len(labels)}, extra stage {count}, {mean_ms} ms estimated")


if __name__ == "__main__":
    main()
