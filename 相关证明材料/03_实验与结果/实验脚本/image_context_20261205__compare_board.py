"""Join the NICO++ holdout to existing images and summarize paired board results."""

import argparse
from pathlib import Path
from statistics import mean
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "image_conv2_20261205"))
from summarize_board import CLASSES, read, write

RUNS = ("default", "initial", "ordinary", "style")
PAIRS = (("default", "ordinary"), ("default", "style"), ("initial", "ordinary"),
         ("initial", "style"), ("ordinary", "style"))


def prepare(args):
    with np.load(args.previous) as earlier, np.load(args.held) as independent:
        labels_old = earlier["labels"]
        labels_new = independent["labels"]
        images = np.concatenate((earlier["images"], independent["images"]))
        labels = np.concatenate((labels_old, labels_new))
        contexts = independent["context"]
    ranges = []
    start = 0
    for row in read(args.previous_summary):
        size = int(row["images"])
        ranges.append(dict(source=row["source"], first_index=start, end_index_exclusive=start+size))
        start += size
    if start != len(labels_old):
        raise ValueError("Previously measured photo counts do not agree")
    for context in dict.fromkeys(contexts.tolist()):
        size = int(np.count_nonzero(contexts == context))
        if not np.all(contexts[start-len(labels_old):start-len(labels_old)+size] == context):
            raise ValueError("Context photos must be consecutive")
        ranges.append(dict(source=f"NICO++ {context}", first_index=start, end_index_exclusive=start+size))
        start += size
    np.savez_compressed(args.out / "board_inputs.npz", images=images, labels=labels)
    write(args.out / "board_ranges.csv", ranges)


def results(group):
    correctness = {}
    result = {}
    for name, rows in group.items():
        correct = [row["label"] == row["final_prediction"] for row in rows]
        correctness[name] = np.asarray(correct, dtype=bool)
        result[name+"_correct"] = sum(correct)
        result[name+"_cycles"] = round(mean(int(row["image_cycles"]) for row in rows), 4)
        result[name+"_conv2"] = round(mean(int(row["conv2_cycles"]) for row in rows), 4)
    for old, new in PAIRS:
        before, after = correctness[old], correctness[new]
        key = f"{old}_to_{new}"
        result[key+"_gained"] = int((~before & after).sum())
        result[key+"_lost"] = int((before & ~after).sum())
    return result


def summarize(args):
    rows = {mode: read(args.captures / f"{mode}.csv") for mode in RUNS}
    for captures in zip(*rows.values(), strict=True):
        if len({item["label"] for item in captures}) != 1:
            raise ValueError(f"Labels differ at {captures[0]['index']}")
        if any(item["inference_count"] != "1" for item in captures[1:]):
            raise ValueError("The 12×12 models must each use single-pass inference")
    by_source, by_class = [], []
    ranges = read(args.ranges)
    for range_row in ranges:
        first, stop = (int(range_row[key]) for key in ("first_index", "end_index_exclusive"))
        domain = range_row["source"]
        group = {name: rows[name][first:stop] for name in RUNS}
        by_source.append(dict(source=domain, images=stop-first, **results(group)))
        for i, label in enumerate(CLASSES):
            selected = {name: [row for row in group[name] if row["label"] == str(i)] for name in RUNS}
            if not selected["default"]:
                continue
            row = dict(source=domain, label=label, images=len(selected["default"]), **results(selected))
            for name, subset in selected.items():
                codes = [int(item["final_prediction"]) for item in subset]
                row.update({f"{name}_predicted_{category}": codes.count(j) for j, category in enumerate(CLASSES)})
            by_class.append(row)
    write(args.out / "board_by_source.csv", by_source)
    write(args.out / "board_by_class.csv", by_class)
    for row in by_source:
        print(row["source"], row["images"], *(row[name+"_correct"] for name in RUNS))


def compare_tail(args):
    before, after = read(args.before), read(args.after)
    compared = ("index", "label", "margin", "flipped", "inference_count", "original_prediction",
                "final_prediction", *(f"{mode}_{label}" for mode in ("original", "flip", "final")
                                      for label in CLASSES))
    changed = [left["index"] for left, right in zip(before, after, strict=True)
               if any(left[key] != right[key] for key in compared)]
    if changed:
        raise ValueError(f"Changing the last two convolution rows changed scores for image {changed[0]}")
    metrics = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_cycles", "image_cycles")
    values = []
    for metric in metrics:
        old = np.asarray([int(row[metric]) for row in before])
        new = np.asarray([int(row[metric]) for row in after])
        values.append(dict(metric=metric, images=len(old), before=old.mean(), after=new.mean(),
                           saved=(old-new).mean(), before_p95=np.percentile(old, 95),
                           after_p95=np.percentile(new, 95)))
        if metric == "image_cycles":
            print(len(old), "unchanged classifications.", "Mean cycles", old.mean(), new.mean())
    write(args.out / "conv2_tail_cycles.csv", values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    summary = commands.add_parser("summarize")
    comparison = commands.add_parser("compare-tail")
    for command, names in ((preparation, ("previous", "previous-summary", "held", "out")),
                           (summary, ("ranges", "captures", "out")),
                           (comparison, ("before", "after", "out"))):
        for name in names:
            command.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    {"prepare": prepare, "summarize": summarize, "compare-tail": compare_tail}[args.command](args)


if __name__ == "__main__":
    main()
