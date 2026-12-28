"""Compare the same FPGA passes on previous image cohorts and the new A2D2 cohort."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/"image_domain_train_20261205"))
from board_domains import CLASSES, FRESH, load_csv, read_dataset, references, save_csv


CONTROL = {"official": "default", "small_base": "small_base", "dashcam": "small_ordinary"}
TRIALS = ("small_ordinary", "small_projected", "road_ordinary", "road_projected", "calibrated")


def legacy(args):
    before, after = (load_csv(args.previous/f"{name}.csv") for name in ("small_base", "small_ordinary"))
    losses, totals = [], []
    for row in load_csv(args.previous/"ranges.csv"):
        a, b = int(row["first_index"]), int(row["end_index_exclusive"])
        restored, lost = [], defaultdict(list)
        for former, current in zip(before[a:b], after[a:b], strict=True):
            if former["label"] == former["final_prediction"] and current["label"] != current["final_prediction"]:
                lost[int(former["label"]), int(current["final_prediction"])].append(int(former["margin"]))
            elif former["label"] != former["final_prediction"] and current["label"] == current["final_prediction"]:
                restored.append(current)
        gaps = [value for group in lost.values() for value in group]
        totals.append(dict(source=row["source"], images=b-a, gained=len(restored), lost=len(gaps),
                           median_old_top_gap=median(gaps) if gaps else ""))
        losses += [dict(source=row["source"], true=CLASSES[label], new_prediction=CLASSES[prediction],
                        images=len(margins), median_old_top_gap=median(margins))
                  for (label, prediction), margins in sorted(lost.items(), key=lambda item: -len(item[1]))]
    save_csv(args.out/"old_training_changes.csv", totals)
    save_csv(args.out/"old_training_lost_by_class.csv", losses)


def pack(args):
    previous, labels = read_dataset(args.previous/"combined.npz")
    fresh, fresh_labels = read_dataset(args.a2d2)
    src = load_csv(args.previous/"ranges.csv")
    endpoint = int(src[-1]["end_index_exclusive"])
    if endpoint != len(labels):
        raise ValueError("The previous image count differs from the previous table")
    count = endpoint+len(fresh_labels)
    src.append(dict(source="A2D2", first_index=endpoint, end_index_exclusive=count))
    save_csv(args.out/"ranges.csv", src)
    np.savez_compressed(args.out/"combined.npz", images=np.concatenate((previous, fresh)),
                        labels=np.concatenate((labels, fresh_labels)))
    print("Packed", count, "inputs with", len(fresh_labels), "new A2D2 photographs", flush=True)


def scores(captures, truth, index):
    target = truth[index]
    result, success = {"images": len(target)}, {}
    for name, (prediction, cycles, second) in captures.items():
        predicted = prediction[index]
        good = predicted == target
        result.update({f"{name}_correct": int(good.sum()), f"{name}_cycles": round(cycles[index].mean(), 3),
                       f"{name}_p95": float(np.percentile(cycles[index], 95)),
                       f"{name}_second": round(second[index].mean(), 3)})
        success[name] = good
    for name in TRIALS:
        for reference in ("small_base", "dashcam"):
            first, second = success[reference], success[name]
            result.update({f"{name}_vs_{reference}_gained": int((~first & second).sum()),
                           f"{name}_vs_{reference}_lost": int((first & ~second).sum())})
    return result


def summarize(args):
    ranges = load_csv(args.board/"ranges.csv")
    old_begin = next(int(row["first_index"]) for row in ranges if row["source"] == FRESH[0])
    old_scores = references(args.previous, old_begin)
    joined = {name: old_scores[old]+load_csv(args.board/f"a2d2_{name}.csv") for name, old in CONTROL.items()}
    joined.update({name: load_csv(args.board/f"{name}.csv") for name in TRIALS})
    _, truth = read_dataset(args.board/"combined.npz")
    captures = {}
    for name, output in joined.items():
        np.testing.assert_array_equal([int(row["label"]) for row in output], truth, err_msg=name)
        captures[name] = tuple(np.array([int(row[key]) for row in output])
                               for key in ("final_prediction", "image_cycles", "conv2_cycles"))
    grouped, by_class, matched = [], [], []
    calibration_source = load_csv(args.board.parent/"weights/calibration_selected.csv")[0]["source"]
    if calibration_source == "existing_dashcam":
        calibration_source = "dashcam"
    methods = (("small_ordinary", "small_projected"), ("road_ordinary", "road_projected"),
               (calibration_source, "calibrated"))
    for row in ranges:
        start, stop = int(row["first_index"]), int(row["end_index_exclusive"])
        index = np.arange(start, stop)
        grouped.append(dict(source=row["source"], **scores(captures, truth, index)))
        cohorts = [("all", index)]
        for label in np.unique(truth[index]):
            subset = index[truth[index] == label]
            by_class.append(dict(source=row["source"], label=CLASSES[label], **scores(captures, truth, subset)))
            cohorts.append((CLASSES[label], subset))
        for label, subset in cohorts:
            for before, after in methods:
                old_correct = captures[before][0][subset] == truth[subset]
                new_correct = captures[after][0][subset] == truth[subset]
                matched.append(dict(source=row["source"], label=label, images=len(subset), from_model=before,
                                    to_model=after, before_correct=int(old_correct.sum()), after_correct=int(new_correct.sum()),
                                    gained=int((~old_correct & new_correct).sum()),
                                    lost=int((old_correct & ~new_correct).sum())))
    save_csv(args.out/"board_by_source.csv", grouped)
    save_csv(args.out/"board_by_class.csv", by_class)
    save_csv(args.out/"board_by_method.csv", matched)
    fresh = load_csv(args.manifest)
    start = int(ranges[-1]["first_index"])
    np.testing.assert_array_equal([int(row["label"]) for row in fresh], truth[start:])
    groups, sizes = defaultdict(list), defaultdict(list)
    for idx, row in enumerate(fresh, start=start):
        groups[row["sequence"]].append(idx)
        size = "small" if float(row["area"]) <= .075 else "large"
        sizes[(CLASSES[int(row["label"])], size)].append(idx)
        for model, (prediction, _, _) in captures.items():
            row[model+"_prediction"] = CLASSES[prediction[idx]]
    by_sequence = []
    for key, members in groups.items():
        selection = np.array(members)
        for name, chosen in (("all", selection), ("automobile", selection[truth[selection] == 1]),
                             ("truck", selection[truth[selection] == 9])):
            if len(chosen):
                by_sequence.append(dict(sequence=key, label=name, **scores(captures, truth, chosen)))
    save_csv(args.out/"a2d2_by_sequence.csv", by_sequence)
    save_csv(args.out/"a2d2_by_size.csv", [
        dict(label=label, size=size, **scores(captures, truth, np.array(members)))
        for (label, size), members in sorted(sizes.items())
    ])
    save_csv(args.out/"a2d2_per_photo.csv", fresh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, function, paths in (
        ("diagnose", legacy, ("previous", "out")),
        ("pack", pack, ("previous", "a2d2", "out")),
        ("summarize", summarize, ("previous", "board", "manifest", "out")),
    ):
        command = modes.add_parser(name)
        for path in paths:
            command.add_argument("--"+path, type=Path, required=True)
        command.set_defaults(function=function)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.function(args)


if __name__ == "__main__":
    main()
