"""Compare the two-row fits with the fixed vehicle and cat-only board results."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile
import csv


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH/"image_conv2_20261205"))
from summarize_board import CLASSES, read, write


FIXED = tuple(f"final_{name}" for name in CLASSES if name not in ("cat", "dog"))
LAYER_CYCLES = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles")
RANGES = (
    ("CIFAR-10", 0, 10000), ("CIFAR-10.1", 10000, 12000), ("CIFAR-10.2", 12000, 14000),
    ("STL-10", 14000, 21200), ("COCO", 21200, 21469), ("Open Images test", 21469, 21981),
    ("Open Images validation", 21981, 22365), ("CINIC-10 test ImageNet", 22365, 23645),
    ("CINIC-10 validation ImageNet", 23645, 24925), ("Oxford-IIIT Pet", 24925, 25525),
    ("New VOC2007 test crops", 25525, 26360), ("New CINIC-10 train ImageNet", 26360, 27640),
)
HOLDOUT_START = RANGES[-2][1]


def earlier_archive(folder, member):
    with ZipFile(BENCH/folder/"board_per_image.zip") as file:
        return list(csv.DictReader(file.read(member).decode().splitlines()))


def compare(before, after):
    for a, b in zip(before, after, strict=True):
        for name in ("label", "inference_count", *FIXED, *LAYER_CYCLES):
            if a[name] != b[name]:
                raise ValueError(f"Image {b['index']} differs at {name}: {a[name]} and {b[name]}")


def model_results(work):
    vehicle = earlier_archive("image_cifar102_adaptation_20261205", "board_vehicle_selected.csv")
    vehicle += earlier_archive("image_cat_row_20261205", "board_vehicle.csv")
    cat_only = earlier_archive("image_cat_row_20261205", "board_vehicle_learned.csv")
    old_vehicle = vehicle+read(work/"board_vehicle.csv")
    old_cat = cat_only+read(work/"board_cat_only.csv")
    joint = read(work/"board_joint.csv")
    margin = read(work/"board_margin6.csv")
    compare(old_vehicle, joint)
    compare(old_cat, joint)
    compare(old_cat[HOLDOUT_START:], margin)
    return {"vehicle": old_vehicle, "cat_only": old_cat, "joint": joint,
            "margin6": [None]*HOLDOUT_START+margin}


def measures(models):
    control = models["cat_only"]
    result = {}
    for name, rows in models.items():
        if any(row is None for row in rows):
            result.update({f"{name}_{key}": "" for key in ("correct", "cycles", "corrected", "regressed")})
            continue
        correct = [row["label"] == row["final_prediction"] for row in rows]
        compare_to = [(row["label"] == row["final_prediction"], ok)
                      for row, ok in zip(control, correct, strict=True)]
        result.update({f"{name}_correct": sum(correct),
                       f"{name}_cycles": round(mean(int(row["image_cycles"]) for row in rows), 4),
                       f"{name}_corrected": compare_to.count((False, True)),
                       f"{name}_regressed": compare_to.count((True, False))})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    models = model_results(args.work)
    sources, classes, changes = [], [], []
    for source, start, end in (*RANGES, ("New images combined", HOLDOUT_START, RANGES[-1][2]),
                               ("All images", 0, RANGES[-1][2])):
        rows = {key: data[start:end] for key, data in models.items()}
        sources.append(dict(source=source, images=end-start, **measures(rows)))
        for label, name in enumerate(CLASSES):
            indexes = [i for i, row in enumerate(rows["cat_only"]) if row["label"] == str(label)]
            if not indexes:
                continue
            group = {key: [data[i] for i in indexes] for key, data in rows.items()}
            classes.append(dict(source=source, label=name, images=len(indexes), **measures(group)))
            transitions = Counter((int(a["final_prediction"]), int(b["final_prediction"]))
                                  for a, b in zip(group["cat_only"], group["joint"], strict=True))
            changes.extend(dict(source=source, label=name, previous=CLASSES[a], updated=CLASSES[b], images=n)
                           for (a,b),n in sorted(transitions.items()) if a != b)
    write(args.out/"board_by_source.csv", sources)
    write(args.out/"board_by_class.csv", classes)
    write(args.out/"board_changed_predictions.csv", changes)


if __name__ == "__main__":
    main()
