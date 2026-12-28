"""Summarize paired board runs on the three independent holdouts."""

import argparse
import csv
from pathlib import Path

import numpy as np

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SOURCES = (("COCO validation", 0, 317), ("COCO train", 317, 1341), ("Open Images", 1341, 1853))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(base, candidate):
    labels = np.asarray([int(row["label"]) for row in base])
    old = np.asarray([int(row["final_prediction"]) for row in base])
    new = np.asarray([int(row["final_prediction"]) for row in candidate])
    old_hit, new_hit = old == labels, new == labels
    return dict(images=len(labels), baseline_correct=int(old_hit.sum()), candidate_correct=int(new_hit.sum()),
                corrected=int((~old_hit & new_hit).sum()), regressed=int((old_hit & ~new_hit).sum()),
                baseline_cycles=float(np.mean([int(row["image_cycles"]) for row in base])),
                candidate_cycles=float(np.mean([int(row["image_cycles"]) for row in candidate])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base, candidate = read(args.baseline), read(args.candidate)
    by_source, by_class = [], []
    for name, start, end in SOURCES:
        a, b = base[start:end], candidate[start:end]
        by_source.append(dict(source=name, **metrics(a, b)))
        for label, category in enumerate(CLASSES):
            ids = [i for i in range(start, end) if int(base[i]["label"]) == label]
            if ids:
                by_class.append(dict(source=name, label=category,
                                     **metrics([base[i] for i in ids], [candidate[i] for i in ids])))
    by_source.append(dict(source="all", **metrics(base, candidate)))
    write(args.out / "board_holdout_by_source.csv", by_source)
    write(args.out / "board_holdout_by_class.csv", by_class)
    for row in by_source:
        print(row)


if __name__ == "__main__":
    main()
