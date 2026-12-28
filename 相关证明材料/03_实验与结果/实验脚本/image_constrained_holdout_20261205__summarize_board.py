"""Summarize paired board runs for the constrained truck/pet experiment."""

import csv
from pathlib import Path
from statistics import mean

import numpy as np

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SOURCES = (
    ("CIFAR-10", 0, 10000),
    ("CIFAR-10.1", 10000, 12000),
    ("CIFAR-10.2", 12000, 14000),
    ("STL-10", 14000, 21200),
    ("COCO", 21200, 21469),
    ("Open Images test", 21469, 21981),
    ("Open Images validation", 21981, 22365),
    ("CINIC-10 ImageNet", 22365, 23645),
)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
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
                baseline_cycles=mean(int(row["image_cycles"]) for row in base),
                candidate_cycles=mean(int(row["image_cycles"]) for row in candidate))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base, candidate = read(args.baseline), read(args.candidate)
    if len(base) != len(candidate):
        raise ValueError("Row counts differ")
    for i, (a, b) in enumerate(zip(base, candidate, strict=True)):
        if a["index"] != b["index"] or a["label"] != b["label"]:
            raise ValueError(f"Input order differs at {i}")
    by_source, by_class = [], []
    for name, start, end in SOURCES:
        a, b = base[start:end], candidate[start:end]
        by_source.append(dict(source=name, **metrics(a, b)))
        for label, category in enumerate(CLASSES):
            ids = [i for i in range(start, end) if int(base[i]["label"]) == label]
            if not ids:
                continue
            by_class.append(dict(source=name, label=category,
                                 **metrics([base[i] for i in ids], [candidate[i] for i in ids])))
    by_source.append(dict(source="all", **metrics(base, candidate)))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "board_by_source.csv", by_source)
    write(args.out / "board_by_class.csv", by_class)
    for row in by_source:
        print(row)


if __name__ == "__main__":
    main()
