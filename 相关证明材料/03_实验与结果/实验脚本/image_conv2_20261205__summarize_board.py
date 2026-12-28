"""Summarize paired EPV32 measurements from the five image sources."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np


CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SCORES = tuple(f"{stage}_{name}" for stage in ("original", "flip", "final") for name in CLASSES)
COMMON = ("index", "image_id", "label", "margin", "flipped", "inference_count",
          "original_prediction", *SCORES[:10])
IDENTICAL = (*COMMON, "final_prediction", *SCORES[10:])


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_rows(a, b, columns):
    for left, right in zip(a, b, strict=True):
        for column in columns:
            if left[column] != right[column]:
                raise ValueError(f"Image {left['index']}: {column} {left[column]} != {right[column]}")


def accuracy(old, new):
    old_hit = [row["final_prediction"] == row["label"] for row in old]
    new_hit = [row["final_prediction"] == row["label"] for row in new]
    changed = list(zip(old_hit, new_hit, strict=True))
    return dict(images=len(old), original_correct=sum(old_hit), mixed_correct=sum(new_hit),
                corrected=changed.count((False, True)), regressed=changed.count((True, False)))


def values(rows, column):
    return [int(row[column]) for row in rows]


def timings(rows):
    return {column: round(mean(values(rows, column)), 4)
            for column in ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_cycles", "image_cycles")}


def source_summary(name, old, kernel, mixed):
    result = dict(source=name, **accuracy(old, mixed), mirror_requests=sum(values(old, "flipped")))
    for variant, rows in (("original", old), ("kernel", kernel), ("mixed", mixed)):
        result.update({f"{variant}_{column}": value for column, value in timings(rows).items()})
        result[f"{variant}_p95_image_cycles"] = float(np.percentile(values(rows, "image_cycles"), 95))
        result[f"{variant}_mean_request_ms"] = round(mean(float(row["request_ms"]) for row in rows), 4)
    result["kernel_saved_cycles_per_image"] = round(
        mean(a-b for a, b in zip(values(old, "image_cycles"), values(kernel, "image_cycles"), strict=True)), 4)
    return result


def class_summary(name, old, mixed):
    for i, label in enumerate(CLASSES):
        a = [row for row in old if row["label"] == str(i)]
        if not a:
            continue
        b = [row for row in mixed if row["label"] == str(i)]
        result = dict(source=name, label=label, **accuracy(a, b))
        for variant, rows in (("original", a), ("mixed", b)):
            predictions = [int(row["final_prediction"]) for row in rows]
            wrong = [predictions.count(other) if other != i else -1 for other in range(len(CLASSES))]
            largest = max(wrong)
            result.update({f"{variant}_predicted_{category}": predictions.count(other)
                           for other, category in enumerate(CLASSES)})
            result[f"{variant}_most_frequent_error"] = CLASSES[wrong.index(largest)] if largest else ""
            result[f"{variant}_most_frequent_error_count"] = largest
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "kernel", "mixed", "sources", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    old, kernel, mixed = (read(path) for path in (args.original, args.kernel, args.mixed))
    compare_rows(old, kernel, IDENTICAL)
    compare_rows(kernel, mixed, COMMON)
    by_source, by_class = [], []
    ranges = read(args.sources)
    if len(old) != int(ranges[-1]["end_index_exclusive"]):
        raise ValueError("The source list does not cover the measured images")
    for row in ranges:
        part = slice(int(row["first_index"]), int(row["end_index_exclusive"]))
        name = row["source"]
        by_source.append(source_summary(name, old[part], kernel[part], mixed[part]))
        by_class.extend(class_summary(name, old[part], mixed[part]))
    by_source.append(source_summary("all", old, kernel, mixed))
    write(args.out / "board_by_source.csv", by_source)
    write(args.out / "board_by_class.csv", by_class)
    for row in by_source:
        print(row["source"], row["original_correct"], row["mixed_correct"], row["images"],
              row["corrected"], row["regressed"], row["kernel_saved_cycles_per_image"])


if __name__ == "__main__":
    main()
