"""Verify the fresh full-board acceptance run against archived score references."""

import csv
import io
import json
from pathlib import Path
from statistics import mean
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REPORT = Path(__file__).resolve().parent
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
SCORES = tuple(f"{stage}_{name}" for stage in ("original", "flip", "final") for name in CLASSES)
IDENTICAL = ("index", "label", "margin", "flipped", "original_prediction", "final_prediction", *SCORES)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_rows(a, b, columns, label):
    if len(a) != len(b):
        raise ValueError(f"{label}: row count {len(a)} != {len(b)}")
    for index, (left, right) in enumerate(zip(a, b, strict=True)):
        for column in columns:
            if left[column] != right[column]:
                raise ValueError(f"{label}: image {index}, {column}: {left[column]} != {right[column]}")
    return {"rows": len(a), "columns": len(columns), "identical": True}


def values(rows, column):
    return [int(row[column]) for row in rows]


def timing(rows):
    return {
        "mean_cycles": mean(values(rows, "image_cycles")),
        "p95_cycles": float(np.percentile(values(rows, "image_cycles"), 95)),
        "mean_conv1": mean(values(rows, "conv1_cycles")),
        "mean_conv2": mean(values(rows, "conv2_cycles")),
        "mean_pool_fc": mean(values(rows, "pool_fc_cycles")),
    }


def source_rows(current, original, kernel, mixed, ranges):
    result = []
    for source in ranges:
        part = slice(int(source["first_index"]), int(source["end_index_exclusive"]))
        rows = current[part]
        baseline = original[part]
        old = kernel[part]
        new_model = mixed[part]
        labels = np.asarray(values(rows, "label"))
        old_pred = np.asarray(values(rows, "final_prediction"))
        new_pred = np.asarray(values(new_model, "final_prediction"))
        old_hit, new_hit = old_pred == labels, new_pred == labels
        baseline_cycles = np.asarray(values(baseline, "image_cycles"))
        old_cycles = np.asarray(values(old, "image_cycles"))
        cycles = np.asarray(values(rows, "image_cycles"))
        result.append({
            "source": source["source"],
            "images": len(rows),
            "default_correct": int(old_hit.sum()),
            "mixed_correct": int(new_hit.sum()),
            "mixed_corrected": int((~old_hit & new_hit).sum()),
            "mixed_regressed": int((old_hit & ~new_hit).sum()),
            "mirror_requests": sum(values(rows, "flipped")),
            "original_mean_cycles": float(baseline_cycles.mean()),
            "initial_kernel_mean_cycles": float(old_cycles.mean()),
            "default_mean_cycles": float(cycles.mean()),
            "default_p95_cycles": float(np.percentile(cycles, 95)),
            "default_conv2_cycles": int(rows[0]["conv2_cycles"]),
            "saved_vs_initial_kernel": float((old_cycles - cycles).mean()),
            "saved_vs_original": float((baseline_cycles - cycles).mean()),
            "saved_vs_original_pct": float((baseline_cycles - cycles).mean() / baseline_cycles.mean() * 100),
        })
    labels = np.asarray(values(current, "label"))
    old_pred = np.asarray(values(current, "final_prediction"))
    new_pred = np.asarray(values(mixed, "final_prediction"))
    old_hit, new_hit = old_pred == labels, new_pred == labels
    baseline_cycles = np.asarray(values(original, "image_cycles"))
    old_cycles = np.asarray(values(kernel, "image_cycles"))
    cycles = np.asarray(values(current, "image_cycles"))
    result.append({
        "source": "all",
        "images": len(current),
        "default_correct": int(old_hit.sum()),
        "mixed_correct": int(new_hit.sum()),
        "mixed_corrected": int((~old_hit & new_hit).sum()),
        "mixed_regressed": int((old_hit & ~new_hit).sum()),
        "mirror_requests": sum(values(current, "flipped")),
        "original_mean_cycles": float(baseline_cycles.mean()),
        "initial_kernel_mean_cycles": float(old_cycles.mean()),
        "default_mean_cycles": float(cycles.mean()),
        "default_p95_cycles": float(np.percentile(cycles, 95)),
        "default_conv2_cycles": int(current[0]["conv2_cycles"]),
        "saved_vs_initial_kernel": float((old_cycles - cycles).mean()),
        "saved_vs_original": float((baseline_cycles - cycles).mean()),
        "saved_vs_original_pct": float((baseline_cycles - cycles).mean() / baseline_cycles.mean() * 100),
    })
    return result


def class_rows(current, mixed, ranges):
    result = []
    for source in ranges:
        part = slice(int(source["first_index"]), int(source["end_index_exclusive"]))
        for label, name in enumerate(CLASSES):
            indices = [i for i in range(part.start, part.stop) if int(current[i]["label"]) == label]
            if not indices:
                continue
            old_hit = [int(current[i]["final_prediction"]) == label for i in indices]
            new_hit = [int(mixed[i]["final_prediction"]) == label for i in indices]
            changed = list(zip(old_hit, new_hit, strict=True))
            result.append({
                "source": source["source"],
                "label": name,
                "images": len(indices),
                "default_correct": sum(old_hit),
                "mixed_correct": sum(new_hit),
                "mixed_corrected": changed.count((False, True)),
                "mixed_regressed": changed.count((True, False)),
            })
    return result


def main():
    current = read(REPORT / "current_default_all.csv")
    mixed = read(REPORT / "mixed_source_all.csv")
    archive = zipfile.ZipFile(ROOT / "03_实验与结果/results/bench/image_conv2_20261205/board_per_image.zip")
    original = list(csv.DictReader(io.TextIOWrapper(archive.open("original.csv"), encoding="utf-8-sig")))
    kernel = list(csv.DictReader(io.TextIOWrapper(archive.open("kernel.csv"), encoding="utf-8-sig")))
    archived_mixed = list(csv.DictReader(io.TextIOWrapper(archive.open("mixed.csv"), encoding="utf-8-sig")))
    ranges = read(ROOT / "03_实验与结果/results/bench/image_conv2_20261205/test_source_ranges.csv")
    checks = {
        "current_scores_and_decisions_vs_original": compare_rows(current, original, IDENTICAL, "current vs original"),
        "current_scores_and_decisions_vs_archived_kernel": compare_rows(current, kernel, IDENTICAL, "current"),
        "mixed_scores_and_decisions_vs_archived_mixed": compare_rows(mixed, archived_mixed, IDENTICAL, "mixed"),
        "mixed_cycles_vs_archived_mixed": compare_rows(
            mixed, archived_mixed, ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "first_cycles", "image_cycles"), "mixed cycles"),
    }
    by_source = source_rows(current, original, kernel, mixed, ranges)
    by_class = class_rows(current, mixed, ranges)
    write(REPORT / "acceptance_by_source.csv", by_source)
    write(REPORT / "acceptance_by_class.csv", by_class)
    (REPORT / "comparison_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in by_source:
        print(row)
    print(checks)


if __name__ == "__main__":
    main()
