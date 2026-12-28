"""Compare the CIFAR-10 weight and convolution variants measured on PYNQ-Z2."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


VARIANTS = ("original", "original_paired", "joint", "improved")
SCORES = [f"score_{index}" for index in range(10)]


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize_board(rows, clock):
    correct = sum(row["label"] == row["prediction"] for row in rows)
    cycles = int(np.median([int(row["cycles"]) for row in rows]))
    median, p95 = np.percentile([float(row["request_ms"]) for row in rows], (50, 95))
    return {"correct": correct, "accuracy_pct": 100 * correct / len(rows), "cycles": cycles,
            "board_ms": cycles / clock / 1000, "request_median_ms": float(median), "request_p95_ms": float(p95),
            "conv1_cycles": int(np.median([int(row["conv1_cycles"]) for row in rows])),
            "conv2_cycles": int(np.median([int(row["conv2_cycles"]) for row in rows])),
            "pool_fc_cycles": int(np.median([int(row["pool_fc_cycles"]) for row in rows]))}


def summarize_web(rows):
    metrics = ("total_ms", "browser_request_ms", "display_ms", "service_ms", "preprocess_ms",
               "board_request_ms", "arm_wait_ms", "axi_upload_ms", "axi_read_ms")
    stats = {}
    for label in sorted({row["label"] for row in rows}):
        selected = [row for row in rows if row["label"] == label]
        attempts = {row["block"]: row for row in selected}
        stats[label] = {"uploads": len(selected),
                        "startup_ms": [float(row["overlay_setup_ms"]) for row in attempts.values()],
                        "page_ready_ms": [float(row["page_ready_ms"]) for row in attempts.values()]}
        for metric in metrics:
            median, p95 = np.percentile([float(row[metric]) for row in selected], (50, 95))
            stats[label][metric] = {"median": float(median), "p95": float(p95)}
    return stats


def compare_models(original, improved):
    fixes, misses = 0, 0
    for previous, current in zip(original, improved):
        correct_before = previous["prediction"] == previous["label"]
        correct_now = current["prediction"] == current["label"]
        fixes += not correct_before and correct_now
        misses += correct_before and not correct_now
    class_results = []
    for category in range(10):
        label = str(category)
        before = Counter(row["prediction"] for row in original if row["label"] == label)
        after = Counter(row["prediction"] for row in improved if row["label"] == label)
        most_common_errors = [(int(prediction), count) for prediction, count in after.most_common()
                              if prediction != label][:2]
        class_results.append({"class": category, "images": sum(after.values()),
                              "original_correct": before[label], "improved_correct": after[label],
                              "common_errors": most_common_errors})
    return {"corrected": fixes, "regressed": misses, "class_results": class_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the board and browser measurements")
    parser.add_argument("--clock-mhz", type=float, default=30.30303)
    args = parser.parse_args()
    available = {path.stem for path in args.directory.glob("*.csv")}
    compare_weights = set(VARIANTS) <= available
    compare_kernels = {"improved", "sliding"} <= available
    if not (compare_weights or compare_kernels):
        parser.error("expected the four weight comparisons, or both improved.csv and sliding.csv")
    names = list(VARIANTS) if compare_weights else ["improved"]
    if compare_kernels:
        names.append("sliding")
    files = {name: load_rows(args.directory / f"{name}.csv") for name in names}
    reference_order = [(row["index"], row["label"]) for row in files[names[0]]]
    expected_indices = [str(index) for index in range(10000)]
    if [index for index, _ in reference_order] != expected_indices:
        parser.error("expected all 10,000 official test images in order")
    for name, rows in files.items():
        if [(row["index"], row["label"]) for row in rows] != reference_order:
            parser.error(f"{name} image indices differ from the original test")
        if any(int(row["score_differences"]) for row in rows):
            parser.error(f"{name} has board scores that differ from the integer reference")
    same_weights = [("original", "original_paired"), ("joint", "improved")] if compare_weights else []
    if compare_kernels:
        same_weights.append(("improved", "sliding"))
    for left, right in same_weights:
        for reference, tested in zip(files[left], files[right]):
            if any(reference[score] != tested[score] for score in SCORES):
                parser.error(f"{right} scores changed at image {reference['index']}")
    images = len(reference_order)
    summary = {"clock_mhz": args.clock_mhz, "images": images, "score_comparisons": images * len(SCORES)}
    summary.update({name: summarize_board(rows, args.clock_mhz) for name, rows in files.items()})
    if compare_weights:
        summary.update(compare_models(files["original"], files["improved"]))
        summary["cycles_saved_pct"] = 100 * (1 - summary["improved"]["cycles"] / summary["joint"]["cycles"])
    if compare_kernels:
        ratio = summary["sliding"]["cycles"] / summary["improved"]["cycles"]
        summary["sliding_vs_paired_cycles_saved_pct"] = 100 * (1 - ratio)
    browser = args.directory / "web.csv"
    if browser.is_file():
        summary["web"] = summarize_web(load_rows(browser))
    (args.directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name in files:
        result = summary[name]
        print(f"{name}: {result['correct']}/{images}, {result['cycles']} cycles, {result['board_ms']:.3f} ms")
    if compare_weights:
        print(f"Changed predictions: {summary['corrected']} corrected, {summary['regressed']} regressed")
    if compare_kernels:
        print(f"Sliding window saved {summary['sliding_vs_paired_cycles_saved_pct']:.2f}% of paired cycles")


if __name__ == "__main__":
    main()
