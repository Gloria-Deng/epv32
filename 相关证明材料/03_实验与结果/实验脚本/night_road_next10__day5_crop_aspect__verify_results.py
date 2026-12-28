#!/usr/bin/env python3
"""Verify crop reproduction, corrected boxes, scores, groups, and resolution outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tarfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
ROAD = BENCH / "road333_attribution"
DAY1 = BENCH / "night_road_next10/day1_data_split"
LOCATOR = BENCH / "image_vehicle_locator_20261205"
MODEL = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
MIO_TAR = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(LOCATOR), str(BENCH / "road333_tight_crop_20261206")]
from run_tight_crop import CLASS_NAMES, RESAMPLE, classify, open_photo, pixel_box, read_csv
from autotile.parser import load_model
from tools.cifar_quadrants import int8_parameters, load_head

SCHEMAS = ("legacy_pixel", "corrected")
VARIANTS = ("exact_bbox", "pixel_training_1p24", "aerial_region", "aspect_preserve_exact")


def main():
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    index = read_csv(ROAD / "road333_index.csv")
    predictions_csv = read_csv(HERE / "predictions.csv")
    day1_targets = {row["target_id"]: row for row in read_csv(DAY1 / "targets.csv")}
    checks = {}
    checks["prediction_rows"] = len(predictions_csv) == 333 * 2 * 4
    checks["legacy_counts"] = (
        summary["schemas"]["legacy_pixel"]["exact_bbox"]["correct"] == 15
        and summary["schemas"]["legacy_pixel"]["pixel_training_1p24"]["correct"] == 27
        and summary["schemas"]["legacy_pixel"]["aerial_region"]["correct"] == 28)
    checks["legacy_night_counts"] = (
        summary["schemas"]["legacy_pixel"]["exact_bbox"]["night_correct"] == 0
        and summary["schemas"]["legacy_pixel"]["pixel_training_1p24"]["night_correct"] == 3
        and summary["schemas"]["legacy_pixel"]["aerial_region"]["night_correct"] == 10)
    checks["legacy_night_binary_86"] = summary["schemas"]["legacy_pixel"]["exact_bbox"]["night_binary_correct"] == 86
    checks["legacy_night_majority_133"] = summary["schemas"]["legacy_pixel"]["exact_bbox"]["night_majority_car_correct"] == 133
    checks["archived_reproduction"] = all(all(item.values()) for item in summary["archived_checks"].values())
    checks["corrected_counts"] = (
        summary["schemas"]["corrected"]["exact_bbox"]["correct"] == 20
        and summary["schemas"]["corrected"]["pixel_training_1p24"]["correct"] == 34
        and summary["schemas"]["corrected"]["aerial_region"]["correct"] == 20
        and summary["schemas"]["corrected"]["aspect_preserve_exact"]["correct"] == 10)

    arrays = {}
    csv_lookup = {(row["schema"], row["variant"], row["road_target_id"]): row for row in predictions_csv}
    for schema in SCHEMAS:
        for variant in VARIANTS:
            with np.load(HERE / f"{schema}_{variant}_views.npz", allow_pickle=False) as stored:
                arrays[schema, variant] = {name: stored[name].copy() for name in stored.files}
            item = arrays[schema, variant]
            checks[f"{schema}_{variant}_shapes"] = (
                item["rgb"].shape == (333, 32, 32, 3) and item["pixels"].shape == (333, 12, 12, 3)
                and item["scores"].shape == (333, 10) and item["predictions"].shape == (333,))
            checks[f"{schema}_{variant}_argmax"] = np.array_equal(item["predictions"], item["scores"].argmax(axis=1))
            for i, row in enumerate(index):
                record = csv_lookup[schema, variant, row["road_target_id"]]
                if int(record["prediction"]) != int(item["predictions"][i]):
                    raise AssertionError(f"Prediction mismatch for {schema}/{variant}/{row['road_target_id']}")
                scores = [int(record[f"score_{name}"]) for name in CLASS_NAMES]
                if scores != item["scores"][i].tolist():
                    raise AssertionError(f"Score mismatch for {schema}/{variant}/{row['road_target_id']}")
                if record["int8_sha256"] != hashlib.sha256(item["pixels"][i].tobytes()).hexdigest():
                    raise AssertionError(f"INT8 hash mismatch for {schema}/{variant}/{row['road_target_id']}")
    checks["csv_scores_predictions_hashes"] = True

    graph = load_model(str(MODEL / "cifar_int8.h"), str(ROOT))
    parameters = int8_parameters(graph.graph)
    head = load_head(MODEL / "cifar_quadrants.npz")
    for schema in SCHEMAS:
        for variant in VARIANTS:
            sent, scores = classify(arrays[schema, variant]["rgb"], parameters, head)
            if not np.array_equal(sent, arrays[schema, variant]["pixels"]) or not np.array_equal(scores, arrays[schema, variant]["scores"]):
                raise AssertionError(f"Integer network mismatch for {schema}/{variant}")
    checks["integer_network_all_variants"] = True

    rebuild_mismatches = []
    by_frame = defaultdict(list)
    for row in index:
        by_frame[(row["source"], row["frame"], row["photo"])].append(row)
    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for rows in by_frame.values():
            photo = open_photo(rows[0], members, tar)
            for row in rows:
                i = int(row["npz_index"])
                for schema, box in (("legacy_pixel", pixel_box(row)),
                                    ("corrected", tuple(float(day1_targets[row["road_target_id"]][key]) for key in ("left", "top", "width", "height")))):
                    left, top, width, height = box
                    rebuilt = np.asarray(photo.resize((32, 32), RESAMPLE, box=(left, top, left + width, top + height)))
                    if not np.array_equal(rebuilt, arrays[schema, "exact_bbox"]["rgb"][i]):
                        rebuild_mismatches.append((schema, row["road_target_id"]))
    checks["exact_crop_rebuild"] = not rebuild_mismatches

    groups = read_csv(HERE / "group_counts.csv")
    group_sums = defaultdict(int)
    for row in groups:
        group_sums[row["schema"], row["variant"], row["dimension"]] += int(row["total"])
    checks["group_totals"] = all(group_sums[schema, variant, dimension] == 333
                                  for schema in SCHEMAS for variant in VARIANTS
                                  for dimension in ("source", "class", "daynight", "source_class"))
    resolution = read_csv(HERE / "resolution_metrics.csv")
    checks["resolution_rows"] = len(resolution) == 333 * 2 * 4
    checks["resolution_finite"] = all(np.isfinite(float(row[key])) for row in resolution for key in ("vehicle_short_side_12", "downsample_mae_32_to_12", "quantization_mae"))

    result = dict(status="pass" if all(checks.values()) else "fail", checks=checks,
                  failed_checks=[name for name, passed in checks.items() if not passed],
                  exact_crop_rebuild_mismatches=rebuild_mismatches[:20],
                  recomputed={schema: {variant: summary["schemas"][schema][variant]["correct"] for variant in VARIANTS} for schema in SCHEMAS})
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
