#!/usr/bin/env python3
"""Read back the saved tight-crop artifacts and recompute their key claims."""
from __future__ import annotations

import csv
import hashlib
import json
import tarfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ROAD = ROOT / "03_实验与结果/results/bench/road333_attribution"
LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"
MODEL = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
MIO_TAR = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
VARIANTS = ("exact_bbox", "pixel_training_1p24", "aerial_region")
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS

import sys
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(LOCATOR)]
from autotile.parser import load_model
from tools.cifar_quadrants import int8_parameters, load_head
from run_tight_crop import classify, open_photo, pixel_box, read_csv


def main():
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    index = read_csv(ROAD / "road333_index.csv")
    predictions_csv = read_csv(OUT / "predictions.csv")
    if len(predictions_csv) != 333 * len(VARIANTS):
        raise AssertionError("predictions.csv does not contain 999 rows")
    csv_lookup = {(row["variant"], row["road_target_id"]): row for row in predictions_csv}
    arrays = {}
    for variant in VARIANTS:
        with np.load(OUT / f"{variant}_views.npz", allow_pickle=False) as stored:
            arrays[variant] = {name: stored[name].copy() for name in stored.files}
            if stored["pixels"].shape != (333, 12, 12, 3) or stored["pixels"].dtype != np.int8:
                raise AssertionError(f"bad INT8 array for {variant}")
            if stored["rgb"].shape != (333, 32, 32, 3) or stored["rgb"].dtype != np.uint8:
                raise AssertionError(f"bad RGB array for {variant}")
            if stored["scores"].shape != (333, 10) or stored["scores"].dtype != np.int16:
                raise AssertionError(f"bad score array for {variant}")
            if not np.array_equal(stored["predictions"], stored["scores"].argmax(axis=1)):
                raise AssertionError(f"prediction/argmax mismatch for {variant}")
            if not np.array_equal(stored["expected_scores"], stored["scores"]):
                raise AssertionError(f"expected_scores mismatch for {variant}")
            if not np.array_equal(stored["labels"], np.asarray([int(row["label"]) for row in index])):
                raise AssertionError(f"label mismatch for {variant}")
        correct = int(np.sum(arrays[variant]["predictions"] == arrays[variant]["labels"]))
        if correct != summary["variants"][variant]["correct"]:
            raise AssertionError(f"summary count mismatch for {variant}")
        for i, row in enumerate(index):
            record = csv_lookup[variant, row["road_target_id"]]
            if int(record["prediction"]) != int(arrays[variant]["predictions"][i]):
                raise AssertionError(f"CSV prediction mismatch for {variant}/{row['road_target_id']}")
            scores = [int(record[f"score_{name}"]) for name in CLASS_NAMES]
            if scores != arrays[variant]["scores"][i].tolist():
                raise AssertionError(f"CSV score mismatch for {variant}/{row['road_target_id']}")
            if record["int8_sha256"] != hashlib.sha256(arrays[variant]["pixels"][i].tobytes()).hexdigest():
                raise AssertionError(f"INT8 hash mismatch for {variant}/{row['road_target_id']}")
            if record["rgb_sha256"] != hashlib.sha256(arrays[variant]["rgb"][i].tobytes()).hexdigest():
                raise AssertionError(f"RGB hash mismatch for {variant}/{row['road_target_id']}")

    # Recreate every exact crop from the original photo and compare the saved RGB.
    by_frame = defaultdict(list)
    for row in index:
        by_frame[(row["source"], row["frame"], row["photo"])].append(row)
    exact_mismatches = []
    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for targets in by_frame.values():
            photo = open_photo(targets[0], members, tar)
            for row in targets:
                left, top, width, height = pixel_box(row)
                rebuilt = np.asarray(photo.resize((32, 32), RESAMPLE,
                                                  box=(left, top, left + width, top + height)))
                i = int(row["npz_index"])
                if not np.array_equal(rebuilt, arrays["exact_bbox"]["rgb"][i]):
                    exact_mismatches.append(row["road_target_id"])
    if exact_mismatches:
        raise AssertionError(f"exact crop rebuild mismatches: {exact_mismatches}")

    # Re-run the formal integer network on the saved exact INT8 input path.
    graph = load_model(str(MODEL / "cifar_int8.h"), str(ROOT))
    parameters = int8_parameters(graph.graph)
    head = load_head(MODEL / "cifar_quadrants.npz")
    sent, scores = classify(arrays["exact_bbox"]["rgb"], parameters, head)
    if not np.array_equal(sent, arrays["exact_bbox"]["pixels"]):
        raise AssertionError("saved exact INT8 differs from network a0")
    if not np.array_equal(scores, arrays["exact_bbox"]["scores"]):
        raise AssertionError("saved exact scores differ from integer network")

    # Group rows must add back to 333 and to each variant's correct count.
    groups = read_csv(OUT / "group_counts.csv")
    grouped = defaultdict(list)
    for row in groups:
        grouped[row["dimension"], row["variant"]].append(row)
    for (dimension, variant), rows in grouped.items():
        if sum(int(row["total"]) for row in rows) != 333:
            raise AssertionError(f"group total mismatch: {dimension}/{variant}")
        if sum(int(row["correct"]) for row in rows) != summary["variants"][variant]["correct"]:
            raise AssertionError(f"group correct mismatch: {dimension}/{variant}")

    review = read_csv(OUT / "review_selection.csv")
    for row in review:
        if not (OUT / row["panel"]).is_file():
            raise AssertionError(f"missing review panel {row['panel']}")
    result = {
        "status": "PASS",
        "targets": 333,
        "prediction_rows": len(predictions_csv),
        "variants": {variant: {
            "int8_shape": list(arrays[variant]["pixels"].shape),
            "rgb_shape": list(arrays[variant]["rgb"].shape),
            "scores_shape": list(arrays[variant]["scores"].shape),
            "correct": summary["variants"][variant]["correct"],
        } for variant in VARIANTS},
        "exact_crop_rebuild_mismatches": exact_mismatches,
        "exact_network_a0_matches_saved_int8": True,
        "exact_network_scores_match_saved_scores": True,
        "csv_score_prediction_hash_checks": True,
        "group_totals_and_correct_counts": True,
        "review_panels": len(review),
    }
    (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
