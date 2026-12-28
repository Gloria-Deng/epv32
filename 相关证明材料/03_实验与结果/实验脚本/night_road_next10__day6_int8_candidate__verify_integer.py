#!/usr/bin/env python3
"""Verify integer candidate counts, retained regressions, and board input alignment."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import int8_scores
from train_truck_diverse_retained import as_pixels


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read_csv(HERE / "integer_summary.csv")
    saved = np.load(HERE / "integer_results.npz", allow_pickle=False)
    checks = {}
    expected_base = {"cifar10": 5975, "cifar101": 948, "cifar102": 985, "stl10": 3846,
                     "coco": 104, "open_images_test": 218, "open_images_validation": 197, "cinic10_imagenet": 590}
    checks["base_retained_counts"] = all(
        next(int(row["correct"]) for row in rows if row["dataset"] == name and row["model"] == "base") == value
        for name, value in expected_base.items())
    checks["base_night_10"] = next(int(row["correct"]) for row in rows if row["dataset"] == "night_all" and row["model"] == "base") == 10
    checks["base_mio_24"] = next(int(row["correct"]) for row in rows if row["dataset"] == "mio_holdout" and row["model"] == "base") == 24
    checks["ordinary_night_73"] = next(int(row["correct"]) for row in rows if row["dataset"] == "night_all" and row["model"] == "ordinary") == 73
    checks["ordinary_mio_58"] = next(int(row["correct"]) for row in rows if row["dataset"] == "mio_holdout" and row["model"] == "ordinary") == 58
    checks["teacher_night_20"] = next(int(row["correct"]) for row in rows if row["dataset"] == "night_all" and row["model"] == "teacher") == 20
    checks["teacher_mio_47"] = next(int(row["correct"]) for row in rows if row["dataset"] == "mio_holdout" and row["model"] == "teacher") == 47
    mismatches = []
    for row in rows:
        predictions = saved[f"{row['dataset']}_{row['model']}_predictions"]
        labels = saved[f"{row['dataset']}_labels"]
        if int(np.sum(predictions == labels)) != int(row["correct"]):
            mismatches.append((row["dataset"], row["model"]))
    checks["summary_recomputes"] = not mismatches
    checks["ordinary_retained_regressions"] = all(
        next(int(row["correct"]) for row in rows if row["dataset"] == name and row["model"] == "ordinary") < value
        for name, value in expected_base.items())
    checks["teacher_retained_regressions"] = any(
        next(int(row["correct"]) for row in rows if row["dataset"] == name and row["model"] == "teacher") < value
        for name, value in expected_base.items())
    for model in ("ordinary", "teacher"):
        bundle = read_bundle(HERE / model)
        with np.load(HERE / f"board_inputs_{model}.npz", allow_pickle=False) as stored:
            pixels = (stored["pixels"].astype(np.float32) / 127).transpose(0, 3, 1, 2)
            scores = int8_scores(torch.from_numpy(pixels), *bundle).astype(np.int16)
            checks[f"{model}_board_expected_scores"] = np.array_equal(scores, stored["expected_scores"])
    training = json.loads((HERE / "training_summary.json").read_text(encoding="utf-8"))
    checks["matched_budget"] = training["ordinary"]["epochs"] == training["teacher"]["epochs"] == 3 and training["ordinary"]["steps_per_epoch"] == training["teacher"]["steps_per_epoch"] == 40
    checks["candidate_files"] = all((HERE / model / name).is_file() for model in ("ordinary", "teacher") for name in ("cifar_int8.h", "cifar_quadrants.npz", "model.pt"))
    result = dict(status="pass" if all(checks.values()) else "fail", checks=checks,
                  failed_checks=[name for name, passed in checks.items() if not passed],
                  summary_mismatches=mismatches,
                  decision="Neither candidate is adopted because each has at least one retained-source regression.")
    (HERE / "integer_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
