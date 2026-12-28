#!/usr/bin/env python3
"""Verify data provenance, matched training conditions, and all regression outputs."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = Path("E:/codexproject/epv32_day11_vehicle_definitions")
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "03_实验与结果/results/bench/road333_tight_crop_20261206")]
from run_tight_crop import direct_training_view
from train_truck_diverse_retained import as_pixels, DRAWS


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    checks = {}
    data = json.loads((HERE / "data_summary.json").read_text(encoding="utf-8"))
    checks["data_checks_all_true"] = all(data["checks"].values())
    duplicates = read_csv(HERE / "duplicate_exclusions_applied.csv")
    checks["duplicate_exclusion_count_13"] = len(duplicates) == 13
    checks["all_duplicate_exclusions_are_mio_train"] = all(row["source"] == "mio" and row["original_split"] == "train" for row in duplicates)
    training = json.loads((HERE / "training_summary.json").read_text(encoding="utf-8"))
    broad, explicit = training["arms"]["broad"], training["arms"]["explicit"]
    checks["same_initial_model"] = training["initial_model_sha256"] == "7be8618c1ada355ce7ba7c9ceea9c8c25df99cb3a94cdd773864523ef44edd7c"
    checks["same_seed_epochs_steps"] = training["seed"] == broad["epoch_losses"][0]["seed"] == explicit["epoch_losses"][0]["seed"] and training["epochs"] == broad["epochs"] == explicit["epochs"] == 3 and broad["total_steps"] == explicit["total_steps"] == 120
    checks["same_source_draws"] = broad["drawn_samples_per_step"] == explicit["drawn_samples_per_step"]
    checks["same_source_loss_weights"] = broad["source_loss_weights"] == explicit["source_loss_weights"]
    checks["same_trainable_parameters"] = broad["trainable_parameters"] == explicit["trainable_parameters"] == 3642
    checks["automobile_rows_unchanged"] = broad["automobile_head_row_unchanged"] and explicit["automobile_head_row_unchanged"]
    checks["broad_training_samples_4632"] = sum(item["samples"] for item in broad["road_training_inputs"].values()) == 4632
    checks["explicit_training_samples_3619"] = sum(item["samples"] for item in explicit["road_training_inputs"].values()) == 3619
    draw_checks = {}
    for arm in ("broad", "explicit"):
        draws = [json.loads(line) for line in (HERE / f"training_draws_{arm}.jsonl").read_text(encoding="utf-8").splitlines()]
        valid = len(draws) == 120 and all(all(step["sources"][source]["count"] == DRAWS[source] for source in DRAWS) and
                                        all(step["sources"][source]["car"] == 16 and step["sources"][source]["truck"] == 16 for source in ("mio", "traffic"))
                                        for step in draws)
        draw_checks[arm] = valid
    checks["actual_training_draws_match_configured_ratios"] = all(draw_checks.values())
    provenance = []
    for source in ("mio", "traffic"):
        for split in ("train", "dev"):
            path = WORK / f"explicit_{source}_{split}.npz"
            with np.load(path, allow_pickle=False) as stored:
                image = stored["images"][0]
                metadata = {key: str(stored[key][0]) for key in ("ids", "source_classes", "frame_ids", "photos", "image_paths")}
            with Image.open(metadata["image_paths"]) as opened:
                photo = opened.convert("RGB")
            row = next(row for row in read_csv(HERE / "sample_manifest.csv") if row["annotation_id"] == metadata["ids"])
            expected, _ = direct_training_view(photo, tuple(float(row[key]) for key in ("clipped_left", "clipped_top", "clipped_width", "clipped_height")))
            pixels = as_pixels(image[None])
            provenance.append(dict(source=source, split=split, sample_id=metadata["ids"], source_class=metadata["source_classes"],
                                   rgb_equal=bool(np.array_equal(image, expected)), classification_shape=list(pixels.shape),
                                   classification_dtype=str(pixels.dtype), original_photo=metadata["photos"]))
    checks["two_sources_real_photo_to_classification_input"] = all(item["rgb_equal"] and item["classification_shape"] == [1, 3, 12, 12] for item in provenance)
    evaluation = read_csv(HERE / "evaluation_summary.csv")
    lookup = {(row["dataset"], row["model"]): row for row in evaluation}
    checks["base_road333_34"] = int(lookup[("road333_holdout", "base")]["correct"]) == 34
    mio = [row for row in read_csv(HERE / "per_sample_results.csv") if row["dataset"] == "road333_holdout" and row["model"] == "base" and row["source"] == "mio"]
    checks["base_mio_holdout_24"] = sum(int(row["correct"]) for row in mio) == 24
    night = [row for row in read_csv(HERE / "per_sample_results.csv") if row["dataset"] == "road333_holdout" and row["model"] == "base" and row["source"] == "traffic"]
    checks["base_night_10"] = sum(int(row["correct"]) for row in night) == 10
    sources = ("cifar10", "cifar101", "cifar102", "stl10", "coco", "open_images_test", "open_images_validation", "cinic10_imagenet")
    checks["eight_retained_sources_evaluated"] = all((source, model) in lookup for source in sources for model in ("base", "broad", "explicit"))
    checks["explicit_not_worse_than_broad_on_each_retained_total"] = all(int(lookup[(source, "explicit")]["correct"]) >= int(lookup[(source, "broad")]["correct"]) for source in sources)
    checks["explicit_still_regresses_each_retained_source_vs_base"] = all(int(lookup[(source, "explicit")]["correct"]) < int(lookup[(source, "base")]["correct"]) for source in sources)
    checks["train_and_dev_cross_tables_present"] = all((HERE / f"{split}_class_cross_table.csv").is_file() for split in ("train", "dev"))
    checks["both_new_models_present"] = all((HERE / "models" / arm / "model.pt").is_file() for arm in ("broad", "explicit"))
    result = dict(checks=checks, all_passed=all(checks.values()), real_photo_provenance=provenance)
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
