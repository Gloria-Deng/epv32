#!/usr/bin/env python3
"""Validate fixed road-search variants on the photo/date-disjoint 182-target manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tarfile
import time
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SEARCH_DIR = HERE.parent / "road333_search_scale_20261206"
LOCATOR_DIR = HERE.parent / "image_vehicle_locator_20261205"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(LOCATOR_DIR), str(SEARCH_DIR)]
from aerial_crop import AERIAL_CONFIDENCE, AERIAL_EXTENT, centered_window, aerial_detail
from eval_cifar_flip import CLASSES, image_reference
from reference_locator import ReferenceLocator
from recompute_summary import check_tile_coverage
from run_experiment import MODEL, CLASSIFIER, MIO_TAR, classify_frame, iou_xywh, normalized_pixels, read_csv, run_variant, sha256, write_csv
from vehicle_locator import decoded_rgb, square_view_pixels


def visible_part(box, window):
    x, y, width, height = box
    left, top, right, bottom = window
    intersection = max(0., min(x + width, right) - max(x, left)) * max(0., min(y + height, bottom) - max(y, top))
    return intersection / (width * height)


def owner(box, annotations):
    pairs = [(iou_xywh(box, (float(item["left"]), float(item["top"]), float(item["width"]), float(item["height"]))), item)
             for item in annotations]
    value, item = min(pairs, key=lambda pair: (-pair[0], -int(pair[1]["is_target"]), pair[1]["annotation_id"]))
    return item["annotation_id"] if value >= 0.50 else ""


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def metrics(rows):
    return {
        "targets": len(rows),
        "selected": sum(int(row["selected"]) for row in rows),
        "selected_and_correct": sum(int(row["selected_and_correct"]) for row in rows),
        "selected_but_wrong": sum(int(row["selected"] and not row["selected_and_correct"]) for row in rows),
        "with_suitable_candidate": sum(int(float(row["best_candidate_iou"]) >= 0.50) for row in rows),
        "classification_correct_regardless_of_selection": sum(int(row["prediction"] == int(row["label"])) for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "validation")
    parser.add_argument("--variants", nargs="+", default=["baseline_076", "local_zoom1p5", "central_square_100", "full_frame_3tiles"])
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test frame limit")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_csv(HERE / "frames.csv")
    targets = read_csv(HERE / "targets.csv")
    annotations = grouped(read_csv(HERE / "annotations.csv"), "frame_id")
    targets_by_frame = grouped(targets, "frame_id")
    if args.limit:
        frames = frames[:args.limit]
    frame_ids = {row["frame_id"] for row in frames}
    targets = [row for row in targets if row["frame_id"] in frame_ids]

    locator = ReferenceLocator(MODEL, optimized=True, threads=6)
    _, reference = image_reference(CLASSIFIER, True)
    frame_rows, target_rows, candidate_rows, baseline_checks = [], [], [], []
    view_pixels, view_scores, view_ids, view_rgb = [], [], [], []
    actual_yolox_calls = 0
    started = time.perf_counter()

    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for frame_index, frame in enumerate(frames, 1):
            if frame["source"] == "mio":
                with tar.extractfile(members[frame["photo"]]) as member:
                    opened = Image.open(BytesIO(member.read()))
            else:
                opened = Image.open(frame["image_path"])
            with opened:
                photo = decoded_rgb(opened).copy()
            size = photo.size
            if size != (int(frame["image_width"]), int(frame["image_height"])):
                raise ValueError(f"Image size changed for {frame['frame_id']}")
            truth = annotations[frame["frame_id"]]
            window = square_view_pixels(size, centered_window(AERIAL_EXTENT))
            frame_targets = targets_by_frame[frame["frame_id"]]
            for target in frame_targets:
                box = tuple(float(target[key]) for key in ("left", "top", "width", "height"))
                target["baseline_search_coverage"] = visible_part(box, window)

            for variant in args.variants:
                result = run_variant(photo, variant, locator)
                actual_yolox_calls += result["forward_calls"]
                boxes, confidence, priority = result["boxes"], result["confidence"], result["priority"]
                chosen_index, chosen = result["chosen_index"], result["chosen"]
                chosen_pixels = result["chosen_pixels"]
                found = bool(chosen[4] >= AERIAL_CONFIDENCE and min(chosen[2:4]) > 0)
                selected_owner = owner(chosen_pixels, truth) if found else ""
                classify_started = time.perf_counter()
                rgb = aerial_detail(photo, chosen, AERIAL_CONFIDENCE)
                pixels, scores = classify_frame(rgb, reference)
                classify_ms = (time.perf_counter() - classify_started) * 1000
                prediction = int(scores.argmax())
                view_id = f"{variant}|{frame['frame_id']}"
                view_pixels.append(pixels)
                view_scores.append(scores)
                view_ids.append(view_id)
                view_rgb.append(rgb)
                frame_row = {
                    "variant": variant, "frame_id": frame["frame_id"], "source": frame["source"],
                    "split": frame["split"] if "split" in frame else "dev", "group": frame["group"],
                    "date": frame["date"], "frame": frame["frame"], "photo": frame["photo"],
                    "image_width": size[0], "image_height": size[1], "target_count": len(frame_targets),
                    "yolox_forward_calls": result["forward_calls"], "candidate_count": len(boxes),
                    "candidate_count_ge_020": int(np.sum(confidence >= AERIAL_CONFIDENCE)),
                    "chosen_candidate_index": chosen_index, "chosen_tile_index": int(result["tile_indices"][chosen_index]) if chosen_index >= 0 else -1,
                    "chosen_cx": chosen[0], "chosen_cy": chosen[1], "chosen_w": chosen[2], "chosen_h": chosen[3],
                    "chosen_confidence": chosen[4], "locator_found": int(found), "returned_full_image": int(not found),
                    "selected_owner": selected_owner, "chosen_left_px": chosen_pixels[0], "chosen_top_px": chosen_pixels[1],
                    "chosen_width_px": chosen_pixels[2], "chosen_height_px": chosen_pixels[3],
                    "yolox_forward_ms": result["locate_ms"], "classifier_and_crop_ms": classify_ms,
                    "locate_and_classify_ms": result["locate_ms"] + classify_ms,
                    "prediction": prediction, "predicted_class_name": CLASSES[prediction],
                    "detector_view_definition": json.dumps(result["config"], ensure_ascii=False),
                    "detector_pixel_boxes": json.dumps(result["detector_pixel_boxes"]),
                    **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
                }
                frame_rows.append(frame_row)
                for candidate_index, (box, score, tile_index) in enumerate(zip(boxes, confidence, result["tile_indices"])):
                    pixel = normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size)
                    candidate_rows.append({
                        "variant": variant, "frame_id": frame["frame_id"], "source": frame["source"],
                        "frame": frame["frame"], "photo": frame["photo"], "candidate_index": candidate_index,
                        "tile_index": int(tile_index), "cx": float(box[0]), "cy": float(box[1]), "w": float(box[2]),
                        "h": float(box[3]), "confidence": float(score), "priority": float(priority[candidate_index]),
                        "is_formal_choice": int(candidate_index == chosen_index), "left_px": pixel[0],
                        "top_px": pixel[1], "width_px": pixel[2], "height_px": pixel[3],
                    })
                for target in frame_targets:
                    target_box = tuple(float(target[key]) for key in ("left", "top", "width", "height"))
                    chosen_iou = iou_xywh(chosen_pixels, target_box)
                    candidate_ious = [iou_xywh(normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size), target_box)
                                      for box in boxes]
                    best_iou = max(candidate_ious, default=0.)
                    best_confidence = max((float(score) for value, score in zip(candidate_ious, confidence) if value == best_iou), default=0.)
                    selected = int(found and selected_owner == target["target_id"] and chosen_iou >= 0.50)
                    label = int(target["label"])
                    target_rows.append({
                        "variant": variant, "target_id": target["target_id"], "frame_id": frame["frame_id"],
                        "source": target["source"], "group": target["group"], "date": target["date"],
                        "frame": target["frame"], "photo": target["photo"], "label": label,
                        "class_name": target["class_name"], "vehicle_type": "truck" if label == 9 else "automobile",
                        "day_night": "night" if target["source"] == "traffic" else "day",
                        "baseline_search_coverage": target["baseline_search_coverage"],
                        "baseline_search_visibility": "whole" if target["baseline_search_coverage"] >= 1 - 1e-9 else "partial" if target["baseline_search_coverage"] > 0 else "outside",
                        "annotation_left_px": target_box[0], "annotation_top_px": target_box[1],
                        "annotation_width_px": target_box[2], "annotation_height_px": target_box[3],
                        "selected": selected, "selected_owner": selected_owner, "chosen_iou": chosen_iou,
                        "best_candidate_iou": best_iou, "best_candidate_confidence": best_confidence,
                        "locator_found": int(found), "candidate_count": len(boxes),
                        "yolox_forward_calls": result["forward_calls"], "prediction": prediction,
                        "predicted_class_name": CLASSES[prediction], "selected_and_correct": int(selected and prediction == label),
                        **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
                    })
            print(f"frame {frame_index}/{len(frames)} {frame['frame_id']} {frame['photo']} variants={len(args.variants)}", flush=True)

    frame_rows.sort(key=lambda row: (row["variant"], row["source"], row["frame_id"]))
    target_rows.sort(key=lambda row: (row["variant"], row["target_id"]))
    candidate_rows.sort(key=lambda row: (row["variant"], row["frame_id"], row["candidate_index"]))
    write_csv(args.out / "frames.csv", frame_rows)
    write_csv(args.out / "targets.csv", target_rows)
    write_csv(args.out / "candidates.csv", candidate_rows)
    np.savez_compressed(args.out / "views.npz", pixels=np.stack(view_pixels), expected_scores=np.stack(view_scores),
                        ids=np.asarray(view_ids), rgb=np.stack(view_rgb))

    by_variant = grouped(target_rows, "variant")
    summary = {"frames": len(frames), "targets": len(targets), "variants": {}, "paired_vs_baseline": {}}
    for variant, rows in by_variant.items():
        variant_frames = [row for row in frame_rows if row["variant"] == variant]
        item = {"overall": metrics(rows), "by_source": {}, "by_visibility": {}, "by_date": {}, "by_vehicle_type": {},
                "frame_latency_ms": {
                    "yolox_median": percentile([row["yolox_forward_ms"] for row in variant_frames], 50),
                    "yolox_p95": percentile([row["yolox_forward_ms"] for row in variant_frames], 95),
                    "locate_and_classify_median": percentile([row["locate_and_classify_ms"] for row in variant_frames], 50),
                    "locate_and_classify_p95": percentile([row["locate_and_classify_ms"] for row in variant_frames], 95),
                    "yolox_forward_calls": sum(row["yolox_forward_calls"] for row in variant_frames),
                }}
        for field, destination in (("source", "by_source"), ("baseline_search_visibility", "by_visibility"),
                                   ("date", "by_date"), ("vehicle_type", "by_vehicle_type")):
            for value, group in grouped(rows, field).items():
                item[destination][value] = metrics(group)
        baseline_missed_whole = [row for row in rows if row["baseline_search_visibility"] == "whole"]
        item["baseline_whole_visible"] = metrics(baseline_missed_whole)
        summary["variants"][variant] = item

    baseline = {row["target_id"]: row for row in by_variant.get("baseline_076", [])}
    for variant, rows in by_variant.items():
        if variant == "baseline_076":
            continue
        pairs = [(baseline[row["target_id"]], row) for row in rows if row["target_id"] in baseline]
        summary["paired_vs_baseline"][variant] = {
            "newly_selected": sum(int(new["selected"] and not old["selected"]) for old, new in pairs),
            "lost_selected": sum(int(old["selected"] and not new["selected"]) for old, new in pairs),
            "newly_selected_and_correct": sum(int(new["selected_and_correct"] and not old["selected_and_correct"]) for old, new in pairs),
            "lost_selected_and_correct": sum(int(old["selected_and_correct"] and not new["selected_and_correct"]) for old, new in pairs),
            "whole_visible_newly_selected": sum(int(new["selected"] and not old["selected"] and new["baseline_search_visibility"] == "whole") for old, new in pairs),
            "partial_outside_newly_selected": sum(int(new["selected"] and not old["selected"] and new["baseline_search_visibility"] != "whole") for old, new in pairs),
        }

    historical = read_csv(ROOT / "03_实验与结果/results/bench/image_vehicle_eval_groups_20261205/aerial_locator.csv")
    historical_dev = [row for row in historical if row["source"] == "traffic" and row["split"] == "dev"]
    historical_by_photo = grouped(historical_dev, "photo")
    for row in frame_rows:
        if row["variant"] != "baseline_076" or row["source"] != "traffic":
            continue
        old = historical_by_photo[row["photo"]][0]
        keys = ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence")
        difference = max(abs(float(row[key]) - float(old[key])) for key in keys)
        baseline_checks.append({"frame_id": row["frame_id"], "photo": row["photo"],
                                "candidate_count_new": row["candidate_count"], "candidate_count_old": int(old["detections"]),
                                "max_chosen_abs_difference": difference,
                                "matches_historical": int(row["candidate_count"] == int(old["detections"]) and difference < 1e-7)})
    if baseline_checks:
        write_csv(args.out / "baseline_historical_checks.csv", baseline_checks)
    else:
        (args.out / "baseline_historical_checks.csv").write_text(
            "frame_id,photo,candidate_count_new,candidate_count_old,max_chosen_abs_difference,matches_historical\n",
            encoding="utf-8")
    summary["baseline_historical"] = {"checks": len(baseline_checks),
                                       "matches": sum(row["matches_historical"] for row in baseline_checks)}
    summary["full_frame_tile_coverage"] = check_tile_coverage(frame_rows)
    if summary["full_frame_tile_coverage"]["failures"]:
        raise ValueError("Detector tiles did not cover the full source photo")
    summary["run"] = {
        "completed_unix_time": time.time(), "elapsed_seconds": time.perf_counter() - started,
        "actual_yolox_forward_calls": actual_yolox_calls, "classifier_forward_calls": len(frame_rows),
        "frame_variant_rows": len(frame_rows), "target_variant_rows": len(target_rows),
        "smoke_test_limit": args.limit, "variants": args.variants,
        "yolox_sha256": sha256(MODEL), "classifier_sha256": sha256(CLASSIFIER / "cifar_int8.h"),
        "head_sha256": sha256(CLASSIFIER / "cifar_quadrants.npz"),
        "search_script_sha256": sha256(SEARCH_DIR / "run_experiment.py"),
        "validation_script_sha256": sha256(Path(__file__)),
        "manifest_sha256": sha256(HERE / "manifest.json"),
        "independence_limit": json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))["independence_limit"],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"variants": {name: values["overall"] for name, values in summary["variants"].items()},
                      "paired_vs_baseline": summary["paired_vs_baseline"],
                      "baseline_historical": summary["baseline_historical"],
                      "run": summary["run"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
