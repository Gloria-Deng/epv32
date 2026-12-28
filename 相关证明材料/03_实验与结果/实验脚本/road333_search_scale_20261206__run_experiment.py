#!/usr/bin/env python3
"""Compare fixed YOLOX-Nano road search scales on the two disjoint 333-target subsets."""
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
ATTRIBUTION = HERE.parent / "road333_attribution"
LOCATOR_DIR = HERE.parent / "image_vehicle_locator_20261205"
CLASSIFIER_DIR = HERE.parent / "image_cifar102_adaptation_20261205"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(LOCATOR_DIR)]
from aerial_crop import AERIAL_CONFIDENCE, AERIAL_EXTENT, centered_window, aerial_detail
from reference_locator import ReferenceLocator, detector_source_pixels
from vehicle_locator import decoded_rgb, square_view_pixels
from eval_cifar_flip import CLASSES, image_reference
from cifar_pixels import area_pixels, quantized_pixels

MODEL = LOCATOR_DIR / "yolox_nano.onnx"
CLASSIFIER = CLASSIFIER_DIR / "vehicle_selected"
MIO_TAR = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"
CANDIDATE_THRESHOLD = 0.10
IOU_THRESHOLD = 0.50
STAGES = {
    "stage1_whole182": ["baseline_076", "local_zoom1p5"],
    "stage2_partial_outside111": ["baseline_076", "central_square_100", "full_frame_3tiles"],
}
VARIANTS = {
    "baseline_076": {"stage": "stage1_whole182", "kind": "single", "extent": AERIAL_EXTENT},
    "local_zoom1p5": {"stage": "stage1_whole182", "kind": "single", "extent": AERIAL_EXTENT / 1.5},
    "central_square_100": {"stage": "stage2_partial_outside111", "kind": "single", "extent": 1.0},
    "full_frame_3tiles": {"stage": "stage2_partial_outside111", "kind": "tiles", "tiles": 3},
}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iou_xywh(a, b):
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    inter = max(0., min(ax1, bx1) - max(ax0, bx0)) * max(0., min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.


def normalized_pixels(box, size):
    cx, cy, width, height = (float(box[name]) for name in ("cx", "cy", "w", "h"))
    left, top, right, bottom = square_view_pixels(size, (cx - width / 2, cy - height / 2,
                                                         cx + width / 2, cy + height / 2))
    return left, top, right - left, bottom - top


def annotation_pixels(row):
    return tuple(float(row[f"annotation_{side}_px"]) for side in ("left", "top", "width", "height"))


def owner(box, annotations):
    pairs = [(iou_xywh(box, annotation_pixels(item)), item) for item in annotations]
    value, item = min(pairs, key=lambda pair: (-pair[0], -int(pair[1]["is_road333_target"]), pair[1]["annotation_id"]))
    return item["annotation_id"] if value >= IOU_THRESHOLD else ""


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def frame_key(row):
    return row["source"], row["frame"], row["photo"]


def load_subsets():
    targets = read_csv(ATTRIBUTION / "geometry_corrected/targets.csv")
    index = {row["road_target_id"]: row for row in read_csv(ATTRIBUTION / "road333_index.csv")}
    for row in targets:
        row["index"] = index[row["road_target_id"]]
    first = [row for row in targets if row["attribution"] == "no_suitable_candidate" and row["search_coverage"] == "whole"]
    second = [row for row in targets if row["attribution"] == "no_suitable_candidate" and row["search_coverage"] in {"partial", "outside"}]
    assert len(first) == 182 and len(second) == 111
    assert not ({row["road_target_id"] for row in first} & {row["road_target_id"] for row in second})
    assert len(first) + len(second) == 293
    return {"stage1_whole182": first, "stage2_partial_outside111": second}


def views_for_variant(variant, size):
    spec = VARIANTS[variant] if isinstance(variant, str) else variant
    if spec["kind"] == "single":
        return [centered_window(spec["extent"])]
    width, height = size
    side = min(width, height)
    if width == height:
        return [centered_window(1.)]
    # Three tiles span the long axis. On a panorama each tile must span
    # at least one third of that axis to leave no gaps.
    span = max(width, height) / side
    tile_length = max(1., span / 3)
    first = (1 - span) / 2
    step = (span - tile_length) / 2
    starts = (first, first + step, first + 2 * step)
    if width > height:
        return [(start, 0., start + tile_length, 1.) for start in starts]
    return [(0., start, 1., start + tile_length) for start in starts]


def view_pixels(size, view):
    if view is None:
        side = min(size)
        left, top = (size[0] - side) / 2, (size[1] - side) / 2
        return left, top, left + side, top + side
    return detector_source_pixels(size, view)


def priority_for(boxes, confidence):
    if not len(boxes):
        return np.empty(0)
    offset = np.square(boxes[:, :2] - .5).sum(axis=1)
    area = boxes[:, 2:].prod(axis=1)
    return confidence * (.05 + np.sqrt(area)) * np.exp(-18 * offset)


def run_variant(photo, config, locator=None):
    """Run one named search configuration without writing files.

    ``photo`` is a decoded PIL RGB image. The return value contains candidates in
    central-square coordinates, their original-pixel rectangles, the single formal
    choice, per-tile forward counts and the exact source-pixel detector boxes.
    """
    if isinstance(config, str):
        config = VARIANTS[config]
    locator = locator or ReferenceLocator(MODEL, optimized=True, threads=6)
    size = photo.size
    views = views_for_variant(config, size)
    raw_boxes, raw_conf, tile_indices = [], [], []
    original = locator.vehicle_boxes
    forward_calls = 0

    def counted(image, view=None, input_cache=None):
        nonlocal forward_calls
        forward_calls += 1
        return original(image, view, input_cache=input_cache)

    locator.vehicle_boxes = counted
    started = time.perf_counter()
    try:
        for tile_index, view in enumerate(views):
            boxes, confidence = locator.vehicle_boxes(photo, view)
            raw_boxes.extend(boxes)
            raw_conf.extend(confidence)
            tile_indices.extend([tile_index] * len(boxes))
    finally:
        locator.vehicle_boxes = original
    elapsed_ms = (time.perf_counter() - started) * 1000
    boxes = np.asarray(raw_boxes, dtype=np.float64).reshape(-1, 4)
    confidence = np.asarray(raw_conf, dtype=np.float64)
    priority = priority_for(boxes, confidence)
    chosen_index = int(priority.argmax()) if len(boxes) else -1
    chosen = (*map(float, boxes[chosen_index]), float(confidence[chosen_index])) if chosen_index >= 0 else (.5, .5, 1., 1., 0.)
    pixel_boxes = [normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size) for box in boxes]
    return {
        "config": config, "image_size": size, "views": views,
        "detector_pixel_boxes": [view_pixels(size, view) for view in views],
        "boxes": boxes, "confidence": confidence, "priority": priority, "candidate_pixels": pixel_boxes,
        "tile_indices": np.asarray(tile_indices, dtype=np.int32), "chosen_index": chosen_index, "chosen": chosen,
        "chosen_pixels": normalized_pixels(dict(zip(("cx", "cy", "w", "h"), chosen[:4])), size),
        "forward_calls": forward_calls, "locate_ms": elapsed_ms,
    }


def classify_frame(rgb, reference):
    pixels = quantized_pixels(area_pixels(rgb.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
    scores = reference(pixels[None])[0].astype(np.int16)
    return pixels, scores


def metadata():
    files = [MODEL, CLASSIFIER / "cifar_int8.h", CLASSIFIER / "cifar_quadrants.npz",
             LOCATOR_DIR / "aerial_crop.py", LOCATOR_DIR / "reference_locator.py", LOCATOR_DIR / "vehicle_locator.py",
             ATTRIBUTION / "geometry_corrected/targets.csv", ATTRIBUTION / "day3_frames.csv",
             ATTRIBUTION / "day3_all_annotations.csv", ATTRIBUTION / "road333_index.csv"]
    return {
        "source_root": str(ROOT), "yolox_model": str(MODEL), "yolox_sha256": sha256(MODEL),
        "classifier": str(CLASSIFIER), "classifier_sha256": sha256(CLASSIFIER / "cifar_int8.h"),
        "head_sha256": sha256(CLASSIFIER / "cifar_quadrants.npz"),
        "input_side": 416, "candidate_threshold": CANDIDATE_THRESHOLD, "crop_threshold": AERIAL_CONFIDENCE,
        "iou_threshold": IOU_THRESHOLD, "classifier_input": "12x12 INT8, single forward",
        "selection_formula": "confidence * (0.05 + sqrt(w*h)) * exp(-18*((cx-0.5)^2+(cy-0.5)^2))",
        "subsets": {"stage1_whole182": 182, "stage2_partial_outside111": 111},
        "variant_specs": VARIANTS, "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in files},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test frame limit per stage")
    parser.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    parser.add_argument("--photo", type=Path, help="Read one photo and print one variant as JSON; writes no files")
    parser.add_argument("--variant", choices=list(VARIANTS), help="Configuration for --photo")
    args = parser.parse_args()
    if args.photo:
        if not args.variant:
            parser.error("--photo requires --variant")
        locator = ReferenceLocator(MODEL, optimized=True, threads=6)
        with Image.open(args.photo) as opened:
            photo = decoded_rgb(opened).copy()
        result = run_variant(photo, args.variant, locator)
        printable = {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in result.items()}
        print(json.dumps(printable, ensure_ascii=False, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    subsets = load_subsets()
    frames = read_csv(ATTRIBUTION / "day3_frames.csv")
    frame_lookup = {frame_key(row): row for row in frames}
    annotations = grouped(read_csv(ATTRIBUTION / "day3_all_annotations.csv"), "frame_number")
    old_frames = {int(row["frame_number"]): row for row in frames}
    target_by_key = {stage: grouped(rows, "photo") for stage, rows in subsets.items()}
    all_targets = subsets["stage1_whole182"] + subsets["stage2_partial_outside111"]
    by_key = defaultdict(list)
    for row in all_targets:
        by_key[frame_key(row)].append(row)

    locator = ReferenceLocator(MODEL, optimized=True, threads=6)
    original_vehicle_boxes = locator.vehicle_boxes
    _, reference = image_reference(CLASSIFIER, True)
    candidate_rows, frame_rows, target_rows, baseline_validation, classification_validation = [], [], [], [], []
    view_pixels_all, view_scores_all, view_ids, view_rgb = [], [], [], []
    actual_yolox_calls = 0
    started = time.perf_counter()

    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for stage in args.stages:
            stage_keys = sorted({frame_key(row) for row in subsets[stage]})
            if args.limit:
                stage_keys = stage_keys[:args.limit]
            print(f"{stage}: targets={sum(len(target_by_key[stage][key[2]]) for key in stage_keys)} frames={len(stage_keys)}", flush=True)
            for key in stage_keys:
                source, frame_id, photo_name = key
                stage_targets = target_by_key[stage][photo_name]
                first = stage_targets[0]["index"]
                if source == "mio":
                    with tar.extractfile(members[photo_name]) as member:
                        opened = Image.open(BytesIO(member.read()))
                else:
                    opened = Image.open(first["image_path"])
                with opened:
                    photo = decoded_rgb(opened).copy()
                size = photo.size
                old_frame = old_frames[int(frame_lookup[key]["frame_number"])]
                truth = annotations[old_frame["frame_number"]]
                assert (int(old_frame["image_width"]), int(old_frame["image_height"])) == size
                for variant in STAGES[stage]:
                    spec = VARIANTS[variant]
                    result = run_variant(photo, variant, locator)
                    actual_yolox_calls += result["forward_calls"]
                    views = result["views"]
                    boxes, confidence, priority = result["boxes"], result["confidence"], result["priority"]
                    tile_indices = result["tile_indices"]
                    forward_calls = result["forward_calls"]
                    chosen_index, chosen = result["chosen_index"], result["chosen"]
                    found = bool(chosen[4] >= AERIAL_CONFIDENCE and min(chosen[2:4]) > 0)
                    chosen_pixels = result["chosen_pixels"]
                    selected_owner = owner(chosen_pixels, truth) if found else ""
                    locate_ms = result["locate_ms"]
                    if variant == "baseline_076":
                        old_chosen = tuple(float(old_frame[name]) for name in ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence"))
                        baseline_validation.append({
                            "stage": stage, "source": source, "frame": frame_id, "photo": photo_name,
                            "candidate_count_new": len(boxes), "candidate_count_old": int(old_frame["candidate_count"]),
                            "chosen_index_new": chosen_index, "chosen_index_old": int(old_frame["chosen_candidate_index"]),
                            "max_chosen_abs_difference": max(abs(a - b) for a, b in zip(chosen, old_chosen)),
                            "matches_historical": int(len(boxes) == int(old_frame["candidate_count"]) and
                                                      max(abs(a - b) for a, b in zip(chosen, old_chosen)) < 1e-7),
                        })
                    classify_started = time.perf_counter()
                    rgb = aerial_detail(photo, chosen, AERIAL_CONFIDENCE)
                    pixels, scores = classify_frame(rgb, reference)
                    classify_ms = (time.perf_counter() - classify_started) * 1000
                    prediction = int(scores.argmax())
                    view_id = f"{stage}|{source}|{photo_name}|{variant}"
                    view_pixels_all.append(pixels)
                    view_scores_all.append(scores)
                    view_ids.append(view_id)
                    view_rgb.append(rgb)
                    if variant == "baseline_076":
                        expected = stage_targets[0]
                        expected_scores = np.asarray([int(expected[f"auto_score_{name}"]) for name in CLASSES], dtype=np.int16)
                        classification_validation.append({
                            "stage": stage, "source": source, "frame": frame_id, "photo": photo_name,
                            "expected_auto_scores": ",".join(map(str, expected_scores)),
                            "actual_scores": ",".join(map(str, scores)),
                            "matches_historical": int(np.array_equal(scores, expected_scores)),
                        })
                    frame_record = {
                        "stage": stage, "variant": variant, "source": source, "frame": frame_id, "photo": photo_name,
                        "image_width": size[0], "image_height": size[1], "target_count": len(stage_targets),
                        "detector_tiles": len(views), "yolox_forward_calls": forward_calls, "classifier_forward_calls": 1,
                        "candidate_count": len(boxes), "candidate_count_ge_020": int(np.sum(confidence >= AERIAL_CONFIDENCE)),
                        "chosen_candidate_index": chosen_index, "chosen_tile_index": tile_indices[chosen_index] if chosen_index >= 0 else -1,
                        "chosen_cx": chosen[0], "chosen_cy": chosen[1], "chosen_w": chosen[2], "chosen_h": chosen[3],
                        "chosen_confidence": chosen[4], "formal_priority": float(priority[chosen_index]) if chosen_index >= 0 else 0.,
                        "locator_found": int(found), "returned_full_image": int(not found), "selected_owner": selected_owner,
                        "chosen_left_px": chosen_pixels[0], "chosen_top_px": chosen_pixels[1],
                        "chosen_width_px": chosen_pixels[2], "chosen_height_px": chosen_pixels[3],
                        "yolox_forward_ms": locate_ms, "classifier_and_crop_ms": classify_ms,
                        "locate_ms": locate_ms, "locate_and_classify_ms": locate_ms + classify_ms,
                        "prediction": prediction, "predicted_class_name": CLASSES[prediction],
                        "detector_view_definition": json.dumps(spec, ensure_ascii=False),
                        "detector_pixel_boxes": json.dumps([view_pixels(size, view) for view in views]),
                    }
                    frame_record.update({f"score_{name}": int(value) for name, value in zip(CLASSES, scores)})
                    frame_rows.append(frame_record)
                    for candidate_index, (box, score, tile_index) in enumerate(zip(boxes, confidence, tile_indices)):
                        pixel = normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size)
                        candidate_rows.append({
                            "stage": stage, "variant": variant, "source": source, "frame": frame_id, "photo": photo_name,
                            "candidate_index": candidate_index, "tile_index": tile_index, "cx": float(box[0]), "cy": float(box[1]),
                            "w": float(box[2]), "h": float(box[3]), "confidence": float(score), "priority": float(priority[candidate_index]),
                            "is_formal_choice": int(candidate_index == chosen_index), "left_px": pixel[0], "top_px": pixel[1],
                            "width_px": pixel[2], "height_px": pixel[3],
                        })
                    for target in stage_targets:
                        target_id = target["road_target_id"]
                        label = int(target["label"])
                        target_pixels = annotation_pixels(next(item for item in truth if item["annotation_id"] == target_id))
                        chosen_iou = iou_xywh(chosen_pixels, target_pixels)
                        target_candidates = [(iou_xywh(normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size), target_pixels), float(score))
                                             for box, score in zip(boxes, confidence)]
                        best_iou, best_confidence = max(target_candidates, default=(0., 0.))
                        selected = int(found and selected_owner == target_id and chosen_iou >= IOU_THRESHOLD)
                        target_rows.append({
                            "stage": stage, "variant": variant, "road_target_id": target_id, "source": source,
                            "source_group": "MIO" if source == "mio" else "TrafficNight",
                            "day_night": "unknown" if source == "mio" else "night",
                            "frame": frame_id, "photo": photo_name, "label": label,
                            "class_name": CLASSES[label], "vehicle_type": "truck" if label == 9 else "automobile",
                            "baseline_search_coverage": target["search_coverage"], "baseline_attribution": target["attribution"],
                            "annotation_left_px": target_pixels[0], "annotation_top_px": target_pixels[1],
                            "annotation_width_px": target_pixels[2], "annotation_height_px": target_pixels[3],
                            "selected": selected, "selected_owner": selected_owner, "chosen_iou": chosen_iou,
                            "best_candidate_iou": best_iou, "best_candidate_confidence": best_confidence,
                            "locator_found": int(found), "candidate_count": len(boxes), "yolox_forward_calls": forward_calls,
                            "prediction": prediction, "predicted_class_name": CLASSES[prediction],
                            "selected_and_correct": int(selected and prediction == label),
                            "classification_correct_without_selection": int(not selected and prediction == label),
                            **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
                        })
                print(f"  {photo_name}: variants={len(STAGES[stage])} candidates={len(boxes)} selected={selected_owner or '-'}", flush=True)

    locator.vehicle_boxes = original_vehicle_boxes
    frame_rows.sort(key=lambda row: (row["stage"], row["variant"], row["source"], row["frame"]))
    view_order = {view_id: index for index, view_id in enumerate(view_ids)}
    ordered_views = [f"{row['stage']}|{row['source']}|{row['photo']}|{row['variant']}" for row in frame_rows]
    view_indices = [view_order[view_id] for view_id in ordered_views]
    view_pixels_all = [view_pixels_all[index] for index in view_indices]
    view_scores_all = [view_scores_all[index] for index in view_indices]
    view_rgb = [view_rgb[index] for index in view_indices]
    view_ids = ordered_views
    target_rows.sort(key=lambda row: (row["stage"], row["variant"], row["road_target_id"]))
    candidate_rows.sort(key=lambda row: (row["stage"], row["variant"], row["source"], row["frame"], row["candidate_index"]))
    write_csv(args.out / "frames.csv", frame_rows)
    write_csv(args.out / "targets.csv", target_rows)
    write_csv(args.out / "candidates.csv", candidate_rows)
    write_csv(args.out / "baseline_validation.csv", baseline_validation)
    write_csv(args.out / "classification_validation.csv", classification_validation)
    np.savez_compressed(args.out / "views.npz", pixels=np.stack(view_pixels_all), expected_scores=np.stack(view_scores_all),
                        ids=np.asarray(view_ids), rgb=np.stack(view_rgb))
    elapsed = time.perf_counter() - started
    run = metadata()
    run.update({"completed_unix_time": time.time(), "elapsed_seconds": elapsed, "actual_yolox_forward_calls": actual_yolox_calls,
                "classifier_forward_calls": len(frame_rows), "frame_variant_rows": len(frame_rows),
                "target_variant_rows": len(target_rows), "smoke_test_limit_per_stage": args.limit,
                "baseline_historical_matches": sum(row["matches_historical"] for row in baseline_validation),
                "baseline_historical_checks": len(baseline_validation),
                "classification_historical_matches": sum(row["matches_historical"] for row in classification_validation),
                "classification_historical_checks": len(classification_validation)})
    (args.out / "run_metadata.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: run[key] for key in ("actual_yolox_forward_calls", "classifier_forward_calls", "frame_variant_rows",
                                                 "elapsed_seconds", "baseline_historical_matches", "baseline_historical_checks",
                                                 "classification_historical_matches", "classification_historical_checks")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
