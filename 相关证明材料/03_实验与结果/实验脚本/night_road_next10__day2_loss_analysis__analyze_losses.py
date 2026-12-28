#!/usr/bin/env python3
"""Trace each independent road target through the current 0.76 YOLOX entry."""
from __future__ import annotations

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
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
INDEPENDENT = BENCH / "road_followup_independent_20261206"
DAY1 = BENCH / "night_road_next10/day1_data_split"
SEARCH_DIR = BENCH / "road333_search_scale_20261206"
LOCATOR_DIR = BENCH / "image_vehicle_locator_20261205"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(LOCATOR_DIR), str(SEARCH_DIR)]
from aerial_crop import AERIAL_CONFIDENCE, AERIAL_EXTENT, centered_window, aerial_detail
from eval_cifar_flip import CLASSES, image_reference
from reference_locator import ReferenceLocator, VEHICLES
from run_experiment import MODEL, CLASSIFIER, MIO_TAR, classify_frame, iou_xywh, normalized_pixels, read_csv, run_variant, sha256, write_csv
from vehicle_locator import decoded_rgb, square_view_pixels

IOU_THRESHOLD = 0.50
CANDIDATE_THRESHOLD = 0.10


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def visible_part(box, window):
    x, y, width, height = box
    left, top, right, bottom = window
    intersection = max(0., min(x + width, right) - max(x, left)) * max(0., min(y + height, bottom) - max(y, top))
    return intersection / (width * height)


def visible_box(box, window):
    x, y, width, height = box
    left, top, right, bottom = window
    clipped_left, clipped_top = max(x, left), max(y, top)
    clipped_right, clipped_bottom = min(x + width, right), min(y + height, bottom)
    if clipped_right <= clipped_left or clipped_bottom <= clipped_top:
        return 0., 0.
    return clipped_right - clipped_left, clipped_bottom - clipped_top


def owner(box, annotations):
    pairs = [(iou_xywh(box, (float(item["left"]), float(item["top"]), float(item["width"]), float(item["height"]))), item)
             for item in annotations]
    value, item = min(pairs, key=lambda pair: (-pair[0], pair[1]["annotation_id"]))
    return item["annotation_id"] if value >= IOU_THRESHOLD else ""


def decode_raw(output, locator, view):
    raw = np.asarray(output, dtype=np.float64)
    class_scores = raw[:, 5:]
    top1_kind = class_scores.argmax(axis=1)
    objectness = raw[:, 4]
    top1_confidence = objectness * class_scores[np.arange(len(raw)), top1_kind]
    vehicle_scores = objectness[:, None] * class_scores[:, VEHICLES]
    best_vehicle_score = vehicle_scores.max(axis=1)
    best_vehicle_column = vehicle_scores.argmax(axis=1)
    centers = (raw[:, :2] + locator.grid) * locator.strides
    width_height = np.exp(raw[:, 2:4]) * locator.strides
    left = np.clip(centers - width_height / 2, 0, 1)
    right = np.clip(centers + width_height / 2, 0, 1)
    shapes = np.maximum(right - left, 0)
    boxes = np.column_stack(((left + right) / 2, shapes))
    if view is not None:
        x0, y0, x1, y1 = view
        boxes *= (x1 - x0, y1 - y0, x1 - x0, y1 - y0)
        boxes[:, :2] += (x0, y0)
    return dict(raw=raw, class_scores=class_scores, top1_kind=top1_kind,
                objectness=objectness, top1_confidence=top1_confidence,
                vehicle_scores=vehicle_scores, best_vehicle_score=best_vehicle_score,
                best_vehicle_column=best_vehicle_column, boxes=boxes)


def brightness_bin(value):
    if value < 40:
        return "lt40"
    if value < 80:
        return "40_80"
    return "ge80"


def short_bin(value):
    if value < 4:
        return "lt4"
    if value < 8:
        return "4_8"
    if value < 16:
        return "8_16"
    return "ge16"


def crop_brightness(photo, box):
    left, top, width, height = box
    left, top = max(0, int(np.floor(left))), max(0, int(np.floor(top)))
    right = min(photo.width, int(np.ceil(left + width)))
    bottom = min(photo.height, int(np.ceil(top + height)))
    if right <= left or bottom <= top:
        return 0.
    pixels = np.asarray(photo.crop((left, top, right, bottom)), dtype=np.float32)
    luma = pixels @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    return float(luma.mean())


def first_loss(selected, correct, coverage, scaled_visible_short, near, raw_vehicle_score_near,
               top1_vehicle_score_near, top1_other_score_near, suitable_count,
               suitable_max_confidence, chosen_iou, selected_owner, expected_owner):
    if selected:
        return "selected_correct" if correct else "selected_classification_wrong"
    if coverage <= 0:
        return "outside_search_area"
    if not np.any(near):
        return "no_anchor_iou_050_short_lt4" if scaled_visible_short < 4 else "no_anchor_iou_050"
    if raw_vehicle_score_near >= CANDIDATE_THRESHOLD and top1_vehicle_score_near < CANDIDATE_THRESHOLD and top1_other_score_near >= CANDIDATE_THRESHOLD:
        return "vehicle_class_filtered_by_other_class"
    if top1_vehicle_score_near < CANDIDATE_THRESHOLD:
        return "vehicle_score_below_0.10"
    if suitable_count == 0:
        return "no_suitable_candidate_after_filter"
    if suitable_max_confidence < AERIAL_CONFIDENCE:
        return "candidate_below_crop_threshold"
    if chosen_iou >= IOU_THRESHOLD and selected_owner != expected_owner:
        return "selection_owner_mismatch"
    return "formal_priority_selected_other"


def analyze_box(box, pixel_boxes, candidate_pixels, confidence, priority, raw, chosen_pixels,
                selected_owner, expected_owner, selected, correct, window, photo):
    coverage = visible_part(box, window)
    visible_width, visible_height = visible_box(box, window)
    crop_side = min(window[2] - window[0], window[3] - window[1])
    scaled_full_short = min(box[2], box[3]) * 416 / crop_side
    scaled_visible_short = min(visible_width, visible_height) * 416 / crop_side
    ious = np.asarray([iou_xywh(pixel, box) for pixel in pixel_boxes])
    near = ious >= IOU_THRESHOLD
    if np.any(near):
        raw_vehicle_score_near = float(raw["best_vehicle_score"][near].max())
        best_vehicle_anchor = int(np.flatnonzero(near)[np.argmax(raw["best_vehicle_score"][near])])
        top1_vehicle_score_near = float(raw["top1_confidence"][near & np.isin(raw["top1_kind"], VEHICLES)].max()) if np.any(near & np.isin(raw["top1_kind"], VEHICLES)) else 0.
        top1_other_score_near = float(raw["top1_confidence"][near & ~np.isin(raw["top1_kind"], VEHICLES)].max()) if np.any(near & ~np.isin(raw["top1_kind"], VEHICLES)) else 0.
        top1_class_at_best_vehicle = int(raw["top1_kind"][best_vehicle_anchor])
        best_vehicle_class = int(VEHICLES[raw["best_vehicle_column"][best_vehicle_anchor]])
        best_anchor_iou = float(ious[best_vehicle_anchor])
    else:
        raw_vehicle_score_near = 0.
        best_vehicle_anchor = -1
        top1_vehicle_score_near = 0.
        top1_other_score_near = 0.
        top1_class_at_best_vehicle = -1
        best_vehicle_class = -1
        best_anchor_iou = 0.
    candidate_ious = np.asarray([iou_xywh(pixel, box) for pixel in candidate_pixels])
    suitable = candidate_ious >= IOU_THRESHOLD
    best_iou = float(candidate_ious.max()) if len(candidate_ious) else 0.
    best_confidence = float(confidence[candidate_ious == best_iou].max()) if len(candidate_ious) else 0.
    suitable_count = int(suitable.sum())
    suitable_max_confidence = float(confidence[suitable].max()) if suitable_count else 0.
    suitable_ge_020 = int(np.sum(suitable & (confidence >= AERIAL_CONFIDENCE)))
    if suitable_count:
        suitable_indices = np.flatnonzero(suitable)
        best_priority_index = int(suitable_indices[np.argmax(priority[suitable_indices])])
        best_priority = float(priority[best_priority_index])
        priority_rank = int(1 + np.sum(priority > best_priority))
    else:
        best_priority_index = -1
        best_priority = 0.
        priority_rank = 0
    chosen_iou = iou_xywh(chosen_pixels, box)
    stage = first_loss(selected, correct, coverage, scaled_visible_short, near,
                       raw_vehicle_score_near, top1_vehicle_score_near, top1_other_score_near,
                       suitable_count, suitable_max_confidence, chosen_iou, selected_owner, expected_owner)
    return dict(
        search_coverage=coverage,
        search_visibility="whole" if coverage >= 1 - 1e-9 else "partial" if coverage > 0 else "outside",
        scaled_full_short_px=scaled_full_short,
        scaled_visible_short_px=scaled_visible_short,
        target_brightness=crop_brightness(photo, box),
        best_anchor_iou=best_anchor_iou,
        best_vehicle_anchor_index=best_vehicle_anchor,
        best_vehicle_class=best_vehicle_class,
        top1_class_at_best_vehicle_anchor=top1_class_at_best_vehicle,
        raw_objectness_at_best_vehicle_anchor=float(raw["objectness"][best_vehicle_anchor]) if best_vehicle_anchor >= 0 else 0.,
        raw_vehicle_score_at_best_anchor=float(raw["best_vehicle_score"][best_vehicle_anchor]) if best_vehicle_anchor >= 0 else 0.,
        raw_vehicle_score_near=raw_vehicle_score_near,
        raw_vehicle_score_all=float(raw["best_vehicle_score"].max()),
        top1_vehicle_score_near=top1_vehicle_score_near,
        top1_other_score_near=top1_other_score_near,
        class_filter_blocks=int(raw_vehicle_score_near >= CANDIDATE_THRESHOLD and top1_vehicle_score_near < CANDIDATE_THRESHOLD and top1_other_score_near >= CANDIDATE_THRESHOLD),
        suitable_candidate_count=suitable_count,
        suitable_candidate_max_confidence=suitable_max_confidence,
        suitable_candidate_ge_020=suitable_ge_020,
        best_suitable_candidate_index=best_priority_index,
        best_suitable_priority=best_priority,
        best_suitable_priority_rank=priority_rank,
        best_candidate_iou=best_iou,
        best_candidate_confidence=best_confidence,
        chosen_iou=chosen_iou,
        first_loss_stage=stage)


def main():
    parser = __import__("argparse").ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frames = read_csv(INDEPENDENT / "frames.csv")
    targets = read_csv(INDEPENDENT / "targets.csv")
    legacy_annotations = grouped(read_csv(INDEPENDENT / "annotations.csv"), "frame_id")
    targets_by_frame = grouped(targets, "frame_id")
    day1_targets = {row["target_id"]: row for row in read_csv(DAY1 / "targets.csv")}
    day1_annotations = grouped(read_csv(DAY1 / "annotations.csv"), "frame_id")
    day1_frames = {(row["source"], row["photo"]): row for row in read_csv(DAY1 / "frames.csv")}
    corrected_annotation_for_target = {}
    for row in read_csv(DAY1 / "annotations.csv"):
        if row["registered_target_id"]:
            corrected_annotation_for_target[row["registered_target_id"]] = row["annotation_id"]
    for row in targets:
        corrected = day1_targets[row["target_id"]]
        if corrected["source"] == "traffic":
            corrected_annotation_for_target[row["target_id"]] = corrected["matched_json_annotation_ids"]

    if args.limit:
        frames = frames[:args.limit]
    frame_ids = {row["frame_id"] for row in frames}
    targets = [row for row in targets if row["frame_id"] in frame_ids]

    locator = ReferenceLocator(MODEL, optimized=True, threads=6)
    _, reference = image_reference(CLASSIFIER, True)
    frame_rows, target_rows, candidate_rows, raw_anchor_rows = [], [], [], []
    started = time.perf_counter()
    actual_yolox_calls = 0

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
            captured = []
            original_forward = locator.forward
            def capture_forward(blob):
                output = original_forward(blob)
                captured.append(np.asarray(output[0]).copy())
                return output
            locator.forward = capture_forward
            try:
                result = run_variant(photo, "baseline_076", locator)
            finally:
                locator.forward = original_forward
            actual_yolox_calls += result["forward_calls"]
            if len(captured) != 1:
                raise ValueError(f"Expected one raw YOLOX output for {frame['frame_id']}")
            raw = decode_raw(captured[0], locator, result["views"][0])
            pixel_boxes = [normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size) for box in raw["boxes"]]
            boxes, confidence, priority = result["boxes"], result["confidence"], result["priority"]
            chosen_index, chosen = result["chosen_index"], result["chosen"]
            chosen_pixels = result["chosen_pixels"]
            found = bool(chosen[4] >= AERIAL_CONFIDENCE and min(chosen[2:4]) > 0)
            legacy_truth = legacy_annotations[frame["frame_id"]]
            day1_frame = day1_frames[(frame["source"], frame["photo"])]
            full_truth = day1_annotations[day1_frame["frame_id"]]
            legacy_owner = owner(chosen_pixels, legacy_truth) if found else ""
            corrected_owner = owner(chosen_pixels, full_truth) if found else ""
            rgb = aerial_detail(photo, chosen, AERIAL_CONFIDENCE)
            pixels, scores = classify_frame(rgb, reference)
            prediction = int(scores.argmax())
            window = result["detector_pixel_boxes"][0]

            legacy_unmatched = sum(owner(pixel, legacy_truth) == "" for pixel in result["candidate_pixels"])
            full_unmatched = sum(owner(pixel, full_truth) == "" for pixel in result["candidate_pixels"])
            overlap_pairs = 0
            for left in range(len(result["candidate_pixels"])):
                for right in range(left + 1, len(result["candidate_pixels"])):
                    overlap_pairs += int(iou_xywh(result["candidate_pixels"][left], result["candidate_pixels"][right]) >= IOU_THRESHOLD)
            frame_rows.append(dict(
                frame_id=frame["frame_id"], source=frame["source"], group=frame["group"], date=frame["date"],
                frame=frame["frame"], photo=frame["photo"], image_width=size[0], image_height=size[1],
                target_count=len(targets_by_frame[frame["frame_id"]]), search_window_left=window[0], search_window_top=window[1],
                search_window_right=window[2], search_window_bottom=window[3], yolox_forward_calls=result["forward_calls"],
                raw_anchor_count=len(raw["boxes"]), candidate_count=len(boxes),
                candidate_count_ge_020=int(np.sum(confidence >= AERIAL_CONFIDENCE)),
                candidate_overlap_pairs_ge_050=overlap_pairs,
                unmatched_candidates_legacy_annotations=legacy_unmatched,
                unmatched_candidates_full_annotations=full_unmatched,
                chosen_candidate_index=chosen_index, chosen_cx=chosen[0], chosen_cy=chosen[1], chosen_w=chosen[2], chosen_h=chosen[3],
                chosen_confidence=chosen[4], locator_found=int(found), returned_full_image=int(not found),
                selected_owner=legacy_owner, corrected_selected_owner=corrected_owner,
                chosen_left_px=chosen_pixels[0], chosen_top_px=chosen_pixels[1], chosen_width_px=chosen_pixels[2], chosen_height_px=chosen_pixels[3],
                image_brightness=float((np.asarray(photo, dtype=np.float32) @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)).mean()),
                yolox_forward_ms=result["locate_ms"], prediction=prediction, predicted_class_name=CLASSES[prediction],
                **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)}))

            for candidate_index, (box, score, tile_index) in enumerate(zip(boxes, confidence, result["tile_indices"])):
                pixel = normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size)
                candidate_rows.append(dict(
                    frame_id=frame["frame_id"], source=frame["source"], photo=frame["photo"], candidate_index=candidate_index,
                    tile_index=int(tile_index), cx=float(box[0]), cy=float(box[1]), w=float(box[2]), h=float(box[3]),
                    confidence=float(score), priority=float(priority[candidate_index]), is_formal_choice=int(candidate_index == chosen_index),
                    left_px=pixel[0], top_px=pixel[1], width_px=pixel[2], height_px=pixel[3]))

            for target in targets_by_frame[frame["frame_id"]]:
                validation_box = tuple(float(target[key]) for key in ("left", "top", "width", "height"))
                corrected_row = day1_targets[target["target_id"]]
                legacy_pixel_box = tuple(float(corrected_row[key]) for key in ("historical_left", "historical_top", "historical_width", "historical_height")) if target["source"] == "traffic" else validation_box
                corrected_box = tuple(float(corrected_row[key]) for key in ("left", "top", "width", "height"))
                label = int(target["label"])
                validation_selected = int(found and legacy_owner == target["target_id"] and iou_xywh(chosen_pixels, validation_box) >= IOU_THRESHOLD)
                legacy_pixel_selected = int(found and legacy_owner == target["target_id"] and iou_xywh(chosen_pixels, legacy_pixel_box) >= IOU_THRESHOLD)
                corrected_expected_owner = corrected_annotation_for_target[target["target_id"]]
                corrected_selected = int(found and corrected_owner == corrected_expected_owner and iou_xywh(chosen_pixels, corrected_box) >= IOU_THRESHOLD)
                validation = analyze_box(validation_box, pixel_boxes, result["candidate_pixels"], confidence, priority, raw,
                                         chosen_pixels, legacy_owner, target["target_id"], validation_selected,
                                         prediction == label, window, photo)
                legacy_pixel = analyze_box(legacy_pixel_box, pixel_boxes, result["candidate_pixels"], confidence, priority, raw,
                                           chosen_pixels, legacy_owner, target["target_id"], legacy_pixel_selected,
                                           prediction == label, window, photo)
                corrected = analyze_box(corrected_box, pixel_boxes, result["candidate_pixels"], confidence, priority, raw,
                                        chosen_pixels, corrected_owner, corrected_expected_owner, corrected_selected,
                                        prediction == label, window, photo)
                row = dict(
                    target_id=target["target_id"], frame_id=frame["frame_id"], source=target["source"], group=target["group"],
                    date=target["date"], frame=target["frame"], photo=target["photo"], label=label, class_name=target["class_name"],
                    day_night="night" if target["source"] == "traffic" else "unknown",
                    validation_left=validation_box[0], validation_top=validation_box[1], validation_width=validation_box[2], validation_height=validation_box[3],
                    legacy_pixel_left=legacy_pixel_box[0], legacy_pixel_top=legacy_pixel_box[1], legacy_pixel_width=legacy_pixel_box[2], legacy_pixel_height=legacy_pixel_box[3],
                    corrected_left=corrected_box[0], corrected_top=corrected_box[1], corrected_width=corrected_box[2], corrected_height=corrected_box[3],
                    corrected_json_annotation_id=corrected_expected_owner if target["source"] == "traffic" else "",
                    candidate_count=len(boxes), locator_found=int(found), selected_owner=legacy_owner,
                    corrected_selected_owner=corrected_owner, prediction=prediction, predicted_class_name=CLASSES[prediction],
                    selected=validation_selected, selected_and_correct=int(validation_selected and prediction == label),
                    legacy_selected=validation_selected, legacy_selected_and_correct=int(validation_selected and prediction == label),
                    legacy_pixel_selected=legacy_pixel_selected, legacy_pixel_selected_and_correct=int(legacy_pixel_selected and prediction == label),
                    corrected_selected=corrected_selected, corrected_selected_and_correct=int(corrected_selected and prediction == label),
                    **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)})
                for key, value in validation.items():
                    row[f"legacy_{key}"] = value
                for key, value in legacy_pixel.items():
                    row[f"legacy_pixel_{key}"] = value
                for key, value in corrected.items():
                    row[f"corrected_{key}"] = value
                row["legacy_brightness_bin"] = brightness_bin(validation["target_brightness"]) if target["source"] == "traffic" else "unknown"
                row["legacy_pixel_brightness_bin"] = brightness_bin(legacy_pixel["target_brightness"]) if target["source"] == "traffic" else "unknown"
                row["corrected_brightness_bin"] = brightness_bin(corrected["target_brightness"]) if target["source"] == "traffic" else "unknown"
                row["legacy_short_side_bin"] = short_bin(validation["scaled_full_short_px"])
                row["legacy_pixel_short_side_bin"] = short_bin(legacy_pixel["scaled_full_short_px"])
                row["corrected_short_side_bin"] = short_bin(corrected["scaled_full_short_px"])
                target_rows.append(row)
                raw_anchor_rows.append(dict(
                    target_id=target["target_id"], frame_id=frame["frame_id"], source=target["source"],
                    best_vehicle_anchor_index=validation["best_vehicle_anchor_index"], best_anchor_iou=validation["best_anchor_iou"],
                    raw_vehicle_score_near=validation["raw_vehicle_score_near"], raw_vehicle_score_all=validation["raw_vehicle_score_all"],
                    top1_vehicle_score_near=validation["top1_vehicle_score_near"], top1_other_score_near=validation["top1_other_score_near"],
                    top1_class_at_best_vehicle_anchor=validation["top1_class_at_best_vehicle_anchor"],
                    best_vehicle_class=validation["best_vehicle_class"],
                    corrected_raw_vehicle_score_near=corrected["raw_vehicle_score_near"],
                    corrected_best_anchor_iou=corrected["best_anchor_iou"]))
            print(f"frame {frame_index}/{len(frames)} {frame['frame_id']} candidates={len(boxes)} raw={len(raw['boxes'])}", flush=True)

    frame_rows.sort(key=lambda row: (row["source"], row["frame_id"]))
    target_rows.sort(key=lambda row: row["target_id"])
    candidate_rows.sort(key=lambda row: (row["source"], row["frame_id"], row["candidate_index"]))
    write_csv(args.out / "frames.csv", frame_rows)
    write_csv(args.out / "targets.csv", target_rows)
    write_csv(args.out / "candidates.csv", candidate_rows)
    write_csv(args.out / "raw_anchor_summary.csv", raw_anchor_rows)

    def metrics(rows, prefix=""):
        return dict(targets=len(rows), selected=sum(int(row[f"{prefix}selected"]) for row in rows),
                    selected_and_correct=sum(int(row[f"{prefix}selected_and_correct"]) for row in rows),
                    with_suitable_candidate=sum(int(float(row[f"{prefix}best_candidate_iou"]) >= IOU_THRESHOLD) for row in rows))

    summary = dict(
        frames=len(frame_rows), targets=len(target_rows), actual_yolox_forward_calls=actual_yolox_calls,
        coordinate_schemas=dict(
            legacy="Values consumed by validate.py. TrafficNight values are central-square normalized but were used as pixels.",
            legacy_pixel="Day-1 historical_* values: normalized values multiplied directly by JPEG width/height.",
            corrected="Day-1 JSON-matched original-JPEG pixel boxes."),
        legacy=dict(overall=metrics(target_rows, "legacy_"), by_source={}, by_first_loss={}, by_brightness={}, by_short_side={}),
        legacy_pixel=dict(overall=metrics(target_rows, "legacy_pixel_"), by_source={}, by_first_loss={}, by_brightness={}, by_short_side={}),
        corrected=dict(overall=metrics(target_rows, "corrected_"), by_source={}, by_first_loss={}, by_brightness={}, by_short_side={}))
    for prefix, destination in (("legacy_", "legacy"), ("legacy_pixel_", "legacy_pixel"), ("corrected_", "corrected")):
        for field in ("source", f"{prefix}first_loss_stage", f"{prefix}brightness_bin", f"{prefix}short_side_bin"):
            key = {"source": "by_source", f"{prefix}first_loss_stage": "by_first_loss",
                   f"{prefix}brightness_bin": "by_brightness", f"{prefix}short_side_bin": "by_short_side"}[field]
            for value, rows in grouped(target_rows, field).items():
                summary[destination][key][value] = metrics(rows, prefix)
    night = [row for row in target_rows if row["source"] == "traffic"]
    night_scores = [row["corrected_raw_vehicle_score_near"] for row in night] or [0.]
    night_short_sides = [row["corrected_scaled_full_short_px"] for row in night] or [0.]
    summary["night"] = dict(
        targets=len(night),
        legacy=metrics(night, "legacy_"), legacy_pixel=metrics(night, "legacy_pixel_"), corrected=metrics(night, "corrected_"),
        first_loss=dict(Counter(row["legacy_first_loss_stage"] for row in night)),
        legacy_pixel_first_loss=dict(Counter(row["legacy_pixel_first_loss_stage"] for row in night)),
        corrected_first_loss=dict(Counter(row["corrected_first_loss_stage"] for row in night)),
        corrected_raw_vehicle_score_near_max=float(max(night_scores)),
        corrected_raw_vehicle_score_near_median=float(np.median(night_scores)),
        corrected_targets_raw_vehicle_score_ge_010=sum(row["corrected_raw_vehicle_score_near"] >= CANDIDATE_THRESHOLD for row in night),
        corrected_targets_class_filter_blocks=sum(int(row["corrected_class_filter_blocks"]) for row in night),
        corrected_scaled_full_short_px_min=float(min(night_short_sides)),
        corrected_scaled_full_short_px_median=float(np.median(night_short_sides)),
        corrected_scaled_full_short_px_max=float(max(night_short_sides)))
    summary["frame_errors"] = dict(
        legacy_unmatched_candidates=sum(row["unmatched_candidates_legacy_annotations"] for row in frame_rows),
        full_annotation_unmatched_candidates=sum(row["unmatched_candidates_full_annotations"] for row in frame_rows),
        frames_with_candidate_overlap=sum(row["candidate_overlap_pairs_ge_050"] > 0 for row in frame_rows),
        no_vehicle_frames=0,
        false_trigger_rate=None)
    summary["run"] = dict(completed_unix_time=time.time(), elapsed_seconds=time.perf_counter() - started,
                          yolox_sha256=sha256(MODEL), classifier_sha256=sha256(CLASSIFIER / "cifar_int8.h"),
                          head_sha256=sha256(CLASSIFIER / "cifar_quadrants.npz"),
                          analyze_script_sha256=sha256(Path(__file__)),
                          historical_targets_sha256=sha256(INDEPENDENT / "targets.csv"),
                          historical_frames_sha256=sha256(INDEPENDENT / "frames.csv"),
                          day1_targets_sha256=sha256(DAY1 / "targets.csv"),
                          note="Legacy fields reproduce validate.py exactly. Legacy_pixel fields use day-1 historical_*. Corrected fields use day-1 JSON-matched original-image boxes.")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
