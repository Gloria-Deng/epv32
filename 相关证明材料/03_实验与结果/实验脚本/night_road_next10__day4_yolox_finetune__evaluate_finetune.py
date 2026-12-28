#!/usr/bin/env python3
"""Evaluate the fine-tuned ONNX on the 152-frame independent road set."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tarfile
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY1 = BENCH / "night_road_next10/day1_data_split"
DAY2 = BENCH / "night_road_next10/day2_loss_analysis"
DAY3 = BENCH / "night_road_next10/day3_brightness"
INDEPENDENT = BENCH / "road_followup_independent_20261206"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(BENCH / "image_vehicle_locator_20261205"),
                str(BENCH / "road333_search_scale_20261206"), str(DAY2)]
from aerial_crop import AERIAL_CONFIDENCE, aerial_detail
from analyze_losses import analyze_box, brightness_bin, decode_raw, grouped, owner, short_bin
from eval_cifar_flip import CLASSES, image_reference
from reference_locator import ReferenceLocator
from run_experiment import CLASSIFIER, MIO_TAR, classify_frame, iou_xywh, normalized_pixels, read_csv, run_variant, sha256, write_csv
from vehicle_locator import decoded_rgb


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def metrics(rows):
    return dict(targets=len(rows), with_suitable_candidate=sum(int(row["with_suitable_candidate"]) for row in rows),
                selected=sum(int(row["selected"]) for row in rows),
                selected_and_correct=sum(int(row["selected_and_correct"]) for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=HERE / "yolox_nano_night_finetune.onnx")
    parser.add_argument("--out", type=Path, default=HERE / "evaluation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_csv(INDEPENDENT / "frames.csv")
    targets = read_csv(INDEPENDENT / "targets.csv")
    targets_by_frame = grouped(targets, "frame_id")
    day1_targets = {row["target_id"]: row for row in read_csv(DAY1 / "targets.csv")}
    day1_annotations = grouped(read_csv(DAY1 / "annotations.csv"), "frame_id")
    day1_frames = {(row["source"], row["photo"]): row for row in read_csv(DAY1 / "frames.csv")}
    expected_owner = {}
    for row in read_csv(DAY1 / "annotations.csv"):
        if row["registered_target_id"]:
            expected_owner[row["registered_target_id"]] = row["annotation_id"]
    for row in targets:
        corrected = day1_targets[row["target_id"]]
        if corrected["source"] == "traffic":
            expected_owner[row["target_id"]] = corrected["matched_json_annotation_ids"]
    baseline_targets = {row["target_id"]: row for row in read_csv(DAY3 / "targets.csv") if row["variant"] == "baseline_076"}

    locator = ReferenceLocator(args.model, optimized=True, threads=6)
    _, reference = image_reference(CLASSIFIER, True)
    frame_rows, target_rows, candidate_rows = [], [], []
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
            day1_frame = day1_frames[(frame["source"], frame["photo"])]
            full_truth = day1_annotations[day1_frame["frame_id"]]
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
            raw = decode_raw(captured[0], locator, result["views"][0])
            pixel_boxes = [normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size) for box in raw["boxes"]]
            boxes, confidence, priority = result["boxes"], result["confidence"], result["priority"]
            chosen_index, chosen = result["chosen_index"], result["chosen"]
            chosen_pixels = result["chosen_pixels"]
            found = bool(chosen[4] >= AERIAL_CONFIDENCE and min(chosen[2:4]) > 0)
            selected_owner = owner(chosen_pixels, full_truth) if found else ""
            rgb = aerial_detail(photo, chosen, AERIAL_CONFIDENCE)
            pixels, scores = classify_frame(rgb, reference)
            prediction = int(scores.argmax())
            window = result["detector_pixel_boxes"][0]
            unmatched = sum(owner(pixel, full_truth) == "" for pixel in result["candidate_pixels"])
            overlap_pairs = 0
            for left in range(len(result["candidate_pixels"])):
                for right in range(left + 1, len(result["candidate_pixels"])):
                    overlap_pairs += int(iou_xywh(result["candidate_pixels"][left], result["candidate_pixels"][right]) >= 0.5)
            frame_rows.append(dict(
                frame_id=frame["frame_id"], source=frame["source"], group=frame["group"], date=frame["date"],
                frame=frame["frame"], photo=frame["photo"], image_width=size[0], image_height=size[1],
                target_count=len(targets_by_frame[frame["frame_id"]]),
                search_window_left=window[0], search_window_top=window[1], search_window_right=window[2], search_window_bottom=window[3],
                yolox_forward_calls=result["forward_calls"], raw_anchor_count=len(raw["boxes"]), candidate_count=len(boxes),
                candidate_count_ge_020=int(np.sum(confidence >= AERIAL_CONFIDENCE)),
                candidate_overlap_pairs_ge_050=overlap_pairs, unmatched_candidates_full_annotations=unmatched,
                chosen_candidate_index=chosen_index, chosen_cx=chosen[0], chosen_cy=chosen[1], chosen_w=chosen[2], chosen_h=chosen[3],
                chosen_confidence=chosen[4], locator_found=int(found), returned_full_image=int(not found),
                selected_owner=selected_owner, chosen_left_px=chosen_pixels[0], chosen_top_px=chosen_pixels[1],
                chosen_width_px=chosen_pixels[2], chosen_height_px=chosen_pixels[3],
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
                corrected_row = day1_targets[target["target_id"]]
                box = tuple(float(corrected_row[key]) for key in ("left", "top", "width", "height"))
                label = int(target["label"])
                selected = int(found and selected_owner == expected_owner[target["target_id"]] and iou_xywh(chosen_pixels, box) >= 0.5)
                analysis = analyze_box(box, pixel_boxes, result["candidate_pixels"], confidence, priority, raw,
                                       chosen_pixels, selected_owner, expected_owner[target["target_id"]],
                                       selected, prediction == label, window, photo)
                target_rows.append(dict(
                    target_id=target["target_id"], frame_id=frame["frame_id"], source=target["source"], group=target["group"],
                    date=target["date"], frame=target["frame"], photo=target["photo"], label=label, class_name=target["class_name"],
                    day_night="night" if target["source"] == "traffic" else "unknown",
                    corrected_left=box[0], corrected_top=box[1], corrected_width=box[2], corrected_height=box[3],
                    with_suitable_candidate=int(analysis["best_candidate_iou"] >= 0.5), selected=selected,
                    selected_and_correct=int(selected and prediction == label), selected_owner=selected_owner,
                    expected_owner=expected_owner[target["target_id"]], prediction=prediction, predicted_class_name=CLASSES[prediction],
                    brightness_bin=brightness_bin(analysis["target_brightness"]) if target["source"] == "traffic" else "unknown",
                    short_side_bin=short_bin(analysis["scaled_full_short_px"]),
                    **analysis, **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)}))
            print(f"frame {frame_index}/{len(frames)} {frame['frame_id']} candidates={len(boxes)}", flush=True)

    frame_rows.sort(key=lambda row: (row["source"], row["frame_id"]))
    target_rows.sort(key=lambda row: row["target_id"])
    candidate_rows.sort(key=lambda row: (row["source"], row["frame_id"], row["candidate_index"]))
    write_csv(args.out / "frames.csv", frame_rows)
    write_csv(args.out / "targets.csv", target_rows)
    write_csv(args.out / "candidates.csv", candidate_rows)

    paired = []
    for row in target_rows:
        old = baseline_targets[row["target_id"]]
        paired.append(dict(
            target_id=row["target_id"], frame_id=row["frame_id"], source=row["source"], date=row["date"], class_name=row["class_name"],
            baseline_suitable=int(old["with_suitable_candidate"]), finetune_suitable=int(row["with_suitable_candidate"]),
            baseline_selected=int(old["selected"]), finetune_selected=int(row["selected"]),
            baseline_correct=int(old["selected_and_correct"]), finetune_correct=int(row["selected_and_correct"]),
            newly_suitable=int(int(row["with_suitable_candidate"]) and not int(old["with_suitable_candidate"])),
            lost_suitable=int(int(old["with_suitable_candidate"]) and not int(row["with_suitable_candidate"])),
            newly_selected=int(int(row["selected"]) and not int(old["selected"])),
            lost_selected=int(int(old["selected"]) and not int(row["selected"])),
            newly_correct=int(int(row["selected_and_correct"]) and not int(old["selected_and_correct"])),
            lost_correct=int(int(old["selected_and_correct"]) and not int(row["selected_and_correct"])),
            baseline_first_loss=old["first_loss_stage"], finetune_first_loss=row["first_loss_stage"]))
    write_csv(args.out / "paired_changes.csv", paired)
    write_csv(args.out / "night_changes.csv", [row for row in paired if row["source"] == "traffic"])

    summary = dict(frames=len(frame_rows), targets=len(target_rows), model=str(args.model), model_sha256=sha256(args.model),
                   overall=metrics(target_rows), by_source={}, by_date={}, by_class={}, by_first_loss={}, paired={},
                   frame_errors=dict(candidates=sum(int(row["candidate_count"]) for row in frame_rows),
                                     unmatched_candidates=sum(int(row["unmatched_candidates_full_annotations"]) for row in frame_rows),
                                     frames_with_unmatched_candidates=sum(int(row["unmatched_candidates_full_annotations"]) > 0 for row in frame_rows),
                                     locator_found_frames=sum(int(row["locator_found"]) for row in frame_rows),
                                     returned_full_image_frames=sum(int(row["returned_full_image"]) for row in frame_rows),
                                     no_vehicle_frames=0, false_trigger_rate=None),
                   timing_ms=dict(yolox_median=percentile([row["yolox_forward_ms"] for row in frame_rows], 50),
                                  yolox_p95=percentile([row["yolox_forward_ms"] for row in frame_rows], 95)),
                   run=dict(completed_unix_time=time.time(), elapsed_seconds=time.perf_counter() - started,
                            actual_yolox_forward_calls=actual_yolox_calls, classifier_sha256=sha256(CLASSIFIER / "cifar_int8.h"),
                            head_sha256=sha256(CLASSIFIER / "cifar_quadrants.npz"), script_sha256=sha256(Path(__file__))))
    for field, destination in (("source", "by_source"), ("date", "by_date"), ("class_name", "by_class"), ("first_loss_stage", "by_first_loss")):
        for value, rows in grouped(target_rows, field).items():
            summary[destination][value] = metrics(rows)
    for source in ("mio", "traffic"):
        rows = [row for row in paired if row["source"] == source]
        summary["paired"][source] = dict(
            newly_suitable=sum(int(row["newly_suitable"]) for row in rows), lost_suitable=sum(int(row["lost_suitable"]) for row in rows),
            newly_selected=sum(int(row["newly_selected"]) for row in rows), lost_selected=sum(int(row["lost_selected"]) for row in rows),
            newly_correct=sum(int(row["newly_correct"]) for row in rows), lost_correct=sum(int(row["lost_correct"]) for row in rows),
            newly_suitable_ids=[row["target_id"] for row in rows if int(row["newly_suitable"])],
            lost_suitable_ids=[row["target_id"] for row in rows if int(row["lost_suitable"])],
            newly_selected_ids=[row["target_id"] for row in rows if int(row["newly_selected"])],
            lost_selected_ids=[row["target_id"] for row in rows if int(row["lost_selected"])],
            newly_correct_ids=[row["target_id"] for row in rows if int(row["newly_correct"])],
            lost_correct_ids=[row["target_id"] for row in rows if int(row["lost_correct"])])
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
