#!/usr/bin/env python3
"""Compare the current 0.76 locator with a fixed gamma-brightened locator input."""
from __future__ import annotations

import argparse
import csv
import json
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
DAY2 = BENCH / "night_road_next10/day2_loss_analysis"
DAY1 = BENCH / "night_road_next10/day1_data_split"
INDEPENDENT = BENCH / "road_followup_independent_20261206"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(BENCH / "image_vehicle_locator_20261205"),
                str(BENCH / "road333_search_scale_20261206"), str(DAY2)]
from aerial_crop import AERIAL_CONFIDENCE, aerial_detail
from analyze_losses import analyze_box, brightness_bin, decode_raw, grouped, owner, short_bin
from eval_cifar_flip import CLASSES, image_reference
from reference_locator import ReferenceLocator
from run_experiment import MODEL, CLASSIFIER, MIO_TAR, classify_frame, iou_xywh, normalized_pixels, read_csv, run_variant, sha256, write_csv
from vehicle_locator import decoded_rgb

GAMMA = 0.50
VARIANTS = ("baseline_076", "gamma_050_076")


def brighten(photo, gamma):
    lut = [int(round(255 * (value / 255) ** gamma)) for value in range(256)]
    return photo.point(lut * 3)


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def metrics(rows):
    return dict(targets=len(rows), with_suitable_candidate=sum(int(row["with_suitable_candidate"]) for row in rows),
                selected=sum(int(row["selected"]) for row in rows),
                selected_and_correct=sum(int(row["selected_and_correct"]) for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--limit", type=int, default=0)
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
    if args.limit:
        frames = frames[:args.limit]
    frame_ids = {row["frame_id"] for row in frames}
    targets = [row for row in targets if row["frame_id"] in frame_ids]

    locator = ReferenceLocator(MODEL, optimized=True, threads=6)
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
            if size != (int(frame["image_width"]), int(frame["image_height"])):
                raise ValueError(f"Image size changed for {frame['frame_id']}")
            day1_frame = day1_frames[(frame["source"], frame["photo"])]
            full_truth = day1_annotations[day1_frame["frame_id"]]

            for variant in VARIANTS:
                preprocess_started = time.perf_counter()
                detector_photo = brighten(photo, GAMMA) if variant == "gamma_050_076" else photo
                preprocess_ms = (time.perf_counter() - preprocess_started) * 1000
                captured = []
                original_forward = locator.forward
                def capture_forward(blob):
                    output = original_forward(blob)
                    captured.append(np.asarray(output[0]).copy())
                    return output
                locator.forward = capture_forward
                try:
                    result = run_variant(detector_photo, "baseline_076", locator)
                finally:
                    locator.forward = original_forward
                actual_yolox_calls += result["forward_calls"]
                if len(captured) != 1:
                    raise ValueError(f"Expected one raw YOLOX output for {frame['frame_id']} {variant}")
                raw = decode_raw(captured[0], locator, result["views"][0])
                pixel_boxes = [normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size) for box in raw["boxes"]]
                boxes, confidence, priority = result["boxes"], result["confidence"], result["priority"]
                chosen_index, chosen = result["chosen_index"], result["chosen"]
                chosen_pixels = result["chosen_pixels"]
                found = bool(chosen[4] >= AERIAL_CONFIDENCE and min(chosen[2:4]) > 0)
                selected_owner = owner(chosen_pixels, full_truth) if found else ""
                classify_started = time.perf_counter()
                rgb = aerial_detail(photo, chosen, AERIAL_CONFIDENCE)
                pixels, scores = classify_frame(rgb, reference)
                classify_ms = (time.perf_counter() - classify_started) * 1000
                prediction = int(scores.argmax())
                window = result["detector_pixel_boxes"][0]
                unmatched = sum(owner(pixel, full_truth) == "" for pixel in result["candidate_pixels"])
                overlap_pairs = 0
                for left in range(len(result["candidate_pixels"])):
                    for right in range(left + 1, len(result["candidate_pixels"])):
                        overlap_pairs += int(iou_xywh(result["candidate_pixels"][left], result["candidate_pixels"][right]) >= 0.5)
                frame_rows.append(dict(
                    variant=variant, gamma=GAMMA if variant == "gamma_050_076" else 1.0,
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
                    preprocess_ms=preprocess_ms, yolox_forward_ms=result["locate_ms"], classifier_and_crop_ms=classify_ms,
                    locate_and_classify_ms=preprocess_ms + result["locate_ms"] + classify_ms,
                    prediction=prediction, predicted_class_name=CLASSES[prediction],
                    **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)}))

                for candidate_index, (box, score, tile_index) in enumerate(zip(boxes, confidence, result["tile_indices"])):
                    pixel = normalized_pixels(dict(zip(("cx", "cy", "w", "h"), box)), size)
                    candidate_rows.append(dict(
                        variant=variant, frame_id=frame["frame_id"], source=frame["source"], photo=frame["photo"],
                        candidate_index=candidate_index, tile_index=int(tile_index), cx=float(box[0]), cy=float(box[1]),
                        w=float(box[2]), h=float(box[3]), confidence=float(score), priority=float(priority[candidate_index]),
                        is_formal_choice=int(candidate_index == chosen_index), left_px=pixel[0], top_px=pixel[1],
                        width_px=pixel[2], height_px=pixel[3]))

                for target in targets_by_frame[frame["frame_id"]]:
                    corrected_row = day1_targets[target["target_id"]]
                    box = tuple(float(corrected_row[key]) for key in ("left", "top", "width", "height"))
                    label = int(target["label"])
                    selected = int(found and selected_owner == expected_owner[target["target_id"]] and iou_xywh(chosen_pixels, box) >= 0.5)
                    analysis = analyze_box(box, pixel_boxes, result["candidate_pixels"], confidence, priority, raw,
                                           chosen_pixels, selected_owner, expected_owner[target["target_id"]],
                                           selected, prediction == label, window, photo)
                    target_rows.append(dict(
                        variant=variant, target_id=target["target_id"], frame_id=frame["frame_id"], source=target["source"],
                        group=target["group"], date=target["date"], frame=target["frame"], photo=target["photo"],
                        label=label, class_name=target["class_name"], day_night="night" if target["source"] == "traffic" else "unknown",
                        corrected_left=box[0], corrected_top=box[1], corrected_width=box[2], corrected_height=box[3],
                        with_suitable_candidate=int(analysis["best_candidate_iou"] >= 0.5), selected=selected,
                        selected_and_correct=int(selected and prediction == label), selected_owner=selected_owner,
                        expected_owner=expected_owner[target["target_id"]], prediction=prediction, predicted_class_name=CLASSES[prediction],
                        brightness_bin=brightness_bin(analysis["target_brightness"]) if target["source"] == "traffic" else "unknown",
                        short_side_bin=short_bin(analysis["scaled_full_short_px"]),
                        **analysis, **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)}))
            print(f"frame {frame_index}/{len(frames)} {frame['frame_id']} variants={len(VARIANTS)}", flush=True)

    frame_rows.sort(key=lambda row: (row["variant"], row["source"], row["frame_id"]))
    target_rows.sort(key=lambda row: (row["variant"], row["target_id"]))
    candidate_rows.sort(key=lambda row: (row["variant"], row["source"], row["frame_id"], row["candidate_index"]))
    write_csv(args.out / "frames.csv", frame_rows)
    write_csv(args.out / "targets.csv", target_rows)
    write_csv(args.out / "candidates.csv", candidate_rows)

    by_variant = grouped(target_rows, "variant")
    paired_rows = []
    baseline = {row["target_id"]: row for row in by_variant["baseline_076"]}
    gamma = {row["target_id"]: row for row in by_variant["gamma_050_076"]}
    for target_id in sorted(baseline):
        old, new = baseline[target_id], gamma[target_id]
        paired_rows.append(dict(
            target_id=target_id, frame_id=old["frame_id"], source=old["source"], date=old["date"], class_name=old["class_name"],
            baseline_suitable=int(old["with_suitable_candidate"]), gamma_suitable=int(new["with_suitable_candidate"]),
            baseline_selected=int(old["selected"]), gamma_selected=int(new["selected"]),
            baseline_correct=int(old["selected_and_correct"]), gamma_correct=int(new["selected_and_correct"]),
            newly_suitable=int(new["with_suitable_candidate"] and not old["with_suitable_candidate"]),
            lost_suitable=int(old["with_suitable_candidate"] and not new["with_suitable_candidate"]),
            newly_selected=int(new["selected"] and not old["selected"]),
            lost_selected=int(old["selected"] and not new["selected"]),
            newly_correct=int(new["selected_and_correct"] and not old["selected_and_correct"]),
            lost_correct=int(old["selected_and_correct"] and not new["selected_and_correct"]),
            baseline_best_iou=old["best_candidate_iou"], gamma_best_iou=new["best_candidate_iou"],
            baseline_raw_vehicle_score=old["raw_vehicle_score_near"], gamma_raw_vehicle_score=new["raw_vehicle_score_near"],
            baseline_first_loss=old["first_loss_stage"], gamma_first_loss=new["first_loss_stage"]))
    write_csv(args.out / "paired_changes.csv", paired_rows)
    night_changes = [row for row in paired_rows if row["source"] == "traffic"]
    if night_changes:
        write_csv(args.out / "night_changes.csv", night_changes)
    else:
        (args.out / "night_changes.csv").write_text(
            ",".join(paired_rows[0].keys()) + "\n", encoding="utf-8")

    summary = dict(frames=len(frames), targets=len(targets), gamma=GAMMA, variants={}, paired={})
    for variant in VARIANTS:
        rows = by_variant[variant]
        variant_frames = [row for row in frame_rows if row["variant"] == variant]
        item = dict(overall=metrics(rows), by_source={}, by_date={}, by_class={}, by_first_loss={},
                    frame_errors=dict(candidates=sum(int(row["candidate_count"]) for row in variant_frames),
                                      unmatched_candidates=sum(int(row["unmatched_candidates_full_annotations"]) for row in variant_frames),
                                      frames_with_unmatched_candidates=sum(int(row["unmatched_candidates_full_annotations"]) > 0 for row in variant_frames),
                                      locator_found_frames=sum(int(row["locator_found"]) for row in variant_frames),
                                      returned_full_image_frames=sum(int(row["returned_full_image"]) for row in variant_frames)),
                    timing_ms={key: dict(median=percentile([row[key] for row in variant_frames], 50),
                                         p95=percentile([row[key] for row in variant_frames], 95))
                               for key in ("preprocess_ms", "yolox_forward_ms", "classifier_and_crop_ms", "locate_and_classify_ms")})
        for field, destination in (("source", "by_source"), ("date", "by_date"), ("class_name", "by_class"), ("first_loss_stage", "by_first_loss")):
            for value, group in grouped(rows, field).items():
                item[destination][value] = metrics(group)
        summary["variants"][variant] = item
    for source in ("mio", "traffic"):
        rows = [row for row in paired_rows if row["source"] == source]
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
    summary["run"] = dict(completed_unix_time=time.time(), elapsed_seconds=time.perf_counter() - started,
                          actual_yolox_forward_calls=actual_yolox_calls, yolox_sha256=sha256(MODEL),
                          classifier_sha256=sha256(CLASSIFIER / "cifar_int8.h"), head_sha256=sha256(CLASSIFIER / "cifar_quadrants.npz"),
                          script_sha256=sha256(Path(__file__)), day2_targets_sha256=sha256(DAY2 / "targets.csv"),
                          note="Only locator input gamma changed. Classification always uses original pixels. No no-vehicle frames are available.")
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
