#!/usr/bin/env python3
"""Cross old/new locators and classifiers on the same 152 original road photos."""
from __future__ import annotations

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
DAY4 = BENCH / "night_road_next10/day4_yolox_finetune"
DAY6 = BENCH / "night_road_next10/day6_int8_candidate"
INDEPENDENT = BENCH / "road_followup_independent_20261206"
BASE_CLASSIFIER = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
NEW_CLASSIFIER = DAY6 / "ordinary"
OLD_LOCATOR = BENCH / "image_vehicle_locator_20261205/yolox_nano.onnx"
NEW_LOCATOR = DAY4 / "yolox_nano_night_finetune.onnx"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(BENCH / "image_vehicle_locator_20261205"),
                str(BENCH / "road333_search_scale_20261206"), str(BENCH / "road333_tight_crop_20261206"), str(DAY2)]
from aerial_crop import AERIAL_CONFIDENCE, aerial_detail
from analyze_losses import grouped, owner
from eval_cifar_flip import CLASSES, image_reference
from reference_locator import ReferenceLocator
from run_experiment import CLASSIFIER, MIO_TAR, classify_frame, iou_xywh, read_csv, run_variant, sha256, write_csv
from run_tight_crop import direct_training_view
from vehicle_locator import decoded_rgb

COMBOS = ("oldloc_oldcls", "newloc_oldcls", "oldloc_newcls", "newloc_newcls")
IOU_THRESHOLD = 0.50


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def metrics(rows):
    return dict(targets=len(rows), with_suitable_candidate=sum(int(row["with_suitable_candidate"]) for row in rows),
                selected=sum(int(row["selected"]) for row in rows),
                selected_and_correct=sum(int(row["selected_and_correct"]) for row in rows),
                selected_another=sum(int(row["selected_another"]) for row in rows),
                returned_full_image=sum(int(row["returned_full_image"]) for row in rows),
                known_box_correct=sum(int(row["known_box_correct"]) for row in rows))


def known_metrics(rows):
    return dict(targets=len(rows), correct=sum(int(row["known_box_correct"]) for row in rows))


def main():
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

    locators = {"old": ReferenceLocator(OLD_LOCATOR, optimized=True, threads=6),
                "new": ReferenceLocator(NEW_LOCATOR, optimized=True, threads=6)}
    _, base_reference = image_reference(BASE_CLASSIFIER, True)
    _, new_reference = image_reference(NEW_CLASSIFIER, True)
    references = {"oldcls": base_reference, "newcls": new_reference}
    frame_rows, target_rows, known_rows = [], [], []
    started = time.perf_counter()
    actual_yolox_calls = 0

    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for frame_index, frame in enumerate(frames, 1):
            load_started = time.perf_counter()
            if frame["source"] == "mio":
                with tar.extractfile(members[frame["photo"]]) as member:
                    opened = Image.open(BytesIO(member.read()))
            else:
                opened = Image.open(frame["image_path"])
            with opened:
                photo = decoded_rgb(opened).copy()
            image_load_ms = (time.perf_counter() - load_started) * 1000
            size = photo.size
            day1_frame = day1_frames[(frame["source"], frame["photo"])]
            full_truth = day1_annotations[day1_frame["frame_id"]]

            locator_results = {}
            for locator_name, locator in locators.items():
                result = run_variant(photo, "baseline_076", locator)
                actual_yolox_calls += result["forward_calls"]
                locator_results[locator_name] = result

            for locator_name, result in locator_results.items():
                boxes, confidence = result["boxes"], result["confidence"]
                chosen_index, chosen = result["chosen_index"], result["chosen"]
                chosen_pixels = result["chosen_pixels"]
                found = bool(chosen[4] >= AERIAL_CONFIDENCE and min(chosen[2:4]) > 0)
                selected_owner = owner(chosen_pixels, full_truth) if found else ""
                unmatched = sum(owner(pixel, full_truth) == "" for pixel in result["candidate_pixels"])
                rgb = aerial_detail(photo, chosen, AERIAL_CONFIDENCE)
                for classifier_name, reference in references.items():
                    combo = f"{locator_name}loc_{classifier_name}"
                    classify_started = time.perf_counter()
                    pixels, scores = classify_frame(rgb, reference)
                    classifier_ms = (time.perf_counter() - classify_started) * 1000
                    prediction = int(scores.argmax())
                    repeated_ms = result["locate_ms"] + classifier_ms
                    cold_ms = image_load_ms + repeated_ms
                    frame_rows.append(dict(
                        combo=combo, locator=locator_name, classifier=classifier_name,
                        frame_id=frame["frame_id"], source=frame["source"], group=frame["group"], date=frame["date"],
                        frame=frame["frame"], photo=frame["photo"], image_width=size[0], image_height=size[1],
                        target_count=len(targets_by_frame[frame["frame_id"]]), yolox_forward_calls=result["forward_calls"],
                        candidate_count=len(boxes), candidate_count_ge_020=int(np.sum(confidence >= AERIAL_CONFIDENCE)),
                        unmatched_candidates_full_annotations=unmatched, chosen_candidate_index=chosen_index,
                        chosen_cx=chosen[0], chosen_cy=chosen[1], chosen_w=chosen[2], chosen_h=chosen[3], chosen_confidence=chosen[4],
                        locator_found=int(found), returned_full_image=int(not found), selected_owner=selected_owner,
                        chosen_left_px=chosen_pixels[0], chosen_top_px=chosen_pixels[1], chosen_width_px=chosen_pixels[2], chosen_height_px=chosen_pixels[3],
                        image_load_ms=image_load_ms, yolox_forward_ms=result["locate_ms"], classifier_and_crop_ms=classifier_ms,
                        repeated_total_ms=repeated_ms, cold_total_ms=cold_ms, prediction=prediction, predicted_class_name=CLASSES[prediction],
                        **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)}))
                    for target in targets_by_frame[frame["frame_id"]]:
                        corrected_row = day1_targets[target["target_id"]]
                        box = tuple(float(corrected_row[key]) for key in ("left", "top", "width", "height"))
                        label = int(target["label"])
                        candidate_ious = [iou_xywh(pixel, box) for pixel in result["candidate_pixels"]]
                        suitable = int(max(candidate_ious, default=0.) >= IOU_THRESHOLD)
                        chosen_iou = iou_xywh(chosen_pixels, box)
                        selected = int(found and selected_owner == expected_owner[target["target_id"]] and chosen_iou >= IOU_THRESHOLD)
                        selected_another = int(found and bool(selected_owner) and selected_owner != expected_owner[target["target_id"]])
                        target_rows.append(dict(
                            combo=combo, locator=locator_name, classifier=classifier_name,
                            target_id=target["target_id"], frame_id=frame["frame_id"], source=target["source"], group=target["group"],
                            date=target["date"], frame=target["frame"], photo=target["photo"], label=label, class_name=target["class_name"],
                            day_night="night" if target["source"] == "traffic" else "unknown",
                            corrected_left=box[0], corrected_top=box[1], corrected_width=box[2], corrected_height=box[3],
                            with_suitable_candidate=suitable, selected=selected, selected_and_correct=int(selected and prediction == label),
                            selected_another=selected_another, returned_full_image=int(not found), selected_owner=selected_owner,
                            expected_owner=expected_owner[target["target_id"]], chosen_iou=chosen_iou,
                            best_candidate_iou=max(candidate_ious, default=0.), prediction=prediction, predicted_class_name=CLASSES[prediction],
                            **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)}))

            for target in targets_by_frame[frame["frame_id"]]:
                corrected_row = day1_targets[target["target_id"]]
                box = tuple(float(corrected_row[key]) for key in ("left", "top", "width", "height"))
                rgb, _ = direct_training_view(photo, box)
                label = int(target["label"])
                for classifier_name, reference in references.items():
                    pixels, scores = classify_frame(rgb, reference)
                    prediction = int(scores.argmax())
                    known_rows.append(dict(
                        classifier=classifier_name, target_id=target["target_id"], frame_id=frame["frame_id"],
                        source=target["source"], date=target["date"], class_name=target["class_name"], label=label,
                        known_box_prediction=prediction, known_box_correct=int(prediction == label),
                        **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)}))
            print(f"frame {frame_index}/{len(frames)} {frame['frame_id']} combos=4", flush=True)

    frame_rows.sort(key=lambda row: (row["combo"], row["source"], row["frame_id"]))
    target_rows.sort(key=lambda row: (row["combo"], row["target_id"]))
    known_rows.sort(key=lambda row: (row["classifier"], row["target_id"]))
    write_csv(HERE / "frames.csv", frame_rows)
    write_csv(HERE / "targets.csv", target_rows)
    write_csv(HERE / "known_box_classification.csv", known_rows)

    by_combo = grouped(target_rows, "combo")
    known_by_classifier = grouped(known_rows, "classifier")
    for row in target_rows:
        row["known_box_correct"] = int(next(item for item in known_by_classifier[row["classifier"]]
                                            if item["target_id"] == row["target_id"])["known_box_correct"])
    write_csv(HERE / "targets.csv", target_rows)

    paired = []
    baseline = {row["target_id"]: row for row in by_combo["oldloc_oldcls"]}
    for first, second in (("oldloc_oldcls", "newloc_oldcls"), ("oldloc_oldcls", "oldloc_newcls"),
                          ("oldloc_newcls", "newloc_newcls"), ("newloc_oldcls", "newloc_newcls"),
                          ("oldloc_oldcls", "newloc_newcls")):
        first_rows = {row["target_id"]: row for row in by_combo[first]}
        second_rows = {row["target_id"]: row for row in by_combo[second]}
        for target_id in sorted(first_rows):
            old, new = first_rows[target_id], second_rows[target_id]
            paired.append(dict(
                first=first, second=second, target_id=target_id, frame_id=old["frame_id"], source=old["source"],
                date=old["date"], class_name=old["class_name"],
                first_suitable=int(old["with_suitable_candidate"]), second_suitable=int(new["with_suitable_candidate"]),
                first_selected=int(old["selected"]), second_selected=int(new["selected"]),
                first_correct=int(old["selected_and_correct"]), second_correct=int(new["selected_and_correct"]),
                newly_suitable=int(new["with_suitable_candidate"] and not int(old["with_suitable_candidate"])),
                lost_suitable=int(old["with_suitable_candidate"] and not int(new["with_suitable_candidate"])),
                newly_selected=int(new["selected"] and not int(old["selected"])),
                lost_selected=int(old["selected"] and not int(new["selected"])),
                newly_correct=int(new["selected_and_correct"] and not int(old["selected_and_correct"])),
                lost_correct=int(old["selected_and_correct"] and not int(new["selected_and_correct"]))))
    write_csv(HERE / "paired_changes.csv", paired)

    summary = dict(frames=len(frames), targets=len(targets), actual_yolox_forward_calls=actual_yolox_calls,
                   adoption_criteria=dict(night_correct_must_increase=True, mio_correct_must_not_decrease=True,
                                          retained_sources_must_not_decrease=True, false_trigger_must_not_increase=True,
                                          cold_p95_max_ratio=1.25),
                   combos={}, paired={}, known_box={}, run=dict(elapsed_seconds=time.perf_counter() - started,
                                                                 old_locator_sha256=sha256(OLD_LOCATOR), new_locator_sha256=sha256(NEW_LOCATOR),
                                                                 old_classifier_sha256=sha256(BASE_CLASSIFIER / "cifar_int8.h"),
                                                                 new_classifier_sha256=sha256(NEW_CLASSIFIER / "cifar_int8.h"),
                                                                 script_sha256=sha256(Path(__file__)),
                                                                 timing_scope="Cold includes image read/decode, locator and classifier. Repeated excludes image read/decode. Both exclude model load and board round-trip."))
    for combo in COMBOS:
        rows = by_combo[combo]
        combo_frames = [row for row in frame_rows if row["combo"] == combo]
        item = dict(overall=metrics(rows), by_source={}, by_date={}, by_class={},
                    frame_errors=dict(candidates=sum(int(row["candidate_count"]) for row in combo_frames),
                                      unmatched_candidates=sum(int(row["unmatched_candidates_full_annotations"]) for row in combo_frames),
                                      locator_found_frames=sum(int(row["locator_found"]) for row in combo_frames),
                                      returned_full_image_frames=sum(int(row["returned_full_image"]) for row in combo_frames)),
                    timing_ms={key: dict(median=percentile([row[key] for row in combo_frames], 50),
                                         p95=percentile([row[key] for row in combo_frames], 95))
                               for key in ("image_load_ms", "yolox_forward_ms", "classifier_and_crop_ms", "repeated_total_ms", "cold_total_ms")})
        for field, destination in (("source", "by_source"), ("date", "by_date"), ("class_name", "by_class")):
            for value, group in grouped(rows, field).items():
                item[destination][value] = metrics(group)
        summary["combos"][combo] = item
    for classifier, rows in known_by_classifier.items():
        summary["known_box"][classifier] = dict(overall=known_metrics(rows), by_source={value: known_metrics(group) for value, group in grouped(rows, "source").items()})
    for first, second in (("oldloc_oldcls", "newloc_oldcls"), ("oldloc_oldcls", "oldloc_newcls"),
                          ("oldloc_newcls", "newloc_newcls"), ("newloc_oldcls", "newloc_newcls"),
                          ("oldloc_oldcls", "newloc_newcls")):
        rows = [row for row in paired if row["first"] == first and row["second"] == second]
        summary["paired"][f"{first}__{second}"] = dict(
            newly_suitable=sum(int(row["newly_suitable"]) for row in rows), lost_suitable=sum(int(row["lost_suitable"]) for row in rows),
            newly_selected=sum(int(row["newly_selected"]) for row in rows), lost_selected=sum(int(row["lost_selected"]) for row in rows),
            newly_correct=sum(int(row["newly_correct"]) for row in rows), lost_correct=sum(int(row["lost_correct"]) for row in rows),
            newly_correct_ids=[row["target_id"] for row in rows if int(row["newly_correct"])],
            lost_correct_ids=[row["target_id"] for row in rows if int(row["lost_correct"])])
    baseline_night = summary["combos"]["oldloc_oldcls"]["by_source"]["traffic"]["selected_and_correct"]
    baseline_mio = summary["combos"]["oldloc_oldcls"]["by_source"]["mio"]["selected_and_correct"]
    baseline_p95 = summary["combos"]["oldloc_oldcls"]["timing_ms"]["cold_total_ms"]["p95"]
    summary["adoption"] = {}
    for combo in COMBOS:
        item = summary["combos"][combo]
        night_ok = item["by_source"]["traffic"]["selected_and_correct"] > baseline_night
        mio_ok = item["by_source"]["mio"]["selected_and_correct"] >= baseline_mio
        retained_ok = combo.endswith("oldcls")
        false_ok = False
        timing_ok = item["timing_ms"]["cold_total_ms"]["p95"] <= baseline_p95 * 1.25
        summary["adoption"][combo] = dict(night_ok=night_ok, mio_ok=mio_ok, retained_ok=retained_ok,
                                          false_trigger_ok=false_ok, timing_ok=timing_ok,
                                          adopted=bool(night_ok and mio_ok and retained_ok and false_ok and timing_ok))
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
