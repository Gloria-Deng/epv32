#!/usr/bin/env python3
"""Build day-12 classifier diagnostics from saved outputs and local train scores."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY = BENCH / "night_road_next10"
DAY1 = DAY / "day1_data_split"
DAY7 = DAY / "day7_combinations"
DAY11_ENTRY = DAY / "day11_road_entry/combinations_road_head"
DAY11_HEAD = DAY / "day11_road_head"
TASK5 = DAY / "day11_detection_crop"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
METHODS = ("formal_ten", "road_small", "old_vehicle_head", "always_car")

sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(TASK5)]
from common import grouped, photo_open, read_csv, tar_members


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fields is None:
        return
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scores_from_frame(row):
    return np.asarray([int(row[f"score_{name}"]) for name in CLASSES], dtype=np.int16)


def vehicle_margin(scores):
    return int(max(scores[1], scores[9]) - max(scores[i] for i in range(10) if i not in (1, 9)))


def target_metrics(rows, method):
    total = len(rows)
    covered = sum(int(row[f"{method}_prediction"] in (1, 9)) for row in rows)
    correct = sum(int(row[f"{method}_prediction"] == row["label"]) for row in rows)
    cars = [row for row in rows if row["label"] == 1]
    trucks = [row for row in rows if row["label"] == 9]
    return dict(targets=total, correct=correct, covered=covered, coverage=covered / total if total else None,
        car_targets=len(cars), car_correct=sum(int(row[f"{method}_prediction"] == 1) for row in cars),
        truck_targets=len(trucks), truck_correct=sum(int(row[f"{method}_prediction"] == 9) for row in trucks),
        car_as_truck=sum(int(row["label"] == 1 and row[f"{method}_prediction"] == 9) for row in rows),
        truck_as_car=sum(int(row["label"] == 9 and row[f"{method}_prediction"] == 1) for row in rows),
        other_eight=sum(int(row[f"{method}_prediction"] not in (1, 9, 10)) for row in rows),
        fallback_other=sum(int(row[f"{method}_prediction"] == 10) for row in rows))


def failure_stage(row):
    if int(row["selected_and_correct"]):
        return "correct"
    if int(row["selected"]):
        return "selected_vehicle_class_wrong"
    if not int(row["with_suitable_candidate"]):
        return "no_suitable_candidate"
    if int(row["selected_another"]):
        return "selected_another_vehicle"
    return "suitable_but_not_selected"


def build_dev():
    frames = [row for row in read_csv(DAY11_ENTRY / "dev/frames.csv")
              if row["request_kind"] == "first" and row["combo"] == "newloc_newcls"]
    targets = [row for row in read_csv(DAY11_ENTRY / "dev/targets.csv") if row["combo"] == "newloc_newcls"]
    frame_by_id = {row["frame_id"]: row for row in frames}
    target_by_id = {row["target_id"]: row for row in targets}
    selected_by_frame = {row["frame_id"]: row for row in targets if int(row["selected"])}
    old_predictions = {row["target_id"]: int(row["prediction"]) for row in read_csv(DAY11_HEAD / "crop_per_sample.csv")
                       if row["view"] == "detector_auto" and row["method"] == "old_vehicle_head"}
    manual_boxes = {row["target_id"]: row for row in read_csv(DAY7 / "targets.csv") if row["combo"] == "newloc_newcls"}

    for row in targets:
        row["label"] = int(row["label"])
        frame = frame_by_id[row["frame_id"]]
        scores = scores_from_frame(frame)
        row["chosen_confidence"] = float(frame["chosen_confidence"])
        row["chosen_candidate_index"] = int(frame["chosen_candidate_index"])
        for key in ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_left_px", "chosen_top_px",
                    "chosen_width_px", "chosen_height_px"):
            row[key] = float(frame[key])
        row.update({f"score_{name}": int(value) for name, value in zip(CLASSES, scores)})
        row["vehicle_margin"] = vehicle_margin(scores)
        row["car_minus_truck"] = int(scores[1] - scores[9])
        row["top1_minus_top2"] = int(np.partition(scores, -2)[-1] - np.partition(scores, -2)[-2])
        row["formal_ten_prediction"] = int(scores.argmax())
        row["road_small_prediction"] = int(frame["prediction"])
        selected = selected_by_frame.get(row["frame_id"])
        row["old_vehicle_head_prediction"] = old_predictions[selected["target_id"]] if selected else ""
        row["always_car_prediction"] = 1
        row["failure_stage"] = failure_stage(row)
        box = manual_boxes[row["target_id"]]
        for key in ("corrected_left", "corrected_top", "corrected_width", "corrected_height"):
            row[f"gt_{key}"] = float(box[key])
    write_csv(HERE / "dev_targets_all.csv", targets)

    night = [row for row in targets if row["source"] == "traffic"]
    write_csv(HERE / "night_targets.csv", night)
    stages = ("no_suitable_candidate", "selected_another_vehicle", "suitable_but_not_selected",
              "selected_vehicle_class_wrong", "correct")
    summary = []
    for stage in stages:
        rows = [row for row in night if row["failure_stage"] == stage]
        summary.append(dict(failure_stage=stage, targets=len(rows), percent=len(rows) / len(night),
            raw_selected_another=sum(int(row["selected_another"]) for row in rows),
            raw_with_suitable_candidate=sum(int(row["with_suitable_candidate"]) for row in rows),
            raw_selected=sum(int(row["selected"]) for row in rows)))
    write_csv(HERE / "night_failure_summary.csv", summary)

    frame_rows = []
    for frame in frames:
        selected = selected_by_frame.get(frame["frame_id"])
        scores = scores_from_frame(frame)
        record = {key: frame[key] for key in ("frame_id", "source", "group", "date", "photo", "locator_found",
            "returned_full_image", "selected_owner", "chosen_candidate_index", "chosen_confidence",
            "chosen_left_px", "chosen_top_px", "chosen_width_px", "chosen_height_px")}
        record.update(selected_target_id=selected["target_id"] if selected else "",
            selected_label=int(selected["label"]) if selected else "",
            selected_class_name=selected["class_name"] if selected else "",
            frame_has_vehicle=1, vehicle_margin=vehicle_margin(scores),
            formal_ten_prediction=int(scores.argmax()), road_small_prediction=int(frame["prediction"]),
            old_vehicle_head_prediction=old_predictions[selected["target_id"]] if selected else "",
            always_car_prediction=1)
        record.update({f"score_{name}": int(value) for name, value in zip(CLASSES, scores)})
        for method in METHODS:
            prediction = record[f"{method}_prediction"]
            record[f"{method}_reported_vehicle"] = int(prediction != "" and int(prediction) in (1, 9))
            record[f"{method}_covered"] = int(bool(selected) and int(prediction) in (1, 9))
            record[f"{method}_selected_and_correct"] = int(bool(selected) and int(prediction) == int(selected["label"]))
        frame_rows.append(record)
    write_csv(HERE / "dev_frames.csv", frame_rows)

    metric_rows = []
    selected_targets = [row for row in targets if int(row["selected"])]
    subsets = [("all", selected_targets), ("night", [row for row in selected_targets if row["source"] == "traffic"]),
               ("mio", [row for row in selected_targets if row["source"] == "mio"]),
               ("car", [row for row in selected_targets if row["label"] == 1]),
               ("truck", [row for row in selected_targets if row["label"] == 9])]
    for subset, rows in subsets:
        for method in METHODS:
            metric_rows.append(dict(view="detector_auto", subset=subset, method=method,
                **target_metrics(rows, method)))
    for subset, source in (("all", None), ("night", "traffic"), ("mio", "mio")):
        rows = [row for row in frame_rows if source is None or row["source"] == source]
        selected_rows = [row for row in rows if row["selected_target_id"]]
        for method in METHODS:
            metric_rows.append(dict(view="image_coverage", subset=subset, method=method,
                targets=len(rows), correct=sum(row[f"{method}_selected_and_correct"] for row in rows),
                covered=sum(row[f"{method}_covered"] for row in rows),
                coverage=sum(row[f"{method}_covered"] for row in rows) / len(rows),
                car_targets="", car_correct="", truck_targets="", truck_correct="",
                car_as_truck="", truck_as_car="", other_eight="", fallback_other="",
                image_total=len(rows), image_with_selected_target=len(selected_rows),
                image_coverage_when_selected=sum(row[f"{method}_covered"] for row in rows) / len(selected_rows)))
    write_csv(HERE / "dev_method_metrics.csv", metric_rows)
    return frames, targets, frame_rows, night


def build_background_and_views():
    manifest = {row["id"]: row for row in read_csv(DAY11_HEAD / "other_crop_manifest.csv")}
    per_sample = [row for row in read_csv(DAY11_HEAD / "per_sample.csv")
                  if row["dataset"].startswith("other_") and row["method"] in METHODS]
    groups = defaultdict(list)
    for row in per_sample:
        item = manifest[row["sample_id"]]
        groups[(row["dataset"], item["source"], item["category"], row["method"])].append(row)
    rows = []
    for (dataset, source, category, method), items in sorted(groups.items()):
        false_vehicle = sum(int(int(row["prediction"]) in (1, 9)) for row in items)
        rows.append(dict(view=dataset, source=source, category=category, method=method, crops=len(items),
            false_vehicle=false_vehicle, false_vehicle_rate=false_vehicle / len(items),
            note="background crops are not confirmed no-vehicle photographs"))
    write_csv(HERE / "background_crop_metrics.csv", rows)

    crop_rows = read_csv(DAY11_HEAD / "crop_per_sample.csv")
    groups = defaultdict(list)
    for row in crop_rows:
        if row["method"] in METHODS:
            groups[(row["view"], row["method"])].append(row)
    rows = []
    for (view, method), items in sorted(groups.items()):
        converted = []
        for row in items:
            item = dict(row)
            item["label"] = int(row["label"])
            item[f"{method}_prediction"] = int(row["prediction"])
            converted.append(item)
        rows.append(dict(view=view, subset="all", method=method, **target_metrics(converted, method)))
    write_csv(HERE / "crop_view_metrics.csv", rows)


def build_generic_retained():
    names = ("cifar10", "cifar101", "cifar102", "stl10", "coco", "open_images_test",
             "open_images_validation", "cinic10_imagenet")
    rows = read_csv(DAY11_HEAD / "generic_per_sample.csv")
    summary = []
    for name in names:
        items = [row for row in rows if row["dataset"] == name]
        correct = sum(int(row["prediction"]) == int(row["label"]) for row in items)
        summary.append(dict(dataset=name, samples=len(items), correct=correct,
            accuracy=correct / len(items), source="day11_road_head/generic_per_sample.csv"))
    write_csv(HERE / "generic_retained_summary.csv", summary)
    total_correct = sum(row["correct"] for row in summary)
    total_samples = sum(row["samples"] for row in summary)
    result = dict(samples=total_samples, correct=total_correct, accuracy=total_correct / total_samples,
        matches_formal_total=(total_samples == 23645 and total_correct == 12863),
        inference_rerun=False, source="archived generic_per_sample.csv")
    (HERE / "generic_mode_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def crop_to_tile(photo, box, size=(128, 128)):
    left, top, width, height = box
    left = max(0, int(round(left)))
    top = max(0, int(round(top)))
    right = min(photo.width, int(round(left + width)))
    bottom = min(photo.height, int(round(top + height)))
    if right <= left or bottom <= top:
        return Image.new("RGB", size, (32, 32, 32))
    return photo.crop((left, top, right, bottom)).resize(size, Image.Resampling.BILINEAR)


def render_error_sheets(night):
    output = HERE / "error_views"
    output.mkdir(parents=True, exist_ok=True)
    day1_frames = read_csv(DAY1 / "frames.csv")
    frame_by_source_photo = {(row["source"], row["photo"]): row for row in day1_frames}
    by_stage = defaultdict(list)
    for row in night:
        if row["failure_stage"] != "correct":
            by_stage[row["failure_stage"]].append(row)
    tar_path = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")
    with tarfile.open(tar_path, "r:") as tar:
        members = tar_members(tar)
        for stage, rows in by_stage.items():
            columns = 4
            tile_w, tile_h = 320, 190
            sheet = Image.new("RGB", (columns * tile_w, math.ceil(len(rows) / columns) * tile_h), (16, 16, 16))
            draw = ImageDraw.Draw(sheet)
            for index, row in enumerate(rows):
                source = frame_by_source_photo[(row["source"], row["photo"])]
                photo = photo_open(source, members, tar)
                chosen = crop_to_tile(photo, (row["chosen_left_px"], row["chosen_top_px"],
                                               row["chosen_width_px"], row["chosen_height_px"]))
                truth = crop_to_tile(photo, (row["gt_corrected_left"], row["gt_corrected_top"],
                                              row["gt_corrected_width"], row["gt_corrected_height"]))
                x = (index % columns) * tile_w
                y = (index // columns) * tile_h
                sheet.paste(chosen, (x + 4, y + 20))
                sheet.paste(truth, (x + 164, y + 20))
                draw.text((x + 4, y + 3), f"{row['target_id']} {row['class_name']} conf={float(row['chosen_confidence']):.3f}", fill="white")
                draw.text((x + 4, y + 153), f"chosen  bestIoU={float(row['best_candidate_iou']):.3f} road={row['road_small_prediction']}", fill="white")
                draw.text((x + 164, y + 153), f"truth   selected={row['selected']} another={row['selected_another']}", fill="white")
            sheet.save(output / f"{stage}.jpg", quality=90)


def fit_rule(train_rows, dev_targets):
    background = [row for row in train_rows if int(row["background"])]
    foreground = [row for row in train_rows if int(row["foreground_car_truck"])]
    confidence_values = [.20, .25, .30, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90]
    margin_values = list(range(-128, 129, 4))
    grid = []
    for confidence in confidence_values:
        for margin in margin_values:
            passed_background = [row for row in background if float(row["confidence"]) >= confidence and int(row["vehicle_margin"]) >= margin]
            passed_foreground = [row for row in foreground if float(row["confidence"]) >= confidence and int(row["vehicle_margin"]) >= margin]
            grid.append(dict(confidence_threshold=confidence, vehicle_margin_threshold=margin,
                background_total=len(background), background_passed=len(passed_background),
                background_false_report_rate=len(passed_background) / len(background),
                foreground_total=len(foreground), foreground_passed=len(passed_foreground),
                foreground_coverage=len(passed_foreground) / len(foreground)))
    feasible = [row for row in grid if row["foreground_coverage"] >= .90]
    if feasible:
        chosen = min(feasible, key=lambda row: (row["background_false_report_rate"], -row["foreground_coverage"],
                                                row["confidence_threshold"], row["vehicle_margin_threshold"]))
    else:
        chosen = min(grid, key=lambda row: (-row["foreground_coverage"], row["background_false_report_rate"]))
    write_csv(HERE / "rule_thresholds.csv", grid)

    dev_rows = []
    selected = [row for row in dev_targets if int(row["selected"])]
    for method in ("road_small", "old_vehicle_head"):
        for subset, rows in (("all", selected), ("night", [row for row in selected if row["source"] == "traffic"]),
                             ("mio", [row for row in selected if row["source"] == "mio"]),
                             ("car", [row for row in selected if row["label"] == 1]),
                             ("truck", [row for row in selected if row["label"] == 9])):
            converted = []
            for row in rows:
                gate = float(row["chosen_confidence"]) >= chosen["confidence_threshold"] and int(row["vehicle_margin"]) >= chosen["vehicle_margin_threshold"]
                prediction = int(row[f"{method}_prediction"]) if gate and int(row[f"{method}_prediction"]) in (1, 9) else 10
                item = dict(row)
                item[f"gated_{method}_prediction"] = prediction
                converted.append(item)
            dev_rows.append(dict(view="detector_auto", subset=subset, method=f"gated_{method}",
                **target_metrics(converted, f"gated_{method}")))
    write_csv(HERE / "rule_dev_metrics.csv", dev_rows)

    def dev_metric(subset, method):
        return next(row for row in dev_rows if row["subset"] == subset and row["method"] == method)

    train_baselines = []
    for subset, rows in (("background", background), ("foreground_car_truck", foreground)):
        for method in METHODS:
            reports = sum(int(int(row[f"{method}_prediction"]) in (1, 9)) for row in rows)
            train_baselines.append(dict(view="train_actual_selected", subset=subset, method=method,
                boxes=len(rows), reported_vehicle=reports, report_rate=reports / len(rows)))
    write_csv(HERE / "train_selected_method_metrics.csv", train_baselines)
    formal_background_rate = next(row["report_rate"] for row in train_baselines
                                  if row["subset"] == "background" and row["method"] == "formal_ten")
    background_limited = [row for row in grid if row["background_false_report_rate"] <= .05]
    best_background_limited = max(background_limited, key=lambda row: (row["foreground_coverage"],
        -row["background_false_report_rate"], -row["confidence_threshold"], -row["vehicle_margin_threshold"]))
    all_dev = dev_metric("all", "gated_road_small")
    conditions = {
        "train_background_rate_le_5pct_and_below_formal": chosen["background_false_report_rate"] <= .05 and chosen["background_false_report_rate"] < formal_background_rate,
        "train_foreground_coverage_ge_90pct": chosen["foreground_coverage"] >= .90,
        "dev_night_correct_ge_2": dev_metric("night", "gated_road_small")["correct"] >= 2,
        "dev_mio_correct_ge_34": dev_metric("mio", "gated_road_small")["correct"] >= 34,
        "dev_truck_correct_ge_10": dev_metric("truck", "gated_road_small")["correct"] >= 10,
        "dev_coverage_ge_49_or_compensated": all_dev["covered"] >= 49 or chosen["background_false_report_rate"] < formal_background_rate,
    }
    summary = dict(chosen_thresholds=chosen, feasible_rule_exists=bool(feasible),
        selection_data="training actual selected boxes only; final groups excluded",
        rule="report only if chosen_confidence >= threshold and max(car,truck)-max(other eight) >= threshold; then use the named vehicle head",
        development_selected_boxes=len(selected), development_night_selected=sum(row["source"] == "traffic" for row in selected),
        development_mio_selected=sum(row["source"] == "mio" for row in selected),
        best_rule_under_5pct_background_limit=best_background_limited,
        adoption_conditions_before_final=conditions, adopted=all(conditions.values()))
    (HERE / "rule_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()
    frames, targets, frame_rows, night = build_dev()
    build_background_and_views()
    generic = build_generic_retained()
    train_path = HERE / "train_selected_crops.csv"
    if not train_path.exists():
        raise FileNotFoundError("run score_train_selected.py first")
    train_rows = read_csv(train_path)
    rule = fit_rule(train_rows, targets)
    summary_rows = []
    for row in read_csv(HERE / "night_failure_summary.csv"):
        summary_rows.append(dict(section="night_failure", item=row["failure_stage"], value=row["targets"], denominator=74))
    for row in read_csv(HERE / "train_selected_method_metrics.csv"):
        summary_rows.append(dict(section="train_actual_selected", item=f"{row['subset']}/{row['method']}",
            value=row["reported_vehicle"], denominator=row["boxes"]))
    for row in read_csv(HERE / "dev_method_metrics.csv"):
        if row["view"] == "detector_auto" and row["subset"] in ("all", "night", "mio", "truck"):
            summary_rows.append(dict(section="dev_selected_boxes", item=f"{row['subset']}/{row['method']}/correct",
                value=row["correct"], denominator=row["targets"]))
            summary_rows.append(dict(section="dev_selected_boxes", item=f"{row['subset']}/{row['method']}/covered",
                value=row["covered"], denominator=row["targets"]))
    for row in read_csv(HERE / "generic_retained_summary.csv"):
        summary_rows.append(dict(section="generic_retained", item=row["dataset"], value=row["correct"], denominator=row["samples"]))
    write_csv(HERE / "summary.csv", summary_rows)
    if not args.skip_render:
        render_error_sheets(night)
    print(json.dumps(dict(night_targets=len(night), failure_stages=Counter(row["failure_stage"] for row in night),
                         selected_dev_targets=sum(int(row["selected"]) for row in targets), rule=rule), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
