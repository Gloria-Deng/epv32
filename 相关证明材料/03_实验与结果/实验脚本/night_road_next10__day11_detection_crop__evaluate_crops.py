#!/usr/bin/env python3
"""Compare manual, actual detector and train-error-perturbed vehicle crops with fixed INT8 classifiers."""
from __future__ import annotations

import argparse
import hashlib
import tarfile
import time
from collections import Counter

import numpy as np
from PIL import Image

from common import (BASE, CLASSES, DAY1, DEV_CANDIDATES, DEV_TARGETS, DETECTOR, HERE,
                    IOU_THRESHOLD, MODELS, ORDINARY, VIEWS, WORK, box_xywh, bundle,
                    classify, detector_view, dev_frames, direct_training_view, distribution,
                    grouped, iou_xywh, normalized_box, photo_open, read_csv, sha256,
                    tar_members, write_csv, write_json)


def perturb_box(box, size, residual):
    dx, dy, logw, logh = residual
    left, top, width, height = box
    new_width = float(np.clip(width*np.exp(logw), 2., size[0]))
    new_height = float(np.clip(height*np.exp(logh), 2., size[1]))
    cx = left + width/2 + dx*width
    cy = top + height/2 + dy*height
    new_left = float(np.clip(cx-new_width/2, 0., max(0., size[0]-new_width)))
    new_top = float(np.clip(cy-new_height/2, 0., max(0., size[1]-new_height)))
    return new_left, new_top, new_width, new_height


def metrics(rows):
    total = len(rows)
    correct = sum(int(row["correct"]) for row in rows)
    car = [row for row in rows if row["label"] == 1]
    truck = [row for row in rows if row["label"] == 9]
    binary = sum(int(row["prediction"] in (1, 9)) for row in rows)
    binary_correct = sum(int(row["label"] == row["prediction"]) and row["prediction"] in (1, 9) for row in rows)
    other = [row for row in rows if row["prediction"] not in (1, 9)]
    return dict(targets=total, covered=total, correct=correct, accuracy=correct/total if total else None,
        car_targets=len(car), car_correct=sum(int(row["correct"]) for row in car),
        truck_targets=len(truck), truck_correct=sum(int(row["correct"]) for row in truck),
        car_as_truck=sum(int(row["label"] == 1 and row["prediction"] == 9) for row in rows),
        truck_as_car=sum(int(row["label"] == 9 and row["prediction"] == 1) for row in rows),
        other_eight=len(other), other_eight_rate=len(other)/total if total else None,
        cat=sum(int(row["prediction"] == 3) for row in rows), cat_rate=sum(int(row["prediction"] == 3) for row in rows)/total if total else None,
        frog=sum(int(row["prediction"] == 6) for row in rows), frog_rate=sum(int(row["prediction"] == 6) for row in rows)/total if total else None,
        cat_or_frog=sum(int(row["prediction"] in (3, 6)) for row in rows),
        cat_or_frog_rate=sum(int(row["prediction"] in (3, 6)) for row in rows)/total if total else None,
        car_truck_binary_correct=binary_correct, car_truck_binary_total=binary,
        car_truck_binary_accuracy=binary_correct/binary if binary else None,
        always_car_correct=len(car), always_car_accuracy=len(car)/total if total else None)


def prepare():
    frames = dev_frames()
    assert len(frames) == 152
    targets = read_csv(DEV_TARGETS)
    assert len(targets) == 182
    candidates = grouped(read_csv(DEV_CANDIDATES), "frame_id")
    residuals = [row for row in read_csv(HERE / "train_detection_targets.csv") if int(row["matched_iou_050"])]
    assert len(residuals) > 0
    rgb = {view: [] for view in VIEWS}
    rows = []
    targets_by_photo = {(row["source"], row["photo"]): [] for row in targets}
    for row in targets:
        targets_by_photo[(row["source"], row["photo"])].append(row)
    with tarfile.open("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar", "r") as tar:
        # All 1,100 day-4 payload copies were verified present. Do not scan the
        # cloud tar merely to build an index that the cached path does not need.
        members = {}
        for number, frame in enumerate(frames, 1):
            photo = photo_open(frame, members, tar)
            frame_targets = targets_by_photo[(frame["source"], frame["photo"])]
            for target in frame_targets:
                manual = box_xywh(target)
                view_rgb, geometry = direct_training_view(photo, manual)
                rgb["manual_pixel_training"].append(np.asarray(view_rgb, dtype=np.uint8))
                base = dict(target_id=target["target_id"], frame_id=target["frame_id"], source=target["source"],
                    date=target["date"], photo=target["photo"], label=int(target["label"]),
                    class_name=target["class_name"], image_width=photo.width, image_height=photo.height,
                    manual_left=manual[0], manual_top=manual[1], manual_width=manual[2], manual_height=manual[3],
                    **{f"manual_{key}": value for key, value in geometry.items()})
                frame_candidates = candidates[target["frame_id"]]
                ious = [iou_xywh((float(c["left_px"]), float(c["top_px"]), float(c["width_px"]), float(c["height_px"])), manual)
                        for c in frame_candidates]
                best = int(np.argmax(ious)) if ious else -1
                candidate = frame_candidates[best] if best >= 0 else None
                matched = candidate is not None and ious[best] >= IOU_THRESHOLD
                base.update(best_candidate_index=best if candidate else -1,
                    best_candidate_iou=ious[best] if candidate else 0.,
                    best_candidate_confidence=float(candidate["confidence"]) if candidate else 0.,
                    detector_matched_available=int(matched),
                    detector_auto_available=int(int(target["selected"])),
                    archived_selected=int(target["selected"]),
                    archived_selected_and_correct=int(target["selected_and_correct"]),
                    archived_prediction=int(target["prediction"]))
                if candidate:
                    norm = tuple(float(candidate[key]) for key in ("cx", "cy", "w", "h"))
                    detected = (float(candidate["left_px"]), float(candidate["top_px"]),
                                float(candidate["width_px"]), float(candidate["height_px"]))
                    base.update(detected_left=detected[0], detected_top=detected[1],
                        detected_width=detected[2], detected_height=detected[3],
                        detected_cx_norm=norm[0], detected_cy_norm=norm[1],
                        detected_w_norm=norm[2], detected_h_norm=norm[3],
                        center_dx_px=detected[0]+detected[2]/2-(manual[0]+manual[2]/2),
                        center_dy_px=detected[1]+detected[3]/2-(manual[1]+manual[3]/2),
                        width_ratio=detected[2]/manual[2], height_ratio=detected[3]/manual[3])
                    if matched:
                        rgb["detector_matched"].append(np.asarray(detector_view(photo, norm, float(candidate["confidence"])), dtype=np.uint8))
                if int(target["selected"]):
                    formal = next(c for c in frame_candidates if int(c["is_formal_choice"]))
                    norm = tuple(float(formal[key]) for key in ("cx", "cy", "w", "h"))
                    rgb["detector_auto"].append(np.asarray(detector_view(photo, norm, float(formal["confidence"])), dtype=np.uint8))
                    assert iou_xywh((float(formal["left_px"]), float(formal["top_px"]),
                                     float(formal["width_px"]), float(formal["height_px"])), manual) >= IOU_THRESHOLD
                digest = hashlib.sha256(target["target_id"].encode()).digest()
                source_index = int.from_bytes(digest[:4], "little") % len(residuals)
                source = residuals[source_index]
                residual = tuple(float(source[key]) for key in ("center_dx_over_gt_width", "center_dy_over_gt_height",
                                                                  "log_width_ratio", "log_height_ratio"))
                perturbed = perturb_box(manual, photo.size, residual)
                rgb["perturbed_train_error"].append(np.asarray(direct_training_view(photo, perturbed)[0], dtype=np.uint8))
                base.update(perturbation_source_target=source["target_id"], perturbation_source_iou=source["iou"],
                    perturbation_dx_over_gt_width=residual[0], perturbation_dy_over_gt_height=residual[1],
                    perturbation_log_width_ratio=residual[2], perturbation_log_height_ratio=residual[3],
                    perturbed_left=perturbed[0], perturbed_top=perturbed[1],
                    perturbed_width=perturbed[2], perturbed_height=perturbed[3])
                rows.append(base)
            if number % 40 == 0 or number == 1:
                print(f"prepared {number}/{len(frames)} original development photos", flush=True)
    assert len(rows) == 182
    counts = {view: len(images) for view, images in rgb.items()}
    np.savez_compressed(HERE / "crop_rgb.npz", **{view: np.asarray(images, dtype=np.uint8) for view, images in rgb.items()})
    write_csv(HERE / "crop_inputs.csv", rows)
    write_json(HERE / "crop_preparation.json", dict(frames=len(frames), targets=len(rows), view_counts=counts,
        detector_sha256=sha256(DETECTOR), detector_candidates_sha256=sha256(DEV_CANDIDATES),
        source_targets_sha256=sha256(DEV_TARGETS),
        manual_view="direct_training_view: day-5/day-6 pixel_training_1p24 from original pixels.",
        detector_matched="Offline association to the highest-IoU actual epoch-2 candidate with IoU >= 0.50. Then aerial_detail consumes only that candidate and its real confidence. Truth is not used by crop or classifier.",
        detector_auto="Only epoch-2 formal single choice with selected=1. No manual-box-based fallback or replacement.",
        perturbed="Offline simulation: one joint residual tuple sampled deterministically from measured TRAIN matched errors and applied to the manual box. Never used by automatic selection.",
        quantization="Unchanged run_experiment.classify_frame: area_pixels to 12x12 then quantized_pixels."))
    return rows, counts


def score():
    inputs = read_csv(HERE / "crop_inputs.csv")
    saved = np.load(HERE / "crop_rgb.npz", allow_pickle=False)
    output = []
    saved_scores = {}
    from eval_cifar_flip import image_reference
    for model in MODELS:
        model_path = BASE if model == "formal" else ORDINARY if model == "ordinary" else HERE / "perturbed"
        reference = image_reference(model_path, True)[1]
        for view in VIEWS:
            images = saved[view]
            eligible = [row for row in inputs if view == "manual_pixel_training" or
                        view == "perturbed_train_error" or int(row[f"{view}_available"])]
            assert len(eligible) == len(images)
            pixels, scores = classify(images, reference)
            predictions = scores.argmax(axis=1)
            saved_scores[f"{model}_{view}_scores"] = scores
            saved_scores[f"{model}_{view}_predictions"] = predictions
            saved_scores[f"{model}_{view}_target_ids"] = np.asarray([r["target_id"] for r in eligible])
            for row, pixel, score, prediction in zip(eligible, pixels, scores, predictions):
                label = int(row["label"])
                record = dict(model=model, view=view, **{key: row[key] for key in (
                    "target_id", "frame_id", "source", "date", "photo", "class_name")},
                    label=label, prediction=int(prediction), predicted_class_name=CLASSES[prediction],
                    correct=int(prediction == label),
                    int8_sha256=hashlib.sha256(pixel.tobytes()).hexdigest(),
                    rgb_sha256=hashlib.sha256(images[eligible.index(row)].tobytes()).hexdigest())
                record.update({f"score_{name}": int(value) for name, value in zip(CLASSES, score)})
                output.append(record)
            print(model, view, sum(int(p == int(r["label"])) for p, r in zip(predictions, eligible)), "/", len(eligible), flush=True)
    write_csv(HERE / "predictions.csv", output)
    np.savez_compressed(HERE / "integer_scores.npz", **saved_scores)
    return output


def summarize(rows):
    for row in rows:
        row["label"] = int(row["label"])
        row["prediction"] = int(row["prediction"])
        row["correct"] = int(row["correct"])
    grouped_rows = grouped(rows, "view")
    summary = {}
    for view, view_rows in grouped_rows.items():
        summary[view] = {}
        for model in MODELS:
            subset = [row for row in view_rows if row["model"] == model]
            item = metrics(subset)
            item["by_source"] = {source: metrics(group) for source, group in grouped(subset, "source").items()}
            item["by_class"] = {name: metrics(group) for name, group in grouped(subset, "class_name").items()}
            item["prediction_counts"] = dict(Counter(row["predicted_class_name"] for row in subset))
            summary[view][model] = item
    paired = []
    for model in MODELS:
        maps = {view: {row["target_id"]: row for row in rows if row["model"] == model and row["view"] == view}
                for view in ("manual_pixel_training", "detector_matched", "detector_auto", "perturbed_train_error")}
        for first, second in (("manual_pixel_training", "detector_matched"),
                              ("manual_pixel_training", "detector_auto"),
                              ("manual_pixel_training", "perturbed_train_error"),
                              ("detector_matched", "perturbed_train_error")):
            first_map, second_map = maps[first], maps[second]
            for target_id in sorted(first_map.keys() & second_map.keys()):
                a, b = first_map[target_id], second_map[target_id]
                paired.append(dict(model=model, first=first, second=second, target_id=target_id,
                    frame_id=a["frame_id"], source=a["source"], class_name=a["class_name"],
                    first_prediction=a["predicted_class_name"], second_prediction=b["predicted_class_name"],
                    first_correct=int(a["correct"]), second_correct=int(b["correct"]),
                    newly_correct=int(b["correct"] and not a["correct"]),
                    lost_correct=int(a["correct"] and not b["correct"])))
    write_csv(HERE / "paired_changes.csv", paired)
    comparisons = {}
    for key, group in grouped(paired, "model").items():
        comparisons[key] = {}
        pair_groups = {}
        for item in group:
            pair_groups.setdefault(f"{item['first']}__{item['second']}", []).append(item)
        for pair, items in pair_groups.items():
            comparisons[key][pair] = dict(targets=len(items),
                both_correct=sum(int(r["first_correct"] and r["second_correct"]) for r in items),
                first_only=sum(int(r["first_correct"] and not r["second_correct"]) for r in items),
                second_only=sum(int(r["second_correct"] and not r["first_correct"]) for r in items),
                both_wrong=sum(int(not r["first_correct"] and not r["second_correct"]) for r in items),
                newly_correct_ids=[r["target_id"] for r in items if int(r["newly_correct"])],
                lost_correct_ids=[r["target_id"] for r in items if int(r["lost_correct"])])
    archived = read_csv(DEV_TARGETS)
    auto_check = {}
    for model in MODELS:
        predicted = {row["target_id"]: row for row in rows if row["model"] == model and row["view"] == "detector_auto"}
        mismatches = [row["target_id"] for row in archived if int(row["selected"]) and
                      int(predicted[row["target_id"]]["prediction"]) != int(row["prediction"])]
        auto_check[model] = dict(selected=len(predicted),
            selected_and_correct=sum(int(row["correct"]) for row in predicted.values()),
            prediction_mismatches_vs_epoch2_archive=mismatches if model == "formal" else None)
    result = dict(models=MODELS, views=VIEWS, metrics=summary, comparisons=comparisons,
        automatic_pipeline_check=auto_check,
        references=dict(always_car="Predict automobile for every target; correctness is the number of true cars.",
            car_truck_binary="Among targets whose top-1 is car or truck, count true car/truck matches. Denominator excludes other-eight outputs.",
            manual_pixel_training="Offline correct-box reference, not an automatic selection result.",
            detector_matched="Offline oracle association to real detections; upper-bound crop comparison, not pipeline selection.",
            detector_auto="Actual formal epoch-2 selected targets only; selected=78 is the denominator.",
            perturbed_train_error="Training-distribution simulation only; validation automatic selection never consumes this view."),
        model_hashes={model: dict(cifar_int8=sha256((BASE if model == "formal" else ORDINARY if model == "ordinary" else HERE/"perturbed")/"cifar_int8.h"),
                                  head=sha256((BASE if model == "formal" else ORDINARY if model == "ordinary" else HERE/"perturbed")/"cifar_quadrants.npz"))
                      for model in MODELS})
    write_json(HERE / "summary.json", result)
    flat = []
    for view in VIEWS:
        for model in MODELS:
            item = summary[view][model]
            flat.append(dict(view=view, model=model, **{key: value for key, value in item.items()
                                                       if not isinstance(value, dict)}))
    write_csv(HERE / "metrics.csv", flat)
    confusion = []
    # Keep a long-form confusion table so every non-car/truck output is inspectable.
    counts = Counter((row["view"], row["model"], int(row["label"]), int(row["prediction"])) for row in rows)
    for (view, model, label, prediction), count in sorted(counts.items()):
        confusion.append(dict(view=view, model=model, true_label=label, true_class=CLASSES[label],
                              prediction=prediction, predicted_class=CLASSES[prediction], count=count))
    write_csv(HERE / "confusion_counts.csv", confusion)
    inputs = read_csv(HERE / "crop_inputs.csv")
    common_ids = {row["target_id"] for row in inputs if int(row["detector_matched_available"])}
    threeway = []
    for view in ("manual_pixel_training", "detector_matched", "perturbed_train_error"):
        for model in MODELS:
            subset = [row for row in rows if row["view"] == view and row["model"] == model and row["target_id"] in common_ids]
            threeway.append(dict(view=view, model=model, **metrics(subset)))
    write_csv(HERE / "threeway_metrics.csv", threeway)
    result["threeway_common"] = dict(targets=len(common_ids),
        metrics={view: {model: next(item for item in threeway if item["view"] == view and item["model"] == model)
                        for model in MODELS} for view in ("manual_pixel_training", "detector_matched", "perturbed_train_error")})
    write_json(HERE / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "score", "summarize"), default="all")
    args = parser.parse_args()
    if args.stage in ("all", "prepare"):
        prepare()
    if args.stage in ("all", "score"):
        score()
    if args.stage in ("all", "summarize"):
        result = summarize(read_csv(HERE / "predictions.csv"))
        for view in VIEWS:
            print(view, {model: (result["metrics"][view][model]["covered"], result["metrics"][view][model]["correct"],
                                 result["metrics"][view][model]["other_eight"], result["metrics"][view][model]["car_truck_binary_correct"])
                         for model in MODELS}, flush=True)


if __name__ == "__main__":
    main()
