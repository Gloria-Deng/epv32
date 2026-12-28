#!/usr/bin/env python3
"""Host evaluation of one to three road objects on the frozen NAT2021 frames."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
UAV = HERE.parents[1] / "day14_uav_samples"
ROOT = UAV.parents[3]
WORKSPACE = UAV.parents[4]
SCORING = UAV.parent / "day14_road_scoring"
LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(SCORING)]
from eval_cifar_flip import CLASSES, image_reference
from road_decision import decide_road
from road_preparation import RoadPreparation, deduplicate_candidate_indices
from score_road import assign_unique

CONFIGS = {
    "production_night": ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected",
    "normal_aerial": ROOT / "03_实验与结果/results/bench/image_aerial_vehicle_20261205/weights/small_ordinary_plain",
}
CLASS_IDS = {"car": 1, "truck": 9}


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


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def iou(box, truth):
    x1, y1, width, height = box
    a1, b1, a2, b2 = (float(truth[key]) for key in ("x1", "y1", "x2", "y2"))
    intersection = max(0., min(x1 + width, a2) - max(x1, a1)) * max(0., min(y1 + height, b2) - max(y1, b1))
    union = width * height + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union > 0 else 0.


def box_row(box):
    return dict(zip(("left", "top", "width", "height"), map(float, box)))


def candidate_records(selection, boxes):
    return [{"box": tuple(map(float, view_box)), "normalized": tuple(map(float, box)),
             "confidence": float(confidence), "raw_index": index}
            for index, (box, view_box, confidence) in enumerate(zip(
                boxes, selection["candidate_pixels"], selection["candidate_confidence"], strict=True))]


def classify(reference, pixels):
    scores = reference(pixels[None])[0].astype(np.int16)
    prediction = int(scores.argmax())
    return scores, prediction


def object_record(config, frame, source, object_index, candidate, pixels, scores, prediction, local_tile=""):
    selection = {"found": candidate is not None,
                 "chosen": (*candidate["normalized"], candidate["confidence"]) if candidate else (.5, .5, 1., 1., 0.),
                 "chosen_pixels": candidate["box"] if candidate else (0., 0., 0., 0.)}
    road = decide_road(selection, prediction)
    row = {
        "config": config, "image_id": frame["image_id"], "official_sequence_id": frame["official_sequence_id"],
        "frame_number": frame["frame_number"], "vehicle_status": frame["vehicle_status"],
        "source": source, "local_tile": local_tile, "object_index": object_index,
        "raw_candidate_index": candidate["raw_index"] if candidate else "",
        "confidence": candidate["confidence"] if candidate else 0.,
        "is_fallback": int(candidate is None), "prediction": prediction,
        "predicted_class_name": CLASSES[prediction], "reported_vehicle": int(road["report_vehicle"]),
        "road_status": road["status"], "pixels_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
    }
    row.update(box_row(candidate["box"] if candidate else (0., 0., 0., 0.)))
    return row


def match_outputs(outputs, truths):
    detections = [{"output_id": str(index), "box": (row["left"], row["top"],
                                                    row["left"] + row["width"], row["top"] + row["height"])}
                  for index, row in enumerate(outputs)]
    values = [[iou((row["left"], row["top"], row["width"], row["height"]), truth) for truth in truths]
              for row in outputs]
    assignments = assign_unique(detections, truths, iou_values=values)
    by_id = {truth["annotation_id"]: truth for truth in truths}
    result = {}
    for assignment in assignments:
        truth = by_id[assignment["annotation_id"]]
        output = outputs[int(assignment["output_id"])]
        result[truth["annotation_id"]] = {
            "selected": 1, "selected_and_correct": int(CLASS_IDS.get(truth["evaluation_class"]) == output["prediction"]),
            "output_id": assignment["output_id"], "iou": assignment["iou"],
        }
    return result


def percentile(values, fraction):
    return float(np.percentile(values, fraction)) if values else 0.


def local_search(preparation, stream, detector):
    """Four overlapping 560x360-pixel views, only after zero raw candidates."""
    started = perf_counter()
    width, height = Image.open(stream).size
    stream.seek(0)
    with preparation.image_cache.open(stream) as image:
        ordinary = preparation.image_cache.ordinary_pixels(image)
        # The normal 0.76 search region is about 973x547 on these 1280x720 photos.
        # Each tile is 560x360 before the locator's fixed 416x416 resize.
        views = [(154 / width, 86 / height, 714 / width, 446 / height),
                 (566 / width, 86 / height, 1126 / width, 446 / height),
                 (154 / width, 274 / height, 714 / width, 634 / height),
                 (566 / width, 274 / height, 1126 / width, 634 / height)]
        boxes, confidence, tiles = [], [], []
        for tile, view in enumerate(views):
            found, scores = detector.vehicle_boxes(image, view, input_cache=preparation.image_cache)
            for box, score in zip(found, scores):
                boxes.append(box)
                confidence.append(score)
                tiles.append(tile)
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        confidence = np.asarray(confidence, dtype=float)
        ranked = deduplicate_candidate_indices(boxes, confidence)[:3]
        located = perf_counter()
        from vehicle_locator import square_view_pixels

        records, crops = [], []
        for index in ranked:
            normalized = tuple(map(float, boxes[index]))
            x0, y0, x1, y1 = square_view_pixels(
                (width, height), (normalized[0] - normalized[2] / 2, normalized[1] - normalized[3] / 2,
                                  normalized[0] + normalized[2] / 2, normalized[1] + normalized[3] / 2))
            box = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
            records.append({"box": box, "normalized": normalized, "confidence": float(confidence[index]),
                            "raw_index": int(index), "local_tile": tiles[index]})
            crops.append(preparation._aerial_detail(image, (*normalized, float(confidence[index])),
                                                     .20, ordinary=ordinary))
        cropped = perf_counter()
    return records, crops, {"local_search_ms": (located - started) * 1000,
                            "local_crop_ms": (cropped - located) * 1000,
                            "local_locator_forwards": len(views)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--no-local-search", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_csv(UAV / "frames.csv")
    annotations = read_csv(UAV / "annotations.csv")
    archived_path = args.workspace / "03_开发复现/第14天航拍样本_20261208/box_proposals.csv"
    archived = read_csv(archived_path) if archived_path.is_file() else []
    previous = {(row["config"], row["image_id"]): row
                for row in read_csv(UAV / "evaluation_host/per_image.csv")}
    truths = defaultdict(list)
    for truth in annotations:
        truths[truth["image_id"]].append(truth)
    archived_by_frame = defaultdict(list)
    for row in archived:
        archived_by_frame[row["frame"]].append(row)
    references = {name: image_reference(path, True) for name, path in CONFIGS.items()}
    preparations = {name: RoadPreparation("aerial", locator_model=LOCATOR, max_objects=3)
                    for name in CONFIGS}
    local_detector = preparations["production_night"].detector
    compatibility = {"default_api": "unchanged", "archived_raw_candidates": [], "previous_single_results": []}
    raw_rows, image_rows, object_rows, target_rows = [], [], [], []
    summary_configs = {}

    for frame_index, frame in enumerate(frames, 1):
        path = (args.data_root / Path(frame["local_image"]).name if args.data_root
                else args.workspace / frame["local_image"])
        if not path.is_file():
            raise FileNotFoundError(path)
        image_id = frame["image_id"]
        encoded = path.read_bytes()
        fresh_raw = None
        local = None
        for config, preparation in preparations.items():
            size, reference = references[config]
            started = perf_counter()
            with path.open("rb") as stream:
                legacy_pixels, _ = preparation.prepare(stream, size)
            legacy_scores, legacy_prediction = classify(reference, legacy_pixels)
            legacy_elapsed = (perf_counter() - started) * 1000
            legacy_selection = preparation.last_selection
            legacy_record = {"config": config, "image_id": image_id,
                             "selection_equal_archived": True, "scores_equal_archived": True}
            old = previous[(config, image_id)]
            for key, archived_key in (("chosen_left", "chosen_left"), ("chosen_top", "chosen_top"),
                                      ("chosen_width", "chosen_width"), ("chosen_height", "chosen_height"),
                                      ("chosen_confidence", "chosen_confidence")):
                legacy_record["selection_equal_archived"] &= bool(np.isclose(
                    legacy_selection["chosen_pixels"][("chosen_left", "chosen_top", "chosen_width", "chosen_height").index(key)]
                    if key != "chosen_confidence" else legacy_selection["chosen"][4], float(old[archived_key])))
            legacy_record["selection_equal_archived"] &= int(legacy_selection["found"]) == int(old["locator_found"])
            legacy_record["scores_equal_archived"] &= legacy_prediction == int(old["prediction"])
            legacy_record["scores_equal_archived"] &= all(int(value) == int(old[f"score_{name}"])
                                                           for name, value in zip(CLASSES, legacy_scores))
            # Repeating the same bytes uses the decoded-image and locator-input caches.
            with path.open("rb") as stream:
                single_objects = RoadPreparation("aerial", locator_model=LOCATOR, max_objects=1,
                                                 use_image_cache=False).prepare_objects(stream, size)
            single = single_objects[0]
            single_scores, single_prediction = classify(reference, single["pixels"])
            legacy_record["prepare_objects_max1_pixels_equal"] = bool(np.array_equal(single["pixels"], legacy_pixels))
            legacy_record["prepare_objects_max1_scores_equal"] = bool(np.array_equal(single_scores, legacy_scores))
            compatibility["previous_single_results"].append(legacy_record)

            multi_started = perf_counter()
            with path.open("rb") as stream:
                objects = preparation.prepare_objects(stream, size)
            prepare_ms = preparation.last_timings["prepare_ms"]
            selection = preparation.last_selection
            candidates = candidate_records(selection, preparation._captured_boxes)
            ranked = deduplicate_candidate_indices(
                np.asarray([row["normalized"] for row in candidates]).reshape(-1, 4),
                [row["confidence"] for row in candidates])
            if fresh_raw is None:
                fresh_raw = candidates
                for candidate in candidates:
                    raw_rows.append({"image_id": image_id, "raw_candidate_index": candidate["raw_index"],
                                     **box_row(candidate["box"]), "confidence": candidate["confidence"]})
                expected = archived_by_frame.get(path.name, [])
                present = path.name in archived_by_frame
                compatibility["archived_raw_candidates"].append({
                    "image_id": image_id, "archived_present": present,
                    "fresh_count": len(candidates), "archived_count": len(expected),
                    "count_equal": not present or len(candidates) == len(expected),
                    "boxes_equal": not present or (len(candidates) == len(expected) and all(
                        np.allclose(candidate["box"], tuple(float(row[key]) for key in ("left", "top", "width", "height")))
                        and np.isclose(candidate["confidence"], float(row["confidence"]))
                        for candidate, row in zip(candidates, expected, strict=True)))})
            base_outputs = []
            for output in objects:
                scores, prediction = classify(reference, output["pixels"])
                record = object_record(config, frame, "base", output["selection"]["object_index"],
                                       None if output["selection"]["is_fallback"] else candidates[
                                           output["selection"]["chosen_candidate_index"]],
                                       output["pixels"], scores, prediction)
                base_outputs.append(record)
            object_rows.extend(base_outputs)

            local_outputs = []
            local_timing = {"local_search_ms": 0., "local_crop_ms": 0., "local_locator_forwards": 0}
            triggered = False
            if not args.no_local_search and not candidates:
                triggered = True
                if local is None:
                    with path.open("rb") as stream:
                        local = local_search(preparation, stream, local_detector)
                local_candidates, local_crops, local_timing = local
                for index, (candidate, crop) in enumerate(zip(local_candidates, local_crops, strict=True)):
                    rgb = crop.transpose(2, 0, 1)[None]
                    from cifar_pixels import area_pixels, quantized_pixels
                    pixels = quantized_pixels(area_pixels(rgb, size))[0].transpose(1, 2, 0)
                    scores, prediction = classify(reference, pixels)
                    local_outputs.append(object_record(config, frame, "local_search", index, candidate,
                                                       pixels, scores, prediction, candidate["local_tile"]))
                object_rows.extend(local_outputs)

            frame_truths = truths[image_id]
            qualified_raw_covered = {truth["annotation_id"] for truth in frame_truths if any(
                candidate["confidence"] >= .20 and iou(candidate["box"], truth) >= .50 for candidate in candidates)}
            raw_candidate_covered = {truth["annotation_id"] for truth in frame_truths if any(
                candidate["confidence"] >= .10 and iou(candidate["box"], truth) >= .50 for candidate in candidates)}
            top_covered = {}
            top_matches = {}
            for count in (1, 2, 3):
                chosen = [candidates[index] for index in ranked[:count]]
                top_covered[count] = {truth["annotation_id"] for truth in frame_truths if any(
                    iou(candidate["box"], truth) >= .50 for candidate in chosen)}
                outputs = [{"box": candidate["box"]} for candidate in chosen]
                detections = [{"output_id": str(index), "box": (row["box"][0], row["box"][1],
                                                                  row["box"][0] + row["box"][2], row["box"][1] + row["box"][3])}
                              for index, row in enumerate(outputs)]
                values = [[iou(row["box"], truth) for truth in frame_truths] for row in outputs]
                top_matches[count] = {item["annotation_id"] for item in assign_unique(detections, frame_truths, iou_values=values)}
            legacy_output = [{"left": legacy_selection["chosen_pixels"][0],
                              "top": legacy_selection["chosen_pixels"][1],
                              "width": legacy_selection["chosen_pixels"][2],
                              "height": legacy_selection["chosen_pixels"][3],
                              "prediction": legacy_prediction}]
            legacy_matches = match_outputs(legacy_output, frame_truths)
            base_matches = match_outputs(base_outputs, frame_truths)
            local_matches = match_outputs(local_outputs, frame_truths)
            combined_matches = match_outputs(base_outputs + local_outputs, frame_truths)
            image_row = {
                "config": config, "image_id": image_id, "official_sequence_id": frame["official_sequence_id"],
                "frame_number": frame["frame_number"], "vehicle_status": frame["vehicle_status"],
                "annotation_count": len(frame_truths), "raw_candidate_count": len(candidates),
                "raw_qualified_count": sum(candidate["confidence"] >= .20 for candidate in candidates),
                "deduplicated_count": len(ranked), "qualified_raw_covered_count": len(qualified_raw_covered),
                "raw_candidate_covered_count": len(raw_candidate_covered),
                "legacy_selected_count": len(legacy_matches), "legacy_correct_count": sum(
                    match["selected_and_correct"] for match in legacy_matches.values()),
                "top1_covered_count": len(top_covered[1]), "top2_covered_count": len(top_covered[2]),
                "top3_covered_count": len(top_covered[3]), "base_output_count": len(base_outputs),
                "base_selected_count": len(base_matches), "base_correct_count": sum(
                    match["selected_and_correct"] for match in base_matches.values()),
                "local_search_triggered": int(triggered), "local_candidate_count": len(local_outputs),
                "local_selected_count": len(local_matches), "local_correct_count": sum(
                    match["selected_and_correct"] for match in local_matches.values()),
                "combined_selected_count": len(combined_matches), "combined_correct_count": sum(
                    match["selected_and_correct"] for match in combined_matches.values()),
                "base_no_vehicle_report": int(frame["vehicle_status"] == "no_vehicle" and any(
                    row["reported_vehicle"] for row in base_outputs)),
                "local_no_vehicle_report": int(frame["vehicle_status"] == "no_vehicle" and any(
                    row["reported_vehicle"] for row in local_outputs)),
                "combined_no_vehicle_report": int(frame["vehicle_status"] == "no_vehicle" and any(
                    row["reported_vehicle"] for row in base_outputs + local_outputs)),
                "additional_no_vehicle_report": int(frame["vehicle_status"] == "no_vehicle"
                    and not any(row["reported_vehicle"] for row in base_outputs)
                    and any(row["reported_vehicle"] for row in local_outputs)),
                "classification_calls": len(base_outputs) + len(local_outputs),
                "legacy_classification_calls": 1, "legacy_prepare_and_classify_ms": legacy_elapsed,
                "multi_prepare_ms": prepare_ms, "multi_request_ms": (perf_counter() - multi_started) * 1000,
                **local_timing,
            }
            image_rows.append(image_row)
            for truth in frame_truths:
                target_id = truth["annotation_id"]
                base = base_matches.get(target_id, {})
                local_match = local_matches.get(target_id, {})
                combined = combined_matches.get(target_id, {})
                target_rows.append({
                    "config": config, "image_id": image_id, "official_sequence_id": frame["official_sequence_id"],
                    "annotation_id": target_id, "evaluation_class": truth["evaluation_class"],
                    "qualified_raw_covered": int(target_id in qualified_raw_covered),
                    "raw_candidate_covered": int(target_id in raw_candidate_covered),
                    **{f"top{count}_covered": int(target_id in top_covered[count]) for count in (1, 2, 3)},
                    "base_selected": base.get("selected", 0), "base_selected_and_correct": base.get("selected_and_correct", 0),
                    "base_output_id": base.get("output_id", -1), "base_iou": base.get("iou", 0.),
                    "local_selected": local_match.get("selected", 0),
                    "local_selected_and_correct": local_match.get("selected_and_correct", 0),
                    "local_output_id": local_match.get("output_id", ""), "local_iou": local_match.get("iou", 0.),
                    "combined_selected": combined.get("selected", 0),
                    "combined_selected_and_correct": combined.get("selected_and_correct", 0),
                    "combined_output_id": combined.get("output_id", ""), "combined_iou": combined.get("iou", 0.),
                })
            print(f"{frame_index}/{len(frames)} {image_id} {config}: raw={len(candidates)} "
                  f"dedup={len(ranked)} outputs={len(base_outputs)}+{len(local_outputs)}", flush=True)

    for config in CONFIGS:
        images = [row for row in image_rows if row["config"] == config]
        targets = [row for row in target_rows if row["config"] == config]
        positives = [row for row in images if row["vehicle_status"] == "vehicle"]
        negatives = [row for row in images if row["vehicle_status"] == "no_vehicle"]
        summary_configs[config] = {
            "classifier": str(CONFIGS[config]), "images": len(images), "vehicle_images": len(positives),
            "no_vehicle_images": len(negatives), "vehicle_targets": len(targets),
            "qualified_raw_covered_targets": sum(row["qualified_raw_covered"] for row in targets),
            "raw_candidate_covered_targets": sum(row["raw_candidate_covered"] for row in targets),
            "legacy_selected_targets": sum(row["legacy_selected_count"] for row in images),
            "legacy_correct_targets": sum(row["legacy_correct_count"] for row in images),
            **{f"top{count}_covered_targets": sum(row[f"top{count}_covered"] for row in targets) for count in (1, 2, 3)},
            **{f"top{count}_correct_targets": sum(row["base_selected_and_correct"] for row in targets
                                                   if int(row["base_output_id"]) < count) for count in (1, 2, 3)},
            "top3_selected_targets": sum(row["base_selected"] for row in targets),
            "top3_correct_targets": sum(row["base_selected_and_correct"] for row in targets),
            "vehicle_images_with_at_least_one_correct_top3": sum(row["base_correct_count"] > 0 for row in positives),
            "local_search_triggered_frames": sum(row["local_search_triggered"] for row in images),
            "local_search_new_correct_targets": sum(row["local_selected_and_correct"] for row in targets),
            "local_search_no_vehicle_reported_frames": sum(row["local_no_vehicle_report"] for row in negatives),
            "base_no_vehicle_reported_frames": sum(row["base_no_vehicle_report"] for row in negatives),
            "combined_no_vehicle_reported_frames": sum(row["combined_no_vehicle_report"] for row in negatives),
            "additional_no_vehicle_reported_frames": sum(row["additional_no_vehicle_report"] for row in negatives),
            "classification_calls": sum(row["classification_calls"] for row in images),
            "mean_classification_calls_per_frame": sum(row["classification_calls"] for row in images) / len(images),
            "max_classification_calls_per_frame": max(row["classification_calls"] for row in images),
            "multi_prepare_ms_median": percentile([row["multi_prepare_ms"] for row in images], 50),
            "multi_prepare_ms_p95": percentile([row["multi_prepare_ms"] for row in images], 95),
            "multi_request_ms_median": percentile([row["multi_request_ms"] for row in images], 50),
            "multi_request_ms_p95": percentile([row["multi_request_ms"] for row in images], 95),
            "local_search_ms_total": sum(row["local_search_ms"] for row in images),
            "local_search_ms_median_triggered": percentile(
                [row["local_search_ms"] for row in images if row["local_search_triggered"]], 50),
            "local_search_forwards_total": sum(row["local_locator_forwards"] for row in images),
        }
    summary = {
        "evaluation_method": "host_reference", "frames": len(frames), "sequences": len({row["official_sequence_id"] for row in frames}),
        "manual_vehicle_boxes": len(annotations), "max_objects": 3, "locator": str(LOCATOR),
        "locator_sha256": hashlib.sha256(LOCATOR.read_bytes()).hexdigest(),
        "candidate_threshold": .20, "same_vehicle_iou": .50, "assignment": "one-to-one maximum IoU, IoU >= 0.50",
        "coordinate_convention": "Metrics use the existing candidate_pixels coordinates of the 0.76 square locator view, matching archived proposals and road scoring. The locator uses ImageOps.fit to 416x416, so normalized boxes are not multiplied directly by original-image width and height.",
        "raw_candidate_confidence": .10, "qualified_candidate_confidence": .20,
        "local_search": {"enabled": not args.no_local_search, "trigger": "zero raw candidates from the normal 0.76 locator pass",
                         "tiles": 4, "tile_pixels": [560, 360], "max_outputs": 3,
                         "note": "Local-search gains are additional search results, not an improved base locator."},
        "configs": summary_configs,
        "compatibility_all_passed": all(
            row["selection_equal_archived"] and row["scores_equal_archived"] and row["prepare_objects_max1_pixels_equal"]
            and row["prepare_objects_max1_scores_equal"] for row in compatibility["previous_single_results"])
            and all(row["count_equal"] and row["boxes_equal"] for row in compatibility["archived_raw_candidates"]),
    }
    write_csv(args.out / "raw_candidates.csv", raw_rows)
    write_csv(args.out / "per_image.csv", image_rows)
    write_csv(args.out / "per_object.csv", object_rows)
    write_csv(args.out / "per_target.csv", target_rows)
    write_json(args.out / "compatibility.json", compatibility)
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["compatibility_all_passed"]:
        raise SystemExit("Compatibility check failed; inspect compatibility.json")


if __name__ == "__main__":
    main()
