#!/usr/bin/env python3
"""Compare final single-box rules on the corrected epoch-2 locator outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY1 = BENCH / "night_road_next10/day1_data_split"
DAY2 = BENCH / "night_road_next10/day2_loss_analysis"
DAY6 = BENCH / "night_road_next10/day6_int8_candidate/ordinary"
BASE_CLASSIFIER = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
EPOCH2 = ROOT.parent / "03_开发复现/道路检测类别修正_20261207/epoch2/evaluation"
INDEPENDENT = BENCH / "road_followup_independent_20261206"
MIO_TAR = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")
TEMP_MIO = Path("E:/codexproject/road_selection_20261207/mio")
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(BENCH / "image_vehicle_locator_20261205"),
                str(DAY2), str(BENCH / "road333_search_scale_20261206")]
from analyze_losses import grouped, owner
from aerial_crop import aerial_detail
from cifar_pixels import area_pixels, quantized_pixels
from eval_cifar_flip import CLASSES, image_reference
from run_experiment import iou_xywh
from vehicle_locator import decoded_rgb

VARIANTS = (
    "formal_priority", "threshold_first", "merge_then_threshold", "threshold_then_merge",
    "merge_confidence_then_threshold", "confidence_after_threshold", "area_after_threshold",
    "center_after_threshold",
)
FALLBACK = (.5, .5, 1., 1., 0.)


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


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def nms(candidates, key):
    kept = []
    for candidate in sorted(candidates, key=key, reverse=True):
        if all(iou_xywh(candidate["pixels"], other["pixels"]) < .50 for other in kept):
            kept.append(candidate)
    return kept


def select(candidates, variant):
    eligible = [item for item in candidates if item["confidence"] >= .20]
    if variant == "formal_priority":
        ranked = sorted(candidates, key=lambda item: item["priority"], reverse=True)
    elif variant == "threshold_first":
        ranked = sorted(eligible, key=lambda item: item["priority"], reverse=True)
    elif variant == "merge_then_threshold":
        ranked = [item for item in nms(candidates, lambda item: item["priority"]) if item["confidence"] >= .20]
    elif variant == "threshold_then_merge":
        ranked = nms(eligible, lambda item: item["priority"])
    elif variant == "merge_confidence_then_threshold":
        ranked = [item for item in nms(candidates, lambda item: item["confidence"]) if item["confidence"] >= .20]
    elif variant == "confidence_after_threshold":
        ranked = sorted(eligible, key=lambda item: item["confidence"], reverse=True)
    elif variant == "area_after_threshold":
        ranked = sorted(eligible, key=lambda item: item["pixels"][2] * item["pixels"][3], reverse=True)
    elif variant == "center_after_threshold":
        ranked = sorted(eligible, key=lambda item: (item["cx"] - .5) ** 2 + (item["cy"] - .5) ** 2)
    else:
        raise ValueError(variant)
    return ranked


def metrics(rows):
    return {"targets": len(rows), "suitable": sum(int(row["with_suitable_candidate"]) for row in rows),
            "selected": sum(int(row["selected"]) for row in rows),
            "correct": sum(int(row["selected_and_correct"]) for row in rows),
            "selected_another": sum(int(row["selected_another"]) for row in rows),
            "fallback": sum(int(row["returned_full_image"]) for row in rows)}


def extract_mio(frames):
    TEMP_MIO.mkdir(parents=True, exist_ok=True)
    names = {row["photo"] for row in frames if row["source"] == "mio"}
    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for name in sorted(names):
            target = TEMP_MIO / name
            if not target.exists():
                target.write_bytes(tar.extractfile(members[name]).read())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "selection")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_csv(EPOCH2 / "frames.csv")
    if args.limit:
        frames = frames[:args.limit]
    extract_mio(frames)
    frame_lookup = {row["frame_id"]: row for row in frames}
    independent_frames = {row["frame_id"]: row for row in read_csv(INDEPENDENT / "frames.csv")}
    for frame in frames:
        frame["image_path"] = independent_frames[frame["frame_id"]]["image_path"]
    candidates_by_frame = defaultdict(list)
    for row in read_csv(EPOCH2 / "candidates.csv"):
        if row["frame_id"] not in frame_lookup:
            continue
        item = {key: (int(value) if key in {"candidate_index", "tile_index", "is_formal_choice"} else float(value))
                for key, value in row.items() if key not in {"frame_id", "source", "photo"}}
        item["pixels"] = tuple(item[key] for key in ("left_px", "top_px", "width_px", "height_px"))
        item["estimate"] = tuple(item[key] for key in ("cx", "cy", "w", "h", "confidence"))
        candidates_by_frame[row["frame_id"]].append(item)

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

    references = {"formal": image_reference(BASE_CLASSIFIER, True)[1],
                  "ordinary": image_reference(DAY6, True)[1]}
    score_cache = {}
    classification_rows = []

    def classify(frame, candidate_index):
        key = (frame["frame_id"], candidate_index)
        if key in score_cache:
            return score_cache[key]
        path = TEMP_MIO / frame["photo"] if frame["source"] == "mio" else Path(frame["image_path"])
        with Image.open(path) as opened:
            photo = decoded_rgb(opened).copy()
        candidate = next((item for item in candidates_by_frame[frame["frame_id"]]
                          if item["candidate_index"] == candidate_index), None)
        estimate = candidate["estimate"] if candidate is not None else FALLBACK
        rgb = aerial_detail(photo, estimate, .20)
        pixels = quantized_pixels(area_pixels(rgb.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
        result = {}
        for name, reference in references.items():
            started = time.perf_counter()
            scores = reference(pixels[None])[0].astype(np.int16)
            elapsed = (time.perf_counter() - started) * 1000
            result[name] = {"scores": scores, "prediction": int(scores.argmax()), "ms": elapsed}
            classification_rows.append({"frame_id": frame["frame_id"], "source": frame["source"],
                                        "candidate_index": candidate_index, "classifier": name,
                                        "prediction": int(scores.argmax()), "classifier_ms": elapsed,
                                        **{f"score_{class_name}": int(value)
                                           for class_name, value in zip(CLASSES, scores)}})
        score_cache[key] = result
        return result

    frame_rows, target_rows, second_rows, paired_rows = [], [], [], []
    baseline_by_target = {}
    for frame_index, frame in enumerate(frames, 1):
        truth = day1_annotations[day1_frames[(frame["source"], frame["photo"])]["frame_id"]]
        frame_targets = targets_by_frame[frame["frame_id"]]
        for variant in VARIANTS:
            ranked = select(candidates_by_frame[frame["frame_id"]], variant)
            chosen = ranked[0] if ranked else None
            found = chosen is not None and chosen["confidence"] >= .20
            chosen_index = chosen["candidate_index"] if chosen is not None else -1
            if chosen is not None:
                chosen_pixels = chosen["pixels"]
            else:
                width, height = int(frame["image_width"]), int(frame["image_height"])
                side = min(width, height)
                chosen_pixels = ((width - side) / 2, (height - side) / 2, side, side)
            selected_owner = owner(chosen_pixels, truth) if found else ""
            first = classify(frame, chosen_index if found else -1)
            second = ranked[1] if found and len(ranked) > 1 else None
            second_index = second["candidate_index"] if second is not None else -1
            second_scores = classify(frame, second_index) if second is not None else None
            for classifier_name in references:
                prediction = first[classifier_name]["prediction"]
                second_prediction = second_scores[classifier_name]["prediction"] if second_scores else None
                second_rule_call = bool(second is not None and prediction not in {1, 9})
                use_second = False
                if second_rule_call:
                    first_vehicle_score = int(first[classifier_name]["scores"][1] + first[classifier_name]["scores"][9])
                    second_vehicle_score = int(second_scores[classifier_name]["scores"][1]
                                               + second_scores[classifier_name]["scores"][9])
                    use_second = second_vehicle_score > first_vehicle_score
                    two_prediction = second_prediction if use_second else prediction
                else:
                    two_prediction = prediction
                frame_rows.append({
                    "variant": variant, "classifier": classifier_name, "frame_id": frame["frame_id"],
                    "source": frame["source"], "photo": frame["photo"], "chosen_candidate_index": chosen_index,
                    "second_candidate_index": second_index, "locator_found": int(found),
                    "returned_full_image": int(not found), "selected_owner": selected_owner,
                    "chosen_left_px": chosen_pixels[0], "chosen_top_px": chosen_pixels[1],
                    "chosen_width_px": chosen_pixels[2], "chosen_height_px": chosen_pixels[3],
                    "prediction": prediction, "predicted_class_name": CLASSES[prediction],
                    "second_prediction": second_prediction, "second_rule_call": int(second_rule_call),
                    "two_call_prediction": two_prediction,
                    "first_classifier_ms": first[classifier_name]["ms"],
                    "second_classifier_ms": second_scores[classifier_name]["ms"] if second_scores else 0.,
                    **{f"score_{name}": int(value) for name, value in zip(CLASSES, first[classifier_name]["scores"])},
                })
                oracle_correct = 0
                for target in frame_targets:
                    corrected = day1_targets[target["target_id"]]
                    box = tuple(float(corrected[key]) for key in ("left", "top", "width", "height"))
                    label = int(target["label"])
                    candidate_ious = [iou_xywh(item["pixels"], box) for item in candidates_by_frame[frame["frame_id"]]]
                    chosen_iou = iou_xywh(chosen_pixels, box)
                    selected = int(found and selected_owner == expected_owner[target["target_id"]] and chosen_iou >= .50)
                    correct = int(selected and prediction == label)
                    second_selected = 0
                    second_correct = 0
                    if second is not None:
                        second_owner = owner(second["pixels"], truth)
                        second_selected = int(second_owner == expected_owner[target["target_id"]]
                                              and iou_xywh(second["pixels"], box) >= .50)
                        second_correct = int(second_selected and second_prediction == label)
                    oracle_correct = max(oracle_correct, correct, second_correct)
                    row = {
                        "variant": variant, "classifier": classifier_name, "target_id": target["target_id"],
                        "frame_id": frame["frame_id"], "source": target["source"], "label": label,
                        "class_name": target["class_name"], "with_suitable_candidate": int(max(candidate_ious, default=0.) >= .50),
                        "selected": selected, "selected_and_correct": correct,
                        "selected_another": int(found and bool(selected_owner)
                                                and selected_owner != expected_owner[target["target_id"]]),
                        "returned_full_image": int(not found), "selected_owner": selected_owner,
                        "expected_owner": expected_owner[target["target_id"]], "chosen_iou": chosen_iou,
                        "best_candidate_iou": max(candidate_ious, default=0.), "prediction": prediction,
                        "second_selected": second_selected, "second_correct": second_correct,
                        "oracle_top2_correct": int(max(correct, second_correct)),
                        "two_call_selected": int(second_selected if use_second else selected),
                        "two_call_correct": int((second_selected if use_second else selected) and two_prediction == label),
                    }
                    target_rows.append(row)
                    if variant == "formal_priority":
                        baseline_by_target[(target["target_id"], classifier_name)] = row
                if second is not None:
                    second_rows.append({"variant": variant, "classifier": classifier_name,
                                        "frame_id": frame["frame_id"], "source": frame["source"],
                                        "second_candidate_index": second_index,
                                        "second_rule_call": int(second_rule_call),
                                        "second_classifier_ms": second_scores[classifier_name]["ms"],
                                        "oracle_top2_correct": int(oracle_correct),
                                        "first_correct": int(any(row["selected_and_correct"] for row in target_rows
                                                                 if row["variant"] == variant and row["classifier"] == classifier_name
                                                                 and row["frame_id"] == frame["frame_id"]))})
        print(f"frame {frame_index}/{len(frames)} {frame['frame_id']}", flush=True)

    for row in target_rows:
        if row["variant"] == "formal_priority":
            continue
        old = baseline_by_target[(row["target_id"], row["classifier"])]
        paired_rows.append({"variant": row["variant"], "classifier": row["classifier"],
                            "target_id": row["target_id"], "frame_id": row["frame_id"], "source": row["source"],
                            "first_selected": old["selected"], "second_selected": row["selected"],
                            "first_correct": old["selected_and_correct"], "second_correct": row["selected_and_correct"],
                            "newly_selected": int(row["selected"] and not old["selected"]),
                            "lost_selected": int(old["selected"] and not row["selected"]),
                            "newly_correct": int(row["selected_and_correct"] and not old["selected_and_correct"]),
                            "lost_correct": int(old["selected_and_correct"] and not row["selected_and_correct"])})

    write_csv(args.out / "frames.csv", frame_rows)
    write_csv(args.out / "targets.csv", target_rows)
    write_csv(args.out / "second_calls.csv", second_rows)
    write_csv(args.out / "paired_changes.csv", paired_rows)
    write_csv(args.out / "candidate_classifications.csv", classification_rows)
    summary = {"frames": len(frames), "targets": len({row["target_id"] for row in target_rows}),
               "variants": {}, "lost_night_targets": [],
               "sources": {"candidates": str(EPOCH2 / "candidates.csv"),
                           "candidates_sha256": sha256(EPOCH2 / "candidates.csv"),
                           "formal_classifier_sha256": sha256(BASE_CLASSIFIER / "cifar_int8.h"),
                           "ordinary_classifier_sha256": sha256(DAY6 / "cifar_int8.h")}}
    for row in read_csv(EPOCH2 / "targets.csv"):
        if (row["source"] == "traffic" and int(row["with_suitable_candidate"])
                and row["first_loss_stage"] == "formal_priority_selected_other"):
            summary["lost_night_targets"].append(row["target_id"])
    for variant in VARIANTS:
        item = {}
        for classifier_name in references:
            rows = [row for row in target_rows if row["variant"] == variant and row["classifier"] == classifier_name]
            by_source = {source: metrics(group) for source, group in grouped(rows, "source").items()}
            second = [row for row in second_rows if row["variant"] == variant and row["classifier"] == classifier_name]
            calls = [row for row in second if int(row["second_rule_call"])]
            item[classifier_name] = {
                "all": metrics(rows), "by_source": by_source,
                "oracle_top2": {"all": sum(int(row["oracle_top2_correct"]) for row in rows),
                                "by_source": {source: sum(int(row["oracle_top2_correct"]) for row in group)
                                              for source, group in grouped(rows, "source").items()}},
                "two_call_rule": {"correct": sum(int(row["two_call_correct"]) for row in rows),
                                  "by_source": {source: sum(int(row["two_call_correct"]) for row in group)
                                                for source, group in grouped(rows, "source").items()}},
                "second_call": {"rule": "first prediction is neither automobile nor truck, and a second distinct vehicle exists",
                                "calls": len(calls), "frames": len(frames),
                                "extra_ms_median": percentile([row["second_classifier_ms"] for row in calls], 50),
                                "extra_ms_p95": percentile([row["second_classifier_ms"] for row in calls], 95)},
            }
        summary["variants"][variant] = item
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
