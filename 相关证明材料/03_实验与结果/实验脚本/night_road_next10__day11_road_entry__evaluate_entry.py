#!/usr/bin/env python3
"""Score and time the preparation function used by the normal road entry."""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY1 = BENCH / "night_road_next10/day1_data_split"
DAY2 = BENCH / "night_road_next10/day2_loss_analysis"
DAY7 = BENCH / "night_road_next10/day7_combinations"
INDEPENDENT = BENCH / "road_followup_independent_20261206"
ARCHIVE_VIEWS = INDEPENDENT / "validation/views.npz"
CLASSIFIER = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
OLD_LOCATOR = BENCH / "image_vehicle_locator_20261205/yolox_nano.onnx"
MIO_TAR = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")
TEMP_MIO = Path("E:/codexproject/road_entry_20261207/mio")
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(BENCH / "image_vehicle_locator_20261205"),
                str(DAY2), str(BENCH / "road333_search_scale_20261206")]
from analyze_losses import grouped, owner
from eval_cifar_flip import CLASSES, image_reference
from road_preparation import RoadPreparation
from run_experiment import iou_xywh
import run_shared_inference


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


def timing_summary(rows):
    result = {}
    for kind in ("first", "duplicate"):
        for source in ("all", "mio", "traffic"):
            part = [row for row in rows if row["request_kind"] == kind
                    and (source == "all" or row["source"] == source)]
            if not part:
                continue
            result[f"{kind}/{source}"] = {
                "samples": len(part),
                **{key: {"median": percentile([row[key] for row in part], 50),
                         "p95": percentile([row[key] for row in part], 95)}
                   for key in ("input_ready_ms", "local_total_ms", "classifier_ms",
                               "read_decode_ms", "input_prepare_ms", "locate_ms", "crop_ms", "quantize_ms")},
            }
    return result


def metrics(rows):
    return {
        "targets": len(rows),
        "with_suitable_candidate": sum(int(row["with_suitable_candidate"]) for row in rows),
        "selected": sum(int(row["selected"]) for row in rows),
        "selected_and_correct": sum(int(row["selected_and_correct"]) for row in rows),
        "selected_another": sum(int(row["selected_another"]) for row in rows),
        "returned_full_image": sum(int(row["returned_full_image"]) for row in rows),
    }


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
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--locator", type=Path, default=OLD_LOCATOR)
    parser.add_argument("--classifier", type=Path, default=CLASSIFIER)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-duplicates", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frames = read_csv(INDEPENDENT / "frames.csv")
    if args.limit:
        frames = frames[:args.limit]
    extract_mio(frames)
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

    init_started = time.perf_counter()
    preparation = RoadPreparation("aerial", locator_model=args.locator)
    _, reference = image_reference(args.classifier, True)
    init_seconds = time.perf_counter() - init_started
    archive_applicable = (args.locator.resolve() == OLD_LOCATOR.resolve()
                          and args.classifier.resolve() == CLASSIFIER.resolve())

    archive_frames = {row["frame_id"]: row for row in read_csv(DAY7 / "frames.csv")
                      if row["combo"] == "oldloc_oldcls"}
    with np.load(ARCHIVE_VIEWS) as archived:
        archive_pixels = {str(value): archived["pixels"][index] for index, value in enumerate(archived["ids"])
                          if str(value).startswith("baseline_076|")}
        archive_scores = {str(value): archived["expected_scores"][index] for index, value in enumerate(archived["ids"])
                          if str(value).startswith("baseline_076|")}

    frame_rows, timing_rows, target_rows, checks = [], [], [], []
    for frame_index, frame in enumerate(frames, 1):
        path = TEMP_MIO / frame["photo"] if frame["source"] == "mio" else Path(frame["image_path"])
        day1_frame = day1_frames[(frame["source"], frame["photo"])]
        full_truth = day1_annotations[day1_frame["frame_id"]]
        for request_kind in (("first",) if args.no_duplicates else ("first", "duplicate")):
            with path.open("rb") as stream:
                request_started = time.perf_counter()
                pixels, _ = preparation.prepare(stream, 12)
                input_ready = time.perf_counter()
                scores = reference(pixels[None])[0].astype(np.int16)
                local_done = time.perf_counter()
            selection = preparation.last_selection
            chosen = selection["chosen"]
            chosen_pixels = selection["chosen_pixels"]
            found = selection["found"]
            selected_owner = owner(chosen_pixels, full_truth) if found else ""
            prediction = int(scores.argmax())
            record = {
                "request_kind": request_kind, "frame_id": frame["frame_id"], "source": frame["source"],
                "group": frame["group"], "date": frame["date"], "photo": frame["photo"],
                "input_ready_ms": (input_ready - request_started) * 1000,
                "local_total_ms": (local_done - request_started) * 1000,
                "classifier_ms": (local_done - input_ready) * 1000,
                **preparation.last_timings,
                "forward_calls": selection["forward_calls"], "candidate_count": len(selection["candidate_pixels"]),
                "locator_found": int(found), "returned_full_image": int(not found),
                "chosen_cx": chosen[0], "chosen_cy": chosen[1], "chosen_w": chosen[2], "chosen_h": chosen[3],
                "chosen_confidence": chosen[4], "chosen_left_px": chosen_pixels[0], "chosen_top_px": chosen_pixels[1],
                "chosen_width_px": chosen_pixels[2], "chosen_height_px": chosen_pixels[3],
                "selected_owner": selected_owner, "prediction": prediction, "predicted_class_name": CLASSES[prediction],
                **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
            }
            timing_rows.append(record)
            if request_kind == "first":
                frame_rows.append(record)
                key = f"baseline_076|{frame['frame_id']}"
                old = archive_frames.get(frame["frame_id"])
                pixel_match = (int(np.array_equal(pixels, archive_pixels[key]))
                               if archive_applicable and key in archive_pixels else None)
                score_match = (int(np.array_equal(scores, archive_scores[key]))
                               if archive_applicable and key in archive_scores else None)
                box_match = None
                if archive_applicable and old is not None:
                    box_match = int(max(abs(a - float(old[name])) for a, name in zip(
                        chosen, ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence"))) < 1e-7
                        and max(abs(a - float(old[name])) for a, name in zip(
                            chosen_pixels, ("chosen_left_px", "chosen_top_px", "chosen_width_px", "chosen_height_px"))) < 1e-7)
                checks.append({"frame_id": frame["frame_id"], "pixels_match_archive": pixel_match,
                               "scores_match_archive": score_match, "box_match_archive": box_match})
                for target in targets_by_frame[frame["frame_id"]]:
                    corrected = day1_targets[target["target_id"]]
                    box = tuple(float(corrected[key]) for key in ("left", "top", "width", "height"))
                    label = int(target["label"])
                    candidate_ious = [iou_xywh(pixel, box) for pixel in selection["candidate_pixels"]]
                    chosen_iou = iou_xywh(chosen_pixels, box)
                    selected = int(found and selected_owner == expected_owner[target["target_id"]]
                                   and chosen_iou >= .50)
                    target_rows.append({
                        "target_id": target["target_id"], "frame_id": frame["frame_id"], "source": target["source"],
                        "group": target["group"], "date": target["date"], "photo": target["photo"],
                        "label": label, "class_name": target["class_name"],
                        "corrected_left": box[0], "corrected_top": box[1], "corrected_width": box[2], "corrected_height": box[3],
                        "with_suitable_candidate": int(max(candidate_ious, default=0.) >= .50),
                        "selected": selected, "selected_and_correct": int(selected and prediction == label),
                        "selected_another": int(found and bool(selected_owner)
                                                and selected_owner != expected_owner[target["target_id"]]),
                        "returned_full_image": int(not found), "selected_owner": selected_owner,
                        "expected_owner": expected_owner[target["target_id"]], "chosen_iou": chosen_iou,
                        "best_candidate_iou": max(candidate_ious, default=0.), "prediction": prediction,
                        "predicted_class_name": CLASSES[prediction],
                        **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
                    })
        print(f"frame {frame_index}/{len(frames)} {frame['frame_id']}", flush=True)

    write_csv(args.out / "frames.csv", frame_rows)
    write_csv(args.out / "requests.csv", timing_rows)
    write_csv(args.out / "targets.csv", target_rows)
    write_csv(args.out / "archive_checks.csv", checks)
    by_source = defaultdict(list)
    for row in target_rows:
        by_source[row["source"]].append(row)
    verification = {
        "normal_entry_uses_same_class": run_shared_inference.RoadPreparation is RoadPreparation,
        "frames": len(frame_rows), "targets": len(target_rows), "requests": len(timing_rows),
        "archive_pixels_matches": sum(row["pixels_match_archive"] == 1 for row in checks),
        "archive_pixels_checks": sum(row["pixels_match_archive"] is not None for row in checks),
        "archive_scores_matches": sum(row["scores_match_archive"] == 1 for row in checks),
        "archive_scores_checks": sum(row["scores_match_archive"] is not None for row in checks),
        "archive_box_matches": sum(row["box_match_archive"] == 1 for row in checks),
        "archive_box_checks": sum(row["box_match_archive"] is not None for row in checks),
        "metrics": {"all": metrics(target_rows), **{source: metrics(rows) for source, rows in by_source.items()}},
        "timing": timing_summary(timing_rows),
        "timing_scope": "Each first and duplicate is an actual call to RoadPreparation.prepare followed by the local integer classifier. No stage is subtracted. Model initialization is excluded and measured separately.",
        "initialization_seconds": init_seconds,
        "locator": str(args.locator), "locator_sha256": sha256(args.locator),
        "classifier": str(args.classifier), "classifier_sha256": sha256(args.classifier / "cifar_int8.h"),
        "script_sha256": sha256(Path(__file__)),
    }
    (args.out / "summary.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
