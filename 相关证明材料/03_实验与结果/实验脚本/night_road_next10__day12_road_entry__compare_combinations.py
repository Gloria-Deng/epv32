#!/usr/bin/env python3
"""Compare four road combinations on one batch through the normal entry preparation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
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
NIGHT = BENCH / "night_road_next10/day11_independent_night"
BASE_CLASSIFIER = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
NEW_CLASSIFIER = BENCH / "night_road_next10/day6_int8_candidate/ordinary"
OLD_LOCATOR = BENCH / "image_vehicle_locator_20261205/yolox_nano.onnx"
NEW_LOCATOR = HERE / "models/yolox_road_car2.onnx"
EPOCH2 = HERE / "reference"
ROAD_HEAD = BENCH / "night_road_next10/day11_road_head"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(DAY2)]
from analyze_losses import grouped, owner
from eval_cifar_flip import CLASSES, image_reference
from road_decision import decide_road
from road_preparation import RoadPreparation
from run_experiment import iou_xywh

COMBOS = ("oldloc_oldcls", "newloc_oldcls", "oldloc_newcls", "newloc_newcls")
LABELS = {"car": 1, "truck": 9, "bus": -1}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fields is None:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def load_dataset(name):
    if name == "dev":
        frames = read_csv(INDEPENDENT / "frames.csv")
        targets = read_csv(INDEPENDENT / "targets.csv")
        day1_targets = {row["target_id"]: row for row in read_csv(DAY1 / "targets.csv")}
        annotations = grouped(read_csv(DAY1 / "annotations.csv"), "frame_id")
        day1_frames = {(row["source"], row["photo"]): row for row in read_csv(DAY1 / "frames.csv")}
        truth = {}
        expected_owner = {}
        for frame in frames:
            truth[frame["frame_id"]] = annotations[day1_frames[(frame["source"], frame["photo"])]["frame_id"]]
        for row in read_csv(DAY1 / "annotations.csv"):
            if row["registered_target_id"]:
                expected_owner[row["registered_target_id"]] = row["annotation_id"]
        for row in targets:
            corrected = day1_targets[row["target_id"]]
            if corrected["source"] == "traffic":
                expected_owner[row["target_id"]] = corrected["matched_json_annotation_ids"]
        for row in targets:
            corrected = day1_targets[row["target_id"]]
            row["label"] = int(row["label"])
            row["box"] = tuple(float(corrected[key]) for key in ("left", "top", "width", "height"))
        return frames, targets, truth, expected_owner
    if name in {"bdd", "bdd_final"}:
        frames = [row for row in read_csv(NIGHT / "images.csv")
                  if row["review_status"] == "confirmed_no_vehicle"
                  and (name == "bdd" or row["split_use"] == "final_eval")]
        for row in frames:
            row.update(frame_id=Path(row["photo"]).stem, source="bdd", group=row["sequence"], date="unknown",
                       target_count=0)
        return frames, [], {}, {}
    if name == "dronevehicle":
        frames = [row for row in read_csv(NIGHT / "dronevehicle_images.csv") if row["split_use"] == "final_eval"]
        for row in frames:
            row.update(frame_id=Path(row["photo"]).stem, source="dronevehicle", group=row["sequence"],
                       date=row["date"], target_count=0)
        return frames, [], {}, {}
    if name == "uavdt":
        frames = read_csv(NIGHT / "uavdt_images.csv")
        for row in frames:
            row.update(frame_id=Path(row["photo"]).stem, source="uavdt", group=row["sequence"], date="unknown",
                       target_count=sum(1 for item in read_csv(NIGHT / "uavdt_annotations.csv") if item["photo"] == row["photo"]))
        annotations = read_csv(NIGHT / "uavdt_annotations.csv")
        truth = {Path(photo).stem: rows for photo, rows in grouped(annotations, "photo").items()}
        targets = []
        expected_owner = {}
        for row in annotations:
            label = LABELS[row["category"]]
            target = {"target_id": row["annotation_id"], "frame_id": Path(row["photo"]).stem,
                      "source": "uavdt", "group": next(item["sequence"] for item in frames if item["photo"] == row["photo"]),
                      "date": "unknown", "photo": row["photo"], "label": label,
                      "class_name": "other_vehicle" if label == -1 else CLASSES[label],
                      "box": (float(row["left"]), float(row["top"]), float(row["width"]), float(row["height"]))}
            targets.append(target)
            expected_owner[target["target_id"]] = row["annotation_id"]
        return frames, targets, truth, expected_owner
    raise ValueError(name)


def extract_mio(frames, archive_path, work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:") as archive:
        members = {Path(member.name).name: member for member in archive.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for frame in frames:
            if frame["source"] != "mio":
                continue
            target = work_dir / frame["photo"]
            if not target.exists():
                target.write_bytes(archive.extractfile(members[frame["photo"]]).read())
            frame["image_path"] = str(target)


def resolve_images(frames, args):
    if args.dataset != "dev" and not args.data_root:
        return
    if args.dataset == "dev":
        if args.data_root:
            for frame in frames:
                if frame["source"] == "mio":
                    continue
                frame["image_path"] = str(args.data_root / "traffic/photos" / frame["photo"])
        archive = args.mio_tar or (args.data_root / "mio-official.tar" if args.data_root else None)
        if archive is None:
            raise ValueError("provide --data-root or --mio-tar for MIO images")
        extract_mio(frames, archive, args.work_dir / "mio")
        return
    relative = {"bdd": "bdd_images", "bdd_final": "bdd_images",
                "dronevehicle": "dronevehicle_night/empty_candidates", "uavdt": "uavdt_images"}
    for frame in frames:
        filename = frame["photo"]
        if args.dataset == "dronevehicle":
            prefix, number = filename.rsplit("_", 1)
            filename = number
            subdir = prefix.split("_", 1)[1]
            frame["image_path"] = str(args.data_root / relative[args.dataset] / subdir / filename)
        else:
            frame["image_path"] = str(args.data_root / relative[args.dataset] / filename)


def metrics(rows):
    return {"targets": len(rows), "with_suitable_candidate": sum(int(row["with_suitable_candidate"]) for row in rows),
            "selected": sum(int(row["selected"]) for row in rows),
            "selected_and_correct": sum(int(row["selected_and_correct"]) for row in rows),
            "selected_another": sum(int(row["selected_another"]) for row in rows),
            "returned_full_image": sum(int(row["returned_full_image"]) for row in rows)}


def frame_metrics(rows):
    statuses = ("not_located", "vehicle_unconfirmed", "car", "truck")
    return {"frames": len(rows), "locator_found": sum(row["locator_found"] for row in rows),
            "legacy_reported_vehicle": sum(row["legacy_reported_vehicle"] for row in rows),
            "reported_vehicle": sum(row["reported_vehicle"] for row in rows),
            "no_box_reported_vehicle": sum(row["legacy_reported_vehicle"] for row in rows if not row["locator_found"]),
            **{status: sum(row["road_status"] == status for row in rows) for status in statuses}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("dev", "bdd", "bdd_final", "uavdt", "dronevehicle"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--road-head", action="store_true", help="use road_small instead of day6 ordinary for newcls")
    parser.add_argument("--data-root", type=Path,
                        help="root containing mio-official.tar, traffic/photos, bdd_images, dronevehicle_night/empty_candidates/test and uavdt_images")
    parser.add_argument("--mio-tar", type=Path, help="explicit MIO-TCD-Localization tar path")
    parser.add_argument("--work-dir", type=Path, default=Path("E:/codexproject/day12_road_work"),
                        help="directory for extracted MIO frames")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames, targets, truth, expected_owner = load_dataset(args.dataset)
    resolve_images(frames, args)
    if args.limit:
        frames = frames[:args.limit]
        keep = {row["frame_id"] for row in frames}
        targets = [row for row in targets if row["frame_id"] in keep]
    targets_by_frame = grouped(targets, "frame_id")
    init_started = time.perf_counter()
    preparations = {
        "oldloc_oldcls": RoadPreparation("aerial", locator_model=OLD_LOCATOR),
        "newloc_oldcls": RoadPreparation("aerial", locator_model=NEW_LOCATOR),
        "oldloc_newcls": RoadPreparation("aerial", locator_model=OLD_LOCATOR),
        "newloc_newcls": RoadPreparation("aerial", locator_model=NEW_LOCATOR),
    }
    references = {"oldcls": image_reference(BASE_CLASSIFIER, True)[1]}
    if not args.road_head:
        references["newcls"] = image_reference(NEW_CLASSIFIER, True)[1]
    else:
        sys.path.insert(0, str(ROAD_HEAD))
        road_spec = importlib.util.spec_from_file_location("day11_road_head_experiment", ROAD_HEAD / "run_experiment.py")
        road_module = importlib.util.module_from_spec(road_spec)
        road_spec.loader.exec_module(road_module)
        from train_cifar_multiview import read_bundle

        road_params, road_head = read_bundle(BASE_CLASSIFIER)
        with np.load(ROAD_HEAD / "bias10.npz", allow_pickle=False) as data:
            road_delta = data["delta"].copy()
        with np.load(ROAD_HEAD / "road_readout.npz", allow_pickle=False) as data:
            road_weights, road_bias = data["weights"].copy(), data["bias"].copy()
    init_seconds = time.perf_counter() - init_started
    request_rows, frame_rows, target_rows = [], [], []
    for frame_index, frame in enumerate(frames, 1):
        order = COMBOS[frame_index % 4:] + COMBOS[:frame_index % 4]
        for request_kind in ("first", "duplicate"):
            for combo in order:
                preparation = preparations[combo]
                classifier = "oldcls" if combo.endswith("oldcls") else "newcls"
                with Path(frame["image_path"]).open("rb") as stream:
                    started = time.perf_counter()
                    pixels, _ = preparation.prepare(stream, 12)
                    input_ready = time.perf_counter()
                    if args.road_head and classifier == "newcls":
                        road_features, scores = road_module.features(
                            preparation.last_rgb[None], road_params, road_head)
                        variants, _ = road_module.predict_variants(
                            scores, road_features, road_delta, road_weights, road_bias)
                        prediction = int(variants["road_small"][0])
                        scores = scores[0].astype(np.int16)
                    else:
                        scores = references[classifier](pixels[None])[0].astype(np.int16)
                        prediction = int(scores.argmax())
                    done = time.perf_counter()
                selection = preparation.last_selection
                chosen = selection["chosen"]
                chosen_pixels = selection["chosen_pixels"]
                found = selection["found"]
                frame_truth = truth.get(frame["frame_id"], [])
                selected_owner = owner(chosen_pixels, frame_truth) if found and frame_truth else ""
                predicted_class_name = "other" if prediction == 10 else CLASSES[prediction]
                road = decide_road(selection, prediction)
                record = {
                    "request_kind": request_kind, "combo": combo, "frame_id": frame["frame_id"],
                    "source": frame["source"], "group": frame["group"], "date": frame["date"], "photo": frame["photo"],
                    "input_ready_ms": (input_ready - started) * 1000, "local_total_ms": (done - started) * 1000,
                    "classifier_ms": (done - input_ready) * 1000, **preparation.last_timings,
                    "locator_found": int(found), "returned_full_image": int(not found),
                    "legacy_reported_vehicle": int(prediction in {1, 9}),
                    "reported_vehicle": int(road["report_vehicle"]),
                    "road_status": road["status"], "road_vehicle_type": road["vehicle_type"],
                    "road_located": int(road["located"]), "road_vehicle_confirmed": int(road["vehicle_confirmed"]),
                    "selected_owner": selected_owner,
                    "chosen_candidate_index": selection["chosen_candidate_index"],
                    "chosen_cx": chosen[0], "chosen_cy": chosen[1],
                    "chosen_w": chosen[2], "chosen_h": chosen[3], "chosen_confidence": chosen[4],
                    "chosen_left_px": chosen_pixels[0], "chosen_top_px": chosen_pixels[1],
                    "chosen_width_px": chosen_pixels[2], "chosen_height_px": chosen_pixels[3],
                    "prediction": prediction, "predicted_class_name": predicted_class_name,
                    **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
                }
                request_rows.append(record)
                if request_kind == "first":
                    frame_rows.append(record)
                    for target in targets_by_frame[frame["frame_id"]]:
                        box = target["box"]
                        candidate_ious = [iou_xywh(pixel, box) for pixel in selection["candidate_pixels"]]
                        chosen_iou = iou_xywh(chosen_pixels, box)
                        selected = int(found and selected_owner == expected_owner[target["target_id"]] and chosen_iou >= .50)
                        target_rows.append({
                            "combo": combo, "target_id": target["target_id"], "frame_id": frame["frame_id"],
                            "source": target["source"], "group": target["group"], "date": target["date"],
                            "photo": target["photo"], "label": target["label"], "class_name": target["class_name"],
                            "with_suitable_candidate": int(max(candidate_ious, default=0.) >= .50),
                            "selected": selected,
                            "selected_and_correct": int(selected and target["label"] >= 0 and prediction == target["label"]),
                            "selected_another": int(found and bool(selected_owner)
                                                    and selected_owner != expected_owner[target["target_id"]]),
                            "returned_full_image": int(not found), "selected_owner": selected_owner,
                            "road_status": road["status"], "reported_vehicle": int(road["report_vehicle"]),
                            "expected_owner": expected_owner[target["target_id"]], "chosen_iou": chosen_iou,
                            "best_candidate_iou": max(candidate_ious, default=0.), "prediction": prediction,
                            "predicted_class_name": predicted_class_name,
                        })
        print(f"frame {frame_index}/{len(frames)} {frame['frame_id']}", flush=True)

    write_csv(args.out / "requests.csv", request_rows)
    write_csv(args.out / "frames.csv", frame_rows)
    write_csv(args.out / "targets.csv", target_rows)
    summary = {"dataset": args.dataset, "frames": len(frames), "targets": len(targets),
               "initialization_seconds": init_seconds, "combos": {},
               "score_columns": "formal ten-class base scores; road_small prediction is separate" if args.road_head else "classifier ten-class scores",
               "timing_scope": "Actual RoadPreparation.prepare plus local integer classifier. First and duplicate are separate calls; no stage is subtracted. Model initialization excluded.",
               "models": {"old_locator_sha256": sha256(OLD_LOCATOR), "new_locator_sha256": sha256(NEW_LOCATOR),
                          "old_classifier_sha256": sha256(BASE_CLASSIFIER / "cifar_int8.h"),
                          "new_classifier": "road_small" if args.road_head else "day6_ordinary",
                          "new_classifier_sha256": sha256((ROAD_HEAD / "road_readout.npz")
                                                          if args.road_head else (NEW_CLASSIFIER / "cifar_int8.h"))}}
    for combo in COMBOS:
        combo_frames = [row for row in frame_rows if row["combo"] == combo]
        combo_targets = [row for row in target_rows if row["combo"] == combo]
        item = {"frame_metrics": frame_metrics(combo_frames),
                "target_metrics": metrics(combo_targets) if combo_targets else None,
                "by_group": {}, "timing_ms": {}}
        annotated_ids = {row["frame_id"] for row in combo_targets}
        annotated_frames = [row for row in combo_frames if row["frame_id"] in annotated_ids]
        item["annotated_frame_metrics"] = {
            "frames": len(annotated_frames),
            "legacy_reported_vehicle": sum(row["legacy_reported_vehicle"] for row in annotated_frames),
            "reported_vehicle": sum(row["reported_vehicle"] for row in annotated_frames),
            "missed_annotated_frames": sum(not row["reported_vehicle"] for row in annotated_frames),
            "unlocated_annotated_frames": sum(not row["locator_found"] for row in annotated_frames),
        }
        for field in ("source", "group"):
            groups = grouped(combo_targets, field) if combo_targets else grouped(combo_frames, field)
            item["by_group"][field] = {name: metrics(rows) if combo_targets else frame_metrics(rows)
                                       for name, rows in groups.items()}
        for kind in ("first", "duplicate"):
            for source in ("all", *sorted({row["source"] for row in combo_frames})):
                rows = [row for row in request_rows if row["combo"] == combo and row["request_kind"] == kind
                        and (source == "all" or row["source"] == source)]
                if rows:
                    item["timing_ms"][f"{kind}/{source}"] = {
                        "samples": len(rows),
                        **{key: {"median": percentile([row[key] for row in rows], 50),
                                 "p95": percentile([row[key] for row in rows], 95)}
                           for key in ("input_ready_ms", "local_total_ms", "classifier_ms", "locate_ms", "crop_ms", "quantize_ms")}}
        if args.dataset == "dev" and not (args.road_head and combo.endswith("newcls")):
            archive_name = "oldloc_oldcls" if combo == "oldloc_oldcls" else "newloc_oldcls" if combo == "newloc_oldcls" else "oldloc_newcls" if combo == "oldloc_newcls" else "newloc_newcls"
            archive_path = DAY7 / "frames.csv" if archive_name.startswith("oldloc") else EPOCH2 / "newloc_frames.csv"
            archive = {row["frame_id"]: row for row in read_csv(archive_path) if row["combo"] == archive_name}
            item["archive_score_matches"] = sum(
                all(int(row[f"score_{name}"]) == int(archive[row["frame_id"]][f"score_{name}"])
                    for name in ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"))
                for row in combo_frames)
            item["archive_box_matches"] = sum(
                max(abs(row[key] - float(archive[row["frame_id"]][key])) for key in
                    ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence")) < 1e-7
                for row in combo_frames)
        summary["combos"][combo] = item
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
