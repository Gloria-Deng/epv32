#!/usr/bin/env python3
"""Evaluate the frozen day-13 official sequences with four locked road combinations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
DAY11 = BENCH / "night_road_next10/day11_road_head"
BASE_CLASSIFIER = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
OLD_LOCATOR = BENCH / "image_vehicle_locator_20261205/yolox_nano.onnx"
NEW_LOCATOR = BENCH / "night_road_next10/day12_road_entry/models/yolox_road_car2.onnx"
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(BENCH / "image_vehicle_locator_20261205"),
                str(BENCH / "night_road_next10/day2_loss_analysis")]
from eval_cifar_flip import CLASSES, image_reference
from road_decision import decide_road
from road_preparation import RoadPreparation
from train_cifar_multiview import read_bundle

COMBOS = ("oldloc_oldcls", "newloc_oldcls", "oldloc_newcls", "newloc_newcls")
NAMES = {"oldloc_oldcls": "正式定位＋正式分类", "newloc_oldcls": "修正定位＋正式分类",
         "oldloc_newcls": "正式定位＋道路分类", "newloc_newcls": "修正定位＋道路分类"}
CLASS_IDS = {"car": 1, "truck": 9}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iou_xyxy(box, annotation):
    left, top, width, height = box
    x1, y1, x2, y2 = left, top, left + width, top + height
    a1, b1, a2, b2 = (float(annotation[key]) for key in ("x1", "y1", "x2", "y2"))
    intersection = max(0., min(x2, a2) - max(x1, a1)) * max(0., min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union > 0 else 0.


def resolve_image(image, data_root):
    if data_root is None:
        return Path(image["local_image_path"])
    folder = "bdd_selected" if image["source"] == "BDD100K MOT 2020" else "visdrone_selected"
    return data_root / folder / image["official_sequence_id"] / f"{int(image['frame_number']):07d}.jpg"


def load_road_head():
    spec = importlib.util.spec_from_file_location("day11_road_head_experiment", DAY11 / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    params, head = read_bundle(BASE_CLASSIFIER)
    with np.load(DAY11 / "bias10.npz", allow_pickle=False) as data:
        delta = data["delta"].copy()
    with np.load(DAY11 / "road_readout.npz", allow_pickle=False) as data:
        weights, bias = data["weights"].copy(), data["bias"].copy()
    return module, params, head, delta, weights, bias


def summarize(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    result = {}
    for name, items in groups.items():
        negatives = [row for row in items if row["vehicle_status"] == "no_vehicle"]
        positives = [row for row in items if row["vehicle_status"] == "vehicle"]
        result[name] = {
            "images": len(items), "no_vehicle_images": len(negatives), "vehicle_images": len(positives),
            "legacy_no_vehicle_reports": sum(row["legacy_reported_vehicle"] for row in negatives),
            "located_no_vehicle_reports": sum(row["reported_vehicle"] for row in negatives),
            "no_vehicle_unlocated": sum(not row["locator_found"] for row in negatives),
            "no_vehicle_unconfirmed": sum(row["road_status"] == "vehicle_unconfirmed" for row in negatives),
            "vehicle_images_reported": sum(row["reported_vehicle"] for row in positives),
            "vehicle_images_unlocated": sum(not row["locator_found"] for row in positives),
            "selected_targets": sum(row["selected_target_count"] for row in positives),
            "selected_and_correct": sum(row["selected_and_correct_count"] for row in positives),
            "car_targets": sum(row["car_count"] for row in positives),
            "truck_targets": sum(row["truck_count"] for row in positives),
            "other_vehicle_targets": sum(row["other_vehicle_count"] for row in positives),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "evaluation_manifest.csv")
    parser.add_argument("--annotations", type=Path, default=HERE / "annotations.csv")
    parser.add_argument("--out", type=Path, default=HERE / "evaluation")
    parser.add_argument("--data-root", type=Path, help="root containing bdd_selected and visdrone_selected")
    args = parser.parse_args()
    manifest = read_csv(args.manifest)
    annotations = read_csv(args.annotations)
    if not manifest or not all(row["freeze_status"] == "frozen" for row in manifest):
        raise RuntimeError("evaluation manifest is not frozen")
    if not all(int(row["fitting_allowed"]) == 0 for row in manifest):
        raise RuntimeError("fitting must remain disabled")
    by_image = defaultdict(list)
    for row in annotations:
        by_image[row["image_id"]].append(row)
    road_module, road_params, road_head, road_delta, road_weights, road_bias = load_road_head()
    _, formal_reference = image_reference(BASE_CLASSIFIER, True)
    preparations = {
        "oldloc_oldcls": RoadPreparation("aerial", locator_model=OLD_LOCATOR),
        "newloc_oldcls": RoadPreparation("aerial", locator_model=NEW_LOCATOR),
        "oldloc_newcls": RoadPreparation("aerial", locator_model=OLD_LOCATOR),
        "newloc_newcls": RoadPreparation("aerial", locator_model=NEW_LOCATOR),
    }
    image_rows, target_rows = [], []
    for index, image in enumerate(manifest, 1):
        order = COMBOS[index % 4:] + COMBOS[:index % 4]
        truths = by_image[image["image_id"]]
        for combo in order:
            preparation = preparations[combo]
            with resolve_image(image, args.data_root).open("rb") as stream:
                pixels, _ = preparation.prepare(stream, 12)
            if combo.endswith("newcls"):
                features, scores = road_module.features(preparation.last_rgb[None], road_params, road_head)
                variants, _ = road_module.predict_variants(scores, features, road_delta, road_weights, road_bias)
                prediction = int(variants["road_small"][0])
                scores = scores[0].astype(np.int16)
            else:
                scores = formal_reference(pixels[None])[0].astype(np.int16)
                prediction = int(scores.argmax())
            selection = preparation.last_selection
            road = decide_road(selection, prediction)
            overlaps = [(iou_xyxy(selection["chosen_pixels"], truth), truth) for truth in truths]
            best_iou, owner = max(overlaps, key=lambda pair: pair[0], default=(0., None))
            selected_owner = owner["annotation_id"] if selection["found"] and best_iou >= .5 else ""
            selected = [(truth, iou_xyxy(selection["chosen_pixels"], truth)) for truth in truths
                        if selection["found"] and iou_xyxy(selection["chosen_pixels"], truth) >= .5]
            correct = [(truth, overlap) for truth, overlap in selected
                       if CLASS_IDS.get(truth["evaluation_class"]) == prediction]
            record = {
                "combo": combo, "image_id": image["image_id"], "source": image["source"], "view": image["view"],
                "official_sequence_id": image["official_sequence_id"], "frame_number": image["frame_number"],
                "vehicle_status": image["vehicle_status"], "car_count": int(image["car_count"]),
                "truck_count": int(image["truck_count"]), "other_vehicle_count": int(image["other_vehicle_count"]),
                "locator_found": int(selection["found"]), "legacy_reported_vehicle": int(prediction in {1, 9}),
                "reported_vehicle": int(road["report_vehicle"]), "road_status": road["status"],
                "prediction": prediction, "predicted_class_name": "other" if prediction == 10 else CLASSES[prediction],
                "selected_owner": selected_owner, "best_iou": best_iou,
                "selected_target_count": len(selected), "selected_and_correct_count": len(correct),
                "chosen_confidence": selection["chosen"][4],
                **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
            }
            image_rows.append(record)
            for truth in truths:
                overlap = iou_xyxy(selection["chosen_pixels"], truth)
                is_selected = bool(selection["found"] and overlap >= .5)
                is_correct = bool(is_selected and CLASS_IDS.get(truth["evaluation_class"]) == prediction)
                target_rows.append({
                    "combo": combo, "image_id": image["image_id"], "source": image["source"], "view": image["view"],
                    "official_sequence_id": image["official_sequence_id"], "annotation_id": truth["annotation_id"],
                    "evaluation_class": truth["evaluation_class"], "selected": int(is_selected),
                    "selected_and_correct": int(is_correct), "chosen_iou": overlap,
                    "prediction": prediction, "road_status": road["status"], "reported_vehicle": int(road["report_vehicle"]),
                })
        print(f"{index}/{len(manifest)} {image['image_id']} {image['official_sequence_id']}", flush=True)
    write_csv(args.out / "per_image.csv", image_rows)
    write_csv(args.out / "per_target.csv", target_rows)
    summary = {"images": len(manifest), "sequences": len({row["official_sequence_id"] for row in manifest}),
               "annotations": len(annotations), "fitting_used": False, "combos": {}}
    for combo in COMBOS:
        rows = [row for row in image_rows if row["combo"] == combo]
        summary["combos"][combo] = {
            "name": NAMES[combo], "by_view": summarize(rows, "view"),
            "by_source": summarize(rows, "source"), "by_sequence": summarize(rows, "official_sequence_id"),
        }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 第 13 天冻结序列道路评估", "",
             "| 组合 | 来源/视角 | 无车图 | 原口径误报 | 新口径误报 | 无车未定位 | 有车图 | 有车图报车 | 选中且分对 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for combo in COMBOS:
        for source, item in summary["combos"][combo]["by_source"].items():
            lines.append(f"| {NAMES[combo]} | {source} | {item['no_vehicle_images']} | {item['legacy_no_vehicle_reports']} | "
                         f"{item['located_no_vehicle_reports']} | {item['no_vehicle_unlocated']} | {item['vehicle_images']} | "
                         f"{item['vehicle_images_reported']} | {item['selected_and_correct']} |")
    lines += ["", "评估只使用冻结清单，未训练、未调参。VisDrone 航拍组只有有车图，缺少可确认的夜间无车图，因此不能计算航拍无车误报率。", ""]
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
