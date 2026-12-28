"""Inspect fixed road candidates on published development and replay images."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


DATA = Path(__file__).resolve().parent
NIGHT = DATA.parents[1]
ROOT = DATA.parents[4]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205")]
from aerial_crop import AERIAL_EXTENT, AERIAL_CONFIDENCE, centered_window
from road_preparation import RoadPreparation
from vehicle_locator import decoded_rgb, square_view_pixels
from vehicle_matching import assign_unique, iou_xyxy


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def dev_truth(row):
    x, y, w, h = (float(row[key]) for key in ("left", "top", "width", "height"))
    return {"annotation_id": row["annotation_id"], "evaluation_class": row["class_name"],
            "x1": x, "y1": y, "x2": x + w, "y2": y + h}


def cases(args):
    truths = defaultdict(list)
    for row in read(NIGHT / "day1_data_split/annotations.csv"):
        truths[row["frame_id"]].append(dev_truth(row))
    manifest = {(row["source"], row["photo"]): row["frame_id"]
                for row in read(NIGHT / "day1_data_split/frames.csv")}
    dev = defaultdict(list)
    for row in read(NIGHT / "day11_road_entry/targets.csv"):
        if row["class_name"] == "truck":
            dev[(row["source"], row["photo"])].append(row)
    for (source, name), rows in dev.items():
        annotated = truths[manifest[source, name]]
        folder = args.mio if source == "mio" else args.traffic
        targets = []
        for row in rows:
            truck = dev_truth({"annotation_id": row["expected_owner"], "class_name": "truck",
                              **{key: row[f"corrected_{key}"] for key in ("left", "top", "width", "height")}})
            targets.append((row["target_id"], truck))
        yield "既有开发材料", source, rows[0]["frame_id"], folder / name, annotated, targets

    night = DATA / "夜间道路复评"
    truth = defaultdict(list)
    for row in read(night / "官方逐车标注.csv"):
        truth[row["image_id"]].append(row)
    for row in read(night / "评估图清单.csv"):
        targets = [(item["annotation_id"], item) for item in truth[row["image_id"]]
                   if item["evaluation_class"] == "truck"]
        if targets:
            path = args.bdd / row["official_sequence_id"] / f'{int(row["frame_number"]):07d}.jpg'
            yield "既有夜间独立复评", "BDD100K MOT", row["image_id"], path, truth[row["image_id"]], targets


def candidate_rect(size, box):
    x, y, w, h = box
    return square_view_pixels(size, (x - w / 2, y - h / 2, x + w / 2, y + h / 2))


def view_coverage(window, truth):
    ax, ay, bx, by = (float(truth[k]) for k in ("x1", "y1", "x2", "y2"))
    x1, y1, x2, y2 = window
    return max(0., min(bx, x2) - max(ax, x1)) * max(0., min(by, y2) - max(ay, y1)) / ((bx - ax) * (by - ay))


def inspect_frame(model, batch, source, frame, path, annotations, targets):
    with path.open("rb") as stream:
        model.prepare(stream, 12)
    selection = model.last_selection
    rects = selection["candidate_pixels"]
    confidence = np.asarray(selection["candidate_confidence"])
    boxes = model._captured_boxes
    priority = confidence * (.05 + np.sqrt(boxes[:, 2:].prod(axis=1))) * np.exp(
        -18 * np.square(boxes[:, :2] - .5).sum(axis=1))
    rankings = {int(index): rank for rank, index in enumerate(np.argsort(-priority, kind="stable"), 1)}
    chosen = selection["chosen_candidate_index"]
    owner = assign_unique([{"output_id": "0", "box": selection["chosen_pixels"]}], annotations,
                          box_format="xywh") if selection["found"] else []
    assigned = owner[0]["annotation_id"] if owner else ""
    annotation = next((row for row in annotations if row["annotation_id"] == assigned), None)
    window = square_view_pixels(selection["image_size"], centered_window(AERIAL_EXTENT))

    wider = None
    for target_id, target in targets:
        overlaps = [iou_xyxy(rect, target, box_format="xywh") for rect in rects]
        best = max(range(len(overlaps)), key=overlaps.__getitem__, default=None)
        qualified = [i for i in range(len(rects)) if overlaps[i] >= .5 and confidence[i] >= AERIAL_CONFIDENCE]
        alternate = min(qualified, key=rankings.__getitem__, default=None)
        current_iou = iou_xyxy(selection["chosen_pixels"], target, box_format="xywh")
        if batch == "既有开发材料" and not qualified:
            if wider is None:
                with Image.open(path) as image:
                    wide_boxes, wide_confidence = model.detector.vehicle_boxes(decoded_rgb(image), None)
                wider = [candidate_rect(selection["image_size"], box)
                         for box, score in zip(wide_boxes, wide_confidence, strict=True)
                         if score >= AERIAL_CONFIDENCE]
            wide_iou = f'{max((iou_xyxy(box, target) for box in wider), default=0.):.8f}'
        else:
            wide_iou = ""
        outcome = ("无合适候选" if alternate is None else
                   "选中目标" if selection["found"] and current_iou >= .5 and
                   assigned in target["annotation_id"].split(";") else
                   "选中其他车辆" if assigned else "有合适候选但未选中")
        yield {"材料": batch, "来源": source, "图像编号": frame, "文件名": path.name,
               "目标编号": target_id, "标注编号": target["annotation_id"],
               "原图宽": selection["image_size"][0], "原图高": selection["image_size"][1],
               "卡车框宽": float(target["x2"]) - float(target["x1"]),
               "卡车框高": float(target["y2"]) - float(target["y1"]),
               "定位取景覆盖卡车比例": f'{view_coverage(window, target):.8f}',
               "候选数": len(rects), "候选最大IoU": f'{overlaps[best]:.8f}' if best is not None else "0",
               "最大IoU候选置信度": f'{confidence[best]:.8f}' if best is not None else "",
               "最高排名合格框名次": rankings[alternate] if alternate is not None else "",
               "最高排名合格框IoU": f'{overlaps[alternate]:.8f}' if alternate is not None else "",
               "最高排名合格框置信度": f'{confidence[alternate]:.8f}' if alternate is not None else "",
               "最高排名合格框优先值": f'{priority[alternate]:.8f}' if alternate is not None else "",
               "所选框有效": int(selection["found"]), "所选框对卡车IoU": f'{current_iou:.8f}',
               "所选框置信度": f'{selection["chosen"][4]:.8f}',
               "所选框优先值": f'{priority[chosen]:.8f}' if chosen >= 0 else "",
               "所选框归属": assigned, "所选车辆类型": annotation["evaluation_class"] if annotation else "",
               "扩大中心正方形后有效候选最大IoU": wide_iou, "所处阶段": outcome}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("mio", "traffic", "bdd", "out"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    model = RoadPreparation("aerial")
    measurements = []
    for batch, source, frame, path, annotations, targets in cases(args):
        measurements.extend(inspect_frame(model, batch, source, frame, path, annotations, targets))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)


if __name__ == "__main__":
    main()
