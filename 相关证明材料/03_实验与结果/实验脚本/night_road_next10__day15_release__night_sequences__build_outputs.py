#!/usr/bin/env python3
"""Build candidate manifests and manual-review contact sheets."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def contact(entries: list[tuple[str, Path, str]], path: Path) -> None:
    columns = 4
    width, height = 400, 245
    sheet = Image.new("RGB", (columns * width, ((len(entries) + columns - 1) // columns) * height), "#dddddd")
    for index, (label, image_path, color) in enumerate(entries):
        image = Image.open(image_path).convert("RGB")
        tile = Image.new("RGB", (width, height), "white")
        tile.paste(ImageOps.contain(image, (width, 225)), (0, 0))
        ImageDraw.Draw(tile).text((4, 228), label, fill=color)
        sheet.paste(tile, ((index % columns) * width, (index // columns) * height))
    sheet.save(path, quality=94)


def main() -> None:
    selection = json.loads((HERE / "selection.json").read_text(encoding="utf-8"))
    manual = json.loads((HERE / "manual_annotations.json").read_text(encoding="utf-8"))
    frames = read_csv(HERE / "frames_candidate.csv")
    sequences = read_csv(HERE / "sequence_summary.csv")
    annotations = []
    no_box_entries, manual_entries = [], []
    manual_dir = HERE / "review_with_manual"
    manual_dir.mkdir(exist_ok=True)
    for frame in frames:
        iid = frame["image_id"]
        path = WORKSPACE / frame["local_image"]
        image = Image.open(path).convert("RGB")
        luma = float(np.asarray(image.convert("L")).mean())
        boxes = manual["images"].get(iid, [])
        counts = {name: sum(box[4] == name for box in boxes) for name in ["car", "bus", "truck"]}
        frame["mean_luma"] = round(luma, 3)
        frame["vehicle_status"] = "vehicle" if frame["road_use"] == "vehicle" else "no_vehicle"
        frame["confidence"] = "high" if frame["road_use"] == "vehicle" or frame["official_sequence_id"] not in {"N04042", "N05007"} else "medium"
        frame["car_count"] = counts["car"]
        frame["bus_count"] = counts["bus"]
        frame["truck_count"] = counts["truck"]
        frame["manual_box_count"] = len(boxes)
        frame["uncertain_box_count"] = sum(box[5] == "uncertain" for box in boxes)
        frame["review_status"] = "candidate"
        frame["first_reviewer"] = "night-sequences"
        frame["second_reviewer"] = ""
        frame["freeze_status"] = "candidate"
        frame["fitting_allowed"] = 0
        frame["review_note"] = selection["sequences"][[s["official_sequence_id"] for s in selection["sequences"]].index(frame["official_sequence_id"])]["selection_note"]
        frame["context_note"] = f"已查看 {frame['clip']} 的 0.5 秒无框联系图和所选帧前后文；模型输出未作为真值。"
        draw = ImageDraw.Draw(image)
        for index, (x1, y1, x2, y2, vehicle_class, status) in enumerate(boxes, 1):
            annotation_id = f"{iid}_T{index:02d}"
            color = (0, 255, 0) if status == "certain" else (255, 165, 0)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
            draw.text((x1, max(0, y1 - 14)), f"{annotation_id} {vehicle_class} {status}", fill=color)
            annotations.append({"annotation_id": annotation_id, "image_id": iid,
                                "official_sequence_id": frame["official_sequence_id"],
                                "split": frame["split"], "frame_number": frame["frame_number"],
                                "evaluation_class": vehicle_class, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                "annotation_source": "manual_full_frame_review",
                                "annotation_status": status, "reviewer": "night-sequences",
                                "second_reviewer": "", "freeze_status": "candidate"})
        overlay_path = manual_dir / f"{iid}_manual.jpg"
        image.save(overlay_path, quality=95)
        label = f"{iid} {frame['road_use']} boxes={len(boxes)}"
        no_box_entries.append((label, path, "black"))
        manual_entries.append((label, overlay_path, "black"))
    write_csv(HERE / "frames_candidate.csv", frames)
    write_csv(HERE / "annotations_candidate.csv", annotations)
    contact(no_box_entries, HERE / "review_no_boxes" / "all_selected_no_boxes.jpg")
    contact(manual_entries, HERE / "review_with_manual" / "all_manual_candidates.jpg")
    by_sequence = {}
    for frame in frames:
        by_sequence.setdefault(frame["official_sequence_id"], []).append(frame)
    for sequence in sequences:
        items = by_sequence[sequence["official_sequence_id"]]
        sequence["selected_frames"] = len(items)
        sequence["car_count"] = sum(int(item["car_count"]) for item in items)
        sequence["bus_count"] = sum(int(item["bus_count"]) for item in items)
        sequence["truck_count"] = sum(int(item["truck_count"]) for item in items)
        sequence["manual_box_count"] = sum(int(item["manual_box_count"]) for item in items)
        sequence["uncertain_box_count"] = sum(int(item["uncertain_box_count"]) for item in items)
        sequence["mean_luma"] = round(sum(float(item["mean_luma"]) for item in items) / len(items), 3)
        sequence["road_negative_sequence"] = int(sequence["road_use"] == "no_vehicle" and any(word in sequence["scene"] for word in ["道路", "桥梁"]))
        sequence["review_status"] = "candidate"
        sequence["first_reviewer"] = "night-sequences"
        sequence["second_reviewer"] = ""
        sequence["freeze_status"] = "candidate"
    write_csv(HERE / "sequence_summary.csv", sequences)
    rejected = [
        {"official_sequence_id": "N02022", "reviewed_seconds": "0;0.5", "decision": "reject_no_vehicle", "reason": "1280×720原图可见多辆汽车，小联系图漏看。"},
        {"official_sequence_id": "N08011", "reviewed_seconds": "0;0.5", "decision": "reject_no_vehicle", "reason": "1280×720原图可见至少4辆汽车。"},
        {"official_sequence_id": "N02026", "reviewed_seconds": "0;2", "decision": "reject_no_vehicle", "reason": "桥面原图可见车辆灯光和可辨识汽车。"},
        {"official_sequence_id": "N03008", "reviewed_seconds": "0;2", "decision": "reject_no_vehicle", "reason": "道路原图可见多辆汽车。"},
        {"official_sequence_id": "N02020", "reviewed_seconds": "0;2", "decision": "reject_no_vehicle", "reason": "广场边缘和路口可见停放/行驶车辆。"},
        {"official_sequence_id": "N04010", "reviewed_seconds": "0;2", "decision": "reject_no_vehicle", "reason": "停车场原图可见停放车辆。"},
        {"official_sequence_id": "N04037", "reviewed_seconds": "0;2", "decision": "reject_no_vehicle", "reason": "停车场原图可见停放车辆。"},
        {"official_sequence_id": "N08019", "reviewed_seconds": "0;1", "decision": "use_vehicle_only", "reason": "道路中有可辨识汽车，不作负样本。"}
    ]
    write_csv(HERE / "rejected_candidates.csv", rejected)
    summary = {
        "status": "candidate", "sequences": len(sequences), "frames": len(frames),
        "vehicle_sequences": sum(s["road_use"] == "vehicle" for s in sequences),
        "no_vehicle_sequences": sum(s["road_use"] == "no_vehicle" for s in sequences),
        "road_negative_sequences": sum(int(s["road_negative_sequence"]) for s in sequences),
        "non_road_negative_sequences": sum(s["road_use"] == "no_vehicle" and not int(s["road_negative_sequence"]) for s in sequences),
        "development_sequences": sum(s["split"] == "development" for s in sequences),
        "independent_evaluation_candidate_sequences": sum(s["split"] == "independent_evaluation_candidate" for s in sequences),
        "annotations": len(annotations), "cars": sum(a["evaluation_class"] == "car" for a in annotations),
        "buses": sum(a["evaluation_class"] == "bus" for a in annotations),
        "trucks": sum(a["evaluation_class"] == "truck" for a in annotations),
        "uncertain_annotations": sum(a["annotation_status"] == "uncertain" for a in annotations),
        "second_review_complete": False, "frozen_independent": False,
        "frozen_day14_overlap": sorted(set(s["official_sequence_id"] for s in sequences) & set(selection["frozen_day14_sequences"])),
        "development_independent_overlap": sorted(set(s["official_sequence_id"] for s in sequences if s["split"] == "development") & set(s["official_sequence_id"] for s in sequences if s["split"] == "independent_evaluation_candidate")),
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
