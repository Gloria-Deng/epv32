from __future__ import annotations

import collections
import csv
import hashlib
import json
import zipfile
from pathlib import Path

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")
ZIP = DATA / "box_track_labels_trainval.zip"
ATTRIBUTES = OUT / "bdd_detection_attributes.csv"
VEHICLES = {"car", "truck", "bus", "train", "motor", "bike"}


def main():
    digest = hashlib.md5()
    with ZIP.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    official_md5 = "6be40e0ca56a83ddeba2ed6bff50f9e6"
    if digest.hexdigest() != official_md5:
        raise RuntimeError(f"MD5 mismatch: {digest.hexdigest()}")
    with ATTRIBUTES.open(encoding="utf-8-sig") as handle:
        attribute_rows = list(csv.DictReader(handle))
    attributes = {(row["dataset_split"], row["video_id"]): row for row in attribute_rows}
    rows = []
    with zipfile.ZipFile(ZIP) as archive:
        for name in archive.namelist():
            if not name.endswith(".json"):
                continue
            parts = Path(name).parts
            dataset_split = parts[-2]
            video_id = Path(name).stem
            frames = json.loads(archive.read(name))
            counts = collections.Counter()
            completely_empty = []
            no_vehicle = []
            vehicle_frames = []
            truck_frames = []
            for frame in frames:
                labels = frame.get("labels") or []
                categories = [label.get("category") for label in labels]
                frame_index = int(frame.get("frameIndex", counts["frames"]))
                counts["frames"] += 1
                counts["all_boxes"] += len(labels)
                if not labels:
                    completely_empty.append(frame_index)
                if not any(category in VEHICLES for category in categories):
                    no_vehicle.append(frame_index)
                else:
                    vehicle_frames.append(frame_index)
                if "truck" in categories:
                    truck_frames.append(frame_index)
                counts["car_boxes"] += categories.count("car")
                counts["truck_boxes"] += categories.count("truck")
                counts["other_vehicle_boxes"] += sum(categories.count(category) for category in ["bus", "train", "motor", "bike"])
            attribute = attributes.get((dataset_split, video_id), {})
            rows.append({
                "video_id": video_id,
                "dataset_split": dataset_split,
                "view": "dashcam",
                "timeofday": attribute.get("timeofday", "unknown"),
                "scene": attribute.get("scene", "unknown"),
                "weather": attribute.get("weather", "unknown"),
                "capture_time_utc": attribute.get("capture_time_utc", "unknown"),
                "detection_label_member": attribute.get("label_member", ""),
                "mot_label_member": name,
                "frames": counts["frames"],
                "vehicle_frames": len(vehicle_frames),
                "official_no_vehicle_frames": len(no_vehicle),
                "official_no_vehicle_frame_indices": ";".join(map(str, no_vehicle)),
                "official_completely_empty_frames": len(completely_empty),
                "official_completely_empty_frame_indices": ";".join(map(str, completely_empty)),
                "truck_frames": len(truck_frames),
                "truck_frame_indices": ";".join(map(str, truck_frames)),
                "car_boxes": counts["car_boxes"],
                "truck_boxes": counts["truck_boxes"],
                "other_vehicle_boxes": counts["other_vehicle_boxes"],
                "all_boxes": counts["all_boxes"],
                "history_file_count": int(attribute.get("history_file_count", 0)),
                "history_files": attribute.get("history_files", ""),
            })
    rows.sort(key=lambda row: (row["dataset_split"], row["video_id"]))
    with (OUT / "bdd_mot_all_sequence_audit.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    night_unused = [row for row in rows if row["timeofday"] == "night" and row["history_file_count"] == 0]
    summary = {
        "label_zip_bytes": ZIP.stat().st_size,
        "label_zip_md5": digest.hexdigest(),
        "official_md5_match": True,
        "mot_sequences": len(rows),
        "train_sequences": sum(row["dataset_split"] == "train" for row in rows),
        "val_sequences": sum(row["dataset_split"] == "val" for row in rows),
        "night_sequences": sum(row["timeofday"] == "night" for row in rows),
        "night_unused_sequences": len(night_unused),
        "night_unused_with_truck": sum(row["truck_boxes"] > 0 for row in night_unused),
        "night_unused_with_truck_and_no_vehicle_frame": sum(row["truck_boxes"] > 0 and row["official_no_vehicle_frames"] > 0 for row in night_unused),
        "night_unused_with_truck_and_completely_empty_frame": sum(row["truck_boxes"] > 0 and row["official_completely_empty_frames"] > 0 for row in night_unused),
        "night_unused_with_car_and_no_vehicle_frame": sum(row["car_boxes"] > 0 and row["official_no_vehicle_frames"] > 0 for row in night_unused),
    }
    (OUT / "bdd_mot_all_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    candidates = [row for row in night_unused if row["truck_boxes"] > 0 and row["official_no_vehicle_frames"] > 0]
    candidates.sort(key=lambda row: (-row["truck_boxes"], -row["official_no_vehicle_frames"], row["video_id"]))
    for row in candidates[:20]:
        print(json.dumps({key: row[key] for key in ["video_id", "dataset_split", "frames", "official_no_vehicle_frames", "official_completely_empty_frames", "truck_boxes", "car_boxes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
