from __future__ import annotations

import collections
import concurrent.futures
import csv
import json
import subprocess
import time
from pathlib import Path

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")
LABEL_DIR = DATA / "bdd_mot_val_labels"
BASE = "https://hf-mirror.com/datasets/dronefreak/BDD100K-MOT/resolve/main/data/labels/box_track_20/{split}/"
VEHICLES = {"car", "truck", "bus", "train", "motor", "bike"}


def download(item: tuple[str, str]) -> str:
    dataset_split, video_id = item
    target = LABEL_DIR / dataset_split / f"{video_id}.json"
    if target.exists() and target.stat().st_size > 100:
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    url = BASE.format(split=dataset_split) + video_id + ".json"
    result = subprocess.run(
        ["curl.exe", "-sS", "-L", "--fail", "--retry", "6", "--retry-all-errors", "--max-time", "180", "-o", str(target), url],
        capture_output=True,
    )
    if result.returncode or not target.exists() or target.stat().st_size < 100:
        return ""
    return str(target)


def main():
    with (OUT / "bdd_detection_attributes.csv").open(encoding="utf-8-sig") as handle:
        attributes = list(csv.DictReader(handle))
    unique = {}
    candidate_counts = {}
    for dataset_split in ["train", "val"]:
        dirs = json.loads((DATA / f"bdd_hf_{dataset_split}_dirs.json").read_text(encoding="utf-8-sig"))
        official_ids = {Path(item["path"]).name for item in dirs}
        candidates = [row for row in attributes if row["dataset_split"] == dataset_split and row["video_id"] in official_ids and row["timeofday"] == "night" and int(row["history_file_count"]) == 0]
        truck = [row for row in candidates if int(row["keyframe_truck_boxes"]) > 0]
        empty = [row for row in candidates if int(row["keyframe_car_boxes"]) + int(row["keyframe_truck_boxes"]) + int(row["keyframe_other_vehicle_boxes"]) == 0]
        truck.sort(key=lambda row: (-int(row["keyframe_truck_boxes"]), row["video_id"]))
        empty.sort(key=lambda row: (-int(row["keyframe_all_objects"]), row["video_id"]))
        candidate_counts[dataset_split] = {"videos": len(candidates), "keyframe_truck": len(truck), "keyframe_no_vehicle": len(empty)}
        for row in candidates:
            unique[(dataset_split, row["video_id"])] = row
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, unique))

    rows = []
    for (dataset_split, video_id), attribute in unique.items():
        path = LABEL_DIR / dataset_split / f"{video_id}.json"
        if not path.exists():
            continue
        frames = json.loads(path.read_text(encoding="utf-8-sig"))
        counts = collections.Counter()
        completely_empty = []
        no_vehicle = []
        vehicle_frames = []
        truck_frames = []
        for frame in frames:
            labels = frame.get("labels") or []
            categories = [label.get("category") for label in labels]
            frame_index = int(frame.get("frameIndex", len(counts)))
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
        rows.append({
            "video_id": video_id,
            "dataset_split": dataset_split,
            "view": "dashcam",
            "timeofday": attribute["timeofday"],
            "scene": attribute["scene"],
            "weather": attribute["weather"],
            "capture_time_utc": attribute["capture_time_utc"],
            "mot_label_path": str(path),
            "mot_label_url": BASE.format(split=dataset_split) + video_id + ".json",
            "frames": counts["frames"],
            "vehicle_frames": len(vehicle_frames),
            "official_no_vehicle_frames": len(no_vehicle),
            "official_no_vehicle_frame_indices": ";".join(map(str, no_vehicle)),
            "official_completely_empty_frames": len(completely_empty),
            "official_completely_empty_frame_indices": ";".join(map(str, completely_empty)),
            "truck_frames": len(truck_frames),
            "truck_frame_indices": ";".join(map(str, truck_frames)),
            "car_boxes": counts["car_boxes"],
            "truck_boxes": counts["truck"],
            "other_vehicle_boxes": counts["other_vehicle_boxes"],
            "all_boxes": counts["all_boxes"],
            "history_file_count": attribute["history_file_count"],
        })
    rows.sort(key=lambda row: (-row["truck_boxes"], -row["official_no_vehicle_frames"], row["video_id"]))
    with (OUT / "bdd_mot_candidate_audit.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "candidate_counts_by_split": candidate_counts,
        "mot_labels_selected": len(unique),
        "mot_labels_downloaded": len(rows),
        "with_truck_and_official_no_vehicle_frame": sum(row["truck_boxes"] > 0 and row["official_no_vehicle_frames"] > 0 for row in rows),
        "with_truck_and_official_completely_empty_frame": sum(row["truck_boxes"] > 0 and row["official_completely_empty_frames"] > 0 for row in rows),
    }
    (OUT / "bdd_candidate_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    for row in rows[:20]:
        print(json.dumps({key: row[key] for key in ["video_id", "frames", "official_no_vehicle_frames", "official_completely_empty_frames", "truck_boxes", "car_boxes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
