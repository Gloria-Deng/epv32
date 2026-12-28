from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import subprocess
import zipfile
from pathlib import Path

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")
IMAGE_DIR = DATA / "bdd_selected"
ZIP = DATA / "box_track_labels_trainval.zip"
BASE = "https://hf-mirror.com/datasets/dronefreak/BDD100K-MOT/resolve/main/data/images/track/{split}/{video}/{video}-{frame:07d}.jpg"
SEQUENCES = [
    "015f23ad-5049df48",
    "02da8a10-630b1157",
    "b1c81faa-3df17267",
    "b255cd6c-0bdf0ac7",
    "0135988f-9fcccf88",
    "0096bcca-369281bd",
    "006bb043-fe4bbaf6",
    "02bb67ae-8c3d61f8",
]
VEHICLES = {"car", "truck", "bus", "train", "motor", "bike"}


def choose_frames(frames):
    empty = []
    truck = []
    for frame in frames:
        labels = frame.get("labels") or []
        categories = [label.get("category") for label in labels]
        index = int(frame.get("frameIndex", 0))
        if not any(category in VEHICLES for category in categories):
            empty.append(index)
        if "truck" in categories:
            truck.append(index)
    def score(index):
        categories = [label.get("category") for label in (frames[index].get("labels") or [])]
        return categories.count("truck")
    truck_sorted = sorted(truck, key=lambda index: (-score(index), index))
    car_sorted = sorted(range(len(frames)), key=lambda index: (-sum(label.get("category") == "car" for label in (frames[index].get("labels") or [])), index))
    chosen = []
    for values in [empty, truck_sorted]:
        if values:
            chosen.extend([values[0], values[len(values) // 2], values[-1]])
    chosen.append(car_sorted[0])
    chosen.append(0)
    return list(dict.fromkeys(chosen))


def download(row):
    target = IMAGE_DIR / row["official_sequence_id"] / f"{row['frame_number']:07d}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    row["local_image_path"] = str(target)
    if target.exists() and target.stat().st_size > 1000:
        row["download_ok"] = True
        return row
    result = subprocess.run(
        ["curl.exe", "-sS", "-L", "--fail", "--retry", "6", "--retry-all-errors", "--max-time", "180", "-o", str(target), row["image_url"]],
        capture_output=True,
    )
    row["download_ok"] = result.returncode == 0 and target.exists() and target.stat().st_size > 1000
    return row


def main():
    global DATA, IMAGE_DIR, ZIP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    args = parser.parse_args()
    DATA = args.data_root.resolve()
    IMAGE_DIR = DATA / "bdd_selected"
    ZIP = DATA / "box_track_labels_trainval.zip"
    if not ZIP.is_file():
        raise FileNotFoundError(f"missing official BDD MOT labels: {ZIP}")
    with (OUT / "bdd_mot_all_sequence_audit.csv").open(encoding="utf-8-sig") as handle:
        audit = {row["video_id"]: row for row in csv.DictReader(handle)}
    selected = []
    with zipfile.ZipFile(ZIP) as archive:
        for video_id in SEQUENCES:
            attribute = audit[video_id]
            frames = json.loads(archive.read(attribute["mot_label_member"]))
            for index in choose_frames(frames):
                frame = frames[index]
                labels = frame.get("labels") or []
                categories = [label.get("category") for label in labels]
                split = attribute["dataset_split"]
                selected.append({
                    "source": "BDD100K MOT 2020",
                    "view": "dashcam",
                    "official_sequence_id": video_id,
                    "official_split": split,
                    "frame_number": index,
                    "official_frame_index": index,
                    "capture_date": "unknown",
                    "camera": "unknown",
                    "night_evidence": "official detection timeofday=night joined by videoName",
                    "scene": attribute["scene"],
                    "weather": attribute["weather"],
                    "car_count": categories.count("car"),
                    "truck_count": categories.count("truck"),
                    "other_vehicle_count": sum(categories.count(category) for category in ["bus", "train", "motor", "bike"]),
                    "all_object_count": len(labels),
                    "official_no_vehicle": not any(category in VEHICLES for category in categories),
                    "official_completely_empty": not labels,
                    "annotation_source": "official BDD100K MOT 2020 box_track_20",
                    "official_annotation_member": attribute["mot_label_member"],
                    "image_relpath": f"04_数据与参考/data/images/track/{split}/{video_id}/{video_id}-{index + 1:07d}.jpg",
                    "image_url": BASE.format(split=split, video=video_id, frame=index + 1),
                })
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        selected = list(pool.map(download, selected))
    with (OUT / "bdd_selected_frames.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(json.dumps({"sequences": len(SEQUENCES), "frames": len(selected), "downloaded": sum(row["download_ok"] for row in selected)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
