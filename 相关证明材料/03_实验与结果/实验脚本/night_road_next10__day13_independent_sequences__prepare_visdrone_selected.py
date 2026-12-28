from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import json
import subprocess
from pathlib import Path

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")
ANNOTATIONS = DATA / "visdrone_annotations"
IMAGE_DIR = DATA / "visdrone_selected"
BASE = "https://hf-mirror.com/datasets/huseyincavus/visdrone2019-mot/resolve/main/"
SEQUENCES = ["uav0000071_03240_v", "uav0000072_06432_v", "uav0000072_04488_v", "uav0000072_05448_v"]


def frame_rows(sequence_id: str):
    rows = collections.defaultdict(list)
    with (ANNOTATIONS / f"{sequence_id}.txt").open(encoding="utf-8-sig") as handle:
        for line in handle:
            fields = line.strip().split(",")
            if len(fields) >= 10:
                rows[int(fields[0])].append(fields)
    return rows


def select_frames():
    selected = []
    for sequence_id in SEQUENCES:
        rows = frame_rows(sequence_id)
        ranked = sorted(rows, key=lambda frame: (-sum(field[7] == "6" for field in rows[frame]), -sum(field[7] == "4" for field in rows[frame]), frame))
        frames = ranked[-5:]
        for frame in dict.fromkeys(frames):
            fields = rows[frame]
            selected.append({
                "source": "VisDrone2019 MOT",
                "view": "aerial",
                "official_sequence_id": sequence_id,
                "official_split": "train",
                "frame_number": frame,
                "capture_date": "unknown",
                "camera": "unknown",
                "night_evidence": "visual review of official first-frame contact sheet; no official time-of-day field",
                "car_count": sum(field[7] == "4" for field in fields),
                "truck_count": sum(field[7] == "6" for field in fields),
                "other_vehicle_count": sum(field[7] in {"5", "9"} for field in fields),
                "annotation_source": "official VisDrone2019 MOT annotation",
                "official_annotation_path": str(ANNOTATIONS / f"{sequence_id}.txt"),
                "image_relpath": f"VisDrone2019-MOT-train/VisDrone2019-MOT-train/sequences/{sequence_id}/{frame:07d}.jpg",
            })
    return selected


def download(row):
    target = IMAGE_DIR / row["official_sequence_id"] / f"{row['frame_number']:07d}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    row["local_image_path"] = str(target)
    row["image_url"] = BASE + row["image_relpath"]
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
    global DATA, ANNOTATIONS, IMAGE_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    args = parser.parse_args()
    DATA = args.data_root.resolve()
    ANNOTATIONS = DATA / "visdrone_annotations"
    IMAGE_DIR = DATA / "visdrone_selected"
    ANNOTATIONS.mkdir(parents=True, exist_ok=True)
    for sequence in SEQUENCES:
        target = ANNOTATIONS / f"{sequence}.txt"
        if target.is_file() and target.stat().st_size:
            continue
        url = BASE + f"VisDrone2019-MOT-train/VisDrone2019-MOT-train/annotations/{sequence}.txt"
        result = subprocess.run(["curl.exe", "-sS", "-L", "--fail", "--retry", "6", "--retry-all-errors",
                                 "-o", str(target), url], capture_output=True)
        if result.returncode or not target.is_file() or not target.stat().st_size:
            raise RuntimeError(f"failed to download annotation for {sequence}: {result.stderr.decode(errors='replace')}")
    selected = select_frames()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        selected = list(pool.map(download, selected))
    fields = list(selected[0]) + ["download_ok"]
    with (OUT / "visdrone_selected_frames.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    print(json.dumps({"sequences": len(SEQUENCES), "frames": len(selected), "downloaded": sum(row["download_ok"] for row in selected)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
