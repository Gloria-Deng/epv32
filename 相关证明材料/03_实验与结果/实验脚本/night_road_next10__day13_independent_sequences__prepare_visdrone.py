from __future__ import annotations

import collections
import concurrent.futures
import csv
import json
import re
import time
import urllib.request
from pathlib import Path

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")
META = DATA / "hf_huseyincavus__visdrone2019-mot.json"
BASE = "https://huggingface.co/datasets/huseyincavus/visdrone2019-mot/resolve/main/"
ID_RE = re.compile(r"uav\d{7}_\d{5}_v")


def download(rel: str) -> str:
    target = DATA / "visdrone_annotations" / Path(rel).name
    if target.exists() and target.stat().st_size:
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(4):
        try:
            request = urllib.request.Request(BASE + rel, headers={"User-Agent": "day13-audit/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response:
                target.write_bytes(response.read())
            return str(target)
        except Exception as exc:
            last = exc
            time.sleep(attempt + 1)
    print(f"DOWNLOAD_FAILED {rel}: {last}")
    return ""


def main():
    meta = json.loads(META.read_text(encoding="utf-8-sig"))
    names = [item["rfilename"] for item in meta["siblings"]]
    annotations = [name for name in names if "/annotations/" in name and name.endswith(".txt")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, annotations))

    history = collections.defaultdict(set)
    extensions = {".csv", ".json", ".md", ".txt", ".py"}
    for path in PROJECT.rglob("*"):
        if OUT in path.parents or ".git" in path.parts or not path.is_file() or path.suffix.lower() not in extensions:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for sequence_id in set(ID_RE.findall(text)):
            history[sequence_id].add(str(path.relative_to(PROJECT)))

    rows = []
    image_frames = collections.defaultdict(set)
    for name in names:
        match = re.search(r"/sequences/(uav\d{7}_\d{5}_v)/(\d+)\.jpg$", name)
        if match:
            image_frames[match.group(1)].add(int(match.group(2)))
    for annotation in annotations:
        sequence_id = Path(annotation).stem
        path = DATA / "visdrone_annotations" / f"{sequence_id}.txt"
        if not path.exists():
            continue
        counts = collections.Counter()
        vehicles = collections.Counter()
        frame_rows = collections.defaultdict(list)
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                fields = line.strip().split(",")
                if len(fields) < 8:
                    continue
                frame = int(fields[0])
                category = int(fields[7])
                frame_rows[frame].append(category)
                counts["boxes"] += 1
                if category == 4:
                    vehicles["car"] += 1
                elif category == 6:
                    vehicles["truck"] += 1
                elif category in {5, 9}:
                    vehicles["other_vehicle"] += 1
        all_frames = image_frames.get(sequence_id) or set(frame_rows)
        empty_frames = [frame for frame in all_frames if not frame_rows.get(frame)]
        nonvehicle_only_frames = [frame for frame in all_frames if frame_rows.get(frame) and not any(category in {4, 5, 6, 9} for category in frame_rows[frame])]
        vehicle_frames = [frame for frame in all_frames if any(category in {4, 5, 6, 9} for category in frame_rows.get(frame, []))]
        rows.append({
            "sequence_id": sequence_id,
            "annotation_relpath": annotation,
            "image_frames": len(all_frames),
            "annotated_vehicle_frames": len(vehicle_frames),
            "official_empty_frames": len(empty_frames),
            "official_empty_frame_numbers": ";".join(str(frame) for frame in sorted(empty_frames)),
            "official_nonvehicle_only_frames": len(nonvehicle_only_frames),
            "official_nonvehicle_only_frame_numbers": ";".join(str(frame) for frame in sorted(nonvehicle_only_frames)),
            "car_boxes": vehicles["car"],
            "truck_boxes": vehicles["truck"],
            "other_vehicle_boxes": vehicles["other_vehicle"],
            "all_boxes": counts["boxes"],
            "history_file_count": len(history.get(sequence_id, set())),
            "history_files": ";".join(sorted(history.get(sequence_id, set()))),
        })
    rows.sort(key=lambda row: (row["history_file_count"], -row["truck_boxes"], -row["official_empty_frames"], row["sequence_id"]))
    with (OUT / "visdrone_sequence_audit.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    history_rows = []
    for sequence_id, files in sorted(history.items()):
        for file in sorted(files):
            history_rows.append({"sequence_id": sequence_id, "history_file": file})
    with (OUT / "visdrone_history_mentions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence_id", "history_file"])
        writer.writeheader()
        writer.writerows(history_rows)
    summary = {
        "annotations_listed": len(annotations),
        "annotations_downloaded": sum((DATA / "visdrone_annotations" / Path(name).name).exists() for name in annotations),
        "sequences": len(rows),
        "unused_sequences": sum(row["history_file_count"] == 0 for row in rows),
        "unused_with_truck_and_empty": sum(row["history_file_count"] == 0 and row["truck_boxes"] > 0 and row["official_empty_frames"] > 0 for row in rows),
        "unused_with_truck": sum(row["history_file_count"] == 0 and row["truck_boxes"] > 0 for row in rows),
        "history_sequences": len(history),
    }
    (OUT / "visdrone_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    for row in rows[:15]:
        print(json.dumps({key: row[key] for key in ["sequence_id", "image_frames", "official_empty_frames", "truck_boxes", "car_boxes", "history_file_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
