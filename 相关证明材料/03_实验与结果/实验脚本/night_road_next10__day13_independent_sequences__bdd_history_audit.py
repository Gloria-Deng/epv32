from __future__ import annotations

import collections
import csv
import datetime as dt
import json
import re
import zipfile
from pathlib import Path

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
LABEL_ZIP = Path(r"E:\codexproject\night_independent_20261207\bdd100k_labels.zip")
UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{8}\b", re.I)


def role_for(path: Path) -> str:
    text = str(path).lower()
    if "day12_independent" in text:
        return "day12_diagnostic_review"
    if "day11_independent" in text:
        return "day11_candidate_or_final_review"
    if "training" in text or "train" in text:
        return "training"
    if "development" in text or "dev" in text or "split" in text:
        return "development"
    if "board" in text or "pynq" in text or "latency" in text or "acceleration" in text:
        return "board_evaluation"
    if "eval" in text or "holdout" in text or "fresh" in text or "road_view" in text:
        return "historical_evaluation"
    return "other_project_reference"


def main():
    mentions = collections.defaultdict(set)
    extensions = {".csv", ".json", ".md", ".txt", ".py"}
    for path in PROJECT.rglob("*"):
        if OUT in path.parents or ".git" in path.parts or not path.is_file() or path.suffix.lower() not in extensions:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for uuid in {match.lower() for match in UUID_RE.findall(text)}:
            mentions[uuid].add(str(path.relative_to(PROJECT)))
    with (OUT / "bdd_history_mentions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "history_file", "inferred_role"])
        for uuid, files in sorted(mentions.items()):
            for file in sorted(files):
                writer.writerow([uuid, file, role_for(Path(file))])

    rows = []
    with zipfile.ZipFile(LABEL_ZIP) as archive:
        for name in archive.namelist():
            if not name.startswith(("100k/train/", "100k/val/")) or not name.endswith(".json"):
                continue
            dataset_split = name.split("/")[1]
            label = json.loads(archive.read(name))
            timestamp = label.get("timestamp")
            capture_time = ""
            if isinstance(timestamp, (int, float)) and timestamp > 0:
                capture_time = dt.datetime.fromtimestamp(timestamp / 1000, tz=dt.timezone.utc).isoformat()
            attributes = label.get("attributes") or {}
            categories = [item.get("category") for item in label.get("labels") or []]
            video_id = label.get("videoName") or Path(name).stem
            rows.append({
                "video_id": video_id,
                "dataset_split": dataset_split,
                "keyframe_name": label.get("name", Path(name).stem + ".jpg"),
                "timeofday": attributes.get("timeofday", ""),
                "scene": attributes.get("scene", ""),
                "weather": attributes.get("weather", ""),
                "timestamp_ms": timestamp if timestamp is not None else "",
                "capture_time_utc": capture_time,
                "keyframe_all_objects": len(categories),
                "keyframe_car_boxes": categories.count("car"),
                "keyframe_truck_boxes": categories.count("truck"),
                "keyframe_other_vehicle_boxes": sum(categories.count(category) for category in ["bus", "train", "motor", "bike"]),
                "label_member": name,
                "history_file_count": len(mentions.get(video_id.lower(), set())),
                "history_files": ";".join(sorted(mentions.get(video_id.lower(), set()))),
            })
    rows.sort(key=lambda row: (row["dataset_split"], row["video_id"]))
    with (OUT / "bdd_detection_attributes.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "history_unique_bdd_video_ids": len(mentions),
        "history_mention_rows": sum(len(files) for files in mentions.values()),
        "official_detection_labels": len(rows),
        "train_night_labels": sum(row["dataset_split"] == "train" and row["timeofday"] == "night" for row in rows),
        "train_night_unused_labels": sum(row["dataset_split"] == "train" and row["timeofday"] == "night" and row["history_file_count"] == 0 for row in rows),
        "val_night_labels": sum(row["dataset_split"] == "val" and row["timeofday"] == "night" for row in rows),
        "val_night_unused_labels": sum(row["dataset_split"] == "val" and row["timeofday"] == "night" and row["history_file_count"] == 0 for row in rows),
    }
    (OUT / "bdd_history_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
