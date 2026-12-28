from __future__ import annotations

import collections
import csv
import hashlib
import json
from pathlib import Path

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main():
    manifest = rows("evaluation_manifest.csv")
    annotations = rows("annotations.csv")
    sequences = rows("sequence_manifest.csv")
    errors = []
    by_image = collections.defaultdict(list)
    for row in annotations:
        by_image[row["image_id"]].append(row)
    by_sequence = collections.defaultdict(list)
    for row in manifest:
        by_sequence[(row["source"], row["official_sequence_id"])].append(row)
        path = Path(row["local_image_path"])
        if not path.exists():
            errors.append(f"missing image {path}")
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            errors.append(f"sha256 mismatch {path}")
        counts = collections.Counter(box["evaluation_class"] for box in by_image[row["image_id"]])
        for key in ["car", "truck", "other_vehicle"]:
            if counts[key] != int(row[f"{key}_count"]):
                errors.append(f"count mismatch {row['image_id']} {key}: {counts[key]} != {row[f'{key}_count']}")
        if row["fitting_allowed"] != "0" or row["evaluation_only"] != "1":
            errors.append(f"fitting flag {row['image_id']}")
        if row["history_sequence_intersection"] != "0":
            errors.append(f"history intersection {row['image_id']}")
    for key, items in by_sequence.items():
        if key[0] == "BDD100K MOT 2020":
            statuses = {row["vehicle_status"] for row in items}
            if statuses != {"vehicle", "no_vehicle"}:
                errors.append(f"BDD sequence lacks paired statuses {key}: {statuses}")
            if not any(int(row["truck_count"]) > 0 for row in items):
                errors.append(f"BDD sequence lacks truck {key}")
    digest = hashlib.md5((DATA / "box_track_labels_trainval.zip").read_bytes()).hexdigest()
    if digest != "6be40e0ca56a83ddeba2ed6bff50f9e6":
        errors.append("official BDD label MD5 mismatch")
    output_files = [path for path in OUT.rglob("*") if path.is_file()]
    large = [str(path) for path in output_files if path.suffix.lower() in {".mp4", ".zip", ".png", ".jpeg", ".jpg", ".webp"} and path.stat().st_size > 5 * 1024 * 1024]
    if large:
        errors.append(f"unexpected large/raw output files: {large}")
    result = {
        "status": "pass" if not errors else "fail",
        "images": len(manifest),
        "sequences": len(sequences),
        "annotations": len(annotations),
        "bdd_paired_sequences": sum(row["source"] == "BDD100K MOT 2020" for row in sequences),
        "aerial_positive_sequences": sum(row["source"] == "VisDrone2019 MOT" for row in sequences),
        "official_bdd_label_md5": digest,
        "output_files": len(output_files),
        "output_bytes": sum(path.stat().st_size for path in output_files),
        "errors": errors,
    }
    (OUT / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
