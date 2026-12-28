#!/usr/bin/env python3
"""Build the photo/date-disjoint road validation manifest without running a detector."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SPLITS = ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205"
TRAFFIC = Path("E:/codexproject/epv32_night_vehicle_20261205/traffic")
MIO_TAR = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"
ROAD333 = ROOT / "03_实验与结果/results/bench/road333_attribution/road333_index.csv"


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    traffic_rows = [row for row in read_csv(SPLITS / "traffic_splits.csv") if row["split"] == "dev"]
    photo_rows = read_csv(TRAFFIC / "photos.csv")
    photo_lookup = {(row["group"], row["frame"], row["photo"], row["target"], row["label"]): row
                    for row in photo_rows}
    targets: list[dict] = []
    annotations: list[dict] = []
    frames: list[dict] = []
    frame_keys = sorted({(row["group"], row["frame"], row["photo"]) for row in traffic_rows})
    for frame_number, (group, frame, photo) in enumerate(frame_keys, 1):
        members = [row for row in traffic_rows if (row["group"], row["frame"], row["photo"]) == (group, frame, photo)]
        path = TRAFFIC / "photos" / photo
        with Image.open(path) as opened:
            width, height = opened.size
        frame_id = f"VT{frame_number:03d}"
        frames.append(dict(frame_id=frame_id, source="traffic", group=group, date=members[0]["date"],
                           frame=frame, photo=photo, image_width=width, image_height=height,
                           target_count=len(members), image_path=str(path), image_sha256=sha256(path)))
        for target_number, row in enumerate(members, 1):
            source = photo_lookup[(group, frame, photo, row["target"], row["label"])]
            left, top, box_width, box_height = (float(source[key]) for key in ("x", "y", "width", "height"))
            if left < 0 or top < 0 or left + box_width > width or top + box_height > height:
                raise ValueError(f"TrafficNight box outside photo: {row['id']}")
            target_id = f"{frame_id}_T{target_number:02d}"
            item = dict(target_id=target_id, frame_id=frame_id, source="traffic", split="dev",
                        group=group, date=row["date"], frame=frame, photo=photo, target_number=target_number,
                        label=int(row["label"]), class_name=row["class_name"], image_width=width,
                        image_height=height, left=left, top=top, width=box_width, height=box_height,
                        image_path=str(path), archive_member="", source_id=row["id"])
            targets.append(item)
            annotations.append(dict(frame_id=frame_id, annotation_id=target_id, is_target=1,
                                    label=int(row["label"]), class_name=row["class_name"], left=left,
                                    top=top, width=box_width, height=box_height))

    mio_rows = [row for row in read_csv(SPLITS / "mio_splits.csv") if row["split"] == "dev"]
    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        ground_truth = defaultdict(list)
        gt_member = tar.extractfile("MIO-TCD-Localization/gt_train.csv")
        for line in gt_member.read().decode("utf-8").splitlines():
            parts = line.split(",")
            if len(parts) >= 6:
                ground_truth[parts[0] + ".jpg"].append(
                    (parts[1], *(int(value) for value in parts[2:6])))
        for index, row in enumerate(sorted(mio_rows, key=lambda item: item["photo"]), 1):
            photo = row["photo"]
            payload = tar.extractfile(members[photo]).read()
            with Image.open(BytesIO(payload)) as opened:
                width, height = opened.size
            span = min(width, height)
            square = ((width - span) / 2, (height - span) / 2, (width + span) / 2, (height + span) / 2)
            candidates = []
            for annotation_index, (kind, left, top, right, bottom) in enumerate(ground_truth[photo], 1):
                overlap = max(0, min(right, square[2]) - max(left, square[0])) * max(0, min(bottom, square[3]) - max(top, square[1]))
                candidates.append((overlap, annotation_index, kind, left, top, right, bottom))
            if not candidates:
                raise ValueError(f"No MIO ground truth for {photo}")
            selected = max(candidates, key=lambda item: (item[0], -item[1]))
            _, _, kind, left, top, right, bottom = selected
            label = 9 if kind in {"articulated_truck", "single_unit_truck"} else 1
            if label != int(row["label"]):
                raise ValueError(f"MIO label mismatch for {photo}: {label} versus {row['label']}")
            frame_id = f"VM{index:03d}"
            target_id = f"{frame_id}_T01"
            image_path = str(MIO_TAR)
            frames.append(dict(frame_id=frame_id, source="mio", group="photo", date="unknown", frame=photo,
                               photo=photo, image_width=width, image_height=height, target_count=1,
                               image_path=image_path, archive_member=members[photo].name,
                               image_sha256=hashlib.sha256(payload).hexdigest()))
            targets.append(dict(target_id=target_id, frame_id=frame_id, source="mio", split="dev",
                                group="photo", date="unknown", frame=photo, photo=photo, target_number=1,
                                label=label, class_name=row["class_name"], image_width=width, image_height=height,
                                left=left, top=top, width=right - left, height=bottom - top,
                                image_path=image_path, archive_member=members[photo].name, source_id=row["id"]))
            for annotation_index, (kind, left, top, right, bottom) in enumerate(ground_truth[photo], 1):
                annotation_label = 9 if kind in {"articulated_truck", "single_unit_truck"} else 1
                is_target = int((left, top, right, bottom) == selected[3:])
                annotations.append(dict(frame_id=frame_id, annotation_id=target_id if is_target else f"{frame_id}_A{annotation_index:02d}",
                                        is_target=is_target, label=annotation_label, class_name=kind,
                                        left=left, top=top, width=right - left, height=bottom - top))

    road333 = read_csv(ROAD333)
    old_photos = {(row["source"], row["photo"]) for row in road333}
    new_photos = {(row["source"], row["photo"]) for row in targets}
    overlap = sorted(old_photos & new_photos)
    if overlap:
        raise ValueError(f"Validation photos overlap the 333-target analysis: {overlap[:5]}")
    if len(targets) != 182 or len(frames) != 152:
        raise ValueError(f"Unexpected validation size: {len(targets)} targets, {len(frames)} frames")
    targets.sort(key=lambda row: row["target_id"])
    frames.sort(key=lambda row: row["frame_id"])
    annotations.sort(key=lambda row: (row["frame_id"], row["annotation_id"]))
    write_csv(OUT / "targets.csv", targets)
    write_csv(OUT / "frames.csv", frames)
    write_csv(OUT / "annotations.csv", annotations)
    by_source = defaultdict(lambda: {"frames": 0, "targets": 0, "car": 0, "truck": 0, "dates": set()})
    for frame in frames:
        by_source[frame["source"]]["frames"] += 1
        by_source[frame["source"]]["dates"].add(frame["date"])
    for target in targets:
        values = by_source[target["source"]]
        values["targets"] += 1
        values["car" if target["label"] == 1 else "truck"] += 1
    summary = {
        "purpose": "Photo/date-disjoint validation for road follow-up experiments; no detector or classifier has been run by this script.",
        "sources": {source: {**{key: value for key, value in values.items() if key != "dates"},
                             "dates": sorted(values["dates"])} for source, values in by_source.items()},
        "frames": len(frames), "targets": len(targets),
        "classes": dict(Counter(target["class_name"] for target in targets)),
        "photo_overlap_with_road333": len(overlap),
        "independence_limit": "TrafficNight uses dates 2023-10-27 and 2023-11-01, disjoint from the 333-target held dates. MIO has no camera/sequence metadata; its 108 dev photos are photo-disjoint only.",
        "mio_tar": str(MIO_TAR), "mio_tar_sha256": sha256(MIO_TAR),
        "traffic_photos_csv_sha256": sha256(TRAFFIC / "photos.csv"),
        "traffic_splits_sha256": sha256(SPLITS / "traffic_splits.csv"),
        "mio_splits_sha256": sha256(SPLITS / "mio_splits.csv"),
    }
    (OUT / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
