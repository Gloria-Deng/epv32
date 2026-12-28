#!/usr/bin/env python3
"""Build the day-1 road photo and vehicle manifest from the existing raw sources."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
BENCH = ROOT / "03_实验与结果/results/bench"
SPLITS = BENCH / "image_truck_diverse_20261205"
TRAFFIC = Path(os.environ.get("EPV32_TRAFFIC_DIR") or "E:/codexproject/epv32_night_vehicle_20261205/traffic")
DATA_ROOT = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据")
MIO_TAR = DATA_ROOT / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"
ROAD333 = BENCH / "road333_attribution/road333_index.csv"
INDEPENDENT = BENCH / "road_followup_independent_20261206"
TRUCK_KINDS = {"articulated_truck", "single_unit_truck"}
MIO_OTHER_KINDS = {"bus", "pickup_truck", "work_van", "motorized_vehicle"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_info(payload: bytes) -> tuple[int, int]:
    with Image.open(BytesIO(payload)) as opened:
        return opened.size


def class_for_mio(kind: str) -> tuple[int, str]:
    if kind in TRUCK_KINDS:
        return 9, "truck"
    if kind == "car":
        return 1, "car"
    return 0, "other_vehicle"


def overlap_area(box: tuple[int, int, int, int], square: tuple[float, float, float, float]) -> int:
    left, top, right, bottom = box
    return max(0, min(right, square[2]) - max(left, square[0])) * max(0, min(bottom, square[3]) - max(top, square[1]))


def purpose_for(split: str) -> str:
    return {"train": "training", "dev": "development", "holdout": "historical_reference"}[split]


def traffic_date(group: str) -> str:
    return f"{group[:4]}-{group[4:6]}-{group[6:8]}"


def class_for_traffic(kind: str) -> tuple[int, str, str]:
    if kind == "Car":
        return 1, "car", "car"
    if kind == "Trucks":
        return 9, "truck", "truck"
    if kind == "Buses":
        return 0, "other_vehicle", "bus"
    return 0, "other_vehicle", "unmapped"


def main() -> None:
    if not MIO_TAR.is_file():
        raise FileNotFoundError(MIO_TAR)
    if not (TRAFFIC / "photos.csv").is_file():
        raise FileNotFoundError(TRAFFIC / "photos.csv")

    mio_splits = read_csv(SPLITS / "mio_splits.csv")
    traffic_splits = read_csv(SPLITS / "traffic_splits.csv")
    traffic_photo_rows = read_csv(TRAFFIC / "photos.csv")
    traffic_photo_lookup = {
        (row["group"], row["partition"], row["frame"], row["photo"], row["track"], row["target"], row["label"]): row
        for row in traffic_photo_rows}
    road333_rows = read_csv(ROAD333)
    independent_targets = read_csv(INDEPENDENT / "targets.csv")
    independent_frames = read_csv(INDEPENDENT / "frames.csv")

    road333_by_mio = {row["photo"]: row for row in road333_rows if row["source"] == "mio"}
    road333_by_traffic = {row["locator_box_id"]: row for row in road333_rows if row["source"] == "traffic"}
    independent_by_mio = {row["photo"]: row for row in independent_targets if row["source"] == "mio"}
    independent_by_traffic = {row["source_id"]: row for row in independent_targets if row["source"] == "traffic"}

    frames: list[dict] = []
    targets: list[dict] = []
    annotations: list[dict] = []

    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        gt_member = tar.extractfile("MIO-TCD-Localization/gt_train.csv")
        ground_truth: dict[str, list[tuple[str, int, int, int, int]]] = defaultdict(list)
        for line in gt_member.read().decode("utf-8").splitlines():
            parts = line.split(",")
            if len(parts) >= 6:
                ground_truth[parts[0] + ".jpg"].append(
                    (parts[1], *(int(value) for value in parts[2:6])))
        mio_archive_photos = len(members)
        mio_archive_gt_photos = len(ground_truth)

        for split_row in mio_splits:
            photo = split_row["photo"]
            split = split_row["split"]
            payload = tar.extractfile(members[photo]).read()
            width, height = image_info(payload)
            frame_id = f"MIO_{split}_{Path(photo).stem}"
            boxes = ground_truth[photo]
            if not boxes:
                raise ValueError(f"No official MIO boxes for {photo}")
            span = min(width, height)
            square = ((width - span) / 2, (height - span) / 2, (width + span) / 2, (height + span) / 2)
            eligible_indices = [index for index, box in enumerate(boxes)
                                if box[0] == "car" or box[0] in TRUCK_KINDS or box[0] in MIO_OTHER_KINDS]
            selected_index = max(
                eligible_indices,
                key=lambda index: (overlap_area(boxes[index][1:], square),
                                   (boxes[index][3] - boxes[index][1]) * (boxes[index][4] - boxes[index][2]),
                                   boxes[index][0], boxes[index][1:]))
            selected = boxes[selected_index]
            label, class_name = class_for_mio(selected[0])
            if label != int(split_row["label"]):
                raise ValueError(f"MIO label mismatch for {photo}: {label} versus {split_row['label']}")

            history = road333_by_mio.get(photo) or independent_by_mio.get(photo)
            history_set = "road333" if photo in road333_by_mio else ("independent182" if photo in independent_by_mio else "")
            target_id = history["road_target_id"] if history_set == "road333" else (
                history["target_id"] if history_set == "independent182" else f"MT{split_row['source_row']}")
            expected_history_box = None
            if history:
                history_keys = ("left", "top", "width", "height") if split == "dev" else (
                    "manual_left", "manual_top", "manual_width", "manual_height")
                expected_history_box = tuple(float(history[key]) for key in history_keys)
            selected_box = (float(selected[1]), float(selected[2]), float(selected[3] - selected[1]), float(selected[4] - selected[2]))
            if expected_history_box is not None and selected_box != expected_history_box:
                raise ValueError(f"MIO selected box differs from history for {photo}: {selected_box} versus {expected_history_box}")

            history_sha = ""
            if history_set == "independent182":
                frame_history = next(row for row in independent_frames if row["photo"] == photo)
                history_sha = frame_history["image_sha256"]
                if history_sha != sha256_bytes(payload):
                    raise ValueError(f"MIO content differs from independent manifest for {photo}")

            frames.append(dict(
                frame_id=frame_id, source="mio", original_split=split, purpose=purpose_for(split),
                camera="unknown", date="unknown", sequence="unknown", group="photo", frame=photo,
                photo=photo, image_path=str(MIO_TAR), archive_member=members[photo].name,
                image_width=width, image_height=height, image_sha256=sha256_bytes(payload),
                annotation_canvas_width=width, annotation_canvas_height=height,
                history_set=history_set, registered_target_count=1,
                all_vehicle_boxes_available=1, annotation_scope="official_gt_train_all_vehicle_boxes",
                annotation_complete=1, no_vehicle_confirmed=0))
            targets.append(dict(
                target_id=target_id, frame_id=frame_id, source="mio", original_split=split,
                photo=photo, purpose=purpose_for(split), history_set=history_set, source_id=split_row["id"],
                label=label, class_name=class_name, image_width=width, image_height=height,
                left=selected[1], top=selected[2], width=selected[3] - selected[1], height=selected[4] - selected[2],
                historical_left="", historical_top="", historical_width="", historical_height="",
                image_path=str(MIO_TAR), archive_member=members[photo].name,
                selection_rule="maximum_overlap_with_center_square", matched_json_annotation_ids=""))

            for box_index, (kind, left, top, right, bottom) in enumerate(boxes, 1):
                box_label, box_class = class_for_mio(kind)
                is_registered = int(box_index - 1 == selected_index)
                annotations.append(dict(
                    frame_id=frame_id, annotation_id=f"{frame_id}_A{box_index:02d}",
                    registered_target_id=target_id if is_registered else "", is_registered_target=is_registered,
                    source_id=split_row["id"] if is_registered else "", label=box_label,
                    class_name=box_class, source_class=kind, yolox_coco_name="", inside_image=1, left=left, top=top,
                    width=right - left, height=bottom - top,
                    annotation_origin="MIO-TCD-Localization/gt_train.csv"))

    traffic_targets_by_photo: dict[str, list[dict]] = defaultdict(list)
    for row in traffic_splits:
        traffic_targets_by_photo[row["photo"]].append(row)

    traffic_paths = sorted((TRAFFIC / "photos").glob("*.jpg"))
    for path in traffic_paths:
        photo = path.name
        rows = traffic_targets_by_photo.get(photo, [])
        if rows:
            first = rows[0]
            split = first["split"]
            group = first["group"]
            sequence = first["frame"]
            purpose = purpose_for(split)
        else:
            match = re.match(r"DJI_(\d{8})(\d{6})_", photo)
            if not match:
                raise ValueError(f"Cannot derive TrafficNight date/frame for {photo}")
            group = match.group(1)
            sequence = match.group(1) + match.group(2)
            split = "unassigned"
            purpose = "unused_same_training_date"
        payload = path.read_bytes()
        width, height = image_info(payload)
        frame_id = f"TN_{split}_{Path(photo).stem}"
        history_set = "road333" if any(row["id"] in road333_by_traffic for row in rows) else (
            "independent182" if any(row["id"] in independent_by_traffic for row in rows) else "")
        history_frame = next((row for row in independent_frames if row["photo"] == photo), None)
        if history_frame and history_frame["image_sha256"] != sha256_bytes(payload):
            raise ValueError(f"TrafficNight content differs from independent manifest for {photo}")

        json_path = path.with_suffix(".json")
        label_data = json.loads(json_path.read_text(encoding="utf-8"))
        json_width, json_height = int(label_data["imageWidth"]), int(label_data["imageHeight"])
        scale_x, scale_y = width / json_width, height / json_height
        json_boxes = []
        for shape_index, shape in enumerate(label_data["shapes"], 1):
            xs = [float(point[0]) * scale_x for point in shape["points"]]
            ys = [float(point[1]) * scale_y for point in shape["points"]]
            left, top = min(xs), min(ys)
            box_width, box_height = max(xs) - left, max(ys) - top
            inside_image = int(left >= 0 and top >= 0 and left + box_width <= width and top + box_height <= height)
            label, class_name, yolox_coco_name = class_for_traffic(shape["label"])
            annotation_id = f"{frame_id}_J{shape_index:03d}"
            json_boxes.append(dict(annotation_id=annotation_id, label=label, class_name=class_name,
                                   source_class=shape["label"], left=left, top=top,
                                   width=box_width, height=box_height))
            annotations.append(dict(
                frame_id=frame_id, annotation_id=annotation_id, registered_target_id="",
                is_registered_target=0, source_id="", label=label, class_name=class_name,
                source_class=shape["label"], yolox_coco_name=yolox_coco_name, inside_image=inside_image,
                left=left, top=top, width=box_width, height=box_height,
                annotation_origin="traffic/photos/*.json"))

        frames.append(dict(
            frame_id=frame_id, source="traffic", original_split=split, purpose=purpose,
            camera="unknown", date=traffic_date(group), sequence=sequence, group=group,
            frame=sequence, photo=photo, image_path=str(path), archive_member="",
            image_width=width, image_height=height, image_sha256=sha256_bytes(payload),
            annotation_canvas_width=json_width, annotation_canvas_height=json_height,
            history_set=history_set, registered_target_count=len(rows),
            all_vehicle_boxes_available=1, annotation_scope="official_json_all_vehicle_polygons",
            annotation_complete=1, no_vehicle_confirmed=int(not json_boxes)))

        for row in rows:
            source_id = row["id"]
            if source_id in road333_by_traffic:
                history = road333_by_traffic[source_id]
                target_id = history["road_target_id"]
                history_set = "road333"
            elif source_id in independent_by_traffic:
                history = independent_by_traffic[source_id]
                target_id = history["target_id"]
                history_set = "independent182"
            else:
                target_id = f"TT{row['source_row']}"
                history_set = ""
            label = int(row["label"])
            photo_key = (row["group"], row["partition"], row["frame"], row["photo"], row["track"], row["target"], row["label"])
            source_photo = traffic_photo_lookup[photo_key]
            historical_left, historical_top, historical_width, historical_height = (
                float(source_photo[key]) * (width if key in {"x", "width"} else height)
                for key in ("x", "y", "width", "height"))
            json_span = min(json_width, json_height)
            json_offset_x = (json_width - json_span) / 2
            json_offset_y = (json_height - json_span) / 2
            left = (float(source_photo["x"]) * json_span + json_offset_x) * scale_x
            top = (float(source_photo["y"]) * json_span + json_offset_y) * scale_y
            box_width = float(source_photo["width"]) * json_span * scale_x
            box_height = float(source_photo["height"]) * json_span * scale_y
            if left < 0 or top < 0 or left + box_width > width or top + box_height > height:
                raise ValueError(f"TrafficNight box outside photo: {source_id}")
            history_box = None
            current_history_box = (historical_left, historical_top, historical_width, historical_height)
            if history_set == "road333":
                history_box = tuple(float(history[key]) for key in ("manual_left", "manual_top", "manual_width", "manual_height"))
            elif history_set == "independent182":
                history_box = tuple(float(history[key]) for key in ("left", "top", "width", "height"))
                current_history_box = tuple(float(source_photo[key]) for key in ("x", "y", "width", "height"))
            if history_box is not None and current_history_box != history_box:
                raise ValueError(f"TrafficNight box differs from history for {source_id}")
            matched = [box for box in json_boxes if box["label"] == label
                       and max(abs(box[key] - value) for key, value in zip(
                           ("left", "top", "width", "height"), (left, top, box_width, box_height))) <= 1e-6]
            if len(matched) != 1:
                raise ValueError(f"TrafficNight object box does not match exactly one JSON object: {source_id}")
            targets.append(dict(
                target_id=target_id, frame_id=frame_id, source="traffic", original_split=split,
                photo=photo, purpose=purpose, history_set=history_set, source_id=source_id,
                label=label, class_name=row["class_name"], image_width=width, image_height=height,
                left=left, top=top, width=box_width, height=box_height,
                historical_left=historical_left, historical_top=historical_top,
                historical_width=historical_width, historical_height=historical_height,
                image_path=str(path), archive_member="",
                selection_rule="square_normalized_json_object_box",
                matched_json_annotation_ids=matched[0]["annotation_id"]))

    frames.sort(key=lambda row: (row["source"], row["original_split"], row["photo"]))
    targets.sort(key=lambda row: (row["source"], row["original_split"], row["target_id"]))
    annotations.sort(key=lambda row: (row["frame_id"], row["annotation_id"]))

    if len(road333_rows) != 333 or len(independent_targets) != 182:
        raise ValueError("Historical target source counts changed")
    if len({row["target_id"] for row in targets}) != len(targets):
        raise ValueError("Duplicate target id")
    if len({row["frame_id"] for row in frames}) != len(frames):
        raise ValueError("Duplicate frame id")
    for row in frames:
        row["recommended_role"] = row["purpose"]
        row["duplicate_of_frame_id"] = ""

    group_rows: list[dict] = []
    group_keys = sorted({(row["source"], row["original_split"], row["purpose"], row["date"]) for row in frames})
    target_counts = Counter((row["frame_id"], row["class_name"]) for row in targets)
    for source, split, purpose, date in group_keys:
        group_frames = [row for row in frames if (row["source"], row["original_split"], row["purpose"], row["date"]) == (source, split, purpose, date)]
        frame_ids = {row["frame_id"] for row in group_frames}
        group_targets = [row for row in targets if row["frame_id"] in frame_ids]
        group_annotations = [row for row in annotations if row["frame_id"] in frame_ids]
        group_rows.append(dict(
            source=source, original_split=split, purpose=purpose, date=date,
            cameras=len({row["camera"] for row in group_frames if row["camera"] != "unknown"}),
            sequences=len({row["sequence"] for row in group_frames if row["sequence"] != "unknown"}),
            photos=len(group_frames), registered_targets=len(group_targets),
            car=sum(row["class_name"] == "car" for row in group_targets),
            truck=sum(row["class_name"] == "truck" for row in group_targets),
            all_car_objects=sum(row["class_name"] == "car" for row in group_annotations),
            all_truck_objects=sum(row["class_name"] == "truck" for row in group_annotations),
            other_vehicle_objects=sum(row["class_name"] == "other_vehicle" for row in group_annotations),
            outside_image_objects=sum(row["inside_image"] == 0 for row in group_annotations),
            complete_annotation_photos=sum(row["annotation_complete"] == 1 for row in group_frames),
            incomplete_annotation_photos=sum(row["annotation_complete"] == 0 for row in group_frames),
            confirmed_no_vehicle_photos=sum(row["no_vehicle_confirmed"] == 1 for row in group_frames)))

    sequence_rows: list[dict] = []
    for source in ("mio", "traffic"):
        source_frames = [row for row in frames if row["source"] == source]
        for sequence in sorted({row["sequence"] for row in source_frames}):
            sequence_frames = [row for row in source_frames if row["sequence"] == sequence]
            frame_ids = {row["frame_id"] for row in sequence_frames}
            sequence_targets = [row for row in targets if row["frame_id"] in frame_ids]
            splits = sorted({row["original_split"] for row in sequence_frames})
            sequence_rows.append(dict(
                source=source, camera=sequence_frames[0]["camera"], date=sequence_frames[0]["date"],
                sequence=sequence, photos=len(sequence_frames), splits="|".join(splits),
                sequence_verified=int(sequence != "unknown"),
                crosses_split=int(len(splits) > 1),
                car=sum(row["class_name"] == "car" for row in sequence_targets),
                truck=sum(row["class_name"] == "truck" for row in sequence_targets)))

    frame_sha_groups: dict[str, list[dict]] = defaultdict(list)
    for row in frames:
        frame_sha_groups[row["image_sha256"]].append(row)
    duplicate_content = []
    duplicate_exclusions = []
    role_priority = {"historical_reference": 0, "development": 1, "training": 2}
    for sha, rows in frame_sha_groups.items():
        keys = {(row["source"], row["original_split"], row["photo"]) for row in rows}
        if len(keys) > 1:
            ordered = sorted(rows, key=lambda row: (role_priority[row["purpose"]], row["frame_id"]))
            keeper = ordered[0]
            splits = sorted({row["original_split"] for row in ordered})
            duplicate_content.append(dict(
                image_sha256=sha, count=len(rows), crosses_split=int(len(splits) > 1),
                splits="|".join(splits), keeper_frame_id=keeper["frame_id"],
                excluded_frame_ids=[row["frame_id"] for row in ordered[1:]]))
            for row in ordered:
                row["recommended_role"] = row["purpose"]
                row["duplicate_of_frame_id"] = ""
            for row in ordered[1:]:
                row["recommended_role"] = "exclude_duplicate"
                row["duplicate_of_frame_id"] = keeper["frame_id"]
                duplicate_exclusions.append(dict(
                    frame_id=row["frame_id"], source=row["source"], original_split=row["original_split"],
                    photo=row["photo"], image_sha256=sha, duplicate_of_frame_id=keeper["frame_id"],
                    keeper_split=keeper["original_split"], reason="identical_image_content"))
    for row in frames:
        row.setdefault("recommended_role", row["purpose"])
        row.setdefault("duplicate_of_frame_id", "")

    recommended_group_rows: list[dict] = []
    recommended_keys = sorted({(row["source"], row["recommended_role"], row["date"]) for row in frames})
    for source, role, date in recommended_keys:
        group_frames = [row for row in frames
                        if (row["source"], row["recommended_role"], row["date"]) == (source, role, date)]
        frame_ids = {row["frame_id"] for row in group_frames}
        group_targets = [row for row in targets if row["frame_id"] in frame_ids]
        recommended_group_rows.append(dict(
            source=source, recommended_role=role, date=date,
            cameras=len({row["camera"] for row in group_frames if row["camera"] != "unknown"}),
            sequences=len({row["sequence"] for row in group_frames if row["sequence"] != "unknown"}),
            photos=len(group_frames), registered_targets=len(group_targets),
            car=sum(row["class_name"] == "car" for row in group_targets),
            truck=sum(row["class_name"] == "truck" for row in group_targets),
            complete_annotation_photos=sum(row["annotation_complete"] == 1 for row in group_frames),
            incomplete_annotation_photos=sum(row["annotation_complete"] == 0 for row in group_frames),
            confirmed_no_vehicle_photos=sum(row["no_vehicle_confirmed"] == 1 for row in group_frames)))

    photo_overlap = {}
    for split in ("train", "dev", "holdout"):
        photo_overlap[split] = len({row["photo"] for row in frames if row["source"] == "mio" and row["original_split"] == split})
    traffic_sequence_splits: dict[str, set[str]] = defaultdict(set)
    for row in frames:
        if row["source"] == "traffic":
            traffic_sequence_splits[row["sequence"]].add(row["original_split"])
    crossing_sequences = sorted(sequence for sequence, splits in traffic_sequence_splits.items() if len(splits) > 1)

    source_summary = {}
    for source in ("mio", "traffic"):
        source_frames = [row for row in frames if row["source"] == source]
        source_targets = [row for row in targets if row["source"] == source]
        source_frame_ids = {row["frame_id"] for row in source_frames}
        source_annotations = [row for row in annotations if row["frame_id"] in source_frame_ids]
        source_summary[source] = dict(
            photos=len(source_frames), registered_targets=len(source_targets),
            car=sum(row["class_name"] == "car" for row in source_targets),
            truck=sum(row["class_name"] == "truck" for row in source_targets),
            annotations=len(source_annotations),
            all_car_objects=sum(row["class_name"] == "car" for row in source_annotations),
            all_truck_objects=sum(row["class_name"] == "truck" for row in source_annotations),
            other_vehicle_objects=sum(row["class_name"] == "other_vehicle" for row in source_annotations),
            outside_image_objects=sum(row["inside_image"] == 0 for row in source_annotations),
            complete_annotation_photos=sum(row["annotation_complete"] == 1 for row in source_frames),
            incomplete_annotation_photos=sum(row["annotation_complete"] == 0 for row in source_frames),
            confirmed_no_vehicle_photos=sum(row["no_vehicle_confirmed"] == 1 for row in source_frames),
            cameras=sorted({row["camera"] for row in source_frames}),
            verified_cameras=len({row["camera"] for row in source_frames if row["camera"] != "unknown"}),
            dates=sorted({row["date"] for row in source_frames}),
            verified_dates=len({row["date"] for row in source_frames if row["date"] != "unknown"}),
            sequences=len({row["sequence"] for row in source_frames if row["sequence"] != "unknown"}))

    source_summary["mio"]["archive_train_photos"] = mio_archive_photos
    source_summary["mio"]["archive_gt_photos"] = mio_archive_gt_photos
    source_summary["mio"]["selected_photos"] = len(mio_splits)
    source_summary["mio"]["unselected_archive_photos"] = mio_archive_photos - len(mio_splits)
    traffic_coordinate_correction = dict(
        targets=sum(row["source"] == "traffic" for row in targets),
        json_canvas_differs_from_jpeg=sum(
            row["source"] == "traffic" and (row["annotation_canvas_width"] != row["image_width"]
                                            or row["annotation_canvas_height"] != row["image_height"])
            for row in frames),
        legacy_convention="photos.csv square-normalized values multiplied directly by JPEG width/height",
        correct_convention="invert central-square normalization on the JSON canvas, then scale to JPEG pixels",
        exact_json_matches=sum(row["source"] == "traffic" and bool(row["matched_json_annotation_ids"]) for row in targets),
        annotations_outside_image=sum(row["annotation_origin"] == "traffic/photos/*.json" and row["inside_image"] == 0
                                      for row in annotations))

    history_rows = []
    for name, rows in (("road333", road333_rows), ("independent182", independent_targets)):
        history_rows.append(dict(
            history_set=name, targets=len(rows),
            car=sum(row["class_name"] in {"car", "automobile"} for row in rows),
            truck=sum(row["class_name"] == "truck" for row in rows),
            photos=len({(row["source"], row["photo"]) for row in rows}),
            sources="|".join(sorted({row["source"] for row in rows})),
            dates="|".join(sorted({row["date"] for row in rows}))))
    history_photo_sets = {
        name: {(row["source"], row["photo"]) for row in rows}
        for name, rows in (("road333", road333_rows), ("independent182", independent_targets))}

    summary = dict(
        purpose="Day-1 photo/sequence manifest. Existing train/dev/holdout roles are preserved; historical sets are references, not new final data.",
        inputs=dict(
            mio_splits=str(SPLITS / "mio_splits.csv"), mio_splits_sha256=file_sha256(SPLITS / "mio_splits.csv"),
            traffic_splits=str(SPLITS / "traffic_splits.csv"), traffic_splits_sha256=file_sha256(SPLITS / "traffic_splits.csv"),
            traffic_photos_csv=str(TRAFFIC / "photos.csv"), traffic_photos_csv_sha256=file_sha256(TRAFFIC / "photos.csv"),
            mio_tar=str(MIO_TAR), mio_tar_sha256=file_sha256(MIO_TAR),
            road333_index=str(ROAD333), road333_index_sha256=file_sha256(ROAD333),
            independent_targets=str(INDEPENDENT / "targets.csv"), independent_targets_sha256=file_sha256(INDEPENDENT / "targets.csv"),
            independent_frames=str(INDEPENDENT / "frames.csv"), independent_frames_sha256=file_sha256(INDEPENDENT / "frames.csv")),
        totals=dict(photos=len(frames), registered_targets=len(targets), annotations=len(annotations),
                    confirmed_no_vehicle_photos=sum(row["no_vehicle_confirmed"] == 1 for row in frames)),
        sources=source_summary,
        traffic_coordinate_correction=traffic_coordinate_correction,
        history=history_rows,
        history_photo_overlap=len(history_photo_sets["road333"] & history_photo_sets["independent182"]),
        duplicate_content_groups=duplicate_content,
        duplicate_content_cross_split_groups=sum(row["crosses_split"] for row in duplicate_content),
        recommended_training_exclusions=len(duplicate_exclusions),
        recommended_training_photos=sum(row["recommended_role"] == "training" for row in frames),
        sequence_checks=dict(
            mio_photo_partition=photo_overlap,
            traffic_sequences=len(traffic_sequence_splits),
            traffic_sequences_crossing_split=crossing_sequences,
            traffic_dates_crossing_split=sorted({row["date"] for row in frames
                if row["source"] == "traffic" and row["original_split"] != "unassigned"
                and len({frame["original_split"] for frame in frames
                         if frame["source"] == "traffic" and frame["date"] == row["date"]
                         and frame["original_split"] != "unassigned"}) > 1})),
        final_evaluation=dict(
            unused_night_groups=0,
            unused_photos_same_training_date=sum(row["original_split"] == "unassigned" for row in frames),
            reason="All seven local TrafficNight dates already occur in training, development, or the historical 333-target holdout. The one additional local photo is from the 2023-10-29 training date and is not an independent final group.",
            labels_separated=False,
            no_vehicle_confirmation_available=False),
        limitations=[
            "MIO filenames and the local tar do not provide reliable camera, date, or video-sequence metadata; only photo identity is verified.",
            "TrafficNight JSON provides all annotated vehicle polygons; the 437 registered targets are selected object boxes and are not the complete object count.",
            "TrafficNight has three coordinate schemas: validate.py consumed central-square normalized values as pixels; historical_* is the later pixelized convention; left/top/width/height is the corrected JPEG box. Exact old reproduction must use the independent targets.csv values.",
            "No current photo is manually confirmed as a no-vehicle night frame. Missing annotations are not treated as negatives.",
            "The existing 333-target holdout and 182-target development set remain historical references and are not new final evaluation data."])

    write_csv(OUT / "frames.csv", frames)
    write_csv(OUT / "targets.csv", targets)
    write_csv(OUT / "annotations.csv", annotations)
    write_csv(OUT / "group_counts.csv", group_rows)
    write_csv(OUT / "recommended_group_counts.csv", recommended_group_rows)
    write_csv(OUT / "duplicate_exclusions.csv", duplicate_exclusions)
    write_csv(OUT / "sequences.csv", sequence_rows)
    write_json(OUT / "manifest.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
