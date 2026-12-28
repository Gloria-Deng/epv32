#!/usr/bin/env python3
"""Recompute the day-1 counts and re-read every listed raw image."""
from __future__ import annotations

import csv
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
BENCH = ROOT / "03_实验与结果/results/bench"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def payload_sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    frames = read_csv(OUT / "frames.csv")
    targets = read_csv(OUT / "targets.csv")
    annotations = read_csv(OUT / "annotations.csv")
    groups = read_csv(OUT / "group_counts.csv")
    recommended = read_csv(OUT / "recommended_group_counts.csv")
    exclusions = read_csv(OUT / "duplicate_exclusions.csv")
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    road333 = read_csv(BENCH / "road333_attribution/road333_index.csv")
    independent = read_csv(BENCH / "road_followup_independent_20261206/targets.csv")

    checks = {}
    checks["frame_count"] = len(frames) == 1354
    checks["target_count"] = len(targets) == 1517
    checks["annotation_count"] = len(annotations) == 8856
    checks["unique_frame_ids"] = len({row["frame_id"] for row in frames}) == len(frames)
    checks["unique_target_ids"] = len({row["target_id"] for row in targets}) == len(targets)
    frame_by_id = {row["frame_id"]: row for row in frames}
    target_by_id = {row["target_id"]: row for row in targets}
    checks["target_frames_exist"] = all(row["frame_id"] in frame_by_id for row in targets)
    checks["annotation_frames_exist"] = all(row["frame_id"] in frame_by_id for row in annotations)
    checks["registered_annotations_match_targets"] = all(
        row["registered_target_id"] in target_by_id for row in annotations if row["is_registered_target"] == "1")

    per_frame_targets = Counter(row["frame_id"] for row in targets)
    checks["frame_target_counts"] = all(
        per_frame_targets[row["frame_id"]] == int(row["registered_target_count"]) for row in frames)
    per_frame_registered_annotations = Counter(
        row["frame_id"] for row in annotations if row["is_registered_target"] == "1")
    checks["mio_frame_annotation_counts"] = all(
        per_frame_registered_annotations[row["frame_id"]] == int(row["registered_target_count"])
        for row in frames if row["source"] == "mio")
    annotation_by_id = {row["annotation_id"]: row for row in annotations}
    context_checks = []
    for row in targets:
        if row["source"] != "traffic":
            continue
        matched_ids = row["matched_json_annotation_ids"].split("|")
        matched = [annotation_by_id[item] for item in matched_ids]
        context_checks.append(len(matched) == 1 and all(
            item["frame_id"] == row["frame_id"] and int(item["label"]) == int(row["label"])
            and max(abs(float(item[key]) - float(row[key])) for key in ("left", "top", "width", "height")) <= 1e-6
            for item in matched))
    checks["traffic_target_boxes_match_json_objects"] = all(context_checks)
    checks["traffic_coordinate_correction_count"] = manifest["traffic_coordinate_correction"]["exact_json_matches"] == 437
    checks["traffic_json_canvas_mismatch_photos"] = manifest["traffic_coordinate_correction"]["json_canvas_differs_from_jpeg"] == 8

    history_counts = Counter(row["history_set"] for row in targets if row["history_set"])
    checks["road333_count"] = history_counts["road333"] == 333
    checks["independent182_count"] = history_counts["independent182"] == 182
    road333_ids = {row["road_target_id"] for row in road333}
    independent_ids = {row["target_id"] for row in independent}
    checks["road333_ids_exact"] = {row["target_id"] for row in targets if row["history_set"] == "road333"} == road333_ids
    checks["independent182_ids_exact"] = {row["target_id"] for row in targets if row["history_set"] == "independent182"} == independent_ids
    road333_photos = {(row["source"], row["photo"]) for row in road333}
    independent_photos = {(row["source"], row["photo"]) for row in independent}
    checks["history_photo_disjoint"] = not (road333_photos & independent_photos)

    group_sums = Counter()
    for row in groups:
        group_sums["photos"] += int(row["photos"])
        group_sums["registered_targets"] += int(row["registered_targets"])
        group_sums["car"] += int(row["car"])
        group_sums["truck"] += int(row["truck"])
    checks["group_photo_sum"] = group_sums["photos"] == len(frames)
    checks["group_target_sum"] = group_sums["registered_targets"] == len(targets)
    checks["group_class_sum"] = group_sums["car"] + group_sums["truck"] == len(targets)
    recommended_sums = Counter()
    for row in recommended:
        recommended_sums["photos"] += int(row["photos"])
        recommended_sums["registered_targets"] += int(row["registered_targets"])
    checks["recommended_photo_sum"] = recommended_sums["photos"] == len(frames)
    checks["recommended_target_sum"] = recommended_sums["registered_targets"] == len(targets)
    checks["training_exclusions"] = len(exclusions) == 13
    checks["recommended_training_photos"] = sum(row["recommended_role"] == "training" for row in frames) == 947
    checks["excluded_frames_are_training_duplicates"] = all(
        row["original_split"] == "train" and frame_by_id[row["frame_id"]]["recommended_role"] == "exclude_duplicate"
        for row in exclusions)

    traffic_sequence_splits = defaultdict(set)
    traffic_date_splits = defaultdict(set)
    for row in frames:
        if row["source"] == "traffic" and row["original_split"] != "unassigned":
            traffic_sequence_splits[row["sequence"]].add(row["original_split"])
            traffic_date_splits[row["date"]].add(row["original_split"])
    checks["traffic_sequences_single_split"] = all(len(values) == 1 for values in traffic_sequence_splits.values())
    checks["traffic_dates_single_split"] = all(len(values) == 1 for values in traffic_date_splits.values())
    checks["traffic_photo_count"] = sum(row["source"] == "traffic" for row in frames) == 274
    checks["traffic_json_annotation_count"] = sum(
        row["annotation_origin"] == "traffic/photos/*.json" for row in annotations) == 5130
    checks["unused_photo_same_training_date"] = sum(row["original_split"] == "unassigned" for row in frames) == 1
    checks["no_confirmed_negative_frames"] = all(row["no_vehicle_confirmed"] == "0" for row in frames)
    checks["traffic_annotation_complete"] = all(
        row["annotation_complete"] == "1" for row in frames if row["source"] == "traffic")
    checks["mio_annotation_complete"] = all(
        row["annotation_complete"] == "1" for row in frames if row["source"] == "mio")

    sha_groups = defaultdict(list)
    for row in frames:
        sha_groups[row["image_sha256"]].append(row)
    duplicate_pairs = sum(len(rows) - 1 for rows in sha_groups.values() if len(rows) > 1)
    checks["duplicate_pair_count"] = duplicate_pairs == 13
    checks["cross_split_duplicate_count"] = manifest["duplicate_content_cross_split_groups"] == 5

    raw_mismatches = []
    mio_frames = [row for row in frames if row["source"] == "mio"]
    with tarfile.open(manifest["inputs"]["mio_tar"], "r:") as tar:
        members = {member.name: member for member in tar.getmembers() if member.isfile()}
        for row in mio_frames:
            payload = tar.extractfile(members[row["archive_member"]]).read()
            with Image.open(BytesIO(payload)) as opened:
                size = opened.size
            if payload_sha(payload) != row["image_sha256"] or size != (int(row["image_width"]), int(row["image_height"])):
                raw_mismatches.append(row["frame_id"])
    for row in frames:
        if row["source"] != "traffic":
            continue
        payload = Path(row["image_path"]).read_bytes()
        with Image.open(BytesIO(payload)) as opened:
            size = opened.size
        if payload_sha(payload) != row["image_sha256"] or size != (int(row["image_width"]), int(row["image_height"])):
            raw_mismatches.append(row["frame_id"])
    checks["all_raw_images_match"] = not raw_mismatches

    source_counts = {}
    for source in ("mio", "traffic"):
        source_frames = [row for row in frames if row["source"] == source]
        source_targets = [row for row in targets if row["source"] == source]
        source_counts[source] = dict(
            photos=len(source_frames), targets=len(source_targets),
            car=sum(row["class_name"] == "car" for row in source_targets),
            truck=sum(row["class_name"] == "truck" for row in source_targets))
    checks["source_counts_match_manifest"] = source_counts == {
        source: dict(photos=manifest["sources"][source]["photos"],
                     targets=manifest["sources"][source]["registered_targets"],
                     car=manifest["sources"][source]["car"],
                     truck=manifest["sources"][source]["truck"])
        for source in ("mio", "traffic")}

    result = dict(
        status="pass" if all(checks.values()) else "fail",
        checks=checks,
        failed_checks=[name for name, passed in checks.items() if not passed],
        raw_image_mismatches=raw_mismatches,
        recomputed=dict(
            photos=len(frames), targets=len(targets), annotations=len(annotations),
            group_sums=dict(group_sums), recommended_sums=dict(recommended_sums),
            source_counts=source_counts,
            history_targets=dict(history_counts),
            traffic_sequences=len(traffic_sequence_splits),
            traffic_local_sequences=len({row["sequence"] for row in frames if row["source"] == "traffic"}),
            traffic_dates=len(traffic_date_splits),
            duplicate_pairs=duplicate_pairs,
            traffic_targets_matched_to_json=sum(bool(row["matched_json_annotation_ids"]) for row in targets if row["source"] == "traffic"),
            traffic_json_canvas_mismatch_photos=sum(
                row["source"] == "traffic" and (row["annotation_canvas_width"] != row["image_width"]
                                                or row["annotation_canvas_height"] != row["image_height"])
                for row in frames),
            confirmed_no_vehicle_photos=sum(int(row["no_vehicle_confirmed"]) for row in frames)))
    (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
