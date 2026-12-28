#!/usr/bin/env python3
"""Align the 333 fixed holdout inputs with original photos, annotations and board output."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tarfile
from collections import Counter, defaultdict
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205")]
from vehicle_locator import decoded_rgb

DATA = Path("E:/codexproject/epv32_diverse_truck_sources_20261205")
TRAFFIC = Path("E:/codexproject/epv32_night_vehicle_20261205/traffic")
MIO_TAR = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"
LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_eval_groups_20261205/aerial_locator.csv"
DAY4 = ROOT / "03_实验与结果/results/bench/image_vehicle_selective_20261206/day4_frames.csv"
BOARD_ARCHIVE = ROOT / "03_实验与结果/results/bench/image_conv1_4x4_20261206/independent_recheck.zip"
BOARD_RERUN = ROOT / "03_实验与结果/results/bench/next10_delivery_20261216/original_2x3_333.csv"
COMBINED = DATA / "diverse_holdout_combined.npz"
CLASSES = {1: "automobile", 9: "truck"}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def box_from_parts(parts):
    return tuple(float(v) for v in parts)


def main():
    with np.load(COMBINED, allow_pickle=False) as stored:
        ids, labels, images = stored["ids"], stored["labels"], stored["images"]
    assert len(ids) == len(labels) == len(images) == 333

    split_rows = {}
    for source, filename in (("mio", "mio_splits.csv"), ("traffic", "traffic_splits.csv")):
        for row in read_csv(DATA / filename):
            if row["split"] == "holdout":
                assert row["id"] not in split_rows
                split_rows[row["id"]] = (source, row)
    assert set(ids) == set(split_rows)

    locator_rows = read_csv(LOCATOR)
    locator = {r["box_id"]: r for r in locator_rows if r["split"] == "holdout"}
    assert set(locator) == set(ids)

    photo_meta = {}
    for row in read_csv(TRAFFIC / "photos.csv"):
        key = "|".join((row["group"], row["frame"], row["photo"], row["target"], row["label"]))
        photo_meta[key] = row

    day4 = {}
    frame_annotated = defaultdict(dict)
    for row in read_csv(DAY4):
        if row["split"] == "holdout" and row["variant"].startswith("annotated_"):
            frame_annotated[(row["source"], row["photo"])][int(row["variant"].split("_")[1])] = row
    for (source, photo), values in frame_annotated.items():
        assert set(values) == set(range(len(values)))

    with ZipFile(BOARD_ARCHIVE) as archive:
        board_bytes = archive.read("vehicle.csv")
    board_rows = list(csv.DictReader(StringIO(board_bytes.decode("utf-8-sig"))))
    board_rerun = read_csv(BOARD_RERUN)
    assert len(board_rows) == len(board_rerun) == 333
    board = {int(r["index"]): r for r in board_rows}
    rerun = {int(r["index"]): r for r in board_rerun}
    assert set(board) == set(rerun) == set(range(333))

    mio_annotations = defaultdict(list)
    mio_members = {}
    with tarfile.open(MIO_TAR, "r:") as tar:
        gt = tar.extractfile("MIO-TCD-Localization/gt_train.csv").read().decode("utf-8").splitlines()
        wanted_mio = {str(v) for v, src in zip(ids, [split_rows[str(v)][0] for v in ids]) if src == "mio"}
        for line in gt:
            parts = line.split(",")
            if len(parts) >= 6 and parts[0] + ".jpg" in wanted_mio:
                mio_annotations[parts[0] + ".jpg"].append({
                    "category": parts[1], "left": int(parts[2]), "top": int(parts[3]),
                    "right": int(parts[4]), "bottom": int(parts[5]),
                })
        for member in tar.getmembers():
            name = Path(member.name).name
            if name in wanted_mio and member.name.endswith(".jpg"):
                mio_members[name] = member

        frame_counts = Counter()
        records = []
        all_boxes = {}
        for index, (target_id, label) in enumerate(zip(ids, labels)):
            target_id = str(target_id)
            label = int(label)
            source, split = split_rows[target_id]
            assert int(split["label"]) == label
            board_row = board[index]
            rerun_row = rerun[index]
            assert int(board_row["label"]) == label == int(rerun_row["label"])
            common = {
                "road_target_id": f"R{index + 1:03d}", "npz_index": index,
                "source": source, "split": split["split"], "npz_id": target_id,
                "group": split.get("group", target_id), "date": split.get("date", "unknown"),
                "frame": split.get("frame", target_id), "photo": split["photo"],
                "target": split.get("target", "single"), "target_number": 0,
                "label": label, "class_name": CLASSES[label],
                "original_framing": "ordinary" if source == "mio" else "marked",
                "board_index": int(board_row["index"]), "board_label": int(board_row["label"]),
                "board_final_prediction": int(board_row["final_prediction"]),
                "board_correct": int(int(board_row["final_prediction"]) == label),
                "board_image_cycles": int(board_row["image_cycles"]),
                "board_rerun_final_prediction": int(rerun_row["final_prediction"]),
            }
            for class_index, class_name in enumerate(("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")):
                common[f"board_score_{class_name}"] = int(board_row[f"final_{class_name}"])
            if source == "mio":
                member = mio_members[target_id]
                payload = tar.extractfile(member).read()
                with Image.open(BytesIO(payload)) as opened:
                    photo = decoded_rgb(opened)
                    width, height = photo.size
                span = min(width, height)
                left0, top0 = (width - span) / 2, (height - span) / 2
                candidates = []
                for box in mio_annotations[target_id]:
                    overlap = max(0., min(box["right"], left0 + span) - max(box["left"], left0)) * \
                              max(0., min(box["bottom"], top0 + span) - max(box["top"], top0))
                    candidates.append((overlap, box))
                overlap, selected = max(candidates, key=lambda item: item[0])
                manual = (selected["left"], selected["top"],
                          selected["right"] - selected["left"], selected["bottom"] - selected["top"])
                common.update({
                    "image_path": str(MIO_TAR), "archive_member": member.name,
                    "image_width": width, "image_height": height,
                    "mio_annotated_box_count": len(candidates),
                    "mio_selected_category": selected["category"],
                    "mio_selected_center_square_overlap": overlap,
                })
                all_boxes[target_id] = mio_annotations[target_id]
                frame_key = (source, target_id)
            else:
                image_path = TRAFFIC / "photos" / target_id.split("|")[4]
                with Image.open(image_path) as opened:
                    photo = decoded_rgb(opened)
                    width, height = photo.size
                parts = target_id.split("|")
                key = "|".join((parts[1], parts[3], parts[4], parts[6].split("=", 1)[1], parts[7].split("=", 1)[1]))
                meta = photo_meta[key]
                manual = tuple(float(meta[k]) * size for k, size in
                               (("x", width), ("y", height), ("width", width), ("height", height)))
                common.update({
                    "image_path": str(image_path), "archive_member": "",
                    "image_width": width, "image_height": height,
                    "mio_annotated_box_count": "", "mio_selected_category": "",
                    "mio_selected_center_square_overlap": "",
                })
                frame_key = (source, split["frame"], split["photo"])
            frame_counts[frame_key] += 1
            common["target_number"] = frame_counts[frame_key]
            left, top, box_width, box_height = manual
            common.update({
                "manual_left": left, "manual_top": top,
                "manual_width": box_width, "manual_height": box_height,
                "manual_cx": (left + box_width / 2) / width,
                "manual_cy": (top + box_height / 2) / height,
                "manual_w_norm": box_width / width, "manual_h_norm": box_height / height,
                "locator_box_id": locator[target_id]["box_id"],
                "locator_found_historical": int(locator[target_id]["locator_found"]),
                "locator_detections_historical": int(locator[target_id]["detections"]),
                "locator_state_historical": locator[target_id]["state"],
            })
            if source == "traffic":
                annotated = frame_annotated[(source, split["photo"])]
                matching = [i for i, row in annotated.items()
                            if int(row["label"]) == label and
                            abs(float(row["confidence"]) - float(locator[target_id]["chosen_confidence"])) < 1e-12]
                # The annotated row is identified by original target order within this frame.
                ordered_ids = [r["id"] for r in read_csv(DATA / "traffic_splits.csv")
                               if r["split"] == "holdout" and r["frame"] == split["frame"] and r["photo"] == split["photo"]]
                annotated_index = ordered_ids.index(target_id)
                assert annotated_index in annotated
                common["day4_annotated_variant"] = f"annotated_{annotated_index}"
                common["day4_annotated_argmax_historical"] = int(annotated[annotated_index]["argmax"])
                common["day4_annotated_truck_score_historical"] = int(annotated[annotated_index]["truck_score"])
                common["day4_annotated_car_score_historical"] = int(annotated[annotated_index]["car_score"])
            else:
                common["day4_annotated_variant"] = "annotated_0"
                row = frame_annotated[(source, split["photo"])][0]
                common["day4_annotated_argmax_historical"] = int(row["argmax"])
                common["day4_annotated_truck_score_historical"] = int(row["truck_score"])
                common["day4_annotated_car_score_historical"] = int(row["car_score"])
            records.append(common)

    write_csv(OUT / "road333_index.csv", records)
    with (OUT / "mio_all_annotations.json").open("w", encoding="utf-8") as stream:
        json.dump(all_boxes, stream, ensure_ascii=False, indent=2)

    source_counts = Counter(r["source"] for r in records)
    class_counts = Counter(r["class_name"] for r in records)
    frame_count = len({(r["source"], r["frame"], r["photo"]) for r in records})
    summary = {
        "rows": len(records), "unique_npz_ids": len({r["npz_id"] for r in records}),
        "frames": frame_count, "source_counts": dict(source_counts), "class_counts": dict(class_counts),
        "board_reference_correct": sum(r["board_correct"] for r in records),
        "board_reference_correct_by_class": dict(Counter(r["class_name"] for r in records if r["board_correct"])),
        "board_rerun_correct": sum(int(r["board_rerun_final_prediction"]) == r["label"] for r in records),
        "combined_sha256": hashlib.sha256(COMBINED.read_bytes()).hexdigest(),
        "board_reference_sha256": hashlib.sha256(board_bytes).hexdigest(),
        "board_rerun_sha256": hashlib.sha256(BOARD_RERUN.read_bytes()).hexdigest(),
        "image_sizes": dict(Counter(f"{r['image_width']}x{r['image_height']}" for r in records)),
        "source_order": ["mio"] * 108 + ["traffic"] * 225,
        "notes": "board index maps directly to diverse_holdout_combined.npz ids; no board run was performed by the road task.",
    }
    assert summary["rows"] == summary["unique_npz_ids"] == 333
    assert summary["frames"] == 241
    assert summary["class_counts"] == {"automobile": 187, "truck": 146}
    assert summary["source_counts"] == {"mio": 108, "traffic": 225}
    (OUT / "day1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
