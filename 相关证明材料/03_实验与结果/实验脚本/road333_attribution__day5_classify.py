#!/usr/bin/env python3
"""Classify archived, manual-box and automatic views with the fixed 12x12 model."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools"),
                str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205")]
from autotile.parser import load_model
from tools.cifar_quadrants import int8_parameters, load_head, scores_from_features
from tools.cifar_pixels import area_pixels, quantized_pixels
from train_cifar_int8 import forward_int8
from train_truck_diverse_retained import as_pixels
from aerial_crop import AERIAL_CONFIDENCE, aerial_detail, aerial_region
from vehicle_locator import decoded_rgb

MODEL = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
COMBINED = Path("E:/codexproject/epv32_diverse_truck_sources_20261205/diverse_holdout_combined.npz")
DAY4 = ROOT / "03_实验与结果/results/bench/image_vehicle_selective_20261206/day4_frames.csv"
MIO_TAR = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify(rgb):
    pixels = as_pixels(rgb)
    _, layers = forward_int8(pixels.numpy(), PARAMETERS, want_layers=True)
    scores = scores_from_features(layers["l2"], HEAD)
    sent = layers["a0"][:, :, :, :3]
    direct = quantized_pixels(area_pixels(rgb.transpose(0, 3, 1, 2), 12)).transpose(0, 2, 3, 1)
    assert np.array_equal(sent, direct)
    return sent, scores.astype(np.int16)


def score_fields(scores):
    return {f"score_{name}": int(value) for name, value in zip(CLASS_NAMES, scores)}


def first_mismatch(rows, reference, reference_key, view):
    for row in rows:
        old = reference[row["npz_id"]]
        if row["prediction"] != int(old[reference_key]):
            return {
                "road_target_id": row["road_target_id"], "npz_id": row["npz_id"], "view": view,
                "image_width": row["image_width"], "image_height": row["image_height"],
                "manual_left": row["manual_left"], "manual_top": row["manual_top"],
                "manual_width": row["manual_width"], "manual_height": row["manual_height"],
                "current_prediction": row["prediction"], "historical_prediction": int(old[reference_key]),
                "current_scores": [row[f"score_{name}"] for name in CLASS_NAMES],
                "historical_scores_available": {key: old[key] for key in ("truck_score", "car_score", "background_max", "max_score", "min_score") if key in old},
                "current_int8_sha256": row["int8_sha256"],
            }
    return None


def main():
    global PARAMETERS, HEAD
    graph = load_model(str(MODEL / "cifar_int8.h"), str(ROOT))
    PARAMETERS = int8_parameters(graph.graph)
    HEAD = load_head(MODEL / "cifar_quadrants.npz")
    index = read_csv(OUT / "road333_index.csv")
    day3 = {r["road_target_id"]: r for r in read_csv(OUT / "day3_targets.csv")}
    frames = read_csv(OUT / "day3_frames.csv")
    by_frame = defaultdict(list)
    for row in index:
        row["label"] = int(row["label"])
        by_frame[(row["source"], row["frame"], row["photo"])].append(row)
    assert len(frames) == len(by_frame) == 241

    day4_manual = {}
    day4_auto = {}
    for row in read_csv(DAY4):
        if row["split"] != "holdout":
            continue
        if row["variant"].startswith("annotated_"):
            day4_manual[(row["source"], row["photo"], row["variant"])] = row
        elif row["variant"] == "locator_box":
            day4_auto[(row["source"], row["photo"])] = row

    with np.load(COMBINED, allow_pickle=False) as stored:
        archive_rgb = stored["images"].copy()
        archive_labels = stored["labels"].copy()
        archive_ids = stored["ids"].copy()
    assert np.array_equal(archive_labels, np.asarray([r["label"] for r in index]))

    manual_rgb = np.empty_like(archive_rgb)
    auto_rgb = np.empty((len(frames), 32, 32, 3), dtype=np.uint8)
    frame_lookup = {(r["source"], r["frame"], r["photo"]): r for r in frames}
    ordered_frame_keys = sorted(by_frame)
    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(m.name).name: m for m in tar.getmembers()
                   if m.name.endswith(".jpg") and "/train/" in m.name}
        for frame_index, frame_key in enumerate(ordered_frame_keys):
            source, frame_id, photo_name = frame_key
            targets = by_frame[frame_key]
            first = targets[0]
            if source == "mio":
                payload = tar.extractfile(members[photo_name]).read()
                opened = Image.open(BytesIO(payload))
            else:
                opened = Image.open(first["image_path"])
            with opened:
                photo = decoded_rgb(opened).copy()
            frame = frame_lookup[frame_key]
            estimate = tuple(float(frame[k]) for k in ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence"))
            auto_rgb[frame_index] = aerial_detail(photo, estimate, AERIAL_CONFIDENCE)
            for target in targets:
                box = tuple(float(target[k]) for k in ("manual_left", "manual_top", "manual_width", "manual_height"))
                manual_rgb[int(target["npz_index"])] = aerial_region(photo, box)
            if (frame_index + 1) % 40 == 0 or frame_index == 0:
                print(f"prepared frame {frame_index + 1}/241", flush=True)

    archive_int8, archive_scores = classify(archive_rgb)
    manual_int8, manual_scores = classify(manual_rgb)
    auto_int8, auto_scores = classify(auto_rgb)
    archive_pred = archive_scores.argmax(1)
    manual_pred = manual_scores.argmax(1)
    auto_pred = auto_scores.argmax(1)

    auto_frame_ids = np.asarray([f"{source}|{frame}|{photo}" for source, frame, photo in ordered_frame_keys], dtype=np.str_)
    manual_ids = np.asarray([r["road_target_id"] for r in index], dtype=np.str_)
    np.savez_compressed(OUT / "archived_views.npz", pixels=archive_int8, expected_scores=archive_scores, ids=archive_ids)
    np.savez_compressed(OUT / "manual_views.npz", pixels=manual_int8, expected_scores=manual_scores, ids=manual_ids)
    np.savez_compressed(OUT / "auto_views.npz", pixels=auto_int8, expected_scores=auto_scores, ids=auto_frame_ids)
    np.savez_compressed(OUT / "day5_rgb_views.npz", archived=archive_rgb, manual=manual_rgb, auto=auto_rgb,
                        auto_ids=auto_frame_ids, manual_ids=manual_ids)

    records = []
    for variant, pixels, scores, predictions in (
        ("archived", archive_int8, archive_scores, archive_pred),
        ("manual", manual_int8, manual_scores, manual_pred),
    ):
        for row, sent, values, prediction in zip(index, pixels, scores, predictions):
            target = day3[row["road_target_id"]]
            record = {
                "road_target_id": row["road_target_id"], "npz_index": row["npz_index"], "npz_id": row["npz_id"],
                "view": variant, "view_index": row["npz_index"], "source": row["source"], "frame": row["frame"],
                "photo": row["photo"], "target_number": row["target_number"], "label": row["label"],
                "class_name": row["class_name"], "prediction": int(prediction),
                "predicted_class_name": CLASS_NAMES[int(prediction)], "correct": int(int(prediction) == row["label"]),
                "old_rule_selected": int(target["old_rule_matched"]), "geometric_selected": int(target["geometric_matched"]),
                "image_width": row["image_width"], "image_height": row["image_height"],
                "manual_left": row["manual_left"], "manual_top": row["manual_top"],
                "manual_width": row["manual_width"], "manual_height": row["manual_height"],
                "int8_sha256": hashlib.sha256(sent.tobytes()).hexdigest(),
                "rgb_sha256": hashlib.sha256((archive_rgb if variant == "archived" else manual_rgb)[int(row["npz_index"])].tobytes()).hexdigest(),
            }
            record.update(score_fields(values))
            records.append(record)

    auto_frame_records = []
    for frame_index, frame_key in enumerate(ordered_frame_keys):
        source, frame_id, photo_name = frame_key
        frame = frame_lookup[frame_key]
        targets = by_frame[frame_key]
        primary = targets[0]
        record = {
            "frame_number": frame_index + 1, "frame_id": auto_frame_ids[frame_index],
            "source": source, "frame": frame_id, "photo": photo_name, "target_count": len(targets),
            "primary_road_target_id": primary["road_target_id"], "primary_label": primary["label"],
            "prediction": int(auto_pred[frame_index]), "predicted_class_name": CLASS_NAMES[int(auto_pred[frame_index])],
            "primary_correct": int(int(auto_pred[frame_index]) == primary["label"]),
            "locator_found": frame["locator_found"], "returned_full_image": frame["returned_full_image"],
            "chosen_confidence": frame["chosen_confidence"], "int8_sha256": hashlib.sha256(auto_int8[frame_index].tobytes()).hexdigest(),
            "rgb_sha256": hashlib.sha256(auto_rgb[frame_index].tobytes()).hexdigest(),
        }
        record.update(score_fields(auto_scores[frame_index]))
        auto_frame_records.append(record)
        for row in targets:
            target = day3[row["road_target_id"]]
            item = {
                "road_target_id": row["road_target_id"], "npz_index": row["npz_index"], "npz_id": row["npz_id"],
                "view": "auto", "view_index": frame_index, "source": source, "frame": frame_id,
                "photo": photo_name, "target_number": row["target_number"], "label": row["label"],
                "class_name": row["class_name"], "prediction": int(auto_pred[frame_index]),
                "predicted_class_name": CLASS_NAMES[int(auto_pred[frame_index])],
                "correct": int(int(auto_pred[frame_index]) == row["label"]),
                "old_rule_selected": int(target["old_rule_matched"]), "geometric_selected": int(target["geometric_matched"]),
                "image_width": row["image_width"], "image_height": row["image_height"],
                "manual_left": row["manual_left"], "manual_top": row["manual_top"],
                "manual_width": row["manual_width"], "manual_height": row["manual_height"],
                "int8_sha256": hashlib.sha256(auto_int8[frame_index].tobytes()).hexdigest(),
                "rgb_sha256": hashlib.sha256(auto_rgb[frame_index].tobytes()).hexdigest(),
            }
            item.update(score_fields(auto_scores[frame_index]))
            records.append(item)

    write_csv(OUT / "day5_views.csv", records)
    write_csv(OUT / "day5_auto_frames.csv", auto_frame_records)

    traffic_indices = np.asarray([i for i, row in enumerate(index) if row["source"] == "traffic"])
    traffic_int8_equal = np.all(manual_int8[traffic_indices] == archive_int8[traffic_indices], axis=(1, 2, 3))
    traffic_score_equal = np.all(manual_scores[traffic_indices] == archive_scores[traffic_indices], axis=1)
    manual_by_id = {r["road_target_id"]: r for r in records if r["view"] == "manual"}
    auto_by_id = {r["road_target_id"]: r for r in records if r["view"] == "auto"}
    archived_by_id = {r["road_target_id"]: r for r in records if r["view"] == "archived"}
    manual_rows = [manual_by_id[r["road_target_id"]] for r in index]
    auto_rows = [auto_by_id[r["road_target_id"]] for r in index]
    archived_rows = [archived_by_id[r["road_target_id"]] for r in index]

    board = {int(r["npz_index"]): r for r in index}
    archived_board_differences = []
    for row in archived_rows:
        old = board[int(row["npz_index"])]
        current_scores = [row[f"score_{name}"] for name in CLASS_NAMES]
        old_scores = [int(old[f"board_score_{name}"]) for name in CLASS_NAMES]
        if current_scores != old_scores or row["prediction"] != int(old["board_final_prediction"]):
            archived_board_differences.append(row["road_target_id"])

    manual_historical_argmax_diff = []
    manual_historical_partial_score_diff = []
    for row in manual_rows:
        target = index[int(row["npz_index"])]
        old = day4_manual[(row["source"], row["photo"], target["day4_annotated_variant"])]
        if row["prediction"] != int(old["argmax"]):
            manual_historical_argmax_diff.append(row["road_target_id"])
        partial = (row["score_truck"], row["score_automobile"],
                   max(row[f"score_{name}"] for name in CLASS_NAMES if name not in ("automobile", "truck")),
                   max(row[f"score_{name}"] for name in CLASS_NAMES), min(row[f"score_{name}"] for name in CLASS_NAMES))
        old_partial = (int(old["truck_score"]), int(old["car_score"]), int(old["background_max"]), int(old["max_score"]), int(old["min_score"]))
        if partial != old_partial:
            manual_historical_partial_score_diff.append(row["road_target_id"])

    auto_historical_argmax_diff = []
    for frame_record in auto_frame_records:
        old = day4_auto[(frame_record["source"], frame_record["photo"])]
        if frame_record["prediction"] != int(old["argmax"]):
            auto_historical_argmax_diff.append(frame_record["primary_road_target_id"])

    def mismatch_detail(target_id):
        row = next(r for r in records if r["road_target_id"] == target_id)
        target = index[int(row["npz_index"])]
        variant_index = int(row["view_index"])
        pixels = {"archived": archive_int8, "manual": manual_int8, "auto": auto_int8}[row["view"]][variant_index]
        return {
            "road_target_id": target_id, "npz_id": row["npz_id"], "view": row["view"],
            "image_width": row["image_width"], "image_height": row["image_height"],
            "manual_left": row["manual_left"], "manual_top": row["manual_top"],
            "manual_width": row["manual_width"], "manual_height": row["manual_height"],
            "current_prediction": row["prediction"], "current_scores": [row[f"score_{name}"] for name in CLASS_NAMES],
            "int8": pixels.tolist(),
        }

    summary = {
        "model": str(MODEL), "model_cifar_int8_sha256": hashlib.sha256((MODEL / "cifar_int8.h").read_bytes()).hexdigest(),
        "model_head_sha256": hashlib.sha256((MODEL / "cifar_quadrants.npz").read_bytes()).hexdigest(),
        "archived_correct": int(np.sum(archive_pred == archive_labels)),
        "archived_correct_by_class": dict(Counter(CLASS_NAMES[int(label)] for label, pred in zip(archive_labels, archive_pred) if label == pred)),
        "manual_correct": int(np.sum(manual_pred == archive_labels)),
        "manual_correct_by_source": dict(Counter(index[i]["source"] for i in range(333) if manual_pred[i] == archive_labels[i])),
        "manual_correct_by_class": dict(Counter(CLASS_NAMES[int(label)] for label, pred in zip(archive_labels, manual_pred) if label == pred)),
        "auto_correct_by_class_name": int(sum(r["correct"] for r in auto_rows)),
        "auto_correct_by_source": dict(Counter(r["source"] for r in auto_rows if r["correct"])),
        "auto_correct_but_not_selected_old_rule": int(sum(r["correct"] and not r["old_rule_selected"] for r in auto_rows)),
        "auto_correct_and_selected_old_rule": int(sum(r["correct"] and r["old_rule_selected"] for r in auto_rows)),
        "auto_correct_but_not_selected_geometric": int(sum(r["correct"] and not r["geometric_selected"] for r in auto_rows)),
        "auto_frames": len(auto_frame_records), "auto_classifications": len(auto_frame_records),
        "archived_board_score_or_prediction_differences": archived_board_differences,
        "manual_historical_argmax_differences": manual_historical_argmax_diff,
        "manual_historical_partial_score_differences": manual_historical_partial_score_diff,
        "auto_historical_argmax_differences": auto_historical_argmax_diff,
        "traffic_manual_int8_equal_to_archived": int(np.sum(traffic_int8_equal)),
        "traffic_manual_int8_mismatches": int(225 - np.sum(traffic_int8_equal)),
        "traffic_manual_scores_equal_to_archived": int(np.sum(traffic_score_equal)),
        "first_archived_board_difference": mismatch_detail(archived_board_differences[0]) if archived_board_differences else None,
        "first_manual_historical_difference": mismatch_detail(manual_historical_argmax_diff[0]) if manual_historical_argmax_diff else None,
        "first_auto_historical_difference": mismatch_detail(auto_historical_argmax_diff[0]) if auto_historical_argmax_diff else None,
        "manual_npz": {"shape": list(manual_int8.shape), "dtype": str(manual_int8.dtype), "scores_shape": list(manual_scores.shape), "scores_dtype": str(manual_scores.dtype), "ids_dtype": str(manual_ids.dtype)},
        "auto_npz": {"shape": list(auto_int8.shape), "dtype": str(auto_int8.dtype), "scores_shape": list(auto_scores.shape), "scores_dtype": str(auto_scores.dtype), "ids_dtype": str(auto_frame_ids.dtype)},
    }
    (OUT / "day5_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


PARAMETERS = None
HEAD = None

if __name__ == "__main__":
    main()
