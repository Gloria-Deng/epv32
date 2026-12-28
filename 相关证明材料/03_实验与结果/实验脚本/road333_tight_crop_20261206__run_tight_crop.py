#!/usr/bin/env python3
"""Evaluate exact pixel-box crops of the 333 road targets with the formal 12x12 model."""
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
ROAD = ROOT / "03_实验与结果/results/bench/road333_attribution"
LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"
MODEL = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
COMBINED = Path("E:/codexproject/epv32_diverse_truck_sources_20261205/diverse_holdout_combined.npz")
MIO_TAR = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
VARIANTS = ("exact_bbox", "pixel_training_1p24", "aerial_region")
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS

sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(LOCATOR)]
from autotile.parser import load_model
from tools.cifar_pixels import area_pixels, quantized_pixels
from tools.cifar_quadrants import int8_parameters, load_head, scores_from_features
from train_cifar_int8 import forward_int8
from train_truck_diverse_retained import as_pixels
from aerial_crop import aerial_region
from subject_detail import crop_extent
from vehicle_locator import ORDINARY, blend_context, decoded_rgb, frame


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixel_box(row):
    return tuple(float(row[key]) for key in ("manual_left", "manual_top", "manual_width", "manual_height"))


def direct_training_view(photo, box):
    """Training's 1.24x rectangular view and 3px context, but anchored in source pixels."""
    image_width, image_height = photo.size
    left, top, width, height = box
    side = min(image_width, image_height)
    longest = max(width, height)
    crop_long = min(float(side), max(.04 * side, longest * 1.24))
    ratio = min(width, height) / longest
    patch_short = int(np.clip(2 * round(14 * ratio), 12, 28))
    crop_short = crop_long * patch_short / 28
    if width >= height:
        crop_width, crop_height = crop_long, crop_short
        patch_width, patch_height = 28, patch_short
    else:
        crop_width, crop_height = crop_short, crop_long
        patch_width, patch_height = patch_short, 28
    center_x, center_y = left + width / 2, top + height / 2
    crop_left = float(np.clip(center_x - crop_width / 2, 0, image_width - crop_width))
    crop_top = float(np.clip(center_y - crop_height / 2, 0, image_height - crop_height))
    crop = (crop_left, crop_top, crop_left + crop_width, crop_top + crop_height)
    subject = np.asarray(photo.resize((patch_width, patch_height), RESAMPLE, box=crop))
    ordinary = frame(photo, ORDINARY)
    result = blend_context(ordinary, subject)
    geometry = {
        "crop_left": crop_left, "crop_top": crop_top,
        "crop_width": crop_width, "crop_height": crop_height,
        "patch_width": patch_width, "patch_height": patch_height,
    }
    return result, geometry


def open_photo(row, members, tar):
    if row["source"] == "mio":
        payload = tar.extractfile(members[row["photo"]]).read()
        with Image.open(BytesIO(payload)) as opened:
            return decoded_rgb(opened).copy()
    with Image.open(row["image_path"]) as opened:
        return decoded_rgb(opened).copy()


def classify(rgb, parameters, head):
    pixels = as_pixels(rgb)
    _, layers = forward_int8(pixels.numpy(), parameters, want_layers=True)
    scores = scores_from_features(layers["l2"], head)
    sent = layers["a0"][:, :, :, :3]
    direct = quantized_pixels(area_pixels(rgb.transpose(0, 3, 1, 2), 12)).transpose(0, 2, 3, 1)
    if not np.array_equal(sent, direct):
        raise AssertionError("network a0 differs from quantized_pixels(area_pixels(...))")
    if scores.shape != (len(rgb), 10):
        raise AssertionError(f"unexpected score shape {scores.shape}")
    return sent, scores.astype(np.int16)


def score_fields(scores):
    return {f"score_{name}": int(value) for name, value in zip(CLASS_NAMES, scores)}


def group_value(row, dimension):
    if dimension == "source":
        return row["source"]
    if dimension == "class":
        return row["class_name"]
    if dimension == "daynight":
        return "night" if row["source"] == "traffic" else "unknown"
    if dimension == "source_class":
        return f"{row['source']}/{row['class_name']}"
    raise ValueError(dimension)


def group_rows(index, predictions):
    rows = []
    for dimension in ("source", "class", "daynight", "source_class"):
        values = sorted({group_value(row, dimension) for row in index})
        for value in values:
            indices = [i for i, row in enumerate(index) if group_value(row, dimension) == value]
            for variant in VARIANTS:
                pred = predictions[variant]
                correct = [i for i in indices if int(pred[i]) == int(index[i]["label"])]
                swaps = [i for i in indices if {int(index[i]["label"]), int(pred[i])} == {1, 9}]
                other = [i for i in indices if int(pred[i]) not in (1, 9)]
                rows.append({
                    "dimension": dimension, "group": value, "variant": variant,
                    "total": len(indices), "correct": len(correct),
                    "accuracy": round(len(correct) / len(indices), 8),
                    "car_truck_swaps": len(swaps), "other_eight": len(other),
                })
    return rows


def confusion_rows(index, predictions):
    rows = []
    for variant in VARIANTS:
        pred = predictions[variant]
        for label in range(10):
            for prediction in range(10):
                count = sum(int(row["label"]) == label and int(pred[i]) == prediction
                            for i, row in enumerate(index))
                if count:
                    rows.append({
                        "variant": variant, "true_label": label,
                        "true_class": CLASS_NAMES[label], "prediction": prediction,
                        "predicted_class": CLASS_NAMES[prediction], "count": count,
                    })
    return rows


def review_panel(row, photo, exact_rgb, training_rgb, aerial_rgb, predictions, path):
    original = photo.copy()
    scale = min(1.0, 480 / original.width)
    original = original.resize((round(original.width * scale), round(original.height * scale)), RESAMPLE)
    draw = ImageDraw.Draw(original)
    left, top, width, height = pixel_box(row)
    rect = (left * scale, top * scale, (left + width) * scale, (top + height) * scale)
    draw.rectangle(rect, outline=(255, 40, 40), width=3)
    index = int(row["npz_index"])
    panels = [
        ("exact bbox", exact_rgb[index]),
        ("pixel 1.24x + context", training_rgb[index]),
        ("aerial_region", aerial_rgb[index]),
    ]
    tile = 160
    height_panel = max(original.height, tile) + 58
    canvas = Image.new("RGB", (original.width + tile * 3, height_panel), "white")
    canvas.paste(original, (0, 34))
    draw = ImageDraw.Draw(canvas)
    label = int(row["label"])
    draw.text((4, 4), f"{row['road_target_id']} {row['source']} true={CLASS_NAMES[label]}", fill="black")
    draw.text((4, 18), f"{row['photo']} box=({left:.1f},{top:.1f},{width:.1f},{height:.1f})", fill="black")
    for position, (name, rgb) in enumerate(panels):
        x = original.width + position * tile
        image = Image.fromarray(rgb).resize((tile, tile), Image.Resampling.NEAREST)
        canvas.paste(image, (x, 34))
        variant = VARIANTS[position]
        prediction = int(predictions[variant][index])
        draw.text((x + 2, 34 + tile + 4), f"{name}: {CLASS_NAMES[prediction]}", fill="black")
    canvas.save(path)


def contact_sheet(paths, destination, columns=3):
    if not paths:
        return
    images = [Image.open(path).convert("RGB") for path in paths]
    thumb_width = 480
    thumbs = []
    for image in images:
        height = round(image.height * thumb_width / image.width)
        thumbs.append(image.resize((thumb_width, height), RESAMPLE))
    rows = (len(thumbs) + columns - 1) // columns
    cell_height = max(image.height for image in thumbs)
    sheet = Image.new("RGB", (columns * thumb_width, rows * cell_height), "white")
    for i, image in enumerate(thumbs):
        sheet.paste(image, ((i % columns) * thumb_width, (i // columns) * cell_height))
    sheet.save(destination, quality=92)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review").mkdir(exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    index = read_csv(ROAD / "road333_index.csv")
    if len(index) != 333:
        raise AssertionError(f"expected 333 targets, got {len(index)}")
    for row in index:
        row["npz_index"] = int(row["npz_index"])
        row["label"] = int(row["label"])
    if [row["npz_index"] for row in index] != list(range(333)):
        raise AssertionError("road333_index.csv is not in NPZ order")

    graph = load_model(str(MODEL / "cifar_int8.h"), str(ROOT))
    parameters = int8_parameters(graph.graph)
    head = load_head(MODEL / "cifar_quadrants.npz")

    rgb = {variant: np.empty((333, 32, 32, 3), dtype=np.uint8) for variant in VARIANTS}
    geometry = []
    by_frame = defaultdict(list)
    for row in index:
        by_frame[(row["source"], row["frame"], row["photo"])].append(row)
    if len(by_frame) != 241:
        raise AssertionError(f"expected 241 frames, got {len(by_frame)}")

    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for frame_number, frame_key in enumerate(by_frame, 1):
            targets = by_frame[frame_key]
            photo = open_photo(targets[0], members, tar)
            for row in targets:
                i = row["npz_index"]
                if (photo.width, photo.height) != (int(row["image_width"]), int(row["image_height"])):
                    raise AssertionError(f"image size mismatch for {row['road_target_id']}")
                box = pixel_box(row)
                left, top, width, height = box
                if left < -1e-6 or top < -1e-6 or width <= 0 or height <= 0 or \
                        left + width > photo.width + 1e-6 or top + height > photo.height + 1e-6:
                    raise AssertionError(f"manual box outside image for {row['road_target_id']}: {box}")
                crop = (left, top, left + width, top + height)
                rgb["exact_bbox"][i] = np.asarray(photo.resize((32, 32), RESAMPLE, box=crop))
                training, training_geometry = direct_training_view(photo, box)
                rgb["pixel_training_1p24"][i] = training
                rgb["aerial_region"][i] = aerial_region(photo, box, ordinary=frame(photo, ORDINARY))
                geometry.append({
                    "road_target_id": row["road_target_id"], "npz_index": i,
                    "source": row["source"], "photo": row["photo"],
                    "image_width": photo.width, "image_height": photo.height,
                    "manual_left": left, "manual_top": top,
                    "manual_width": width, "manual_height": height,
                    "source_rgb_sha256": hashlib.sha256(np.asarray(photo).tobytes()).hexdigest(),
                    **training_geometry,
                })
            if frame_number % 40 == 0 or frame_number == 1:
                print(f"prepared {frame_number}/{len(by_frame)} frames", flush=True)

        pixels, scores, predictions = {}, {}, {}
        for variant in VARIANTS:
            pixels[variant], scores[variant] = classify(rgb[variant], parameters, head)
            predictions[variant] = scores[variant].argmax(axis=1)
            print(f"classified {variant}: {int(np.sum(predictions[variant] == np.asarray([r['label'] for r in index])))}/333", flush=True)

        # Re-run the archived path as an independent check of model/head/input handling.
        with np.load(COMBINED, allow_pickle=False) as stored:
            archived_rgb = stored["images"].copy()
            archived_labels = stored["labels"].copy()
            archived_ids = stored["ids"].copy()
        if not np.array_equal(archived_labels, np.asarray([row["label"] for row in index])):
            raise AssertionError("combined NPZ labels differ from road333_index.csv")
        archived_pixels, archived_scores = classify(archived_rgb, parameters, head)
        with np.load(ROAD / "archived_views.npz", allow_pickle=False) as reference:
            if not np.array_equal(archived_pixels, reference["pixels"]):
                raise AssertionError("archived INT8 differs from road333_attribution/archived_views.npz")
            if not np.array_equal(archived_scores, reference["expected_scores"]):
                raise AssertionError("archived scores differ from road333_attribution/archived_views.npz")
        with np.load(ROAD / "manual_views.npz", allow_pickle=False) as reference:
            if not np.array_equal(pixels["aerial_region"], reference["pixels"]):
                raise AssertionError("aerial_region INT8 differs from road333_attribution/manual_views.npz")
            if not np.array_equal(scores["aerial_region"], reference["expected_scores"]):
                raise AssertionError("aerial_region scores differ from road333_attribution/manual_views.npz")
        with np.load(ROAD / "day5_rgb_views.npz", allow_pickle=False) as reference:
            if not np.array_equal(rgb["aerial_region"], reference["manual"]):
                raise AssertionError("aerial_region RGB differs from road333_attribution/day5_rgb_views.npz")

        day5 = read_csv(ROAD / "day5_views.csv")
        archived_rows = [row for row in day5 if row["view"] == "archived"]
        manual_rows = [row for row in day5 if row["view"] == "manual"]
        auto_rows = [row for row in day5 if row["view"] == "auto"]
        # day5_views.csv predates the final geometry-corrected selection flags.
        # Use geometry_corrected/targets.csv for the current 9 selected + 6 not selected split.
        geometric_targets = {row["road_target_id"]: row for row in read_csv(ROAD / "geometry_corrected/targets.csv")}
        auto_correct_ids = {row["road_target_id"] for row in auto_rows if int(row["correct"])}
        controls = {
            "archived_correct": sum(int(row["correct"]) for row in archived_rows),
            "training_marked_correct": sum(int(row["correct"]) for row in manual_rows),
            "auto_correct_by_class_name": len(auto_correct_ids),
            "auto_correct_and_selected": sum(int(geometric_targets[target_id]["selected"]) for target_id in auto_correct_ids),
            "auto_correct_not_selected": sum(not int(geometric_targets[target_id]["selected"]) for target_id in auto_correct_ids),
        }
        if controls != {
            "archived_correct": 13, "training_marked_correct": 28,
            "auto_correct_by_class_name": 15, "auto_correct_and_selected": 9,
            "auto_correct_not_selected": 6,
        }:
            raise AssertionError(f"unexpected archived controls: {controls}")

        ids = np.asarray([row["road_target_id"] for row in index], dtype=np.str_)
        labels = np.asarray([row["label"] for row in index], dtype=np.int64)
        for variant in VARIANTS:
            np.savez_compressed(
                OUT / f"{variant}_views.npz",
                pixels=pixels[variant], rgb=rgb[variant], scores=scores[variant],
                expected_scores=scores[variant], predictions=predictions[variant],
                labels=labels, ids=ids,
            )

        records = []
        for i, row in enumerate(index):
            for variant in VARIANTS:
                prediction = int(predictions[variant][i])
                record = {
                    "road_target_id": row["road_target_id"], "npz_index": i, "npz_id": row["npz_id"],
                    "variant": variant, "source": row["source"], "frame": row["frame"],
                    "photo": row["photo"], "date": row["date"],
                    "daynight": "night" if row["source"] == "traffic" else "unknown",
                    "target_number": int(row["target_number"]), "label": row["label"],
                    "class_name": row["class_name"], "prediction": prediction,
                    "predicted_class_name": CLASS_NAMES[prediction],
                    "correct": int(prediction == row["label"]),
                    "margin": int(scores[variant][i, row["label"]] - np.max(np.delete(scores[variant][i], row["label"]))),
                    "image_width": int(row["image_width"]), "image_height": int(row["image_height"]),
                    "manual_left": float(row["manual_left"]), "manual_top": float(row["manual_top"]),
                    "manual_width": float(row["manual_width"]), "manual_height": float(row["manual_height"]),
                    "int8_sha256": hashlib.sha256(pixels[variant][i].tobytes()).hexdigest(),
                    "rgb_sha256": hashlib.sha256(rgb[variant][i].tobytes()).hexdigest(),
                }
                record.update(score_fields(scores[variant][i]))
                records.append(record)
        write_csv(OUT / "predictions.csv", records)
        write_csv(OUT / "crop_geometry.csv", sorted(geometry, key=lambda row: row["npz_index"]))
        write_csv(OUT / "group_counts.csv", group_rows(index, predictions))
        write_csv(OUT / "confusion_matrices.csv", confusion_rows(index, predictions))

        by_variant = {variant: {row["road_target_id"]: row for row in records if row["variant"] == variant}
                      for variant in VARIANTS}
        exact_correct = {row["road_target_id"] for row in by_variant["exact_bbox"].values() if row["correct"]}
        aerial_correct = {row["road_target_id"] for row in by_variant["aerial_region"].values() if row["correct"]}
        training_correct = {row["road_target_id"] for row in by_variant["pixel_training_1p24"].values() if row["correct"]}
        transitions = {
            "exact_vs_aerial": {
                "both_correct": len(exact_correct & aerial_correct),
                "exact_only": len(exact_correct - aerial_correct),
                "aerial_only": len(aerial_correct - exact_correct),
                "both_wrong": 333 - len(exact_correct | aerial_correct),
            },
            "exact_vs_pixel_training": {
                "both_correct": len(exact_correct & training_correct),
                "exact_only": len(exact_correct - training_correct),
                "pixel_training_only": len(training_correct - exact_correct),
                "both_wrong": 333 - len(exact_correct | training_correct),
            },
        }
        comparisons = {}
        for first, second in (("exact_bbox", "aerial_region"), ("exact_bbox", "pixel_training_1p24"),
                              ("pixel_training_1p24", "aerial_region")):
            rgb_equal = np.all(rgb[first] == rgb[second], axis=(1, 2, 3))
            int8_equal = np.all(pixels[first] == pixels[second], axis=(1, 2, 3))
            score_equal = np.all(scores[first] == scores[second], axis=1)
            comparisons[f"{first}_vs_{second}"] = {
                "rgb_equal_targets": int(rgb_equal.sum()),
                "int8_equal_targets": int(int8_equal.sum()),
                "score_equal_targets": int(score_equal.sum()),
                "prediction_equal_targets": int(np.sum(predictions[first] == predictions[second])),
                "max_abs_int8_difference": int(np.max(np.abs(pixels[first].astype(np.int16) - pixels[second].astype(np.int16)))),
                "max_abs_score_difference": int(np.max(np.abs(scores[first].astype(np.int16) - scores[second].astype(np.int16)))),
            }

        # Pick review cases by outcome, error type, source/class and score margin.
        selected = {}
        exact_rows = list(by_variant["exact_bbox"].values())
        for source in ("mio", "traffic"):
            for class_name in ("automobile", "truck"):
                candidates = [row for row in exact_rows if row["source"] == source and
                              row["class_name"] == class_name and row["correct"]]
                for row in sorted(candidates, key=lambda item: item["margin"], reverse=True)[:1]:
                    selected[row["road_target_id"]] = "correct/source-class"
        for row in sorted(exact_rows, key=lambda item: item["margin"], reverse=True):
            if len(selected) >= 8:
                break
            if row["correct"]:
                selected.setdefault(row["road_target_id"], "correct/high-margin")
        error_groups = {
            "car_as_truck": [row for row in exact_rows if row["label"] == 1 and row["prediction"] == 9],
            "truck_as_car": [row for row in exact_rows if row["label"] == 9 and row["prediction"] == 1],
            "other_eight": [row for row in exact_rows if row["prediction"] not in (1, 9)],
        }
        for name, candidates in error_groups.items():
            for source in ("mio", "traffic"):
                pool = [row for row in candidates if row["source"] == source]
                for row in sorted(pool, key=lambda item: item["margin"], reverse=True)[:1]:
                    selected.setdefault(row["road_target_id"], f"error/{name}/{source}")
        # Exact crops have no TrafficNight correct cases, so keep several night errors visible.
        for class_name in ("automobile", "truck"):
            pool = [row for row in exact_rows if row["source"] == "traffic" and
                    row["class_name"] == class_name and not row["correct"]]
            for row in sorted(pool, key=lambda item: item["margin"], reverse=True)[:2]:
                selected.setdefault(row["road_target_id"], f"error/night/{class_name}")
        for row in sorted(exact_rows, key=lambda item: item["margin"], reverse=True):
            if len(selected) >= 14:
                break
            if not row["correct"]:
                selected.setdefault(row["road_target_id"], "error/high-margin")
        for target_id in sorted(exact_correct ^ aerial_correct):
            if len(selected) >= 20:
                break
            selected.setdefault(target_id, "transition/exact-vs-aerial")
        review_rows = []
        for row in index:
            target_id = row["road_target_id"]
            if target_id not in selected:
                continue
            photo = open_photo(row, members, tar)
            status = "correct" if by_variant["exact_bbox"][target_id]["correct"] else "error"
            panel_path = OUT / "review" / f"{target_id}_{status}.png"
            review_panel(row, photo, rgb["exact_bbox"], rgb["pixel_training_1p24"],
                         rgb["aerial_region"], predictions, panel_path)
            Image.fromarray(rgb["exact_bbox"][int(row["npz_index"])]).resize((256, 256), Image.Resampling.NEAREST).save(
                OUT / "review" / f"{target_id}_exact_32_nearest.png")
            review_rows.append({
                "road_target_id": target_id, "selection_reason": selected[target_id],
                "exact_status": status, "source": row["source"], "class_name": row["class_name"],
                "exact_prediction": by_variant["exact_bbox"][target_id]["predicted_class_name"],
                "pixel_training_prediction": by_variant["pixel_training_1p24"][target_id]["predicted_class_name"],
                "aerial_prediction": by_variant["aerial_region"][target_id]["predicted_class_name"],
                "panel": f"review/{panel_path.name}",
            })
        write_csv(OUT / "review_selection.csv", review_rows)
        contact_sheet([OUT / row["panel"] for row in review_rows if row["exact_status"] == "correct"],
                      OUT / "review" / "review_correct.jpg")
        contact_sheet([OUT / row["panel"] for row in review_rows if row["exact_status"] == "error"],
                      OUT / "review" / "review_errors.jpg")
        contact_sheet([OUT / row["panel"] for row in review_rows if row["selection_reason"].startswith("transition")],
                      OUT / "review" / "review_transitions.jpg")

        variant_summary = {}
        for variant in VARIANTS:
            pred = predictions[variant]
            correct = pred == labels
            variant_summary[variant] = {
                "correct": int(correct.sum()), "total": 333,
                "accuracy": round(float(correct.mean()), 8),
                "correct_by_source": dict(Counter(index[i]["source"] for i in range(333) if correct[i])),
                "correct_by_class": dict(Counter(index[i]["class_name"] for i in range(333) if correct[i])),
                "correct_by_daynight": dict(Counter("night" if index[i]["source"] == "traffic" else "unknown"
                                                     for i in range(333) if correct[i])),
                "car_as_truck": int(np.sum((labels == 1) & (pred == 9))),
                "truck_as_car": int(np.sum((labels == 9) & (pred == 1))),
                "other_eight": int(np.sum(~np.isin(pred, (1, 9)))),
            }
        summary = {
            "task": "road333 exact pixel-box crop classification",
            "targets": 333, "frames": 241,
            "source_counts": dict(Counter(row["source"] for row in index)),
            "class_counts": dict(Counter(row["class_name"] for row in index)),
            "daynight_counts": dict(Counter("night" if row["source"] == "traffic" else "unknown" for row in index)),
            "model": str(MODEL),
            "model_cifar_int8_sha256": sha256(MODEL / "cifar_int8.h"),
            "model_head_sha256": sha256(MODEL / "cifar_quadrants.npz"),
            "road333_index_sha256": sha256(ROAD / "road333_index.csv"),
            "day5_views_sha256": sha256(ROAD / "day5_views.csv"),
            "variants": variant_summary,
            "controls": controls,
            "transitions": transitions,
            "comparisons": comparisons,
            "verification": {
                "network_a0_equals_direct_area_pixels_all_variants": True,
                "archived_int8_and_scores_match_reference": True,
                "aerial_region_rgb_int8_and_scores_match_reference": True,
                "combined_labels_match_index": True,
                "manual_boxes_inside_original_images": True,
                "review_targets": len(review_rows),
            },
            "method": {
                "exact_bbox": "PIL Lanczos resize directly from the original image using the floating-point manual pixel box; no context pixels.",
                "pixel_training_1p24": "Same 1.24x rectangular crop, aspect-preserving interior size and 3px blended context as training, but crop geometry is anchored directly in original pixels.",
                "aerial_region": "Existing training-marked comparison path; normalizes by original width/height before square framing.",
                "quantization": "quantized_pixels(area_pixels(rgb.transpose(0,3,1,2),12)); checked byte-for-byte against network a0 first three channels.",
            },
            "limitations": [
                "MIO-TCD filenames carry no capture time, so its day/night group is unknown rather than assumed daytime.",
                "exact_bbox stretches a non-square vehicle rectangle to 32x32; pixel_training_1p24 preserves the training interior aspect ratio and context.",
                "This measures classification after the annotated vehicle is already located; it does not measure automatic localization or false positives on no-vehicle frames.",
                "No PYNQ inference was run in this task; all scores use the formal CPU integer path already cross-checked against archived board results.",
            ],
            "files": {
                "predictions": "predictions.csv", "groups": "group_counts.csv",
                "confusion": "confusion_matrices.csv", "geometry": "crop_geometry.csv",
                "review_selection": "review_selection.csv",
                "npz": {variant: f"{variant}_views.npz" for variant in VARIANTS},
            },
        }
        (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"variants": variant_summary, "controls": controls,
                          "transitions": transitions, "comparisons": comparisons},
                         ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
