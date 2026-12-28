#!/usr/bin/env python3
"""Reproduce and correct the 333-target crop study, then test aspect preservation."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
ROAD = BENCH / "road333_attribution"
DAY1 = BENCH / "night_road_next10/day1_data_split"
LOCATOR = BENCH / "image_vehicle_locator_20261205"
MODEL = BENCH / "image_cifar102_adaptation_20261205/vehicle_selected"
MIO_TAR = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(LOCATOR), str(BENCH / "road333_tight_crop_20261206")]
from run_tight_crop import CLASS_NAMES, RESAMPLE, aerial_region, classify, direct_training_view, frame, open_photo, pixel_box, read_csv, sha256, write_csv
from vehicle_locator import ORDINARY
from subject_detail import crop_extent
from autotile.parser import load_model
from tools.cifar_pixels import area_pixels, quantized_pixels
from tools.cifar_quadrants import int8_parameters, load_head

SCHEMAS = ("legacy_pixel", "corrected")
VARIANTS = ("exact_bbox", "pixel_training_1p24", "aerial_region", "aspect_preserve_exact")


def aspect_preserve_exact(photo, box):
    left, top, width, height = box
    scale = min(32 / width, 32 / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = photo.resize((resized_width, resized_height), RESAMPLE,
                           box=(left, top, left + width, top + height))
    array = np.asarray(resized)
    pad_left = (32 - resized_width) // 2
    pad_right = 32 - resized_width - pad_left
    pad_top = (32 - resized_height) // 2
    pad_bottom = 32 - resized_height - pad_top
    padded = np.pad(array, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="edge")
    return padded, dict(aspect_resized_width=resized_width, aspect_resized_height=resized_height,
                        aspect_pad_left=pad_left, aspect_pad_right=pad_right,
                        aspect_pad_top=pad_top, aspect_pad_bottom=pad_bottom)


def decode_int8(pixels):
    return np.clip(np.rint((pixels.astype(np.float32) / 127 + 1) * 127.5), 0, 255).astype(np.uint8)


def resolution_metrics(rgb, pixels, box, geometry, variant):
    area12 = area_pixels(rgb.transpose(2, 0, 1)[None], 12)[0].transpose(1, 2, 0)
    decoded12 = decode_int8(pixels).astype(np.float32)
    upsampled12 = np.asarray(Image.fromarray(area12.astype(np.uint8)).resize((32, 32), Image.Resampling.NEAREST))
    downsample_mae = float(np.mean(np.abs(rgb.astype(np.float32) - upsampled12.astype(np.float32))))
    quantization_mae = float(np.mean(np.abs(area12 - decoded12)))
    width, height = box[2], box[3]
    if variant == "aspect_preserve_exact":
        short32 = min(geometry["aspect_resized_width"], geometry["aspect_resized_height"])
    elif variant == "pixel_training_1p24":
        short32 = min(geometry["patch_width"], geometry["patch_height"])
    elif variant == "aerial_region":
        short32 = min(geometry["aerial_patch_width"], geometry["aerial_patch_height"])
    else:
        short32 = min(32 * width / max(width, height), 32 * height / max(width, height))
    return dict(vehicle_short_side_32=short32, vehicle_short_side_12=short32 * 12 / 32,
                downsample_mae_32_to_12=downsample_mae, quantization_mae=quantization_mae)


def binary_prediction(scores):
    return np.where(scores[:, 1] >= scores[:, 9], 1, 9)


def group_counts(index, schemas, predictions):
    rows = []
    for schema in SCHEMAS:
        for dimension in ("source", "class", "daynight", "source_class"):
            values = sorted({("night" if row["source"] == "traffic" else "unknown") if dimension == "daynight"
                             else row["class_name"] if dimension == "class"
                             else f"{row['source']}/{row['class_name']}" if dimension == "source_class"
                             else row["source"] for row in index})
            for value in values:
                indices = [i for i, row in enumerate(index)
                           if (("night" if row["source"] == "traffic" else "unknown") if dimension == "daynight"
                               else row["class_name"] if dimension == "class"
                               else f"{row['source']}/{row['class_name']}" if dimension == "source_class"
                               else row["source"]) == value]
                for variant in VARIANTS:
                    pred = predictions[schema][variant]
                    correct = [i for i in indices if int(pred[i]) == int(index[i]["label"])]
                    rows.append(dict(schema=schema, dimension=dimension, group=value, variant=variant,
                                     total=len(indices), correct=len(correct), accuracy=len(correct) / len(indices),
                                     car_as_truck=sum(int(index[i]["label"]) == 1 and int(pred[i]) == 9 for i in indices),
                                     truck_as_car=sum(int(index[i]["label"]) == 9 and int(pred[i]) == 1 for i in indices),
                                     other_eight=sum(int(pred[i]) not in (1, 9) for i in indices)))
    return rows


def transition_rows(index, schemas, predictions):
    rows = []
    for schema in SCHEMAS:
        for first, second in (("exact_bbox", "aspect_preserve_exact"),
                              ("pixel_training_1p24", "aspect_preserve_exact"),
                              ("aerial_region", "aspect_preserve_exact"),
                              ("exact_bbox", "aerial_region")):
            for source in ("all", "mio", "traffic"):
                indices = [i for i, row in enumerate(index) if source == "all" or row["source"] == source]
                first_correct = {i for i in indices if int(predictions[schema][first][i]) == int(index[i]["label"])}
                second_correct = {i for i in indices if int(predictions[schema][second][i]) == int(index[i]["label"])}
                rows.append(dict(schema=schema, first=first, second=second, source=source,
                                 both_correct=len(first_correct & second_correct),
                                 first_only=len(first_correct - second_correct),
                                 second_only=len(second_correct - first_correct),
                                 both_wrong=len(indices) - len(first_correct | second_correct),
                                 first_only_ids="|".join(index[i]["road_target_id"] for i in sorted(first_correct - second_correct)),
                                 second_only_ids="|".join(index[i]["road_target_id"] for i in sorted(second_correct - first_correct))))
    return rows


def review_panel(row, photo, box, rgb, pixels, predictions, schema, path):
    original = photo.copy()
    scale = min(1.0, 420 / original.width)
    original = original.resize((round(original.width * scale), round(original.height * scale)), RESAMPLE)
    draw = ImageDraw.Draw(original)
    left, top, width, height = box
    draw.rectangle((left * scale, top * scale, (left + width) * scale, (top + height) * scale), outline=(255, 40, 40), width=3)
    tile = 150
    canvas = Image.new("RGB", (original.width + tile * 4, max(original.height, tile) + 70), "white")
    canvas.paste(original, (0, 40))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"{row['road_target_id']} {schema} true={CLASS_NAMES[int(row['label'])]}", fill="black")
    draw.text((4, 22), f"{row['photo']} box=({left:.1f},{top:.1f},{width:.1f},{height:.1f})", fill="black")
    panels = [("exact 32", rgb["exact_bbox"]), ("aspect 32", rgb["aspect_preserve_exact"]),
              ("exact 12", decode_int8(pixels["exact_bbox"])), ("aspect 12", decode_int8(pixels["aspect_preserve_exact"]))]
    for position, (name, image) in enumerate(panels):
        x = original.width + position * tile
        canvas.paste(Image.fromarray(image).resize((tile, tile), Image.Resampling.NEAREST), (x, 40))
        variant = "exact_bbox" if name.startswith("exact") else "aspect_preserve_exact"
        prediction = int(predictions[variant])
        draw.text((x + 2, 40 + tile + 4), f"{name}: {CLASS_NAMES[prediction]}", fill="black")
    canvas.save(path)


def main():
    index = read_csv(ROAD / "road333_index.csv")
    if len(index) != 333:
        raise ValueError("Expected 333 targets")
    for row in index:
        row["npz_index"] = int(row["npz_index"])
        row["label"] = int(row["label"])
    day1_targets = {row["target_id"]: row for row in read_csv(DAY1 / "targets.csv")}
    graph = load_model(str(MODEL / "cifar_int8.h"), str(ROOT))
    parameters = int8_parameters(graph.graph)
    head = load_head(MODEL / "cifar_quadrants.npz")

    rgb = {schema: {variant: np.empty((333, 32, 32, 3), dtype=np.uint8) for variant in VARIANTS} for schema in SCHEMAS}
    geometry = []
    by_frame = defaultdict(list)
    for row in index:
        by_frame[(row["source"], row["frame"], row["photo"])].append(row)

    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(member.name).name: member for member in tar.getmembers()
                   if member.name.endswith(".jpg") and "/train/" in member.name}
        for frame_number, frame_key in enumerate(by_frame, 1):
            rows = by_frame[frame_key]
            photo = open_photo(rows[0], members, tar)
            ordinary = frame(photo, ORDINARY)
            for row in rows:
                i = row["npz_index"]
                legacy_box = pixel_box(row)
                corrected_row = day1_targets[row["road_target_id"]]
                corrected_box = tuple(float(corrected_row[key]) for key in ("left", "top", "width", "height"))
                for schema, box in (("legacy_pixel", legacy_box), ("corrected", corrected_box)):
                    left, top, width, height = box
                    if left < -1e-6 or top < -1e-6 or width <= 0 or height <= 0 or left + width > photo.width + 1e-6 or top + height > photo.height + 1e-6:
                        raise ValueError(f"Box outside image for {row['road_target_id']} {schema}: {box}")
                    rgb[schema]["exact_bbox"][i] = np.asarray(photo.resize((32, 32), RESAMPLE,
                                                                          box=(left, top, left + width, top + height)))
                    training, training_geometry = direct_training_view(photo, box)
                    rgb[schema]["pixel_training_1p24"][i] = training
                    rgb[schema]["aerial_region"][i] = aerial_region(photo, box, ordinary=ordinary)
                    aspect, aspect_geometry = aspect_preserve_exact(photo, box)
                    rgb[schema]["aspect_preserve_exact"][i] = aspect
                    mark = ((left + width / 2) / photo.width, (top + height / 2) / photo.height,
                            width / photo.width, height / photo.height, 1.)
                    _, (aerial_patch_width, aerial_patch_height) = crop_extent(mark, 1.24, .04, True)
                    geometry.append(dict(road_target_id=row["road_target_id"], npz_index=i, schema=schema,
                                         source=row["source"], photo=row["photo"], image_width=photo.width, image_height=photo.height,
                                         box_left=left, box_top=top, box_width=width, box_height=height,
                                         aerial_patch_width=aerial_patch_width, aerial_patch_height=aerial_patch_height,
                                         **training_geometry, **aspect_geometry))
            if frame_number % 40 == 0 or frame_number == 1:
                print(f"prepared {frame_number}/{len(by_frame)} frames", flush=True)

        pixels, scores, predictions = {}, {}, {}
        for schema in SCHEMAS:
            pixels[schema], scores[schema], predictions[schema] = {}, {}, {}
            for variant in VARIANTS:
                pixels[schema][variant], scores[schema][variant] = classify(rgb[schema][variant], parameters, head)
                predictions[schema][variant] = scores[schema][variant].argmax(axis=1)
                print(f"classified {schema}/{variant}", flush=True)

        archived_checks = {}
        for variant in ("exact_bbox", "pixel_training_1p24", "aerial_region"):
            with np.load(BENCH / f"road333_tight_crop_20261206/{variant}_views.npz", allow_pickle=False) as stored:
                archived_checks[variant] = dict(
                    rgb_equal=bool(np.array_equal(rgb["legacy_pixel"][variant], stored["rgb"])),
                    int8_equal=bool(np.array_equal(pixels["legacy_pixel"][variant], stored["pixels"])),
                    scores_equal=bool(np.array_equal(scores["legacy_pixel"][variant], stored["scores"])),
                    predictions_equal=bool(np.array_equal(predictions["legacy_pixel"][variant], stored["predictions"])))
        if not all(all(item.values()) for item in archived_checks.values()):
            raise AssertionError(f"Legacy reproduction mismatch: {archived_checks}")

        labels = np.asarray([row["label"] for row in index])
        ids = np.asarray([row["road_target_id"] for row in index], dtype=np.str_)
        for schema in SCHEMAS:
            for variant in VARIANTS:
                np.savez_compressed(HERE / f"{schema}_{variant}_views.npz", pixels=pixels[schema][variant],
                                    rgb=rgb[schema][variant], scores=scores[schema][variant],
                                    expected_scores=scores[schema][variant], predictions=predictions[schema][variant],
                                    labels=labels, ids=ids)

        records = []
        resolution = []
        geometry_lookup = {(row["road_target_id"], row["schema"]): row for row in geometry}
        for schema in SCHEMAS:
            for i, row in enumerate(index):
                box = pixel_box(row) if schema == "legacy_pixel" else tuple(float(day1_targets[row["road_target_id"]][key]) for key in ("left", "top", "width", "height"))
                for variant in VARIANTS:
                    prediction = int(predictions[schema][variant][i])
                    score = scores[schema][variant][i]
                    record = dict(schema=schema, road_target_id=row["road_target_id"], npz_index=i,
                                  variant=variant, source=row["source"], frame=row["frame"], photo=row["photo"], date=row["date"],
                                  daynight="night" if row["source"] == "traffic" else "unknown",
                                  label=row["label"], class_name=row["class_name"], prediction=prediction,
                                  predicted_class_name=CLASS_NAMES[prediction], correct=int(prediction == row["label"]),
                                  car_truck_margin=int(score[1] - score[9]),
                                  binary_prediction=int(1 if score[1] >= score[9] else 9),
                                  binary_correct=int((1 if score[1] >= score[9] else 9) == row["label"]),
                                  box_left=box[0], box_top=box[1], box_width=box[2], box_height=box[3],
                                  int8_sha256=hashlib.sha256(pixels[schema][variant][i].tobytes()).hexdigest(),
                                  rgb_sha256=hashlib.sha256(rgb[schema][variant][i].tobytes()).hexdigest())
                    record.update({f"score_{name}": int(value) for name, value in zip(CLASS_NAMES, score)})
                    records.append(record)
                    resolution.append(dict(schema=schema, road_target_id=row["road_target_id"], variant=variant,
                                           source=row["source"], label=row["label"], correct=record["correct"],
                                           **resolution_metrics(rgb[schema][variant][i], pixels[schema][variant][i], box,
                                                                geometry_lookup[(row["road_target_id"], schema)], variant)))
        write_csv(HERE / "predictions.csv", records)
        write_csv(HERE / "crop_geometry.csv", sorted(geometry, key=lambda row: (row["schema"], row["npz_index"])))
        write_csv(HERE / "group_counts.csv", group_counts(index, SCHEMAS, predictions))
        write_csv(HERE / "transitions.csv", transition_rows(index, SCHEMAS, predictions))
        write_csv(HERE / "resolution_metrics.csv", resolution)

        review = []
        for schema in SCHEMAS:
            exact = {row["road_target_id"]: row for row in records if row["schema"] == schema and row["variant"] == "exact_bbox"}
            aspect = {row["road_target_id"]: row for row in records if row["schema"] == schema and row["variant"] == "aspect_preserve_exact"}
            changed = [target_id for target_id in exact if exact[target_id]["prediction"] != aspect[target_id]["prediction"]]
            improved = [target_id for target_id in exact if not exact[target_id]["correct"] and aspect[target_id]["correct"]]
            regressed = [target_id for target_id in exact if exact[target_id]["correct"] and not aspect[target_id]["correct"]]
            night = [row for row in index if row["source"] == "traffic"]
            selected_ids = list(dict.fromkeys(improved[:3] + regressed[:3] + changed[:3] + [row["road_target_id"] for row in night[:3]]))
            for target_id in selected_ids:
                row = next(item for item in index if item["road_target_id"] == target_id)
                box = pixel_box(row) if schema == "legacy_pixel" else tuple(float(day1_targets[target_id][key]) for key in ("left", "top", "width", "height"))
                i = row["npz_index"]
                path = HERE / "review" / f"{schema}_{target_id}.png"
                path.parent.mkdir(exist_ok=True)
                review_panel(row, open_photo(row, members, tar), box,
                             {variant: rgb[schema][variant][i] for variant in VARIANTS},
                             {variant: pixels[schema][variant][i] for variant in VARIANTS},
                             {variant: predictions[schema][variant][i] for variant in VARIANTS}, schema, path)
                review.append(dict(schema=schema, road_target_id=target_id, source=row["source"], class_name=row["class_name"],
                                   exact_prediction=exact[target_id]["predicted_class_name"],
                                   aspect_prediction=aspect[target_id]["predicted_class_name"],
                                   exact_correct=exact[target_id]["correct"], aspect_correct=aspect[target_id]["correct"],
                                   panel=str(path.relative_to(HERE))))
        write_csv(HERE / "review_selection.csv", review)

        summary = dict(targets=333, frames=len(by_frame), schemas={}, archived_checks=archived_checks,
                       model_cifar_int8_sha256=sha256(MODEL / "cifar_int8.h"), model_head_sha256=sha256(MODEL / "cifar_quadrants.npz"),
                       road333_index_sha256=sha256(ROAD / "road333_index.csv"), day1_targets_sha256=sha256(DAY1 / "targets.csv"),
                       method=dict(exact_bbox="Direct Lanczos resize of the exact floating-point box to 32x32; non-square boxes are stretched.",
                                   pixel_training_1p24="Existing 1.24x rectangular crop, aspect-preserving interior size and 3px blended context.",
                                   aerial_region="Existing training-marked square framing path.",
                                   aspect_preserve_exact="Exact box resized with Lanczos to fit 32x32 without distortion, then edge-padded to 32x32.",
                                   quantization="quantized_pixels(area_pixels(...,12)); checked against network a0."),
                       limitations=["MIO capture time is unknown.", "Manual-box classification does not measure automatic localization or no-vehicle false triggers.",
                                    "Legacy TrafficNight boxes are the old pixelized convention; corrected boxes match the source JSON objects."])
        for schema in SCHEMAS:
            schema_summary = {}
            for variant in VARIANTS:
                pred = predictions[schema][variant]
                correct = pred == labels
                binary = binary_prediction(scores[schema][variant])
                night_indices = [i for i, row in enumerate(index) if row["source"] == "traffic"]
                schema_summary[variant] = dict(
                    correct=int(correct.sum()), total=333, accuracy=float(correct.mean()),
                    correct_by_source=dict(Counter(index[i]["source"] for i in range(333) if correct[i])),
                    correct_by_class=dict(Counter(index[i]["class_name"] for i in range(333) if correct[i])),
                    car_as_truck=int(np.sum((labels == 1) & (pred == 9))),
                    truck_as_car=int(np.sum((labels == 9) & (pred == 1))),
                    other_eight=int(np.sum(~np.isin(pred, (1, 9)))),
                    night_correct=int(correct[night_indices].sum()),
                    binary_correct=int(np.sum(binary == labels)),
                    night_binary_correct=int(np.sum(binary[night_indices] == labels[night_indices])),
                    majority_car_correct=int(np.sum(labels == 1)),
                    night_majority_car_correct=int(np.sum(labels[night_indices] == 1)))
            summary["schemas"][schema] = schema_summary
        (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
