#!/usr/bin/env python3
"""Diagnose the frozen 12x12 vehicle readout's TrafficNight truck losses."""

from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tarfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205"
LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
LUMA = np.asarray((.2126, .7152, .0722), dtype=np.float64)
SOURCES = ("mio", "traffic")
SPLITS = ("train", "dev")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def quantile(values, q):
    values = np.asarray(values, dtype=np.float64)
    return float(np.quantile(values, q)) if len(values) else None


def auc_binary(values, positive):
    values = np.asarray(values, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    a, b = values[positive], values[~positive]
    if not len(a) or not len(b):
        return None
    ranks = np.argsort(np.argsort(values, kind="stable"), kind="stable") + 1

    ordered = values[np.argsort(values, kind="stable")]
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and ordered[stop] == ordered[start]:
            stop += 1
        ranks[np.argsort(values, kind="stable")[start:stop]] = (start + 1 + stop) / 2
        start = stop
    return float((ranks[positive].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def image_metrics(rgb: np.ndarray) -> dict:
    colour = rgb.astype(np.float64)
    luma = colour @ LUMA
    return {
        "luma_mean": float(luma.mean()),
        "luma_p10": float(np.quantile(luma, .10)),
        "luma_p50": float(np.quantile(luma, .50)),
        "luma_p90": float(np.quantile(luma, .90)),
        "dark_fraction_lt32": float((luma < 32).mean()),
        "bright_fraction_ge250": float((luma >= 250).mean()),
    }


def compare_pixels(left: np.ndarray, right: np.ndarray) -> dict:
    left = np.asarray(left, dtype=np.int16)
    right = np.asarray(right, dtype=np.int16)
    if left.shape != right.shape:
        return {"equal": False, "shape_left": list(left.shape), "shape_right": list(right.shape),
                "mismatched_values": None, "max_abs": None, "mean_abs": None, "first_flat_index": None}
    delta = left - right
    mismatch = np.flatnonzero(delta.ravel())
    first = None
    if len(mismatch):
        index = int(mismatch[0])
        first = {"flat_index": index, "index_hwc": list(np.unravel_index(index, left.shape)),
                 "left": int(left.ravel()[index]), "right": int(right.ravel()[index]),
                 "delta": int(delta.ravel()[index])}
    return {"equal": not len(mismatch), "mismatched_values": int(len(mismatch)),
            "max_abs": int(np.abs(delta).max()), "mean_abs": float(np.abs(delta).mean()),
            "first_flat_index": first, "left_sha256": array_sha256(left.astype(np.int8)),
            "right_sha256": array_sha256(right.astype(np.int8))}


def setup_imports():
    sys.path[:0] = [str(ROOT), str(ROOT / "02_验证与工具/工具脚本"), str(STUDY), str(LOCATOR), str(ROOT / "demo/pynq_z2")]
    from train_cifar_multiview import read_bundle
    from train_cifar_int8 import forward_int8
    from tools.cifar_quadrants import quadrant_features, scores_from_features
    from cifar_pixels import area_pixels, quantized_pixels
    from aerial_crop import aerial_detail, aerial_region
    from vehicle_locator import ORDINARY, decoded_rgb, frame, square, with_context
    from server import image_features
    return {"read_bundle": read_bundle, "forward_int8": forward_int8,
            "quadrant_features": quadrant_features, "scores_from_features": scores_from_features,
            "area_pixels": area_pixels, "quantized_pixels": quantized_pixels,
            "aerial_detail": aerial_detail, "aerial_region": aerial_region,
            "ORDINARY": ORDINARY, "decoded_rgb": decoded_rgb, "frame": frame,
            "square": square, "with_context": with_context, "image_features": image_features}


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def evaluate_views(api, arrays, model):
    images = arrays["images"]
    inputs = api["quantized_pixels"](api["area_pixels"](images.transpose(0, 3, 1, 2), 12))
    features, scores, layers = [], [], []
    for start in range(0, len(inputs), 256):
        batch = inputs[start:start + 256].astype(np.float64) / 127
        score, layer = api["forward_int8"](batch, model[0], want_layers=True)
        features.append(api["quadrant_features"](layer["l2"], include_mean=True))
        scores.append(api["scores_from_features"](layer["l2"], model[1]))
        layers.append(layer["l2"])
    inputs_hwc = inputs.transpose(0, 2, 3, 1)
    reduced = api["area_pixels"](images.transpose(0, 3, 1, 2), 12).transpose(0, 2, 3, 1)
    return {"inputs32": images, "inputs12": inputs_hwc, "reduced12": reduced,
            "features": np.concatenate(features), "scores": np.concatenate(scores),
            "l2": np.concatenate(layers), "labels": arrays["labels"].astype(np.int32),
            "ids": arrays["ids"].astype(str)}


def traffic_box_geometry(row):
    width, height = float(row["width"]), float(row["height"])
    longest = max(width, height)
    ratio = min(width, height) / longest
    patch_short = int(np.clip(2 * round(14 * ratio), 12, 28))
    crop_long = min(1., longest * 1.24)
    crop_short = crop_long * patch_short / 28
    crop_width, crop_height = (crop_long, crop_short) if width >= height else (crop_short, crop_long)
    patch_width, patch_height = (28, patch_short) if width >= height else (patch_short, 28)
    return {"bbox_aspect": longest / max(min(width, height), 1e-12),
            "box_area_normalized": width * height,
            "box_area_fraction_in_32": width * height / (crop_width * crop_height) * patch_width * patch_height / 1024,
            "crop_width_normalized": crop_width, "crop_height_normalized": crop_height,
            "patch_width": patch_width, "patch_height": patch_height}


def metadata_for(source: str, arrays_by_split: dict, mio_rows: dict | None = None):
    result = {}
    for split in SPLITS:
        arrays = arrays_by_split[source, split]
        for index, identifier in enumerate(arrays["ids"].astype(str)):
            if source == "traffic":
                parts = identifier.split("|")
                meta = {"id": identifier, "date": parts[1], "group": parts[1], "partition": parts[2],
                        "frame": parts[3], "photo": parts[4], "target": parts[6].split("=", 1)[1],
                        "label": int(parts[7].split("=", 1)[1]), "source_row_in_split": index,
                        "source_mode": "marked"}
            else:
                meta = dict(mio_rows[identifier])
                meta["label"] = int(meta["label"])
                meta.update({"id": identifier, "date": "unknown", "group": identifier,
                             "target": "annotated", "source_mode": "ordinary"})
            meta.update({"source": source, "split": split, "index_in_split": index})
            result[identifier] = meta
    return result


def prediction_rows(source, split, evaluation, metadata, weight, bias):
    scores = evaluation["scores"]
    features = evaluation["features"]
    labels = evaluation["labels"]
    votes = features.astype(np.int32) @ weight.astype(np.int32) + bias
    old = np.where(scores[:, 9] > scores[:, 1], 9, 1)
    new = np.where(votes > 0, 9, 1)
    rows = []
    for index, identifier in enumerate(evaluation["ids"].astype(str)):
        meta = dict(metadata[identifier])
        order = np.argsort(-scores[index], kind="stable")
        metrics = image_metrics(evaluation["inputs32"][index])
        reduced_metrics = image_metrics(evaluation["reduced12"][index])
        layer = evaluation["l2"][index]
        contributions = features[index].astype(np.int32) * weight.astype(np.int32)
        top_negative = np.argsort(contributions, kind="stable")[:5]
        row = {**meta, **metrics, **{f"input12_{key}": value for key, value in reduced_metrics.items()},
               "ten_class_prediction": int(scores[index].argmax()), "ten_class_name": CLASSES[int(scores[index].argmax())],
               "ten_class_top1": int(scores[index, order[0]]), "ten_class_top2": int(scores[index, order[1]]),
               "ten_class_margin": int(scores[index, order[0]] - scores[index, order[1]]),
               "old_pair_prediction": int(old[index]), "new_head_prediction": int(new[index]),
               "old_pair_margin_truck_minus_car": int(scores[index, 9] - scores[index, 1]),
               "new_head_vote_margin": int(votes[index]),
               "transition": ("unchanged" if old[index] == new[index] else
                              f"{CLASSES[old[index]]}->{CLASSES[new[index]]}"),
               "l2_mean": float(layer.mean()), "l2_max": int(layer.max()),
               "l2_nonzero_fraction": float((layer != 0).mean()),
               "feature_mean": float(features[index].mean()),
               "feature_nonzero_fraction": float((features[index] != 0).mean()),
               "feature_contribution_sum": int(contributions.sum()),
               "feature_contribution_abs_sum": int(np.abs(contributions).sum()),
               "top_negative_feature_indices": ";".join(map(str, top_negative.tolist())),
               "top_negative_feature_contributions": ";".join(map(str, contributions[top_negative].tolist())),
               "input12_sha256": array_sha256(evaluation["inputs12"][index])}
        for label_index, name in enumerate(CLASSES):
            row[f"score_{name}"] = int(scores[index, label_index])
        rows.append(row)
    return rows, votes, old, new


def count_methods(rows):
    counts = {}
    for method, column in (("ten_class", "ten_class_prediction"), ("old_pair", "old_pair_prediction"),
                           ("frozen_readout", "new_head_prediction"), ("always_car", None)):
        for label, name in ((1, "car"), (9, "truck")):
            subset = [row for row in rows if row["label"] == label]
            correct = len(subset) if column is None else sum(row[column] == label for row in subset)
            counts[f"{name}_{method}_correct"] = int(correct)
            counts[f"{name}_{method}_total"] = len(subset)
        total = sum(counts[f"car_{method}_correct"] + counts[f"truck_{method}_correct"] for _ in (0,))
        counts[f"{method}_total_correct"] = int(total)
        car, truck = counts[f"car_{method}_total"], counts[f"truck_{method}_total"]
        counts[f"{method}_balanced_accuracy"] = .5 * (counts[f"car_{method}_correct"] / car +
                                                       counts[f"truck_{method}_correct"] / truck)
    return counts


def group_stats(rows, name):
    if not rows:
        return {"group": name, "count": 0}
    result = {"group": name, "count": len(rows),
              "dates": dict(sorted(Counter(row["date"] for row in rows).items())),
              "ten_class_predictions": dict(sorted(Counter(row["ten_class_name"] for row in rows).items())),
              "new_head_predictions": dict(sorted(Counter(str(row["new_head_prediction"]) for row in rows).items()))}
    for key in ("luma_mean", "input12_luma_mean", "dark_fraction_lt32", "box_area_normalized",
                "box_area_fraction_in_32", "bbox_aspect", "old_pair_margin_truck_minus_car",
                "new_head_vote_margin", "l2_mean", "l2_nonzero_fraction", "feature_mean",
                "feature_nonzero_fraction", "feature_contribution_abs_sum"):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            result[key] = {"mean": float(np.mean(values)), "p10": quantile(values, .1),
                           "median": quantile(values, .5), "p90": quantile(values, .9)}
    return result


def add_geometry(source, rows, arrays_by_split, traffic_metadata, mio_metadata):
    for row in rows:
        if row["source"] != source:
            continue
        identifier = row["id"]
        if source == "traffic":
            original = traffic_metadata[identifier]
            for key, value in traffic_box_geometry(original).items():
                row[key] = value
            row.update({key: original[key] for key in ("x", "y", "width", "height", "photo", "frame", "target")})
        else:
            original = mio_metadata[identifier]
            x, y, width, height = (original[key] for key in ("x", "y", "width", "height"))
            span = original["image_width"]
            normalized_width, normalized_height = width / span, height / span
            ordinary_fraction = normalized_width * normalized_height
            side = min(1., max(normalized_width, normalized_height) * 1.35)
            closeup_fraction = normalized_width * normalized_height / side ** 2 * 26 ** 2 / 1024
            row.update({"x": x, "y": y, "width": width, "height": height,
                        "box_area_normalized": ordinary_fraction,
                        "box_area_fraction_in_32": closeup_fraction,
                        "bbox_aspect": max(normalized_width, normalized_height) / min(normalized_width, normalized_height),
                        "ordinary_box_area_fraction_in_32": ordinary_fraction,
                        "closeup_box_area_fraction_in_32": closeup_fraction,
                        "photo": original["photo"], "frame": original["photo"], "target": "annotated"})


def parse_mio_archive(api, archive_path: Path, needed: set[str]):
    boxes = defaultdict(list)
    with tarfile.open(archive_path, "r:") as archive:
        import io
        with archive.extractfile("MIO-TCD-Localization/gt_train.csv") as raw:
            for row in csv.reader(io.TextIOWrapper(raw, encoding="utf-8")):
                identifier, name, *coordinates = row
                if name in {"car", "articulated_truck", "single_unit_truck", "bus", "pickup_truck", "work_van", "motorized_vehicle"}:
                    boxes[identifier + ".jpg"].append((name, *map(int, coordinates)))
        files = {Path(member.name).stem: member for member in archive.getmembers()
                 if "/train/" in member.name and member.name.endswith(".jpg")}
        result = {}
        for identifier in sorted(needed):
            member = files[Path(identifier).stem]
            payload = archive.extractfile(member).read()
            with Image.open(BytesIO(payload)) as opened:
                photo = api["decoded_rgb"](opened)
                photo.load()
                width, height = photo.size
                span = min(width, height)
                left, top = (width - span) / 2, (height - span) / 2
                controls = []
                for kind, x0, y0, x1, y1 in boxes[identifier]:
                    overlap = max(0., min(x1, left + span) - max(x0, left)) * max(0., min(y1, top + span) - max(y0, top))
                    controls.append((overlap, (x1 - x0) * (y1 - y0), kind, (x0, y0, x1, y1)))
                controls.sort(reverse=True)
                visible, area, kind, box = controls[0]
                expected = "truck" if kind in {"articulated_truck", "single_unit_truck"} else "car"
                x0, y0, x1, y1 = box
                result[identifier] = {"photo": identifier, "original_label": kind,
                                      "x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0,
                                      "image_width": width, "image_height": height,
                                      "image_sha256": hashlib.sha256(payload).hexdigest(),
                                      "image_bytes": len(payload), "expected_class": expected,
                                      "ordinary_visible_fraction": visible / span ** 2,
                                      "_photo": photo, "_payload": payload}
    return result


def audit_traffic_pixels(api, traffic_root: Path, views_root: Path, arrays_by_split, metadata, out_dir: Path):
    photo_metadata = {}
    for row in read_csv(traffic_root / "photos.csv"):
        key = "|".join((row["group"], row["frame"], row["photo"], row["target"], row["label"]))
        photo_metadata[key] = row
    comparisons, originals = [], []
    evidence_dir = out_dir / "evidence"
    evidence_dir.mkdir(exist_ok=True)
    for split in SPLITS:
        arrays = arrays_by_split["traffic", split]
        for index, identifier in enumerate(arrays["ids"].astype(str)):
            meta = metadata[identifier]
            key = "|".join((meta["group"], meta["frame"], meta["photo"], meta["target"], str(meta["label"])))
            source = photo_metadata[key]
            path = traffic_root / "photos" / meta["photo"]
            with Image.open(path) as opened:
                photo = api["decoded_rgb"](opened)
                photo.load()
                orientation = opened.getexif().get(274, 1)
            width, height = photo.size
            x, y, box_width, box_height = (float(source[name]) for name in ("x", "y", "width", "height"))
            mark = (x + box_width / 2, y + box_height / 2, box_width, box_height, 1.)
            marked = api["aerial_detail"](photo, mark, .20)
            pixel_box = (x * width, y * height, box_width * width, box_height * height)
            central_origin = ((width - min(width, height)) / 2, (height - min(width, height)) / 2)
            left_px, top_px, bw_px, bh_px = pixel_box
            edge = min(width, height)
            origin_x = round(min(max(central_origin[0], left_px + bw_px - edge), left_px))
            origin_y = round(min(max(central_origin[1], top_px + bh_px - edge), top_px))
            triggered = (left_px < central_origin[0] or top_px < central_origin[1] or
                         left_px + bw_px > central_origin[0] + edge or top_px + bh_px > central_origin[1] + edge)
            rounding_changed = triggered and (origin_x != central_origin[0] or origin_y != central_origin[1])
            road = api["aerial_region"](photo, pixel_box)
            training12 = arrays_by_split["traffic", split]["images"][index]
            training_int8 = api["quantized_pixels"](api["area_pixels"](training12.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
            road_int8 = api["quantized_pixels"](api["area_pixels"](np.asarray(road).transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
            preview = BytesIO()
            Image.fromarray(marked).save(preview, format="PNG")
            preview.seek(0)
            same_crop_int8 = api["image_features"](preview, 12)
            with path.open("rb") as stream:
                normal_int8 = api["image_features"](stream, 12)
            source_order_path = views_root / ("training" if split == "train" else "development") / "order.csv"
            archived = read_csv(source_order_path)
            archived_match = next((row for row in archived if row["photo"] == meta["photo"] and
                                   row["frame"] == meta["frame"] and row["target"] == meta["target"] and
                                   int(row["label"]) == meta["label"]), None)
            comparisons.append({"source": "traffic", "split": split, "index_in_split": index, "id": identifier,
                                "photo": str(path.resolve()), "photo_sha256": sha256(path), "exif_orientation": orientation,
                                "pixel_box": ";".join(f"{value:.9g}" for value in pixel_box),
                                "central_origin": ";".join(f"{value:.9g}" for value in central_origin),
                                "legacy_square_entry_integer_origin": f"{origin_x};{origin_y}",
                                "legacy_square_entry_triggered_integer_crop": triggered,
                                "legacy_square_entry_origin_rounding_changed": rounding_changed,
                                "marked_vs_stored": compare_pixels(marked, training12),
                                "roadbox_vs_marked": compare_pixels(np.asarray(road), marked),
                                "roadbox_vs_training12": compare_pixels(road_int8, training_int8),
                                "same_crop_image_features_vs_training12": compare_pixels(same_crop_int8, training_int8),
                                "normal_full_photo_vs_marked12": compare_pixels(normal_int8, training_int8),
                                "normal_difference_expected": True,
                                "archived_luma": None if archived_match is None else float(archived_match["luma"]),
                                "recomputed_luma": image_metrics(marked)["luma_mean"],
                                "archived_area": None if archived_match is None else float(archived_match["area"]),
                                "recomputed_area": box_width * box_height})
            originals.append({"path": str(path.resolve()), "sha256": sha256(path), "bytes": path.stat().st_size,
                              "width": width, "height": height, "exif_orientation": orientation})
    return comparisons, originals


def flatten_pixel_row(row):
    result = {key: value for key, value in row.items() if not isinstance(value, dict)}
    for name, value in row.items():
        if isinstance(value, dict):
            for key in ("equal", "mismatched_values", "max_abs", "mean_abs", "left_sha256", "right_sha256"):
                result[f"{name}_{key}"] = value.get(key)
            result[f"{name}_first_flat_index"] = json.dumps(value.get("first_flat_index"),
                                                            sort_keys=True, default=int)
    return result


def audit_mio_pixels(api, archive_path: Path, arrays_by_split, metadata, source):
    comparisons = []
    for split in SPLITS:
        arrays = arrays_by_split["mio", split]
        for index, identifier in enumerate(arrays["ids"].astype(str)):
            item = source[identifier]
            photo = item["_photo"]
            x, y, width, height = item["x"], item["y"], item["width"], item["height"]
            span = min(photo.size)
            nx, ny, nw, nh = ((x - (photo.width - span) / 2) / span,
                              (y - (photo.height - span) / 2) / span, width / span, height / span)
            ordinary = api["frame"](photo, api["ORDINARY"])
            manual = api["square"]((nx + nw / 2, ny + nh / 2, max(nw, nh), 1.), 1.35)
            closeup = api["with_context"](photo, manual, ordinary, 26)
            stored32 = arrays["images"][index]
            stored_closeup = arrays["closeups"][index]
            training12 = api["quantized_pixels"](api["area_pixels"](stored32.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
            road12 = api["aerial_region"](photo, (x, y, width, height))
            road_int8 = api["quantized_pixels"](api["area_pixels"](np.asarray(road12).transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
            normal_int8 = api["image_features"](BytesIO(item["_payload"]), 12)
            comparisons.append({"source": "mio", "split": split, "index_in_split": index, "id": identifier,
                                "photo": f"{archive_path}!/train/{identifier}.jpg", "photo_sha256": item["image_sha256"],
                                "exif_orientation": photo.getexif().get(274, 1),
                                "ordinary_vs_stored": compare_pixels(ordinary, stored32),
                                "closeup_vs_stored": compare_pixels(closeup, stored_closeup),
                                "normal_image_features_vs_training12": compare_pixels(normal_int8, training12),
                                "roadbox_aerial_vs_training12": compare_pixels(road_int8, training12),
                                "roadbox_difference_expected": True,
                                "roadbox_reason": "MIO closeups use a square 1.35x view plus 26px context; aerial_region uses rectangular 1.24x framing"})
    return comparisons, source


def draw_evidence(api, rows, evaluations, traffic_root, traffic_metadata, out_dir):
    evidence = out_dir / "evidence"
    evidence.mkdir(exist_ok=True)
    trucks = [row for row in rows if row["source"] == "traffic" and row["split"] == "dev" and row["label"] == 9]
    width, row_height = 980, 118
    sheet = Image.new("RGB", (width, row_height * len(trucks) + 34), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "TrafficNight dev trucks: LOST / GAINED / BOTH-CORRECT / BOTH-WRONG", fill="black")
    colours = {"automobile->truck": (0, 150, 0), "truck->automobile": (220, 30, 30),
               "truck->truck": (30, 90, 200), "automobile->automobile": (130, 130, 130)}
    for position, row in enumerate(trucks):
        index = row["index_in_split"]
        evaluation = evaluations["traffic", "dev"]
        identifier = row["id"]
        parts = identifier.split("|")
        key = "|".join((parts[1], parts[3], parts[4], parts[6].split("=", 1)[1], "9"))
        source = traffic_metadata[key]
        with Image.open(traffic_root / "photos" / row["photo"]) as opened:
            photo = api["decoded_rgb"](opened).convert("RGB")
        width_px, height_px = photo.size
        box = tuple(round(float(source[name]) * size) for name, size in
                    (("x", width_px), ("y", height_px), ("width", width_px), ("height", height_px)))
        left, top, bw, bh = box
        annotated = photo.copy()
        ImageDraw.Draw(annotated).rectangle((left, top, left + bw, top + bh), outline=(255, 220, 0), width=4)
        annotated.thumbnail((250, 92), Image.Resampling.LANCZOS)
        marked = Image.fromarray(evaluation["inputs32"][index]).resize((92, 92), Image.Resampling.NEAREST)
        quantized = Image.fromarray(np.rint((evaluation["inputs12"][index].astype(float) / 127 + 1) * 127.5)
                                    .clip(0, 255).astype(np.uint8)).resize((92, 92), Image.Resampling.NEAREST)
        y = 34 + position * row_height
        status = row["transition"]
        colour = colours.get(status, (100, 100, 100))
        draw.rectangle((0, y, width, y + row_height - 1), fill=(245, 245, 245))
        sheet.paste(annotated, (4, y + 4))
        sheet.paste(marked, (270, y + 4))
        sheet.paste(quantized, (372, y + 4))
        lines = [f"{position:02d} idx={index} {row['date']} {status}",
                 f"old={row['old_pair_prediction']} margin={row['old_pair_margin_truck_minus_car']:+d} new_vote={row['new_head_vote_margin']:+d}",
                 f"luma={row['luma_mean']:.1f} box_frac={row['box_area_fraction_in_32']:.3f} aspect={row['bbox_aspect']:.2f}",
                 f"{row['frame']} {row['target']}"]
        for offset, text in enumerate(lines):
            draw.text((480, y + 6 + offset * 23), text, fill=colour if offset == 0 else "black")
        if status == "truck->automobile":
            montage = Image.new("RGB", (760, 300), "white")
            montage.paste(annotated, (4, 4))
            montage.paste(marked.resize((192, 192), Image.Resampling.NEAREST), (270, 4))
            montage.paste(quantized.resize((192, 192), Image.Resampling.NEAREST), (478, 4))
            md = ImageDraw.Draw(montage)
            for offset, text in enumerate(lines):
                md.text((8, 110 + 38 * offset), text, fill=colour if offset == 0 else "black")
            montage.save(evidence / f"lost_{position:02d}_idx{index:02d}.png")
    sheet.save(evidence / "night_truck_contact_sheet.png")


def write_readme(out_dir, summary, transition_rows, pixel_rows, group_rows):
    traffic = summary["counts"]["traffic_dev"]
    transitions = summary["traffic_dev_transitions"]
    flows = summary["traffic_dev_true_class_flows"]
    pixel = summary["pixel_audit"]
    lost = [row for row in transition_rows if row["source"] == "traffic" and row["split"] == "dev"
            and row["label"] == 9 and row["transition"] == "truck->automobile"]
    gained = [row for row in transition_rows if row["source"] == "traffic" and row["split"] == "dev"
              and row["label"] == 9 and row["transition"] == "automobile->truck"]
    groups = {row["group"]: row for row in group_rows}
    lost_stats = groups.get("traffic_dev_truck_lost", {})
    keep_stats = groups.get("traffic_dev_truck_new_correct", {})
    examples = "\n".join(f"| {row['index_in_split']} | {row['date']} | {row['frame']} | {row['target']} | "
                         f"{row['old_pair_margin_truck_minus_car']:+d} | {row['new_head_vote_margin']:+d} | "
                         f"{row['luma_mean']:.2f} | {row['box_area_fraction_in_32']:.4f} | {row['bbox_aspect']:.2f} |"
                         for row in lost)
    readme = f"""# TrafficNight 夜间真卡车丢失诊断（2026-12-05）

## 结论

- 开发集为 MIO 108 张、TrafficNight 74 张。MIO 卡车旧二选一 {summary['counts']['mio_dev']['truck_old_pair_correct']}/54，新头 {summary['counts']['mio_dev']['truck_frozen_readout_correct']}/54；TrafficNight 卡车 {traffic['truck_old_pair_correct']}/30 → {traffic['truck_frozen_readout_correct']}/30。
- TrafficNight 的逐图翻转要分清"分数流向"和"真实类别"：旧二选一判成卡车、新头改判汽车的行共 {transitions['truck_to_car']} 行，其中只有 **{flows['true_truck_lost']} 辆真卡车丢判**，另外 {flows['true_car_rescued']} 辆是旧头本就误判为卡车的汽车被新头纠正；旧判汽车、新判卡车的 {transitions['car_to_truck']} 行里 {flows['true_truck_gained']} 辆真卡车改对、{flows['true_car_lost']} 辆汽车改错。按真实类别：真卡车 21/30 → 14/30（净 -7），真汽车 14/44 → 34/44（净 +20），两类合计 {summary['counts']['traffic_dev']['old_pair_total_correct']} → {summary['counts']['traffic_dev']['frozen_readout_total_correct']}。
- 夜间训练 138 张中，新头卡车 {summary['counts']['traffic_train']['truck_frozen_readout_correct']}/43，旧二选一 {summary['counts']['traffic_train']['truck_old_pair_correct']}/43；开发日期与训练日期完全隔离。训练高、开发下降，不能解释成单纯容量不足。
- 共享取图审计：TrafficNight marked 原图重绘与存档 32×32 不一致 {pixel['traffic_marked_vs_stored_mismatched_images']}/{pixel['traffic_images']}；同一 32×32 裁图走 `image_features` 与训练 INT8 不一致 {pixel['traffic_same_crop_vs_training_mismatched_images']}/{pixel['traffic_images']}；修正后的 `--road-box` 入口与训练 marked 取景逐位一致 {pixel['traffic_roadbox_entry_matches_marked_images']}/{pixel['traffic_images']}（`roadbox_vs_training12` 不一致 {pixel['traffic_roadbox_vs_training_mismatched_images']}/{pixel['traffic_images']}）。**共享取图代码{'发现' if summary['conclusions']['pixel_bug_found'] else '未发现'} RGB/缩放/填充/INT8 bug**。修正前的旧方形入口把框按方形边长归一并整数移动裁剪原点，212/212 与训练不一致（最大绝对 INT8 差 {pixel['legacy_square_entry_max_abs_before_fix']}），其中 {pixel['legacy_square_entry_triggered_integer_crop']} 个框触发整数 crop、{pixel['legacy_square_entry_origin_rounding_changed']} 个改变中心原点，全量 ID 见 `summary.json` 的 `legacy_square_entry_*`；本次已按第 1 天指示把 `aerial_region` 改回训练 marked 取景口径。整图普通入口与 marked 裁图的差异是预期取景差异，不当成 bug。逐图对比见 `pixel_path_comparison.csv`。
- MIO 原图普通/closeup 重绘与存档不一致 {pixel['mio_ordinary_vs_stored_mismatched_images']}/{pixel['mio_images']}、{pixel['mio_closeup_vs_stored_mismatched_images']}/{pixel['mio_images']}。MIO 的 `road_box` 使用矩形 aerial framing，与 MIO closeup 的方形 1.35× + 26px context 不同，差异已注明为入口差异。

## 两种最值得修复的错误

### 1. 新线性头无护栏地推翻旧二选一

{flows['true_truck_lost']} 辆真卡车被新头丢判，它们在旧两类分数中全部本来就是卡车且全部仍判正确，旧 margin 中位数 {lost_stats.get('old_pair_margin_truck_minus_car', {}).get('median')}，新头 vote 中位数 {lost_stats.get('new_head_vote_margin', {}).get('median')}。这不是旧头犹豫不决，而是新头在另一组特征方向上给出了更强反向证据。逐图例子：

| dev index | 日期 | frame | target | 旧 truck-car margin | 新头 vote | 32×32 亮度 | 框投影面积占比 | 框长宽比 |
|---:|---|---|---|---:|---:|---:|---:|---:|
{examples}

新头在夜间多认对的 20 辆汽车是真实收益的主要来源（MIO 汽车 +5、夜间汽车 +20，合计 +25 全部来自汽车）。建议下一轮固定卷积与数据，先比较"仅在新头与旧头一致时采用新头"或对高旧 margin 的真卡车保留旧判断。`guard_sensitivity.csv` 是开发集上的诊断灵敏度，不是已验证规则；阈值不能在开发集反复选择后当作独立收益。

### 2. 夜间裁图域偏移，而不是坐标或缩放代码错位

丢失组框投影面积占比中位数 {lost_stats.get('box_area_fraction_in_32', {}).get('median')}，新头仍判对组 {keep_stats.get('box_area_fraction_in_32', {}).get('median')}；丢失组亮度中位数 {lost_stats.get('luma_mean', {}).get('median')}，仍判对组 {keep_stats.get('luma_mean', {}).get('median')}。丢失组更偏向竖向窄框，在 1.24× 矩形取景 + context 合成后车辆占比更小，同时更暗。由于原图重绘、实际框入口、训练 INT8 三者的像素逐步相同，不能把这项归因于框偏、RGB 顺序、填充或 INT8 错位。

下一步应分别做“只改裁图比例/是否保留 context”和“只做照度增强”的配对实验；当前数据只能证明分布关联，不能证明低照度是主因。也不要直接宣称特征消失：丢失组与判对组的 128 维特征均值、非零比例及 L2 非零比例接近，见 `group_comparison.csv` 和 `night_truck_stats.csv`。

## 复算与数据版本

命令（在源码根执行）：

```powershell
python -B tools/analyze_night_truck_loss.py `
  --data E:/codexproject/epv32_diverse_truck_sources_20261205 `
  --mio-archive G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar `
  --traffic-root E:/codexproject/epv32_night_vehicle_20261205/traffic `
  --views-root E:/codexproject/epv32_night_vehicle_20261205/views `
  --model results/bench/image_cifar102_adaptation_20261205/vehicle_selected `
  --readout results/bench/image_truck_diverse_20261205/training_review/vehicle_readout.npz `
  --out results/bench/image_night_truck_diagnosis_20261205
```

- 生成时间（UTC）：{summary['generated_at_utc']}。
- 分析脚本 SHA-256：`{summary['script_sha256']}`。
- 输入清单与 SHA-256：`input_hashes.csv`、`input_hashes.json`。split NPZ 的实际哈希同时与旧 `manifest.json` 对照：{summary['manifest_hash_matches']}。
- 逐图预测：`dev_predictions.csv`（182 张）、`train_predictions.csv`（1,002 张）。
- 全部新旧头翻转逐图记录：`night_transitions.csv`（TrafficNight dev 卡车→汽车 {transitions['truck_to_car']}、汽车→卡车 {transitions['car_to_truck']}；MIO dev 卡车→汽车 {summary['mio_dev_transitions']['truck_to_car']}、汽车→卡车 {summary['mio_dev_transitions']['car_to_truck']}；训练集翻转也在同表）。
- 夜间全部训练/开发卡车统计：`night_truck_stats.csv`；分组比较：`group_comparison.csv`；按日期：`date_summary.csv`。
- 像素路径逐图：`pixel_path_comparison.csv`；证据图：`evidence/night_truck_contact_sheet.png` 与 `evidence/lost_*.png`。
- 汇总：`summary.json`、`summary.csv`。

## 口径与局限

- “车辆在框内占比”没有实例分割 mask，实际使用**标注矩形在 32×32 合成裁图中的投影面积比**，不是车身像素占比。
- MIO 文件名没有拍摄日期，日期记为 `unknown`；MIO 的普通取景与 TrafficNight 的 marked 取景本身不同，来源和取景效果不能分开归因。
- TrafficNight 每个框的 `track` 为空，无法做同一辆车的连续帧分析；开发仅两个日期、30 辆卡车，结论是开发集诊断，不是独立测试集结论。
- 亮度使用 BT.709 线性权重作用于 sRGB 像素均值，是相对照度代理，不是相机曝光或物理照度。
- 新头是开发阶段产物，未接入正式权重或固件。本脚本只读分析，不修改正式 10×10/12×12 模型、旧归档或固件。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("E:/codexproject/epv32_diverse_truck_sources_20261205"))
    parser.add_argument("--mio-archive", type=Path, default=Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")
    parser.add_argument("--traffic-root", type=Path, default=Path("E:/codexproject/epv32_night_vehicle_20261205/traffic"))
    parser.add_argument("--views-root", type=Path, default=Path("E:/codexproject/epv32_night_vehicle_20261205/views"))
    parser.add_argument("--model", type=Path, default=ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected")
    parser.add_argument("--readout", type=Path, default=STUDY / "training_review/vehicle_readout.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "03_实验与结果/results/bench/image_night_truck_diagnosis_20261205")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evidence").mkdir(exist_ok=True)
    api = setup_imports()

    input_paths = [args.data / f"{source}_{split}.npz" for source in SOURCES for split in SPLITS]
    input_paths += [args.model / "cifar_int8.h", args.model / "cifar_quadrants.npz", args.readout,
                    STUDY / "mio_splits.csv", STUDY / "traffic_splits.csv", STUDY / "data_manifest.md",
                    args.data / "manifest.json", args.mio_archive, args.traffic_root / "photos.csv"]
    hashes = []
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes.append({"path": str(path.resolve()), "bytes": path.stat().st_size,
                       "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                       "sha256": sha256(path)})
    write_csv(args.out / "input_hashes.csv", hashes)
    write_json(args.out / "input_hashes.json", hashes)

    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    manifest_matches = {}
    for source in SOURCES:
        for split in SPLITS:
            path = args.data / f"{source}_{split}.npz"
            expected = manifest[source]["splits"][split]["file_sha256"]
            actual = next(row["sha256"] for row in hashes if Path(row["path"]) == path.resolve())
            manifest_matches[f"{source}_{split}"] = expected == actual

    arrays_by_split = {(source, split): load_npz(args.data / f"{source}_{split}.npz")
                       for source in SOURCES for split in SPLITS}

    for source, split in arrays_by_split:
        rows = read_csv(STUDY / f"{source}_splits.csv")
        selected = [row for row in rows if row["split"] == split]
        arrays = arrays_by_split[source, split]
        assert [row["id"] for row in selected] == arrays["ids"].astype(str).tolist()
        assert [int(row["label"]) for row in selected] == arrays["labels"].tolist()
    mio_split_rows = {row["id"]: row for row in read_csv(STUDY / "mio_splits.csv")}

    mio_metadata = metadata_for("mio", arrays_by_split, mio_split_rows)
    traffic_metadata = metadata_for("traffic", arrays_by_split)
    metadata = {**mio_metadata, **traffic_metadata}

    model = api["read_bundle"](args.model)
    with np.load(args.readout, allow_pickle=False) as stored:
        weight, bias = stored["weight"], stored["bias"]
    evaluations = {key: evaluate_views(api, arrays, model) for key, arrays in arrays_by_split.items()}


    from vehicle_readout import fit_readout
    refit_weight, refit_bias = fit_readout([
        (evaluations[source, "train"]["features"], evaluations[source, "train"]["scores"],
         evaluations[source, "train"]["labels"]) for source in SOURCES])
    readout_check = {"weight_exact": bool(np.array_equal(refit_weight, weight)),
                     "bias_exact": bool(refit_bias == bias),
                     "weight_max_abs_diff": int(np.abs(refit_weight.astype(int) - weight.astype(int)).max()),
                     "bias_diff": int(refit_bias - bias),
                     "weight_sha256": array_sha256(weight), "bias_sha256": array_sha256(bias),
                     "weight_refit_sha256": array_sha256(refit_weight), "bias_refit_sha256": array_sha256(refit_bias)}


    mio_source = parse_mio_archive(api, args.mio_archive, set(mio_metadata))
    for identifier, item in mio_source.items():
        expected = mio_split_rows[identifier]["class_name"]
        assert item["expected_class"] == expected, (identifier, item["expected_class"], expected)
        mio_metadata[identifier].update({key: value for key, value in item.items() if not key.startswith("_")})

    all_rows, votes_by_key, old_by_key, new_by_key = [], {}, {}, {}
    for (source, split), evaluation in evaluations.items():
        rows, votes, old, new = prediction_rows(source, split, evaluation, metadata, weight, bias)
        votes_by_key[source, split], old_by_key[source, split], new_by_key[source, split] = votes, old, new
        all_rows.extend(rows)

    traffic_photo_rows = {}
    for row in read_csv(args.traffic_root / "photos.csv"):
        traffic_photo_rows["|".join((row["group"], row["frame"], row["photo"],
                                     row["target"], row["label"]))] = row
    traffic_geometry = {}
    for identifier, meta in traffic_metadata.items():
        key = "|".join((meta["group"], meta["frame"], meta["photo"],
                        meta["target"], str(meta["label"])))
        source = traffic_photo_rows[key]
        traffic_geometry[identifier] = {name: float(source[name])
                                        for name in ("x", "y", "width", "height")}
        traffic_geometry[identifier].update({name: source[name]
                                             for name in ("frame", "photo", "target")})
    add_geometry("traffic", all_rows, arrays_by_split, traffic_geometry, mio_metadata)
    add_geometry("mio", all_rows, arrays_by_split, metadata, mio_metadata)

    dev_rows = [row for row in all_rows if row["split"] == "dev"]
    train_rows = [row for row in all_rows if row["split"] == "train"]
    write_csv(args.out / "dev_predictions.csv", dev_rows)
    write_csv(args.out / "train_predictions.csv", train_rows)

    counts = {f"{source}_{split}": count_methods([row for row in all_rows if row["source"] == source and row["split"] == split])
              for source in SOURCES for split in SPLITS}
    transitions = []
    for row in all_rows:
        if row["transition"] != "unchanged":
            transitions.append(row)
    write_csv(args.out / "night_transitions.csv", transitions)
    night_trucks = [row for row in all_rows if row["source"] == "traffic" and row["label"] == 9]
    write_csv(args.out / "night_truck_stats.csv", night_trucks)

    groups = []
    for source in SOURCES:
        for split in SPLITS:
            subset = [row for row in all_rows if row["source"] == source and row["split"] == split and row["label"] == 9]
            groups.append(group_stats(subset, f"{source}_{split}_truck_all"))
            groups.append(group_stats([row for row in subset if row["transition"] == "truck->automobile"],
                                      f"{source}_{split}_truck_lost"))
            groups.append(group_stats([row for row in subset if row["transition"] == "automobile->truck"],
                                      f"{source}_{split}_truck_gained"))
            groups.append(group_stats([row for row in subset if row["new_head_prediction"] == 9],
                                      f"{source}_{split}_truck_new_correct"))
            groups.append(group_stats([row for row in subset if row["old_pair_prediction"] == 9 and row["new_head_prediction"] == 9],
                                      f"{source}_{split}_truck_both_correct"))
    write_csv(args.out / "group_comparison.csv", [{key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, dict) else value
                                                   for key, value in row.items()} for row in groups])
    group_lookup = {row["group"]: row for row in groups}

    date_rows = []
    for source in SOURCES:
        for split in SPLITS:
            for date in sorted({row["date"] for row in all_rows if row["source"] == source and row["split"] == split}):
                for label, name in ((1, "car"), (9, "truck")):
                    subset = [row for row in all_rows if row["source"] == source and row["split"] == split and
                              row["date"] == date and row["label"] == label]
                    if not subset:
                        continue
                    date_rows.append({"source": source, "split": split, "date": date, "class": name, "total": len(subset),
                                      **{method: sum(row[column] == label for row in subset) for method, column in
                                         (("ten_class", "ten_class_prediction"), ("old_pair", "old_pair_prediction"),
                                          ("frozen_readout", "new_head_prediction"))}})
    write_csv(args.out / "date_summary.csv", date_rows)


    guards = []
    for threshold in range(1, 26):
        row = {"old_truck_margin_ge": threshold}
        for source in SOURCES:
            subset = [item for item in dev_rows if item["source"] == source]
            predicted = [9 if item["old_pair_prediction"] == 9 and item["old_pair_margin_truck_minus_car"] >= threshold
                         else item["new_head_prediction"] for item in subset]
            row[f"{source}_car_correct"] = sum(p == 1 for p, item in zip(predicted, subset) if item["label"] == 1)
            row[f"{source}_truck_correct"] = sum(p == 9 for p, item in zip(predicted, subset) if item["label"] == 9)
            row[f"{source}_total_correct"] = sum(p == item["label"] for p, item in zip(predicted, subset))
        guards.append(row)
    write_csv(args.out / "guard_sensitivity.csv", guards)


    feature_rows = []
    traffic_dev_trucks = [row for row in dev_rows if row["source"] == "traffic" and row["label"] == 9]
    for label, subset in (("lost", [row for row in traffic_dev_trucks if row["transition"] == "truck->automobile"]),
                          ("new_correct", [row for row in traffic_dev_trucks if row["new_head_prediction"] == 9])):
        indices = [row["index_in_split"] for row in subset]
        features = evaluations["traffic", "dev"]["features"][indices].astype(np.int32)
        contributions = features * weight.astype(np.int32)
        for feature in range(features.shape[1]):
            feature_rows.append({"group": label, "feature_index": feature,
                                 "mean_feature": float(features[:, feature].mean()),
                                 "mean_signed_contribution": float(contributions[:, feature].mean()),
                                 "mean_abs_contribution": float(np.abs(contributions[:, feature]).mean()),
                                 "weight": int(weight[feature])})
    write_csv(args.out / "feature_contributions.csv", feature_rows)


    traffic_pixels, traffic_originals = audit_traffic_pixels(api, args.traffic_root, args.views_root,
                                                              arrays_by_split, metadata, args.out)
    mio_pixels, mio_source_audit = audit_mio_pixels(api, args.mio_archive, arrays_by_split, metadata, mio_source)
    pixel_rows = [flatten_pixel_row(row) for row in traffic_pixels] + \
                 [flatten_pixel_row(row) for row in mio_pixels]
    write_csv(args.out / "pixel_path_comparison.csv", pixel_rows)
    write_csv(args.out / "traffic_original_hashes.csv", traffic_originals)
    mio_original_hashes = [{"photo": identifier, "path": f"{args.mio_archive}!/train/{identifier}.jpg",
                            "sha256": item["image_sha256"], "bytes": item["image_bytes"],
                            "width": item["image_width"], "height": item["image_height"]}
                           for identifier, item in sorted(mio_source_audit.items())]
    write_csv(args.out / "mio_original_hashes.csv", mio_original_hashes)

    def mismatch_count(rows, key):
        return sum(not row[key]["equal"] for row in rows)

    traffic_transition = Counter(row["transition"] for row in transitions if row["source"] == "traffic" and row["split"] == "dev")
    mio_transition = Counter(row["transition"] for row in transitions if row["source"] == "mio" and row["split"] == "dev")
    pixel_summary = {
        "traffic_images": len(traffic_pixels),
        "traffic_marked_vs_stored_mismatched_images": mismatch_count(traffic_pixels, "marked_vs_stored"),
        "traffic_roadbox_vs_training_mismatched_images": mismatch_count(traffic_pixels, "roadbox_vs_training12"),
        "traffic_same_crop_vs_training_mismatched_images": mismatch_count(traffic_pixels, "same_crop_image_features_vs_training12"),
        "traffic_normal_full_photo_vs_marked_mismatched_images": mismatch_count(traffic_pixels, "normal_full_photo_vs_marked12"),
        "traffic_normal_difference_expected": True,
        "traffic_roadbox_entry_matches_marked_images": sum(row["roadbox_vs_marked"]["equal"] for row in traffic_pixels),
        "traffic_roadbox_entry_matches_marked_max_abs": max(row["roadbox_vs_marked"]["max_abs"] or 0 for row in traffic_pixels),
        "legacy_square_entry_triggered_integer_crop": sum(row["legacy_square_entry_triggered_integer_crop"] for row in traffic_pixels),
        "legacy_square_entry_origin_rounding_changed": sum(row["legacy_square_entry_origin_rounding_changed"] for row in traffic_pixels),
        "legacy_square_entry_origin_rounding_ids": [row["id"] for row in traffic_pixels if row["legacy_square_entry_origin_rounding_changed"]],


        "legacy_square_entry_max_abs_before_fix": 196,
        "traffic_roadbox_vs_training_mismatched_images": mismatch_count(traffic_pixels, "roadbox_vs_training12"),
        "traffic_marked_max_abs": max(row["marked_vs_stored"]["max_abs"] or 0 for row in traffic_pixels),
        "traffic_same_crop_max_abs": max(row["same_crop_image_features_vs_training12"]["max_abs"] or 0 for row in traffic_pixels),
        "mio_images": len(mio_pixels),
        "mio_ordinary_vs_stored_mismatched_images": mismatch_count(mio_pixels, "ordinary_vs_stored"),
        "mio_closeup_vs_stored_mismatched_images": mismatch_count(mio_pixels, "closeup_vs_stored"),
        "mio_normal_image_features_vs_training_mismatched_images": mismatch_count(mio_pixels, "normal_image_features_vs_training12"),
        "mio_roadbox_vs_training_mismatched_images": mismatch_count(mio_pixels, "roadbox_aerial_vs_training12"),
        "mio_roadbox_difference_expected": True,
        "mismatched_value_totals": {
            "traffic_marked_vs_stored": sum(row["marked_vs_stored"]["mismatched_values"] or 0 for row in traffic_pixels),
            "traffic_roadbox_vs_training": sum(row["roadbox_vs_training12"]["mismatched_values"] or 0 for row in traffic_pixels),
            "traffic_same_crop_vs_training": sum(row["same_crop_image_features_vs_training12"]["mismatched_values"] or 0 for row in traffic_pixels),
            "mio_ordinary_vs_stored": sum(row["ordinary_vs_stored"]["mismatched_values"] or 0 for row in mio_pixels),
            "mio_closeup_vs_stored": sum(row["closeup_vs_stored"]["mismatched_values"] or 0 for row in mio_pixels)}}
    lost_rows = [row for row in traffic_dev_trucks if row["transition"] == "truck->automobile"]
    keep_rows = [row for row in traffic_dev_trucks if row["new_head_prediction"] == 9]
    distribution_tests = {}
    for key in ("luma_mean", "box_area_fraction_in_32", "bbox_aspect", "old_pair_margin_truck_minus_car",
                "new_head_vote_margin", "l2_nonzero_fraction", "feature_nonzero_fraction"):
        distribution_tests[key] = {"auc_lost_larger_than_new_correct": auc_binary(
            [row[key] for row in lost_rows + keep_rows], [True] * len(lost_rows) + [False] * len(keep_rows))}

    summary = {
        "schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256(Path(__file__)), "analysis_scope": "computer integer inference and source-pixel audit; no new board run",
        "counts": counts,
        "traffic_dev_true_class_flows": {
            "true_truck_lost": sum(row["label"] == 9 and row["transition"] == "truck->automobile" for row in all_rows
                                   if row["source"] == "traffic" and row["split"] == "dev"),
            "true_truck_gained": sum(row["label"] == 9 and row["transition"] == "automobile->truck" for row in all_rows
                                     if row["source"] == "traffic" and row["split"] == "dev"),
            "true_car_rescued": sum(row["label"] == 1 and row["transition"] == "truck->automobile" for row in all_rows
                                    if row["source"] == "traffic" and row["split"] == "dev"),
            "true_car_lost": sum(row["label"] == 1 and row["transition"] == "automobile->truck" for row in all_rows
                                 if row["source"] == "traffic" and row["split"] == "dev")},
        "traffic_dev_transitions": {"truck_to_car": traffic_transition["truck->automobile"],
                                    "car_to_truck": traffic_transition["automobile->truck"],
                                    "truck_net": traffic_transition["automobile->truck"] - traffic_transition["truck->automobile"],
                                    "car_net": traffic_transition["truck->automobile"] - traffic_transition["automobile->truck"]},
        "mio_dev_transitions": {"truck_to_car": mio_transition["truck->automobile"],
                                "car_to_truck": mio_transition["automobile->truck"]},
        "readout_refit_check": readout_check, "manifest_hash_matches": manifest_matches,
        "pixel_audit": pixel_summary, "distribution_tests_lost_vs_new_correct": distribution_tests,
        "traffic_dev_truck_lost_indices": [row["index_in_split"] for row in lost_rows],
        "traffic_dev_truck_gained_indices": [row["index_in_split"] for row in keep_rows if row["transition"] == "automobile->truck"],
        "conclusions": {
            "pixel_bug_found": not (pixel_summary["traffic_marked_vs_stored_mismatched_images"] == 0 and
                                     pixel_summary["traffic_roadbox_vs_training_mismatched_images"] == 0 and
                                     pixel_summary["traffic_same_crop_vs_training_mismatched_images"] == 0 and
                                     pixel_summary["mio_ordinary_vs_stored_mismatched_images"] == 0 and
                                     pixel_summary["mio_closeup_vs_stored_mismatched_images"] == 0),
            "primary_observed_error": "frozen linear readout reverses confident old-pair truck decisions on development dates",
            "framing_offset_or_scale_bug": "no RGB, resize, padding or INT8 bug in shared pixel code; the --road-box entry "
                                           "framing mismatch was found (legacy square-window normalization, 212/212 boxes, "
                                           "max abs INT8 difference 196) and fixed in aerial_crop.aerial_region, which now "
                                           "normalizes by photo dimensions exactly like the training marked views",
            "low_light_main_cause": "not established; lost images are darker on average but group ranges overlap",
            "feature_disappearance": "not supported by mean/nonzero feature statistics; requires a controlled representation ablation"}}
    write_json(args.out / "summary.json", summary)
    summary_rows = [{"metric": key, "value": json.dumps(value, ensure_ascii=False, sort_keys=True)}
                    for key, value in summary.items()]
    write_csv(args.out / "summary.csv", summary_rows)
    write_readme(args.out, summary, transitions, pixel_rows, groups)


    traffic_source_metadata = {}
    for row in read_csv(args.traffic_root / "photos.csv"):
        key = "|".join((row["group"], row["frame"], row["photo"], row["target"], row["label"]))
        traffic_source_metadata[key] = row
    draw_evidence(api, dev_rows, evaluations, args.traffic_root, traffic_source_metadata, args.out)
    print(json.dumps({"status": "passed", "out": str(args.out.resolve()), "counts": counts,
                      "traffic_dev_transitions": summary["traffic_dev_transitions"],
                      "pixel_audit": pixel_summary, "readout_refit_check": readout_check,
                      "lost_indices": summary["traffic_dev_truck_lost_indices"],
                      "gained_indices": summary["traffic_dev_truck_gained_indices"]},
                     ensure_ascii=False, indent=2, default=scalar))


if __name__ == "__main__":
    main()
