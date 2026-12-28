"""Prepare sequence-disjoint A2D2 front-camera car/truck datasets."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from functools import partial
from io import BytesIO
import json
from pathlib import Path
from threading import local
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageOps
import requests


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXCLUDE = ROOT / "03_实验与结果/图表与数据表格/image_balanced_training_20261205__a2d2_photos.csv"
BUCKET = "https://audi-autonomous-driving-dataset.s3.eu-central-1.amazonaws.com"
BOXES = "camera_lidar_semantic_bboxes/"
FRONT = "cam_front_center/"
SIZE = (1920, 1208)
RESAMPLE = Image.Resampling.LANCZOS
ROAD_VEHICLES = {"Car", "Truck", "VanSUV", "Bus", "Trailer", "UtilityVehicle", "EmergencyVehicle"}
TARGETS = {"Car": 1, "Truck": 9}
CLASS_NAMES = {1: "car", 9: "truck"}
SPLITS = ("train", "dev", "holdout")
S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
CLIENTS = local()
MANIFEST_FIELDS = (
    "split", "id", "label", "class_name", "sequence", "frame", "area", "annotation", "photo"
)


def request(url, params=None):
    if not hasattr(CLIENTS, "session"):
        CLIENTS.session = requests.Session()
    for attempt in range(3):
        try:
            with CLIENTS.session.get(url, params=params, timeout=25) as response:
                response.raise_for_status()
                return response.content
        except requests.RequestException:
            if attempt == 2:
                raise


def listing(prefix, folders=False):
    params = {"list-type": "2", "prefix": prefix}
    if folders:
        params["delimiter"] = "/"
    keys = []
    while True:
        source = ElementTree.fromstring(request(BUCKET, params=params))
        path = f"{S3}CommonPrefixes/{S3}Prefix" if folders else f"{S3}Contents/{S3}Key"
        keys.extend(item.text for item in source.findall(path))
        next_page = source.findtext(f"{S3}NextContinuationToken")
        if next_page is None:
            return keys
        params["continuation-token"] = next_page


def intersects(box, crop):
    x, y, width, height = box
    left, top, right, bottom = crop
    return max(0, min(x + width, right) - max(x, left)) * max(0, min(y + height, bottom) - max(y, top))


def dominant(objects, width, height):
    side = min(width, height)
    left, top = (width - side) / 2, (height - side) / 2
    extent = (left, top, left + side, top + side)
    ranked = sorted(((intersects(box, extent), label, box, suitable)
                     for label, box, suitable in objects), reverse=True)
    if not ranked:
        return None
    visible, group, box, suitable = ranked[0]
    if group not in TARGETS or not suitable or min(box[2:]) < 24:
        return None
    if visible < max(.008 * side ** 2, .80 * box[2] * box[3]):
        return None
    if any(other != group and area >= .50 * visible for area, other, _, _ in ranked[1:]):
        return None
    return box, TARGETS[group], visible / side ** 2


def primary_vehicle(key, cache):
    path = cache / Path(key).name
    if not path.is_file():
        path.write_bytes(request(BUCKET + "/" + quote(key)))
    boxes = json.loads(path.read_bytes())
    objects = []
    for annotation in boxes.values():
        label = annotation["class"]
        if label not in ROAD_VEHICLES:
            continue
        x0, y0, x1, y1 = annotation["2d_bbox"]
        size = (x0, y0, x1 - x0, y1 - y0)
        qualified = annotation["occlusion"] <= 2 and annotation["truncation"] <= .25
        objects.append((label, size, qualified))
    return dominant(objects, *SIZE)


def look_at_box(key, cache):
    target = primary_vehicle(key, cache)
    if target is None:
        return None
    _, label, coverage = target
    picture = key.replace("/label3D/", "/camera/").replace("_label3D_", "_camera_").removesuffix(".json") + ".png"
    number = int(Path(key).stem.split("_")[-1])
    sequence = key.split("/")[1]
    return dict(
        annotation=key,
        photo=picture,
        sequence=sequence,
        frame=number,
        label=label,
        area=coverage,
        id=f"{sequence}_{number:06d}",
    )


def photo_pixels(row):
    payload = request(BUCKET + "/" + quote(row["photo"]))
    with Image.open(BytesIO(payload)) as image:
        if image.size != SIZE:
            raise ValueError(f"Unexpected A2D2 image size {image.size} in {row['photo']}")
        return np.asarray(ImageOps.fit(image.convert("RGB"), (32, 32), method=RESAMPLE))


def evenly(keys, limit):
    keys = sorted(key for key in keys if key.endswith(".json"))
    indices = np.linspace(0, len(keys) - 1, min(limit, len(keys)), dtype=int)
    return [keys[index] for index in indices]


def small_rgb(images):
    return images.reshape(-1, 8, 4, 8, 4, 3).mean((2, 4), dtype=np.float32)


def normalize(views):
    vectors = views.reshape(len(views), -1).copy()
    vectors -= vectors.mean(axis=1, keepdims=True)
    vectors /= np.maximum(1, np.linalg.norm(vectors, axis=1, keepdims=True))
    return vectors


def matches_source(images, source, inverted):
    vectors = normalize(images)
    flags = []
    for start in range(0, len(vectors), 64):
        trial = vectors[start:start + 64]
        flags.extend((np.maximum((trial @ source.T).max(axis=1), (trial @ inverted.T).max(axis=1)) >= .995).tolist())
    return np.asarray(flags)


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_prior_sequences(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "sequence" not in reader.fieldnames:
            raise ValueError(f"Exclusion manifest has no sequence column: {path}")
        rows = list(reader)
    sequences = sorted({row["sequence"].strip() for row in rows if row["sequence"].strip()})
    return rows, sequences


def split_sequences(sequences, seed):
    ordered = sorted(sequences)
    np.random.default_rng(seed).shuffle(ordered)
    count = len(ordered)
    raw = {name: count * ratio for name, ratio in (("train", .6), ("dev", .2), ("holdout", .2))}
    assigned = {name: int(np.floor(value)) for name, value in raw.items()}
    remainder = count - sum(assigned.values())

    priority = {"train": 0, "holdout": 1, "dev": 2}
    order = sorted(SPLITS, key=lambda name: (-(raw[name] - assigned[name]), priority[name]))
    for name in order[:remainder]:
        assigned[name] += 1
    result = {}
    start = 0
    for name in SPLITS:
        result[name] = ordered[start:start + assigned[name]]
        start += assigned[name]
    return result


def scan_annotations(scenes, cache, annotations_per_sequence, workers):
    candidates = []
    listed = {}
    sampled = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = pool.map(listing, [scene + "label3D/" + FRONT for scene in scenes])
        requested = []
        for scene, keys in zip(scenes, batches, strict=True):
            sequence = scene.split("/")[1]
            chosen = evenly(keys, annotations_per_sequence)
            listed[sequence] = sum(key.endswith(".json") for key in keys)
            sampled[sequence] = len(chosen)
            requested.extend(chosen)
        print("A2D2 annotated frames sampled", len(requested), "sequences", len(scenes), flush=True)
        for row in pool.map(partial(look_at_box, cache=cache), requested):
            if row:
                candidates.append(row)
    return candidates, listed, sampled


def apply_frame_rules(candidates, per_sequence_class_cap, min_frame_gap, seed):
    by_sequence = defaultdict(list)
    for row in candidates:
        by_sequence[row["sequence"]].append(row)
    rng = np.random.default_rng(seed + 1)
    selected = []
    rejections = Counter()
    for sequence in sorted(by_sequence):
        rows = by_sequence[sequence]
        class_counts = Counter()
        frames = []
        for index in rng.permutation(len(rows)):
            row = rows[index]
            if class_counts[row["label"]] >= per_sequence_class_cap:
                rejections["per_sequence_class_cap"] += 1
                continue
            if any(abs(row["frame"] - previous) < min_frame_gap for previous in frames):
                rejections["frame_gap"] += 1
                continue
            class_counts[row["label"]] += 1
            frames.append(row["frame"])
            selected.append(row)
    return selected, rejections


def duplicate_detail(miniature, previous, previous_rows, threshold):
    source = normalize(previous)
    inverted = normalize(previous[:, :, ::-1])
    matched = matches_source(miniature, source, inverted)[0]
    if not matched:
        return False, None, None, None
    trial = normalize(miniature)
    direct_scores = (trial @ source.T)[0]
    mirror_scores = (trial @ inverted.T)[0]
    direct_index = int(np.argmax(direct_scores))
    mirror_index = int(np.argmax(mirror_scores))
    if mirror_scores[mirror_index] > direct_scores[direct_index]:
        return True, "mirror", previous_rows[mirror_index], float(mirror_scores[mirror_index])
    return True, "thumbnail", previous_rows[direct_index], float(direct_scores[direct_index])


def counter_dict(counter):
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def split_label_counts(rows):
    counts = Counter((row["split"], row["label"]) for row in rows)
    return {split: {CLASS_NAMES[label]: int(counts[split, label]) for label in (1, 9)} for split in SPLITS}


def validate_retained(rows, prior_sequences, sequence_split, per_sequence_class_cap, min_frame_gap):
    by_split_sequence = defaultdict(list)
    class_counts = Counter()
    ids = Counter()
    for row in rows:
        by_split_sequence[row["split"], row["sequence"]].append(row["frame"])
        class_counts[row["split"], row["sequence"], row["label"]] += 1
        ids[row["id"]] += 1
    gap_violations = []
    for (split, sequence), frames in sorted(by_split_sequence.items()):
        frames = sorted(frames)
        for previous, current in zip(frames, frames[1:]):
            if current - previous < min_frame_gap:
                gap_violations.append(dict(split=split, sequence=sequence, previous=previous, current=current))
    cap_violations = [
        dict(split=split, sequence=sequence, label=label, count=int(count))
        for (split, sequence, label), count in sorted(class_counts.items())
        if count > per_sequence_class_cap
    ]
    split_sets = {name: set(sequence_split[name]) for name in SPLITS}
    cross_split = {
        f"{left}_{right}": sorted(split_sets[left] & split_sets[right])
        for left, right in (("train", "dev"), ("train", "holdout"), ("dev", "holdout"))
    }
    return {
        "prior_sequence_overlap": sorted({row["sequence"] for row in rows} & set(prior_sequences)),
        "cross_split_sequence_overlap": cross_split,
        "frame_gap_violations": gap_violations,
        "per_sequence_class_cap_violations": cap_violations,
        "duplicate_id_count": sum(count - 1 for count in ids.values() if count > 1),
    }


def save_split(path, rows, photos):
    if photos:
        images = np.stack(photos).astype(np.uint8, copy=False)
    else:
        images = np.empty((0, 32, 32, 3), dtype=np.uint8)
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    ids = np.asarray([row["id"] for row in rows], dtype=np.str_)
    sequences = np.asarray([row["sequence"] for row in rows], dtype=np.str_)
    np.savez_compressed(path, images=images, labels=labels, ids=ids, sequences=sequences)
    return images, labels, ids, sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, default=DEFAULT_EXCLUDE)
    parser.add_argument("--annotations-per-sequence", type=int, default=112)
    parser.add_argument("--per-sequence-class-cap", type=int, default=12)
    parser.add_argument("--min-frame-gap", type=int, default=50)
    parser.add_argument("--train-per-class", type=int, default=256)
    parser.add_argument("--dev-per-class", type=int, default=128)
    parser.add_argument("--holdout-per-class", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261383)
    parser.add_argument("--workers", type=int, default=22)
    args = parser.parse_args()
    if args.annotations_per_sequence < 1 or args.per_sequence_class_cap < 1 or args.min_frame_gap < 1:
        parser.error("annotation, cap, and frame-gap values must be positive")
    if min(args.train_per_class, args.dev_per_class, args.holdout_per_class) < 0:
        parser.error("per-class targets must be non-negative")

    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "boxes"
    cache.mkdir(exist_ok=True)
    prior_rows, prior_sequences = load_prior_sequences(args.exclude_manifest)

    scenes = [path for path in listing(BOXES, folders=True) if path.split("/")[1][:4] == "2018"]
    scenes = sorted(scenes)
    scene_by_sequence = {scene.split("/")[1]: scene for scene in scenes}
    eligible_sequences = sorted(set(scene_by_sequence) - set(prior_sequences))
    sequence_split = split_sequences(eligible_sequences, args.seed)
    sequence_to_split = {sequence: split for split, values in sequence_split.items() for sequence in values}

    print(
        "A2D2 2018 sequences", len(scenes),
        "excluded prior-use", len(set(scene_by_sequence) & set(prior_sequences)),
        "eligible new", len(eligible_sequences),
        flush=True,
    )
    print("Sequence split", {name: len(values) for name, values in sequence_split.items()}, flush=True)

    candidates, listed, sampled = scan_annotations(
        [scene_by_sequence[sequence] for sequence in eligible_sequences],
        cache,
        args.annotations_per_sequence,
        args.workers,
    )
    for row in candidates:
        row["split"] = sequence_to_split[row["sequence"]]
    print("Qualified before frame rules", Counter(row["label"] for row in candidates), flush=True)

    frame_selected, frame_rejections = apply_frame_rules(
        candidates, args.per_sequence_class_cap, args.min_frame_gap, args.seed
    )
    print("Qualified after frame rules", Counter(row["label"] for row in frame_selected), flush=True)

    split_order = {name: index for index, name in enumerate(SPLITS)}
    choices = sorted(
        frame_selected,
        key=lambda row: (split_order[row["split"]], row["label"], row["sequence"], row["frame"]),
    )
    photos = []
    retained = []
    earlier = []
    earlier_rows = []
    duplicates = []
    duplicate_rejections = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row, image in zip(choices, pool.map(photo_pixels, choices), strict=True):
            miniature = small_rgb(image[None])
            if earlier:
                previous = np.concatenate(earlier)
                matched, reason, matched_row, score = duplicate_detail(
                    miniature, previous, earlier_rows, .995
                )
                if matched:
                    duplicate_rejections[row["split"], row["label"], reason] += 1
                    duplicates.append(dict(
                        id=row["id"],
                        split=row["split"],
                        label=row["label"],
                        sequence=row["sequence"],
                        frame=row["frame"],
                        reason=reason,
                        matched_id=matched_row["id"],
                        matched_sequence=matched_row["sequence"],
                        similarity=score,
                    ))
                    continue
            earlier.append(miniature)
            earlier_rows.append(row)
            photos.append(image)
            retained.append(row)

    targets = {
        "train": {1: args.train_per_class, 9: args.train_per_class},
        "dev": {1: args.dev_per_class, 9: args.dev_per_class},
        "holdout": {1: args.holdout_per_class, 9: args.holdout_per_class},
    }
    accepted_before_target_limit = len(retained)


    limited = []
    limited_photos = []
    per_class = Counter()
    for row, photo in zip(retained, photos, strict=True):
        key = row["split"], row["label"]
        if per_class[key] >= targets[row["split"]][row["label"]]:
            continue
        per_class[key] += 1
        limited.append(row)
        limited_photos.append(photo)
    retained = limited
    photos = limited_photos

    manifest_rows = [
        {field: row[field] for field in MANIFEST_FIELDS}
        for row in retained
    ]
    write_csv(args.out / "manifest.csv", MANIFEST_FIELDS, manifest_rows)

    output_info = {}
    for split in SPLITS:
        indices = [index for index, row in enumerate(retained) if row["split"] == split]
        rows = [retained[index] for index in indices]
        split_photos = [photos[index] for index in indices]
        path = args.out / f"a2d2_{split}.npz"
        images, labels, ids, sequences = save_split(path, rows, split_photos)
        write_csv(args.out / f"a2d2_{split}_manifest.csv", MANIFEST_FIELDS,
                  [{field: row[field] for field in MANIFEST_FIELDS} for row in rows])
        counts = Counter(row["label"] for row in rows)
        output_info[split] = {
            "path": str(path.resolve()),
            "count": len(rows),
            "counts": {CLASS_NAMES[label]: int(counts[label]) for label in (1, 9)},
            "targets_per_class": {CLASS_NAMES[label]: targets[split][label] for label in (1, 9)},
            "gaps": {CLASS_NAMES[label]: max(0, targets[split][label] - int(counts[label])) for label in (1, 9)},
            "images_shape": list(images.shape),
            "images_dtype": str(images.dtype),
            "labels_dtype": str(labels.dtype),
            "ids_dtype": str(ids.dtype),
            "sequences_dtype": str(sequences.dtype),
            "sequence_count": len(set(sequences.tolist())),
        }

    sequence_rows = []
    for sequence in sorted(scene_by_sequence):
        excluded = sequence in prior_sequences
        sequence_rows.append(dict(
            sequence=sequence,
            status="excluded_prior_use" if excluded else "eligible_new",
            split="" if excluded else sequence_to_split[sequence],
            prior_use=excluded,
            reason="present_in_exclusion_manifest" if excluded else "new_2018_bboxes_sequence",
        ))
    write_csv(args.out / "sequence_split.csv",
              ("sequence", "status", "split", "prior_use", "reason"), sequence_rows)

    validation = validate_retained(
        retained, prior_sequences, sequence_split, args.per_sequence_class_cap, args.min_frame_gap
    )
    any_gap = any(gap for info in output_info.values() for gap in info["gaps"].values())
    if not eligible_sequences:
        status = "blocked_no_eligible_2018_sequences"
    elif any_gap:
        status = "shortfall"
    else:
        status = "complete"

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "source": {
            "bucket": BUCKET,
            "bboxes_prefix": BOXES,
            "front_camera_prefix": FRONT,
            "image_size": list(SIZE),
            "output_image_size": [32, 32, 3],
        },
        "exclusion": {
            "manifest": str(args.exclude_manifest.resolve()),
            "row_count": len(prior_rows),
            "sequence_count": len(prior_sequences),
            "sequences": prior_sequences,
        },
        "discovery": {
            "bboxes_2018_sequence_count": len(scenes),
            "bboxes_2018_sequences": sorted(scene_by_sequence),
            "excluded_prior_use_count": len(set(scene_by_sequence) & set(prior_sequences)),
            "eligible_new_sequence_count": len(eligible_sequences),
            "eligible_new_sequences": eligible_sequences,
        },
        "sequence_split": {
            "method": "seeded whole-sequence permutation; largest-remainder 60/20/20",
            "seed": args.seed,
            "counts": {name: len(values) for name, values in sequence_split.items()},
            "sequences": sequence_split,
        },
        "rules": {
            "annotations_per_sequence": args.annotations_per_sequence,
            "per_sequence_class_cap": args.per_sequence_class_cap,
            "minimum_frame_gap": args.min_frame_gap,
            "frame_gap_scope": "all retained frames within each sequence, across both classes",
            "similarity_threshold": .995,
            "similarity_scope": "global across all splits and classes",
            "mirror_similarity": True,
            "dominant_rule": "reused prepare_road_views.dominant; Car=1, Truck=9",
        },
        "annotation_scan": {
            "listed_json_by_sequence": listed,
            "sampled_json_by_sequence": sampled,
            "sampled_json_total": sum(sampled.values()),
            "dominant_candidates_by_label": counter_dict(Counter(row["label"] for row in candidates)),
            "dominant_candidates_by_split_label": counter_dict(Counter((row["split"], row["label"]) for row in candidates)),
        },
        "frame_filter": {
            "selected_by_split_label": counter_dict(Counter((row["split"], row["label"]) for row in frame_selected)),
            "rejections": counter_dict(frame_rejections),
        },
        "deduplication": {
            "downloaded_candidates": len(choices),
            "accepted_before_target_limit": accepted_before_target_limit,
            "rejected_total": len(duplicates),
            "rejected_by_reason": counter_dict(Counter(row["reason"] for row in duplicates)),
            "rejected_by_split_label_reason": counter_dict(
                Counter((row["split"], row["label"], row["reason"]) for row in duplicates)
            ),
            "duplicates": duplicates,
        },
        "outputs": output_info,
        "validation": validation,
    }
    with (args.out / "audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print("A2D2 retained", {split: output_info[split]["count"] for split in SPLITS}, flush=True)
    print("A2D2 class counts", split_label_counts(retained), flush=True)
    print("A2D2 dedup rejected", len(duplicates), counter_dict(Counter(row["reason"] for row in duplicates)), flush=True)
    print("A2D2 status", status, flush=True)
    print("Audit", (args.out / "audit.json").resolve(), flush=True)


if __name__ == "__main__":
    main()
