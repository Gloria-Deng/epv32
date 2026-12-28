"""Prepare strictly disjoint round-2 COCO-train and Open Images holdouts."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/工具脚本"))

from prepare_cifar_coco import LABELS, intersects  # noqa: E402
from prepare_cifar_constrained_holdout import (  # noqa: E402
    COCO_CLASSES,
    COCO_TRAIN_SOURCE,
    coco_candidates,
    evaluate_open_case,
    load_coco_case,
)
from prepare_cifar_robust_sources import (  # noqa: E402
    FOCUS,
    OPEN_IMAGES,
    flickr_id,
    target_boxes,
)


DEFAULT_OUT = Path("E:/codexproject/epv32_constrained_holdout_round2_20261205")
DEFAULT_FIRST_ROUND = Path("E:/codexproject/epv32_constrained_holdout_20261205")
DEFAULT_COCO_TRAIN = Path("E:/codexproject/epv32_source_robustness_20261205/instances_train2017.json")
DEFAULT_COCO_VAL = Path("E:/codexproject/epv32_image_20261205/instances_val2017.json")
DEFAULT_OI_CLASSES = Path("E:/codexproject/epv32_source_robustness_20261205/oid_classes.csv")
DEFAULT_OI_BOXES = Path("E:/codexproject/epv32_cross_source_conv2_20261205/oi-test-boxes.csv")
DEFAULT_OI_METADATA = Path("E:/codexproject/epv32_cross_source_conv2_20261205/oi-test-images.csv")
COCO_SEED = 20261206
OI_SEED = 20261207
HISTORY_ROOTS = (ROOT / "03_实验与结果/results", Path("E:/codexproject"))
HISTORY_CSV_NAMES = {
    "coco_partition.csv",
    "coco_train_partitions.csv",
    "coco_holdout_manifest.csv",
    "coco_train_holdout_manifest.csv",
    "background_by_image.csv",
    "open_images_manifest.csv",
    "open_images_holdout_manifest.csv",
    "open_full_scene_photos.csv",
    "open_training_photos.csv",
    "open_partition.csv",
}
HISTORY_PRUNED_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules"}
ROUND2_DATA_NAMES = (
    "coco_train_holdout_round2.npz",
    "coco_train_holdout_round2_manifest.csv",
    "open_images_holdout_round2.npz",
    "open_images_holdout_round2_manifest.csv",
)
_HISTORY_DISCOVERY_CACHE = {}
COCO_ID_FIELDS = (
    "image_id",
    "coco_image_id",
    "coco_id",
    "same_background_id",
    "other_background_id",
)
COCO_MARKER_FIELDS = {
    "source_photo_id",
    "same_background_id",
    "other_background_id",
    "foreground_pixels_32x32",
    "file_name",
    "class_name",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_under(path, directory):
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def round2_self_hashes(out_dir):
    hashes = set()
    for name in ROUND2_DATA_NAMES:
        path = out_dir / name
        if path.exists():
            hashes.add(sha256_file(path))
    return hashes


def discover_history_files(out_dir):
    cache_key = str(out_dir.resolve())
    if cache_key in _HISTORY_DISCOVERY_CACHE:
        return _HISTORY_DISCOVERY_CACHE[cache_key]
    out_prefix = cache_key + os.sep
    csv_paths, npz_paths = set(), set()
    for root in HISTORY_ROOTS:
        if not root.exists():
            continue
        for directory, dirnames, filenames in os.walk(root):
            directory = os.path.abspath(directory)
            if directory == cache_key or directory.startswith(out_prefix):
                dirnames[:] = []
                continue
            dirnames[:] = [
                name for name in dirnames
                if name not in HISTORY_PRUNED_DIRS
                and not os.path.join(directory, name).startswith(out_prefix)
            ]
            for name in filenames:
                lower = name.lower()
                if "holdout_round2" in lower or "round2_holdout" in lower:
                    continue
                path = Path(directory) / name
                if lower.endswith(".csv") and (
                    lower in HISTORY_CSV_NAMES
                    or "coco" in lower
                    or "open_image" in lower
                ):
                    csv_paths.add(path.resolve())
                elif lower.endswith(".npz") and (
                    lower.startswith("coco") or lower.startswith("open_images")
                ):
                    npz_paths.add(path.resolve())
    result = (
        sorted(csv_paths, key=str),
        sorted(npz_paths, key=str),
    )
    _HISTORY_DISCOVERY_CACHE[cache_key] = result
    return result


def discover_history_csvs(out_dir):
    return discover_history_files(out_dir)[0]


def discover_history_npzs(out_dir):
    return discover_history_files(out_dir)[1]


def classify_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.reader(file)
        try:
            fields = set(next(reader))
        except StopIteration:
            return None
    if "open_images_id" in fields:
        return "open_images"
    if "coco_id" in fields:
        return "coco"
    if fields.intersection(COCO_ID_FIELDS) and (
        fields.intersection(COCO_MARKER_FIELDS) or "coco" in path.name.lower()
    ):
        return "coco"
    return None


def add_coco_csv(path, history):
    ids, sources = set(), set()
    rows = 0
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            rows += 1
            for key in COCO_ID_FIELDS:
                value = (row.get(key) or "").strip()
                if value:
                    ids.add(int(value))
            source = (row.get("source_photo_id") or "").strip()
            if not source:
                source = flickr_id(row.get("flickr_url") or "") or ""
            if source:
                sources.add(source)
    history["coco_ids"].update(ids)
    history["coco_sources"].update(sources)
    return rows, len(ids), len(sources)


def add_open_images_csv(path, history):
    ids, sources = set(), set()
    rows = 0
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            rows += 1
            image_id = (row.get("open_images_id") or "").strip()
            source = (row.get("source_photo_id") or "").strip()
            if not source:
                source = (
                    flickr_id(row.get("OriginalLandingURL") or "")
                    or flickr_id(row.get("OriginalURL") or "")
                    or ""
                )
            if image_id:
                ids.add(image_id)
                if source:
                    history["oi_id_sources"][image_id].add(source)
            if source:
                sources.add(source)
    history["oi_ids"].update(ids)
    history["oi_sources"].update(sources)
    return rows, len(ids), len(sources)


def collect_csv_history(out_dir, first_round_dir):
    explicit = {
        (first_round_dir / "coco_holdout_manifest.csv").resolve(),
        (first_round_dir / "coco_train_holdout_manifest.csv").resolve(),
        (first_round_dir / "open_images_holdout_manifest.csv").resolve(),
    }
    paths = set(discover_history_csvs(out_dir)) | explicit
    self_hashes = round2_self_hashes(out_dir)
    history = {
        "csv": [],
        "coco_ids": set(),
        "coco_sources": set(),
        "oi_ids": set(),
        "oi_sources": set(),
        "oi_id_sources": defaultdict(set),
    }
    for path in sorted(paths, key=str):
        if not path.exists() or is_under(path, out_dir):
            continue
        kind = classify_csv(path)
        if kind is None:
            continue
        digest = sha256_file(path)
        if digest in self_hashes:
            continue
        if kind == "coco":
            rows, unique_ids, unique_sources = add_coco_csv(path, history)
        else:
            rows, unique_ids, unique_sources = add_open_images_csv(path, history)
        history["csv"].append({
            "path": str(path),
            "kind": kind,
            "explicit_round1": path in explicit,
            "sha256": digest,
            "rows": rows,
            "unique_ids": unique_ids,
            "direct_source_photo_ids": unique_sources,
        })
    return history


def add_npz_history(path, kind, history, explicit_round1=False):
    with np.load(path, allow_pickle=False) as archive:
        if "ids" not in archive:
            raise ValueError(f"{path} has no ids array")
        raw_ids = archive["ids"].tolist()
        raw_sources = archive["source_photo_ids"].tolist() if "source_photo_ids" in archive else []
        if kind == "coco":
            ids = {int(value) for value in raw_ids}
            sources = {str(value) for value in raw_sources if str(value)}
            history["coco_ids"].update(ids)
            history["coco_sources"].update(sources)
        else:
            ids = {str(value) for value in raw_ids}
            sources = {str(value) for value in raw_sources if str(value)}
            history["oi_ids"].update(ids)
            history["oi_sources"].update(sources)
            for image_id, source in zip(raw_ids, raw_sources, strict=False):
                if str(source):
                    history["oi_id_sources"][str(image_id)].add(str(source))
    history["npz"].append({
        "path": str(path),
        "kind": kind,
        "explicit_round1": explicit_round1,
        "sha256": sha256_file(path),
        "ids": len(ids),
        "direct_source_photo_ids": len(sources),
    })


def collect_npz_history(out_dir, first_round_dir):
    history = {
        "npz": [],
        "coco_ids": set(),
        "coco_sources": set(),
        "oi_ids": set(),
        "oi_sources": set(),
        "oi_id_sources": defaultdict(set),
    }
    explicit = {
        (first_round_dir / "coco_holdout.npz").resolve(): "coco",
        (first_round_dir / "coco_train_holdout.npz").resolve(): "coco",
        (first_round_dir / "open_images_holdout.npz").resolve(): "open_images",
    }
    paths = {path: ("coco" if path.name.lower().startswith("coco") else "open_images")
             for path in discover_history_npzs(out_dir)}
    paths.update(explicit)
    self_hashes = round2_self_hashes(out_dir)
    for path in sorted(paths, key=str):
        if not path.exists() or is_under(path, out_dir):
            continue
        if sha256_file(path) in self_hashes:
            continue
        add_npz_history(path, paths[path], history, path in explicit)
    return history


def load_coco_source_maps(train_document, val_document, used_ids):
    source_by_id = {}
    all_sources = set()
    for document in (train_document, val_document):
        for image in document["images"]:
            source = flickr_id(image.get("flickr_url", ""))
            if source:
                all_sources.add(source)
                if image["id"] in used_ids:
                    source_by_id[image["id"]] = source
    return source_by_id, all_sources


def load_oi_metadata_sources(path):
    sources = {}
    rows = 0
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            rows += 1
            image_id = row["ImageID"]
            sources[image_id] = (
                flickr_id(row.get("OriginalLandingURL") or "")
                or flickr_id(row.get("OriginalURL") or "")
            )
    return sources, rows


def resolve_open_images_history(history, metadata_sources):
    resolved = defaultdict(set)
    for image_id in history["oi_ids"]:
        resolved[image_id].update(history["oi_id_sources"].get(image_id, set()))
        source = metadata_sources.get(image_id)
        if source:
            resolved[image_id].add(source)
    history["oi_resolved_sources"] = resolved
    history["oi_sources"].update(
        source for values in resolved.values() for source in values
    )
    unresolved = sorted(image_id for image_id, values in resolved.items() if not values)
    if unresolved:
        raise ValueError(
            f"{len(unresolved)} historical Open Images IDs have no resolvable Flickr source; "
            f"first IDs: {unresolved[:10]}"
        )


def empty_images():
    return np.empty((0, 32, 32, 3), dtype=np.uint8)


def save_npz_atomic(path, **arrays):
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **arrays)
    os.replace(temporary, path)


def write_csv_atomic(path, header, rows):
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(temporary, path)


def safe_load_coco_case(item, cache):
    try:
        return load_coco_case(item, cache, COCO_TRAIN_SOURCE)
    except (OSError, ValueError, HTTPException):
        return None


def safe_evaluate_open_case(image_id, boxes, cache, split):
    try:
        return evaluate_open_case(image_id, boxes, cache, split)
    except (OSError, ValueError, HTTPException):
        return "download_error", None


def prepare_coco_round2(args, train_document, excluded_ids, excluded_sources,
                        audit_only=False):
    groups, filter_stats = coco_candidates(
        train_document, excluded_ids, excluded_sources
    )
    eligible_counts = {name: len(groups[name]) for name in COCO_CLASSES}
    print("COCO train round-2 candidate filtering:", dict(filter_stats), flush=True)
    print("COCO train round-2 eligible candidates:", eligible_counts, flush=True)
    if audit_only:
        return {
            "filter_stats": dict(filter_stats),
            "eligible_counts": eligible_counts,
        }

    cache = args.out / "coco_train_images"
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(COCO_SEED)
    selected = []
    seen_sources = set()
    download_failures = []
    duplicate_source_skipped = 0
    class_stats = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in COCO_CLASSES:
            order = rng.permutation(len(groups[name]))
            candidates = [groups[name][index] for index in order]
            count = 0
            class_duplicates = 0
            class_failures = 0
            for start in range(0, len(candidates), 32):
                group = candidates[start:start + 32]
                loaded = pool.map(safe_load_coco_case, group, [cache] * len(group))
                for offset, (item, record) in enumerate(zip(group, loaded, strict=True)):
                    if record is None:
                        image_id = item[0]["id"]
                        download_failures.append(image_id)
                        class_failures += 1
                        continue
                    pixels, source = record
                    if source in seen_sources:
                        duplicate_source_skipped += 1
                        class_duplicates += 1
                        continue
                    seen_sources.add(source)
                    selected.append({
                        "class_name": name,
                        "label": LABELS[name],
                        "item": item,
                        "pixels": pixels,
                        "candidate_rank": start + offset,
                    })
                    count += 1
                    if count == args.coco_per_class:
                        break
                if count == args.coco_per_class:
                    break
            class_stats[name] = {
                "selected": count,
                "target": args.coco_per_class,
                "shortfall": max(0, args.coco_per_class - count),
                "duplicate_source_skipped": class_duplicates,
                "download_failures": class_failures,
            }
            print(
                f"COCO train round-2 {name}: {count}/{args.coco_per_class}; "
                f"duplicate-source skips={class_duplicates}; download failures={class_failures}",
                flush=True,
            )

    photos = np.stack([row["pixels"] for row in selected]) if selected else empty_images()
    labels = np.asarray([row["label"] for row in selected], dtype=np.int64)
    ids = np.asarray([row["item"][0]["id"] for row in selected], dtype=np.int64)
    sources = np.asarray([row["item"][3] for row in selected], dtype=str)
    manifest = []
    for row in selected:
        image, annotation, crop, source = row["item"]
        crop_area = (crop[2] - crop[0]) ** 2
        manifest.append((
            image["id"], row["label"], row["class_name"], source,
            image.get("flickr_url", ""), image["file_name"], *crop,
            annotation["area"], crop_area,
            intersects(annotation["bbox"], crop) / (annotation["bbox"][2] * annotation["bbox"][3]),
            annotation["area"] / crop_area,
        ))
    return {
        "images": photos,
        "labels": labels,
        "ids": ids,
        "source_photo_ids": sources,
        "manifest": manifest,
        "filter_stats": dict(filter_stats),
        "eligible_counts": eligible_counts,
        "class_stats": class_stats,
        "download_failures": download_failures,
        "duplicate_source_skipped": duplicate_source_skipped,
    }


def prepare_open_images_round2(args, boxes, metadata_sources, excluded_ids,
                               excluded_sources, coco_sources, coco_round2_sources,
                               audit_only=False):
    forbidden_sources = set(excluded_sources) | set(coco_sources) | set(coco_round2_sources)
    eligible = defaultdict(list)
    stats = defaultdict(int)
    for image_id, source in metadata_sources.items():
        if image_id not in boxes:
            continue
        stats["with_target_boxes"] += 1
        if image_id in excluded_ids:
            stats["excluded_open_images_id"] += 1
            continue
        if not source:
            stats["missing_source_photo_id"] += 1
            continue
        if source in forbidden_sources:
            stats["excluded_source_photo_id"] += 1
            continue
        dominant, _ = max(
            boxes[image_id],
            key=lambda item: (item[1][2] - item[1][0]) * (item[1][3] - item[1][1]),
        )
        eligible[dominant].append((image_id, source))
    print("Open Images round-2 metadata filtering:", dict(stats), flush=True)
    print("Open Images round-2 eligible candidates:",
          {name: len(eligible[name]) for name in FOCUS}, flush=True)
    if audit_only:
        return {
            "filter_stats": dict(stats),
            "eligible_counts": {name: len(eligible[name]) for name in FOCUS},
        }

    cache = args.out / f"open_{args.split}_images"
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(OI_SEED)
    results = []
    photos = []
    seen_sources = set()
    failures = defaultdict(list)
    duplicate_source_skipped = 0
    class_stats = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for category in FOCUS:
            candidates = [eligible[category][index]
                          for index in rng.permutation(len(eligible[category]))]
            count = 0
            class_duplicates = 0
            class_failures = defaultdict(int)
            label_mismatch = 0
            for start in range(0, len(candidates), 32):
                group = candidates[start:start + 32]
                records = pool.map(
                    lambda image_id: safe_evaluate_open_case(
                        image_id, boxes, cache, args.split
                    ),
                    [row[0] for row in group],
                )
                for (image_id, source), (status, record) in zip(group, records, strict=True):
                    if status != "ok":
                        failures[status].append(image_id)
                        class_failures[status] += 1
                        continue
                    shape, fraction, label, pixels = record
                    if label != category:
                        label_mismatch += 1
                        continue
                    if source in seen_sources:
                        duplicate_source_skipped += 1
                        class_duplicates += 1
                        continue
                    seen_sources.add(source)
                    photos.append(pixels)
                    results.append((
                        image_id, source, FOCUS[label], label, *shape,
                        round(fraction, 6),
                    ))
                    count += 1
                    if count == args.oi_per_class:
                        break
                if count == args.oi_per_class:
                    break
            class_stats[category] = {
                "selected": count,
                "target": args.oi_per_class,
                "shortfall": max(0, args.oi_per_class - count),
                "duplicate_source_skipped": class_duplicates,
                "failure_statuses": dict(class_failures),
                "dominant_label_mismatch": label_mismatch,
            }
            print(
                f"Open Images round-2 {category}: {count}/{args.oi_per_class}; "
                f"duplicate-source skips={class_duplicates}; "
                f"failure statuses={dict(class_failures)}; dominant-label mismatches={label_mismatch}",
                flush=True,
            )

    images = np.stack(photos) if photos else empty_images()
    labels = np.asarray([row[2] for row in results], dtype=np.int64)
    ids = np.asarray([row[0] for row in results], dtype=str)
    sources = np.asarray([row[1] for row in results], dtype=str)
    for status, image_ids in failures.items():
        print(f"Open Images round-2 {status}: {len(image_ids)}; first IDs: {image_ids[:10]}",
              flush=True)
    return {
        "images": images,
        "labels": labels,
        "ids": ids,
        "source_photo_ids": sources,
        "manifest": results,
        "filter_stats": dict(stats),
        "eligible_counts": {name: len(eligible[name]) for name in FOCUS},
        "class_stats": class_stats,
        "failures": {key: value for key, value in failures.items()},
        "duplicate_source_skipped": duplicate_source_skipped,
    }


def class_counts(labels, names, label_map):
    return {name: int(np.sum(labels == label_map[name])) for name in names}


def pixel_duplicate_count(*arrays):
    hashes = []
    for images in arrays:
        hashes.extend(hashlib.sha256(image.tobytes()).hexdigest() for image in images)
    return len(hashes) - len(set(hashes))


def assert_disjointness(coco, open_images, history, round1, coco_source_by_id,
                        all_coco_sources, prior_sources):
    coco_ids = set(map(str, coco["ids"].tolist()))
    coco_sources = set(coco["source_photo_ids"].tolist())
    oi_ids = set(open_images["ids"].tolist())
    oi_sources = set(open_images["source_photo_ids"].tolist())

    assert len(coco_ids) == len(coco["ids"]) and len(oi_ids) == len(open_images["ids"])
    assert len(coco_sources) == len(coco["source_photo_ids"])
    assert len(oi_sources) == len(open_images["source_photo_ids"])
    assert all(coco_sources) and all(oi_sources)
    assert not coco_ids & oi_ids
    assert not coco_sources & oi_sources
    assert not coco_ids & set(map(str, history["coco_ids"]))
    assert not oi_ids & history["oi_ids"]
    assert not coco_sources & prior_sources
    assert not oi_sources & prior_sources
    assert not oi_sources & all_coco_sources
    assert not coco_sources & set(round1["coco_sources"])
    assert not oi_sources & set(round1["oi_sources"])
    assert not coco_ids & set(round1["coco_ids"])
    assert not oi_ids & set(round1["oi_ids"])

    overlap = {
        "round2_coco_vs_open_images_ids": len(coco_ids & oi_ids),
        "round2_coco_vs_open_images_source_photo_ids": len(coco_sources & oi_sources),
        "round2_coco_vs_history_coco_ids": len(coco_ids & set(map(str, history["coco_ids"]))),
        "round2_coco_vs_history_source_photo_ids": len(coco_sources & prior_sources),
        "round2_open_images_vs_history_open_images_ids": len(oi_ids & history["oi_ids"]),
        "round2_open_images_vs_history_source_photo_ids": len(oi_sources & prior_sources),
        "round2_open_images_vs_all_coco_train_val_source_photo_ids": len(oi_sources & all_coco_sources),
        "round2_coco_vs_round1_coco_ids": len(coco_ids & set(round1["coco_ids"])),
        "round2_coco_vs_round1_coco_source_photo_ids": len(coco_sources & set(round1["coco_sources"])),
        "round2_open_images_vs_round1_open_images_ids": len(oi_ids & set(round1["oi_ids"])),
        "round2_open_images_vs_round1_open_images_source_photo_ids": len(oi_sources & set(round1["oi_sources"])),
    }
    assert not any(overlap.values()), overlap
    return overlap


def verify_saved_outputs(out_dir, coco, open_images):
    expected = {
        "coco_train_holdout_round2.npz": coco,
        "open_images_holdout_round2.npz": open_images,
    }
    for filename, record in expected.items():
        with np.load(out_dir / filename, allow_pickle=False) as archive:
            assert set(archive.files) == {"images", "labels", "ids", "source_photo_ids"}
            for key in ("images", "labels", "ids", "source_photo_ids"):
                assert np.array_equal(archive[key], record[key]), (filename, key)
            assert archive["images"].shape == (len(record["ids"]), 32, 32, 3)
            assert archive["images"].dtype == np.uint8

    for stem, record, id_field in (
        ("coco_train_holdout_round2", coco, "image_id"),
        ("open_images_holdout_round2", open_images, "open_images_id"),
    ):
        with (out_dir / f"{stem}_manifest.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == len(record["ids"])
        assert [row[id_field] for row in rows] == list(map(str, record["ids"].tolist()))
        assert [row["source_photo_id"] for row in rows] == record["source_photo_ids"].tolist()
        assert [int(row["label"]) for row in rows] == record["labels"].tolist()


def write_exclusion_csvs(out_dir, history, coco_source_by_id, round1):
    coco_rows = []
    for image_id in sorted(history["coco_ids"]):
        source = coco_source_by_id.get(image_id, "")
        if not source:
            raise ValueError(f"Historical COCO image_id {image_id} has no Flickr source")
        coco_rows.append((image_id, source))
    write_csv_atomic(
        out_dir / "excluded_coco_image_ids.csv",
        ("image_id", "source_photo_id"),
        coco_rows,
    )

    oi_rows = []
    for image_id in sorted(history["oi_ids"]):
        sources = sorted(history["oi_resolved_sources"][image_id])
        oi_rows.append((image_id, ";".join(sources)))
    write_csv_atomic(
        out_dir / "excluded_open_images_ids.csv",
        ("open_images_id", "source_photo_ids"),
        oi_rows,
    )

    prior_coco = set(history["coco_sources"])
    prior_oi = set(history["oi_sources"])
    source_rows = []
    for source in sorted(prior_coco | prior_oi, key=int):
        source_rows.append((
            source,
            int(source in prior_coco),
            int(source in prior_oi),
            int(source in round1["coco_sources"]),
            int(source in round1["oi_sources"]),
        ))
    write_csv_atomic(
        out_dir / "excluded_prior_source_photo_ids.csv",
        ("source_photo_id", "prior_coco", "prior_open_images",
         "round1_coco", "round1_open_images"),
        source_rows,
    )


def write_audit_json(path, payload):
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--first-round-dir", type=Path, default=DEFAULT_FIRST_ROUND)
    parser.add_argument("--coco-train-annotations", type=Path, default=DEFAULT_COCO_TRAIN)
    parser.add_argument("--coco-val-annotations", type=Path, default=DEFAULT_COCO_VAL)
    parser.add_argument("--oi-classes", type=Path, default=DEFAULT_OI_CLASSES)
    parser.add_argument("--oi-boxes", type=Path, default=DEFAULT_OI_BOXES)
    parser.add_argument("--oi-metadata", type=Path, default=DEFAULT_OI_METADATA)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--coco-per-class", type=int, default=256)
    parser.add_argument("--oi-per-class", type=int, default=128)
    parser.add_argument("--audit-only", action="store_true",
                        help="run all discovery/filter audits without downloading or writing outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("Discovering historical COCO/Open Images manifests and NPZs...", flush=True)
    csv_history = collect_csv_history(args.out, args.first_round_dir)
    npz_history = collect_npz_history(args.out, args.first_round_dir)
    history = {
        "csv": csv_history["csv"],
        "npz": npz_history["npz"],
        "coco_ids": csv_history["coco_ids"] | npz_history["coco_ids"],
        "coco_sources": csv_history["coco_sources"] | npz_history["coco_sources"],
        "oi_ids": csv_history["oi_ids"] | npz_history["oi_ids"],
        "oi_sources": csv_history["oi_sources"] | npz_history["oi_sources"],
        "oi_id_sources": csv_history["oi_id_sources"],
    }
    for image_id, sources in npz_history["oi_id_sources"].items():
        history["oi_id_sources"][image_id].update(sources)
    print(
        f"History audit: CSV manifests={len(history['csv'])}; NPZs={len(history['npz'])}; "
        f"COCO IDs={len(history['coco_ids'])}; COCO direct sources={len(history['coco_sources'])}; "
        f"Open Images IDs={len(history['oi_ids'])}; Open Images direct sources={len(history['oi_sources'])}",
        flush=True,
    )

    round1 = {"coco_ids": set(), "coco_sources": set(), "oi_ids": set(), "oi_sources": set()}
    for filename, kind in (
        ("coco_holdout.npz", "coco"),
        ("coco_train_holdout.npz", "coco"),
        ("open_images_holdout.npz", "open_images"),
    ):
        with np.load(args.first_round_dir / filename, allow_pickle=False) as archive:
            if kind == "coco":
                round1["coco_ids"].update(map(int, archive["ids"].tolist()))
                round1["coco_sources"].update(map(str, archive["source_photo_ids"].tolist()))
            else:
                round1["oi_ids"].update(map(str, archive["ids"].tolist()))
                round1["oi_sources"].update(map(str, archive["source_photo_ids"].tolist()))
    history["coco_ids"].update(round1["coco_ids"])
    history["coco_sources"].update(round1["coco_sources"])
    history["oi_ids"].update(round1["oi_ids"])
    history["oi_sources"].update(round1["oi_sources"])
    print(
        f"Round-1 explicit audit: COCO IDs={len(round1['coco_ids'])}; "
        f"COCO sources={len(round1['coco_sources'])}; Open Images IDs={len(round1['oi_ids'])}; "
        f"Open Images sources={len(round1['oi_sources'])}",
        flush=True,
    )

    print("Loading Open Images boxes and metadata...", flush=True)
    boxes = target_boxes(args.oi_classes, args.oi_boxes)
    metadata_sources, metadata_rows = load_oi_metadata_sources(args.oi_metadata)
    resolve_open_images_history(history, metadata_sources)
    print(
        f"Open Images metadata rows={metadata_rows}; target-box images={len(boxes)}; "
        f"resolved historical Open Images sources={len(history['oi_sources'])}; unresolved IDs=0",
        flush=True,
    )

    print("Loading COCO train2017/val2017 annotations and resolving historical sources...", flush=True)
    train_document = json.loads(args.coco_train_annotations.read_bytes())
    val_document = json.loads(args.coco_val_annotations.read_bytes())
    coco_source_by_id, all_coco_sources = load_coco_source_maps(
        train_document, val_document, history["coco_ids"]
    )
    unresolved_coco = sorted(history["coco_ids"] - set(coco_source_by_id))
    if unresolved_coco:
        raise ValueError(
            f"{len(unresolved_coco)} historical COCO IDs have no Flickr source; "
            f"first IDs: {unresolved_coco[:10]}"
        )
    history["coco_sources"].update(coco_source_by_id.values())
    prior_sources = set(history["coco_sources"]) | set(history["oi_sources"])
    print(
        f"COCO source audit: historical IDs resolved={len(coco_source_by_id)}; "
        f"prior source photos={len(prior_sources)}; "
        f"all COCO train/val Flickr sources={len(all_coco_sources)}",
        flush=True,
    )

    coco = prepare_coco_round2(
        args, train_document, set(history["coco_ids"]), prior_sources,
        audit_only=args.audit_only,
    )
    del train_document, val_document
    gc.collect()

    if args.audit_only:
        prepare_open_images_round2(
            args,
            boxes,
            metadata_sources,
            set(history["oi_ids"]),
            prior_sources,
            all_coco_sources,
            set(),
            audit_only=True,
        )
        print("Audit-only mode: skipped downloads, NPZ/CSV writes, and final save verification.", flush=True)
        return

    open_images = prepare_open_images_round2(
        args,
        boxes,
        metadata_sources,
        set(history["oi_ids"]),
        prior_sources,
        all_coco_sources,
        set(coco["source_photo_ids"].tolist()),
    )
    overlap = assert_disjointness(
        coco, open_images, history, round1, coco_source_by_id,
        all_coco_sources, prior_sources,
    )

    coco_counts = class_counts(coco["labels"], COCO_CLASSES, LABELS)
    oi_counts = class_counts(open_images["labels"], tuple(FOCUS), FOCUS)
    coco_shortfalls = {name: max(0, args.coco_per_class - coco_counts[name]) for name in COCO_CLASSES}
    oi_shortfalls = {name: max(0, args.oi_per_class - oi_counts[name]) for name in FOCUS}
    print("COCO train round-2 final counts:", coco_counts, "total=", len(coco["ids"]), flush=True)
    print("Open Images round-2 final counts:", oi_counts, "total=", len(open_images["ids"]), flush=True)
    print("Final disjointness assertions:", overlap, flush=True)
    print(
        f"Exclusion audit: COCO historical IDs={len(history['coco_ids'])}; "
        f"COCO historical/resolved sources={len(history['coco_sources'])}; "
        f"Open Images historical IDs={len(history['oi_ids'])}; "
        f"Open Images historical/resolved sources={len(history['oi_sources'])}; "
        f"combined prior sources={len(prior_sources)}; "
        f"all COCO train/val sources excluded from Open Images={len(all_coco_sources)}",
        flush=True,
    )
    print("COCO train round-2 shortfalls:", coco_shortfalls, flush=True)
    print("Open Images round-2 shortfalls:", oi_shortfalls, flush=True)
    print(
        f"Deduplication: COCO duplicate-source skips={coco['duplicate_source_skipped']}; "
        f"Open Images duplicate-source skips={open_images['duplicate_source_skipped']}; "
        f"selected duplicate IDs=0; selected duplicate source photos=0; "
        f"pixel-identical duplicates within/across new holdouts={pixel_duplicate_count(coco['images'], open_images['images'])}",
        flush=True,
    )
    if coco["download_failures"]:
        print(
            f"COCO train round-2 download failures after retries: {len(coco['download_failures'])}; "
            f"first IDs: {coco['download_failures'][:10]}",
            flush=True,
        )

    save_npz_atomic(
        args.out / "coco_train_holdout_round2.npz",
        images=coco["images"], labels=coco["labels"], ids=coco["ids"],
        source_photo_ids=coco["source_photo_ids"],
    )
    write_csv_atomic(
        args.out / "coco_train_holdout_round2_manifest.csv",
        ("image_id", "label", "class_name", "source_photo_id", "flickr_url", "file_name",
         "left", "top", "right", "bottom", "object_area", "crop_area",
         "crop_visibility", "object_area_fraction"),
        coco["manifest"],
    )
    save_npz_atomic(
        args.out / "open_images_holdout_round2.npz",
        images=open_images["images"], labels=open_images["labels"], ids=open_images["ids"],
        source_photo_ids=open_images["source_photo_ids"],
    )
    write_csv_atomic(
        args.out / "open_images_holdout_round2_manifest.csv",
        ("open_images_id", "source_photo_id", "label", "class_name", "width", "height",
         "crop_coverage"),
        open_images["manifest"],
    )
    verify_saved_outputs(args.out, coco, open_images)
    print("Saved NPZ/CSV reload verification: PASS", flush=True)

    write_exclusion_csvs(args.out, history, coco_source_by_id, round1)
    output_files = (
        "coco_train_holdout_round2.npz",
        "coco_train_holdout_round2_manifest.csv",
        "open_images_holdout_round2.npz",
        "open_images_holdout_round2_manifest.csv",
        "excluded_coco_image_ids.csv",
        "excluded_open_images_ids.csv",
        "excluded_prior_source_photo_ids.csv",
    )
    audit = {
        "seeds": {"coco_train2017": COCO_SEED, "open_images_test": OI_SEED},
        "targets": {"coco_per_class": args.coco_per_class, "open_images_per_class": args.oi_per_class},
        "history_roots": [str(path.resolve()) for path in HISTORY_ROOTS],
        "history_csv_manifests": history["csv"],
        "history_npzs": history["npz"],
        "round1": {key: len(value) for key, value in round1.items()},
        "exclusions": {
            "coco": {
                "historical_image_ids": len(history["coco_ids"]),
                "historical_resolved_source_photo_ids": len(history["coco_sources"]),
                "all_prior_source_photo_ids": len(prior_sources),
                "unresolved_historical_image_ids": 0,
            },
            "open_images": {
                "historical_image_ids": len(history["oi_ids"]),
                "historical_resolved_source_photo_ids": len(history["oi_sources"]),
                "all_prior_source_photo_ids": len(prior_sources),
                "all_coco_train_val_flickr_source_photo_ids": len(all_coco_sources),
                "round2_coco_source_photo_ids": len(set(coco["source_photo_ids"].tolist())),
                "unresolved_historical_image_ids": 0,
            },
        },
        "coco": {
            "counts": coco_counts,
            "total": len(coco["ids"]),
            "shortfalls": coco_shortfalls,
            "candidate_filter_stats": coco["filter_stats"],
            "eligible_candidates": coco["eligible_counts"],
            "class_stats": coco["class_stats"],
            "download_failures": coco["download_failures"],
            "duplicate_source_skipped": coco["duplicate_source_skipped"],
        },
        "open_images": {
            "counts": oi_counts,
            "total": len(open_images["ids"]),
            "shortfalls": oi_shortfalls,
            "candidate_filter_stats": open_images["filter_stats"],
            "eligible_candidates": open_images["eligible_counts"],
            "class_stats": open_images["class_stats"],
            "failures": open_images["failures"],
            "duplicate_source_skipped": open_images["duplicate_source_skipped"],
        },
        "deduplication": {
            "selected_duplicate_ids": 0,
            "selected_duplicate_source_photo_ids": 0,
            "pixel_identical_duplicates_within_or_across_new_holdouts": pixel_duplicate_count(
                coco["images"], open_images["images"]
            ),
        },
        "disjointness": overlap,
        "saved_npz_csv_reload_verification": "PASS",
        "inputs": {
            str(path.resolve()): sha256_file(path)
            for path in (
                args.coco_train_annotations,
                args.coco_val_annotations,
                args.oi_classes,
                args.oi_boxes,
                args.oi_metadata,
            )
        },
        "outputs": {
            filename: {"sha256": sha256_file(args.out / filename), "bytes": (args.out / filename).stat().st_size}
            for filename in output_files
        },
    }
    write_audit_json(args.out / "exclusion_audit.json", audit)
    print(f"Wrote exclusion audit: {args.out / 'exclusion_audit.json'}", flush=True)
    print(f"Round-2 holdout preparation complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()
