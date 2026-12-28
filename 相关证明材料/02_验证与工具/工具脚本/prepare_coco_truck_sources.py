"""Prepare disjoint COCO train2017 car/truck train, dev, and holdout splits."""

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
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/工具脚本"))

import prepare_cifar_constrained_holdout_round2 as round2  # noqa: E402


DEFAULT_OUT = Path("E:/codexproject/epv32_coco_truck_sources_20261205")
DEFAULT_ANNOTATIONS = Path("E:/codexproject/epv32_source_robustness_20261205/instances_train2017.json")
DEFAULT_PRIOR_EXCLUSIONS = Path(
    "E:/codexproject/epv32_constrained_holdout_round2_20261205/excluded_coco_image_ids.csv"
)
DEFAULT_ROUND1_DIR = Path("E:/codexproject/epv32_constrained_holdout_20261205")
DEFAULT_ROUND2_DIR = Path("E:/codexproject/epv32_constrained_holdout_round2_20261205")
SEED = 20261208
CLASSES = ("car", "truck")
SPLIT_TARGETS = {"train": 512, "dev": 256, "holdout": 256}
MANIFEST_HEADER = (
    "image_id", "label", "class_name", "source_photo_id", "flickr_url", "file_name",
    "left", "top", "right", "bottom", "object_area", "crop_area",
    "crop_visibility", "object_area_fraction",
)


def load_npz_ids_sources(path):
    with np.load(path, allow_pickle=False) as archive:
        ids = list(map(int, archive["ids"].tolist()))
        sources = list(map(str, archive["source_photo_ids"].tolist()))
    assert len(ids) == len(sources)
    return ids, sources


def load_exclusions(args):
    prior_ids, prior_sources = set(), set()
    id_sources = defaultdict(set)
    source_flags = defaultdict(set)
    with args.prior_exclusions.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            image_id = int(row["image_id"])
            source = row["source_photo_id"].strip()
            if not source:
                raise ValueError(f"Missing source_photo_id for prior COCO image_id {image_id}")
            prior_ids.add(image_id)
            prior_sources.add(source)
            id_sources[image_id].add(source)
            source_flags[source].add("prior_4084")

    round1_ids, round1_sources = set(), set()
    for name in ("coco_holdout.npz", "coco_train_holdout.npz"):
        ids, sources = load_npz_ids_sources(args.round1_dir / name)
        round1_ids.update(ids)
        round1_sources.update(sources)
        for image_id, source in zip(ids, sources, strict=True):
            id_sources[image_id].add(source)
            source_flags[source].add("round1")

    round2_id_list, round2_source_list = load_npz_ids_sources(
        args.round2_dir / "coco_train_holdout_round2.npz"
    )
    round2_ids, round2_sources = set(round2_id_list), set(round2_source_list)
    for image_id, source in zip(round2_id_list, round2_source_list, strict=True):
        id_sources[image_id].add(source)
        source_flags[source].add("round2")

    assert len(prior_ids) == 4084, len(prior_ids)
    assert len(prior_sources) == 4084, len(prior_sources)
    assert len(round1_ids) == 1341, len(round1_ids)
    assert len(round1_sources) == 1341, len(round1_sources)
    assert len(round2_ids) == 1024, len(round2_ids)
    assert len(round2_sources) == 1024, len(round2_sources)

    all_ids = prior_ids | round1_ids | round2_ids
    all_sources = prior_sources | round1_sources | round2_sources
    audit = {
        "prior_4084": {"ids": len(prior_ids), "source_photo_ids": len(prior_sources)},
        "round1": {"ids": len(round1_ids), "source_photo_ids": len(round1_sources)},
        "round2": {"ids": len(round2_ids), "source_photo_ids": len(round2_sources)},
        "overlaps": {
            "prior_4084_vs_round1_ids": len(prior_ids & round1_ids),
            "prior_4084_vs_round1_source_photo_ids": len(prior_sources & round1_sources),
            "prior_4084_vs_round2_ids": len(prior_ids & round2_ids),
            "prior_4084_vs_round2_source_photo_ids": len(prior_sources & round2_sources),
            "round1_vs_round2_ids": len(round1_ids & round2_ids),
            "round1_vs_round2_source_photo_ids": len(round1_sources & round2_sources),
        },
        "cumulative_unique": {"ids": len(all_ids), "source_photo_ids": len(all_sources)},
    }
    return all_ids, all_sources, id_sources, source_flags, audit


def build_record(rows):
    photos = np.stack([row["pixels"] for row in rows]) if rows else np.empty(
        (0, 32, 32, 3), dtype=np.uint8
    )
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    ids = np.asarray([row["item"][0]["id"] for row in rows], dtype=np.int64)
    sources = np.asarray([row["item"][3] for row in rows], dtype=str)
    manifest = []
    for row in rows:
        image, annotation, crop, source = row["item"]
        crop_area = (crop[2] - crop[0]) ** 2
        manifest.append((
            image["id"], row["label"], row["class_name"], source,
            image.get("flickr_url", ""), image["file_name"], *crop,
            annotation["area"], crop_area,
            round2.intersects(annotation["bbox"], crop)
            / (annotation["bbox"][2] * annotation["bbox"][3]),
            annotation["area"] / crop_area,
        ))
    return {
        "images": photos,
        "labels": labels,
        "ids": ids,
        "source_photo_ids": sources,
        "manifest": manifest,
    }


def select_splits(args, groups, cache):
    rng = np.random.default_rng(SEED)
    seen_sources = set()
    selected = {split: [] for split in SPLIT_TARGETS}
    download_failures = []
    duplicate_source_skipped = 0
    class_stats = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split, target in SPLIT_TARGETS.items():
            for class_name in CLASSES:
                order = rng.permutation(len(groups[class_name]))
                candidates = [groups[class_name][index] for index in order]
                count = 0
                class_duplicates = 0
                class_failures = 0
                for start in range(0, len(candidates), 32):
                    group = []
                    for offset, item in enumerate(candidates[start:start + 32]):
                        if item[3] in seen_sources:
                            duplicate_source_skipped += 1
                            class_duplicates += 1
                            continue
                        group.append((start + offset, item))
                    if not group:
                        continue
                    loaded = pool.map(
                        round2.safe_load_coco_case,
                        [item for _, item in group],
                        [cache] * len(group),
                    )
                    for (candidate_rank, item), record in zip(group, loaded, strict=True):
                        if record is None:
                            download_failures.append(item[0]["id"])
                            class_failures += 1
                            continue
                        pixels, source = record
                        if source in seen_sources:
                            duplicate_source_skipped += 1
                            class_duplicates += 1
                            continue
                        seen_sources.add(source)
                        selected[split].append({
                            "class_name": class_name,
                            "label": round2.LABELS[class_name],
                            "item": item,
                            "pixels": pixels,
                            "candidate_rank": candidate_rank,
                        })
                        count += 1
                        if count == target:
                            break
                    if count == target:
                        break
                class_stats[f"{split}/{class_name}"] = {
                    "selected": count,
                    "target": target,
                    "shortfall": max(0, target - count),
                    "duplicate_source_skipped": class_duplicates,
                    "download_failures": class_failures,
                }
                print(
                    f"{split} {class_name}: {count}/{target}; "
                    f"duplicate-source skips={class_duplicates}; download failures={class_failures}",
                    flush=True,
                )
    records = {split: build_record(rows) for split, rows in selected.items()}
    return records, class_stats, download_failures, duplicate_source_skipped


def validate_records(records, excluded_ids, excluded_sources):
    overlap = {}
    global_ids, global_sources = set(), set()
    for split, record in records.items():
        ids = set(record["ids"].tolist())
        sources = set(record["source_photo_ids"].tolist())
        assert record["images"].shape == (len(record["ids"]), 32, 32, 3)
        assert record["images"].dtype == np.uint8
        assert len(ids) == len(record["ids"])
        assert len(sources) == len(record["source_photo_ids"])
        assert all(sources)
        assert not ids & excluded_ids
        assert not sources & excluded_sources
        assert not ids & global_ids
        assert not sources & global_sources
        global_ids.update(ids)
        global_sources.update(sources)
        overlap[f"{split}_vs_excluded_ids"] = len(ids & excluded_ids)
        overlap[f"{split}_vs_excluded_source_photo_ids"] = len(sources & excluded_sources)

    splits = tuple(records)
    for index, left in enumerate(splits):
        for right in splits[index + 1:]:
            left_ids = set(records[left]["ids"].tolist())
            right_ids = set(records[right]["ids"].tolist())
            left_sources = set(records[left]["source_photo_ids"].tolist())
            right_sources = set(records[right]["source_photo_ids"].tolist())
            assert not left_ids & right_ids
            assert not left_sources & right_sources
            overlap[f"{left}_vs_{right}_ids"] = len(left_ids & right_ids)
            overlap[f"{left}_vs_{right}_source_photo_ids"] = len(left_sources & right_sources)
    assert not any(overlap.values()), overlap
    return overlap


def verify_saved_outputs(out_dir, records):
    for split, record in records.items():
        with np.load(out_dir / f"coco_truck_{split}.npz", allow_pickle=False) as archive:
            assert set(archive.files) == {"images", "labels", "ids", "source_photo_ids"}
            for key in ("images", "labels", "ids", "source_photo_ids"):
                assert np.array_equal(archive[key], record[key]), (split, key)
        with (out_dir / f"coco_truck_{split}_manifest.csv").open(
            newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == len(record["ids"])
        assert [row["image_id"] for row in rows] == list(map(str, record["ids"].tolist()))
        assert [row["source_photo_id"] for row in rows] == record["source_photo_ids"].tolist()
        assert [int(row["label"]) for row in rows] == record["labels"].tolist()


def write_exclusion_csvs(out_dir, id_sources, source_flags):
    id_rows = []
    for image_id in sorted(id_sources):
        sources = sorted(id_sources[image_id])
        flags = sorted(set().union(*(source_flags[source] for source in sources)))
        id_rows.append((image_id, ";".join(sources), ";".join(flags)))
    round2.write_csv_atomic(
        out_dir / "excluded_coco_image_ids.csv",
        ("image_id", "source_photo_ids", "exclusion_reasons"),
        id_rows,
    )
    source_rows = []
    for source in sorted(source_flags, key=int):
        source_rows.append((source, ";".join(sorted(source_flags[source]))))
    round2.write_csv_atomic(
        out_dir / "excluded_coco_source_photo_ids.csv",
        ("source_photo_id", "exclusion_reasons"),
        source_rows,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--prior-exclusions", type=Path, default=DEFAULT_PRIOR_EXCLUSIONS)
    parser.add_argument("--round1-dir", type=Path, default=DEFAULT_ROUND1_DIR)
    parser.add_argument("--round2-dir", type=Path, default=DEFAULT_ROUND2_DIR)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    excluded_ids, excluded_sources, id_sources, source_flags, exclusion_audit = load_exclusions(args)
    print("Cumulative COCO exclusion audit:", exclusion_audit, flush=True)

    print("Loading COCO train2017 annotations...", flush=True)
    document = json.loads(args.annotations.read_bytes())
    groups, filter_stats = round2.coco_candidates(document, excluded_ids, excluded_sources)
    eligible_counts = {name: len(groups[name]) for name in CLASSES}
    print("COCO car/truck candidate filtering:", dict(filter_stats), flush=True)
    print("COCO car/truck eligible candidates:", eligible_counts, flush=True)
    del document
    gc.collect()

    if args.audit_only:
        print("Audit-only mode: skipped downloads and output writes.", flush=True)
        return

    cache = args.out / "coco_train_images"
    cache.mkdir(parents=True, exist_ok=True)
    records, class_stats, download_failures, duplicate_source_skipped = select_splits(
        args, groups, cache
    )
    del groups
    gc.collect()

    overlap = validate_records(records, excluded_ids, excluded_sources)
    counts = {
        split: round2.class_counts(record["labels"], CLASSES, round2.LABELS)
        for split, record in records.items()
    }
    shortfalls = {
        f"{split}/{class_name}": max(0, target - counts[split][class_name])
        for split, target in SPLIT_TARGETS.items()
        for class_name in CLASSES
    }
    for split, record in records.items():
        print(f"{split} final counts: {counts[split]}; total={len(record['ids'])}", flush=True)
    print("Shortfalls:", shortfalls, flush=True)
    print("Final ID/source disjointness assertions:", overlap, flush=True)
    print(
        f"Deduplication: duplicate-source skips={duplicate_source_skipped}; "
        f"selected duplicate IDs=0; selected duplicate source photos=0; "
        f"pixel-identical duplicates across all splits={round2.pixel_duplicate_count(*(r['images'] for r in records.values()))}",
        flush=True,
    )
    if download_failures:
        print(
            f"Download failures after retries: {len(download_failures)}; "
            f"first IDs: {download_failures[:10]}",
            flush=True,
        )

    combined_manifest = []
    for split, record in records.items():
        round2.save_npz_atomic(
            args.out / f"coco_truck_{split}.npz",
            images=record["images"], labels=record["labels"], ids=record["ids"],
            source_photo_ids=record["source_photo_ids"],
        )
        round2.write_csv_atomic(
            args.out / f"coco_truck_{split}_manifest.csv",
            MANIFEST_HEADER,
            record["manifest"],
        )
        combined_manifest.extend((split, *row) for row in record["manifest"])
    round2.write_csv_atomic(
        args.out / "coco_truck_sources_manifest.csv",
        ("split", *MANIFEST_HEADER),
        combined_manifest,
    )
    verify_saved_outputs(args.out, records)
    print("Saved NPZ/CSV reload verification: PASS", flush=True)

    write_exclusion_csvs(args.out, id_sources, source_flags)
    input_paths = (
        args.annotations,
        args.prior_exclusions,
        args.round1_dir / "coco_holdout.npz",
        args.round1_dir / "coco_train_holdout.npz",
        args.round2_dir / "coco_train_holdout_round2.npz",
        Path(__file__).resolve(),
    )
    output_names = [
        "coco_truck_train.npz", "coco_truck_dev.npz", "coco_truck_holdout.npz",
        "coco_truck_train_manifest.csv", "coco_truck_dev_manifest.csv",
        "coco_truck_holdout_manifest.csv", "coco_truck_sources_manifest.csv",
        "excluded_coco_image_ids.csv", "excluded_coco_source_photo_ids.csv",
    ]
    audit = {
        "seed": SEED,
        "targets": {split: {name: target for name in CLASSES}
                    for split, target in SPLIT_TARGETS.items()},
        "exclusions": exclusion_audit,
        "candidate_filter_stats": dict(filter_stats),
        "eligible_candidates": eligible_counts,
        "counts": counts,
        "totals": {split: len(record["ids"]) for split, record in records.items()},
        "shortfalls": shortfalls,
        "class_stats": class_stats,
        "download_failures": download_failures,
        "deduplication": {
            "duplicate_source_skipped": duplicate_source_skipped,
            "selected_duplicate_ids": 0,
            "selected_duplicate_source_photo_ids": 0,
            "pixel_identical_duplicates_across_splits": round2.pixel_duplicate_count(
                *(record["images"] for record in records.values())
            ),
        },
        "disjointness": overlap,
        "saved_npz_csv_reload_verification": "PASS",
        "inputs": {str(path.resolve()): round2.sha256_file(path) for path in input_paths},
        "outputs": {
            name: {
                "sha256": round2.sha256_file(args.out / name),
                "bytes": (args.out / name).stat().st_size,
            }
            for name in output_names
        },
    }
    round2.write_audit_json(args.out / "coco_truck_sources_audit.json", audit)
    print(f"Wrote audit: {args.out / 'coco_truck_sources_audit.json'}", flush=True)
    print(f"COCO car/truck source preparation complete: {args.out}", flush=True)


if __name__ == "__main__":
    main()
