#!/usr/bin/env python3
"""Prepare deterministic fixed-camera MIO-TCD and night TrafficNight splits."""

from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Sequence

import numpy as np


DEFAULT_MIO = Path("E:/codexproject/epv32_fixed_vehicle_20261205/mio")
DEFAULT_TRAFFIC = Path("E:/codexproject/epv32_night_vehicle_20261205/views")
DEFAULT_OUT = Path("E:/codexproject/epv32_diverse_truck_sources_20261205")

SPLITS = ("train", "dev", "holdout")
CLASS_NAMES = {1: "car", 9: "truck"}
MIO_FILES = {
    "train": "mio_train.npz",
    "dev": "mio_dev.npz",
    "holdout": "mio_holdout.npz",
}
TRAFFIC_FILES = {
    "train": "traffic_train.npz",
    "dev": "traffic_dev.npz",
    "holdout": "traffic_holdout.npz",
}
TRAFFIC_SOURCE_DIRS = {
    "train": "training",
    "dev": "development",
    "holdout": "held",
}
TRAFFIC_PARTITION_LABELS = {
    "train": "train",
    "dev": "development",
    "holdout": "held",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_photo_hash(photo: str) -> str:
    return hashlib.sha256(photo.encode("utf-8")).hexdigest()


def split_quotas(count: int) -> dict[str, int]:
    require(count >= 0, "split count must be non-negative")
    weights = (0.8, 0.1, 0.1)
    raw = [count * weight for weight in weights]
    quotas = [int(value) for value in raw]
    remainder = count - sum(quotas)
    order = sorted(
        range(len(SPLITS)),
        key=lambda index: (raw[index] - quotas[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        quotas[index] += 1
    return dict(zip(SPLITS, quotas, strict=True))


def counts_by_class(labels: np.ndarray) -> dict[str, int]:
    counts = Counter(int(label) for label in labels)
    return {str(label): counts.get(label, 0) for label in sorted(CLASS_NAMES)}


def string_array(values: Iterable[str]) -> np.ndarray:
    return np.asarray(list(values), dtype=np.str_)


def ids_digest(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def pairwise_intersections(id_sets: dict[str, set[str]]) -> dict[str, int]:
    result = {}
    for offset, left in enumerate(SPLITS):
        for right in SPLITS[offset + 1 :]:
            result[f"{left}__{right}"] = len(id_sets[left] & id_sets[right])
    return result


def array_metadata(path: Path, arrays: dict[str, np.ndarray]) -> dict:
    return {
        "path": str(path.resolve()),
        "file_sha256": file_sha256(path),
        "file_bytes": path.stat().st_size,
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in arrays.items()
        },
    }


def prepare_mio(source_dir: Path, out_dir: Path) -> tuple[dict, dict, list[dict]]:
    npz_path = source_dir / "training.npz"
    csv_path = source_dir / "training.csv"
    require(npz_path.is_file(), f"missing MIO input: {npz_path}")
    require(csv_path.is_file(), f"missing MIO metadata: {csv_path}")

    with np.load(npz_path, allow_pickle=False) as archive:
        required = {"ordinary", "annotated", "labels"}
        require(required.issubset(archive.files), f"MIO NPZ must contain {sorted(required)}")
        ordinary = archive["ordinary"]
        annotated = archive["annotated"]
        labels = archive["labels"]

    rows = read_csv(csv_path)
    require(len(rows) == len(labels) == len(ordinary) == len(annotated),
            "MIO CSV/NPZ row counts differ")
    require(ordinary.shape == annotated.shape, "MIO ordinary/annotated shapes differ")
    require(ordinary.ndim == 4 and ordinary.shape[-1] == 3, "MIO images must be NHWC RGB")

    ids = [row["photo"] for row in rows]
    require(all(ids), "MIO contains an empty photo id")
    require(len(set(ids)) == len(ids), "MIO photo ids are not unique")
    csv_labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    require(np.array_equal(csv_labels, labels), "MIO CSV labels do not align with NPZ labels")
    require(set(int(label) for label in labels) == set(CLASS_NAMES),
            "MIO labels must be exactly car=1 and truck=9")

    source_counts = counts_by_class(labels)
    require(source_counts["1"] == source_counts["9"],
            "MIO source is not car/truck balanced; exact balanced split is impossible")

    hashes = {photo: stable_photo_hash(photo) for photo in ids}
    selected: dict[str, list[int]] = {split: [] for split in SPLITS}
    quota_audit = {}
    for label in sorted(CLASS_NAMES):
        class_indices = [index for index, value in enumerate(labels) if int(value) == label]
        ranked = sorted(class_indices, key=lambda index: (hashes[ids[index]], ids[index]))
        quotas = split_quotas(len(ranked))
        quota_audit[str(label)] = {
            "source_count": len(ranked),
            "quotas": quotas,
        }
        cursor = 0
        for split in SPLITS:
            stop = cursor + quotas[split]
            selected[split].extend(ranked[cursor:stop])
            cursor = stop
        require(cursor == len(ranked), f"MIO class {label} quota did not consume all rows")

    split_arrays: dict[str, dict[str, np.ndarray]] = {}
    split_ids: dict[str, list[str]] = {}
    manifest_splits = {}
    row_manifests = []
    for split in SPLITS:
        indices = np.asarray(sorted(selected[split]), dtype=np.int64)
        arrays = {
            "images": ordinary[indices],
            "closeups": annotated[indices],
            "labels": labels[indices].astype(np.int64, copy=False),
            "ids": string_array(ids[index] for index in indices),
        }
        path = out_dir / MIO_FILES[split]
        np.savez_compressed(path, **arrays)
        split_arrays[split] = arrays
        split_ids[split] = [ids[index] for index in indices]
        class_counts = counts_by_class(arrays["labels"])
        require(class_counts["1"] == class_counts["9"],
                f"MIO {split} is not car/truck balanced: {class_counts}")
        manifest_splits[split] = {
            **array_metadata(path, arrays),
            "count": int(len(indices)),
            "class_counts": class_counts,
            "class_names": {key: CLASS_NAMES[int(key)] for key in class_counts},
            "ids_sha256": ids_digest(split_ids[split]),
        }
        for index in indices:
            row = rows[int(index)]
            row_manifests.append({
                "split": split,
                "id": ids[int(index)],
                "photo": ids[int(index)],
                "label": int(labels[int(index)]),
                "class_name": CLASS_NAMES[int(labels[int(index)])],
                "source_row": int(index),
                "photo_sha256": hashes[ids[int(index)]],
            })

    id_sets = {split: set(split_ids[split]) for split in SPLITS}
    intersections = pairwise_intersections(id_sets)
    require(all(value == 0 for value in intersections.values()),
            f"MIO split photo ids overlap: {intersections}")
    require(sum(len(values) for values in id_sets.values()) == len(ids),
            "MIO splits do not partition every source photo exactly once")
    require(len(set().union(*id_sets.values())) == len(ids),
            "MIO split union does not cover all unique source photos")

    manifest = {
        "source": {
            "npz": str(npz_path.resolve()),
            "csv": str(csv_path.resolve()),
            "npz_sha256": file_sha256(npz_path),
            "csv_sha256": file_sha256(csv_path),
            "rows": len(rows),
            "class_counts": source_counts,
        },
        "split_method": {
            "type": "per_class_stable_hash_rank",
            "hash": "sha256(photo_filename_utf8)",
            "tie_breaker": "photo_filename",
            "target_ratios": {"train": 0.8, "dev": 0.1, "holdout": 0.1},
            "quota_rounding": "largest_remainder",
            "class_balance": "independent quotas per label",
        },
        "class_quotas": quota_audit,
        "splits": manifest_splits,
    }
    audit = {
        "source_rows": len(rows),
        "source_class_counts": source_counts,
        "split_counts": {
            split: {
                "total": manifest_splits[split]["count"],
                "class_counts": manifest_splits[split]["class_counts"],
            }
            for split in SPLITS
        },
        "pairwise_photo_id_intersections": intersections,
        "photo_partition_complete": True,
        "all_splits_class_balanced": True,
        "array_keys": {split: sorted(split_arrays[split]) for split in SPLITS},
    }
    write_csv(
        out_dir / "mio_splits.csv",
        ("split", "id", "photo", "label", "class_name", "source_row", "photo_sha256"),
        row_manifests,
    )
    return manifest, audit, row_manifests


def derive_date(row: dict[str, str]) -> str:
    candidates = (row.get("group", ""), row.get("frame", ""), row.get("photo", ""))
    pattern = re.compile(r"(?<!\d)(20\d{2})[-_]?(\d{2})[-_]?(\d{2})(?!\d)")
    for candidate in candidates:
        match = pattern.search(candidate)
        if not match:
            continue
        try:
            return date(*(int(part) for part in match.groups())).isoformat()
        except ValueError:
            continue
    return "unknown"


def traffic_box_id(row: dict[str, str]) -> str:
    return "|".join((
        row["source"],
        row["group"],
        row["partition"],
        row["frame"],
        row["photo"],
        f"track={row['track']}",
        f"target={row['target']}",
        f"label={row['label']}",
    ))


def prepare_traffic(source_dir: Path, out_dir: Path) -> tuple[dict, dict, list[dict]]:
    split_arrays: dict[str, dict[str, np.ndarray]] = {}
    split_ids: dict[str, list[str]] = {}
    split_dates: dict[str, list[str]] = {}
    manifest_splits = {}
    source_audit = {}
    row_manifests = []

    for split in SPLITS:
        partition = TRAFFIC_SOURCE_DIRS[split]
        folder = source_dir / partition
        npz_path = folder / "inputs.npz"
        csv_path = folder / "order.csv"
        require(npz_path.is_file(), f"missing TrafficNight input: {npz_path}")
        require(csv_path.is_file(), f"missing TrafficNight metadata: {csv_path}")

        with np.load(npz_path, allow_pickle=False) as archive:
            require({"images", "labels"}.issubset(archive.files),
                    f"{npz_path} must contain images and labels")
            images = archive["images"]
            labels = archive["labels"]
        rows = read_csv(csv_path)
        require(len(rows) == len(images) == len(labels),
                f"TrafficNight {partition} CSV/NPZ row counts differ")
        require(images.ndim == 4 and images.shape[-1] == 3,
                f"TrafficNight {partition} images must be NHWC RGB")
        required_columns = {
            "source", "group", "partition", "frame", "photo", "track",
            "target", "label", "mode",
        }
        require(rows and required_columns.issubset(rows[0]),
                f"TrafficNight {partition} order.csv is missing required columns")
        csv_labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
        require(np.array_equal(csv_labels, labels),
                f"TrafficNight {partition} CSV labels do not align with NPZ labels")
        require(set(int(label) for label in labels) == set(CLASS_NAMES),
                f"TrafficNight {partition} labels must be exactly car=1 and truck=9")
        require(all(row["partition"] == TRAFFIC_PARTITION_LABELS[split] for row in rows),
                f"TrafficNight {partition} contains a foreign partition label")

        marked_indices = [index for index, row in enumerate(rows)
                          if row["mode"] == "marked" and row["source"] == "TrafficNight"]
        require(marked_indices, f"TrafficNight {partition} has no marked boxes")
        marked_rows = [rows[index] for index in marked_indices]
        ids = [traffic_box_id(row) for row in marked_rows]
        require(len(set(ids)) == len(ids),
                f"TrafficNight {partition} has duplicate marked box ids")
        groups = [row["group"] for row in marked_rows]
        dates = [derive_date(row) for row in marked_rows]
        indices = np.asarray(marked_indices, dtype=np.int64)
        arrays = {
            "images": images[indices],
            "labels": labels[indices].astype(np.int64, copy=False),
            "ids": string_array(ids),
            "groups": string_array(groups),
            "dates": string_array(dates),
        }
        path = out_dir / TRAFFIC_FILES[split]
        np.savez_compressed(path, **arrays)
        split_arrays[split] = arrays
        split_ids[split] = ids
        split_dates[split] = dates
        class_counts = counts_by_class(arrays["labels"])
        source_counts = Counter(row["source"] for row in marked_rows)
        mode_counts = Counter(row["mode"] for row in rows)
        date_counts = Counter(dates)
        group_counts = Counter(groups)
        manifest_splits[split] = {
            **array_metadata(path, arrays),
            "source_partition": partition,
            "source_rows": len(rows),
            "marked_rows": len(marked_indices),
            "excluded_rows": len(rows) - len(marked_indices),
            "class_counts": class_counts,
            "class_names": {key: CLASS_NAMES[int(key)] for key in class_counts},
            "source_counts": dict(sorted(source_counts.items())),
            "mode_counts": dict(sorted(mode_counts.items())),
            "date_counts": dict(sorted(date_counts.items())),
            "group_counts": dict(sorted(group_counts.items())),
            "ids_sha256": ids_digest(ids),
        }
        source_audit[partition] = {
            "input_rows": len(rows),
            "marked_rows": len(marked_indices),
            "excluded_rows": len(rows) - len(marked_indices),
            "mode_counts": dict(sorted(mode_counts.items())),
            "marked_source_counts": dict(sorted(source_counts.items())),
            "marked_class_counts": class_counts,
            "marked_date_counts": dict(sorted(date_counts.items())),
            "marked_group_counts": dict(sorted(group_counts.items())),
        }
        for source_row, row in zip(marked_indices, marked_rows, strict=True):
            row_manifests.append({
                "split": split,
                "id": traffic_box_id(row),
                "label": int(row["label"]),
                "class_name": CLASS_NAMES[int(row["label"])],
                "source": row["source"],
                "group": row["group"],
                "date": derive_date(row),
                "partition": row["partition"],
                "frame": row["frame"],
                "photo": row["photo"],
                "track": row["track"],
                "target": row["target"],
                "mode": row["mode"],
                "source_row": int(source_row),
            })

    id_sets = {split: set(split_ids[split]) for split in SPLITS}
    intersections = pairwise_intersections(id_sets)
    require(all(value == 0 for value in intersections.values()),
            f"TrafficNight split ids overlap: {intersections}")
    total_marked = sum(len(values) for values in id_sets.values())
    require(len(set().union(*id_sets.values())) == total_marked,
            "TrafficNight split ids are not globally unique")

    known_date_sets = {
        split: set(split_dates[split]) - {"unknown"}
        for split in SPLITS
    }
    date_intersections = pairwise_intersections(known_date_sets)
    require(all(value == 0 for value in date_intersections.values()),
            f"TrafficNight recording dates cross original split boundaries: {date_intersections}")

    manifest = {
        "source_root": str(source_dir.resolve()),
        "selection": "source == 'TrafficNight' and mode == 'marked' only; original training/development/held partitions preserved",
        "date_policy": "ISO date parsed from group/frame/photo; 'unknown' when source metadata is undated",
        "id_policy": "source|group|partition|frame|photo|track=...|target=...|label=...",
        "splits": manifest_splits,
    }
    audit = {
        "source_partitions": source_audit,
        "total_marked_rows": total_marked,
        "total_excluded_rows": sum(
            item["excluded_rows"] for item in source_audit.values()
        ),
        "split_counts": {
            split: {
                "total": manifest_splits[split]["marked_rows"],
                "class_counts": manifest_splits[split]["class_counts"],
                "source_counts": manifest_splits[split]["source_counts"],
                "date_counts": manifest_splits[split]["date_counts"],
            }
            for split in SPLITS
        },
        "pairwise_id_intersections": intersections,
        "known_date_sets": {
            split: sorted(known_date_sets[split]) for split in SPLITS
        },
        "pairwise_known_date_intersections": date_intersections,
        "date_isolation_preserved": True,
        "only_marked_views_retained": True,
        "array_keys": {split: sorted(split_arrays[split]) for split in SPLITS},
    }
    write_csv(
        out_dir / "traffic_splits.csv",
        (
            "split", "id", "label", "class_name", "source", "group", "date",
            "partition", "frame", "photo", "track", "target", "mode", "source_row",
        ),
        row_manifests,
    )
    return manifest, audit, row_manifests


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mio", type=Path, default=DEFAULT_MIO,
                        help="MIO-TCD directory containing training.npz and training.csv")
    parser.add_argument("--traffic", type=Path, default=DEFAULT_TRAFFIC,
                        help="Night views directory containing training/development/held")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Output directory for split NPZ files, manifest, and audit")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    mio_manifest, mio_audit, mio_rows = prepare_mio(args.mio, args.out)
    traffic_manifest, traffic_audit, traffic_rows = prepare_traffic(args.traffic, args.out)

    manifest = {
        "schema_version": 1,
        "class_names": {str(key): value for key, value in CLASS_NAMES.items()},
        "mio": mio_manifest,
        "traffic": traffic_manifest,
        "row_manifests": {
            "mio_splits.csv": len(mio_rows),
            "traffic_splits.csv": len(traffic_rows),
        },
    }
    audit = {
        "schema_version": 1,
        "status": "passed",
        "assertions": [
            {
                "name": "mio_split_ids_pairwise_disjoint",
                "passed": all(value == 0 for value in
                              mio_audit["pairwise_photo_id_intersections"].values()),
                "evidence": mio_audit["pairwise_photo_id_intersections"],
            },
            {
                "name": "mio_photos_partitioned_exactly_once",
                "passed": mio_audit["photo_partition_complete"],
                "evidence": {
                    "source_rows": mio_audit["source_rows"],
                    "split_total": sum(
                        item["total"] for item in mio_audit["split_counts"].values()
                    ),
                },
            },
            {
                "name": "mio_all_splits_class_balanced",
                "passed": mio_audit["all_splits_class_balanced"],
                "evidence": mio_audit["split_counts"],
            },
            {
                "name": "traffic_split_ids_pairwise_disjoint",
                "passed": all(value == 0 for value in
                              traffic_audit["pairwise_id_intersections"].values()),
                "evidence": traffic_audit["pairwise_id_intersections"],
            },
            {
                "name": "traffic_only_marked_views_retained",
                "passed": traffic_audit["only_marked_views_retained"],
                "evidence": traffic_audit["source_partitions"],
            },
            {
                "name": "traffic_original_date_isolation_preserved",
                "passed": traffic_audit["date_isolation_preserved"],
                "evidence": {
                    "known_date_sets": traffic_audit["known_date_sets"],
                    "pairwise_known_date_intersections":
                        traffic_audit["pairwise_known_date_intersections"],
                },
            },
        ],
        "mio": mio_audit,
        "traffic": traffic_audit,
    }
    require(all(item["passed"] for item in audit["assertions"]),
            "one or more final audit assertions failed")

    write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "audit.json", audit)

    print(json.dumps({
        "status": audit["status"],
        "out": str(args.out.resolve()),
        "mio": mio_audit["split_counts"],
        "traffic": traffic_audit["split_counts"],
        "manifest": str((args.out / "manifest.json").resolve()),
        "audit": str((args.out / "audit.json").resolve()),
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
