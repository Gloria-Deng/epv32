"""Prepare drive-disjoint KITTI Car/Truck sources with strict KITTI dominance rules."""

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
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = ROOT / "03_实验与结果/results" / "bench" / "image_vehicle_margin_20261205"
DEFAULT_LABELS = Path(r"E:/codexproject/epv32_vehicle_margin_20261205/sets/data_object_label_2.zip")
DEFAULT_DEVKIT = Path(r"E:/codexproject/epv32_vehicle_margin_20261205/sets/devkit_object.zip")
DEFAULT_EXCLUDE = BASE_DIR / "kitti_photos.csv"
DEFAULT_OUT = Path(r"E:/codexproject/epv32_kitti_truck_sources_20261205")

SEED = 20261205
TARGETS = {"train": 256, "dev": 128, "holdout": 128}
PURPOSES = ("train", "dev", "holdout")
LABEL_NAMES = {1: "Car", 9: "Truck"}


@dataclass(frozen=True)
class Candidate:
    identity: str
    drive: str
    category: str
    label: int
    coverage: float
    objects: tuple[Any, ...]
    info: Any = None


@dataclass
class Selection:
    purpose: str
    candidate: Candidate
    full: np.ndarray
    closeup: np.ndarray


def load_base_module():
    sys.path.insert(0, str(BASE_DIR))
    import prepare_kitti_vehicles as base

    return base


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_mapping(devkit: Path) -> tuple[dict[str, str], dict[str, dict[str, str]], int]:
    with ZipFile(devkit) as archive:
        raw = archive.read("mapping/train_mapping.txt").decode("utf-8")
    lines = [line.split() for line in raw.splitlines() if line.strip()]
    if not lines:
        raise ValueError("mapping/train_mapping.txt is empty")
    id_to_drive: dict[str, str] = {}
    details: dict[str, dict[str, str]] = {}
    for index, parts in enumerate(lines):
        if len(parts) != 3:
            raise ValueError(f"Unexpected mapping row {index + 1}: {parts!r}")
        date, drive, drive_frame = parts
        identity = f"{index:06d}"
        if identity in id_to_drive:
            raise ValueError(f"Duplicate global mapping ID: {identity}")
        id_to_drive[identity] = drive
        details[identity] = {"date": date, "drive": drive, "drive_frame": drive_frame}
    return id_to_drive, details, len(lines)


def normalize_identity(value: str) -> str:
    value = value.strip()
    if value.isdigit():
        return value.zfill(6)
    return Path(value).stem


def load_exclusions(
    path: Path, id_to_drive: dict[str, str]
) -> tuple[set[str], set[str], set[str], int]:
    old_ids: set[str] = set()
    unresolved: set[str] = set()
    excluded_drives: set[str] = set()
    rows = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw = (row.get("photo_id") or "").strip()
            if not raw:
                continue
            rows += 1
            identity = normalize_identity(raw)
            old_ids.add(identity)
            drive = id_to_drive.get(identity)
            if drive is None:
                unresolved.add(identity)
            else:
                excluded_drives.add(drive)
    return old_ids, unresolved, excluded_drives, rows


def enumerate_candidates(
    base,
    labels: Path,
    id_to_drive: dict[str, str],
    old_ids: set[str],
    excluded_drives: set[str],
) -> tuple[list[Candidate], Counter, list[str]]:
    candidates: list[Candidate] = []
    skipped: Counter = Counter()
    unmapped_label_ids: list[str] = []
    seen_label_ids: set[str] = set()
    with ZipFile(labels) as archive:
        filenames = sorted(
            name
            for name in archive.namelist()
            if name.startswith("training/label_2/") and name.endswith(".txt")
        )
        for filename in filenames:
            identity = Path(filename).stem
            if identity in seen_label_ids:
                raise ValueError(f"Duplicate label ID: {identity}")
            seen_label_ids.add(identity)
            if identity in old_ids:
                skipped["prior_evaluation_id"] += 1
                continue
            drive = id_to_drive.get(identity)
            if drive is None:
                skipped["unmapped_label_id"] += 1
                unmapped_label_ids.append(identity)
                continue
            if drive in excluded_drives:
                skipped["prior_evaluation_drive"] += 1
                continue
            objects = base.read_objects(archive, filename)
            if not objects:
                skipped["no_nearby_objects"] += 1
                continue
            target = base.dominant(objects, 1242, 375)
            if target is None:
                skipped["failed_strict_dominance"] += 1
                continue
            category, coverage, _box, _crop = target
            candidates.append(
                Candidate(
                    identity=identity,
                    drive=drive,
                    category=category,
                    label=base.CLASSES[category],
                    coverage=float(coverage),
                    objects=tuple(objects),
                )
            )
    return candidates, skipped, unmapped_label_ids


def count_all_strict_candidates(base, labels: Path) -> dict[str, Any]:
    counts: Counter = Counter()
    with ZipFile(labels) as archive:
        for filename in sorted(archive.namelist()):
            if not filename.startswith("training/label_2/") or not filename.endswith(".txt"):
                continue
            objects = base.read_objects(archive, filename)
            if not objects:
                continue
            target = base.dominant(objects, 1242, 375)
            if target is None:
                continue
            counts[target[0]] += 1
    return {
        "Car": counts["Car"],
        "Truck": counts["Truck"],
        "note": "Counted before excluding prior-evaluation IDs or drives.",
    }


def stable_hash(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def split_drives(
    drives: list[str], candidates: list[Candidate], seed: int
) -> tuple[dict[str, str], dict[str, int]]:
    drives = sorted(drives)
    count = len(drives)
    if count < 3:
        raise ValueError(f"Need at least three remaining drives, found {count}")
    capacities = {
        "train": max(1, int(round(0.60 * count))),
        "dev": max(1, int(round(0.20 * count))),
    }
    capacities["holdout"] = count - capacities["train"] - capacities["dev"]
    if capacities["holdout"] < 1:
        capacities["holdout"] = 1
        capacities["dev"] = max(1, capacities["dev"] - 1)
        capacities["train"] = count - capacities["dev"] - capacities["holdout"]

    by_class: dict[str, set[str]] = defaultdict(set)
    for item in candidates:
        by_class[item.category].add(item.drive)

    assignment: dict[str, str] = {}
    used = Counter()

    def assign(drive: str, purpose: str) -> None:
        assignment[drive] = purpose
        used[purpose] += 1


    for category in sorted(by_class, key=lambda name: (len(by_class[name]), name)):
        category_drives = sorted(by_class[category], key=lambda drive: stable_hash(seed, drive))
        for purpose in ("holdout", "dev", "train"):
            if used[purpose] >= capacities[purpose]:
                continue
            options = [drive for drive in category_drives if drive not in assignment]
            if not options:
                break

            def rank(drive: str):
                other_coverage = sum(
                    1
                    for other, other_drives in by_class.items()
                    if other != category
                    and drive in other_drives
                    and not any(
                        assigned == purpose and candidate_drive in other_drives
                        for candidate_drive, assigned in assignment.items()
                    )
                )
                return (-other_coverage, stable_hash(seed, drive))

            assign(min(options, key=rank), purpose)

    remaining = [drive for drive in drives if drive not in assignment]
    remaining.sort(key=lambda drive: stable_hash(seed, f"fill:{drive}"))
    for drive in remaining:
        available = [purpose for purpose in PURPOSES if used[purpose] < capacities[purpose]]
        if not available:
            raise AssertionError("Drive split capacities exhausted before all drives were assigned")


        purpose = max(available, key=lambda name: (capacities[name] - used[name], -PURPOSES.index(name)))
        assign(drive, purpose)

    assert Counter(assignment.values()) == Counter(capacities)
    assert set(assignment) == set(drives)
    return assignment, capacities


def attach_remote_info(base, candidates: list[Candidate]) -> dict[str, Any]:
    remote: dict[str, Any] = {}
    with ZipFile(base.ArchiveIndex(base.SOURCE)) as archive:
        for info in archive.infolist():
            if info.filename.startswith("training/image_2/") and info.filename.endswith(".png"):
                identity = Path(info.filename).stem
                if identity in remote:
                    raise ValueError(f"Duplicate remote image ID: {identity}")
                remote[identity] = info
    missing = [item.identity for item in candidates if item.identity not in remote]
    if missing:
        raise ValueError(f"Remote image archive is missing {len(missing)} candidates; first: {missing[:5]}")
    return remote


def install_cached_downloader(base, cache_dir: Path) -> Counter:
    cache_dir.mkdir(parents=True, exist_ok=True)
    original = base.download_image
    stats: Counter = Counter()

    def cached_download_image(info):
        path = cache_dir / f"{Path(info.filename).stem}.png"
        if path.exists():
            stats["cache_hits"] += 1
            return path.read_bytes()
        payload = original(info)
        temporary = path.with_suffix(".png.tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)
        stats["downloaded"] += 1
        return payload

    base.download_image = cached_download_image
    return stats


def candidate_order(candidates: list[Candidate], purpose: str, category: str, seed: int) -> list[Candidate]:
    items = [item for item in candidates if item.category == category]
    return sorted(items, key=lambda item: stable_hash(seed, f"{purpose}:{category}:{item.identity}"))


def select_sources(
    base,
    candidates: list[Candidate],
    drive_assignment: dict[str, str],
    out: Path,
    seed: int,
    workers: int,
    max_per_drive_per_class: int,
    max_per_drive_total: int,
) -> tuple[list[Selection], list[dict[str, Any]], Counter, Counter]:
    selections: list[Selection] = []
    failures: list[dict[str, Any]] = []
    stats: Counter = Counter()
    drive_class_counts: Counter = Counter()
    drive_total_counts: Counter = Counter()
    thumbnails: list[np.ndarray] = []
    exact_seen: set[bytes] = set()
    cache_stats = install_cached_downloader(base, out / "download_cache")

    def safe_read(item):
        identity, objects, info = item
        try:
            return base.read_views((identity, objects, info)), None
        except Exception as error:
            return None, f"{type(error).__name__}: {error}"


    with ThreadPoolExecutor(max_workers=workers) as pool:
        for purpose in ("holdout", "dev", "train"):
            purpose_drives = {drive for drive, assigned in drive_assignment.items() if assigned == purpose}
            for category in ("Truck", "Car"):
                ordered = candidate_order(candidates, purpose, category, seed)
                accepted_for_group = 0
                for start in range(0, len(ordered), 20):
                    if accepted_for_group >= TARGETS[purpose]:
                        break
                    batch = []
                    for item in ordered[start : start + 20]:
                        if accepted_for_group >= TARGETS[purpose]:
                            break
                        if item.drive not in purpose_drives:
                            continue
                        if drive_class_counts[item.drive, category] >= max_per_drive_per_class:
                            stats["drive_class_cap_rejected"] += 1
                            continue
                        if drive_total_counts[item.drive] >= max_per_drive_total:
                            stats["drive_total_cap_rejected"] += 1
                            continue
                        batch.append(item)
                    if not batch:
                        continue
                    work = [(item.identity, item.objects, item.info) for item in batch]
                    for item, (result, error) in zip(batch, pool.map(safe_read, work), strict=True):
                        if error is not None:
                            failures.append(
                                {
                                    "purpose": purpose,
                                    "source_id": item.identity,
                                    "drive": item.drive,
                                    "category": item.category,
                                    "error": error,
                                }
                            )
                            continue
                        if result is None:
                            stats["decode_or_dominance_rejected"] += 1
                            continue
                        identity, actual_category, coverage, pictures = result
                        if identity != item.identity or actual_category != item.category:
                            raise AssertionError(
                                f"Decoded identity/category mismatch: {identity}/{actual_category} vs "
                                f"{item.identity}/{item.category}"
                            )
                        full, closeup = pictures[0], pictures[1]
                        exact_key = hashlib.sha256(full.tobytes() + closeup.tobytes()).digest()
                        if exact_key in exact_seen:
                            stats["exact_duplicate_rejected"] += 1
                            continue
                        sample = base.small_rgb(full[None])
                        if thumbnails:
                            previous = np.concatenate(thumbnails)
                            if base.matches_source(
                                sample,
                                base.normalize(previous),
                                base.normalize(previous[:, :, ::-1]),
                            )[0]:
                                stats["visual_duplicate_rejected"] += 1
                                continue
                        exact_seen.add(exact_key)
                        thumbnails.append(sample)
                        selections.append(Selection(purpose, item, full, closeup))
                        drive_class_counts[item.drive, category] += 1
                        drive_total_counts[item.drive] += 1
                        accepted_for_group += 1
                        stats["accepted"] += 1
                print(
                    f"{purpose:7s} {category:5s}: {accepted_for_group}/{TARGETS[purpose]} accepted",
                    flush=True,
                )
    stats.update(cache_stats)
    return selections, failures, stats, drive_class_counts


def arrays_for(rows: list[Selection]) -> dict[str, np.ndarray]:
    if rows:
        images = np.stack([row.full for row in rows]).astype(np.uint8, copy=False)
        closeups = np.stack([row.closeup for row in rows]).astype(np.uint8, copy=False)
    else:
        images = np.empty((0, 32, 32, 3), dtype=np.uint8)
        closeups = np.empty((0, 32, 32, 3), dtype=np.uint8)
    return {
        "images": images,
        "closeups": closeups,
        "labels": np.asarray([row.candidate.label for row in rows], dtype=np.int64),
        "ids": np.asarray([row.candidate.identity for row in rows], dtype=str),
        "drives": np.asarray([row.candidate.drive for row in rows], dtype=str),
    }


def assert_integrity(
    base,
    selections: list[Selection],
    drive_assignment: dict[str, str],
    excluded_drives: set[str],
    old_ids: set[str],
) -> dict[str, Any]:
    by_purpose = {purpose: [row for row in selections if row.purpose == purpose] for purpose in PURPOSES}
    drive_sets = {
        purpose: {row.candidate.drive for row in rows} for purpose, rows in by_purpose.items()
    }
    for index, left in enumerate(PURPOSES):
        for right in PURPOSES[index + 1 :]:
            overlap = drive_sets[left] & drive_sets[right]
            assert not overlap, f"Drive overlap {left}/{right}: {sorted(overlap)}"
    old_overlap = set().union(*drive_sets.values()) & excluded_drives
    assert not old_overlap, f"Selected prior-evaluation drives: {sorted(old_overlap)}"
    ids = [row.candidate.identity for row in selections]
    assert len(ids) == len(set(ids)), "Duplicate source IDs across partitions"
    assert not (set(ids) & old_ids), "Selected a prior-evaluation source ID"
    image_hashes = [
        hashlib.sha256(row.full.tobytes() + row.closeup.tobytes()).digest()
        for row in selections
    ]
    assert len(image_hashes) == len(set(image_hashes)), "Duplicate image/view pairs across partitions"
    for purpose, rows in by_purpose.items():
        assert all(drive_assignment[row.candidate.drive] == purpose for row in rows)
        for row in rows:
            assert row.candidate.drive not in excluded_drives
            assert row.full.shape == (32, 32, 3) and row.closeup.shape == (32, 32, 3)
            assert row.candidate.label in LABEL_NAMES
    max_similarity = None
    similar_pairs = 0
    if len(selections) > 1:
        ordinary = np.stack([row.full for row in selections])
        small = base.small_rgb(ordinary)
        reduced = base.normalize(small)
        mirrored = base.normalize(small[:, :, ::-1])
        similarity = np.maximum(reduced @ reduced.T, reduced @ mirrored.T)
        np.fill_diagonal(similarity, -1.0)
        max_similarity = float(similarity.max())
        similar_pairs = int((similarity >= 0.995).sum() // 2)
        assert similar_pairs == 0, f"Visual near-duplicates remain: {similar_pairs} pairs"
    return {
        "partition_drive_counts": {purpose: len(drive_sets[purpose]) for purpose in PURPOSES},
        "pairwise_drive_overlap": 0,
        "prior_evaluation_drive_overlap": 0,
        "duplicate_source_ids": 0,
        "duplicate_image_view_pairs": 0,
        "maximum_thumbnail_mirror_similarity": max_similarity,
        "thumbnail_mirror_pairs_at_or_above_0_995": similar_pairs,
    }


def count_rows(selections: list[Selection]) -> dict[str, Counter]:
    result: dict[str, Counter] = {}
    for purpose in PURPOSES:
        rows = [row for row in selections if row.purpose == purpose]
        result[purpose] = Counter(row.candidate.category for row in rows)
        result[purpose]["total"] = len(rows)
        result[purpose]["drives"] = len({row.candidate.drive for row in rows})
    return result


def gap_rows(selections: list[Selection]) -> list[dict[str, Any]]:
    counts = count_rows(selections)
    rows = []
    for purpose in PURPOSES:
        for category in ("Car", "Truck"):
            actual = counts[purpose][category]
            target = TARGETS[purpose]
            rows.append(
                {
                    "purpose": purpose,
                    "category": category,
                    "target": target,
                    "actual": actual,
                    "gap": max(0, target - actual),
                }
            )
    return rows


def audit_candidate_counts(candidates: list[Candidate]) -> dict[str, Any]:
    counts = Counter(item.category for item in candidates)
    drive_counts = {
        category: len({item.drive for item in candidates if item.category == category})
        for category in ("Car", "Truck")
    }
    return {"Car": counts["Car"], "Truck": counts["Truck"], "drives": drive_counts}


def write_audit_outputs(
    out: Path,
    id_to_drive: dict[str, str],
    mapping_details: dict[str, dict[str, str]],
    old_ids: set[str],
    unresolved_old_ids: set[str],
    excluded_drives: set[str],
    candidates: list[Candidate],
    skipped: Counter,
    unmapped_label_ids: list[str],
    drive_assignment: dict[str, str],
    capacities: dict[str, int],
    all_candidate_counts: dict[str, Any],
) -> dict[str, Any]:
    candidate_counts = audit_candidate_counts(candidates)
    drive_rows = []
    for drive in sorted(drive_assignment):
        items = [item for item in candidates if item.drive == drive]
        drive_rows.append(
            {
                "drive": drive,
                "purpose": drive_assignment[drive],
                "candidate_car": sum(item.category == "Car" for item in items),
                "candidate_truck": sum(item.category == "Truck" for item in items),
            }
        )
    write_csv(out / "drive_partitions.csv", list(drive_rows[0]), drive_rows)
    excluded_rows = [
        {
            "drive": drive,
            "prior_evaluation_images": sum(
                identity in old_ids and id_to_drive.get(identity) == drive for identity in old_ids
            ),
        }
        for drive in sorted(excluded_drives)
    ]
    write_csv(
        out / "excluded_drives.csv",
        ["drive", "prior_evaluation_images"],
        excluded_rows,
    )

    summary = {
        "mode": "audit_only",
        "seed": SEED,
        "mapping_frames": len(id_to_drive),
        "mapping_drives": len(set(id_to_drive.values())),
        "prior_evaluation_ids": len(old_ids),
        "prior_evaluation_unresolved_ids": sorted(unresolved_old_ids),
        "prior_evaluation_drives": len(excluded_drives),
        "remaining_drives": len(drive_assignment),
        "drive_capacities": capacities,
        "all_strict_candidates_before_exclusion": all_candidate_counts,
        "strict_candidates_before_decode": candidate_counts,
        "skipped_label_frames": dict(sorted(skipped.items())),
        "unmapped_label_ids": unmapped_label_ids,
        "targets_per_class": TARGETS,
        "maximum_possible_per_class": candidate_counts,
        "shortfall_even_before_drive_split": {
            purpose: {
                category: max(0, TARGETS[purpose] - candidate_counts[category])
                for category in ("Car", "Truck")
            }
            for purpose in PURPOSES
        },
        "mapping_examples": {
            identity: mapping_details[identity]
            for identity in ("000000", "000109", "007480")
            if identity in mapping_details
        },
    }
    (out / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# KITTI Car/Truck strict-source audit",
        "",
        "No images were downloaded in audit-only mode.",
        "",
        "## Mapping and exclusions",
        "",
        f"- Mapping rows/global label IDs: {len(id_to_drive)}",
        f"- Mapping drives: {len(set(id_to_drive.values()))}",
        f"- Prior evaluation IDs: {len(old_ids)}",
        f"- Unresolved prior evaluation IDs: {len(unresolved_old_ids)}",
        f"- Excluded prior evaluation drives: {len(excluded_drives)}",
        f"- Remaining drives: {len(drive_assignment)} "
        f"(train {capacities['train']}, dev {capacities['dev']}, holdout {capacities['holdout']})",
        "",
        "`mapping/train_mapping.txt` is interpreted in row order: row 0 is global",
        "label ID 000000, row 1 is 000001, etc. The third mapping column is the",
        "per-drive frame number and is not used as the global label ID.",
        "",
        "## Strict candidate audit",
        "",
        f"- All KITTI strict candidates before exclusions: Car {all_candidate_counts['Car']}, "
        f"Truck {all_candidate_counts['Truck']}.",
        f"- Car after exclusions: {candidate_counts['Car']} candidates across "
        f"{candidate_counts['drives']['Car']} drives",
        f"- Truck after exclusions: {candidate_counts['Truck']} candidates across "
        f"{candidate_counts['drives']['Truck']} drives",
        f"- Skipped label frames: {dict(sorted(skipped.items()))}",
        "",
        "The same visibility, occlusion, truncation, subject-area, and different-class",
        "crowding rules as `prepare_kitti_vehicles.py` were applied without relaxation.",
        "",
        "## Target feasibility",
        "",
        "| Purpose | Class | Target | Maximum strict candidates before split | Gap |",
        "|---|---|---:|---:|---:|",
    ]
    for purpose in PURPOSES:
        for category in ("Car", "Truck"):
            possible = candidate_counts[category]
            lines.append(
                f"| {purpose} | {category} | {TARGETS[purpose]} | {possible} | "
                f"{max(0, TARGETS[purpose] - possible)} |"
            )
    lines.extend(
        [
            "",
            "The requested per-class totals cannot be met under the strict rules:",
            f"only {candidate_counts['Car']} Car and {candidate_counts['Truck']} Truck candidates remain",
            "after excluding every drive touched by the prior evaluation set.",
            "",
            "See `drive_partitions.csv` for the fixed whole-drive 60/20/20 assignment and",
            "`excluded_drives.csv` for the excluded drive list.",
            "",
        ]
    )
    (out / "audit_manifest.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def write_final_outputs(
    out: Path,
    selections: list[Selection],
    failures: list[dict[str, Any]],
    stats: Counter,
    integrity: dict[str, Any],
    drive_assignment: dict[str, str],
    capacities: dict[str, int],
    candidates: list[Candidate],
    excluded_drives: set[str],
    unresolved_old_ids: set[str],
    old_ids: set[str],
    skipped: Counter,
    all_candidate_counts: dict[str, Any],
) -> dict[str, Any]:
    by_purpose = {purpose: [row for row in selections if row.purpose == purpose] for purpose in PURPOSES}
    for purpose in PURPOSES:
        arrays = arrays_for(by_purpose[purpose])
        np.savez_compressed(out / f"kitti_{purpose}.npz", **arrays)

    partition_rows = []
    for purpose in PURPOSES:
        for row in by_purpose[purpose]:
            partition_rows.append(
                {
                    "purpose": purpose,
                    "source_id": row.candidate.identity,
                    "drive": row.candidate.drive,
                    "category": row.candidate.category,
                    "label": row.candidate.label,
                    "coverage": f"{row.candidate.coverage:.9f}",
                    "cache_file": f"download_cache/{row.candidate.identity}.png",
                }
            )
    write_csv(
        out / "partitions.csv",
        ["purpose", "source_id", "drive", "category", "label", "coverage", "cache_file"],
        partition_rows,
    )
    write_csv(
        out / "download_failures.csv",
        ["purpose", "source_id", "drive", "category", "error"],
        failures,
    )

    drive_rows = []
    for drive in sorted(drive_assignment):
        items = [item for item in candidates if item.drive == drive]
        selected = [row for row in selections if row.candidate.drive == drive]
        drive_rows.append(
            {
                "drive": drive,
                "purpose": drive_assignment[drive],
                "candidate_car": sum(item.category == "Car" for item in items),
                "candidate_truck": sum(item.category == "Truck" for item in items),
                "selected_car": sum(row.candidate.category == "Car" for row in selected),
                "selected_truck": sum(row.candidate.category == "Truck" for row in selected),
                "selected_total": len(selected),
            }
        )
    write_csv(out / "drive_partitions.csv", list(drive_rows[0]), drive_rows)

    counts = count_rows(selections)
    gaps = gap_rows(selections)
    summary = {
        "mode": "full",
        "seed": SEED,
        "targets_per_class": TARGETS,
        "counts": {purpose: dict(counts[purpose]) for purpose in PURPOSES},
        "gaps": gaps,
        "drive_capacities": capacities,
        "selected_drive_counts": integrity["partition_drive_counts"],
        "prior_evaluation_ids": len(old_ids),
        "prior_evaluation_unresolved_ids": sorted(unresolved_old_ids),
        "prior_evaluation_drives": len(excluded_drives),
        "all_strict_candidates_before_exclusion": all_candidate_counts,
        "strict_candidates_before_decode": audit_candidate_counts(candidates),
        "skipped_label_frames": dict(sorted(skipped.items())),
        "download_and_selection_stats": dict(sorted(stats.items())),
        "download_failures": len(failures),
        "integrity": integrity,
        "outputs": [f"kitti_{purpose}.npz" for purpose in PURPOSES]
        + ["partitions.csv", "drive_partitions.csv", "download_failures.csv", "manifest.md", "README.md"],
    }
    (out / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# KITTI Car/Truck source manifest",
        "",
        "## Outputs",
        "",
    ]
    for purpose in PURPOSES:
        lines.append(
            f"- `kitti_{purpose}.npz`: {counts[purpose]['total']} samples "
            f"(Car {counts[purpose]['Car']}, Truck {counts[purpose]['Truck']}); "
            f"keys `images`, `closeups`, `labels`, `ids`, `drives`."
        )
    lines.extend(
        [
            "- `partitions.csv`: one row per selected source with purpose, drive, class, label, coverage, and cache path.",
            "- `drive_partitions.csv`: fixed whole-drive split plus candidate/selected counts.",
            "- `download_failures.csv`: per-image range/download failures, if any.",
            "- `run_summary.json`: machine-readable counts, gaps, dedup stats, and integrity assertions.",
            "",
            "## Counts and gaps",
            "",
            "| Purpose | Class | Target | Actual | Gap | Drives |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for purpose in PURPOSES:
        for category in ("Car", "Truck"):
            actual = counts[purpose][category]
            lines.append(
                f"| {purpose} | {category} | {TARGETS[purpose]} | {actual} | "
                f"{max(0, TARGETS[purpose] - actual)} | {counts[purpose]['drives']} |"
            )
    lines.extend(
        [
            "",
            "## Drive isolation",
            "",
            f"- Remaining drives split as train {capacities['train']}, dev {capacities['dev']}, "
            f"holdout {capacities['holdout']} (approximately 60/20/20).",
            f"- Prior evaluation drives excluded: {len(excluded_drives)}.",
            f"- Unresolved prior evaluation frame IDs excluded directly: {len(unresolved_old_ids)}.",
            f"- Pairwise partition drive overlap: {integrity['pairwise_drive_overlap']}.",
            f"- Prior-evaluation drive overlap: {integrity['prior_evaluation_drive_overlap']}.",
            "",
            "## Deduplication and download audit",
            "",
            f"- Exact duplicate image/view pairs rejected: {stats['exact_duplicate_rejected']}.",
            f"- Thumbnail/mirror similarity rejects (threshold 0.995): {stats['visual_duplicate_rejected']}.",
            f"- Maximum final thumbnail/mirror similarity: "
            f"{integrity['maximum_thumbnail_mirror_similarity']}.",
            f"- Final thumbnail/mirror pairs at or above 0.995: "
            f"{integrity['thumbnail_mirror_pairs_at_or_above_0_995']}.",
            f"- Duplicate source IDs in final data: {integrity['duplicate_source_ids']}.",
            f"- Downloaded PNGs: {stats['downloaded']}; cache hits: {stats['cache_hits']}.",
            f"- Download failures: {len(failures)}.",
            f"- Decode/dominance rejects after download: {stats['decode_or_dominance_rejected']}.",
            f"- Drive/class cap rejects: {stats['drive_class_cap_rejected']}; drive total cap rejects: "
            f"{stats['drive_total_cap_rejected']}.",
            "",
            "## Method",
            "",
            f"All KITTI strict candidates before exclusions: Car {all_candidate_counts['Car']}, "
            f"Truck {all_candidate_counts['Truck']}.",
            "The script imports and reuses the existing KITTI label parser, dominant rule,",
            "remote ZIP range downloader, 32x32 view builder, and thumbnail/mirror matcher from",
            "`03_实验与结果/实验脚本/image_vehicle_margin_20261205__prepare_kitti_vehicles.py`.",
            "`mapping/train_mapping.txt` is read in row order, mapping row N to global label",
            "ID `NNNNNN`. Every drive touched by a prior evaluation image is excluded.",
            "No rule was relaxed to fill count gaps.",
            "",
        ]
    )
    (out / "manifest.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "README.md").write_text(
        "\n".join(
            [
                "# KITTI Car/Truck sources",
                "",
                "Generated by `02_验证与工具/工具脚本/prepare_kitti_truck_sources.py` with fixed seed "
                f"`{SEED}`.",
                "",
                "See `manifest.md` for counts, gaps, drive isolation, deduplication, and download",
                "audit; see `run_summary.json` for the machine-readable summary.",
                "",
                "The three NPZ files contain `images` (ordinary center-square 32x32), `closeups`",
                "(annotated-box-enlarged 32x32), `labels` (Car=1, Truck=9), `ids`, and `drives`.",
                "",
                "Raw downloaded PNGs are cached under `download_cache/`.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return summary


def print_summary(
    mode: str,
    counts: dict[str, Counter],
    capacities: dict[str, int],
    integrity: dict[str, Any] | None,
    stats: Counter | None,
    failures: list[dict[str, Any]] | None,
) -> None:
    print(f"Mode: {mode}")
    print(
        "Drive split: "
        + ", ".join(f"{purpose}={capacities[purpose]}" for purpose in PURPOSES)
    )
    for purpose in PURPOSES:
        print(
            f"{purpose:7s}: Car={counts[purpose]['Car']} Truck={counts[purpose]['Truck']} "
            f"total={counts[purpose]['total']} drives={counts[purpose]['drives']} "
            f"gap_car={max(0, TARGETS[purpose] - counts[purpose]['Car'])} "
            f"gap_truck={max(0, TARGETS[purpose] - counts[purpose]['Truck'])}"
        )
    if integrity is not None:
        print(f"Integrity: {json.dumps(integrity, ensure_ascii=False, sort_keys=True)}")
    if stats is not None:
        print(f"Selection/download stats: {dict(sorted(stats.items()))}")
    if failures is not None:
        print(f"Download failures: {len(failures)}")
        for row in failures[:20]:
            print(f"  {row['source_id']} {row['drive']} {row['category']}: {row['error']}")
        if len(failures) > 20:
            print(f"  ... {len(failures) - 20} more; see download_failures.csv")


def prepare(args: argparse.Namespace) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base = load_base_module()

    id_to_drive, mapping_details, mapping_rows = load_mapping(args.devkit)
    old_ids, unresolved_old_ids, excluded_drives, old_rows = load_exclusions(args.exclude, id_to_drive)
    candidates, skipped, unmapped_label_ids = enumerate_candidates(
        base, args.labels, id_to_drive, old_ids, excluded_drives
    )
    all_candidate_counts = count_all_strict_candidates(base, args.labels)
    remaining_drives = sorted(set(id_to_drive.values()) - excluded_drives)
    drive_assignment, capacities = split_drives(remaining_drives, candidates, args.seed)

    print(
        f"Mapping: {mapping_rows} frames, {len(set(id_to_drive.values()))} drives; "
        f"prior evaluation: {old_rows} IDs, {len(excluded_drives)} drives, "
        f"{len(unresolved_old_ids)} unresolved IDs",
        flush=True,
    )
    print(
        f"All strict KITTI candidates before exclusions: "
        f"Car={all_candidate_counts['Car']} Truck={all_candidate_counts['Truck']}",
        flush=True,
    )
    print(
        f"Remaining: {len(remaining_drives)} drives; strict candidates before decode: "
        f"{dict(audit_candidate_counts(candidates))}",
        flush=True,
    )
    print(f"Skipped label frames: {dict(sorted(skipped.items()))}", flush=True)

    if args.audit_only:
        summary = write_audit_outputs(
            out,
            id_to_drive,
            mapping_details,
            old_ids,
            unresolved_old_ids,
            excluded_drives,
            candidates,
            skipped,
            unmapped_label_ids,
            drive_assignment,
            capacities,
            all_candidate_counts,
        )
        print("Mode: audit_only (no images downloaded and no NPZ files written)")
        print(
            "Drive split: "
            + ", ".join(f"{purpose}={capacities[purpose]}" for purpose in PURPOSES)
        )
        print(
            "Target feasibility (maximum before drive split): "
            f"Car={summary['strict_candidates_before_decode']['Car']}, "
            f"Truck={summary['strict_candidates_before_decode']['Truck']}; "
            "requested totals are Car=512, Truck=512 across all partitions.",
            flush=True,
        )
        print(f"Audit evidence written to {out}", flush=True)
        return

    remote = attach_remote_info(base, candidates)
    candidates = [
        Candidate(
            identity=item.identity,
            drive=item.drive,
            category=item.category,
            label=item.label,
            coverage=item.coverage,
            objects=item.objects,
            info=remote[item.identity],
        )
        for item in candidates
    ]
    selections, failures, stats, _drive_class_counts = select_sources(
        base,
        candidates,
        drive_assignment,
        out,
        args.seed,
        args.workers,
        args.max_per_drive_per_class,
        args.max_per_drive_total,
    )
    integrity = assert_integrity(base, selections, drive_assignment, excluded_drives, old_ids)
    summary = write_final_outputs(
        out,
        selections,
        failures,
        stats,
        integrity,
        drive_assignment,
        capacities,
        candidates,
        excluded_drives,
        unresolved_old_ids,
        old_ids,
        skipped,
        all_candidate_counts,
    )
    print_summary(
        "full",
        count_rows(selections),
        capacities,
        integrity,
        stats,
        failures,
    )
    print(f"Outputs written to {out}", flush=True)
    if any(row["gap"] for row in summary["gaps"]):
        print("Count gaps remain because the strict eligible pool is smaller than the requested targets.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--devkit", type=Path, default=DEFAULT_DEVKIT)
    parser.add_argument("--exclude", type=Path, default=DEFAULT_EXCLUDE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-per-drive-per-class", type=int, default=8)
    parser.add_argument("--max-per-drive-total", type=int, default=16)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Audit labels, mapping, exclusions, and drive split without downloading images or writing NPZ files.",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.max_per_drive_per_class < 1 or args.max_per_drive_total < 1:
        parser.error("drive caps must be positive")
    return args


if __name__ == "__main__":
    prepare(parse_args())
