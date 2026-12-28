#!/usr/bin/env python3
"""Write the source and historical-usage audit for the day-12 data task."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    candidates = read_csv(HERE / "candidate_manifest.csv")
    candidate_photos = {row["photo"] for row in candidates}
    candidate_groups = {row["sequence"] for row in candidates}

    history_files = {
        "bdd_train_1040": BENCH / "image_domain_train_20261205/partitions.csv",
        "bdd_fresh_93": BENCH / "image_vehicle_latency_20261205/fresh_bdd_photos.csv",
        "bdd_road_views_233": BENCH / "image_road_views_20261205/dashcam/photos.csv",
        "bdd_day11_58": BENCH / "night_road_next10/day11_independent_night/images.csv",
    }
    overlaps = []
    for name, path in history_files.items():
        rows = read_csv(path)
        photos = {row.get("photo", "") for row in rows}
        groups = {row.get("group", row.get("sequence", "")) for row in rows}
        overlaps.append({
            "historical_manifest": name,
            "path": path.relative_to(ROOT).as_posix(),
            "rows": len(rows),
            "candidate_photo_overlap": len(candidate_photos & photos),
            "candidate_uuid_prefix_overlap": len(candidate_groups & groups),
        })
    write_csv(HERE / "bdd_history_overlap.csv", overlaps)

    source_rows = [
        {
            "source": "MIO-TCD", "view": "fixed roadside camera", "local_raw": "G:/.../mio-official.tar; 110,000 train images",
            "night_evidence": "No time-of-day field; EXIF/comment/XMP empty", "historical_use": "1,080 selected photos: 864 train, 108 dev, 108 holdout; separate 156 fixed-camera photos used in resolution-router study",
            "unused_local": "108,920 archive photos not selected; sequence/camera/date unknown", "public_source": "https://tcd.miovision.com/challenge/dataset.html",
            "access_result": "Local official tar available", "new_sequence_conclusion": "Not confirmable; no reliable video/trip/date metadata",
            "no_vehicle_conclusion": "Current 1,080 are positive crops; unused archive photos are not confirmed negatives", "selected_new_images": 0,
            "gap": "Night metadata and capture-sequence identity",
        },
        {
            "source": "TrafficNight", "view": "aerial roadside", "local_raw": "E:/codexproject/epv32_night_vehicle_20261205/traffic/photos",
            "night_evidence": "Dataset is night; filenames contain capture date/time", "historical_use": "274 photos across all 7 dates; 96 train, 44 dev, 133 holdout, 1 same-training-date unassigned",
            "unused_local": "1 unassigned photo from 2023-10-29 training date", "public_source": "https://github.com/AIMSPolyU/TrafficNight",
            "access_result": "Local photos and complete JSON available", "new_sequence_conclusion": "0 new dates/sequences; unassigned photo is not independent",
            "no_vehicle_conclusion": "0; all 274 JSON files contain vehicle shapes", "selected_new_images": 0,
            "gap": "New capture date or sequence",
        },
        {
            "source": "BDD100K 100K", "view": "dashcam", "local_raw": "1,665 local images, all historically used; public 100K ZIP available by HTTP Range",
            "night_evidence": "Official per-image attributes timeofday=night", "historical_use": "1,040 train + 240 dev from official train; 292 val holdout; 93 fresh val; 233 road-view images are within prior val use; day11 58 val candidates",
            "unused_local": "No unreferenced local BDD image established", "public_source": "http://128.32.162.150/bdd100k/bdd100k_images_100k.zip",
            "access_result": "Labels local; selected train images read from public ZIP into review sheets only", "new_sequence_conclusion": "36 selected images and UUID prefixes are absent from scanned historical manifests; official video/drive mapping not established",
            "no_vehicle_conclusion": "24 official empty-vehicle-label candidates selected for visual review; pending is not confirmed", "selected_new_images": len(candidates),
            "gap": "Official video/drive identity and completed visual review; no confirmed independent sequence yet",
        },
        {
            "source": "UAVDT benchmark M test", "view": "aerial bird/side/front", "local_raw": "302 cached frames; official attributes and GT archives local",
            "night_evidence": "Official attribute light=night", "historical_use": "All 5 official night groups referenced: M0203, M0205, M1001, M1007, M1101; 169 board photos and 93 night boxes",
            "unused_local": "11 cached frames unreferenced, but their groups are already used", "public_source": "https://sites.google.com/view/daweidu/projects/uavdt",
            "access_result": "Official GT/attributes local; image mirror previously usable", "new_sequence_conclusion": "0 new official night groups",
            "no_vehicle_conclusion": "No explicit empty-frame annotation found; missing GT rows are not treated as empty labels", "selected_new_images": 0,
            "gap": "New night group and explicit no-vehicle evidence",
        },
        {
            "source": "DroneVehicle-Night V2", "view": "aerial", "local_raw": "51 RGB candidates/context frames local; full V2 ZIP accessible by HTTP Range",
            "night_evidence": "Dedicated night dataset", "historical_use": "All 25 official empty-label candidates reviewed: 18 no-vehicle final, 5 vehicle, 2 pending; 26 context frames",
            "unused_local": "No unreviewed empty-label candidate remains", "public_source": "https://doi.org/10.57760/sciencedb.32435",
            "access_result": "Full 17,238 RGB labels scanned; all 25 empty labels accounted for", "new_sequence_conclusion": "Official sequence names not published; new positive frames cannot be proven independent of earlier DroneVehicle RGB captures",
            "no_vehicle_conclusion": "No new empty-label candidate; existing 18 remain review group", "selected_new_images": 0,
            "gap": "New empty-label sequence and official capture identity",
        },
        {
            "source": "VisDrone2019", "view": "aerial", "local_raw": "DET train/val/test-dev ZIPs local; 38 MOT night/day cache frames",
            "night_evidence": "DET has no time field; two MOT segments used as night context", "historical_use": "713 train + 140 dev; 295 road-view board photos; 39 daylight night-study boxes; MOT groups already referenced",
            "unused_local": "2 cached MOT frames unreferenced but same used groups; 7,481 unused DET images lack time metadata", "public_source": "https://github.com/VisDrone/VisDrone-Dataset",
            "access_result": "Local DET archives available", "new_sequence_conclusion": "No new local night sequence; unused DET images cannot be confirmed night",
            "no_vehicle_conclusion": "No explicit empty-label night candidate established", "selected_new_images": 0,
            "gap": "Night metadata and new sequence",
        },
        {
            "source": "Iraq UAV road vehicles", "view": "aerial", "local_raw": "G:/.../iraq_vehicle_voc.zip; 2,160 JPEG/XML pairs",
            "night_evidence": "No official time-of-day field; visual darkness alone is not capture-time proof", "historical_use": "193 archive images referenced; 25 multi-frame groups used; 68 main board photos plus truck subsets and 51 night boxes",
            "unused_local": "Many singleton vehicle crops; dark multi-frame groups are already used", "public_source": "https://zenodo.org/records/7401615",
            "access_result": "Local V2 no-augmentation VOC archive available", "new_sequence_conclusion": "No unused dark multi-frame capture group established",
            "no_vehicle_conclusion": "VOC selection is vehicle-positive; no confirmed empty annotation", "selected_new_images": 0,
            "gap": "Capture time/sequence metadata and negative evidence",
        },
        {
            "source": "A2D2", "view": "dashcam", "local_raw": "329 local images", "night_evidence": "No reliable night field in current material",
            "historical_use": "All 18 annotatable 2018 sequences used", "unused_local": "No new 2018 sequence", "public_source": "https://a2d2-dataset.github.io/",
            "access_result": "Local audited", "new_sequence_conclusion": "0", "no_vehicle_conclusion": "Not established", "selected_new_images": 0, "gap": "New night sequence"},
        {
            "source": "FishEye8K", "view": "fixed fisheye camera", "local_raw": "186 training-camera PNGs local", "night_evidence": "Camera/time metadata available",
            "historical_use": "All local training-camera images used; 105 test photos used in road-view board study", "unused_local": "camera12 has 30 images, all afternoon", "public_source": "https://github.com/MoyoG/FishEye8K",
            "access_result": "Local metadata audited", "new_sequence_conclusion": "0 new night camera group", "no_vehicle_conclusion": "Not established", "selected_new_images": 0, "gap": "Night camera group"},
        {
            "source": "KITTI", "view": "dashcam", "local_raw": "110 cached images", "night_evidence": "No time-of-day field",
            "historical_use": "105 images entered splits; 5 cached images have no object row", "unused_local": "5 unlabelled cache images", "public_source": "https://www.cvlibs.net/datasets/kitti/",
            "access_result": "Local cache audited", "new_sequence_conclusion": "Not confirmable", "no_vehicle_conclusion": "Missing object rows are not empty annotations", "selected_new_images": 0, "gap": "Night and sequence evidence"},
        {
            "source": "IRUVD / AAU / Tallinn / NICO++ / VOD / UAV-OBB", "view": "mixed road and aerial", "local_raw": "Existing study assets",
            "night_evidence": "Not established as new night road sources", "historical_use": "Used in earlier training, development, locator, or board studies", "unused_local": "No audited new night group", "public_source": "See source-study READMEs",
            "access_result": "Historical references scanned", "new_sequence_conclusion": "0 confirmed", "no_vehicle_conclusion": "Not established", "selected_new_images": 0, "gap": "Night-specific audit"},
    ]
    write_csv(HERE / "source_audit.csv", source_rows)

    usage_rows = [
        {"collection": "Day1 MIO", "role": "training", "photos": 864, "targets_or_boxes": 864, "evidence": "night_road_next10/day1_data_split/frames.csv"},
        {"collection": "Day1 MIO", "role": "development", "photos": 108, "targets_or_boxes": 108, "evidence": "night_road_next10/day1_data_split/frames.csv"},
        {"collection": "Day1 MIO", "role": "historical_reference", "photos": 108, "targets_or_boxes": 108, "evidence": "night_road_next10/day1_data_split/frames.csv"},
        {"collection": "Day1 TrafficNight", "role": "training", "photos": 96, "targets_or_boxes": 138, "evidence": "night_road_next10/day1_data_split/frames.csv"},
        {"collection": "Day1 TrafficNight", "role": "development", "photos": 44, "targets_or_boxes": 74, "evidence": "night_road_next10/day1_data_split/frames.csv"},
        {"collection": "Day1 TrafficNight", "role": "historical_reference", "photos": 133, "targets_or_boxes": 225, "evidence": "night_road_next10/day1_data_split/frames.csv"},
        {"collection": "Day1 TrafficNight", "role": "unused_same_training_date", "photos": 1, "targets_or_boxes": 0, "evidence": "night_road_next10/day1_data_split/frames.csv"},
        {"collection": "road333", "role": "historical_reference", "photos": 241, "targets_or_boxes": 333, "evidence": "road333_attribution/road333_index.csv"},
        {"collection": "independent182", "role": "historical_reference", "photos": 152, "targets_or_boxes": 182, "evidence": "road_followup_independent_20261206/frames.csv"},
        {"collection": "BDD100K domain train", "role": "training", "photos": 1040, "targets_or_boxes": 1040, "evidence": "image_domain_train_20261205/partitions.csv"},
        {"collection": "BDD100K domain dev", "role": "development", "photos": 240, "targets_or_boxes": 240, "evidence": "image_domain_train_20261205/partitions.csv"},
        {"collection": "BDD100K held", "role": "historical_board", "photos": 292, "targets_or_boxes": 292, "evidence": "image_vehicle_eval_groups_20261205/README.md"},
        {"collection": "BDD100K fresh", "role": "historical_board", "photos": 93, "targets_or_boxes": 93, "evidence": "image_vehicle_latency_20261205/fresh_bdd_photos.csv"},
        {"collection": "BDD100K road views", "role": "historical_board", "photos": 233, "targets_or_boxes": 233, "evidence": "image_road_views_20261205/dashcam/photos.csv"},
        {"collection": "BDD100K day11 candidates", "role": "review_group", "photos": 58, "targets_or_boxes": 3, "evidence": "night_road_next10/day11_independent_night/images.csv"},
        {"collection": "BDD100K day11 final", "role": "retained_final_review", "photos": 15, "targets_or_boxes": 0, "evidence": "night_road_next10/day11_independent_night/final_labels.csv"},
        {"collection": "UAVDT day11 final", "role": "retained_final_review", "photos": 5, "targets_or_boxes": 50, "evidence": "night_road_next10/day11_independent_night/uavdt_images.csv"},
        {"collection": "DroneVehicle-Night day11 final", "role": "retained_final_review", "photos": 18, "targets_or_boxes": 0, "evidence": "night_road_next10/day11_independent_night/dronevehicle_night/confirmed_no_vehicle.csv"},
        {"collection": "Night acceleration", "role": "board_per_vehicle", "photos": 523, "targets_or_boxes": 624, "evidence": "image_night_acceleration_20261205/per_vehicle.csv"},
        {"collection": "Night acceleration", "role": "board_raw_timing", "photos": 54, "targets_or_boxes": 108, "evidence": "image_night_acceleration_20261205/raw_timing.csv"},
        {"collection": "VisDrone road views", "role": "historical_board", "photos": 295, "targets_or_boxes": 295, "evidence": "image_road_views_20261205/README.md"},
        {"collection": "A2D2", "role": "historical_board", "photos": 329, "targets_or_boxes": 329, "evidence": "image_balanced_training_20261205/README.md"},
    ]
    write_csv(HERE / "history_usage.csv", usage_rows)

    acceleration = read_csv(BENCH / "image_night_acceleration_20261205/per_vehicle.csv")
    acceleration_counts = Counter(row["source"] for row in acceleration)
    summary = {
        "candidate_images": len(candidates),
        "candidate_uuid_groups": len(candidate_groups),
        "candidate_no_vehicle_label_images": sum(row["candidate_kind"] == "no_vehicle_candidate" for row in candidates),
        "candidate_positive_images": sum(row["candidate_kind"] == "vehicle_positive" for row in candidates),
        "candidate_positive_trucks": sum(int(row["truck_count"] or 0) for row in candidates),
        "confirmed_new_independent_capture_sequences": 0,
        "confirmed_new_independent_no_vehicle_images": 0,
        "visually_confirmed_no_vehicle_images": 23,
        "retained_review_images": 38,
        "bdd_history_overlap": overlaps,
        "night_acceleration_per_vehicle_by_source": dict(acceleration_counts),
        "night_acceleration_unique_photos": len({row["photo"] for row in acceleration}),
        "scope_note": "All project results CSV/JSON/MD/TXT were scanned for BDD UUIDs and UAVDT M#### references. Explicit training/dev/holdout/board manifests were also counted. BDD UUID prefixes are not official drive IDs.",
    }
    (HERE / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
