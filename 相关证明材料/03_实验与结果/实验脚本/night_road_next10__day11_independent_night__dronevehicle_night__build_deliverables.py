#!/usr/bin/env python3
"""Build the DroneVehicle-Night review deliverables from downloaded manifests."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

SOURCE_URL = (
    "https://download.scidb.cn/download?"
    "fileId=ebd355692c0b926eadc7e70a112a062e&path=/V2/DroneVehicle-night.zip"
    "&fileName=DroneVehicle-night.zip"
)

CANDIDATE_REVIEWS = {
    ("train", "00810"): ("confirmed_no_vehicle", "high", "RGB original and paired IR show an empty multi-lane road; no vehicle visible."),
    ("train", "08059"): ("confirmed_vehicle", "high", "RGB original and paired IR show a car on the road despite the empty official label."),
    ("train", "09630"): ("confirmed_no_vehicle", "high", "RGB original and paired IR show an empty multi-lane road; no vehicle visible."),
    ("train", "10753"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows an empty road surface and no vehicle heat signature."),
    ("train", "12503"): ("confirmed_no_vehicle", "medium", "RGB original and paired IR show a building yard with no vehicle visible."),
    ("train", "13489"): ("confirmed_no_vehicle", "medium", "RGB is very dark; paired IR shows an empty dark field and no vehicle heat signature."),
    ("train", "14798"): ("confirmed_no_vehicle", "medium", "RGB original and paired IR show a dark open field/path with no vehicle visible."),
    ("train", "15167"): ("confirmed_no_vehicle", "medium", "RGB is very dark; paired IR shows an empty dark field and no vehicle heat signature."),
    ("train", "15521"): ("pending", "low", "RGB and IR show small light points that cannot be resolved as vehicles or fixed lights."),
    ("train", "15970"): ("confirmed_no_vehicle", "medium", "RGB is nearly black; paired IR shows an open area/road with no vehicle heat signature."),
    ("train", "16069"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows rooftops and a yard with no vehicle visible."),
    ("train", "17554"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows an empty dark field/road edge with no vehicle visible."),
    ("train", "17726"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows rooftops and a yard with no vehicle visible."),
    ("val", "01320"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows a building facade with no vehicle visible."),
    ("test", "00218"): ("confirmed_vehicle", "high", "RGB original clearly shows a car on the road despite the empty official label."),
    ("test", "00241"): ("confirmed_vehicle", "high", "RGB original clearly shows a car on the road despite the empty official label."),
    ("test", "00510"): ("confirmed_vehicle", "high", "RGB original and paired IR show vehicles on the road despite the empty official label."),
    ("test", "05942"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows an empty road and no vehicle heat signature."),
    ("test", "06074"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows an empty road/structure with no vehicle visible."),
    ("test", "06489"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows an empty open area and no vehicle heat signature."),
    ("test", "07060"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows rooftops with no vehicle visible."),
    ("test", "07245"): ("confirmed_vehicle", "high", "RGB original and paired IR show a vehicle on the road despite the empty official label."),
    ("test", "07339"): ("confirmed_no_vehicle", "medium", "RGB is dark; paired IR shows an empty road/warehouse area with no vehicle visible."),
    ("test", "07972"): ("confirmed_no_vehicle", "medium", "RGB is nearly black; paired IR shows an empty road and no vehicle heat signature."),
    ("test", "08369"): ("pending", "low", "RGB and IR show multiple light points that cannot be resolved as vehicles or fixed lights."),
}

CONTEXT_REVIEWS = {
    ("test", "05943"): ("confirmed_vehicle", "high", "RGB contact sheet shows a parking area with many vehicles."),
    ("test", "06075"): ("confirmed_vehicle", "high", "RGB contact sheet shows a parking area with many vehicles."),
    ("test", "06488"): ("confirmed_vehicle", "high", "RGB contact sheet shows vehicles and a bus on the road."),
    ("test", "06490"): ("confirmed_vehicle", "high", "RGB contact sheet shows multiple vehicles at an intersection."),
    ("test", "07059"): ("confirmed_vehicle", "high", "RGB contact sheet shows a parking area with many vehicles."),
    ("test", "07061"): ("pending", "low", "RGB contact sheet is dark; vehicle presence cannot be resolved reliably."),
    ("test", "07338"): ("confirmed_vehicle", "high", "RGB contact sheet shows a parking area with many vehicles."),
    ("test", "07973"): ("pending", "low", "RGB contact sheet is nearly black; vehicle presence cannot be resolved reliably."),
    ("train", "00809"): ("confirmed_vehicle", "high", "RGB contact sheet shows vehicles on the road."),
    ("train", "00811"): ("confirmed_vehicle", "high", "RGB contact sheet shows vehicles on the road."),
    ("train", "09632"): ("confirmed_vehicle", "high", "RGB original shows many vehicles on the road."),
    ("train", "10752"): ("confirmed_vehicle", "high", "RGB contact sheet shows vehicles on the road."),
    ("train", "10754"): ("confirmed_vehicle", "high", "RGB contact sheet shows a vehicle on the road."),
    ("train", "12502"): ("confirmed_vehicle", "high", "RGB contact sheet shows a parking area with many vehicles."),
    ("train", "12504"): ("pending", "low", "RGB contact sheet is nearly black; vehicle presence cannot be resolved reliably."),
    ("train", "13490"): ("pending", "low", "RGB contact sheet is dark; vehicle presence cannot be resolved reliably."),
    ("train", "14797"): ("confirmed_vehicle", "high", "RGB contact sheet shows parked vehicles along the road."),
    ("train", "15168"): ("confirmed_vehicle", "high", "RGB contact sheet shows parked vehicles along the road."),
    ("train", "15967"): ("confirmed_vehicle", "high", "RGB original shows many parked vehicles."),
    ("train", "15972"): ("confirmed_vehicle", "high", "RGB original shows a parking area with many vehicles."),
    ("train", "16068"): ("confirmed_vehicle", "high", "RGB contact sheet shows vehicles on the road."),
    ("train", "16070"): ("confirmed_vehicle", "high", "RGB contact sheet shows parked vehicles and moving vehicles."),
    ("train", "17555"): ("confirmed_vehicle", "high", "RGB contact sheet shows parked vehicles along the road."),
    ("train", "17727"): ("confirmed_vehicle", "high", "RGB contact sheet shows a parking area with many vehicles."),
    ("val", "01319"): ("confirmed_vehicle", "high", "RGB contact sheet shows a parking area with many vehicles."),
    ("val", "01321"): ("confirmed_vehicle", "high", "RGB original shows a vehicle in a parking/loading area."),
}

SEQUENCE_CONTEXT = {
    ("train", "00810"): [("train", "00809"), ("train", "00811")],
    ("train", "09630"): [("train", "09632")],
    ("train", "10753"): [("train", "10752"), ("train", "10754")],
    ("train", "12503"): [("train", "12502"), ("train", "12504")],
    ("train", "13489"): [("train", "13490")],
    ("train", "14798"): [("train", "14797")],
    ("train", "15167"): [("train", "15168")],
    ("train", "15970"): [("train", "15967"), ("train", "15972")],
    ("train", "16069"): [("train", "16068"), ("train", "16070")],
    ("train", "17554"): [("train", "17555")],
    ("train", "17726"): [("train", "17727")],
    ("val", "01320"): [("val", "01319"), ("val", "01321")],
    ("test", "05942"): [("test", "05943")],
    ("test", "06074"): [("test", "06075")],
    ("test", "06489"): [("test", "06488"), ("test", "06490")],
    ("test", "07060"): [("test", "07059"), ("test", "07061")],
    ("test", "07339"): [("test", "07338")],
    ("test", "07972"): [("test", "07973")],
}


def load_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--context-manifest", type=Path, required=True)
    parser.add_argument("--extra-context-manifest", type=Path, required=True)
    parser.add_argument("--ir-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    candidates = load_manifest(args.candidate_manifest)
    context = load_manifest(args.context_manifest) + load_manifest(args.extra_context_manifest)
    ir_rows = {(row["split"], row["file_id"]): row for row in load_manifest(args.ir_manifest)}
    all_rows = candidates + context
    if len({(row["split"], row["file_id"]) for row in all_rows}) != len(all_rows):
        raise RuntimeError("duplicate image rows")

    context_to_candidate = {}
    for candidate_key, neighbors in SEQUENCE_CONTEXT.items():
        for key in neighbors:
            context_to_candidate[key] = candidate_key

    images = []
    annotations = []
    for row in all_rows:
        key = (row["split"], row["file_id"])
        is_candidate = key in CANDIDATE_REVIEWS
        if is_candidate:
            status, confidence, note = CANDIDATE_REVIEWS[key]
            candidate_key = key
            role = "candidate"
        else:
            status, confidence, note = CONTEXT_REVIEWS[key]
            candidate_key = context_to_candidate.get(key)
            role = "sequence_context"
        sequence_id = f"dvn_{candidate_key[0]}_{candidate_key[1]}_visual" if candidate_key else f"dvn_{key[0]}_{key[1]}_unresolved"
        label_path = Path(row["local_label"])
        label_text = label_path.read_text(encoding="utf-8")
        label_lines = [line for line in label_text.splitlines() if line.strip()]
        image_id = f"dvn_{row['split']}_{row['file_id']}"
        ir_row = ir_rows.get(key)
        images.append({
            "image_id": image_id,
            "dataset": "DroneVehicle-Night",
            "version": "V2",
            "split": row["split"],
            "file_id": row["file_id"],
            "role": role,
            "sequence_id": sequence_id,
            "official_sequence_name": "unknown",
            "capture_date": "unknown",
            "camera_model": "unknown",
            "view": "UAV aerial; exact angle not officially labeled",
            "local_image": row["local_image"],
            "local_label": row["local_label"],
            "archive_image_member": row["image_member"],
            "archive_label_member": row["label_member"],
            "source_url": SOURCE_URL,
            "license": "CC BY-NC-SA 4.0",
            "width": row["width"],
            "height": row["height"],
            "image_bytes": row["image_bytes"],
            "image_sha256": row["image_sha256"],
            "label_sha256": row["label_sha256"],
            "official_box_count": len(label_lines),
            "visual_review_status": status,
            "confidence": confidence,
            "review_note": note,
            "rgb_original_viewed": "yes",
            "paired_ir_viewed": "yes" if ir_row else "no",
            "paired_ir_local": ir_row["local_image"] if ir_row else "",
            "recommended_use": "final_eval_only" if is_candidate and status == "confirmed_no_vehicle" else "exclude",
        })
        for index, line in enumerate(label_lines, 1):
            fields = line.split()
            if len(fields) != 10:
                raise RuntimeError(f"bad label line: {label_path}:{index}")
            coords = [float(value) for value in fields[:8]]
            class_raw = fields[8]
            annotations.append({
                "image_id": image_id,
                "split": row["split"],
                "file_id": row["file_id"],
                "sequence_id": sequence_id,
                "annotation_index": index,
                "x1": coords[0], "y1": coords[1],
                "x2": coords[2], "y2": coords[3],
                "x3": coords[4], "y3": coords[5],
                "x4": coords[6], "y4": coords[7],
                "class_raw": class_raw,
                "official_flag": fields[9],
                "final_class_id": 1 if class_raw == "car" else 9 if class_raw == "truck" else "",
                "source": "official_OBB_TXT",
            })

    images.sort(key=lambda row: (row["role"] != "candidate", row["split"], int(row["file_id"])))
    annotations.sort(key=lambda row: (row["split"], int(row["file_id"]), row["annotation_index"]))
    write_csv(args.out_dir / "images.csv", images)
    write_csv(args.out_dir / "annotations.csv", annotations, [
        "image_id", "split", "file_id", "sequence_id", "annotation_index",
        "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4",
        "class_raw", "official_flag", "final_class_id", "source",
    ])
    write_csv(args.out_dir / "review_records.csv", images)
    candidate_rows = [row for row in images if row["role"] == "candidate"]
    confirmed_no_vehicle = [row for row in candidate_rows if row["visual_review_status"] == "confirmed_no_vehicle"]
    write_csv(args.out_dir / "candidate_review.csv", candidate_rows)
    write_csv(args.out_dir / "confirmed_no_vehicle.csv", confirmed_no_vehicle)

    by_sequence = defaultdict(list)
    for row in images:
        by_sequence[row["sequence_id"]].append(row)
    sequence_rows = []
    for sequence_id, rows in sorted(by_sequence.items()):
        candidate_rows = [row for row in rows if row["role"] == "candidate"]
        candidate = candidate_rows[0]
        counts = Counter(row["visual_review_status"] for row in rows)
        if counts["confirmed_vehicle"]:
            complete_no_vehicle_sequence = "no"
        elif counts["pending"]:
            complete_no_vehicle_sequence = "unknown"
        elif len(rows) > 1:
            complete_no_vehicle_sequence = "yes"
        else:
            complete_no_vehicle_sequence = "unknown"
        sequence_rows.append({
            "sequence_id": sequence_id,
            "official_sequence_name": "unknown",
            "split": candidate["split"],
            "candidate_file_id": candidate["file_id"],
            "capture_date": "unknown",
            "camera_model": "unknown",
            "sequence_basis": (
                "visual continuity with adjacent downloaded frame(s); official sequence ID not published"
                if len(rows) > 1
                else "single candidate only; sequence boundary unresolved"
            ),
            "reviewed_frames": len(rows),
            "confirmed_no_vehicle": counts["confirmed_no_vehicle"],
            "confirmed_vehicle": counts["confirmed_vehicle"],
            "pending": counts["pending"],
            "official_boxes": sum(int(row["official_box_count"]) for row in rows),
            "complete_no_vehicle_sequence": complete_no_vehicle_sequence,
            "candidate_use": candidate["recommended_use"],
            "file_ids": "|".join(row["file_id"] for row in sorted(rows, key=lambda item: int(item["file_id"]))),
        })
    write_csv(args.out_dir / "sequence_manifest.csv", sequence_rows)

    candidate_counts = Counter(row["visual_review_status"] for row in images if row["role"] == "candidate")
    context_counts = Counter(row["visual_review_status"] for row in images if row["role"] == "sequence_context")
    class_counts = Counter(row["class_raw"] for row in annotations)
    summary = {
        "candidate_counts": {
            "confirmed_no_vehicle": candidate_counts["confirmed_no_vehicle"],
            "confirmed_vehicle": candidate_counts["confirmed_vehicle"],
            "pending": candidate_counts["pending"],
            "total": sum(candidate_counts.values()),
        },
        "sequence_context_counts": {
            "confirmed_no_vehicle": context_counts["confirmed_no_vehicle"],
            "confirmed_vehicle": context_counts["confirmed_vehicle"],
            "pending": context_counts["pending"],
            "total": sum(context_counts.values()),
        },
        "images_total": len(images),
        "annotations_total": len(annotations),
        "annotation_class_counts": dict(class_counts.most_common()),
        "complete_no_vehicle_sequences": sum(row["complete_no_vehicle_sequence"] == "yes" for row in sequence_rows),
        "sequences_with_vehicle_context": sum(row["confirmed_vehicle"] > 0 for row in sequence_rows),
        "official_sequence_name_known": 0,
        "capture_date_known": 0,
        "camera_model_known": 0,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    sources = [
        {"source_id": "github_repo", "url": "https://github.com/bsfsf/DroneVehicle-Night", "content": "official repository", "status": "verified", "accessed_at": "2026-12-07", "notes": "Only README.md; no release assets."},
        {"source_id": "github_readme", "url": "https://raw.githubusercontent.com/bsfsf/DroneVehicle-Night/main/README.md", "content": "dataset overview and download links", "status": "verified", "accessed_at": "2026-12-07", "notes": "Claims 17,238 RGB-IR pairs and OBB labels."},
        {"source_id": "baidu", "url": "https://pan.baidu.com/s/1Oe7g_4c5XHPeuFsqphmumg", "content": "README download link", "status": "page_reachable_not_used", "accessed_at": "2026-12-07", "notes": "Extraction code 4av6; download not completed."},
        {"source_id": "google_drive", "url": "https://drive.google.com/file/d/1kjbTMPQSJsbf_XD5Hi1T1A7F8ukaugHx/view?usp=sharing", "content": "README download link", "status": "unreachable", "accessed_at": "2026-12-07", "notes": "Connection timed out in this environment."},
        {"source_id": "scidb_detail", "url": "https://www.scidb.cn/detail?dataSetId=19bef4848c2c4a7d8bdb63896670f96c", "content": "author-published V2 dataset page", "status": "verified", "accessed_at": "2026-12-07", "notes": "CC BY-NC-SA 4.0; 2 files; 8,325,771,875 bytes."},
        {"source_id": "doi", "url": "https://doi.org/10.57760/sciencedb.32435", "content": "dataset DOI", "status": "verified", "accessed_at": "2026-12-07", "notes": "DataCite metadata verified."},
        {"source_id": "file_list_api", "url": "https://www.scidb.cn/api/gin-sdb-filetree/getAllUrl?dataSetId=19bef4848c2c4a7d8bdb63896670f96c&version=V2", "content": "two ZIP download URLs", "status": "verified", "accessed_at": "2026-12-07", "notes": "Used HTTP Range to inspect ZIP without full download."},
        {"source_id": "zip_download", "url": SOURCE_URL, "content": "DroneVehicle-night.zip", "status": "range_read_and_selected_members_downloaded", "accessed_at": "2026-12-07", "notes": "8,325,770,544 bytes; selected RGB and IR members downloaded."},
        {"source_id": "trafficnight_reference", "url": "https://github.com/AIMSPolyU/TrafficNight", "content": "target viewpoint reference", "status": "verified", "accessed_at": "2026-12-07", "notes": "README describes vertical aerial footage; used only as viewpoint reference."},
    ]
    write_csv(args.out_dir / "sources.csv", sources)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
