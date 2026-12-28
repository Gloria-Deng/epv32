#!/usr/bin/env python3
"""Download selected DroneVehicle-Night RGB images and labels from the remote ZIP."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import zlib
from pathlib import Path

from PIL import Image

from remote_zip import open_remote_zip


def read_scan(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def select_rows(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    selected = []
    if args.ids:
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        selected = []
        found = set()
        for row in rows:
            keys = {row["file_id"], f"{row['split']}:{row['file_id']}"}
            matched = keys & wanted
            if matched:
                selected.append(row)
                found.update(matched)
        missing = wanted - found
        if missing:
            raise RuntimeError(f"IDs not found: {sorted(missing)}")
    else:
        for split in ("train", "val", "test"):
            if args.split and split != args.split:
                continue
            candidates = [row for row in rows if row["split"] == split and int(row["annotation_count"]) == 0]
            if args.all_empty:
                chosen = candidates
            else:
                chosen = candidates[: args.empty_limit]
            selected.extend(chosen)
    return sorted(selected, key=lambda row: (row["split"], int(row["file_id"])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ids", help="comma-separated numeric file IDs")
    parser.add_argument("--ids-file", type=Path, help="text file with one numeric file ID per line")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--empty-limit", type=int, default=20, help="empty labels per split when --ids is absent")
    parser.add_argument("--all-empty", action="store_true")
    parser.add_argument("--ir", action="store_true", help="download paired infrared image instead of RGB")
    parser.add_argument("--manifest-out", type=Path)
    args = parser.parse_args()

    if args.ids_file:
        args.ids = ",".join(line.strip() for line in args.ids_file.read_text(encoding="utf-8").splitlines() if line.strip())
    rows = select_rows(read_scan(args.scan_csv), args)
    if not rows:
        raise RuntimeError("no rows selected")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    started = time.time()
    with open_remote_zip() as archive:
        for index, row in enumerate(rows, 1):
            file_id = row["file_id"]
            split = row["split"]
            image_member = row["image_member"]
            expected_crc = int(row["image_crc32"], 16)
            if args.ir:
                ir_dirs = {"train": "trainimgr", "val": "valimgr", "test": "testimgr"}
                image_member = f"DroneVehicle-night/ir/img/{ir_dirs[split]}/{file_id}.jpg"
                ir_info = archive.getinfo(image_member)
                expected_crc = ir_info.CRC
            image_data = archive.read(image_member)
            label_data = archive.read(row["label_member"])
            if zlib.crc32(image_data) & 0xFFFFFFFF != expected_crc:
                raise RuntimeError(f"CRC mismatch: {image_member}")
            image_path = args.out_dir / split / f"{file_id}.jpg"
            label_path = args.out_dir / split / f"{file_id}.txt"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(image_data)
            label_path.write_bytes(label_data)
            with Image.open(image_path) as image:
                width, height = image.size
                exif = dict(image.getexif())
            manifest.append({
                **row,
                "image_member": image_member,
                "local_image": str(image_path),
                "local_label": str(label_path),
                "image_bytes": len(image_data),
                "image_sha256": hashlib.sha256(image_data).hexdigest(),
                "width": width,
                "height": height,
                "exif_json": json.dumps(exif, ensure_ascii=False, default=str),
            })
            print(f"{index}/{len(rows)} {split}/{file_id} {len(image_data)} bytes", flush=True)

    manifest_path = args.manifest_out or args.out_dir / "download_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(json.dumps({
        "selected": len(rows),
        "elapsed_seconds": round(time.time() - started, 2),
        "manifest": str(manifest_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
