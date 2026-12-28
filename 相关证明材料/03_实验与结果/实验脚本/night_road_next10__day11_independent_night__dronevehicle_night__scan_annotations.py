#!/usr/bin/env python3
"""Scan every RGB OBB label in the remote official ZIP without downloading images."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from remote_zip import open_remote_zip

SPLITS = {
    "train": ("train_img", "train_labelTxt"),
    "val": ("val_img", "val_labelTxt"),
    "test": ("test_img", "test_labelTxt"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path)
    args = parser.parse_args()

    rows = []
    class_counts = Counter()
    split_counts = Counter()
    started = time.time()
    with open_remote_zip() as archive:
        infos = {info.filename: info for info in archive.infolist()}
        for split, (image_dir, label_dir) in SPLITS.items():
            label_prefix = f"DroneVehicle-night/rgb/label/{label_dir}/"
            label_names = sorted(name for name in infos if name.startswith(label_prefix) and name.endswith(".txt"))
            for index, name in enumerate(label_names, 1):
                data = archive.read(name)
                text = data.decode("utf-8")
                lines = [line for line in text.splitlines() if line.strip()]
                classes = []
                bad_lines = 0
                for line in lines:
                    fields = line.split()
                    if len(fields) != 10:
                        bad_lines += 1
                        continue
                    classes.append(fields[8])
                class_counts.update(classes)
                file_id = Path(name).stem
                image_name = f"DroneVehicle-night/rgb/image/{image_dir}/{file_id}.jpg"
                if image_name not in infos:
                    raise RuntimeError(f"missing paired image: {image_name}")
                rows.append({
                    "split": split,
                    "file_id": file_id,
                    "image_member": image_name,
                    "label_member": name,
                    "annotation_count": len(lines),
                    "bad_line_count": bad_lines,
                    "classes": "|".join(sorted(set(classes))),
                    "label_bytes": len(data),
                    "label_sha256": hashlib.sha256(data).hexdigest(),
                    "image_compressed_bytes": infos[image_name].compress_size,
                    "image_uncompressed_bytes": infos[image_name].file_size,
                    "image_crc32": f"{infos[image_name].CRC:08x}",
                })
                split_counts[(split, "empty" if not lines else "nonempty")] += 1
                if index % 2000 == 0:
                    print(f"{split}: {index}/{len(label_names)}", flush=True)

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "rows": len(rows),
        "elapsed_seconds": round(time.time() - started, 2),
        "class_counts": dict(class_counts.most_common()),
        "split_counts": {f"{k[0]}_{k[1]}": v for k, v in sorted(split_counts.items())},
        "empty_labels": sum(row["annotation_count"] == 0 for row in rows),
        "nonempty_labels": sum(row["annotation_count"] > 0 for row in rows),
        "bad_lines": sum(row["bad_line_count"] for row in rows),
        "empty_ids_by_split": {
            split: [row["file_id"] for row in rows if row["split"] == split and row["annotation_count"] == 0]
            for split in SPLITS
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.summary_out:
        args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
