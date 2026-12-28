#!/usr/bin/env python3
"""Generate UAVDT sequence counts directly from the per-vehicle official annotations."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    images = read_csv(HERE / "uavdt_images.csv")
    annotations = read_csv(HERE / "uavdt_annotations.csv")
    by_photo = Counter(row["photo"] for row in annotations)
    rows = []
    for sequence in dict.fromkeys(row["sequence"] for row in images):
        selected = [row for row in images if row["sequence"] == sequence]
        rows.append({
            "sequence": sequence,
            "photos": "、".join(row["photo"] for row in selected),
            "camera": "、".join(dict.fromkeys(row["camera"] for row in selected)),
            "vehicle_boxes": sum(by_photo[row["photo"]] for row in selected),
        })
    with (HERE / "uavdt_sequence_counts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| 序列 | 照片 | 相机 | 车辆框 |", "|---|---|---|---:|"]
    lines += [f"| {row['sequence']} | {row['photos']} | {row['camera']} | {row['vehicle_boxes']} |" for row in rows]
    (HERE / "uavdt_counts_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
