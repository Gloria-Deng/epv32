#!/usr/bin/env python3
"""Render three examples of corrected TrafficNight boxes against the legacy boxes."""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    rows = [row for row in read_csv(OUT / "targets.csv") if row["source"] == "traffic"]
    selected = [rows[0]]
    mismatch = next(row for row in rows if row["photo"] == "DJI_20231101210743_0015_V.JPG")
    if mismatch not in selected:
        selected.append(mismatch)
    for row in rows:
        if row["photo"] not in {item["photo"] for item in selected}:
            selected.append(row)
        if len(selected) == 3:
            break
    review = OUT / "review"
    review.mkdir(exist_ok=True)
    examples = []
    for index, row in enumerate(selected, 1):
        image = Image.open(row["image_path"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        corrected = tuple(float(row[key]) for key in ("left", "top"))
        corrected_box = (*corrected, float(row["left"]) + float(row["width"]),
                         float(row["top"]) + float(row["height"]))
        legacy = tuple(float(row[key]) for key in ("historical_left", "historical_top"))
        legacy_box = (*legacy, float(row["historical_left"]) + float(row["historical_width"]),
                      float(row["historical_top"]) + float(row["historical_height"]))
        draw.rectangle(corrected_box, outline=(0, 255, 0), width=8)
        draw.rectangle(legacy_box, outline=(255, 0, 0), width=8)
        draw.text((corrected_box[0], max(0, corrected_box[1] - 40)), row["target_id"], fill=(0, 255, 0))
        draw.text((legacy_box[0], max(0, legacy_box[1] - 40)), "legacy", fill=(255, 0, 0))
        output = review / f"coordinate_example_{index}.jpg"
        image.save(output, quality=92)
        examples.append(dict(target_id=row["target_id"], photo=row["photo"], image=str(output),
                             corrected_left=row["left"], corrected_top=row["top"],
                             corrected_width=row["width"], corrected_height=row["height"],
                             legacy_left=row["historical_left"], legacy_top=row["historical_top"],
                             legacy_width=row["historical_width"], legacy_height=row["historical_height"],
                             json_annotation_id=row["matched_json_annotation_ids"]))
    with (review / "examples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(examples[0]))
        writer.writeheader()
        writer.writerows(examples)
    print(f"Wrote {len(examples)} coordinate review examples to {review}")


if __name__ == "__main__":
    main()
