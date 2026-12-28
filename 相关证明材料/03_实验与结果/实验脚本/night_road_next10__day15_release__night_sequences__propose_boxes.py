#!/usr/bin/env python3
"""Run the existing RoadPreparation locator and render review overlays.

The locator output is a review aid only. It is never copied into annotations
without a separate manual decision in manual_annotations.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]
ROOT = WORKSPACE / "01_项目源库_整合版"
sys.path.insert(0, str(ROOT / "tools"))
from road_preparation import RoadPreparation

LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    with (HERE / "frames_candidate.csv").open(encoding="utf-8-sig", newline="") as stream:
        frames = list(csv.DictReader(stream))
    out = HERE / "review_with_candidates"
    out.mkdir(exist_ok=True)
    preparation = RoadPreparation("aerial", locator_model=LOCATOR)
    proposals, receipts, tiles = [], [], []
    for frame in frames:
        path = WORKSPACE / frame["local_image"]
        with path.open("rb") as stream:
            preparation.prepare(stream, 12)
        selection = preparation.last_selection
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        for index, (box, confidence) in enumerate(zip(selection["candidate_pixels"],
                                                       selection["candidate_confidence"], strict=True)):
            x, y, width, height = box
            draw.rectangle((x, y, x + width, y + height), outline=(255, 220, 0), width=2)
            draw.text((x, max(0, y - 14)), f"P{index}:{confidence:.2f}", fill=(255, 220, 0))
            proposals.append({"image_id": frame["image_id"], "candidate_index": index,
                              "left": x, "top": y, "width": width, "height": height,
                              "confidence": confidence, "role": "locator_review_aid_only"})
        chosen = selection["chosen_pixels"]
        if selection["found"]:
            x, y, width, height = chosen
            draw.rectangle((x, y, x + width, y + height), outline=(0, 255, 255), width=3)
        image.save(out / f"{frame['image_id']}_locator.jpg", quality=95)
        tile = Image.new("RGB", (400, 245), "white")
        tile.paste(ImageOps.contain(image, (400, 225)), (0, 0))
        ImageDraw.Draw(tile).text((4, 228), f"{frame['image_id']} {frame['road_use']} located={int(selection['found'])}", fill="black")
        tiles.append((tile, frame["image_id"]))
        receipts.append({"image_id": frame["image_id"], "locator_found": selection["found"],
                         "chosen_pixels": chosen, "candidate_count": len(selection["candidate_pixels"]),
                         "candidate_confidence": selection["candidate_confidence"],
                         "locator_sha256": __import__("hashlib").sha256(LOCATOR.read_bytes()).hexdigest(),
                         "is_ground_truth": False})
        print(frame["image_id"], len(selection["candidate_pixels"]), flush=True)
    write_csv(HERE / "locator_candidates.csv", proposals)
    (HERE / "locator_receipts.json").write_text(json.dumps(receipts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = 4
    sheet = Image.new("RGB", (columns * 400, ((len(tiles) + columns - 1) // columns) * 245), "#dddddd")
    for index, (tile, _) in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * 400, (index // columns) * 245))
    sheet.save(HERE / "review_with_candidates" / "all_candidates.jpg", quality=94)


if __name__ == "__main__":
    main()
