#!/usr/bin/env python3
"""Render baseline/gamma candidate panels for the three changed night targets."""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    changes = [row for row in read_csv(HERE / "night_changes.csv")
               if int(row["newly_suitable"]) or int(row["lost_suitable"])]
    frames = {(row["variant"], row["frame_id"]): row for row in read_csv(HERE / "frames.csv")}
    targets = {(row["variant"], row["target_id"]): row for row in read_csv(HERE / "targets.csv")}
    candidates = read_csv(HERE / "candidates.csv")
    source_frames = {row["frame_id"]: row for row in read_csv(BENCH / "road_followup_independent_20261206/frames.csv")}
    review = HERE / "review"
    review.mkdir(exist_ok=True)
    sheet = Image.new("RGB", (1400, 620 * len(changes)), (0, 0, 0))
    for row_index, change in enumerate(changes):
        for variant_index, variant in enumerate(("baseline_076", "gamma_050_076")):
            frame = frames[(variant, change["frame_id"])]
            target = targets[(variant, change["target_id"])]
            image = Image.open(source_frames[change["frame_id"]]["image_path"]).convert("RGB")
            draw = ImageDraw.Draw(image)
            window = tuple(float(frame[key]) for key in ("search_window_left", "search_window_top", "search_window_right", "search_window_bottom"))
            draw.rectangle(window, outline=(0, 255, 255), width=9)
            box = (float(target["corrected_left"]), float(target["corrected_top"]),
                   float(target["corrected_left"]) + float(target["corrected_width"]),
                   float(target["corrected_top"]) + float(target["corrected_height"]))
            draw.rectangle(box, outline=(0, 255, 0), width=9)
            for candidate in candidates:
                if candidate["variant"] != variant or candidate["frame_id"] != change["frame_id"]:
                    continue
                pixel = (float(candidate["left_px"]), float(candidate["top_px"]),
                         float(candidate["left_px"]) + float(candidate["width_px"]),
                         float(candidate["top_px"]) + float(candidate["height_px"]))
                draw.rectangle(pixel, outline=(255, 255, 0), width=3)
            if int(frame["locator_found"]):
                chosen = (float(frame["chosen_left_px"]), float(frame["chosen_top_px"]),
                          float(frame["chosen_left_px"]) + float(frame["chosen_width_px"]),
                          float(frame["chosen_top_px"]) + float(frame["chosen_height_px"]))
                draw.rectangle(chosen, outline=(255, 0, 255), width=9)
            draw.text((20, 20), f"{change['target_id']} {variant}", fill=(255, 255, 255))
            draw.text((20, 55), f"suitable={target['with_suitable_candidate']} score={float(target['raw_vehicle_score_near']):.4f}", fill=(255, 255, 255))
            image.thumbnail((690, 560), Image.Resampling.LANCZOS)
            sheet.paste(image, (variant_index * 700 + (700 - image.width) // 2, row_index * 620 + 45))
    sheet.save(review / "night_changes.jpg", quality=92)
    print(f"Wrote {len(changes)} changed night targets to {review / 'night_changes.jpg'}")


if __name__ == "__main__":
    main()
