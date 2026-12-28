#!/usr/bin/env python3
"""Summarize night losses and render representative target reviews."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows):
    return dict(
        targets=len(rows),
        with_suitable_candidate=sum(float(row["corrected_best_candidate_iou"]) >= 0.5 for row in rows),
        selected=sum(int(row["corrected_selected"]) for row in rows),
        selected_and_correct=sum(int(row["corrected_selected_and_correct"]) for row in rows),
        raw_vehicle_score_median=float(np.median([float(row["corrected_raw_vehicle_score_near"]) for row in rows])) if rows else 0.,
        scaled_short_side_median=float(np.median([float(row["corrected_scaled_full_short_px"]) for row in rows])) if rows else 0.,
        first_loss=json.dumps(dict(Counter(row["corrected_first_loss_stage"] for row in rows)), ensure_ascii=False, sort_keys=True))


def group_rows(rows, fields):
    output = []
    keys = sorted({tuple(row[field] for field in fields) for row in rows})
    for key in keys:
        selected = [row for row in rows if tuple(row[field] for field in fields) == key]
        item = dict(zip(fields, key))
        item.update(metrics(selected))
        output.append(item)
    return output


def main():
    targets = read_csv(HERE / "targets.csv")
    frames = read_csv(HERE / "frames.csv")
    candidates = read_csv(HERE / "candidates.csv")
    night = [row for row in targets if row["source"] == "traffic"]
    write_csv(HERE / "night_by_brightness.csv", group_rows(night, ["corrected_brightness_bin"]))
    write_csv(HERE / "night_by_short_side.csv", group_rows(night, ["corrected_short_side_bin"]))
    write_csv(HERE / "night_by_date.csv", group_rows(night, ["date"]))
    write_csv(HERE / "night_by_class.csv", group_rows(night, ["class_name"]))
    write_csv(HERE / "mio_by_first_loss.csv", group_rows([row for row in targets if row["source"] == "mio"], ["legacy_first_loss_stage"]))
    frame_groups = []
    for source in ("mio", "traffic"):
        for date in sorted({row["date"] for row in frames if row["source"] == source}):
            rows = [row for row in frames if row["source"] == source and row["date"] == date]
            frame_groups.append(dict(
                source=source, date=date, frames=len(rows), candidates=sum(int(row["candidate_count"]) for row in rows),
                unmatched_candidates_legacy=sum(int(row["unmatched_candidates_legacy_annotations"]) for row in rows),
                unmatched_candidates_full=sum(int(row["unmatched_candidates_full_annotations"]) for row in rows),
                frames_with_overlapping_candidates=sum(int(row["candidate_overlap_pairs_ge_050"]) > 0 for row in rows)))
    write_csv(HERE / "frame_error_counts.csv", frame_groups)

    samples = []
    def add(rows, reason, limit):
        for row in rows[:limit]:
            if row["target_id"] not in {item[1]["target_id"] for item in samples}:
                samples.append((reason, row))
    add(sorted([row for row in night if not int(row["corrected_selected"])],
               key=lambda row: float(row["corrected_raw_vehicle_score_near"]), reverse=True), "closest_raw_vehicle_score", 3)
    add(sorted([row for row in night if row["corrected_first_loss_stage"] in {"no_anchor_iou_050", "outside_search_area"}],
               key=lambda row: float(row["corrected_scaled_full_short_px"])), "earliest_no_anchor", 3)
    add(sorted([row for row in night if row["corrected_first_loss_stage"] == "candidate_below_crop_threshold"],
               key=lambda row: float(row["corrected_suitable_candidate_max_confidence"]), reverse=True), "candidate_below_020", 2)
    add([row for row in night if int(row["corrected_selected"]) and not int(row["corrected_selected_and_correct"])],
        "selected_but_classification_wrong", 2)

    sample_rows = []
    for reason, row in samples:
        sample_rows.append(dict(
            selection_reason=reason, target_id=row["target_id"], frame_id=row["frame_id"], photo=row["photo"],
            class_name=row["class_name"], corrected_first_loss_stage=row["corrected_first_loss_stage"],
            corrected_raw_vehicle_score_near=row["corrected_raw_vehicle_score_near"],
            corrected_scaled_full_short_px=row["corrected_scaled_full_short_px"],
            corrected_suitable_candidate_max_confidence=row["corrected_suitable_candidate_max_confidence"],
            corrected_selected=row["corrected_selected"], prediction=row["prediction"], predicted_class_name=row["predicted_class_name"]))
    write_csv(HERE / "review_samples.csv", sample_rows)

    review = HERE / "review"
    review.mkdir(exist_ok=True)
    frame_by_id = {row["frame_id"]: row for row in frames}
    source_frame_by_id = {row["frame_id"]: row for row in read_csv(BENCH / "road_followup_independent_20261206/frames.csv")}
    candidates_by_frame = defaultdict(list)
    for row in candidates:
        candidates_by_frame[row["frame_id"]].append(row)
    thumbs = []
    for index, (reason, row) in enumerate(samples, 1):
        frame = frame_by_id[row["frame_id"]]
        image = Image.open(source_frame_by_id[row["frame_id"]]["image_path"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        window = tuple(float(frame[key]) for key in ("search_window_left", "search_window_top", "search_window_right", "search_window_bottom"))
        draw.rectangle(window, outline=(0, 255, 255), width=10)
        corrected = (float(row["corrected_left"]), float(row["corrected_top"]),
                     float(row["corrected_left"]) + float(row["corrected_width"]),
                     float(row["corrected_top"]) + float(row["corrected_height"]))
        draw.rectangle(corrected, outline=(0, 255, 0), width=10)
        legacy = (float(row["legacy_pixel_left"]), float(row["legacy_pixel_top"]),
                  float(row["legacy_pixel_left"]) + float(row["legacy_pixel_width"]),
                  float(row["legacy_pixel_top"]) + float(row["legacy_pixel_height"]))
        draw.rectangle(legacy, outline=(255, 0, 0), width=6)
        for candidate in candidates_by_frame[row["frame_id"]]:
            box = (float(candidate["left_px"]), float(candidate["top_px"]),
                   float(candidate["left_px"]) + float(candidate["width_px"]),
                   float(candidate["top_px"]) + float(candidate["height_px"]))
            draw.rectangle(box, outline=(255, 255, 0), width=3)
        chosen = (float(frame["chosen_left_px"]), float(frame["chosen_top_px"]),
                  float(frame["chosen_left_px"]) + float(frame["chosen_width_px"]),
                  float(frame["chosen_top_px"]) + float(frame["chosen_height_px"]))
        if int(frame["locator_found"]):
            draw.rectangle(chosen, outline=(255, 0, 255), width=10)
        draw.text((20, 20), f"{row['target_id']} {reason}", fill=(255, 255, 255))
        draw.text((20, 60), f"stage={row['corrected_first_loss_stage']} score={float(row['corrected_raw_vehicle_score_near']):.4f}", fill=(255, 255, 255))
        image.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
        output = review / f"sample_{index:02d}.jpg"
        image.save(output, quality=90)
        thumbs.append((image.copy(), f"{index:02d} {row['target_id']} {reason}"))

    if thumbs:
        cell_w, cell_h = 700, 560
        sheet = Image.new("RGB", (cell_w * 2, cell_h * ((len(thumbs) + 1) // 2)), (0, 0, 0))
        for index, (image, label) in enumerate(thumbs):
            image.thumbnail((cell_w - 10, cell_h - 30), Image.Resampling.LANCZOS)
            x = (index % 2) * cell_w + (cell_w - image.width) // 2
            y = (index // 2) * cell_h + 25
            sheet.paste(image, (x, y))
            ImageDraw.Draw(sheet).text(((index % 2) * cell_w + 10, (index // 2) * cell_h + 5), label, fill=(255, 255, 255))
        sheet.save(review / "contact_sheet.jpg", quality=90)
    print(f"Wrote {len(sample_rows)} review samples and {len(frame_groups)} frame-error groups")


if __name__ == "__main__":
    main()
