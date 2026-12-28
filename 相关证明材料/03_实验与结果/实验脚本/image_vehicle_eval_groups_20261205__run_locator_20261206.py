#!/usr/bin/env python3
"""Run the actual YOLOX road locator over the held-out evaluation photos and record
what the deployed entry would really receive: empty frames, misplaced boxes, and
boxes captured by a neighbouring vehicle (confusable types).

Read-only: no thresholds are tuned, no model weights change."""
from __future__ import annotations

import argparse
import csv
import sys
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
import os
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205")]
STUDY = ROOT / "03_实验与结果/results/bench/image_vehicle_eval_groups_20261205"
TRUCK_SPLIT = ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205/traffic_splits.csv"
MIO_SPLIT = ROOT / "03_实验与结果/results/bench/image_truck_diverse_20261205/mio_splits.csv"
TRAFFIC_ROOT = Path("E:/codexproject/epv32_night_vehicle_20261205/traffic")
MIO_TAR = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"
LOCATOR_MODEL = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def iou(a, b) -> float:
    ax0, ay0 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax1, ay1 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx1, by1 = b[0] + b[2] / 2, b[1] + b[3] / 2
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    from aerial_crop import AERIAL_CONFIDENCE, AERIAL_EXTENT, centered_detection
    from reference_locator import ReferenceLocator
    from vehicle_locator import decoded_rgb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framing", choices=("aerial", "full"), default="aerial")
    args = parser.parse_args()
    prefix = "aerial_locator" if args.framing == "aerial" else "locator_run_20261206"
    locator = ReferenceLocator(LOCATOR_MODEL, optimized=True, threads=6)

    traffic_rows = read_csv(TRUCK_SPLIT)
    traffic_photos: dict[str, dict] = {}
    for row in read_csv(TRAFFIC_ROOT / "photos.csv"):
        key = (row["group"], row["frame"], row["photo"], row["target"], row["label"])
        traffic_photos[key] = row

    mio_rows = [row for row in read_csv(MIO_SPLIT) if row["split"] == "holdout"]

    jobs = []  # (source, split, group, photo_name, boxes, opener)
    # TrafficNight held + development, grouped by frame (one locator run per frame).
    frames: dict[tuple, dict] = defaultdict(lambda: {"boxes": [], "split": "", "group": ""})
    for row in traffic_rows:
        if row["split"] not in ("holdout", "dev"):
            continue
        key = (row["group"], row["frame"], row["photo"], row["target"], row["label"])
        source = traffic_photos[key]
        frame_key = ("traffic", row["split"], row["group"], row["frame"], row["photo"])
        entry = frames[frame_key]
        entry["split"], entry["group"], entry["photo"] = row["split"], row["group"], row["photo"]
        entry["boxes"].append({
            "label": int(row["label"]),
            "box": (float(source["x"]) + float(source["width"]) / 2,
                    float(source["y"]) + float(source["height"]) / 2,
                    float(source["width"]), float(source["height"])),
            "box_id": row["id"],
        })
    for (source, split, _, _, _), entry in sorted(frames.items()):
        jobs.append((source, split, entry["group"], entry["photo"],
                     entry["boxes"],
                     lambda photo=entry["photo"]: TRAFFIC_ROOT / "photos" / photo))

    # MIO holdout photos live inside the localization tar.
    mio_frames: dict[str, list] = defaultdict(list)
    for row in mio_rows:
        mio_frames[row["photo"]].append({
            "label": int(row["label"]), "box": None, "box_id": row["id"]})
    tar = tarfile.open(MIO_TAR, "r:")
    members = {Path(m.name).name: m for m in tar.getmembers()
               if "/train/" in m.name and m.name.endswith(".jpg")}
    mio_boxes = {}
    for line in tar.extractfile("MIO-TCD-Localization/gt_train.csv").read().decode().splitlines():
        parts = line.split(",")
        if len(parts) >= 6 and parts[0] + ".jpg" in mio_frames:
            mio_boxes.setdefault(parts[0] + ".jpg", []).append(
                (parts[1], *(int(v) for v in parts[2:6])))
    for photo, boxes in sorted(mio_frames.items()):
        payload = tar.extractfile(members[photo]).read()
        rows = mio_boxes.get(photo, [])
        enriched = []
        with Image.open(BytesIO(payload)) as opened:
            image = decoded_rgb(opened)
            width, height = image.size
            span = min(width, height)
            left0, top0 = (width - span) / 2, (height - span) / 2
        for item in boxes:
            best = None
            for kind, x0, y0, x1, y1 in rows:
                overlap = max(0., min(x1, left0 + span) - max(x0, left0)) * \
                    max(0., min(y1, top0 + span) - max(y0, top0))
                if best is None or overlap > best[0]:
                    best = (overlap, kind, x0, y0, x1, y1)
            if best is None:
                continue
            _, kind, x0, y0, x1, y1 = best
            expected = 9 if kind in {"articulated_truck", "single_unit_truck"} else 1
            cx = (x0 + x1) / 2 / width
            cy = (y0 + y1) / 2 / height
            enriched.append({"label": expected, "box": (cx, cy, (x1 - x0) / width, (y1 - y0) / height),
                             "box_id": item["box_id"]})
        jobs.append(("mio", "holdout", photo, photo, enriched,
                     lambda payload=payload: BytesIO(payload)))
    tar.close()

    rows_out = []
    tally = Counter()
    for source, split, group, photo, boxes, opener in jobs:
        with Image.open(opener()) as opened:
            image = decoded_rgb(opened)
            if args.framing == "aerial":
                chosen, count = centered_detection(locator, image, AERIAL_EXTENT)
                found = chosen[4] >= AERIAL_CONFIDENCE and min(chosen[2:4]) > 0
            else:
                detected = locator.vehicle_boxes(image)
                chosen = locator.locate_box(image)
                count = len(detected[0])
                found = count > 0
        tally["photos"] += 1
        tally["photos_with_detection" if count else "photos_empty"] += 1
        tally["photos_cropped" if found else "photos_fallback"] += 1
        for item in boxes:
            if item["box"] is None:
                continue
            best_iou, best_label = 0.0, None
            for other in boxes:
                value = iou((chosen[0], chosen[1], chosen[2], chosen[3]), other["box"])
                if other["box"] is item["box"]:
                    own_iou = value
                if value > best_iou or best_label is None:
                    best_iou, best_label = value, other["label"]
            state = ("empty_frame" if not count else "below_crop_threshold" if not found else
                     "matched" if own_iou >= .5 and best_label == item["label"] else
                     "captured_by_confusable" if own_iou >= .5 else
                     "misplaced_box")
            tally[f"{source}_{split}_{item['label']}_{state}"] += 1
            rows_out.append({
                "source": source, "split": split, "group": group, "photo": photo,
                "box_id": item["box_id"], "label": item["label"],
                "locator_found": int(found),
                "detections": count,
                "chosen_cx": chosen[0], "chosen_cy": chosen[1],
                "chosen_w": chosen[2], "chosen_h": chosen[3],
                "chosen_confidence": chosen[4],
                "iou_with_this_box": round(own_iou, 4),
                "iou_with_best_box": round(best_iou, 4),
                "best_box_label": best_label,
                "state": state,
            })
    fields = list(rows_out[0])
    with (STUDY / (prefix + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_out)
    with (STUDY / (prefix + "_summary.csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "count"))
        for key in sorted(tally):
            writer.writerow((key, tally[key]))
    print(dict(tally))


if __name__ == "__main__":
    main()
