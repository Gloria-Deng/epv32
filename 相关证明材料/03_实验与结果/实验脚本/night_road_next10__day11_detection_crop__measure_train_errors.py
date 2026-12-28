#!/usr/bin/env python3
"""Measure epoch-2 detector box errors on the exact 948-image training set."""
from __future__ import annotations

import tarfile
import time
from collections import Counter

import numpy as np

from common import (CANDIDATE_THRESHOLD, DETECTOR, HERE, IOU_THRESHOLD, LOCATOR_DIR, WORK,
                    ReferenceLocator, box_xywh, distribution, grouped, iou_xywh,
                    normalized_box, photo_open, pixel_box, read_csv, run_variant,
                    sha256, tar_members, write_csv, write_json)


def main():
    started = time.perf_counter()
    manifest = [row for row in read_csv("E:/codexproject/epv32_yolox_night_20261207/manifest.csv")
                if row["split"] == "train"]
    assert len(manifest) == 948
    from common import DAY1
    annotations = grouped(read_csv(DAY1 / "annotations.csv"), "frame_id")
    locator = ReferenceLocator(DETECTOR, optimized=True, threads=6)
    rows, candidates, frame_rows = [], [], []
    calls = 0
    with tarfile.open("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar", "r") as tar:
        # The 948 cached files are byte copies written by day-4 prepare_dataset.py.
        members = {}
        for number, item in enumerate(manifest, 1):
            frame = dict(item, source=item["source"], frame_id=item["source_frame_id"])
            photo = photo_open(frame, members, tar)
            result = run_variant(photo, "baseline_076", locator)
            calls += result["forward_calls"]
            boxes = result["boxes"]
            pixels = result["candidate_pixels"]
            for index, (norm, confidence, priority, pixel) in enumerate(zip(
                    boxes, result["confidence"], result["priority"], pixels)):
                candidates.append(dict(frame_id=item["source_frame_id"], source=item["source"],
                    photo=item["photo"], candidate_index=index, cx=float(norm[0]), cy=float(norm[1]),
                    w=float(norm[2]), h=float(norm[3]), confidence=float(confidence), priority=float(priority),
                    left_px=pixel[0], top_px=pixel[1], width_px=pixel[2], height_px=pixel[3],
                    is_formal_choice=int(index == result["chosen_index"])))
            frame_rows.append(dict(frame_id=item["source_frame_id"], source=item["source"], photo=item["photo"],
                candidate_count=len(boxes), chosen_index=result["chosen_index"],
                chosen_confidence=float(result["chosen"][4]), forward_calls=result["forward_calls"]))
            # The YOLOX label order drops unmapped/tiny boxes. Reconstruct the same
            # clipped boxes in label-file order, then pair them with day-1 annotations.
            from prepare_dataset_helpers import training_objects
            objects = training_objects(annotations[item["source_frame_id"]], photo.size, item["source"])
            assert len(objects) == int(item["objects"])
            for object_index, (class_id, box) in enumerate(objects):
                if class_id not in (0, 7):
                    continue
                scores = [iou_xywh(pixel, box) for pixel in pixels]
                best = int(np.argmax(scores)) if scores else -1
                best_iou = scores[best] if best >= 0 else 0.
                matched = best_iou >= IOU_THRESHOLD
                detected = pixels[best] if matched else (np.nan, np.nan, np.nan, np.nan)
                norm = normalized_box(box, photo.size)
                dn = boxes[best] if matched else (np.nan, np.nan, np.nan, np.nan)
                label = 1 if class_id == 0 else 9
                rows.append(dict(
                    target_id=f"{item['source_frame_id']}_O{object_index:03d}", frame_id=item["source_frame_id"],
                    source=item["source"], photo=item["photo"], object_index=object_index,
                    label=label, class_name="car" if label == 1 else "truck",
                    gt_left=box[0], gt_top=box[1], gt_width=box[2], gt_height=box[3],
                    image_width=photo.width, image_height=photo.height,
                    gt_cx_norm=norm[0], gt_cy_norm=norm[1], gt_w_norm=norm[2], gt_h_norm=norm[3],
                    candidate_count=len(boxes), best_candidate_index=best,
                    best_candidate_confidence=float(result["confidence"][best]) if best >= 0 else 0.,
                    best_candidate_iou=best_iou, matched_iou_050=int(matched),
                    detected_left_px=detected[0], detected_top_px=detected[1],
                    detected_width_px=detected[2], detected_height_px=detected[3],
                    detected_cx_norm=dn[0], detected_cy_norm=dn[1], detected_w_norm=dn[2], detected_h_norm=dn[3],
                    center_dx_px=(dn[0]-norm[0])*min(photo.size) if matched else np.nan,
                    center_dy_px=(dn[1]-norm[1])*min(photo.size) if matched else np.nan,
                    center_dx_over_gt_width=(dn[0]-norm[0])*min(photo.size)/box[2] if matched else np.nan,
                    center_dy_over_gt_height=(dn[1]-norm[1])*min(photo.size)/box[3] if matched else np.nan,
                    width_ratio=dn[2]/norm[2] if matched else np.nan,
                    height_ratio=dn[3]/norm[3] if matched else np.nan,
                    log_width_ratio=np.log(dn[2]/norm[2]) if matched else np.nan,
                    log_height_ratio=np.log(dn[3]/norm[3]) if matched else np.nan,
                    iou=best_iou if matched else np.nan,
                ))
            if number % 50 == 0 or number == 1:
                print(f"measured {number}/{len(manifest)} images, {len(rows)} car/truck targets", flush=True)
    write_csv(HERE / "train_detection_candidates.csv", candidates)
    write_csv(HERE / "train_detection_frames.csv", frame_rows)
    write_csv(HERE / "train_detection_targets.csv", rows)
    matched = [row for row in rows if int(row["matched_iou_050"])]
    metrics = ("center_dx_px", "center_dy_px", "center_dx_over_gt_width", "center_dy_over_gt_height",
               "width_ratio", "height_ratio", "log_width_ratio", "log_height_ratio", "iou", "best_candidate_iou")
    summary = dict(
        detector=str(DETECTOR), detector_sha256=sha256(DETECTOR), frames=len(manifest),
        car_truck_targets=len(rows), matched_iou_050=len(matched), missed_iou_050=len(rows)-len(matched),
        match_rate=len(matched)/len(rows), actual_forward_calls=calls,
        class_counts=dict(Counter(row["class_name"] for row in rows)),
        matched_by_source={source: dict(targets=len(group), matched=sum(int(r["matched_iou_050"]) for r in group),
                                        match_rate=sum(int(r["matched_iou_050"]) for r in group)/len(group))
                           for source, group in grouped(rows, "source").items()},
        distributions={key: distribution([r[key] for r in matched]) for key in metrics},
        all_best_iou=distribution([r["best_candidate_iou"] for r in rows]),
        iou_bins={name: sum(int(r["matched_iou_050"]) and low <= r["best_candidate_iou"] < high for r in rows)
                  for name, low, high in (("0.50-0.60", .5, .6), ("0.60-0.75", .6, .75),
                                          ("0.75-0.90", .75, .9), ("0.90-1.00", .9, 1.000001))},
        method=dict(
            detector_input="One full-image 416x416 forward per original training photo; no truth box enters detection or selection.",
            candidates="All vehicle candidates with confidence >= 0.10, before the 0.20 crop threshold.",
            association="Offline evaluation only: each training annotation takes its highest-IoU actual candidate. Duplicate use by nearby annotations is allowed and visible by candidate_index.",
            matched_subset="Residual distribution uses only pairs with IoU >= 0.50. Misses remain explicit; no error is invented for them.",
            coordinates="Center errors are reported in pixels and relative to ground-truth box width/height. Scale errors are detected/ground-truth ratios and natural logs.",
            training_set="Exact 948-image day-4/detector training manifest, including the additional TrafficNight 2023-10-29 photo and excluding 13 duplicate MIO images."),
        elapsed_seconds=time.perf_counter()-started,
    )
    write_json(HERE / "train_error_distribution.json", summary)
    print({key: summary[key] for key in ("frames", "car_truck_targets", "matched_iou_050", "missed_iou_050", "match_rate")}, flush=True)


if __name__ == "__main__":
    main()
