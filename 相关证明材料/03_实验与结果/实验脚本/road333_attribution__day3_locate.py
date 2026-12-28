#!/usr/bin/env python3
"""Replay the historical road study and save the deployed locator outputs. Raw cx/cy/w/h are normalized to the central square. Historical *_px and IoU use full-frame scaling. Use recheck_reorder.py for source-photo geometry."""
from __future__ import annotations

import csv
import json
import os
import sys
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205")]
from aerial_crop import AERIAL_CONFIDENCE, AERIAL_EXTENT, centered_detection
from reference_locator import ReferenceLocator
from vehicle_locator import decoded_rgb

MODEL = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"
MIO_TAR = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iou_xywh(a, b):
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    inter = max(0., min(ax1, bx1) - max(ax0, bx0)) * max(0., min(ay1, by1) - max(ay0, by0))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.


def iou_norm(a, b):
    return iou_xywh((a[0] - a[2] / 2, a[1] - a[3] / 2, a[2], a[3]),
                    (b[0] - b[2] / 2, b[1] - b[3] / 2, b[2], b[3]))


def old_rule(target, frame, boxes):
    chosen = tuple(frame[k] for k in ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence"))
    own = iou_norm(chosen[:4], target["norm"])
    best_iou, best_label, best_id = -1., None, None
    for other in boxes:
        value = iou_norm(chosen[:4], other["norm"])
        if value > best_iou or best_label is None:
            best_iou, best_label, best_id = value, other["label"], other["road_target_id"]
    if not frame["candidate_count"]:
        state = "empty_frame"
    elif not frame["locator_found"]:
        state = "below_crop_threshold"
    elif own >= .5 and best_label == target["label"]:
        state = "matched"
    elif own >= .5:
        state = "captured_by_confusable"
    else:
        state = "misplaced_box"
    return own, best_iou, best_label, best_id, state


def main():
    index = read_csv(OUT / "road333_index.csv")
    by_frame = defaultdict(list)
    for row in index:
        row["label"] = int(row["label"])
        row["norm"] = tuple(float(row[k]) for k in ("manual_cx", "manual_cy", "manual_w_norm", "manual_h_norm"))
        row["pixel"] = tuple(float(row[k]) for k in ("manual_left", "manual_top", "manual_width", "manual_height"))
        by_frame[(row["source"], row["frame"], row["photo"])].append(row)

    with (OUT / "mio_all_annotations.json").open(encoding="utf-8") as stream:
        mio_annotations = json.load(stream)

    locator = ReferenceLocator(MODEL, optimized=True, threads=6)
    original_vehicle_boxes = locator.vehicle_boxes
    frame_records, candidate_records, all_annotation_records = [], [], []
    target_records = []
    actual_forward_calls = 0

    with tarfile.open(MIO_TAR, "r:") as tar:
        members = {Path(m.name).name: m for m in tar.getmembers()
                   if m.name.endswith(".jpg") and "/train/" in m.name}
        for frame_number, (frame_key, targets) in enumerate(sorted(by_frame.items()), 1):
            source, frame_id, photo_name = frame_key
            first = targets[0]
            if source == "mio":
                payload = tar.extractfile(members[photo_name]).read()
                opened = Image.open(BytesIO(payload))
            else:
                opened = Image.open(first["image_path"])
            with opened:
                photo = decoded_rgb(opened).copy()
                width, height = photo.size
            assert (width, height) == (int(first["image_width"]), int(first["image_height"]))

            captured = {}
            call_count = 0

            def capture_vehicle_boxes(image, view=None, input_cache=None):
                nonlocal call_count, actual_forward_calls
                call_count += 1
                actual_forward_calls += 1
                boxes, confidence = original_vehicle_boxes(image, view, input_cache=input_cache)
                captured["boxes"], captured["confidence"] = boxes, confidence
                return boxes, confidence

            locator.vehicle_boxes = capture_vehicle_boxes
            chosen, count = centered_detection(locator, photo, AERIAL_EXTENT)
            assert call_count == 1
            boxes, confidence = captured["boxes"], captured["confidence"]
            found = bool(chosen[4] >= AERIAL_CONFIDENCE and min(chosen[2:4]) > 0)
            offset = np.square(boxes[:, :2] - .5).sum(axis=1) if len(boxes) else np.empty(0)
            area = boxes[:, 2:].prod(axis=1) if len(boxes) else np.empty(0)
            priority = confidence * (.05 + np.sqrt(area)) * np.exp(-18 * offset) if len(boxes) else np.empty(0)
            chosen_index = int(priority.argmax()) if len(boxes) else -1
            assert count == len(boxes)
            if len(boxes):
                assert np.allclose(chosen[:4], boxes[chosen_index], rtol=0, atol=0)
                assert chosen[4] == float(confidence[chosen_index])

            frame = {
                "frame_number": frame_number, "source": source, "frame": frame_id, "photo": photo_name,
                "image_width": width, "image_height": height, "target_count": len(targets),
                "forward_calls": call_count, "candidate_count": count,
                "candidate_count_ge_020": int(np.sum(confidence >= .20)),
                "chosen_candidate_index": chosen_index,
                "chosen_cx": chosen[0], "chosen_cy": chosen[1], "chosen_w": chosen[2], "chosen_h": chosen[3],
                "chosen_confidence": chosen[4], "locator_found": int(found),
                "returned_full_image": int(not found),
                "chosen_left_px": (chosen[0] - chosen[2] / 2) * width,
                "chosen_top_px": (chosen[1] - chosen[3] / 2) * height,
                "chosen_width_px": chosen[2] * width, "chosen_height_px": chosen[3] * height,
                "formal_priority": float(priority[chosen_index]) if chosen_index >= 0 else 0.,
            }

            annotations = []
            for target in targets:
                annotations.append({"road_target_id": target["road_target_id"], "npz_id": target["npz_id"],
                                    "label": target["label"], "class_name": target["class_name"],
                                    "norm": target["norm"], "pixel": target["pixel"], "is_road333_target": True})
            if source == "mio":
                for box_index, box in enumerate(mio_annotations[photo_name]):
                    other_pixel = (box["left"], box["top"], box["right"] - box["left"], box["bottom"] - box["top"])
                    if all(abs(float(a) - float(b)) < 1e-9 for a, b in zip(other_pixel, targets[0]["pixel"])):
                        continue
                    annotations.append({
                        "road_target_id": f"MIO_OTHER_{box_index + 1:02d}", "npz_id": photo_name,
                        "label": 9 if box["category"] in {"articulated_truck", "single_unit_truck"} else 1,
                        "class_name": box["category"],
                        "norm": ((box["left"] + box["right"]) / 2 / width,
                                 (box["top"] + box["bottom"]) / 2 / height,
                                 (box["right"] - box["left"]) / width, (box["bottom"] - box["top"]) / height),
                        "pixel": other_pixel,
                        "is_road333_target": False,
                    })
            for annotation in annotations:
                value = iou_norm(chosen[:4], annotation["norm"])
                all_annotation_records.append({
                    "frame_number": frame_number, "source": source, "frame": frame_id, "photo": photo_name,
                    "annotation_id": annotation["road_target_id"], "npz_id": annotation["npz_id"],
                    "label": annotation["label"], "class_name": annotation["class_name"],
                    "is_road333_target": int(annotation["is_road333_target"]),
                    "annotation_cx": annotation["norm"][0], "annotation_cy": annotation["norm"][1],
                    "annotation_w": annotation["norm"][2], "annotation_h": annotation["norm"][3],
                    "annotation_left_px": annotation["pixel"][0], "annotation_top_px": annotation["pixel"][1],
                    "annotation_width_px": annotation["pixel"][2], "annotation_height_px": annotation["pixel"][3],
                    "chosen_iou": value,
                })

            for candidate_index, (box, score) in enumerate(zip(boxes, confidence)):
                left, top = (box[0] - box[2] / 2) * width, (box[1] - box[3] / 2) * height
                box_width, box_height = box[2] * width, box[3] * height
                pixel = (left, top, box_width, box_height)
                target_ious = [(target, iou_norm(box, target["norm"])) for target in targets]
                best_target, best_target_iou = max(target_ious, key=lambda item: (item[1], item[0]["road_target_id"]))
                all_ious = [(annotation, iou_norm(box, annotation["norm"])) for annotation in annotations]
                best_annotation, best_annotation_iou = max(all_ious, key=lambda item: (item[1], item[0]["is_road333_target"], item[0]["road_target_id"]))
                candidate_records.append({
                    "frame_number": frame_number, "source": source, "frame": frame_id, "photo": photo_name,
                    "candidate_index": candidate_index, "confidence": float(score),
                    "priority": float(priority[candidate_index]), "is_formal_choice": int(candidate_index == chosen_index),
                    "cx": float(box[0]), "cy": float(box[1]), "w": float(box[2]), "h": float(box[3]),
                    "left_px": left, "top_px": top, "width_px": box_width, "height_px": box_height,
                    "best_road_target_id": best_target["road_target_id"],
                    "best_road_target_iou": best_target_iou,
                    "best_annotation_id": best_annotation["road_target_id"],
                    "best_annotation_label": best_annotation["label"],
                    "best_annotation_iou": best_annotation_iou,
                    "annotation_at_least_050": int(best_annotation_iou >= .5),
                })

            geometric_candidates = []
            if found:
                for annotation in annotations:
                    value = iou_norm(chosen[:4], annotation["norm"])
                    if value >= .5:
                        geometric_candidates.append((value, annotation))
            geometric_candidates.sort(key=lambda item: (-item[0], not item[1]["is_road333_target"], item[1]["road_target_id"]))
            geometric_winner = geometric_candidates[0][1] if geometric_candidates else None
            winner_id = geometric_winner["road_target_id"] if geometric_winner else ""

            for target in targets:
                own_iou = iou_norm(chosen[:4], target["norm"])
                candidate_ious = [(f"C{candidate_index:03d}", float(score), iou_norm(box, target["norm"]))
                                  for candidate_index, (box, score) in enumerate(zip(boxes, confidence))]
                best010 = max(candidate_ious, key=lambda item: (item[2], item[0])) if candidate_ious else ("", 0., 0.)
                candidates020 = [item for item in candidate_ious if item[1] >= .20]
                best020 = max(candidates020, key=lambda item: (item[2], item[0])) if candidates020 else ("", 0., 0.)
                old_own, old_best_iou, old_best_label, old_best_id, old_state = old_rule(target, frame, targets)
                geometric_hit = bool(found and winner_id == target["road_target_id"])
                if geometric_hit:
                    attribution = "selected"
                elif best010[2] < .5:
                    attribution = "no_suitable_candidate"
                elif not found:
                    attribution = "candidate_exists_but_full_image"
                else:
                    attribution = "candidate_exists_but_other_box_selected"
                reorder_possible = bool(best020[2] >= .5 and not geometric_hit)
                target_records.append({
                    "road_target_id": target["road_target_id"], "npz_index": target["npz_index"],
                    "npz_id": target["npz_id"], "source": source, "frame": frame_id, "photo": photo_name,
                    "target_number": target["target_number"], "label": target["label"], "class_name": target["class_name"],
                    "frame_number": frame_number, "frame_target_count": len(targets),
                    "forward_calls": frame["forward_calls"], "candidate_count": count,
                    "candidate_count_ge_020": frame["candidate_count_ge_020"],
                    "locator_found": int(found), "returned_full_image": int(not found),
                    "chosen_candidate_index": chosen_index,
                    "chosen_cx": chosen[0], "chosen_cy": chosen[1], "chosen_w": chosen[2], "chosen_h": chosen[3],
                    "chosen_confidence": chosen[4],
                    "chosen_left_px": frame["chosen_left_px"], "chosen_top_px": frame["chosen_top_px"],
                    "chosen_width_px": frame["chosen_width_px"], "chosen_height_px": frame["chosen_height_px"],
                    "manual_left_px": target["pixel"][0], "manual_top_px": target["pixel"][1],
                    "manual_width_px": target["pixel"][2], "manual_height_px": target["pixel"][3],
                    "formal_iou": own_iou, "old_rule_iou": old_own,
                    "old_rule_best_iou": old_best_iou, "old_rule_best_label": old_best_label,
                    "old_rule_best_target_id": old_best_id, "old_rule_state": old_state,
                    "old_rule_matched": int(old_state == "matched"),
                    "geometric_matched": int(geometric_hit), "geometric_winner_id": winner_id,
                    "best_candidate_010_id": best010[0], "best_candidate_010_confidence": best010[1],
                    "best_candidate_010_iou": best010[2],
                    "best_candidate_020_id": best020[0], "best_candidate_020_confidence": best020[1],
                    "best_candidate_020_iou": best020[2],
                    "attribution": attribution, "reorder_only_candidate_possible": int(reorder_possible),
                    "historical_locator_found": target["locator_found_historical"],
                    "historical_detections": target["locator_detections_historical"],
                    "historical_state": target["locator_state_historical"],
                    "historical_chosen_confidence": "",
                })

            frame_records.append(frame)
            if frame_number % 20 == 0 or frame_number == 1:
                print(f"frame {frame_number}/{len(by_frame)} source={source} candidates={count} found={int(found)}", flush=True)

    assert actual_forward_calls == len(by_frame) == 241
    assert len(target_records) == 333
    write_csv(OUT / "day3_frames.csv", frame_records)
    write_csv(OUT / "day3_candidates.csv", candidate_records)
    write_csv(OUT / "day3_all_annotations.csv", all_annotation_records)

    historical = {r["box_id"]: r for r in read_csv(ROOT / "03_实验与结果/results/bench/image_vehicle_eval_groups_20261205/aerial_locator.csv") if r["split"] == "holdout"}
    differences = []
    for row in target_records:
        old = historical[row["npz_id"]]
        chosen_keys = ("chosen_cx", "chosen_cy", "chosen_w", "chosen_h", "chosen_confidence")
        numeric_diff = [key for key in chosen_keys if float(row[key]) != float(old[key])]
        if row["old_rule_state"] != old["state"] or numeric_diff or row["candidate_count"] != int(old["detections"]):
            difference_fields = (["state"] if row["old_rule_state"] != old["state"] else []) + numeric_diff
            differences.append({
                "road_target_id": row["road_target_id"], "npz_id": row["npz_id"],
                "difference": ",".join(difference_fields),
                "new_state": row["old_rule_state"], "historical_state": old["state"],
                "new_detections": row["candidate_count"], "historical_detections": old["detections"],
                "new_chosen": ",".join(str(row[k]) for k in chosen_keys),
                "historical_chosen": ",".join(old[k] for k in chosen_keys),
            })
    for row in target_records:
        row["historical_chosen_confidence"] = float(historical[row["npz_id"]]["chosen_confidence"])
    write_csv(OUT / "day3_targets.csv", target_records)
    if differences:
        write_csv(OUT / "day3_historical_differences.csv", differences)
    else:
        (OUT / "day3_historical_differences.csv").write_text(
            "road_target_id,npz_id,difference,new_state,historical_state,new_detections,historical_detections,new_chosen,historical_chosen\n",
            encoding="utf-8")

    old_counts = Counter((r["source"], r["old_rule_matched"]) for r in target_records)
    geometric_counts = Counter((r["source"], r["geometric_matched"]) for r in target_records)
    attribution_counts = Counter(r["attribution"] for r in target_records)
    summary = {
        "frames": len(frame_records), "actual_forward_calls": actual_forward_calls,
        "targets": len(target_records), "candidate_rows": len(candidate_records),
        "frames_with_candidates": sum(r["candidate_count"] > 0 for r in frame_records),
        "frames_formal_crop": sum(r["locator_found"] for r in frame_records),
        "frames_full_image": sum(r["returned_full_image"] for r in frame_records),
        "old_rule_matched": dict(Counter(r["source"] for r in target_records if r["old_rule_matched"])),
        "geometric_matched": dict(Counter(r["source"] for r in target_records if r["geometric_matched"])),
        "old_rule_states": dict(Counter(r["old_rule_state"] for r in target_records)),
        "attribution": dict(attribution_counts),
        "reorder_only_candidate_possible_targets": sum(r["reorder_only_candidate_possible"] for r in target_records),
        "reorder_only_candidate_possible_frames": len({r["frame_number"] for r in target_records if r["reorder_only_candidate_possible"]}),
        "historical_differences": len(differences),
        "old_rule_matches_expected": old_counts[("mio", 1)] == 15 and old_counts[("traffic", 1)] == 5,
        "old_rule_matched_counts": {f"{source}_{value}": count for (source, value), count in old_counts.items()},
        "geometric_matched_counts": {f"{source}_{value}": count for (source, value), count in geometric_counts.items()},
        "model_sha256": __import__("hashlib").sha256(MODEL.read_bytes()).hexdigest(),
    }
    (OUT / "day3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
