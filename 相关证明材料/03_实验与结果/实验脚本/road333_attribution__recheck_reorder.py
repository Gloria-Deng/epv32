"""Measure which missed road targets can be localized and classified by reordering existing proposals."""
import argparse
import csv
import json
import sys
import tarfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from day3_locate import MIO_TAR, iou_xywh, read_csv

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "03_实验与结果/results/bench/next10_delivery_20261216")]
from recount_road_answers import recount_geometry
from aerial_crop import AERIAL_CONFIDENCE, AERIAL_EXTENT, aerial_detail, centered_window
from cifar_pixels import area_pixels, quantized_pixels
from eval_cifar_flip import CLASSES, image_reference
from vehicle_locator import decoded_rgb, square_view_pixels


def proposal_pixels(box, size):
    cx, cy, width, height = (float(box[name]) for name in ("cx", "cy", "w", "h"))
    bounds = (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
    left, top, right, bottom = square_view_pixels(size, bounds)
    return left, top, right - left, bottom - top


def annotation_pixels(row):
    return tuple(float(row[f"annotation_{side}_px"]) for side in ("left", "top", "width", "height"))


def visible_part(box, window):
    x, y, width, height = box
    left, top, right, bottom = window
    intersection = max(0., min(x + width, right) - max(x, left)) * max(0., min(y + height, bottom) - max(y, top))
    return intersection / (width * height)



def frame_rows(name):
    grouped = defaultdict(list)
    for row in read_csv(STUDY / name):
        grouped[int(row["frame_number"])].append(row)
    return grouped


def owner(box, annotations):
    by_overlap = [(iou_xywh(box["source_pixels"], annotation_pixels(item)), item)
                  for item in annotations]
    # Ties follow the deployed audit's target preference and stable annotation ID.
    iou, item = min(by_overlap, key=lambda pair: (
        -pair[0], -int(pair[1]["is_road333_target"]), pair[1]["annotation_id"]))
    return item["annotation_id"] if iou >= 0.50 else None


def collect_alternatives(out):
    frames = read_csv(STUDY / "day3_frames.csv")
    annotations = frame_rows("day3_all_annotations.csv")
    proposals = frame_rows("day3_candidates.csv")
    answers = {row["road_target_id"]: row for row in read_csv(STUDY / "road333_answers.csv")}
    counts = Counter()
    sources = defaultdict(Counter)
    missed_visibility = Counter()
    target_rows = []
    proposal_rows = []
    alternatives = []
    cropped_frames = multi_hit_frames = 0
    for frame in frames:
        number = int(frame["frame_number"])
        boxes, truth = proposals[number], annotations[number]
        size = (int(frame["image_width"]), int(frame["image_height"]))
        window = square_view_pixels(size, centered_window(AERIAL_EXTENT))
        for box in boxes:
            box["source_pixels"] = proposal_pixels(box, size)
            rect = dict(zip(("left_px", "top_px", "width_px", "height_px"), box["source_pixels"]))
            proposal_rows.append(dict(frame_number=number, source=frame["source"], photo=frame["photo"],
                                      candidate=box["candidate_index"], confidence=box["confidence"], **rect))
        chosen = max(boxes, key=lambda box: float(box["priority"]), default=None)
        if chosen and int(chosen["candidate_index"]) != int(frame["chosen_candidate_index"]):
            raise ValueError(f"Chosen proposal differs on frame {number}")
        used = bool(chosen and float(chosen["confidence"]) >= AERIAL_CONFIDENCE
                    and min(float(chosen["w"]), float(chosen["h"])) > 0)
        cropped_frames += used
        selected = owner(chosen, truth) if used else None
        covered_targets = 0
        for item in truth:
            if not int(item["is_road333_target"]):
                continue
            target = item["annotation_id"]
            answer = answers[target]
            target_box = annotation_pixels(item)
            matches = [(box, iou_xywh(box["source_pixels"], target_box)) for box in boxes
                       if float(box["confidence"]) >= 0.10]
            suitable = [(box, iou) for box, iou in matches if iou >= 0.50]
            covered_targets += bool(suitable)
            if selected == target:
                reason = "selected"
            elif not suitable:
                reason = "no_suitable_candidate"
            elif used:
                reason = "candidate_exists_but_other_box_selected"
            else:
                reason = "candidate_exists_but_full_image"
            counts[reason] += 1
            sources[answer["source"]][reason] += 1
            coverage = visible_part(target_box, window)
            visibility = "whole" if coverage >= 1 - 1e-9 else "partial" if coverage > 0 else "outside"
            if reason == "no_suitable_candidate":
                missed_visibility[visibility] += 1
            eligible = [(box, iou) for box, iou in suitable if float(box["confidence"]) >= AERIAL_CONFIDENCE
                        and owner(box, truth) == target and reason != "selected"]
            alternatives.extend((answer, box, iou) for box, iou in eligible)
            row = {name: answer[name] for name in ("road_target_id", "source", "frame", "photo", "label",
                                                   "archived_prediction", "manual_prediction", "auto_prediction")}
            for view in ("archived", "manual", "auto"):
                row.update({f"{view}_score_{name}": answer[f"{view}_score_{name}"] for name in CLASSES})
            row.update(selected=int(selected == target), locator_found=int(used), selected_owner=selected or "",
                       chosen_iou=iou_xywh(chosen["source_pixels"], target_box) if chosen else 0.,
                       best_candidate_iou=max((iou for _, iou in matches), default=0.),
                       eligible_reorder_views=len(eligible), target_in_search_window=coverage,
                       search_coverage=visibility, attribution=reason)
            target_rows.append(row)
        multi_hit_frames += covered_targets > 1
    summary = dict(frames=len(frames), targets=len(answers), candidates=sum(map(len, proposals.values())),
                   cropped_frames=cropped_frames, frames_with_multiple_suitable_targets=multi_hit_frames,
                   attribution=dict(counts))
    summary["attribution_by_source"] = {source: dict(values) for source, values in sources.items()}
    summary["no_candidate_visibility"] = dict(missed_visibility)
    target_rows.sort(key=lambda row: row["road_target_id"])
    for name, records in (("targets.csv", target_rows), ("proposals.csv", proposal_rows)):
        with (out / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return alternatives, summary


def evaluate(alternatives, out):
    model = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
    _, classify = image_reference(model, True)
    rows, inputs, expected = [], [], []
    with tarfile.open(MIO_TAR, "r:") as mio:
        for target, box, iou in alternatives:
            if target["source"] == "mio":
                with mio.extractfile(target["archive_member"]) as member:
                    source = BytesIO(member.read())
            else:
                source = target["image_path"]
            estimate = tuple(float(box[key]) for key in ("cx", "cy", "w", "h", "confidence"))
            with Image.open(source) as image:
                rgb = aerial_detail(decoded_rgb(image), estimate, AERIAL_CONFIDENCE)
            scaled = area_pixels(rgb.transpose(2, 0, 1)[None], 12)
            pixels = quantized_pixels(scaled)[0].transpose(1, 2, 0)
            scores = classify(pixels[None])[0]
            label, prediction = int(target["label"]), int(np.argmax(scores))
            row = dict(target=target["road_target_id"], source=target["source"], photo=target["photo"],
                       candidate=box["candidate_index"], iou=iou, confidence=estimate[-1],
                       label=label, prediction=prediction, correct=int(prediction == label))
            row.update({f"score_{name}": int(value) for name, value in zip(CLASSES, scores)})
            rows.append(row)
            inputs.append(pixels)
            expected.append(scores)
    columns = ["target", "source", "photo", "candidate", "iou", "confidence", "label",
               "prediction", "correct", *(f"score_{name}" for name in CLASSES)]
    with (out / "reorder_candidates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    if rows:
        ids = [f"{row['target']}_{row['candidate']}" for row in rows]
        np.savez_compressed(out / "reorder_views.npz", pixels=np.stack(inputs),
                            expected_scores=np.asarray(expected, dtype=np.int16), ids=np.asarray(ids))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=STUDY / "geometry_corrected")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    alternatives, summary = collect_alternatives(args.out)
    rows = evaluate(alternatives, args.out)
    summary.update(potential_targets=sorted({row["target"] for row in rows}),
                   eligible_views=len(rows),
                   targets_correct_on_any_eligible_view=sorted({row["target"] for row in rows if row["correct"]}))
    summary.update(recount_geometry(read_csv(args.out / "targets.csv")))
    report = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
