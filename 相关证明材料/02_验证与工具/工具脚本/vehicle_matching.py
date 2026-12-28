"""Shared one-to-one vehicle matching for road and aerial scoring."""
from __future__ import annotations


# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
def iou_xyxy(box, truth, *, box_format="xyxy"):
    values = tuple(float(value) for value in box)
    if box_format == "xywh":
        left, top, width, height = values
        x1, y1, x2, y2 = left, top, left + width, top + height
    elif box_format == "xyxy":
        x1, y1, x2, y2 = values
    else:
        raise ValueError("box_format must be 'xyxy' or 'xywh'")
    a1, b1, a2, b2 = (float(truth[key]) for key in ("x1", "y1", "x2", "y2"))
    intersection = max(0., min(x2, a2) - max(x1, a1)) * max(0., min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union > 0 else 0.


def assign_unique(detections, truths, iou_values=None, min_iou=.5, *, box_format="xyxy"):
    candidates = []
    for di, detection in enumerate(detections):
        for ti, truth in enumerate(truths):
            iou = (iou_values[di][ti] if iou_values is not None else
                   iou_xyxy(detection["box"], truth, box_format=box_format))
            if iou >= min_iou:
                candidates.append((float(iou), str(detection["output_id"]),
                                   str(truth["annotation_id"]), di, ti))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_outputs, used_truths, assignments = set(), set(), []
    for iou, output_id, annotation_id, di, ti in candidates:
        if di in used_outputs or ti in used_truths:
            continue
        used_outputs.add(di)
        used_truths.add(ti)
        assignments.append({"output_id": output_id, "annotation_id": annotation_id, "iou": iou})
    return assignments


def check_assignment_invariant(detections, assignments):
    outputs = [row["output_id"] for row in assignments]
    targets = [row["annotation_id"] for row in assignments]
    return len(outputs) == len(set(outputs)) and len(targets) == len(set(targets))
