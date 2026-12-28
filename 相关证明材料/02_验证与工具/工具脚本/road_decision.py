"""Shared road-output decision for the normal entry and offline evaluation."""

from __future__ import annotations


# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
ROAD_STATUS_TEXT = {
    "not_located": "未定位",
    "vehicle_unconfirmed": "车型未确认",
    "car": "汽车",
    "truck": "卡车",
}


def decide_road(selection, prediction, *, manual=False):
    selection = selection or {}
    located = bool(selection.get("found", False)) or bool(manual)
    chosen = selection.get("chosen")
    chosen_pixels = selection.get("chosen_pixels")
    if not located:
        status = "not_located"
    elif prediction == 1:
        status = "car"
    elif prediction == 9:
        status = "truck"
    else:
        status = "vehicle_unconfirmed"
    confirmed = status in {"car", "truck"}
    return {
        "status": status,
        "vehicle_type": ROAD_STATUS_TEXT[status],
        "located": located,
        "vehicle_confirmed": confirmed,
        "meets_current_standard": located,
        "report_vehicle": confirmed,
        "selected_box": list(map(float, chosen)) if located and chosen is not None else None,
        "selected_box_pixels": list(map(float, chosen_pixels)) if located and chosen_pixels is not None else None,
    }
