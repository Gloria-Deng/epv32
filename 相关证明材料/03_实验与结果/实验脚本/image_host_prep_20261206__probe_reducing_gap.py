"""Evaluate whether Pillow's two-step Lanczos reduction preserves road INT8 bytes."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
from profile_host_prep import BASELINE, NIGHT_PHOTO, ROAD_BOX, ROOT
sys.path.insert(0, str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"))
from aerial_crop import aerial_detail
from vehicle_locator import ORDINARY, RESAMPLE, blend_context, decoded_rgb


def result(photo, gap):
    left, top, width, height = ROAD_BOX
    image_width, image_height = photo.size
    mark = ((left + width / 2) / image_width, (top + height / 2) / image_height,
            width / image_width, height / image_height, 1.)
    # Match subject_detail.detail: compute ordinary again only for its return shape semantics.
    ordinary_again = np.asarray(photo.resize((32, 32), RESAMPLE, reducing_gap=gap))
    # Use the same crop_extent to avoid duplicating its numeric rules.
    from subject_detail import crop_extent
    view, size = crop_extent(mark, 1.24, .04, True)
    patch = np.asarray(photo.resize(size, RESAMPLE, box=view, reducing_gap=gap))
    blended = blend_context(ordinary_again, patch)
    return BASELINE.quantized_pixels(BASELINE.area_pixels(blended.transpose(2, 0, 1)[None], 12))[0]


def main():
    with Image.open(NIGHT_PHOTO) as source:
        photo = decoded_rgb(source)
        photo.load()
    reference = result(photo, None)
    rows = []
    for gap in (2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0):
        actual = result(photo, gap)
        difference = np.abs(actual.astype(np.int16) - reference.astype(np.int16))
        rows.append({"gap": gap, "different_int8_bytes": int(np.count_nonzero(difference)),
                     "max_abs_int8": int(difference.max()),
                     "equal": bool(np.array_equal(actual, reference))})
    print(json.dumps(rows, indent=2))
    (BENCH / "reducing_gap_probe.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
