"""Measure how many inferred input pixels contain the labeled subject."""

import argparse
from pathlib import Path

from PIL import Image

from prepare_detail_views import LOCATOR, OPTIONS, marked_box, read, write
from subject_detail import crop_extent
from reference_locator import ReferenceLocator
from vehicle_locator import ORDINARY, decoded_rgb, selected_view


def projection(target, view, patch):
    x, y, width, height, _ = target
    left, top, right, bottom = view
    visible_width = max(0., min(x + width / 2, right) - max(x - width / 2, left))
    visible_height = max(0., min(y + height / 2, bottom) - max(y - height / 2, top))
    width_at_input = visible_width / (right - left) * patch[0] * 12 / 32
    height_at_input = visible_height / (bottom - top) * patch[1] * 12 / 32
    return min(width_at_input, height_at_input), visible_width * visible_height / (width * height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("sources", nargs="+", metavar="NAME=MANIFEST")
    args = parser.parse_args()
    recipe = read(args.policy)[0]
    mode, maximum = recipe["mode"], float(recipe["max_side"])
    locator = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=6,
                               allow_spinning=False)
    records = []
    for source in args.sources:
        cohort, manifest = source.split("=", 1)
        rows = read(manifest)
        for row in rows:
            with Image.open(row["local_photo"]) as stored:
                photo = decoded_rgb(stored)
                target = marked_box(row, photo)
                box = locator.locate_box(photo)
                x, y, width, height, confidence = box
                ordinary, _ = projection(target, ORDINARY, (32, 32))
                current = selected_view((x, y, max(width, height), confidence), 1.35, .45)
                patch = (32, 32) if current == ORDINARY else (26, 26)
                previous, covered_before = projection(target, current, patch)
                selected = current
                if .45 <= confidence and max(width, height) <= maximum and min(width, height) > 0:
                    if mode in OPTIONS:
                        selected, patch = crop_extent(box, *OPTIONS[mode])
                    elif mode == "tight":
                        patch = (32, 32)
                trial, covered_after = projection(target, selected, patch)
                span = min(photo.size)
            records.append(dict(source=cohort, group=row["group"], photo=row["photo"], label=row["label"],
                                short_side_original=round(min(target[2:4]) * span, 3),
                                long_side_original=round(max(target[2:4]) * span, 3),
                                short_side_ordinary=round(ordinary, 3), short_side_context=round(previous, 3),
                                short_side_selected=round(trial, 3), coverage_context=round(covered_before, 4),
                                coverage_selected=round(covered_after, 4)))
        print(cohort, len(rows), flush=True)
    write(args.out, records)


if __name__ == "__main__":
    main()
