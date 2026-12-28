"""Compare a VisDrone-trained locator on independent RGB night photographs."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_oblique_vehicle_20261205"))
from night_views import (LOCATOR, ReferenceLocator, aerial_detail, centered_box, decoded_rgb, describe,
                         read, write)
from aerovision_locator import VisDroneLocator


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", nargs="+", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    current = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5, allow_spinning=False)
    revised = VisDroneLocator(args.model)
    modes = (("automatic", lambda photo: centered_box(current, photo, .76)),
             ("night_locator_640", lambda photo: revised.locate(photo, 640)))
    image_rows, timing = defaultdict(list), defaultdict(list)
    for root in args.root:
        cached = {}
        for row in read(root / "photos.csv"):
            if row["partition"] != "held" or row["source"] == "VisDrone daylight":
                continue
            name = row["photo"]
            if name not in cached:
                with Image.open(root / "photos" / name) as opened:
                    photo = decoded_rgb(opened)
                    photo.load()
                    output = {}
                    for mode, locate in modes:
                        started = perf_counter()
                        box = locate(photo)
                        pixels = aerial_detail(photo, box, .20)
                        output[mode] = (box, pixels, perf_counter() - started)
                cached[name] = output
            bounds = tuple(float(row[k]) for k in ("x", "y", "width", "height"))
            for mode, (box, pixels, elapsed) in cached[name].items():
                info = describe(row, int(row["label"]), mode, box, bounds, pixels, elapsed)
                image_rows[mode].append(pixels)
                timing[mode].append(info)
    order = [row for mode in image_rows for row in timing[mode]]
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "order.csv", order)
    np.savez_compressed(args.out / "inputs.npz",
                        images=np.concatenate([np.stack(rows) for rows in image_rows.values()]),
                        labels=[row["label"] for row in order])
    print("Night locator comparisons", len(order), flush=True)


if __name__ == "__main__":
    main()
