"""Time ordinary and vehicle framing on decoded RGB photos."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image, ImageOps

from vehicle_locator import VehicleLocator, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--minimum-confidence", type=float, required=True)
    parser.add_argument("photos", nargs="+", type=Path)
    args = parser.parse_args()
    model = VehicleLocator(args.model)
    out = csv.writer(sys.stdout)
    out.writerow(("photo", "decode_ms", "ordinary_ms", "locator_ms"))
    for index, path in enumerate(args.photos):
        started = perf_counter()
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        decoded = perf_counter()
        outputs = [0., 0.]
        for method in (index % 2, 1-index % 2):
            before = perf_counter()
            if method:
                model.crop(image, args.scale, args.minimum_confidence)
            else:
                frame(image, (0, 0, 1, 1))
            outputs[method] = (perf_counter()-before)*1000
        out.writerow((path.name, (decoded-started)*1000, *outputs))


if __name__ == "__main__":
    main()
