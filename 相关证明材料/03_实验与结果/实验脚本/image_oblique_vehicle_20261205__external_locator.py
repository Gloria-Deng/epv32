"""Compare a VisDrone-trained locator while leaving classification on EPV32."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from prepare_oblique import (BENCH, LOCATOR, ReferenceLocator, aerial_detail, annotations, decoded_rgb,
                             geometries, main_vehicle, normal_box, records_drone, write)
from framing import estimates


sys.path.insert(0, str(BENCH.parents[1] / "tools"))
from prepare_aerial import read
from aerovision_locator import VisDroneLocator
from eval_cifar_flip import array_batches, image_reference


def truth_boxes(args, all_photos):
    groups = {row["group"]: {} for row in all_photos if row["track"]}
    with ZipFile(args.uavdt_annotations) as file:
        recorded = annotations(file, groups)
    _, drone = records_drone(args.drone_annotations)

    def truth(row, size):
        if row["track"]:
            tracks = recorded[row["group"]][int(row["frame"])]
            mark = next(box for _, box, valid, track in tracks if str(track) == row["track"] and valid)
            return normal_box(mark, size)
        _, mark = main_vehicle(drone[int(row["frame"])], size, truck_crop=row["source"] == "DroneVehicle marked truck")
        return mark

    return truth


def views(folders, former, aerial, sizes, get_box):
    modes = ("published", *sizes)
    images = {mode: [] for mode in modes}
    metadata = []
    for folder in folders:
        for row in read(folder / "photos.csv"):
            with Image.open(folder / "photos" / row["photo"]) as original:
                photo = decoded_rgb(original)
                photo.load()
                truth = get_box(row, photo.size)
                for mode in modes:
                    start = perf_counter()
                    box = estimates(former, photo)["selected"] if mode == "published" else aerial.locate(photo, mode)
                    rgb = aerial_detail(photo, box, .20)
                    elapsed = (perf_counter() - start) * 1000
                    _, center = geometries(truth, box, .20)
                    row[f"{mode}_center"] = center
                    row[f"{mode}_ms"] = round(elapsed, 3)
                    images[mode].append(rgb)
            metadata.append(row)
    return {mode: np.stack(pixels) for mode, pixels in images.items()}, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "classifier", "dev", "uavdt-annotations", "drone-annotations", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--held", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5, allow_spinning=False)
    candidate = VisDroneLocator(args.model)
    lookup = truth_boxes(args, [row for folder in (args.dev, *args.held) for row in read(folder / "photos.csv")])
    images, info = views((args.dev,), reference, candidate, (416, 640), lookup)
    labels = np.array([int(row["label"]) for row in info])
    side, score = image_reference(args.classifier, verify=True)
    measures = []
    for mode, frames in images.items():
        prediction = np.concatenate([score(batch).argmax(1) for batch, _ in array_batches(frames, labels, None, side)])
        rate = np.mean([np.mean(prediction[labels == category] == category) for category in (1, 9)])
        measures.append(dict(mode=mode, photos=len(labels), correct=int((prediction == labels).sum()),
                             centers=sum(row[f"{mode}_center"] for row in info),
                             median_ms=round(np.median([row[f"{mode}_ms"] for row in info]), 3),
                             balanced=round(rate, 5)))
    picked = max(measures[1:], key=lambda row: (row["balanced"], row["centers"], -row["median_ms"]))["mode"]
    write(args.out / "locator_development.csv", measures)
    print(measures, "chosen", picked, flush=True)
    held, meta = views(args.held, reference, candidate, (picked,), lookup)
    order = [dict(**row, view=str(mode)) for mode in held for row in meta]
    write(args.out / "order.csv", order)
    np.savez_compressed(args.out / "inputs.npz", images=np.concatenate(list(held.values())),
                        labels=[int(row["label"]) for row in order])


if __name__ == "__main__":
    main()
