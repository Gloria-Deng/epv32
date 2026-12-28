"""Compare CPU and fixed-size DirectML on the same original aerial photographs."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import onnxruntime
from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "image_oblique_vehicle_20261205"))
from prepare_oblique import decoded_rgb, geometries, main_vehicle, records_drone, write
from prepare_aerial import read
from aerial_crop import aerial_detail
from aerovision_locator import AERIAL_INPUT, VisDroneLocator


class TimedSession:
    def __init__(self, session):
        self.session = session
        self.ms = 0

    def run(self, *args):
        start = perf_counter()
        output = self.session.run(*args)
        self.ms = (perf_counter() - start) * 1000
        return output


def originals(night, previous):
    grouped = defaultdict(list)
    keys = ("source", "group", "photo", "track", "target", "label")
    for folder in (night / "traffic", night / "cross_camera"):
        for row in read(folder / "photos.csv"):
            if row["partition"] != "held":
                continue
            bounds = tuple(float(row[k]) for k in ("x", "y", "width", "height"))
            grouped[folder / "photos" / row["photo"]].append(({name: row[name] for name in keys}, bounds))
    _, annotations = records_drone(previous / "drone_test_rgb.json")
    for row in read(previous / "drone/photos.csv"):
        is_truck = row["source"] == "DroneVehicle marked truck"
        result = main_vehicle(annotations[int(row["frame"])], (640, 512), truck_crop=is_truck)
        label, bounds = result
        info = dict(source="DroneVehicle RGB", group=row["group"], photo=row["photo"], track="",
                    target="designated" if is_truck else "primary", label=str(label))
        grouped[previous / "drone/photos" / row["photo"]].append((info, bounds))
    return grouped


def prepare(model, device, fixed):
    start = perf_counter()
    locator = VisDroneLocator(model, directml_device=device, input_size=AERIAL_INPUT if fixed else None)
    init_ms = (perf_counter() - start) * 1000
    locator.session = TimedSession(locator.session)
    return locator, round(init_ms, 3)


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("night", "previous", "model", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--device", type=int)
    mode.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    originals_by_file = originals(args.night, args.previous)
    CPU, init_cpu = prepare(args.model, None, False)
    locators = [("cpu", CPU, init_cpu)]
    if not args.cpu_only:
        GPU, init_gpu = prepare(args.model, args.device, True)
        locators.append(("directml", GPU, init_gpu))
    with Image.open(next(iter(originals_by_file))) as photo:
        image = decoded_rgb(photo)
        for _, method, _ in locators:
            for _ in range(4):
                method.locate(image, AERIAL_INPUT)
    sources, stage, images = defaultdict(list), [], defaultdict(list)
    for number, (original, targets) in enumerate(originals_by_file.items(), 1):
        start = perf_counter()
        with Image.open(original) as photo:
            image = decoded_rgb(photo)
            image.load()
        decode_ms = (perf_counter() - start) * 1000
        computed = {}
        for mode, method, _ in locators[::1 if number % 2 else -1]:
            start = perf_counter()
            box = method.locate(image, AERIAL_INPUT)
            after_locator = perf_counter()
            pixels = aerial_detail(image, box, .20)
            crop_ms = (perf_counter() - after_locator) * 1000
            computed[mode] = (box, pixels)
            locator_ms = (after_locator - start) * 1000
            stage.append(dict(mode=mode, source=targets[0][0]["source"], group=targets[0][0]["group"],
                              photo=original.name, decode_ms=round(decode_ms, 3),
                              inference_ms=round(method.session.ms, 3),
                              locator_ms=round(locator_ms, 3), crop_ms=round(crop_ms, 3),
                              prepare_total_ms=round(decode_ms + locator_ms + crop_ms, 3)))
        for mode, _, _ in locators:
            box, pixels = computed[mode]
            for annotation, truth in targets:
                coverage, center = geometries(truth, box, .20)
                sources[mode].append(dict(annotation, mode=mode, center=center, coverage=round(coverage, 6),
                                          cx=box[0], cy=box[1], width=box[2], height=box[3], score=box[4]))
                images[mode].append(pixels)
        if number % 75 == 0 or number == len(originals_by_file):
            print("Photos", number, "/", len(originals_by_file), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    order = [row for rows in sources.values() for row in rows]
    write(args.out / "order.csv", order)
    write(args.out / "stages.csv", stage)
    write(args.out / "sessions.csv",
          [dict(mode=mode, initialization_ms=init_ms, runtime=onnxruntime.__version__,
                provider=method.session.session.get_providers()[0]) for mode, method, init_ms in locators])
    np.savez_compressed(args.out / "inputs.npz", images=np.concatenate([np.stack(data) for data in images.values()]),
                        labels=[int(row["label"]) for row in order])


if __name__ == "__main__":
    main()
