"""Compare same-frame ranking on development targets before replaying holdout photos."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / "image_night_acceleration_20261205"),
               str(BENCH.parents[1] / "tools")]
from compare_runtime import originals
from prepare_oblique import (aerial_detail, annotations, decoded_rgb, geometries,
                             main_vehicle, normal_box, records_drone, write)
from prepare_aerial import read
from aerial_selection import base_priority, selected_box, target_priority
from aerovision_locator import AERIAL_INPUT, VisDroneLocator
from eval_cifar_flip import array_batches, image_reference


TARGETS = {
    "evidence_low": (.12, .25),
    "evidence_medium": (.18, .50),
    "evidence_high": (.25, .75),
}
AUTO = ("auto", "centre", "area")


def item(row, bounds):
    keys = ("source", "group", "photo", "track", "target", "label")
    data = {key: row[key] for key in keys}
    data.update(trucks_visible=row.get("trucks_visible", ""), polygon=row.get("polygon", ""))
    return data, bounds


def folder_records(folder, partition=None):
    files = defaultdict(list)
    for row in read(folder / "photos.csv"):
        if partition is not None and row["partition"] != partition:
            continue
        bounds = tuple(float(row[col]) for col in ("x", "y", "width", "height"))
        files[folder / "photos" / row["photo"]].append(item(row, bounds))
    return files


def development(night, previous, uavdt):
    files = folder_records(night / "traffic", "development")
    folder = previous / "uavdt_dev"
    rows = read(folder / "photos.csv")
    annotations_path = uavdt / "uavdt-annotations.zip"
    if not annotations_path.is_file():
        annotations_path = Path(os.environ.get("EPV32_DATA_ROOT") or "G:/我的云端硬盘/CIE高校/01_复现数据") / "公开图像原始包/epv32_aerial_vehicle_20261205/uavdt-annotations.zip"
    with ZipFile(annotations_path) as archive:
        clips = annotations(archive, {r["group"] for r in rows})
    for row in rows:
        frame = int(row["frame"])
        tracks = clips[row["group"]][frame]
        extent = next(box for _, box, valid, track in tracks if valid and str(track) == row["track"])
        photo = folder / "photos" / row["photo"]
        with Image.open(photo) as image:
            bounds = normal_box(extent, image.size)
        row.update(source="UAVDT development", target="primary" if row["source"].endswith("main") else "designated",
                   trucks_visible=int(any(label == 9 and valid for label, _, valid, _ in tracks)))
        files[photo].append(item(row, bounds))
    _, drone = records_drone(previous / "drone_val_rgb.json")
    folder = previous / "drone_train"
    for row in read(folder / "photos.csv"):
        polygons = drone[int(row["frame"])]
        marked = "marked truck" in row["source"]
        _, bounds = main_vehicle(polygons, (640, 512), truck_crop=marked)
        row.update(source="DroneVehicle development", target="designated" if marked else "primary",
                   trucks_visible=int(any(label == 9 and valid for label, _, valid in polygons)))
        files[folder / "photos" / row["photo"]].append(item(row, bounds))
    return files


def automatic_ranking(boxes, scores, mode):
    if mode == "auto":
        return base_priority(boxes, scores)
    offset = np.square(boxes[:, :2] - .5).sum(axis=1)
    area = boxes[:, 2:].prod(axis=1)
    if mode == "centre":
        return scores * (.05 + np.sqrt(area)) * np.exp(-56 * offset)
    return np.sqrt(scores) * np.power(area, .30) * np.exp(-21 * offset)


def measured_geometry(box, truth, polygon):
    coverage, within = geometries(truth, box, .20)
    if not polygon or box[-1] < .20:
        return coverage, within
    corners = np.asarray(polygon.split(), dtype=float).reshape(4, 2)
    next_corner = np.roll(corners, -1, axis=0)
    direction = next_corner - corners
    target = box[:2] - corners
    sides = direction[:, 0] * target[:, 1] - direction[:, 1] * target[:, 0]
    return coverage, int(np.all(sides >= 0) or np.all(sides <= 0))


def render(model, files, automatics, requested, include_absence):
    images, rows = defaultdict(list), defaultdict(list)
    for index, (path, targets) in enumerate(files.items(), 1):
        with Image.open(path) as opened:
            photo = decoded_rgb(opened)
            photo.load()
            started = perf_counter()
            boxes, scores, class_scores = model.vehicle_candidates(photo, AERIAL_INPUT)
            detection_ms = (perf_counter() - started) * 1000
            outputs = {}
            for tag, mode in automatics:
                prior = automatic_ranking(boxes, scores, mode)
                box = selected_box(boxes, scores, prior)
                outputs[tag] = (box, aerial_detail(photo, box, .20), "", "")
            for tag, limits in requested:
                for kind in ("car", "truck"):
                    started = perf_counter()
                    ranked, supported = target_priority(boxes, scores, class_scores, kind, *limits)
                    box = selected_box(boxes, scores, ranked)
                    rgb = aerial_detail(photo, box, .20)
                    outputs[tag, kind] = (box, rgb, round((perf_counter() - started) * 1000, 4), int(supported))
            for row, bounds in targets:
                expected = "truck" if int(row["label"]) == 9 else "car"
                chosen = {tag: outputs[tag] for tag, _ in automatics}
                chosen.update({tag: outputs[tag, expected] for tag, _ in requested})
                if include_absence and row.get("trucks_visible") in ("0", 0) and expected == "car":
                    chosen["requested_no_truck"] = outputs[requested[0][0], "truck"]
                for tag, (box, rgb, cost, supported) in chosen.items():
                    coverage, hit = measured_geometry(box, bounds, row.get("polygon", ""))
                    rows[tag].append(dict(row, mode=tag, center=hit, coverage=round(coverage, 6),
                                          locator_ms=round(detection_ms, 4), selection_and_crop_ms=cost,
                                          target_supported=supported,
                                          cx=box[0], cy=box[1], width_box=box[2], height_box=box[3]))
                    images[tag].append(rgb)
        if index % 100 == 0 or index == len(files):
            print("Prepared", index, "/", len(files), "photos", flush=True)
    return images, rows


def save(out, pixels, rows):
    out.mkdir(parents=True, exist_ok=True)
    order = [row for group in rows.values() for row in group]
    images = np.concatenate([np.stack(pixels[tag]) for tag in rows])
    labels = np.array([int(r["label"]) for r in order])
    write(out / "order.csv", order)
    np.savez_compressed(out / "inputs.npz", images=images, labels=labels)
    return order, images, labels


def select(pairs, classifier, output):
    rows, images, labels = pairs
    side, score = image_reference(classifier, verify=True)
    predicted = np.concatenate([score(batch).argmax(1) for batch, _ in array_batches(images, labels, None, side)])
    result = []
    for mode in (*AUTO, *TARGETS):
        present = [i for i, row in enumerate(rows) if row["mode"] == mode]
        main = [i for i in present if rows[i]["target"] == "primary"]
        focus = present if mode in TARGETS else main
        totals = {}
        for kind in (1, 9):
            chosen = [i for i in focus if labels[i] == kind]
            centers = sum(rows[i]["center"] for i in chosen)
            hits = sum(rows[i]["center"] * int(predicted[i] == labels[i]) for i in chosen)
            totals[f"class{kind}_n"] = len(chosen)
            totals[f"class{kind}_located"] = centers
            totals[f"class{kind}_correct"] = hits
        result.append(dict(mode=mode, **totals))
    write(output / "development.csv", result)
    standard = result[0]
    eligible = [r for r in result if r["mode"] in AUTO[1:] and
                r["class1_correct"] >= standard["class1_correct"]]
    auto = max(eligible or result[1:3], key=lambda r: r["class1_correct"] + r["class9_correct"])

    def balanced(row):
        return sum(row[f"class{k}_correct"] / row[f"class{k}_n"] for k in (1, 9))

    target = max((r for r in result if r["mode"] in TARGETS), key=balanced)
    print("Development automatic", standard, auto, "requested target", target, flush=True)
    write(output / "selection.csv", [auto, target])
    return auto["mode"], target["mode"]


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("night", "previous", "uavdt", "model", "classifier", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--fresh", nargs="+", type=Path, default=())
    parser.add_argument("--device", type=int, default=1)
    args = parser.parse_args()
    model = VisDroneLocator(args.model, directml_device=args.device, input_size=AERIAL_INPUT)
    dev = development(args.night, args.previous, args.uavdt)
    auto, desired = select(save(args.out / "development", *render(model, dev, [(tag, tag) for tag in AUTO],
                                                                  TARGETS.items(), False)),
                           args.classifier, args.out)
    held = {path: [item(row, bounds) for row, bounds in targets]
            for path, targets in originals(args.night, args.previous).items()}
    for folder in args.fresh:
        held.update(folder_records(folder))
    save(args.out / "held", *render(model, held, (("auto", "auto"), ("automatic_alternative", auto)),
                                  (("requested", TARGETS[desired]),), True))


if __name__ == "__main__":
    main()
