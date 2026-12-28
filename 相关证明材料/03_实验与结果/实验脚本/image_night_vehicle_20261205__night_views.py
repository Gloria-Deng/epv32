"""Compare illumination changes before vehicle localization and after cropping."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image


BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH / "image_oblique_vehicle_20261205"),
               str(BENCH.parents[1] / "tools")]
from prepare_oblique import (LOCATOR, ReferenceLocator, aerial_detail, decoded_rgb, geometries, write)
from prepare_aerial import read
from aerial_crop import centered_box
from eval_cifar_flip import array_batches, image_reference


LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)
TONE = np.arange(256, dtype=np.float32) / 255
DARKEN = tuple(np.rint(TONE * 115).astype(np.uint8).tolist()) * 3
LOCATOR_CURVE = tuple(np.rint(TONE ** .68 * 255).astype(np.uint8).tolist()) * 3


def crop_light(pixels, mode):
    colour = pixels.astype(np.float32) / 255
    luminance = colour @ LUMA
    shoulder = float(np.percentile(luminance, 75))
    lift = np.clip((.54 - shoulder) / .39, 0, 1)
    if not lift:
        return pixels
    gamma = 1 - .51 * lift
    corrected = np.power(luminance, gamma)
    if mode == "local":
        surrounding = cv2.GaussianBlur(luminance, (7, 7), 1.65)
        corrected += .60 * lift * (luminance - surrounding) * (1 - luminance)
    scale = (corrected + .02) / (luminance + .02)
    return np.rint(colour * scale[..., None] * 255).clip(0, 255).astype(np.uint8)


def describe(row, label, mode, box, truth, pixels, elapsed):
    fraction, center = geometries(truth, box, .20)
    return dict(source=row["source"], group=row["group"], partition=row["partition"],
                frame=row["frame"], photo=row["photo"], track=row["track"], target=row["target"],
                label=label, mode=mode, center=center, box_coverage=round(fraction, 4),
                area=round(truth[2] * truth[3], 7), luma=round(float((pixels @ LUMA).mean()), 2),
                host_ms=round(elapsed * 1000, 3))


def views(folder, detector):
    images, rows = defaultdict(list), defaultdict(list)
    for i, row in enumerate(read(folder / "photos.csv"), 1):
        label = int(row["label"])
        truth = tuple(float(row[k]) for k in ("x", "y", "width", "height"))
        x, y, w, h = truth
        mark = (x + w / 2, y + h / 2, w, h, 1.)
        training = row["partition"] == "train"
        daylight = row["source"] == "VisDrone daylight"
        with Image.open(folder / "photos" / row["photo"]) as opened:
            original = decoded_rgb(opened)
            original.load()
            variants = [("", original)]
            if daylight:
                variants.append(("dim_", original.point(DARKEN)))
            for prefix, photo in variants:
                start = perf_counter()
                prescribed = aerial_detail(photo, mark, .20)
                elapsed_mark = perf_counter() - start
                candidates = {"marked": (mark, prescribed, elapsed_mark)}
                if not training:
                    start = perf_counter()
                    automatic = centered_box(detector, photo, .76)
                    current = aerial_detail(photo, automatic, .20)
                    elapsed_auto = perf_counter() - start
                    candidates["automatic"] = (automatic, current, elapsed_auto)
                    start = perf_counter()
                    recovered = centered_box(detector, photo.point(LOCATOR_CURVE), .76)
                    adjusted = aerial_detail(photo, recovered, .20)
                    candidates["locator_gamma"] = (recovered, adjusted, perf_counter() - start)
                    for mode in ("tone", "local"):
                        for name, coords, pixels, elapsed in (
                            ("automatic", automatic, current, elapsed_auto),
                            ("marked", mark, prescribed, elapsed_mark),
                        ):
                            started = perf_counter()
                            rendered = crop_light(pixels, mode)
                            candidates[f"{name}_{mode}"] = (coords, rendered, elapsed + perf_counter() - started)
                for name, (box, pixels, elapsed) in candidates.items():
                    key = prefix + name
                    images[key].append(pixels)
                    rows[key].append(describe(row, label, key, box, truth, pixels, elapsed))
        if i % 50 == 0:
            print(folder.name, "rendered", i, flush=True)
    return images, rows


def save(out, pictures, info, select):
    mode_arrays, order = [], []
    for pictures_for_mode, rows in zip(pictures.values(), info.values(), strict=True):
        kept = [(pixels, row) for pixels, row in zip(pictures_for_mode, rows, strict=True) if select(row)]
        if kept:
            mode_arrays.append(np.stack([pixels for pixels, _ in kept]))
            order.extend(row for _, row in kept)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "order.csv", order)
    np.savez_compressed(out / "inputs.npz", images=np.concatenate(mode_arrays),
                        labels=[row["label"] for row in order])
    return order


def score_development(out, classifier, order):
    side, score = image_reference(classifier, verify=True)
    with np.load(out / "inputs.npz") as data:
        pixels, labels = data["images"], data["labels"]
    predicted = np.concatenate([score(batch).argmax(1) for batch, _ in array_batches(pixels, labels, None, side)])
    summary = []
    for mode in sorted({r["mode"] for r in order}):
        choose = np.array([r["mode"] == mode for r in order])
        rates = {}
        for kind in (1, 9):
            take = choose & (labels == kind)
            rates[f"class{kind}_n"] = int(take.sum())
            rates[f"class{kind}"] = int((predicted[take] == labels[take]).sum())
        summary.append(dict(mode=mode, selected=int(choose.sum()), **rates,
                            centers=sum(r["center"] for r in order if r["mode"] == mode),
                            matched=sum(r["center"] * int(label == r["label"]) for r, label in zip(order, predicted)
                                        if r["mode"] == mode),
                            host_median=round(float(np.median([r["host_ms"] for r in order if r["mode"] == mode])), 3)))
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--traffic", required=True, type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    detector = ReferenceLocator(LOCATOR / "yolox_nano.onnx", optimized=True, threads=5, allow_spinning=False)
    traffic_images, traffic_meta = views(args.traffic, detector)
    select_development = lambda row: row["partition"] == "development"
    save(args.out / "training", traffic_images, traffic_meta, lambda row: row["partition"] == "train")
    dev = save(args.out / "development", traffic_images, traffic_meta, select_development)
    summary = score_development(args.out / "development", args.model, dev)
    write(args.out / "curves.csv", summary)
    print(summary, flush=True)
    if args.holdout:
        extra_images, extra_meta = views(args.holdout, detector)
        for mode, images in extra_images.items():
            traffic_images[mode].extend(images)
            traffic_meta[mode].extend(extra_meta[mode])
    save(args.out / "held", traffic_images, traffic_meta, lambda row: row["partition"] == "held")


if __name__ == "__main__":
    main()
