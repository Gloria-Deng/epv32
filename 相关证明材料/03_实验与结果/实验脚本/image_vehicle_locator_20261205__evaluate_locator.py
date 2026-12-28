"""Compare vehicle framing on fixed photos while the FPGA classifier stays unchanged."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from vehicle_locator import ORDINARY, VehicleLocator, coverage, frame, selected_view, with_context
from prepare_locator import load_csv, save_csv
from road_crop import center_square, detail_map, fixed_square, pixels, select_square
from eval_cifar_flip import array_batches, image_reference


FIXED = ("ordinary", "center", "detail")


def original_view(view, image):
    left, top, right, _ = center_square(image)
    side = right-left
    return tuple((value-origin)/side for value, origin in zip(view, (left, top, left, top), strict=True))


def photo_views(photo, box, locator, candidates):
    with Image.open(photo) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    started = perf_counter()
    ordinary = frame(rgb, ORDINARY)
    ordinary_time = (perf_counter()-started)*1000
    center_view = fixed_square(rgb, .58)
    center = pixels(rgb, center_view)
    started = perf_counter()
    details = select_square(rgb, (.58, .72), .08, .015, detail_map(rgb))
    detail = pixels(rgb, details)
    detail_time = (perf_counter()-started)*1000
    images = [ordinary, center, detail]
    covered = [coverage(box, view) for view in (ORDINARY, original_view(center_view, rgb), original_view(details, rgb))]
    started = perf_counter()
    estimate = locator.locate(rgb)
    estimate_time = (perf_counter()-started)*1000
    times = [ordinary_time, detail_time]
    for scale, threshold, interior in candidates:
        prepared = selected_view(estimate, scale, threshold)
        started = perf_counter()
        cropped = with_context(rgb, prepared, ordinary, interior)
        cropped_time = (perf_counter()-started)*1000 if prepared != ORDINARY else ordinary_time
        images.append(cropped)
        covered.append(coverage(box, prepared))
        times.append(estimate_time+cropped_time+(ordinary_time if interior < 32 and prepared != ORDINARY else 0.))
    return np.stack(images), covered, times, float(estimate[3]), float(estimate[2])


def classes(correct, labels):
    return [int(correct[labels == n].sum()) for n in (1, 9)]


def prediction(reference, pixels, labels, size):
    return np.concatenate([reference(batch).argmax(1) for batch, _ in array_batches(pixels, labels, None, size)])


def view_arrays(args, subset, locator, candidates):
    rows = load_csv(args.sets/f"{subset}.csv")
    with np.load(args.sets/f"{subset}.npz") as data:
        labels, boxes = data["labels"], data["boxes"]
    frames, cover, durations, confidences, sides = zip(*(
        photo_views(Path(row["local_photo"]), box, locator, candidates)
        for row, box in zip(rows, boxes, strict=True)), strict=True)
    return (rows, labels, np.stack(frames).swapaxes(0, 1), np.array(cover), np.array(durations),
            np.asarray(confidences), np.asarray(sides))


def select(args, locator):
    if args.context:
        scales, thresholds = (1.35, 1.65), (.30, .45, .6)
    elif args.yolox:
        scales, thresholds = (1.35, 1.65, 2.0), (.18, .30, .45, .6)
    elif locator.anchor_views:
        scales, thresholds = (1., 1.18, 1.35), (.0, .65, .80, .90)
    else:
        scales, thresholds = (1.4, 1.7, 2.0, 2.3), (.0, .008, .012, .018)
    interiors = (22, 26, 28) if args.context else (32,)
    candidates = tuple((scale, cutoff, inner) for scale in scales for cutoff in thresholds for inner in interiors)
    rows, labels, frames, covered, _, confidences, sides = view_arrays(args, "development", locator, candidates)
    size, reference = image_reference(args.classifier, verify=True)
    report = []
    for index, pixels in enumerate(frames):
        correct = prediction(reference, pixels, labels, size) == labels
        cars, trucks = classes(correct, labels)
        kept = classes(covered[:, index] >= .8, labels)
        scale, cutoff, interior = candidates[index-len(FIXED)] if index >= len(FIXED) else (0., 0., 32)
        name = "locator" if index >= len(FIXED) else FIXED[index]
        crops = int(np.count_nonzero((confidences >= cutoff) & (sides*scale < 1))) if scale else 0
        report.append(dict(method=name, scale=scale, confidence=cutoff, interior=interior, cars=cars, trucks=trucks,
                           kept_cars=kept[0], kept_trucks=kept[1], cropped=crops, images=len(rows)))
    before = report[0]
    def order(candidate):
        change = [candidate[key]-before[key] for key in ("cars", "trucks")]
        return min(change)+.6*sum(change), candidate["kept_cars"]+candidate["kept_trucks"]
    picked = max((row for row in report[len(FIXED):] if row["cropped"]), key=order)
    save_csv(args.out/"selection.csv", [picked])
    save_csv(args.out/"development.csv", report)
    print(report[0], picked, flush=True)


def pack(args, locator):
    options = load_csv(args.out/"selection.csv")[0]
    candidates = [(float(options["scale"]), float(options["confidence"]), int(options.get("interior", 32)))]
    divisions, manifest, images, labels = [], [], [], []
    offset = 0
    for subset in args.subsets:
        rows, target, pixels, covered, duration, confidence, sides = view_arrays(args, subset, locator, candidates)
        for i, row in enumerate(rows):
            manifest.append(dict(source=subset, photo=row["photo"], group=row["group"], label=int(target[i]),
                                 area=float(row["area"]), confidence=confidence[i],
                                 cropped=bool(confidence[i] >= candidates[0][1] and sides[i]*candidates[0][0] < 1),
                                 **{name+"_coverage": covered[i, j] for j, name in enumerate((*FIXED, "locator"))},
                                 **{name+"_ms": duration[i, j] for j, name in enumerate(("ordinary", "detail", "locator"))}))
        for method, variant in zip((*FIXED, "locator"), pixels, strict=True):
            divisions.append(dict(source=subset, method=method, start=offset, stop=offset+len(target)))
            offset += len(target)
            images.append(variant)
            labels.append(target)
    save_csv(args.out/"board_manifest.csv", manifest)
    save_csv(args.out/"board_divisions.csv", divisions)
    np.savez_compressed(args.out/"board_input.npz", images=np.concatenate(images), labels=np.concatenate(labels))


def summarize(args):
    manifest = load_csv(args.out/"board_manifest.csv")
    divisions = load_csv(args.out/"board_divisions.csv")
    measured = load_csv(args.capture)
    source_reports, pairs, summary = defaultdict(dict), [], []
    for division in divisions:
        a, b = (int(division[key]) for key in ("start", "stop"))
        source_reports[division["source"]][division["method"]] = measured[a:b]
    for source, methods in source_reports.items():
        photos = [row.copy() for row in manifest if row["source"] == source]
        truth = np.array([int(row["label"]) for row in photos])
        arrays = {}
        for method, data in methods.items():
            np.testing.assert_array_equal(truth, [int(row["label"]) for row in data])
            score = np.array([int(row["final_prediction"]) for row in data])
            arrays[method] = score == truth
            for row, decision in zip(photos, score, strict=True):
                row[method+"_prediction"] = int(decision)
        for method, data in methods.items():
            ok, before = arrays[method], arrays["ordinary"]
            times = [float(row[method+"_ms"]) for row in photos] if method+"_ms" in photos[0] else []
            cycles = [int(row["image_cycles"]) for row in data]
            summary.append(dict(source=source, method=method, images=len(truth), correct=int(ok.sum()),
                                cars=classes(ok, truth)[0], trucks=classes(ok, truth)[1],
                                gained=int((~before & ok).sum()), lost=int((before & ~ok).sum()),
                                kept=int(sum(float(row[method+"_coverage"]) >= .8 for row in photos)),
                                cropped=sum(row["cropped"] == "True" for row in photos) if method == "locator" else "",
                                mean_cycles=float(np.mean(cycles)), p95_cycles=float(np.percentile(cycles, 95)),
                                second_cycles=float(np.mean([int(row["conv2_cycles"]) for row in data])),
                                host_preparation_ms=float(np.median(times)) if times else ""))
        pairs.extend(photos)
    save_csv(args.out/"board_by_source.csv", summary)
    save_csv(args.out/"board_per_photo.csv", pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "pack", "summarize"))
    parser.add_argument("--sets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--subsets", nargs="+")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--yolox", action="store_true")
    parser.add_argument("--onnxruntime", action="store_true")
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "summarize":
        summarize(args)
    else:
        if args.yolox:
            from reference_locator import ReferenceLocator

            locator = ReferenceLocator(args.model, optimized=args.onnxruntime)
        else:
            locator = VehicleLocator(args.model)
        if args.mode == "select":
            select(args, locator)
        else:
            pack(args, locator)


if __name__ == "__main__":
    main()
