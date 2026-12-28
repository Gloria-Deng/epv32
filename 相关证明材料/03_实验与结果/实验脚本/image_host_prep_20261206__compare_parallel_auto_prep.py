"""Compare serial and parallel cold preparation for automatic road requests."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from profile_host_prep import BASELINE, BENCH, NIGHT_PHOTO, ROOT
from run_shared_inference import DecodedImageCache, parallel_auto_inputs
from vehicle_locator import decoded_rgb, ordinary_frame
from reference_locator import ReferenceLocator, locator_input
from aerial_crop import AERIAL_CONFIDENCE, AERIAL_EXTENT, aerial_detail, centered_detection, centered_window


def make_cache():
    return DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame,
                             locator_input=locator_input)


def close_cache(cache):
    if cache.image is not None:
        cache.image.close()
    if cache.source is not None:
        cache.source.close()


def auto_prepare(stream, implementation, cache, detector, details=None):
    started = perf_counter()
    with cache.open(stream) as source:
        image = decoded_rgb(source)
        decoded = perf_counter()
        use_parallel = implementation == "parallel" and cache.image is image and cache.ordinary is None
        if use_parallel:
            ordinary, _ = parallel_auto_inputs(cache, detector, image, centered_window(AERIAL_EXTENT))
        else:
            ordinary = cache.ordinary_pixels(image)
        prepared_inputs = perf_counter()
        box, count = centered_detection(detector, image, AERIAL_EXTENT, input_cache=cache)
        prepared = aerial_detail(image, box, AERIAL_CONFIDENCE, ordinary=ordinary)
        framed = perf_counter()
        rgb = prepared.transpose(2, 0, 1)[None]
        pixels = BASELINE.quantized_pixels(BASELINE.area_pixels(rgb, 12))[0].transpose(1, 2, 0)
        finished = perf_counter()
    if details is not None:
        details.update(box=box, candidates=count, frame=prepared)
    stages = {"used_parallel": use_parallel, "decode_ms": (decoded - started) * 1000,
              "input_prepare_ms": (prepared_inputs - decoded) * 1000,
              "locate_and_frame_ms": (framed - prepared_inputs) * 1000,
              "area_quantize_ms": (finished - framed) * 1000}
    return pixels, (finished - started) * 1000, stages


def compare_photos(directory, output):
    """Send each distinct photo through both paths, retaining each path's previous photo."""
    from eval_cifar_flip import CLASSES, image_reference

    photos = sorted(p for p in directory.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if not photos:
        raise ValueError(f"No photos in {directory}")
    _, reference = image_reference(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected", True)
    detector = ReferenceLocator(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx",
                                optimized=True, threads=min(6, os.cpu_count() or 1))
    caches = {name: make_cache() for name in ("serial", "parallel")}
    for mode, cache in caches.items():
        with photos[-1].open("rb") as stream:
            auto_prepare(stream, mode, cache, detector)

    forward = detector.forward
    forwards = 0

    def count_forward(blob):
        nonlocal forwards
        forwards += 1
        return forward(blob)

    detector.forward = count_forward
    rows = []
    try:
        for index, photo in enumerate(photos):
            outputs = {}
            for mode in (("serial", "parallel") if index % 2 == 0 else ("parallel", "serial")):
                detail = {}
                with photo.open("rb") as stream:
                    pixels, ms, _ = auto_prepare(stream, mode, caches[mode], detector, detail)
                outputs[mode] = (detail, pixels, reference(pixels[None]), ms)
            a, ap, scores, serial = outputs["serial"]
            b, bp, other_scores, parallel = outputs["parallel"]
            for name in ("box", "candidates", "frame"):
                np.testing.assert_array_equal(a[name], b[name], err_msg=f"{photo.name}: {name}")
            np.testing.assert_array_equal(ap, bp, err_msg=photo.name)
            np.testing.assert_array_equal(scores, other_scores, err_msg=photo.name)
            x, y, width, height, confidence = b["box"]
            rows.append(dict(photo=photo.name, serial_ms=round(serial, 3), parallel_ms=round(parallel, 3),
                             candidates=b["candidates"], cx=x, cy=y, width=width, height=height,
                             confidence=confidence, label=CLASSES[int(other_scores.argmax())]))
    finally:
        detector.forward = forward
        for cache in caches.values():
            close_cache(cache)
    if forwards != 2 * len(photos):
        raise ValueError(f"Expected {2 * len(photos)} detector calls, got {forwards}")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} photos, {forwards} detector calls, all boxes, RGB crops, INT8 and scores equal")
    for key in ("serial_ms", "parallel_ms"):
        times = [row[key] for row in rows]
        print(f"{key}: median {np.median(times):.2f}, p95 {np.percentile(times, 95):.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=61)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--photo", type=Path, default=NIGHT_PHOTO)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--photo-directory", type=Path, help="Compare the automatic path on each photo in this directory")
    parser.add_argument("--output", type=Path, default=BENCH / "different_photos.csv")
    args = parser.parse_args()
    if args.photo_directory:
        compare_photos(args.photo_directory, args.output)
        return
    if args.samples < 2 or args.warmup < 0:
        parser.error("samples must be at least two and warmup non-negative")
    study = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"
    detector = ReferenceLocator(study / "yolox_nano.onnx", optimized=True,
                                threads=min(6, __import__("os").cpu_count() or 1), input_cache=None)
    forward = detector.forward
    forward_calls = 0

    def counted_forward(blob):
        nonlocal forward_calls
        forward_calls += 1
        return forward(blob)

    detector.forward = counted_forward
    caches = {name: make_cache() for name in ("serial", "parallel")}
    operations = {name: {"hits": 0, "misses": 0, "ordinary_hits": 0, "ordinary_misses": 0,
                         "locator_hits": 0, "locator_misses": 0} for name in caches}
    parallel_calls = 0
    stage_samples = {name: [] for name in ("serial", "parallel")}

    def measure(implementation):
        nonlocal parallel_calls
        if args.cold:
            caches[implementation] = make_cache()
        cache = caches[implementation]
        before = {key: getattr(cache, key, 0) for key in operations[implementation]}
        with args.photo.open("rb") as stream:
            actual = auto_prepare(stream, implementation, cache, detector)
            elapsed = actual[1]
            pixels, _, stages = actual
            parallel_calls += int(stages.pop("used_parallel"))
        stage_samples[implementation].append(stages)
        for key in operations[implementation]:
            operations[implementation][key] += getattr(cache, key, 0) - before[key]
        if args.cold:
            close_cache(cache)
        return pixels, elapsed, stages

    reference, _, _ = measure("serial")
    for _ in range(args.warmup):
        for implementation in ("serial", "parallel"):
            actual, _, _ = measure(implementation)
            np.testing.assert_array_equal(actual, reference)
    rows = []
    for index in range(args.samples):
        order = ("serial", "parallel") if index % 2 == 0 else ("parallel", "serial")
        for implementation in order:
            actual, elapsed, _ = measure(implementation)
            np.testing.assert_array_equal(actual, reference)
            rows.append({"sample": index, "implementation": implementation, "prepare_ms": elapsed})
    expected_forwards = 2 * (args.warmup + args.samples) + 1
    assert forward_calls == expected_forwards
    expected_parallel = args.warmup + args.samples if args.cold else 1
    if operations["parallel"]["locator_misses"] == 0:
        expected_parallel = 0
    assert parallel_calls == expected_parallel
    report = {"photo": str(args.photo), "samples_per_implementation": args.samples,
              "warmup_pairs": args.warmup, "cold_cache_per_sample": args.cold,
              "operations": operations, "onnx_forward_calls": forward_calls,
              "expected_onnx_forward_calls": expected_forwards,
              "parallel_prepare_calls": parallel_calls,
              "int8_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
              "all_samples_byte_equal": True, "implementations": {}}
    for implementation in ("serial", "parallel"):
        values = [row["prepare_ms"] for row in rows if row["implementation"] == implementation]
        report["implementations"][implementation] = {
            "n": len(values), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "min_ms": min(values), "max_ms": max(values),
            "stage_median_ms": {key: float(np.median([row[key] for row in stage_samples[implementation]]))
                                for key in stage_samples[implementation][0]}}
    before = report["implementations"]["serial"]["median_ms"]
    after = report["implementations"]["parallel"]["median_ms"]
    report["median_saved_ms"] = before - after
    report["median_saved_percent"] = (before - after) / before * 100
    paired = []
    for index in range(args.samples):
        before_ms = next(row["prepare_ms"] for row in rows
                         if row["sample"] == index and row["implementation"] == "serial")
        after_ms = next(row["prepare_ms"] for row in rows
                        if row["sample"] == index and row["implementation"] == "parallel")
        paired.append(after_ms - before_ms)
    report["paired_parallel_minus_serial_ms"] = {
        "n": len(paired), "median": float(np.median(paired)), "p95": float(np.percentile(paired, 95))}
    prefix = "task13_cold" if args.cold else "task13_paired"
    with (BENCH / f"{prefix}_samples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (BENCH / f"{prefix}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
