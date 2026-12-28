"""Compare automatic road requests with and without cached locator input."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from profile_host_prep import BASELINE, BENCH, NIGHT_PHOTO, ROOT
from run_shared_inference import DecodedImageCache
from vehicle_locator import decoded_rgb, ordinary_frame
from reference_locator import ReferenceLocator, locator_input
from aerial_crop import aerial_frame


def make_cache():
    return DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame,
                             locator_input=locator_input)


def close_cache(cache):
    if cache.image is not None:
        cache.image.close()
    if cache.source is not None:
        cache.source.close()


def auto_prepare(stream, implementation, cache, detector):
    with cache.open(stream) as source:
        image = decoded_rgb(source)
        ordinary = cache.ordinary_pixels(image)
        prepared = aerial_frame(detector, image, ordinary=ordinary,
                                input_cache=cache if implementation == "full" else None)
        rgb = prepared.transpose(2, 0, 1)[None]
        return BASELINE.quantized_pixels(BASELINE.area_pixels(rgb, 12))[0].transpose(1, 2, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=61)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--photo", type=Path, default=NIGHT_PHOTO)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    if args.samples < 2 or args.warmup < 0:
        parser.error("samples must be at least two and warmup non-negative")
    study = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"
    detector = ReferenceLocator(study / "yolox_nano.onnx", optimized=True,
                                threads=min(6, __import__("os").cpu_count() or 1))
    forward = detector.forward
    forward_calls = 0

    def counted_forward(blob):
        nonlocal forward_calls
        forward_calls += 1
        return forward(blob)

    detector.forward = counted_forward
    caches = {name: make_cache() for name in ("before", "full")}
    operations = {name: {"hits": 0, "misses": 0, "ordinary_hits": 0, "ordinary_misses": 0,
                         "locator_hits": 0, "locator_misses": 0} for name in caches}

    def measure(implementation):
        if args.cold:
            caches[implementation] = make_cache()
        cache = caches[implementation]
        before = {key: getattr(cache, key, 0) for key in operations[implementation]}
        with args.photo.open("rb") as stream:
            started = perf_counter()
            actual = auto_prepare(stream, implementation, cache, detector)
            elapsed = (perf_counter() - started) * 1000
        for key in operations[implementation]:
            operations[implementation][key] += getattr(cache, key, 0) - before[key]
        if args.cold:
            close_cache(cache)
        return actual, elapsed

    with args.photo.open("rb") as stream:
        reference, _ = measure("before")
    for _ in range(args.warmup):
        for implementation in ("before", "full"):
            actual, _ = measure(implementation)
            np.testing.assert_array_equal(actual, reference)
    rows = []
    for index in range(args.samples):
        order = ("before", "full") if index % 2 == 0 else ("full", "before")
        for implementation in order:
            actual, elapsed = measure(implementation)
            np.testing.assert_array_equal(actual, reference)
            rows.append({"sample": index, "implementation": implementation, "prepare_ms": elapsed})
    report = {"photo": str(args.photo), "samples_per_implementation": args.samples,
              "warmup_pairs": args.warmup, "cold_cache_per_sample": args.cold,
              "operations": operations, "onnx_forward_calls": forward_calls,
              "expected_forward_calls": 2 * (args.warmup + args.samples) + 1,
              "int8_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
              "all_samples_byte_equal": True, "implementations": {}}
    assert forward_calls == report["expected_forward_calls"]
    for implementation in ("before", "full"):
        values = [row["prepare_ms"] for row in rows if row["implementation"] == implementation]
        report["implementations"][implementation] = {
            "n": len(values), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "min_ms": min(values), "max_ms": max(values)}
    before = report["implementations"]["before"]["median_ms"]
    after = report["implementations"]["full"]["median_ms"]
    report["median_saved_ms"] = before - after
    report["median_saved_percent"] = (before - after) / before * 100
    paired = []
    for index in range(args.samples):
        before_ms = next(row["prepare_ms"] for row in rows
                         if row["sample"] == index and row["implementation"] == "before")
        after_ms = next(row["prepare_ms"] for row in rows
                        if row["sample"] == index and row["implementation"] == "full")
        paired.append(after_ms - before_ms)
    report["paired_full_minus_before_ms"] = {
        "n": len(paired), "median": float(np.median(paired)), "p95": float(np.percentile(paired, 95))}
    prefix = "task12_cold" if args.cold else "task12_paired"
    with (BENCH / f"{prefix}_samples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (BENCH / f"{prefix}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
