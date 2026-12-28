"""Compare decoded-only caching with the added ORDINARY-frame cache."""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from profile_host_prep import BASELINE, BENCH, NIGHT_PHOTO, ROAD_BOX, prepare
from run_shared_inference import DecodedImageCache
from vehicle_locator import decoded_rgb, ordinary_frame
from aerial_crop import aerial_region


def load_previous_cache():
    spec = importlib.util.spec_from_file_location(
        "run_shared_inference_task9_before", BENCH / "task9_before/run_shared_inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DecodedImageCache


PreviousCache = load_previous_cache()


def make_cache(implementation):
    if implementation == "decoded_only":
        return PreviousCache(decoded_rgb)
    return DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame)


def task9_prepare(stream, implementation, cache):
    with cache.open(stream) as source:
        image = decoded_rgb(source)
        ordinary = None if implementation == "decoded_only" else cache.ordinary_pixels(image)
        prepared = aerial_region(image, ROAD_BOX, ordinary=ordinary)
        rgb = prepared.transpose(2, 0, 1)[None]
        return BASELINE.quantized_pixels(BASELINE.area_pixels(rgb, 12))[0].transpose(1, 2, 0)


def close_cache(cache):
    if cache.image is not None:
        cache.image.close()
    if cache.source is not None:
        cache.source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=61)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--photo", type=Path, default=NIGHT_PHOTO)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    if args.samples < 2 or args.warmup < 0:
        parser.error("samples must be at least two and warmup non-negative")
    with args.photo.open("rb") as stream:
        reference = prepare(stream, "baseline")
    caches = {name: make_cache(name) for name in ("decoded_only", "full")}
    operations = {name: {"hits": 0, "misses": 0, "ordinary_hits": 0, "ordinary_misses": 0}
                  for name in ("decoded_only", "full")}

    def measure(implementation):
        if args.cold:
            caches[implementation] = make_cache(implementation)
        cache = caches[implementation]
        before = {key: getattr(cache, key, 0) for key in operations[implementation]}
        with args.photo.open("rb") as stream:
            started = perf_counter()
            actual = task9_prepare(stream, implementation, cache)
            elapsed = (perf_counter() - started) * 1000
        np.testing.assert_array_equal(actual, reference)
        for key in operations[implementation]:
            operations[implementation][key] += getattr(cache, key, 0) - before[key]
        if args.cold:
            close_cache(cache)
        return elapsed

    for _ in range(args.warmup):
        for implementation in ("decoded_only", "full"):
            measure(implementation)
    rows = []
    for index in range(args.samples):
        order = ("decoded_only", "full") if index % 2 == 0 else ("full", "decoded_only")
        for implementation in order:
            elapsed = measure(implementation)
            rows.append({"sample": index, "implementation": implementation, "prepare_ms": elapsed})
    report = {"photo": str(args.photo), "samples_per_implementation": args.samples,
              "warmup_pairs": args.warmup, "cold_cache_per_sample": args.cold,
              "operations": operations, "int8_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
              "all_samples_byte_equal_to_original": True, "implementations": {}}
    for implementation in ("decoded_only", "full"):
        values = [row["prepare_ms"] for row in rows if row["implementation"] == implementation]
        report["implementations"][implementation] = {
            "n": len(values), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "min_ms": min(values), "max_ms": max(values)}
    before = report["implementations"]["decoded_only"]["median_ms"]
    after = report["implementations"]["full"]["median_ms"]
    report["median_saved_ms"] = before - after
    report["median_saved_percent"] = (before - after) / before * 100
    paired = []
    for index in range(args.samples):
        before_ms = next(row["prepare_ms"] for row in rows
                         if row["sample"] == index and row["implementation"] == "decoded_only")
        after_ms = next(row["prepare_ms"] for row in rows
                        if row["sample"] == index and row["implementation"] == "full")
        paired.append(after_ms - before_ms)
    report["paired_full_minus_decoded_only_ms"] = {
        "n": len(paired), "median": float(np.median(paired)), "p95": float(np.percentile(paired, 95))}
    prefix = "task9_cold" if args.cold else "task9_paired"
    with (BENCH / f"{prefix}_samples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (BENCH / f"{prefix}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
