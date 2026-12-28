"""Paired, interleaved before/after benchmark of the formal known-box road path."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from profile_host_prep import BASELINE, BENCH, NIGHT_PHOTO, ROAD_BOX, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=61)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--photo", type=Path, default=NIGHT_PHOTO)
    parser.add_argument("--cold", action="store_true", help="evict before every optimized sample")
    args = parser.parse_args()
    if args.samples < 2 or args.warmup < 0:
        parser.error("samples must be at least two and warmup non-negative")
    # The formal entry creates this bounded cache during road initialization.
    from run_shared_inference import DecodedImageCache
    from vehicle_locator import decoded_rgb, ordinary_frame
    cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame)
    cache_hits = cache_misses = 0
    import profile_host_prep
    profile_host_prep.CURRENT_CACHE = cache
    start = perf_counter()
    cache.decode = decoded_rgb
    init_ms = (perf_counter() - start) * 1000
    with args.photo.open("rb") as stream:
        reference = prepare(stream, "baseline")
    for index in range(args.warmup):
        for implementation in ("baseline", "current"):
            if implementation == "current" and args.cold:
                cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame)
                profile_host_prep.CURRENT_CACHE = cache
            previous_hits, previous_misses = cache.hits, cache.misses
            with args.photo.open("rb") as stream:
                actual = prepare(stream, implementation)
            if implementation == "current" and args.cold:
                if cache.image is not None:
                    cache.image.close()
                if cache.source is not None:
                    cache.source.close()
            if implementation == "current":
                cache_hits += cache.hits - previous_hits
                cache_misses += cache.misses - previous_misses
            np.testing.assert_array_equal(actual, reference)
    rows = []
    for index in range(args.samples):
        # Alternate which implementation goes first to cancel ordering bias.
        order = ("baseline", "current") if index % 2 == 0 else ("current", "baseline")
        for implementation in order:
            if implementation == "current" and args.cold:
                cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame)
                profile_host_prep.CURRENT_CACHE = cache
            previous_hits, previous_misses = cache.hits, cache.misses
            with args.photo.open("rb") as stream:
                start = perf_counter()
                actual = prepare(stream, implementation)
                elapsed = (perf_counter() - start) * 1000
            if implementation == "current" and args.cold:
                if cache.image is not None:
                    cache.image.close()
                if cache.source is not None:
                    cache.source.close()
            if implementation == "current":
                cache_hits += cache.hits - previous_hits
                cache_misses += cache.misses - previous_misses
            np.testing.assert_array_equal(actual, reference)
            rows.append({"sample": index, "implementation": implementation, "prepare_ms": elapsed})
    report = {"photo": str(args.photo), "photo_bytes": args.photo.stat().st_size,
              "road_box": ROAD_BOX, "samples_per_implementation": args.samples,
              "cold_cache_per_sample": args.cold,
              "warmup_pairs": args.warmup, "cache_init_ms": init_ms,
              "cache_hits": cache_hits, "cache_misses": cache_misses, "int8_shape": list(reference.shape),
              "int8_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
              "all_samples_byte_equal_to_baseline": True, "implementations": {}}
    for implementation in ("baseline", "current"):
        values = [row["prepare_ms"] for row in rows if row["implementation"] == implementation]
        report["implementations"][implementation] = {
            "n": len(values), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "min_ms": min(values), "max_ms": max(values)}
    baseline = report["implementations"]["baseline"]["median_ms"]
    current = report["implementations"]["current"]["median_ms"]
    report["median_saved_ms"] = baseline - current
    report["median_saved_percent"] = (baseline - current) / baseline * 100
    paired = []
    for index in range(args.samples):
        baseline_ms = next(row["prepare_ms"] for row in rows
                           if row["sample"] == index and row["implementation"] == "baseline")
        current_ms = next(row["prepare_ms"] for row in rows
                          if row["sample"] == index and row["implementation"] == "current")
        paired.append(current_ms - baseline_ms)
    report["paired_current_minus_baseline_ms"] = {
        "n": len(paired), "median": float(np.median(paired)),
        "p95": float(np.percentile(paired, 95))}
    prefix = "cold" if args.cold else "paired"
    with (BENCH / f"{prefix}_timing_samples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (BENCH / f"{prefix}_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
