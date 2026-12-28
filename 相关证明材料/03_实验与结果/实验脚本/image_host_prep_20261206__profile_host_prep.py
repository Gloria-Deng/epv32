"""Profile the exact known-box road preparation path without connecting to a board.

Only writes beneath this benchmark directory. The baseline implementation is the
pre-optimization snapshot copied here before tools/cifar_pixels.py was changed.
"""

import argparse
import cProfile
import importlib.util
import io
import json
from pathlib import Path
import pstats
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"))

from aerial_crop import aerial_region
from vehicle_locator import ORDINARY, RESAMPLE, blend_context, decoded_rgb, frame, ordinary_frame
from subject_detail import crop_extent, detail
from PIL import Image
from run_shared_inference import DecodedImageCache


CURRENT_CACHE = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame)


def load_baseline_pixels():
    spec = importlib.util.spec_from_file_location("cifar_pixels_before", BENCH / "cifar_pixels_before.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASELINE = load_baseline_pixels()
NIGHT_PHOTO = Path("E:/codexproject/epv32_night_vehicle_20261205/traffic/photos/DJI_20231031220350_0017_V.JPG")
ROAD_BOX = (1376.685, 811.0, 154.641, 54.0)


def prepare(stream, implementation):
    pixels_module = BASELINE if implementation == "baseline" else __import__("cifar_pixels")
    context = Image.open(stream) if implementation == "baseline" else CURRENT_CACHE.open(stream)
    with context as source:
        image = decoded_rgb(source)
        ordinary = None if implementation == "baseline" else CURRENT_CACHE.ordinary_pixels(image)
        prepared = aerial_region(image, ROAD_BOX, ordinary=ordinary)
        rgb = prepared.transpose(2, 0, 1)[None]
        return pixels_module.quantized_pixels(pixels_module.area_pixels(rgb, 12))[0].transpose(1, 2, 0)


def detailed_prepare(stream):
    stages = {}
    start = perf_counter()
    if isinstance(stream, (str, Path)):
        stream = Path(stream)
    stream_open = perf_counter()
    stream = stream.open("rb")
    stages["open_file_ms"] = (perf_counter() - stream_open) * 1000
    opened = perf_counter()
    source = Image.open(stream)
    stages["image_open_ms"] = (perf_counter() - opened) * 1000
    decoded = perf_counter()
    image = decoded_rgb(source)
    image.load()
    stages["jpeg_decode_ms"] = (perf_counter() - decoded) * 1000
    region = perf_counter()
    prepared = aerial_region(image, ROAD_BOX)
    stages["aerial_region_total_ms"] = (perf_counter() - region) * 1000
    transposed = perf_counter()
    rgb = prepared.transpose(2, 0, 1)[None]
    stages["transpose_view_ms"] = (perf_counter() - transposed) * 1000
    area = perf_counter()
    resized = BASELINE.area_pixels(rgb, 12)
    stages["area_pixels_ms"] = (perf_counter() - area) * 1000
    quantized = perf_counter()
    result = BASELINE.quantized_pixels(resized)[0].transpose(1, 2, 0)
    stages["quantize_and_hwc_ms"] = (perf_counter() - quantized) * 1000
    stages["total_ms"] = (perf_counter() - start) * 1000
    source.close()
    stream.close()
    return result, stages


def detailed_resize(stream):
    with Image.open(stream) as source:
        image = decoded_rgb(source)
        image.load()
    stages = {}
        # Ordinary 32x32 view used as context, with its final uint8 array copy.
    start = perf_counter()
    ordinary = frame(image, ORDINARY)
    stages["ordinary_lanczos_32_ms"] = (perf_counter() - start) * 1000
    # The exact crop/patch dimensions used by aerial_detail(..., margin=1.24).
    image_width, image_height = image.size
    left, top, width, height = ROAD_BOX
    mark = ((left + width / 2) / image_width, (top + height / 2) / image_height,
            width / image_width, height / image_height, 1.)
    view, size = crop_extent(mark, 1.24, .04, True)
    start = perf_counter()
    patch = frame(image, view, size)
    stages["detail_lanczos_patch_ms"] = (perf_counter() - start) * 1000
    start = perf_counter()
    blended = blend_context(ordinary, patch)
    stages["blend_context_ms"] = (perf_counter() - start) * 1000
    return blended, stages


def summarize(values):
    ordered = sorted(values)
    return {"n": len(values), "median_ms": float(np.median(ordered)),
            "p95_ms": float(np.percentile(ordered, 95)),
            "min_ms": min(ordered), "max_ms": max(ordered), "samples_ms": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=("baseline", "current"), default="baseline")
    parser.add_argument("--iterations", type=int, default=31)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--photo", type=Path, default=NIGHT_PHOTO)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        parser.error("iterations must be positive and warmup non-negative")
    output = args.output or BENCH / f"baseline_profile_{args.implementation}.json"
    if BENCH.resolve() not in output.resolve().parents:
        parser.error("output must remain beneath this benchmark directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with args.photo.open("rb") as stream:
        reference = prepare(stream, "baseline")
    values = []
    for index in range(args.warmup + args.iterations):
        with args.photo.open("rb") as stream:
            start = perf_counter()
            actual = prepare(stream, args.implementation)
            elapsed = (perf_counter() - start) * 1000
        np.testing.assert_array_equal(actual, reference)
        if index >= args.warmup:
            values.append(elapsed)
    details = []
    for _ in range(7):
        _, stages = detailed_prepare(args.photo)
        details.append(stages)
    resize_details = []
    for _ in range(7):
        _, stages = detailed_resize(args.photo)
        resize_details.append(stages)
    profiler = cProfile.Profile()
    with args.photo.open("rb") as stream:
        profiler.enable()
        prepare(stream, args.implementation)
        profiler.disable()
    profile_stream = io.StringIO()
    pstats.Stats(profiler, stream=profile_stream).strip_dirs().sort_stats("cumulative").print_stats(35)
    report = {"photo": str(args.photo), "photo_bytes": args.photo.stat().st_size,
              "implementation": args.implementation, "iterations": args.iterations,
              "warmup": args.warmup, "int8_shape": list(reference.shape),
              "int8_sha256": __import__("hashlib").sha256(reference.tobytes()).hexdigest(),
              "baseline_equal": True, "timing": summarize(values),
              "detail_stage_median_ms": {key: float(np.median([row[key] for row in details]))
                                        for key in details[0]},
              "resize_stage_median_ms": {key: float(np.median([row[key] for row in resize_details]))
                                        for key in resize_details[0]},
              "detail_stage_samples": details, "resize_stage_samples": resize_details,
              "cprofile": profile_stream.getvalue()}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("implementation", "timing", "detail_stage_median_ms",
                                                    "resize_stage_median_ms", "int8_sha256")},
                     ensure_ascii=False, indent=2))
    print(report["cprofile"])


if __name__ == "__main__":
    main()
