"""Compare exact JPEG decoders and float/fixed-point resize candidates."""

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from profile_host_prep import NIGHT_PHOTO, ROOT
import sys
sys.path.insert(0, str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"))
from vehicle_locator import decoded_rgb


def timed(function, warmup=2, count=15):
    for _ in range(warmup):
        function()
    samples = []
    for _ in range(count):
        start = perf_counter()
        function()
        samples.append((perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95))}


def main():
    rows = []
    def pillow_decode():
        with Image.open(NIGHT_PHOTO) as source:
            return np.asarray(decoded_rgb(source))
    def cv_decode():
        encoded = np.fromfile(NIGHT_PHOTO, dtype=np.uint8)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1]
    reference = pillow_decode()
    for name, decode in (("pillow", pillow_decode), ("opencv", cv_decode)):
        actual = decode()
        row = {"decoder": name, "timing": timed(decode), "equal": bool(np.array_equal(reference, actual)),
               "different_rgb_bytes": int(np.count_nonzero(reference != actual)),
               "max_abs_rgb": int(np.abs(reference.astype(np.int16) - actual.astype(np.int16)).max())}
        rows.append(row)
        print(json.dumps(row))
        with Image.open(NIGHT_PHOTO) as source:
            photo = decoded_rgb(source)
            photo.load()
        from vehicle_locator import RESAMPLE
        rgb = np.asarray(photo.resize((32, 32), RESAMPLE))
        for method, interpolation in (("opencv_lanczos4", cv2.INTER_LANCZOS4),
                                      ("opencv_area", cv2.INTER_AREA),
                                      ("opencv_linear", cv2.INTER_LINEAR)):
            resized = cv2.resize(np.asarray(photo), (32, 32), interpolation=interpolation)
            difference = np.abs(resized.astype(np.int16) - rgb.astype(np.int16))
            row = {"resize": method, "timing": timed(lambda: cv2.resize(np.asarray(photo), (32, 32), interpolation=interpolation)),
                   "equal": bool(np.array_equal(resized, rgb)),
                   "different_rgb_bytes": int(np.count_nonzero(difference)),
                   "max_abs_rgb": int(difference.max())}
            rows.append(row)
            print(json.dumps(row))
    from profile_host_prep import BENCH
    (BENCH / "decoder_resize_probe.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
