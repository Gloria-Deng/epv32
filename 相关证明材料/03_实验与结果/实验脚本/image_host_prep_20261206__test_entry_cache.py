"""Smoke-test the actual CLI road closure with an in-process fake board."""

from contextlib import redirect_stdout
from functools import partial
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

from profile_host_prep import BENCH, NIGHT_PHOTO, ROOT, prepare
import run_shared_inference as entry


class FakeBoard:
    instances = []

    def __init__(self, *args, **kwargs):
        self.uploads = []
        self.closed = False
        self.__class__.instances.append(self)

    def run(self, image=None, **kwargs):
        if image is None:
            return {"shared_firmware": True, "clock_mhz": 30.303, "image_sizes": {"image10": 12}}
        self.uploads.append(image)
        return {"final_scores": [1.0] + [0.0] * 9, "prediction": 0, "image_cycles": 1,
                "inference_count": 1, "switch": {"firmware_written": False, "load_ms": 0.0}}

    def close(self):
        self.closed = True


class RecordingCache(entry.DecodedImageCache):
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__class__.instances.append(self)


def invoke(extra, known_box=True, max_bytes=None):
    old_argv = sys.argv
    old_board = entry.Board
    old_cache = entry.DecodedImageCache
    old_password = os.environ.get("EPV32_DEMO_PASSWORD")
    output = io.StringIO()
    try:
        entry.Board = FakeBoard
        entry.DecodedImageCache = RecordingCache if max_bytes is None else partial(RecordingCache, max_bytes=max_bytes)
        os.environ["EPV32_DEMO_PASSWORD"] = "not-a-real-credential"
        road_args = ["--road-framing", "aerial"]
        if known_box:
            road_args += ["--road-box", "1376.685", "811.0", "154.641", "54.0"]
        sys.argv = ["run_shared_inference.py", *road_args, "--timings", *extra,
                    str(NIGHT_PHOTO), str(NIGHT_PHOTO)]
        with redirect_stdout(output):
            entry.main()
    finally:
        sys.argv = old_argv
        entry.Board = old_board
        entry.DecodedImageCache = old_cache
        if old_password is None:
            os.environ.pop("EPV32_DEMO_PASSWORD", None)
        else:
            os.environ["EPV32_DEMO_PASSWORD"] = old_password
    board = FakeBoard.instances[-1]
    assert board.closed and len(board.uploads) == 2
    replies = [json.loads(line) for line in output.getvalue().splitlines() if line.startswith("{")]
    assert len(replies) == 2
    cache = RecordingCache.instances[-1]
    return board.uploads, replies, {"enabled": cache.enabled, "hits": cache.hits, "misses": cache.misses,
                                    "ordinary_hits": cache.ordinary_hits,
                                    "ordinary_misses": cache.ordinary_misses,
                                    "locator_hits": cache.locator_hits,
                                    "locator_misses": cache.locator_misses}


def main():
    with NIGHT_PHOTO.open("rb") as stream:
        reference = prepare(stream, "baseline").tobytes()
    FakeBoard.instances.clear()
    RecordingCache.instances.clear()
    original_parallel = entry.parallel_auto_inputs
    parallel_calls = 0

    def counted_parallel(*args, **kwargs):
        nonlocal parallel_calls
        parallel_calls += 1
        return original_parallel(*args, **kwargs)

    entry.parallel_auto_inputs = counted_parallel
    cached_uploads, cached_replies, cached_stats = invoke([])
    disabled_uploads, disabled_replies, disabled_stats = invoke(["--road-no-image-cache"])
    assert parallel_calls == 0
    assert cached_stats == {"enabled": True, "hits": 1, "misses": 1,
                            "ordinary_hits": 1, "ordinary_misses": 1,
                            "locator_hits": 0, "locator_misses": 0}
    assert disabled_stats == {"enabled": False, "hits": 0, "misses": 0,
                              "ordinary_hits": 0, "ordinary_misses": 0,
                              "locator_hits": 0, "locator_misses": 0}
    for uploads in (cached_uploads, disabled_uploads):
        for upload in uploads:
            assert upload == reference
    from PIL import Image
    from aerial_crop import aerial_frame
    from reference_locator import ReferenceLocator
    from vehicle_locator import decoded_rgb, ordinary_frame
    detector = ReferenceLocator(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx",
                                optimized=True, threads=min(6, __import__("os").cpu_count() or 1))
    with NIGHT_PHOTO.open("rb") as stream, Image.open(stream) as source:
        image = decoded_rgb(source)
        auto_frame = aerial_frame(detector, image, ordinary=ordinary_frame(image))
    auto_reference = (__import__("cifar_pixels").quantized_pixels(
        __import__("cifar_pixels").area_pixels(auto_frame.transpose(2, 0, 1)[None], 12))[0]
        .transpose(1, 2, 0).tobytes())
    auto_cached_uploads, auto_cached_replies, auto_cached_stats = invoke([], known_box=False)
    assert parallel_calls == 1
    auto_disabled_uploads, auto_disabled_replies, auto_disabled_stats = invoke(
        ["--road-no-image-cache"], known_box=False)
    assert parallel_calls == 1
    assert auto_cached_stats == {"enabled": True, "hits": 1, "misses": 1,
                                 "ordinary_hits": 1, "ordinary_misses": 1,
                                 "locator_hits": 2, "locator_misses": 1}
    assert auto_disabled_stats == {"enabled": False, "hits": 0, "misses": 0,
                                   "ordinary_hits": 0, "ordinary_misses": 0,
                                   "locator_hits": 0, "locator_misses": 0}
    oversized_uploads, _, _ = invoke([], known_box=False, max_bytes=1_000_000)
    for uploads in (auto_cached_uploads, auto_disabled_uploads, oversized_uploads):
        for upload in uploads:
            assert upload == auto_reference
    report = {"fake_board_only": True, "requests_per_mode": 2,
              "uploaded_bytes": len(reference),
              "uploaded_sha256": hashlib.sha256(reference).hexdigest(),
              "all_uploads_byte_equal_to_baseline": True,
              "cached_prepare_ms": [row["prepare_ms"] for row in cached_replies],
              "disabled_prepare_ms": [row["prepare_ms"] for row in disabled_replies],
              "cached_labels": [row["label"] for row in cached_replies],
              "disabled_labels": [row["label"] for row in disabled_replies],
              "cached_stats": cached_stats, "disabled_stats": disabled_stats,
              "auto_uploaded_bytes": len(auto_reference),
              "auto_uploaded_sha256": hashlib.sha256(auto_reference).hexdigest(),
              "auto_all_uploads_byte_equal_to_baseline": True,
              "auto_cached_prepare_ms": [row["prepare_ms"] for row in auto_cached_replies],
              "auto_disabled_prepare_ms": [row["prepare_ms"] for row in auto_disabled_replies],
              "auto_cached_stats": auto_cached_stats, "auto_disabled_stats": auto_disabled_stats,
              "parallel_prepare_calls": parallel_calls}
    entry.parallel_auto_inputs = original_parallel
    (BENCH / "entry_smoke.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
