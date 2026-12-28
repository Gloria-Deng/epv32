"""Validate decoded-image reuse against the untouched road pipeline and model."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

from profile_host_prep import BASELINE, BENCH, NIGHT_PHOTO, ROAD_BOX, ROOT
from run_shared_inference import DecodedImageCache
from vehicle_locator import decoded_rgb, ordinary_frame
from reference_locator import locator_input
from aerial_crop import aerial_region
from subject_detail import crop_extent

sys.path.insert(0, str(ROOT / "tools"))
from eval_cifar_flip import CLASSES, image_reference


def pixels_from(image):
    return BASELINE.quantized_pixels(BASELINE.area_pixels(image.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)


def box_metadata(image):
    left, top, width, height = ROAD_BOX
    image_width, image_height = image.size
    mark = ((left + width / 2) / image_width, (top + height / 2) / image_height,
            width / image_width, height / image_height, 1.)
    view, size = crop_extent(mark, 1.24, .04, True)
    return {"normalized_mark": mark, "crop_view": view, "patch_size": size}


def fallback_checks():
    assets = BENCH / "test_assets"
    assets.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261206)
    rgb = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    base = Image.fromarray(rgb)
    paths = {}
    base.save(assets / "rgb.png")
    paths["png"] = assets / "rgb.png"
    base.save(assets / "rgb.webp", quality=90)
    paths["webp"] = assets / "rgb.webp"
    base.save(assets / "rgb.jpg", quality=91)
    paths["jpeg"] = assets / "rgb.jpg"
    base.convert("L").save(assets / "gray.jpg", quality=91)
    paths["grayscale_jpeg"] = assets / "gray.jpg"
    base.convert("CMYK").save(assets / "cmyk.jpg", quality=91)
    paths["cmyk_jpeg"] = assets / "cmyk.jpg"
    exif = Image.Exif()
    exif[274] = 6
    base.save(assets / "rotated.jpg", quality=91, exif=exif)
    paths["rotated_jpeg"] = assets / "rotated.jpg"
    rows = []
    for name, path in paths.items():
        with path.open("rb") as stream, Image.open(stream) as source:
            reference = np.asarray(decoded_rgb(source)).copy()
        cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame,
                                  locator_input=locator_input)
        with path.open("rb") as stream, cache.open(stream) as image:
            actual = np.asarray(decoded_rgb(image)).copy()
        with path.open("rb") as stream, cache.open(stream) as image:
            repeated = np.asarray(decoded_rgb(image)).copy()
            first_ordinary = cache.ordinary_pixels(image).copy()
        with path.open("rb") as stream, cache.open(stream) as image:
            second_ordinary = cache.ordinary_pixels(image).copy()
        np.testing.assert_array_equal(first_ordinary, second_ordinary)
        np.testing.assert_array_equal(first_ordinary, ordinary_frame(image))
        np.testing.assert_array_equal(actual, reference)
        np.testing.assert_array_equal(repeated, reference)
        assert cache.ordinary_hits == 1 and cache.ordinary_misses == 1
        rows.append({"case": name, "equal": True, "cache_hits": cache.hits, "cache_misses": cache.misses,
                     "ordinary_hits": cache.ordinary_hits, "ordinary_misses": cache.ordinary_misses})
    # Same path with changed bytes must miss, even when path and size are unchanged.
    changing = assets / "changing.png"
    base.save(changing)
    cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame)
    with changing.open("rb") as stream, cache.open(stream) as image:
        first = np.asarray(image).copy()
        first_ordinary = cache.ordinary_pixels(image).copy()
    Image.fromarray(255 - rgb).save(changing)
    with changing.open("rb") as stream, cache.open(stream) as image:
        second = np.asarray(image).copy()
        second_ordinary = cache.ordinary_pixels(image).copy()
    assert cache.misses == 2 and not np.array_equal(first, second)
    assert cache.ordinary_misses == 2 and not np.array_equal(first_ordinary, second_ordinary)
    # Byte budget and disabled mode must both avoid retaining an image.
    with changing.open("rb") as stream:
        tiny = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame, max_bytes=1)
        with tiny.open(stream) as image:
            np.asarray(image)
            tiny.ordinary_pixels(image)
        assert tiny.image is None and tiny.ordinary is None
    disabled = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame, enabled=False)
    for _ in range(2):
        with changing.open("rb") as stream, disabled.open(stream) as image:
            np.asarray(image)
            disabled.ordinary_pixels(image)
    assert disabled.image is None and disabled.ordinary is None
    assert disabled.hits == disabled.misses == disabled.ordinary_hits == disabled.ordinary_misses == 0
    return rows


def auto_locator_check(reference):
    from aerial_crop import AERIAL_EXTENT, aerial_detail, aerial_frame, centered_box
    from reference_locator import ReferenceLocator, locator_input
    study = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"

    class CountingDetector:
        def __init__(self):
            self.inner = ReferenceLocator(study / "yolox_nano.onnx", optimized=True,
                                          threads=min(6, __import__("os").cpu_count() or 1))
            self.calls = 0
            self.forward_calls = 0
            forward = self.inner.forward

            def counted_forward(blob):
                self.forward_calls += 1
                return forward(blob)

            self.inner.forward = counted_forward

        def vehicle_boxes(self, image, view=None, input_cache=None):
            self.calls += 1
            return self.inner.vehicle_boxes(image, view, input_cache=input_cache)

    results = []
    for implementation in ("baseline", "current"):
        detector = CountingDetector()
        cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame,
                                  locator_input=locator_input)
        with NIGHT_PHOTO.open("rb") as stream:
            context = Image.open(stream) if implementation == "baseline" else cache.open(stream)
            with context as source:
                image = decoded_rgb(source)
                image.load()
                box = centered_box(detector, image, AERIAL_EXTENT,
                                   input_cache=cache if implementation == "current" else None)
                first = aerial_frame(
                    detector, image,
                    ordinary=cache.ordinary_pixels(image) if implementation == "current" else None,
                    input_cache=cache if implementation == "current" else None).copy()
                second = aerial_frame(
                    detector, image,
                    ordinary=cache.ordinary_pixels(image) if implementation == "current" else None,
                    input_cache=cache if implementation == "current" else None).copy()
                if implementation == "current":
                    detector.inner.input_cache = cache
                detected_box = detector.inner.locate_box(image)
                detected_detail = aerial_detail(
                    image, detected_box, .20,
                    ordinary=cache.ordinary_pixels(image) if implementation == "current" else None).copy()
        np.testing.assert_array_equal(first, second)
        auto_pixels = pixels_from(first)
        auto_scores = reference(auto_pixels[None])
        assert detector.calls == 3
        assert detector.forward_calls == 4
        results.append({"box": box, "frame": first, "locator_calls": detector.calls,
                        "forward_calls": detector.forward_calls,
                        "detected_box": detected_box, "detected_detail": detected_detail,
                        "auto_pixels": auto_pixels, "auto_scores": auto_scores,
                        "ordinary_hits": cache.ordinary_hits, "ordinary_misses": cache.ordinary_misses,
                        "locator_hits": cache.locator_hits, "locator_misses": cache.locator_misses})
    np.testing.assert_array_equal(results[0]["box"], results[1]["box"])
    np.testing.assert_array_equal(results[0]["frame"], results[1]["frame"])
    np.testing.assert_array_equal(results[0]["detected_box"], results[1]["detected_box"])
    np.testing.assert_array_equal(results[0]["detected_detail"], results[1]["detected_detail"])
    np.testing.assert_array_equal(results[0]["auto_pixels"], results[1]["auto_pixels"])
    np.testing.assert_array_equal(results[0]["auto_scores"], results[1]["auto_scores"])
    return {"baseline_box": results[0]["box"], "current_box": results[1]["box"], "equal": True,
            "auto_int8_sha256": hashlib.sha256(results[0]["auto_pixels"].tobytes()).hexdigest(),
            "auto_label": CLASSES[int(results[0]["auto_scores"].argmax())],
            "auto_int8_and_scores_equal": True,
            "baseline_detected_box": results[0]["detected_box"],
            "current_detected_box": results[1]["detected_box"],
            "detected_detail_equal": True,
            "baseline_locator_calls": results[0]["locator_calls"],
            "current_locator_calls": results[1]["locator_calls"],
            "baseline_forward_calls": results[0]["forward_calls"],
            "current_forward_calls": results[1]["forward_calls"],
            "current_ordinary_hits": results[1]["ordinary_hits"],
            "current_ordinary_misses": results[1]["ordinary_misses"],
            "current_locator_hits": results[1]["locator_hits"],
            "current_locator_misses": results[1]["locator_misses"],
            "repeated_auto_frames_equal": True}


def known_box_repeat_check(reference):
    cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame)
    outputs = []
    for _ in range(3):
        with NIGHT_PHOTO.open("rb") as stream, cache.open(stream) as source:
            image = decoded_rgb(source)
            ordinary = cache.ordinary_pixels(image)
            pixels = pixels_from(aerial_region(image, ROAD_BOX, ordinary=ordinary))
            scores = reference(pixels[None])
            outputs.append((pixels.copy(), scores.copy()))
    for pixels, scores in outputs[1:]:
        np.testing.assert_array_equal(pixels, outputs[0][0])
        np.testing.assert_array_equal(scores, outputs[0][1])
    assert cache.hits == 2 and cache.misses == 1
    assert cache.ordinary_hits == 2 and cache.ordinary_misses == 1
    return {"requests": 3, "cache_hits": cache.hits, "cache_misses": cache.misses,
            "ordinary_hits": cache.ordinary_hits, "ordinary_misses": cache.ordinary_misses,
            "all_int8_and_scores_equal": True,
            "int8_sha256": hashlib.sha256(outputs[0][0].tobytes()).hexdigest(),
            "label": CLASSES[int(outputs[0][1].argmax())]}


def locator_cache_check():
    cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame,
                              locator_input=locator_input)
    view = (.1, .2, .8, .9)
    with NIGHT_PHOTO.open("rb") as stream, cache.open(stream) as image:
        cases = [(416, None), (416, None), (416, view), (208, view)]
        for side, selected_view in cases:
            actual = cache.locator_pixels(image, side, selected_view)
            expected = locator_input(image, side, selected_view)
            np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.float32 and actual.shape == (1, 3, 208, 208)
    assert cache.locator_hits == 1 and cache.locator_misses == 3
    disabled = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame,
                                 locator_input=locator_input, enabled=False)
    with NIGHT_PHOTO.open("rb") as stream, disabled.open(stream) as image:
        for _ in range(2):
            disabled.locator_pixels(image, 416, view)
    assert disabled.locator_value is None
    assert disabled.locator_hits == disabled.locator_misses == 0
    return {"content_side_view_key_checks": 4, "hits": cache.locator_hits,
            "misses": cache.locator_misses, "disabled_retains_nothing": True,
            "dtype": "float32", "shape": [1, 3, 208, 208]}


def parallel_input_check(reference):
    from aerial_crop import AERIAL_EXTENT, aerial_frame, centered_window
    from reference_locator import ReferenceLocator
    from run_shared_inference import parallel_auto_inputs
    study = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"
    detector = ReferenceLocator(study / "yolox_nano.onnx", optimized=True,
                                threads=min(6, __import__("os").cpu_count() or 1))
    forward = detector.forward
    calls = 0

    def counted_forward(blob):
        nonlocal calls
        calls += 1
        return forward(blob)

    detector.forward = counted_forward
    cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame,
                              locator_input=locator_input)
    with NIGHT_PHOTO.open("rb") as stream, cache.open(stream) as image:
        ordinary, blob = parallel_auto_inputs(cache, detector, image, centered_window(AERIAL_EXTENT))
        assert calls == 0
        np.testing.assert_array_equal(ordinary, ordinary_frame(image))
        np.testing.assert_array_equal(blob, locator_input(image, detector.side, centered_window(AERIAL_EXTENT)))
        serial_frame = aerial_frame(detector, image, ordinary=ordinary_frame(image))
        parallel_frame = aerial_frame(detector, image, ordinary=ordinary, input_cache=cache)
    assert calls == 2
    np.testing.assert_array_equal(serial_frame, parallel_frame)
    serial_pixels = pixels_from(serial_frame)
    parallel_pixels = pixels_from(parallel_frame)
    np.testing.assert_array_equal(serial_pixels, parallel_pixels)
    np.testing.assert_array_equal(reference(serial_pixels[None]), reference(parallel_pixels[None]))
    return {"onnx_calls_during_prepare": 0, "onnx_calls_total": calls,
            "ordinary_misses": cache.ordinary_misses, "locator_misses": cache.locator_misses,
            "locator_hits": cache.locator_hits, "frame_int8_scores_equal": True,
            "int8_sha256": hashlib.sha256(serial_pixels.tobytes()).hexdigest()}


def main():
    photo_dir = Path("E:/codexproject/epv32_night_vehicle_20261205/traffic/photos")
    photos = sorted(photo_dir.glob("*.JPG"))
    if not photos:
        raise RuntimeError(f"No night photos found beneath {photo_dir}")
    size, reference = image_reference(ROOT / "03_实验与结果/results/bench/image_night_vehicle_20261205/weights/night_truck", True)
    assert size == 12
    cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame)
    rows = []
    for path in photos:
        with path.open("rb") as stream, Image.open(stream) as source:
            baseline_image = decoded_rgb(source)
            baseline_rgb = np.asarray(baseline_image).copy()
            baseline_box = box_metadata(baseline_image)
        baseline_pixels = pixels_from(aerial_region(baseline_image, ROAD_BOX))
        baseline_scores = reference(baseline_pixels[None])
        with path.open("rb") as stream, cache.open(stream) as source:
            current_image = decoded_rgb(source)
            current_rgb = np.asarray(current_image).copy()
            current_box = box_metadata(current_image)
            ordinary = cache.ordinary_pixels(current_image)
            np.testing.assert_array_equal(ordinary, ordinary_frame(current_image))
        current_pixels = pixels_from(aerial_region(current_image, ROAD_BOX, ordinary=ordinary))
        current_scores = reference(current_pixels[None])
        np.testing.assert_array_equal(current_rgb, baseline_rgb)
        np.testing.assert_array_equal(current_pixels, baseline_pixels)
        np.testing.assert_array_equal(current_scores, baseline_scores)
        assert current_box == baseline_box
        rows.append({"photo": path.name, "encoded_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "rgb_sha256": hashlib.sha256(baseline_rgb.tobytes()).hexdigest(),
                     "int8_sha256": hashlib.sha256(baseline_pixels.tobytes()).hexdigest(),
                     "different_rgb_bytes": 0, "different_int8_bytes": 0,
                     "box_equal": True, "label_baseline": CLASSES[int(baseline_scores.argmax())],
                     "label_current": CLASSES[int(current_scores.argmax())], "label_equal": True})
    report = {"photo_directory": str(photo_dir), "photo_count": len(rows),
              "model": "03_实验与结果/results/bench/image_night_vehicle_20261205/weights/night_truck",
              "all_rgb_bytes_equal": True, "all_int8_bytes_equal": True,
              "all_boxes_equal": True, "all_scores_and_labels_equal": True,
              "cache_hits": cache.hits, "cache_misses": cache.misses,
              "ordinary_hits": cache.ordinary_hits, "ordinary_misses": cache.ordinary_misses,
              "fallbacks": fallback_checks(), "auto_locator": auto_locator_check(reference),
              "known_box_repeated": known_box_repeat_check(reference),
              "locator_cache": locator_cache_check(), "parallel_input": parallel_input_check(reference),
              "photos": rows}
    (BENCH / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (BENCH / "validation_photos.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: value for key, value in report.items() if key != "photos"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
