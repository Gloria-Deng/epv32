"""Shared original-photo preparation for the normal road inference entry."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from cifar_pixels import area_pixels, quantized_pixels


ROOT = Path(__file__).resolve().parents[2]
LOCATOR_STUDY = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"


class DecodedImageCache:

    def __init__(self, decode, max_bytes=128 * 1024 * 1024, enabled=True, ordinary_frame=None,
                 locator_input=None):
        self.decode = decode
        self.ordinary_frame = ordinary_frame
        self.locator_input = locator_input
        self.max_bytes = max_bytes
        self.enabled = enabled
        self.image = None
        self.source = None
        self.digest = None
        self.ordinary = None
        self.ordinary_hits = self.ordinary_misses = 0
        self.locator_key = None
        self.locator_value = None
        self.locator_hits = self.locator_misses = 0
        self.hits = self.misses = 0

    def ordinary_pixels(self, image):
        if not self.enabled or self.image is not image or self.ordinary_frame is None:
            return self.ordinary_frame(image)
        if self.ordinary is None:
            self.ordinary = self.ordinary_frame(image)
            self.ordinary_misses += 1
        else:
            self.ordinary_hits += 1
        return self.ordinary

    def locator_pixels(self, image, side, view=None):
        if not self.enabled or self.image is not image or self.locator_input is None:
            return self.locator_input(image, side, view)
        key = (self.digest, side, None if view is None else tuple(view))
        if key == self.locator_key and self.locator_value is not None:
            self.locator_hits += 1
            return self.locator_value
        self.locator_value = self.locator_input(image, side, view)
        self.locator_key = key
        self.locator_misses += 1
        return self.locator_value

    @contextmanager
    def open(self, stream):
        from PIL import Image

        if not self.enabled:
            with Image.open(stream) as source:
                yield self.decode(source)
            return
        encoded = stream.read()
        digest = hashlib.sha256(encoded).digest()
        if digest == self.digest and self.image is not None:
            self.hits += 1
            yield self.image
            return
        self.misses += 1
        source = Image.open(BytesIO(encoded))
        image = self.decode(source)
        width, height = image.size
        if width * height * 3 > self.max_bytes:
            with source:
                yield image
            return
        image.load()
        previous, previous_source = self.image, self.source
        self.image, self.source, self.digest = image, source, digest
        self.ordinary = None
        self.locator_key = None
        self.locator_value = None
        if previous is not None:
            previous.close()
        if previous_source is not None:
            previous_source.close()
        try:
            yield image
        finally:
            if self.image is not image:
                image.close()
                source.close()


def parallel_auto_inputs(image_cache, detector, image, window):
    with ThreadPoolExecutor(max_workers=2) as pool:
        ordinary = pool.submit(image_cache.ordinary_pixels, image)
        locator = pool.submit(detector.prepare_input, image, window, image_cache)
        return ordinary.result(), locator.result()


def deduplicate_candidate_indices(boxes, confidence, minimum_confidence=.20, overlap=.50):
    order = sorted((index for index, score in enumerate(confidence) if score >= minimum_confidence),
                   key=lambda index: (-float(confidence[index]), index))
    kept = []
    for index in order:
        box = np.asarray(boxes[index], dtype=float)
        duplicate = False
        for previous in kept:
            other = np.asarray(boxes[previous], dtype=float)
            left = max(box[0] - box[2] / 2, other[0] - other[2] / 2)
            right = min(box[0] + box[2] / 2, other[0] + other[2] / 2)
            top = max(box[1] - box[3] / 2, other[1] - other[3] / 2)
            bottom = min(box[1] + box[3] / 2, other[1] + other[3] / 2)
            intersection = max(0., right - left) * max(0., bottom - top)
            union = box[2] * box[3] + other[2] * other[3] - intersection
            if union > 0 and intersection / union >= overlap:
                duplicate = True
                break
        if not duplicate:
            kept.append(index)
    return kept


class RoadPreparation:

    def __init__(self, mode, locator_model=None, road_box=None, aerial_visdrone_model=None,
                 aerial_target=None, locator_device=None, use_image_cache=True, threads=None,
                 max_objects=1, road_box_mode="legacy"):
        if max_objects not in (1, 2, 3):
            raise ValueError("max_objects must be 1, 2 or 3")
        self.max_objects = max_objects
        sys.path.insert(0, str(LOCATOR_STUDY))
        from aerial_crop import AERIAL_EXTENT, aerial_detail, aerial_region_geometry, centered_detection, centered_window
        from reference_locator import ReferenceLocator, locator_input
        from subject_detail import detail
        from vehicle_locator import decoded_rgb, ordinary_frame, selected_view, with_context

        self._aerial_detail = aerial_detail
        self._aerial_region_geometry = aerial_region_geometry
        self._centered_detection = centered_detection
        self._centered_window = centered_window
        self._AERIAL_EXTENT = AERIAL_EXTENT
        self._detail = detail
        self._selected_view = selected_view
        self._with_context = with_context
        self.mode = mode
        self.road_box = road_box
        self.road_box_mode = road_box_mode
        self.aerial_target = aerial_target
        self.interior = 26 if mode == "context" else 32
        self.image_cache = DecodedImageCache(decoded_rgb, ordinary_frame=ordinary_frame,
                                            locator_input=locator_input, enabled=use_image_cache)
        self.detector = None
        self.aerial_detector = None
        self.last_selection = {"found": False, "chosen": (.5, .5, 1., 1., 0.),
                               "chosen_pixels": (0., 0., 0., 0.),
                               "candidate_pixels": [], "candidate_confidence": [],
                               "chosen_candidate_index": -1, "forward_calls": 0}
        self.last_timings = {}
        self.last_rgb = None
        self.forward_calls = 0
        self._candidate_cache_key = None
        self._candidate_cache_value = None
        self.candidate_cache_hits = 0
        self.candidate_cache_misses = 0
        self.last_candidate_cache_hit = False
        self._captured_boxes = np.empty((0, 4))
        self._captured_confidence = np.empty(0)
        if not road_box:
            if aerial_visdrone_model:
                from aerovision_locator import AERIAL_INPUT, VisDroneLocator

                self._AERIAL_INPUT = AERIAL_INPUT
                self.aerial_detector = VisDroneLocator(
                    aerial_visdrone_model, directml_device=locator_device,
                    input_size=AERIAL_INPUT if locator_device is not None else None)
            else:
                model = locator_model or LOCATOR_STUDY / "yolox_nano.onnx"
                self.detector = ReferenceLocator(
                    model, optimized=True, threads=threads or min(6, os.cpu_count() or 1),
                    directml_device=locator_device, input_cache=self.image_cache)
                original = self.detector.vehicle_boxes

                def captured(image, view=None, input_cache=None):
                    key = (self.image_cache.digest, image.size, None if view is None else tuple(view))
                    cacheable = self.image_cache.enabled and self.image_cache.image is image
                    if cacheable and key == self._candidate_cache_key and self._candidate_cache_value is not None:
                        self.candidate_cache_hits += 1
                        self.last_candidate_cache_hit = True
                        self._captured_boxes, self._captured_confidence = self._candidate_cache_value
                        return self._captured_boxes, self._captured_confidence
                    self.forward_calls += 1
                    self.candidate_cache_misses += 1
                    self.last_candidate_cache_hit = False
                    boxes, confidence = original(image, view, input_cache=input_cache)
                    self._captured_boxes = boxes
                    self._captured_confidence = confidence
                    if cacheable:
                        self._candidate_cache_key = key
                        self._candidate_cache_value = (boxes, confidence)
                    return boxes, confidence

                self.detector.vehicle_boxes = captured

    def prepare(self, stream, size):
        from vehicle_locator import decoded_rgb

        started = perf_counter()
        target_supported = None
        self.last_candidate_cache_hit = False
        self._captured_boxes = np.empty((0, 4))
        self._captured_confidence = np.empty(0)
        self.last_selection = {"found": False, "chosen": (.5, .5, 1., 1., 0.),
                               "chosen_pixels": (0., 0., 0., 0.),
                               "candidate_pixels": [], "candidate_confidence": [],
                               "chosen_candidate_index": -1, "forward_calls": self.forward_calls}
        with self.image_cache.open(stream) as image:
            decoded = perf_counter()
            if (self.mode == "aerial" and self.detector is not None and self.image_cache.image is image
                    and self.image_cache.ordinary is None):
                ordinary, _ = parallel_auto_inputs(
                    self.image_cache, self.detector, image, self._centered_window(self._AERIAL_EXTENT))
            else:
                ordinary = self.image_cache.ordinary_pixels(image)
            inputs_ready = perf_counter()
            if self.road_box:
                located = perf_counter()
                box, mark, bounds = self._aerial_region_geometry(image.size, self.road_box, self.road_box_mode)
                prepared = self._aerial_detail(image, mark, .20, ordinary=ordinary, bounds=bounds)
                self._record_manual_box(image.size, box, mark)
            elif self.aerial_detector:
                if self.aerial_target:
                    box, target_supported = self.aerial_detector.locate_target(
                        image, self._AERIAL_INPUT, self.aerial_target)
                else:
                    box = self.aerial_detector.locate(image, self._AERIAL_INPUT)
                located = perf_counter()
                self._record_selection(image.size, box)
                prepared = self._aerial_detail(image, box, .20, ordinary=ordinary)
            elif self.mode == "aerial":
                chosen, _ = self._centered_detection(
                    self.detector, image, self._AERIAL_EXTENT, input_cache=self.image_cache)
                located = perf_counter()
                self._record_selection(image.size, chosen)
                prepared = self._aerial_detail(image, chosen, .20, ordinary=ordinary)
            elif self.mode == "detail":
                estimate = self.detector.locate_box(image)
                located = perf_counter()
                self._record_estimate(image.size, estimate, .45, square=False)
                prepared = self._detail(image, estimate, ordinary=ordinary)
            else:
                estimate = self.detector.locate(image)
                located = perf_counter()
                view = self._selected_view(estimate, 1.35, .45)
                self._record_estimate(image.size, (*estimate[:3], estimate[2], estimate[3]), .45, square=True)
                prepared = self._with_context(image, view, ordinary, self.interior)
            cropped = perf_counter()
        self.last_rgb = prepared
        rgb = prepared.transpose(2, 0, 1)[None]
        pixels = quantized_pixels(area_pixels(rgb, size))[0].transpose(1, 2, 0)
        done = perf_counter()
        self.last_timings = {
            "read_decode_ms": (decoded - started) * 1000,
            "input_prepare_ms": (inputs_ready - decoded) * 1000,
            "locate_ms": (located - inputs_ready) * 1000,
            "crop_ms": (cropped - located) * 1000,
            "quantize_ms": (done - cropped) * 1000,
            "prepare_ms": (done - started) * 1000,
            "candidate_cache_hit": int(self.last_candidate_cache_hit),
        }
        return pixels, target_supported

    def prepare_objects(self, stream, size):
        if self.mode != "aerial" or self.road_box or self.aerial_detector:
            raise ValueError("prepare_objects currently supports the automatic aerial entry only")
        started = perf_counter()
        self.last_candidate_cache_hit = False
        self._captured_boxes = np.empty((0, 4))
        self._captured_confidence = np.empty(0)
        self.last_selection = {"found": False, "chosen": (.5, .5, 1., 1., 0.),
                               "chosen_pixels": (0., 0., 0., 0.),
                               "candidate_pixels": [], "candidate_confidence": [],
                               "chosen_candidate_index": -1, "forward_calls": self.forward_calls}
        with self.image_cache.open(stream) as image:
            decoded = perf_counter()
            if (self.image_cache.image is image and self.image_cache.ordinary is None):
                ordinary, _ = parallel_auto_inputs(
                    self.image_cache, self.detector, image, self._centered_window(self._AERIAL_EXTENT))
            else:
                ordinary = self.image_cache.ordinary_pixels(image)
            inputs_ready = perf_counter()
            chosen, _ = self._centered_detection(
                self.detector, image, self._AERIAL_EXTENT, input_cache=self.image_cache)
            located = perf_counter()
            ranked = deduplicate_candidate_indices(self._captured_boxes, self._captured_confidence)
            if self.max_objects == 1:
                self._record_selection(image.size, chosen)
                indices = [self.last_selection["chosen_candidate_index"]] if self.last_selection["found"] else []
                fallback = not indices
            else:
                indices = ranked[:self.max_objects]
                fallback = not indices
            selections = []
            crops = []
            if fallback:
                self._record_selection(image.size, chosen)
                selection = dict(self.last_selection)
                selection.update(object_index=0, is_fallback=True)
                selections.append(selection)
                crops.append(self._aerial_detail(image, chosen, .20, ordinary=ordinary))
            else:
                from vehicle_locator import square_view_pixels

                def view_pixels(box):
                    x, y, w, h = box
                    x0, y0, x1, y1 = square_view_pixels(
                        image.size, (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
                    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)

                candidate_pixels = [view_pixels(candidate) for candidate in self._captured_boxes]
                for object_index, candidate_index in enumerate(indices):
                    box = tuple(map(float, self._captured_boxes[candidate_index]))
                    confidence = float(self._captured_confidence[candidate_index])
                    if self.max_objects == 1:
                        selection = dict(self.last_selection)
                        selection.update(object_index=0, is_fallback=False)
                        selections.append(selection)
                        crops.append(self._aerial_detail(image, chosen, .20, ordinary=ordinary))
                        continue
                    selection = {
                        "candidate_pixels": candidate_pixels,
                        "candidate_confidence": self._captured_confidence.tolist(),
                        "chosen_candidate_index": candidate_index,
                        "chosen": (*box, confidence),
                        "chosen_pixels": candidate_pixels[candidate_index],
                        "found": True, "manual": False, "forward_calls": self.forward_calls,
                        "image_size": image.size, "object_index": object_index, "is_fallback": False,
                    }
                    selections.append(selection)
                    crops.append(self._aerial_detail(image, (*box, float(self._captured_confidence[candidate_index])),
                                                     .20, ordinary=ordinary))
            cropped = perf_counter()
        self.last_selection = selections[0]
        self.last_object_selections = selections
        self.last_rgb = crops[0]
        results = []
        for selection, prepared in zip(selections, crops, strict=True):
            rgb = prepared.transpose(2, 0, 1)[None]
            pixels = quantized_pixels(area_pixels(rgb, size))[0].transpose(1, 2, 0)
            results.append({"pixels": pixels, "selection": selection, "target_supported": None})
        done = perf_counter()
        self.last_timings = {
            "read_decode_ms": (decoded - started) * 1000,
            "input_prepare_ms": (inputs_ready - decoded) * 1000,
            "locate_ms": (located - inputs_ready) * 1000,
            "crop_ms": (cropped - located) * 1000,
            "quantize_ms": (done - cropped) * 1000,
            "prepare_ms": (done - started) * 1000,
            "candidate_cache_hit": int(self.last_candidate_cache_hit),
        }
        return results

    prepare_many = prepare_objects

    def _record_manual_box(self, size, box, chosen):
        self.last_selection = {
            "candidate_pixels": [], "candidate_confidence": [], "chosen_candidate_index": -1,
            "chosen": tuple(map(float, chosen)), "chosen_pixels": box,
            "found": True, "manual": True, "forward_calls": self.forward_calls, "image_size": size,
        }

    def _record_estimate(self, size, estimate, minimum_confidence, square):
        from vehicle_locator import square_view_pixels

        def pixels(box):
            center_x, center_y, width, height = box
            if square:
                width = height = max(width, height)
            x0, y0, x1, y1 = square_view_pixels(
                size, (center_x - width / 2, center_y - height / 2,
                       center_x + width / 2, center_y + height / 2))
            return x0, y0, x1 - x0, y1 - y0

        self.last_selection = {
            "candidate_pixels": [pixels(box) for box in self._captured_boxes],
            "candidate_confidence": self._captured_confidence.tolist(),
            "chosen_candidate_index": next((index for index, box in enumerate(self._captured_boxes)
                                            if np.array_equal(box, np.asarray(estimate[:4]))), -1),
            "chosen": tuple(map(float, estimate)), "chosen_pixels": pixels(estimate[:4]),
            "found": bool(estimate[4] >= minimum_confidence and min(estimate[2:4]) > 0),
            "manual": False, "forward_calls": self.forward_calls, "image_size": size,
        }

    def _record_selection(self, size, chosen):
        from vehicle_locator import square_view_pixels

        def pixels(box):
            x, y, w, h = box
            x0, y0, x1, y1 = square_view_pixels(size, (x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            return x0, y0, x1 - x0, y1 - y0

        candidate_pixels = [pixels(box) for box in self._captured_boxes]
        found = bool(chosen[4] >= .20 and min(chosen[2:4]) > 0)
        chosen_index = next((index for index, box in enumerate(self._captured_boxes)
                             if np.array_equal(box, np.asarray(chosen[:4]))), -1)
        self.last_selection = {
            "candidate_pixels": candidate_pixels,
            "candidate_confidence": self._captured_confidence.tolist(),
            "chosen_candidate_index": chosen_index,
            "chosen": tuple(map(float, chosen)),
            "chosen_pixels": pixels(chosen[:4]),
            "found": found,
            "forward_calls": self.forward_calls,
            "image_size": size,
        }
