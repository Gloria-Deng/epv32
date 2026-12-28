"""Locate road vehicles with a VisDrone-trained AeroVision YOLO11n export."""

import numpy as np
from PIL import Image

from aerial_selection import REQUESTED_EVIDENCE, base_priority, selected_box, target_priority
from reference_locator import onnx_session

AERIAL_INPUT = 640
VEHICLE_CLASSES = (3, 4, 5, 8)


class VisDroneLocator:
    def __init__(self, path, *, directml_device=None, input_size=None):
        dimensions = () if input_size is None else (("batch", 1), ("height", input_size), ("width", input_size))
        self.session = onnx_session(path, 5, False, directml_device, dimensions)
        self.name = self.session.get_inputs()[0].name

    def vehicle_candidates(self, photo, size):
        width, height = photo.size
        edge = min(width, height)
        left, top = (width - edge) / 2, (height - edge) / 2
        span = .76 * edge
        x, y = left + .12 * edge, top + .12 * edge
        rgb = photo.resize((size, size), Image.Resampling.BILINEAR, box=(x, y, x + span, y + span))
        data = np.empty((1, 3, size, size), dtype=np.float32)
        np.divide(np.asarray(rgb).transpose(2, 0, 1), np.float32(255), dtype=np.float32, out=data[0])
        predictions = self.session.run(None, {self.name: data})[0][0].T
        class_scores = predictions[:, 4:]
        confidence = class_scores.max(axis=1)
        vehicles = np.isin(class_scores.argmax(axis=1), VEHICLE_CLASSES) & (confidence >= .10)
        boxes = predictions[vehicles, :4] / size
        low = np.clip(boxes[:, :2] - boxes[:, 2:] / 2, 0, 1) * .76 + .12
        high = np.clip(boxes[:, :2] + boxes[:, 2:] / 2, 0, 1) * .76 + .12
        centers = (high + low) / 2
        width_height = high - low
        return np.column_stack((centers, width_height)), confidence[vehicles], class_scores[vehicles][:, VEHICLE_CLASSES]

    def proposals(self, photo, size):
        boxes, scores, _ = self.vehicle_candidates(photo, size)
        return boxes, scores

    def locate(self, photo, size):
        boxes, scores = self.proposals(photo, size)
        return selected_box(boxes, scores, base_priority(boxes, scores))

    def locate_target(self, photo, size, target):
        boxes, scores, class_scores = self.vehicle_candidates(photo, size)
        priority, supported = target_priority(boxes, scores, class_scores, target, *REQUESTED_EVIDENCE)
        return selected_box(boxes, scores, priority), supported
