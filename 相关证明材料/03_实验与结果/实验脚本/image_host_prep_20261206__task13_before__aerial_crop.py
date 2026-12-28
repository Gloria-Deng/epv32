"""Class-neutral, centre-prior framing for vehicles in aerial photographs."""

import numpy as np

from subject_detail import detail

AERIAL_EXTENT = .76
AERIAL_CONFIDENCE = .20


def centered_detection(detector, photo, extent, input_cache=None):
    border = (1 - extent) / 2
    window = None if extent == 1 else (border, border, 1 - border, 1 - border)
    if input_cache is None:
        boxes, confidence = detector.vehicle_boxes(photo, window)
    else:
        boxes, confidence = detector.vehicle_boxes(photo, window, input_cache=input_cache)
    if not len(confidence):
        return (.5, .5, 1., 1., 0.), 0
    offset = np.square(boxes[:, :2] - .5).sum(axis=1)
    area = boxes[:, 2:].prod(axis=1)
    priority = confidence * (.05 + np.sqrt(area)) * np.exp(-18 * offset)
    position = priority.argmax()
    return (*map(float, boxes[position]), float(confidence[position])), len(confidence)


def centered_box(detector, photo, extent, input_cache=None):
    return centered_detection(detector, photo, extent, input_cache=input_cache)[0]


def aerial_detail(photo, estimate, confidence, ordinary=None):
    return detail(photo, estimate, margin=1.24, minimum=.04, confidence=confidence, ordinary=ordinary)


def aerial_frame(detector, photo, ordinary=None, input_cache=None):
    return aerial_detail(photo, centered_box(detector, photo, AERIAL_EXTENT, input_cache=input_cache),
                         AERIAL_CONFIDENCE, ordinary=ordinary)


def aerial_region(photo, box, ordinary=None):
    """Use a vehicle rectangle in the oriented photo's original pixel coordinates.

    The rectangle is normalized by the photo's own width and height and handed to
    ``aerial_detail`` unchanged, exactly like the annotated marked views the 12x12
    vehicle model was trained on.  The earlier square-window rewrite shifted the
    crop origin with integer rounding and normalized by the square edge instead of
    the photo dimensions, so the same annotated box produced different 12x12 INT8
    pixels than training (212/212 TrafficNight boxes, max abs difference 196).
    """
    left, top, width, height = box
    image_width, image_height = photo.size
    if not all(np.isfinite(box)) or width <= 0 or height <= 0:
        raise ValueError(f"Invalid vehicle rectangle {tuple(box)}")
    if left < 0 or top < 0 or left + width > image_width or top + height > image_height:
        right = min(image_width, left + width)
        bottom = min(image_height, top + height)
        left, top = max(0., left), max(0., top)
        width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise ValueError(f"Vehicle rectangle {tuple(box)} is outside the {image_width}×{image_height} photo")
    mark = ((left + width / 2) / image_width, (top + height / 2) / image_height,
            width / image_width, height / image_height, 1.)
    return aerial_detail(photo, mark, AERIAL_CONFIDENCE, ordinary=ordinary)
