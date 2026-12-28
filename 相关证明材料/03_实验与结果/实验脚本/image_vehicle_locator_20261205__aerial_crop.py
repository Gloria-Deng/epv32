"""Class-neutral, centre-prior framing for vehicles in aerial photographs."""

import numpy as np

from subject_detail import detail
from vehicle_locator import ORDINARY, square_view_pixels

AERIAL_EXTENT = .76
AERIAL_CONFIDENCE = .20


def centered_window(extent):
    border = (1 - extent) / 2
    return None if extent == 1 else (border, border, 1 - border, 1 - border)


def centered_detection(detector, photo, extent, input_cache=None):
    window = centered_window(extent)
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


def aerial_detail(photo, estimate, confidence, ordinary=None, *, bounds=ORDINARY):
    return detail(photo, estimate, margin=1.24, minimum=.04, confidence=confidence, ordinary=ordinary, bounds=bounds)


def aerial_frame(detector, photo, ordinary=None, input_cache=None):
    return aerial_detail(photo, centered_box(detector, photo, AERIAL_EXTENT, input_cache=input_cache),
                         AERIAL_CONFIDENCE, ordinary=ordinary)


def aerial_region_geometry(size, box, mode):
    """Map an original-image rectangle to its sampling coordinates and bounds."""
    left, top, width, height = box
    image_width, image_height = size
    if not all(np.isfinite(box)) or width <= 0 or height <= 0:
        raise ValueError(f"Invalid vehicle rectangle {tuple(box)}")
    if left < 0 or top < 0 or left + width > image_width or top + height > image_height:
        right = min(image_width, left + width)
        bottom = min(image_height, top + height)
        left, top = max(0., left), max(0., top)
        width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise ValueError(f"Vehicle rectangle {tuple(box)} is outside the {image_width}×{image_height} photo")
    clipped = (left, top, width, height)
    if mode == "legacy":
        mark = ((left + width / 2) / image_width, (top + height / 2) / image_height,
                width / image_width, height / image_height, 1.)
        return clipped, mark, ORDINARY

    origin_x, origin_y, end_x, end_y = square_view_pixels(size, ORDINARY)
    side = min(size)
    mark = ((left + width / 2 - origin_x) / side, (top + height / 2 - origin_y) / side,
            width / side, height / side, 1.)
    if left >= origin_x and top >= origin_y and left + width <= end_x and top + height <= end_y:
        return clipped, mark, ORDINARY

    bounds = (-origin_x / side, -origin_y / side,
              (image_width - origin_x) / side, (image_height - origin_y) / side)
    return clipped, mark, bounds


def aerial_region(photo, box, ordinary=None):
    """Reproduce training views normalized by the original image width and height."""
    _, mark, _ = aerial_region_geometry(photo.size, box, "legacy")
    return aerial_detail(photo, mark, AERIAL_CONFIDENCE, ordinary=ordinary)
