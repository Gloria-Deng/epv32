"""Prepare one 32-by-32 vehicle view from an original photograph and a detected box."""

import numpy as np

from vehicle_locator import ORDINARY, blend_context, frame


def crop_extent(box, margin, minimum, rectangle, bounds=ORDINARY):
    center_x, center_y, width, height, _ = box
    longest = max(width, height)
    scale = max(minimum, longest * margin)
    if not rectangle:
        crop_width = crop_height = min(1., scale)
        patch_width = patch_height = 26
    else:
        crop_long = min(1., scale)
        ratio = min(width, height) / longest
        patch_short = int(np.clip(2 * round(14 * ratio), 12, 28))
        crop_short = crop_long * patch_short / 28
        if width >= height:
            crop_width, crop_height = crop_long, crop_short
            patch_width, patch_height = 28, patch_short
        else:
            crop_width, crop_height = crop_short, crop_long
            patch_width, patch_height = patch_short, 28
    left = float(np.clip(center_x - crop_width / 2, bounds[0], bounds[2] - crop_width))
    top = float(np.clip(center_y - crop_height / 2, bounds[1], bounds[3] - crop_height))
    return (left, top, left + crop_width, top + crop_height), (patch_width, patch_height)


def detail(photo, box, margin=1.40, minimum=.10, rectangle=True, confidence=.45, ordinary=None, *, bounds=ORDINARY):
    """Magnify the original pixels and keep scene pixels around the vehicle."""
    if ordinary is None:
        ordinary = frame(photo, ORDINARY)
    if box[-1] < confidence or min(box[2:4]) <= 0:
        return ordinary
    view, size = crop_extent(box, margin, minimum, rectangle, bounds)
    return blend_context(ordinary, frame(photo, view, size))
