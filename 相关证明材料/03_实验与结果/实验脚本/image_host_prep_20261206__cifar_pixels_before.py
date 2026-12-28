"""Pixel layout and area resizing shared by training and PYNQ-Z2 uploads."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def area_weights(size):
    source = np.arange(32) * size
    target = np.arange(size)[:, None] * 32
    overlap = np.minimum(source + size, target + 32) - np.maximum(source, target)
    return np.maximum(overlap, 0)


def area_pixels(images, size):
    """Resize 32 × 32 RGB images in NCHW order, keeping fractional pixels."""
    if size == 32:
        return images
    if size == 8:
        return images.reshape(-1, 3, 8, 4, 8, 4).mean(axis=(3, 5))
    weights = area_weights(size)
    return (weights @ images.astype(np.float64) @ weights.T) / 1024


def quantized_pixels(pixels):
    return np.rint((pixels / 127.5 - 1) * 127).astype(np.int8)
