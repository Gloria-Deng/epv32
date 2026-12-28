"""Pixel layout and area resizing shared by training and PYNQ-Z2 uploads."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def area_weights(size):
    source = np.arange(32) * size
    target = np.arange(size)[:, None] * 32
    overlap = np.minimum(source + size, target + 32) - np.maximum(source, target)
    return np.maximum(overlap, 0)


def area_pixels(images, size):
    if size == 32:
        return images
    if size == 8:
        return images.reshape(-1, 3, 8, 4, 8, 4).mean(axis=(3, 5))
    weights = area_weights(size)
    return (weights @ images.astype(np.float64) @ weights.T) / 1024


def quantized_pixels(pixels):
    return np.rint((pixels / 127.5 - 1) * 127).astype(np.int8)
