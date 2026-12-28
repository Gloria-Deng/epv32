"""Choose one square input for the ten-class image model without object annotations."""

import numpy as np
from PIL import Image, ImageFilter, ImageOps


RESAMPLE = Image.Resampling.LANCZOS
PREVIEW = 48


def center_square(image):
    width, height = image.size
    side = min(width, height)
    left, top = (width-side)/2, (height-side)/2
    return left, top, left+side, top+side


def detail_map(image):
    preview = ImageOps.fit(image, (PREVIEW, PREVIEW), method=RESAMPLE)
    original = np.asarray(preview, dtype=np.float32)
    smooth = np.asarray(preview.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
    detail = np.abs(original-smooth).mean(axis=2)
    return np.minimum(detail, np.percentile(detail, 90))


def select_square(image, scales, bias, lift, detail=None):
    """Prefer a tighter crop when it concentrates substantially more image detail."""
    if detail is None:
        detail = detail_map(image)
    total = float(detail.sum())
    if not total:
        return center_square(image)
    integral = np.pad(detail.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    best_score, best = lift, (0, 0, PREVIEW, PREVIEW)
    for scale in scales:
        extent = round(PREVIEW*scale)
        extra = PREVIEW-extent
        area = (extent/PREVIEW)**2
        for y in range(0, extra+1, extra//4 or 1):
            for x in range(0, extra+1, extra//4 or 1):
                xx, yy = x+extent, y+extent
                mass = integral[yy, xx]-integral[y, xx]-integral[yy, x]+integral[y, x]
                distance = (abs(x-extra/2)+abs(y-extra/2))/PREVIEW
                score = (mass/total-area)/(1-area)-bias*distance
                if score > best_score:
                    best_score, best = score, (x, y, xx, yy)
    sx, sy, right, _ = center_square(image)
    unit = (right-sx)/PREVIEW
    x, y, xx, yy = best
    return sx+x*unit, sy+y*unit, sx+xx*unit, sy+yy*unit


def fixed_square(image, scale):
    left, top, right, bottom = center_square(image)
    margin = (right-left)*(1-scale)/2
    return left+margin, top+margin, right-margin, bottom-margin


def pixels(image, square):
    return np.asarray(image.resize((32, 32), RESAMPLE, box=square))
