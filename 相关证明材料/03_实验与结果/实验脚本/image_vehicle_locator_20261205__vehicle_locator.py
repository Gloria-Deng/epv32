"""Find a vehicle-centred view for a single call to the image classifier."""

import argparse
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageOps


INPUT_SIDE = 64
STRIDES = (2, 2, 1)
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS
ANCHORS = (.36, .57, .78)
ORDINARY = (0., 0., 1., 1.)


def decoded_rgb(image):
    if image.mode == "RGB" and image.getexif().get(274, 1) == 1:
        return image
    return ImageOps.exif_transpose(image).convert("RGB")


def preview(image):
    return np.asarray(ImageOps.fit(image, (INPUT_SIDE, INPUT_SIDE), RESAMPLE))


def conv(image, weights, bias, stride):
    kernel = weights.shape[1]
    border = kernel//2
    if border:
        image = np.pad(image, ((border, border), (border, border), (0, 0)))
    patches = sliding_window_view(image, (kernel, kernel), axis=(0, 1))[::stride, ::stride]
    h, w = patches.shape[:2]
    matrix = weights.reshape(-1, weights.shape[-1])
    return (patches.reshape(h*w, -1) @ matrix + bias).reshape(h, w, -1)


def peak(scores):
    if scores.shape[2] == len(ANCHORS):
        strength = 1./(1.+np.exp(-np.clip(scores, -30., 30.)))
        priorities = strength**2*(1.-np.asarray(ANCHORS))
        y, x, view = np.unravel_index(priorities.argmax(), priorities.shape)
        return (x+.5)/scores.shape[1], (y+.5)/scores.shape[0], ANCHORS[view], float(strength[y, x, view])
    height, width = scores.shape[:2]
    heat = scores[:, :, 0]
    y, x = np.unravel_index(heat.argmax(), heat.shape)
    _, dx, dy, ln_side = scores[y, x]
    confidence = 1./np.exp(heat-heat[y, x]).sum()
    center_x = (x+.5+np.clip(dx, -.65, .65))/width
    center_y = (y+.5+np.clip(dy, -.65, .65))/height
    return center_x, center_y, np.exp(np.clip(ln_side, np.log(.06), 0)), confidence


def square(position, scale):
    center_x, center_y, object_side, _ = position
    side = float(np.clip(object_side*scale, .18, 1.))
    x = float(np.clip(center_x-side/2, 0, 1-side))
    y = float(np.clip(center_y-side/2, 0, 1-side))
    return x, y, x+side, y+side


def selected_view(estimate, scale, minimum_confidence):
    return square(estimate, scale) if estimate[3] >= minimum_confidence else ORDINARY


def square_view_pixels(size, view):
    """Map normalized corners of the central square to the oriented source photo."""
    width, height = size
    side = min(width, height)
    left, top = (width - side) / 2, (height - side) / 2
    x0, y0, x1, y1 = view
    return left + x0 * side, top + y0 * side, left + x1 * side, top + y1 * side


def frame(image, view, output_size=32):
    shape = (output_size, output_size) if np.isscalar(output_size) else output_size
    return np.asarray(image.resize(shape, RESAMPLE, box=square_view_pixels(image.size, view)))


def ordinary_frame(image):
    return frame(image, ORDINARY)


def with_context(image, view, ordinary, interior):
    if view == ORDINARY:
        return ordinary
    if interior == 32:
        return frame(image, view)
    return blend_context(ordinary, frame(image, view, interior))


def blend_context(ordinary, enlarged):
    height, width = enlarged.shape[:2]
    left, top = (32-width)//2, (32-height)//2
    result = ordinary.copy()
    inner = result[top:top+height, left:left+width]
    x, y = np.arange(width), np.arange(height)
    distance = np.minimum(np.minimum(y, y[::-1])[:, None], np.minimum(x, x[::-1])[None, :])
    alpha = np.minimum(distance[:, :, None]+1, 3).astype(np.uint16)
    inner[:] = (enlarged*alpha+inner*(3-alpha)+1)//3
    return result


def coverage(target, view):
    x, y, width, height = target
    x0, y0, x1, y1 = view
    visible_width = max(0., min(x+width, x1)-max(x, x0))
    visible_height = max(0., min(y+height, y1)-max(y, y0))
    return float(visible_width*visible_height/(width*height))


class VehicleLocator:
    def __init__(self, bundle: Path):
        with np.load(bundle) as model:
            self.layers = [(model[f"weight_{i}"], model[f"bias_{i}"]) for i in range(4)]
        self.anchor_views = len(self.layers[-1][1]) == len(ANCHORS)

    def position(self, image):
        feature = image.astype(np.float32)/127.5-1.
        for stride, (weights, bias) in zip(STRIDES, self.layers[:3]):
            feature = np.maximum(conv(feature, weights, bias, stride), 0)
        return peak(conv(feature, *self.layers[3], stride=1))

    def locate(self, image):
        return self.position(preview(image))

    def crop(self, image, scale, minimum_confidence):
        return frame(image, selected_view(self.locate(image), scale, minimum_confidence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--minimum-confidence", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--yolox", action="store_true")
    parser.add_argument("--onnxruntime", action="store_true")
    parser.add_argument("--interior", type=int, choices=(22, 26, 28, 32), default=32)
    args = parser.parse_args()
    with Image.open(args.photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if args.yolox:
        from reference_locator import ReferenceLocator

        model = ReferenceLocator(args.model, optimized=args.onnxruntime)
    else:
        model = VehicleLocator(args.model)
    view = selected_view(model.locate(image), args.scale, args.minimum_confidence)
    ordinary = frame(image, ORDINARY)
    cropped = with_context(image, view, ordinary, args.interior)
    Image.fromarray(cropped).save(args.out)


if __name__ == "__main__":
    main()
