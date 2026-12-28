"""Use the official YOLOX-Nano export as a vehicle framing comparison."""

import numpy as np
from PIL import Image, ImageOps

from vehicle_locator import square_view_pixels


SIDE = 416
STRIDES = (8, 16, 32)
VEHICLES = (2, 5, 7)


def onnx_session(model, threads, allow_spinning, directml_device, dimensions=()):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    if not allow_spinning:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if directml_device is not None:
        options.enable_mem_pattern = False
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        providers.insert(0, ("DmlExecutionProvider", {"device_id": directml_device}))
    for name, size in dimensions:
        options.add_free_dimension_override_by_name(name, size)
    session = onnxruntime.InferenceSession(str(model), options, providers=providers)
    if directml_device is not None and session.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError("The requested DirectML device is unavailable")
    return session


def detector_source_pixels(size, view):
    """Return the crop in photo pixels, including tiles touching the image edges."""
    left, top, right, bottom = square_view_pixels(size, view)
    width, height = size
    return max(0., left), max(0., top), min(float(width), right), min(float(height), bottom)


def locator_input(image, side, view=None):
    if view is None:
        pixels = ImageOps.fit(image, (side, side), Image.Resampling.BILINEAR)
    else:
        pixels = image.resize((side, side), Image.Resampling.BILINEAR,
                              box=detector_source_pixels(image.size, view))
    rgb = np.asarray(pixels)
    return np.ascontiguousarray(rgb[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)


class ReferenceLocator:
    anchor_views = False

    def __init__(self, model, optimized=False, threads=4, allow_spinning=True, directml_device=None,
                 input_cache=None):
        self.input_cache = input_cache
        self.side = SIDE
        if optimized:
            session = onnx_session(model, threads, allow_spinning, directml_device)
            image_input = session.get_inputs()[0]
            self.side = image_input.shape[-1]
            self.forward = lambda blob: session.run(None, {image_input.name: blob})[0]
        else:
            import cv2

            cv2.setNumThreads(2)
            session = cv2.dnn.readNetFromONNX(str(model))

            def forward(blob):
                session.setInput(blob)
                return session.forward()

            self.forward = forward
        grids, strides = [], []
        for stride in STRIDES:
            count = self.side//stride
            y, x = np.indices((count, count))
            grids.append(np.stack((x, y), axis=-1).reshape(-1, 2))
            strides.append(np.full((count*count, 1), stride/self.side))
        self.grid, self.strides = np.concatenate(grids), np.concatenate(strides)

    def prepare_input(self, image, view=None, input_cache=None):
        cache = input_cache or self.input_cache
        return (locator_input(image, self.side, view) if cache is None
                else cache.locator_pixels(image, self.side, view))

    def vehicle_boxes(self, image, view=None, input_cache=None):
        output = self.forward(self.prepare_input(image, view, input_cache))[0]
        kind = output[:, 5:].argmax(1)
        confidence = output[:, 4]*output[np.arange(len(output)), 5+kind]
        candidates = np.isin(kind, VEHICLES) & (confidence >= .10)
        if not np.any(candidates):
            return np.empty((0, 4)), np.empty(0)
        centers = (output[candidates, :2]+self.grid[candidates])*self.strides[candidates]
        width_height = np.exp(output[candidates, 2:4])*self.strides[candidates]
        left = np.clip(centers-width_height/2, 0, 1)
        right = np.clip(centers+width_height/2, 0, 1)
        shapes = np.maximum(right-left, 0)
        boxes = np.column_stack(((left + right) / 2, shapes))
        if view is not None:
            x0, y0, x1, y1 = view
            boxes *= (x1 - x0, y1 - y0, x1 - x0, y1 - y0)
            boxes[:, :2] += (x0, y0)
        return boxes, confidence[candidates]

    def locate_box(self, image):
        boxes, ratings = self.vehicle_boxes(image)
        if not len(ratings):
            return .5, .5, 1., 1., 0.
        chosen = int(np.argmax(ratings * np.sqrt(boxes[:, 2:].prod(1))))
        return *map(float, boxes[chosen]), float(ratings[chosen])

    def locate(self, image):
        x, y, width, height, confidence = self.locate_box(image)
        return x, y, max(width, height), confidence
