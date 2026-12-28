"""Build and calibrate smaller copies of the released vehicle locator."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image, ImageOps


STUDY = Path(__file__).resolve().parents[1]/"image_vehicle_locator_20261205"
sys.path.insert(0, str(STUDY))
from reference_locator import STRIDES, locator_input


class CalibrationImages(CalibrationDataReader):
    def __init__(self, manifest, side, limit, input_name):
        with manifest.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        positions = np.linspace(0, len(rows)-1, min(limit, len(rows)), dtype=int)
        self.photos = [rows[index]["local_photo"] for index in positions]
        self.input_name = input_name
        self.side = side
        self.rewind()

    def rewind(self):
        self.remaining = iter(self.photos)

    def get_next(self):
        photo = next(self.remaining, None)
        if photo is None:
            return None
        with Image.open(photo) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB")
        return {self.input_name: locator_input(rgb, self.side)}


def export(source, side, destination):
    graph = onnx.load(source)
    image = graph.graph.input[0]
    for axis in (2, 3):
        image.type.tensor_type.shape.dim[axis].dim_value = side
    height = sum((side//stride)**2 for stride in STRIDES)
    graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value = height
    graph.graph.ClearField("value_info")
    graph = onnx.shape_inference.infer_shapes(graph, strict_mode=True)
    onnx.checker.check_model(graph)
    onnx.save(graph, destination)
    return image.name, height


def verify(path, side, height):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    sample = np.zeros((1, 3, side, side), dtype=np.float32)
    result = session.run(None, {session.get_inputs()[0].name: sample})[0]
    if result.shape != (1, height, 85) or not np.isfinite(result).all():
        raise ValueError(f"Unexpected detection output from {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=STUDY/"yolox_nano.onnx")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--calibration-images", type=int, default=128)
    parser.add_argument("--sizes", type=int, nargs="+", default=(224, 288, 352, 416))
    parser.add_argument("--quantize", type=int, nargs="+", default=(288, 352, 416))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for side in args.sizes:
        fp32 = args.out/f"{side}_fp32.onnx"
        name, height = export(args.source, side, fp32)
        verify(fp32, side, height)
        print(fp32.name, height, fp32.stat().st_size, flush=True)
        if side in args.quantize:
            calibration_graph = args.out/f"{side}_opset13.onnx"
            rebuilt = onnx.version_converter.convert_version(onnx.load(fp32), 13)
            onnx.save(rebuilt, calibration_graph)
            int8 = args.out/f"{side}_int8.onnx"
            quantize_static(calibration_graph, int8, CalibrationImages(args.training, side, args.calibration_images, name),
                            quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QUInt8,
                            weight_type=QuantType.QInt8, op_types_to_quantize=["Conv"])
            verify(int8, side, height)
            print(int8.name, height, int8.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
