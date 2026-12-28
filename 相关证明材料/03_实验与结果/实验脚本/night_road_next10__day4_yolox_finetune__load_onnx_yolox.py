#!/usr/bin/env python3
"""Load the deployed YOLOX-Nano ONNX weights into the official fused PyTorch model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
YOLOX_ROOT = Path("E:/codexproject/YOLOX")
sys.path[:0] = [str(YOLOX_ROOT), "E:/codexproject/yolox_deps"]
from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
from yolox.utils.model_utils import fuse_model

MODEL_ONNX = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"
OUT = HERE / "base_fused.pt"


def build_model():
    return YOLOX(
        YOLOPAFPN(0.33, 0.25, in_channels=[256, 512, 1024], depthwise=True),
        YOLOXHead(80, 0.25, in_channels=[256, 512, 1024], depthwise=True))


def conv_execution_order(model):
    order = []
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            hooks.append(module.register_forward_hook(
                lambda module, inputs, output, name=name: order.append(name)))
    model.eval()
    model.head.decode_in_inference = False
    with torch.no_grad():
        model(torch.zeros(1, 3, 416, 416))
    for hook in hooks:
        hook.remove()
    return order


def main():
    graph = onnx.load(MODEL_ONNX).graph
    initializers = {item.name: onnx.numpy_helper.to_array(item) for item in graph.initializer}
    conv_nodes = [node for node in graph.node if node.op_type == "Conv"]
    model = build_model()
    order = conv_execution_order(model)
    if len(order) != len(conv_nodes):
        raise ValueError(f"Conv count mismatch: PyTorch {len(order)}, ONNX {len(conv_nodes)}")
    model = fuse_model(model)
    modules = dict(model.named_modules())
    mapping = []
    with torch.no_grad():
        for node, name in zip(conv_nodes, order):
            module = modules[name]
            weight = initializers[node.input[1]]
            if tuple(weight.shape) != tuple(module.weight.shape):
                raise ValueError(f"Weight shape mismatch for {name}: {weight.shape} versus {tuple(module.weight.shape)}")
            module.weight.copy_(torch.from_numpy(weight.copy()))
            bias_name = node.input[2] if len(node.input) > 2 else ""
            if bias_name:
                module.bias.copy_(torch.from_numpy(initializers[bias_name].copy()))
            elif module.bias is not None:
                module.bias.zero_()
            mapping.append(dict(onnx_node=node.name, pytorch_module=name, weight_shape=list(weight.shape)))
    model.eval()
    model.head.decode_in_inference = False
    torch.save(dict(state_dict=model.state_dict(), conv_mapping=mapping), OUT)

    session = ort.InferenceSession(str(MODEL_ONNX), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261207)
    checks = []
    for name, blob in (
        ("zeros", np.zeros((1, 3, 416, 416), dtype=np.float32)),
        ("random", rng.uniform(0, 255, (1, 3, 416, 416)).astype(np.float32)),
        ("ramp", np.broadcast_to(np.linspace(0, 255, 416, dtype=np.float32)[None, None, None, :], (1, 3, 416, 416)).copy())):
        with torch.no_grad():
            actual = model(torch.from_numpy(blob)).numpy()
        expected = session.run(None, {"images": blob})[0]
        difference = float(np.max(np.abs(actual - expected)))
        checks.append(dict(input=name, max_abs_difference=difference, exact=bool(np.array_equal(actual, expected))))
    result = dict(status="pass" if all(item["max_abs_difference"] < 1e-3 for item in checks) else "fail",
                  tolerance=1e-3,
                  onnx_sha256=__import__("hashlib").sha256(MODEL_ONNX.read_bytes()).hexdigest(),
                  conv_count=len(conv_nodes), checks=checks, output=str(OUT))
    (HERE / "load_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
