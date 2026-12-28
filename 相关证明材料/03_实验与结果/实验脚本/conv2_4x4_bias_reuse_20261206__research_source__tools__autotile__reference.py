"""Independent integer reference for the IR, matching epv32_epv.v VREQ4 exactly."""
from __future__ import annotations

import math
from typing import Any

from .ir import Graph, Layer, Model


def sat8(value: int) -> int:
    return 127 if value > 127 else (-128 if value < -128 else value)


def requant(acc: int, multiplier: int, shift: int, zero_point: int) -> int:
    """t=(acc*M+2^30)>>>31; t+=round; arithmetic >>>S; sat8(t+RB)."""
    value = (acc * multiplier + (1 << 30)) >> 31
    if shift > 0:
        value += 1 << (shift - 1)
    # Python's >> on a negative integer is arithmetic (floor), like RTL >>>.
    value >>= shift
    return sat8(value + zero_point)


def _conv2d(layer: Layer, src: list[int]) -> list[int]:
    ih, iw, cin = layer.input_shape
    oh, ow, cout = layer.output_shape
    kh, kw = layer.kernel
    sh, sw = layer.stride
    out: list[int] = []
    weights, bias, mult = layer.weights, layer.bias, layer.multiplier
    for y in range(oh):
        for x in range(ow):
            for oc in range(cout):
                acc = bias[oc]
                wbase = oc * kh * kw * cin
                for ky in range(kh):
                    iy = y * sh + ky - layer.pads[0][0]
                    if iy < 0 or iy >= ih:
                        continue
                    for kx in range(kw):
                        ix = x * sw + kx - layer.pads[1][0]
                        if ix < 0 or ix >= iw:
                            continue
                        abase = (iy * iw + ix) * cin
                        kbase = wbase + (ky * kw + kx) * cin
                        for ic in range(cin):
                            acc += src[abase + ic] * weights[kbase + ic]
                out.append(requant(acc, mult[oc], layer.shift, layer.zero_point))
    return out


def _conv1d(layer: Layer, src: list[int]) -> list[int]:
    il, cin = layer.input_shape
    ol, cout = layer.output_shape
    kernel = layer.kernel[0]
    stride = layer.stride[0]
    out: list[int] = []
    for x in range(ol):
        for oc in range(cout):
            acc = layer.bias[oc]
            wbase = oc * kernel * cin
            for k in range(kernel):
                ix = x * stride + k - layer.pads[0][0]
                if ix < 0 or ix >= il:
                    continue
                abase = ix * cin
                kbase = wbase + k * cin
                for ic in range(cin):
                    acc += src[abase + ic] * layer.weights[kbase + ic]
            out.append(requant(acc, layer.multiplier[oc], layer.shift, layer.zero_point))
    return out


def _depthwise(layer: Layer, src: list[int]) -> list[int]:
    """Channel-independent convolution with weights laid out as [C,K...]."""
    cin = layer.channels_in
    spatial_in, spatial_out = layer.spatial_in, layer.spatial_out
    ksize = math.prod(layer.kernel)
    out: list[int] = []
    for pos in range(layer.positions):
        if len(spatial_in) == 1:
            y, x = pos, 0
            iy, ix = y * layer.stride[0], x
        else:
            y, x = divmod(pos, spatial_out[1])
            iy, ix = y * layer.stride[0], x * layer.stride[1]
        for c in range(cin):
            acc = layer.bias[c]
            for kk in range(ksize):
                if len(spatial_in) == 1:
                    ky, kx = kk, 0
                else:
                    ky, kx = divmod(kk, layer.kernel[1])
                sy = iy + ky - layer.pads[0][0]
                if len(spatial_in) == 1:
                    if 0 <= sy < spatial_in[0]:
                        acc += src[sy * cin + c] * layer.weights[c * ksize + kk]
                else:
                    sx = ix + kx - layer.pads[1][0]
                    if 0 <= sy < spatial_in[0] and 0 <= sx < spatial_in[1]:
                        index = (sy * spatial_in[1] + sx) * cin + c
                        acc += src[index] * layer.weights[c * ksize + kk]
            out.append(requant(acc, layer.multiplier[c], layer.shift, layer.zero_point))
    return out


def _fc(layer: Layer, src: list[int]) -> list[int]:
    cin = math.prod(layer.input_shape)
    cout = layer.channels_out
    out = []
    for oc in range(cout):
        acc = layer.bias[oc]
        base = oc * cin
        for ic in range(cin):
            acc += src[ic] * layer.weights[base + ic]
        out.append(requant(acc, layer.multiplier[oc], layer.shift, layer.zero_point))
    return out


def _maxpool(layer: Layer, src: list[int]) -> list[int]:
    rank = len(layer.input_shape) - 1
    cin = layer.channels_in
    if rank == 1:
        il = layer.input_shape[0]
        ol = layer.output_shape[0]
        kh = layer.kernel[0]
        sh = layer.stride[0]
        out = []
        for x in range(ol):
            for c in range(cin):
                best = -128
                for k in range(kh):
                    ix = x * sh + k - layer.pads[0][0]
                    if 0 <= ix < il:
                        best = max(best, src[ix * cin + c])
                    else:
                        best = max(best, layer.pad_value)
                out.append(best)
        return out
    ih, iw = layer.input_shape[:2]
    oh, ow = layer.output_shape[:2]
    kh, kw = layer.kernel
    sh, sw = layer.stride
    out = []
    for y in range(oh):
        for x in range(ow):
            for c in range(cin):
                best = -128
                for ky in range(kh):
                    iy = y * sh + ky - layer.pads[0][0]
                    for kx in range(kw):
                        ix = x * sw + kx - layer.pads[1][0]
                        if 0 <= iy < ih and 0 <= ix < iw:
                            best = max(best, src[(iy * iw + ix) * cin + c])
                        else:
                            best = max(best, layer.pad_value)
                out.append(best)
    return out


def evaluate_layer(layer: Layer, src: list[int]) -> list[int]:
    if layer.kind == "conv2d":
        return _conv2d(layer, src)
    if layer.kind == "conv1d":
        return _conv1d(layer, src)
    if layer.kind == "depthwise":
        return _depthwise(layer, src)
    if layer.kind == "fc":
        return _fc(layer, src)
    if layer.kind == "relu":
        return [0 if value < 0 else value for value in src]
    if layer.kind == "maxpool":
        return _maxpool(layer, src)
    raise ValueError(f"unsupported layer {layer.kind}")


def forward(graph: Graph, inputs: list[int], include_layers: bool = False):
    tensors = {graph.input_name: list(inputs)}
    layers: dict[str, Any] = {}
    for layer in graph.layers:
        current = evaluate_layer(layer, tensors[layer.input_name])
        tensors[layer.output_name] = current
        if include_layers:
            layers[layer.output_name] = {"shape": list(layer.output_shape),
                                         "values": list(current)}
    output = tensors[graph.output_name]
    return (output, layers) if include_layers else output


def validate_model_reference(model: Model) -> dict[str, Any]:
    """Recompute all vectors and cross-check exporter-provided logits/sums when present."""
    per_layer: dict[str, list[int]] = {}
    mismatch = 0
    for sample, values in enumerate(model.test_inputs):
        logits, layers = forward(model.graph, values, True)
        if model.expected_logits and logits != model.expected_logits[sample]:
            mismatch += sum(a != b for a, b in zip(logits, model.expected_logits[sample]))
        for name, payload in layers.items():
            per_layer.setdefault(name, []).extend(payload["values"])
    if mismatch:
        raise AssertionError(f"Python reference disagrees with exporter logits at {mismatch} bytes")
    return {"samples": len(model.test_inputs), "per_layer": per_layer,
            "bit_exact_with_exporter_logits": mismatch == 0,
            "requant_semantics": "RTL VREQ4: arithmetic right shift after rounding"}
