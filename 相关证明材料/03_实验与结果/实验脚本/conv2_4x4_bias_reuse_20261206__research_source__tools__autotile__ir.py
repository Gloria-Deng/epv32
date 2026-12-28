"""EPV-AutoTile intermediate representation and strict shape validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math


class CompileError(ValueError):
    """A located compiler error; callers must not replace it with a fallback."""


# Depthwise convolution is a first-class quantized operator.  Its rank is
# inferred from the NHWC/NLC input, while groups must equal the channel count.
QUANT_KINDS = {"conv2d", "conv1d", "depthwise", "fc"}
ELEMENTWISE_KINDS = {"relu", "maxpool"}


def _integer(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CompileError(f"{where}: expected integer, got {value!r}")
    return value


def _positive(value: Any, where: str) -> int:
    value = _integer(value, where)
    if value <= 0:
        raise CompileError(f"{where}: expected positive integer, got {value}")
    return value


def normalize_padding(padding: Any, rank: int, input_size: tuple[int, ...],
                      kernel: tuple[int, ...], stride: tuple[int, ...],
                      where: str) -> tuple[tuple[int, int], ...]:
    """Return (before, after) per spatial axis; SAME uses TF's before-floor rule."""
    if isinstance(padding, str):
        if padding.upper() == "VALID":
            return tuple((0, 0) for _ in range(rank))
        if padding.upper() != "SAME":
            raise CompileError(f"{where}: unsupported padding {padding!r}")
        out = tuple((n + s - 1) // s for n, s in zip(input_size, stride))
        total = tuple(max((o - 1) * s + k - n, 0)
                      for o, s, k, n in zip(out, stride, kernel, input_size))
        return tuple((t // 2, t - t // 2) for t in total)
    if isinstance(padding, int) and not isinstance(padding, bool):
        if padding < 0:
            raise CompileError(f"{where}: padding must be non-negative")
        return tuple((padding, padding) for _ in range(rank))
    if not isinstance(padding, (list, tuple)) or len(padding) != rank:
        raise CompileError(f"{where}: padding must be SAME, an integer, or {rank} pairs")
    ans = []
    for axis, item in enumerate(padding):
        if isinstance(item, int) and not isinstance(item, bool):
            if item < 0:
                raise CompileError(f"{where}[{axis}]: negative padding")
            ans.append((item, item))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pair = tuple(_integer(v, f"{where}[{axis}]") for v in item)
            if min(pair) < 0:
                raise CompileError(f"{where}[{axis}]: negative padding")
            ans.append(pair)
        else:
            raise CompileError(f"{where}[{axis}]: expected integer or [before,after]")
    return tuple(ans)


def spatial_output(input_size: tuple[int, ...], kernel: tuple[int, ...],
                   stride: tuple[int, ...], pads: tuple[tuple[int, int], ...],
                   where: str) -> tuple[int, ...]:
    out = []
    for n, k, s, (before, after) in zip(input_size, kernel, stride, pads):
        value = (n + before + after - k) // s + 1
        if value <= 0:
            raise CompileError(f"{where}: kernel/stride/padding produce empty output ({value})")
        out.append(value)
    return tuple(out)


@dataclass
class Layer:
    name: str
    kind: str
    input_name: str
    output_name: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...] = ()
    kernel: tuple[int, ...] = ()
    stride: tuple[int, ...] = ()
    padding: Any = 0
    pads: tuple[tuple[int, int], ...] = ()
    pad_value: int = 0
    dilation: tuple[int, ...] = ()
    weights: list[int] = field(default_factory=list)
    bias: list[int] = field(default_factory=list)
    multiplier: list[int] = field(default_factory=list)
    shift: int = 0
    zero_point: int = 0
    global_pool: bool = False
    groups: int = 1
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def spatial_in(self) -> tuple[int, ...]:
        if self.kind == "conv2d" or (self.kind == "depthwise" and len(self.input_shape) == 3):
            return self.input_shape[:2]
        if self.kind == "conv1d" or self.kind == "depthwise":
            return self.input_shape[:1]
        return ()

    @property
    def spatial_out(self) -> tuple[int, ...]:
        if self.kind == "conv2d" or (self.kind == "depthwise" and len(self.output_shape) == 3):
            return self.output_shape[:2]
        if self.kind == "conv1d" or self.kind == "depthwise":
            return self.output_shape[:1]
        return ()

    @property
    def channels_in(self) -> int:
        if self.kind == "fc":
            return math.prod(self.input_shape)
        return self.input_shape[-1]

    @property
    def channels_out(self) -> int:
        return self.output_shape[-1]

    @property
    def positions(self) -> int:
        return math.prod(self.spatial_out) if self.spatial_out else 1

    @property
    def reduction(self) -> int:
        if self.kind == "depthwise":
            return math.prod(self.kernel)
        return math.prod(self.kernel) * self.channels_in if self.kind in QUANT_KINDS else 0


@dataclass
class Graph:
    name: str
    input_name: str
    input_shape: tuple[int, ...]
    layers: list[Layer]
    metadata: dict[str, Any] = field(default_factory=dict)

    def tensor(self, name: str) -> tuple[int, ...]:
        if name == self.input_name:
            return self.input_shape
        for layer in self.layers:
            if layer.output_name == name:
                return layer.output_shape
        raise CompileError(f"graph {self.name}: unknown tensor {name!r}")

    @property
    def output_shape(self) -> tuple[int, ...]:
        return self.layers[-1].output_shape

    @property
    def output_name(self) -> str:
        return self.layers[-1].output_name


@dataclass
class Model:
    graph: Graph
    test_inputs: list[list[int]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    expected_logits: list[list[int]] = field(default_factory=list)
    source: dict[str, Any] = field(default_factory=dict)


def _int_array(values: Any, where: str) -> list[int]:
    if not isinstance(values, list):
        raise CompileError(f"{where}: expected a flat integer array")
    return [_integer(v, f"{where}[{i}]") for i, v in enumerate(values)]


def validate_graph(graph: Graph) -> Graph:
    if not graph.name or not graph.input_name:
        raise CompileError("graph: name and input_name must be non-empty")
    if len(graph.input_shape) not in (1, 2, 3) or any(n <= 0 for n in graph.input_shape):
        raise CompileError(f"graph.input_shape: invalid {graph.input_shape}")
    tensors = {graph.input_name: graph.input_shape}
    names = {graph.input_name}
    for index, layer in enumerate(graph.layers):
        where = f"graph.layers[{index}]({layer.name or '<unnamed>'})"
        if not layer.name or layer.name in names:
            raise CompileError(f"{where}: empty or duplicate tensor name {layer.name!r}")
        if layer.input_name not in tensors:
            raise CompileError(f"{where}: unknown input tensor {layer.input_name!r}")
        if layer.output_name in names:
            raise CompileError(f"{where}: duplicate output tensor {layer.output_name!r}")
        if tuple(layer.input_shape) != tensors[layer.input_name]:
            raise CompileError(f"{where}.input_shape: declared {layer.input_shape}, "
                               f"producer has {tensors[layer.input_name]}")
        if layer.kind not in QUANT_KINDS | ELEMENTWISE_KINDS:
            raise CompileError(f"{where}.kind: unsupported {layer.kind!r}")
        if layer.kind == "conv2d":
            if len(layer.input_shape) != 3:
                raise CompileError(f"{where}: Conv2D input must be [H,W,C]")
            rank = 2
        elif layer.kind == "conv1d":
            if len(layer.input_shape) != 2:
                raise CompileError(f"{where}: Conv1D input must be [L,C]")
            rank = 1
        elif layer.kind == "depthwise":
            if len(layer.input_shape) not in (2, 3):
                raise CompileError(f"{where}: Depthwise input must be [L,C] or [H,W,C]")
            rank = len(layer.input_shape) - 1
            if layer.channels_out != layer.channels_in:
                raise CompileError(f"{where}: Depthwise requires CIN==COUT")
            if layer.groups == 0:
                layer.groups = layer.channels_in
            else:
                layer.groups = _positive(layer.groups, where + ".groups")
            if layer.groups != layer.channels_in:
                raise CompileError(f"{where}: Depthwise groups must equal CIN")
        else:
            rank = 0
        if layer.kind in QUANT_KINDS:
            if not layer.output_shape:
                raise CompileError(f"{where}.output_shape: required")
            if len(layer.output_shape) != len(layer.input_shape) and layer.kind != "fc":
                raise CompileError(f"{where}.output_shape: rank changed unexpectedly")
            if layer.kind == "fc":
                if len(layer.output_shape) != 1:
                    raise CompileError(f"{where}: FC output must be [OC]")
                expected_kernel = ()
                expected_stride = ()
                expected_pads = ()
                cin = math.prod(layer.input_shape)
            else:
                if len(layer.kernel) != rank or len(layer.stride) != rank:
                    raise CompileError(f"{where}: kernel/stride rank must be {rank}")
                if len(layer.dilation) not in (0, rank):
                    raise CompileError(f"{where}: dilation rank must be {rank}")
                layer.kernel = tuple(_positive(v, f"{where}.kernel") for v in layer.kernel)
                layer.stride = tuple(_positive(v, f"{where}.stride") for v in layer.stride)
                if layer.kind in ("conv2d", "depthwise") and rank == 2 and layer.kernel not in ((1, 1), (3, 3)):
                    raise CompileError(f"{where}.kernel: only 1x1 and 3x3 are supported")
                if layer.kind in ("conv1d", "depthwise") and rank == 1 and layer.kernel[0] not in (1, 3, 5):
                    raise CompileError(f"{where}.kernel: Conv1D/Depthwise supports 1,3,5")
                if any(d != 1 for d in layer.dilation):
                    raise CompileError(f"{where}.dilation: only 1 is implemented")
                layer.pads = normalize_padding(layer.padding, rank, layer.spatial_in,
                                               layer.kernel, layer.stride, where + ".padding")
                expected_out = spatial_output(layer.spatial_in, layer.kernel, layer.stride,
                                              layer.pads, where) + (layer.channels_out,)
                if tuple(layer.output_shape) != expected_out:
                    raise CompileError(f"{where}.output_shape: declared {layer.output_shape}, "
                                       f"shape inference gives {expected_out}")
                cin = layer.channels_in
            cout = layer.channels_out
            if cout <= 0:
                raise CompileError(f"{where}.output_shape: channel count must be positive")
            ksize = math.prod(layer.kernel) if layer.kernel else 1
            want_w = cout * ksize if layer.kind == "depthwise" else cout * ksize * cin
            layout = "[C,K...]" if layer.kind == "depthwise" else "[OC,K...,CIN]"
            if len(layer.weights) != want_w:
                raise CompileError(f"{where}.weights: length {len(layer.weights)} != {want_w} "
                                   f"({layout})")
            if any(v < -128 or v > 127 for v in layer.weights):
                raise CompileError(f"{where}.weights: values must be signed int8")
            if len(layer.bias) != cout:
                raise CompileError(f"{where}.bias: length {len(layer.bias)} != {cout}")
            if len(layer.multiplier) != cout:
                raise CompileError(f"{where}.multiplier: length {len(layer.multiplier)} != {cout}")
            if any(v < -(1 << 31) or v > (1 << 31) - 1 for v in layer.bias + layer.multiplier):
                raise CompileError(f"{where}.bias/multiplier: value outside signed int32")
            layer.shift = _integer(layer.shift, where + ".shift")
            layer.zero_point = _integer(layer.zero_point, where + ".zero_point")
            if not 0 <= layer.shift <= 31:
                raise CompileError(f"{where}.shift: {layer.shift} outside 0..31")
            if not -128 <= layer.zero_point <= 127:
                raise CompileError(f"{where}.zero_point: outside signed int8")
            bound = max(abs(v) for v in layer.bias) + ksize * (1 if layer.kind == "depthwise" else cin) * 128 * 128
            if bound > (1 << 31) - 1:
                raise CompileError(f"{where}: conservative int32 accumulator bound {bound} "
                                   "exceeds 2147483647")
        elif layer.kind == "relu":
            if tuple(layer.output_shape) != tuple(layer.input_shape):
                raise CompileError(f"{where}.output_shape: ReLU must preserve shape")
        else:  # maxpool
            if layer.global_pool:
                rank = len(layer.input_shape) - 1
                layer.kernel = layer.input_shape[:-1]
                layer.stride = layer.kernel
                layer.padding = 0
                layer.pads = tuple((0, 0) for _ in range(rank))
                layer.pad_value = -128
                expected_out = (1,) * rank + (layer.channels_in,)
            else:
                rank = len(layer.input_shape) - 1
                if len(layer.kernel) != rank or len(layer.stride) != rank:
                    raise CompileError(f"{where}: MaxPool kernel/stride rank must be {rank}")
                layer.kernel = tuple(_positive(v, f"{where}.kernel") for v in layer.kernel)
                layer.stride = tuple(_positive(v, f"{where}.stride") for v in layer.stride)
                layer.pads = normalize_padding(layer.padding, rank, layer.input_shape[:-1],
                                               layer.kernel, layer.stride, where + ".padding")
                expected_out = spatial_output(layer.input_shape[:-1], layer.kernel,
                                              layer.stride, layer.pads, where) + (layer.channels_in,)
            layer.pad_value = _integer(layer.pad_value, where + ".pad_value")
            if not -128 <= layer.pad_value <= 127:
                raise CompileError(f"{where}.pad_value: outside signed int8")
            if tuple(layer.output_shape) != tuple(expected_out):
                raise CompileError(f"{where}.output_shape: declared {layer.output_shape}, "
                                   f"shape inference gives {expected_out}")
        names.add(layer.output_name)
        tensors[layer.output_name] = tuple(layer.output_shape)
    return graph


def graph_from_dict(data: dict[str, Any]) -> Graph:
    try:
        name = data["name"]
        input_name = data["input_name"]
        input_shape = tuple(_positive(v, "graph.input_shape")
                            for v in data["input_shape"])
        raw_layers = data["layers"]
    except KeyError as exc:
        raise CompileError(f"graph: missing {exc.args[0]}") from None
    if not isinstance(raw_layers, list) or not raw_layers:
        raise CompileError("graph.layers: expected non-empty list")
    layers = []
    for i, raw in enumerate(raw_layers):
        where = f"graph.layers[{i}]"
        try:
            kind = raw["kind"].lower()
            layer = Layer(
                name=raw["name"], kind=kind, input_name=raw["input_name"],
                output_name=raw["output_name"],
                input_shape=tuple(_positive(v, where + ".input_shape")
                                  for v in raw["input_shape"]),
                output_shape=tuple(_positive(v, where + ".output_shape")
                                   for v in raw.get("output_shape", [])),
                kernel=tuple(raw.get("kernel", [])), stride=tuple(raw.get("stride", [])),
                padding=raw.get("padding", 0), pad_value=raw.get("pad_value", 0),
                dilation=tuple(raw.get("dilation", [])),
                weights=_int_array(raw.get("weights", []), where + ".weights"),
                bias=_int_array(raw.get("bias", []), where + ".bias"),
                multiplier=_int_array(raw.get("multiplier", []), where + ".multiplier"),
                shift=raw.get("shift", 0), zero_point=raw.get("zero_point", 0),
                global_pool=bool(raw.get("global_pool", False)),
                groups=raw.get("groups", 0 if kind == "depthwise" else 1),
                attrs=dict(raw.get("attrs", {})),
            )
        except KeyError as exc:
            raise CompileError(f"{where}: missing {exc.args[0]}") from None
        layers.append(layer)
    return validate_graph(Graph(str(name), str(input_name), input_shape, layers,
                                dict(data.get("metadata", {}))))


def graph_to_dict(graph: Graph) -> dict[str, Any]:
    rows = []
    for layer in graph.layers:
        row = {k: getattr(layer, k) for k in (
            "name", "kind", "input_name", "output_name", "weights", "bias", "multiplier",
            "shift", "zero_point", "global_pool", "groups", "attrs")}
        row.update(input_shape=list(layer.input_shape), output_shape=list(layer.output_shape),
                   kernel=list(layer.kernel), stride=list(layer.stride),
                   dilation=list(layer.dilation), padding=layer.padding,
                   pads=[list(p) for p in layer.pads], pad_value=layer.pad_value)
        rows.append(row)
    return {"name": graph.name, "input_name": graph.input_name,
            "input_shape": list(graph.input_shape), "layers": rows,
            "metadata": graph.metadata}
