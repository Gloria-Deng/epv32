"""Generate the two fused depthwise operators from an exported KWS model."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from .codegen import LayerEmitter, _c_prelude, generate_weights_header, weight_arrays
from .ir import Graph, Layer, validate_graph
from .parser import parse_c_arrays
from .search import TileConfig, search


def depthwise_graph(source):
    _, weights = parse_c_arrays((source / "kws_int8.c").read_text(), str(source / "kws_int8.c"))
    macros, _ = parse_c_arrays((source / "kws_int8.h").read_text(), str(source / "kws_int8.h"))
    shape = (macros["KWS_T"], macros["KWS_C"])
    channels = shape[1]
    layers = []
    for name in ("dw1", "dw2"):

        kernel = weights[f"kws_w_{name}"]
        channel_major = [kernel[tap * channels + c] for c in range(channels) for tap in range(3)]
        layers.append(Layer(name, "depthwise", "input", name, shape, shape,
                            kernel=(3,), stride=(1,), padding=1, weights=channel_major,
                            bias=weights[f"kws_b_{name}"], multiplier=weights[f"kws_m_{name}"],
                            shift=macros[f"KWS_S_{name.upper()}"], groups=channels))
    return validate_graph(Graph("kws", "input", shape, layers))


def generate_depthwise(source, output):
    graph = depthwise_graph(source)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    weights_header = "kws_depthwise_weights.h"
    lines = _c_prelude(graph, weights_header)
    for layer in graph.layers:
        body, _ = LayerEmitter(graph, layer, plan[layer.name], arrays).emit(fuse_relu=True)
        lines += [f"static void at_kws_{layer.name}(const int8_t *in, int8_t *out) {{",
                  *body, "}", ""]
    (output / weights_header).write_text(generate_weights_header(graph, plan, arrays), encoding="ascii")
    (output / "kws_depthwise_generated.h").write_text("\n".join(lines), encoding="ascii")
