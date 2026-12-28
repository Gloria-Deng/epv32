"""Strict project JSON/header adapters.  ONNX is intentionally not a dependency."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
from typing import Any

from .ir import CompileError, Graph, Model, graph_from_dict, graph_to_dict, validate_graph


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _located(path: str, message: str) -> CompileError:
    return CompileError(f"{path}: {message}")


def parse_c_arrays(text: str, source: str) -> tuple[dict[str, int], dict[str, list[int]]]:
    """Parse the project's literal const arrays; reject unsupported initializers."""
    clean = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    clean = re.sub(r"//[^\n]*", "", clean)
    macros: dict[str, int] = {}
    for match in re.finditer(r"(?m)^\s*#\s*define\s+([A-Za-z_]\w*)\s+(-?\d+)\b", clean):
        macros[match.group(1)] = int(match.group(2))
    arrays: dict[str, list[int]] = {}
    pattern = re.compile(
        r"(?m)\b(?:static\s+)?const\s+(int8_t|int32_t|uint8_t)\s+([A-Za-z_]\w*)"
        r"\s*\[\s*(\d*)\s*\]\s*=\s*\{(.*?)\}\s*;", re.S)
    for match in pattern.finditer(clean):
        ctype, name, declared, body = match.groups()
        where = f"{source}:{name}"
        if re.search(r"[A-Za-z_]", body):
            raise _located(where, "initializer must contain integer literals only")
        tokens = [v for v in re.split(r"[\s,]+", body.strip()) if v]
        try:
            values = [int(v, 0) for v in tokens]
        except ValueError as exc:
            raise _located(where, f"bad integer literal {exc}") from None
        if declared and len(values) != int(declared):
            raise _located(where, f"declared [{declared}] but found {len(values)} values")
        if ctype == "int8_t" and any(v < -128 or v > 127 for v in values):
            raise _located(where, "value outside signed int8")
        if ctype == "uint8_t" and any(v < 0 or v > 255 for v in values):
            raise _located(where, "value outside uint8")
        if ctype == "int32_t" and any(v < -(1 << 31) or v > (1 << 31) - 1 for v in values):
            raise _located(where, "value outside signed int32")
        arrays[name] = values
    return macros, arrays


def _need_array(arrays: dict[str, list[int]], macros: dict[str, int], name: str,
                source: str) -> list[int]:
    if name not in arrays:
        raise _located(source, f"missing required array {name}; no fallback is allowed")
    return arrays[name]


def _need_macro(macros: dict[str, int], name: str, source: str) -> int:
    if name not in macros:
        raise _located(source, f"missing required #define {name}; no fallback is allowed")
    return macros[name]


def _cifar_from_header(header_path: str, metadata: dict[str, Any] | None = None,
                       source_path: str | None = None) -> Model:
    if not os.path.isfile(header_path):
        raise _located(header_path, "CIFAR sidecar header is missing")
    text = io.open(header_path, encoding="utf-8").read()
    macros, arrays = parse_c_arrays(text, header_path)
    getm = lambda key: _need_macro(macros, key, header_path)
    h0, w0 = getm("CIF_H0"), getm("CIF_W0")
    h1, w1 = getm("CIF_H1"), getm("CIF_W1")
    h2, w2 = getm("CIF_H2"), getm("CIF_W2")
    cin, cout = getm("CIF_CIN"), getm("CIF_COUT")
    ncls, nsamp = getm("CIF_NCLS"), getm("CIF_NSIM")
    s1, s2, sf, rb = getm("CIF_S1"), getm("CIF_S2"), getm("CIF_SF"), getm("CIF_RB")
    a1 = _need_array(arrays, macros, "cif_w1", header_path)
    a2 = _need_array(arrays, macros, "cif_w2", header_path)
    af = _need_array(arrays, macros, "cif_wf", header_path)
    b1 = _need_array(arrays, macros, "cif_b1", header_path)
    b2 = _need_array(arrays, macros, "cif_b2", header_path)
    bf = _need_array(arrays, macros, "cif_bf", header_path)
    m1 = _need_array(arrays, macros, "cif_m1", header_path)
    m2 = _need_array(arrays, macros, "cif_m2", header_path)
    mf = _need_array(arrays, macros, "cif_mf", header_path)
    images = _need_array(arrays, macros, "cif_img", header_path)
    logits = _need_array(arrays, macros, "cif_expect_logits", header_path)
    labels = _need_array(arrays, macros, "cif_lbl", header_path)
    if len(images) != nsamp * h0 * w0 * cin:
        raise _located(header_path, f"cif_img length {len(images)} != NSAMP*H0*W0*CIN")
    if len(logits) != nsamp * ncls or len(labels) != nsamp:
        raise _located(header_path, "cif_expect_logits/cif_lbl length does not match CIF_NSIM")
    raw_layers = [
        dict(name="conv1", kind="conv2d", input_name="input", output_name="conv1",
             input_shape=[h0, w0, cin], output_shape=[h1, w1, cout],
             kernel=[3, 3], stride=[1, 1], padding="VALID", weights=a1,
             bias=b1, multiplier=m1, shift=s1, zero_point=rb),
        dict(name="relu1", kind="relu", input_name="conv1", output_name="l1",
             input_shape=[h1, w1, cout], output_shape=[h1, w1, cout]),
        dict(name="conv2", kind="conv2d", input_name="l1", output_name="conv2",
             input_shape=[h1, w1, cout], output_shape=[h2, w2, cout],
             kernel=[3, 3], stride=[1, 1], padding="VALID", weights=a2,
             bias=b2, multiplier=m2, shift=s2, zero_point=rb),
        dict(name="relu2", kind="relu", input_name="conv2", output_name="l2",
             input_shape=[h2, w2, cout], output_shape=[h2, w2, cout]),
        dict(name="pool", kind="maxpool", input_name="l2", output_name="pool",
             input_shape=[h2, w2, cout], output_shape=[1, 1, cout], global_pool=True),
        dict(name="fc", kind="fc", input_name="pool", output_name="logits",
             input_shape=[1, 1, cout], output_shape=[ncls], weights=af,
             bias=bf, multiplier=mf, shift=sf, zero_point=rb),
    ]
    meta = dict(metadata or {})
    meta.update(adapter="project-cifar-header", weights_header=header_path.replace("\\", "/"),
                weights_header_sha256=sha256_file(header_path),
                header_source=source_path or header_path)
    graph = validate_graph(Graph("cifar10_int8", "input", (h0, w0, cin),
                                 graph_from_dict(dict(name="cifar10_int8", input_name="input",
                                                      input_shape=[h0, w0, cin],
                                                      layers=raw_layers)).layers, meta))
    n = h0 * w0 * cin
    return Model(graph,
                 test_inputs=[images[i * n:(i + 1) * n] for i in range(nsamp)],
                 labels=labels,
                 expected_logits=[logits[i * ncls:(i + 1) * ncls] for i in range(nsamp)],
                 source=dict(format="project-cifar-header", input_path=source_path or header_path,
                             input_sha256=sha256_file(source_path) if source_path and
                             os.path.isfile(source_path) else sha256_file(header_path),
                             header_path=header_path.replace("\\", "/"),
                             header_sha256=sha256_file(header_path)))


def model_from_dict(data: dict[str, Any], source: dict[str, Any] | None = None) -> Model:
    if data.get("format") != "epv-autotile-v1":
        raise CompileError("model JSON: format must be 'epv-autotile-v1'")
    graph = graph_from_dict(data["graph"])
    tests = data.get("test_inputs", [])
    if not isinstance(tests, list):
        raise CompileError("model.test_inputs: expected list")
    n = 1
    for value in graph.input_shape:
        n *= value
    clean_tests = []
    for i, row in enumerate(tests):
        if not isinstance(row, list) or len(row) != n:
            raise CompileError(f"model.test_inputs[{i}]: length {len(row) if isinstance(row,list) else '?'} != {n}")
        vals = []
        for j, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, int) or not -128 <= value <= 127:
                raise CompileError(f"model.test_inputs[{i}][{j}]: expected signed int8")
            vals.append(value)
        clean_tests.append(vals)
    labels = data.get("labels", [])
    has_expected = "expected_logits" in data
    expected = data.get("expected_logits", [])
    out_n = 1
    for value in graph.output_shape:
        out_n *= value
    if has_expected and len(expected) != len(clean_tests):
        raise CompileError("model.expected_logits: sample count differs from test_inputs")
    for i, row in enumerate(expected):
        if not isinstance(row, list) or len(row) != out_n:
            raise CompileError(f"model.expected_logits[{i}]: expected {out_n} values")
        if any(isinstance(v, bool) or not isinstance(v, int) or not -128 <= v <= 127 for v in row):
            raise CompileError(f"model.expected_logits[{i}]: expected signed int8")
    if len(labels) not in (0, len(clean_tests)):
        raise CompileError("model.labels: sample count differs from test_inputs")
    return Model(graph, clean_tests, list(labels), [list(v) for v in expected], source or {})


def model_to_dict(model: Model) -> dict[str, Any]:
    data = {"format": "epv-autotile-v1", "graph": graph_to_dict(model.graph),
            "test_inputs": model.test_inputs, "labels": model.labels,
            "provenance": model.source, "graph_metadata": model.graph.metadata}
    if model.expected_logits:
        data["expected_logits"] = model.expected_logits
    return data


def load_model(path: str, root: str | None = None) -> Model:
    path = os.path.abspath(path)
    root = os.path.abspath(root or os.path.dirname(os.path.dirname(os.path.dirname(path))))
    if not os.path.isfile(path):
        raise _located(path, "model file does not exist")
    if path.lower().endswith(".h"):
        return _cifar_from_header(path, source_path=path)
    try:
        with io.open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise _located(path, f"cannot read model JSON: {exc}") from None
    if not isinstance(data, dict):
        raise _located(path, "top-level JSON must be an object")
    source = dict(format="json", input_path=path.replace("\\", "/"),
                  input_sha256=sha256_file(path))
    if data.get("format") == "epv-autotile-v1":
        return model_from_dict(data, source)
    benchmark = str(data.get("benchmark", ""))
    if benchmark.startswith("cifar10_int8") or os.path.basename(path) == "cifar10_int8.json":
        header = data.get("weights_header") or data.get("model_header")
        if header:
            header = header if os.path.isabs(header) else os.path.join(root, header)
        else:
            # This is a named project adapter, not an unknown-model fallback.  The
            # source JSON explicitly identifies the exporter; a missing sidecar is fatal.
            header = os.path.join(root, "sw", "bench", "cifar_int8.h")
        model = _cifar_from_header(os.path.abspath(header), data, path)
        model.source["format"] = "project-cifar-json+header"
        model.source["input_path"] = path.replace("\\", "/")
        model.source["input_sha256"] = sha256_file(path)
        return model
    raise _located(path, "unrecognized model description; expected epv-autotile-v1 or the "
                        "project cifar10_int8 exporter JSON (no ONNX/fallback path)")


def write_model(path: str, model: Model) -> None:
    from flow.atomic_json import write_json_atomic
    write_json_atomic(path, model_to_dict(model))
