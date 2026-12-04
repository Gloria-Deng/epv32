from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from tools.autotile.bench import generate_kws_bench
from tools.autotile.codegen import (generate_api_header, generate_expected_header, generate_model_c,
                                    generate_weights_header, weight_arrays)
from tools.autotile.gate import selftest as gate_selftest, validate_archive
from tools.autotile.ir import CompileError, graph_from_dict
from tools.autotile.parser import (load_model, model_from_dict, model_to_dict,
                                   parse_c_arrays)
from tools.autotile.reference import forward, requant, validate_model_reference
from tools.autotile.regalloc import AllocationError, VReg, VecOp, allocate
from tools.autotile.search import TileConfig, candidates_for, search

ROOT = Path(__file__).resolve().parents[3]


def test_trained_keyword_depthwise_packing_and_edge_frames(tmp_path):
    import numpy as np

    from tools.autotile.codegen import LayerEmitter
    from tools.autotile.kws import depthwise_graph
    from tools.autotile.reference import evaluate_layer
    from tools.kws_model import forward_int8

    bundle = ROOT / "results/bench/kws/wuzhen_50487971_pool2"
    subprocess.run([sys.executable, str(ROOT / "tools/train_kws.py"), "export", "--bundle",
                    str(bundle), "--out", str(tmp_path)], check=True, capture_output=True)
    with np.load(bundle / "quantized.npz") as data:
        quantized = dict(data)
    metadata = json.loads((bundle / "quant.json").read_text(encoding="utf-8"))
    for name in ("conv1", "dw1", "pw1", "dw2", "pw2", "fc"):
        quantized[name + "_shift"] = metadata[name + "_shift"]
        quantized[name + "_multiplier"] = np.asarray(metadata[name + "_m"], dtype=np.int32)
    _, expected = forward_int8(quantized["features"], quantized)
    graph = depthwise_graph(tmp_path)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    for layer, input_name in zip(graph.layers, ("conv1", "pw1")):
        packed = np.asarray(arrays[layer.name]["weights"]).reshape(4, 3, 4, 4)
        diagonal = np.diagonal(packed, axis1=2, axis2=3)
        assert np.count_nonzero(packed) == np.count_nonzero(diagonal)
        assert diagonal.transpose(0, 2, 1).ravel().tolist() == layer.weights
        _, report = LayerEmitter(graph, layer, plan[layer.name], arrays).emit(fuse_relu=True)
        assert report["spills"] == 0
        results = np.maximum(0, [evaluate_layer(layer, row.ravel().tolist()) for row in expected[input_name]])
        results = results.reshape(expected[layer.name].shape)
        np.testing.assert_array_equal(results[:, (0, -1)], expected[layer.name][:, (0, -1)])
        np.testing.assert_array_equal(results, expected[layer.name])


def tiny_graph(kind="conv2d", kernel=(3, 3)):
    if kind == "conv2d":
        return dict(name="tiny", input_name="x", input_shape=[5, 5, 3], layers=[
            dict(name="conv", kind="conv2d", input_name="x", output_name="y",
                 input_shape=[5, 5, 3], output_shape=[5, 5, 4], kernel=list(kernel),
                 stride=[1, 1], padding="SAME", weights=[(i % 7) - 3 for i in range(4 * kernel[0] * kernel[1] * 3)],
                 bias=[1, -1, 2, 0], multiplier=[1 << 29, -(1 << 29), 1 << 28, 1 << 30],
                 shift=3, zero_point=-2)])
    return dict(name="tiny1d", input_name="x", input_shape=[7, 3], layers=[
        dict(name="conv", kind="conv1d", input_name="x", output_name="y",
             input_shape=[7, 3], output_shape=[7, 4], kernel=[3], stride=[1], padding="SAME",
             weights=[(i % 7) - 3 for i in range(4 * 3 * 3)], bias=[1, -1, 2, 0],
             multiplier=[1 << 29, -(1 << 29), 1 << 28, 1 << 30], shift=3, zero_point=-2)])


def test_project_cifar_json_binds_real_header_and_python_reference():
    model = load_model(ROOT / "results/bench/cifar10_int8.json", ROOT)
    assert model.graph.name == "cifar10_int8"
    assert model.source["format"] == "project-cifar-json+header"
    assert model.source["header_sha256"]
    assert len(model.test_inputs) == 24
    assert len(model.graph.layers[0].weights) == 16 * 9 * 16
    result = validate_model_reference(model)
    assert result["bit_exact_with_exporter_logits"]
    assert len(result["per_layer"]["l1"]) == 24 * 6 * 6 * 16


def test_header_parser_locates_declared_length_failure():
    text = "static const int8_t bad[3] = {1, 2};"
    with pytest.raises(CompileError, match="sidecar.h:bad.*declared"):
        parse_c_arrays(text, "sidecar.h")


def test_missing_cifar_sidecar_does_not_fallback(tmp_path):
    path = tmp_path / "cifar10_int8.json"
    path.write_text(json.dumps({"benchmark": "cifar10_int8: real", "weights_header": "missing.h"}))
    with pytest.raises(CompileError, match="missing.h.*missing"):
        load_model(path, tmp_path)


@pytest.mark.parametrize("patch,match", [
    ({"weights": [1]}, "weights: length"),
    ({"multiplier": [1]}, "multiplier: length"),
    ({"shift": 32}, "shift: 32 outside"),
    ({"zero_point": 128}, "zero_point: outside"),
    ({"kind": "conv3d"}, "unsupported"),
])
def test_strict_ir_negative_cases(patch, match):
    data = tiny_graph()
    data["layers"][0].update(patch)
    with pytest.raises(CompileError, match=match):
        graph_from_dict(data)


def test_output_shape_is_inferred_not_silently_accepted():
    data = tiny_graph()
    data["layers"][0]["output_shape"] = [4, 4, 4]
    with pytest.raises(CompileError, match="shape inference gives"):
        graph_from_dict(data)


def test_requant_matches_rtl_negative_arithmetic_shift():
    # hi=-7, rounding adds 2 -> -5; RTL arithmetic >>>2 = -2, not away-from-zero -1.
    assert requant(-15, 1 << 30, 2, 0) == -2
    assert requant(-10**9, 1 << 30, 1, 0) == -128
    assert requant(10**9, 1 << 30, 1, 0) == 127


def test_conv1d_reference_and_json_roundtrip():
    graph = graph_from_dict(tiny_graph("conv1d"))
    x = [((i * 11) % 31) - 15 for i in range(7 * 3)]
    y = forward(graph, x)
    assert len(y) == 7 * 4
    data = {"format": "epv-autotile-v1", "graph": json.loads(json.dumps({
        "name": graph.name, "input_name": graph.input_name, "input_shape": list(graph.input_shape),
        "layers": model_to_dict(load_model(ROOT / "tools/autotile/models/kws.json", ROOT))["graph"]["layers"][:1]
    }))}
    # The project's KWS fixture is the round-trip source; it also covers SAME and channel tails.
    model = load_model(ROOT / "tools/autotile/models/kws.json", ROOT)
    restored = model_from_dict(model_to_dict(model))
    assert restored.graph.input_shape == (13, 3)
    assert forward(restored.graph, restored.test_inputs[0]) == forward(model.graph, model.test_inputs[0])


def test_kws_scalar_weights_are_declared_independently_of_packed_weights():
    model = load_model(ROOT / "tools/autotile/models/kws.json", ROOT)
    bench = generate_kws_bench(model)
    for layer in model.graph.layers:
        if layer.kind in ("conv1d", "fc"):
            symbol = f"at_kws_smoke_scalar_w_{layer.name}"
            assert f"static const int8_t {symbol}[{len(layer.weights)}]" in bench
            assert bench.count(symbol) == 2  # one definition and one scalar-loop use


def test_search_covers_tiles_packing_reuse_and_tails():
    model = load_model(ROOT / "tools/autotile/models/kws.json", ROOT)
    result = search(model.graph)
    assert result["measured"] is False
    assert result["candidate_count"] > 100
    configs = [row["config"] for layer in result["layers"] for row in layer["candidates"]]
    assert {c["packing"] for c in configs} == {"pixel_major", "channel_major"}
    assert {c["loop_order"] for c in configs} == {"k_ic_oc", "oc_k_ic"}
    assert any(c["weight_reuse"] for c in configs)
    assert {c["output_tail"] for c in configs} >= {"vector", "scalar"}
    assert {"nhwc16", "oc4_ic4", "pixels4_channels4"} <= {c["lane_pack"] for c in configs}
    assert all(layer["pareto_ids"] for layer in result["layers"])
    assert all("NOT_CYCLES" in row["cost_basis"] for layer in result["layers"] for row in layer["candidates"])


def test_regalloc_spills_reloads_and_honours_fixed_registers():
    a, b, c, d = VReg("a", 0), VReg("b", 1), VReg("c"), VReg("d")
    ops = [VecOp("def {a};", (a,)), VecOp("def {b};", (b,)), VecOp("def {c};", (c,)),
           VecOp("def {d};", (d,)), VecOp("use {a} {b};", uses=(a, b))]
    result = allocate(ops, nregs=2, spill_base="at_spill")
    assert result.spills >= 1 and result.reloads >= 1
    assert result.assignments["a"] == 0 and result.assignments["b"] == 1
    assert result.slots >= 1
    assert any("epv_svb" in line for line in result.lines)
    assert any("epv_lvb" in line and "at_spill" in line for line in result.lines)


def test_regalloc_in_place_fixed_and_pressure_failure():
    a = VReg("a", 0)
    result = allocate([VecOp("def {a};", (a,)), VecOp("inplace {a};", (a,), (a,))], 2)
    assert "inplace 0;" in result.lines
    x, y, z = VReg("x", 0), VReg("y", 1), VReg("z")
    with pytest.raises(AllocationError):
        allocate([VecOp("def {x};", (x,)), VecOp("def {y};", (y,)), VecOp("def {z};", (z,)),
                  VecOp("three {x} {y} {z};", uses=(x, y, z))], 2)


def test_generated_c_has_only_literal_vregs_and_tail_buffers():
    model = load_model(ROOT / "tools/autotile/models/kws.json", ROOT)
    result = search(model.graph)
    plan = {name: TileConfig(**cfg) for name, cfg in result["selected"].items()}
    arrays = weight_arrays(model.graph, plan)
    assert len(arrays["fc"]["weights"]) == 3 * 32
    assert arrays["fc"]["weights"][19] == model.graph.layers[-1].weights[19]
    text, report = generate_model_c(model.graph, plan, arrays, "weights.h")
    assert not re.search(r"\{[a-z]+_\d+\}", text)
    assert "__asm__" not in text and "asm(" not in text
    assert "EPV_SVB_BUF" in text and "EPV_SVB_HAS_TAIL" in text
    for match in re.finditer(r"epv_(?:lvb|svb|vreq4|vrelu8|vmax8|vdot8|vmac4)\((\d)", text):
        assert 0 <= int(match.group(1)) <= 7
    assert all(row["spills"] >= 0 for row in report.values())
    header = generate_api_header(model.graph)
    assert "at_kws_smoke_forward" in header and "caller" in header


def test_oc4_weight_repacking_is_real_not_a_label(tmp_path):
    data = tiny_graph("conv1d")
    graph = graph_from_dict(data)
    cfg = TileConfig(lane_pack="oc4_ic4", oc_tile=4, spatial_tile=1)
    arrays = weight_arrays(graph, {graph.layers[0].name: cfg})
    packed = arrays["conv"]["weights"]
    assert len(packed) == 1 * 3 * 1 * 16
    # oc=1, k=0, ic=1 maps to oc-within-group 1, channel-within-group 1.
    index = (0 * 3 + 0) * 16 + 4 + 1
    assert packed[index] == graph.layers[0].weights[1 * 9 + 1]


def test_independent_gate_injections_bite(capsys):
    assert gate_selftest() == 0
    assert "failed=0" in capsys.readouterr().out


MOCK_EPV_H = r'''
#ifndef MOCK_EPV_H
#define MOCK_EPV_H
#include <stdint.h>
#include <string.h>
#define EPV_SVB_TAIL 16
#define EPV_SVB_HAS_TAIL(name,n) _Static_assert(sizeof(name)>=(n)+16,"tail");
#define EPV_SVB_BUF(name,n) int8_t name[(n)+16]; EPV_SVB_HAS_TAIL(name,n)
#define VCFG_S(s) (s)
#define VCFG_RND 0x10000
#define VCFG_RB(rb) (((rb)&255)<<8)
static uint8_t mock_v[8][16];
static int mock_shift, mock_rb;
static inline void mock_cfg(int c) { mock_shift=c&31; mock_rb=(c>>8)&255; if(mock_rb>=128) mock_rb-=256; }
static inline void epv_cfg(int c) { mock_cfg(c); }
static inline int32_t mock_i32(const uint8_t *p) { int32_t v; memcpy(&v,p,4); return v; }
static inline void mock_put_i32(uint8_t *p,int32_t v) { memcpy(p,&v,4); }
static inline void epv_lvb(int vd,uint32_t off,uintptr_t addr) { memcpy(mock_v[vd],(const void *)(addr+off),16); }
static inline void epv_svb(int vs,uint32_t off,uintptr_t addr) { memcpy((void *)(uintptr_t)(addr+off),mock_v[vs],16); }
static inline void epv_mvx(int vd,uint32_t v) { for(int j=0;j<4;++j) memcpy(mock_v[vd]+4*j,&v,4); }
static inline void mock_dot(int32_t *rd,int a,int b) { int32_t v=0; for(int j=0;j<16;++j) v+=(int32_t)(int8_t)mock_v[a][j]*(int8_t)mock_v[b][j]; *rd=v; }
#define epv_vdot8(rd,a,b) mock_dot(&(rd),a,b)
static inline void epv_vmac4(int d,int a,int b) { for(int j=0;j<4;++j) { int32_t v=mock_i32(mock_v[d]+4*j); for(int m=0;m<4;++m) v+=(int32_t)(int8_t)mock_v[a][4*j+m]*(int8_t)mock_v[b][4*j+m]; mock_put_i32(mock_v[d]+4*j,v); } }
static inline void epv_vreq4(int d,int a,int b) { for(int j=0;j<4;++j) { int64_t t=((int64_t)mock_i32(mock_v[a]+4*j)*(int64_t)mock_i32(mock_v[b]+4*j)+(1LL<<30))>>31; if(mock_shift) t+=1LL<<(mock_shift-1); t>>=mock_shift; t+=mock_rb; mock_v[d][j]=(uint8_t)(int8_t)(t>127?127:(t< -128?-128:t)); } }
static inline void epv_vrelu8(int d,int a) { for(int j=0;j<16;++j) { int v=(int8_t)mock_v[a][j]; mock_v[d][j]=(uint8_t)(v>0?v:0); } }
static inline void epv_vmax8(int d,int a,int b) { for(int j=0;j<16;++j) { int x=(int8_t)mock_v[a][j],y=(int8_t)mock_v[b][j]; mock_v[d][j]=(uint8_t)(x>y?x:y); } }
#endif
'''


def native_generated_check(tmp_path, model, mutate=False, plan=None):
    """Compile generated C against a byte-lane EPV model; require full Python bytes."""
    import shutil
    compiler = shutil.which("gcc")
    if compiler is None and Path(r"E:\msys64\ucrt64\bin\gcc.exe").is_file():
        compiler = r"E:\msys64\ucrt64\bin\gcc.exe"
    assert compiler, "native GCC required for generated-code negative tests"
    graph = model.graph
    if plan is None:
        doc = search(graph)
        plan = {name: TileConfig(**cfg) for name, cfg in doc["selected"].items()}
    reference = validate_model_reference(model)
    if mutate:
        graph.layers[-1].bias[0] += 4096
    arrays = weight_arrays(graph, plan)
    prefix = graph.name
    model_c, _ = generate_model_c(graph, plan, arrays, "weights.h")
    (tmp_path / "epv32_hw.h").write_text(MOCK_EPV_H, encoding="utf-8")
    (tmp_path / "weights.h").write_text(generate_weights_header(graph, plan, arrays), encoding="utf-8")
    (tmp_path / "expected.h").write_text(generate_expected_header(graph, reference, model.test_inputs), encoding="utf-8")
    # Host pointers may exceed 32 bits (notably stack buffers).  Widen only the
    # test copy's address casts; generated RISC-V source remains byte-identical.
    native_c = model_c.replace("(uint32_t)(uintptr_t)", "(uintptr_t)")
    (tmp_path / "model.c").write_text(native_c, encoding="utf-8")
    checks = []
    for layer in graph.layers:
        n = math.prod(layer.output_shape)
        name = layer.output_name
        checks.append(f'{{ int nbad=0; for(int i=0;i<{n};++i) nbad += at_{prefix}_{name}[i] != (at_{prefix}_py_{name}+s*{n})[i]; bad+=nbad; printf("LAYER {name} %d\\n",nbad); }}')
    checks.append(f'for(int i=0;i<{math.prod(graph.output_shape)};++i) bad += output[i] != (at_{prefix}_py_logits+s*{math.prod(graph.output_shape)})[i];')
    harness = f'''#include <stdio.h>
#include "model.c"
#include "expected.h"
int main(void) {{ int bad=0; int8_t output[{math.prod(graph.output_shape)}];
for(int s=0;s<{len(model.test_inputs)};++s) {{ at_{prefix}_forward(at_{prefix}_test_inputs+s*{math.prod(graph.input_shape)},output);
{os.linesep.join(checks)} }}
printf("BAD %d\\n",bad); return 0; }}
'''
    (tmp_path / "check.c").write_text(harness, encoding="utf-8")
    exe = tmp_path / "check.exe"
    env = dict(os.environ)
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run([compiler, "-std=gnu11", "-O0", "-no-pie", "-Wl,--image-base=0x400000", "-I", str(tmp_path),
                           str(tmp_path / "check.c"), "-o", str(exe)], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr
    match = re.search(r"BAD (\d+)", proc.stdout)
    assert match, proc.stdout
    return int(match.group(1)), model_c


def test_native_generated_cifar_vmac16_and_corruption_negative(tmp_path):
    model = load_model(ROOT / "results/bench/cifar10_int8.json", ROOT)
    bad, text = native_generated_check(tmp_path, model)
    assert bad == 0
    conv1 = text[text.index("static void at_cifar10_int8_op_conv1"):text.index("static void at_cifar10_int8_op_relu1")]
    assert "epv_vmac4(4, 0, 1)" in conv1 and "int32_t dot" not in conv1
    bad, _ = native_generated_check(tmp_path, model, mutate=True)
    assert bad > 0, "corrupted weights must fail full-byte comparison"


def test_native_generated_kws_tails_and_corruption_negative(tmp_path):
    from tools.autotile.bench import generate_kws_bench
    model = load_model(ROOT / "tools/autotile/models/kws.json", ROOT)
    bad, text = native_generated_check(tmp_path, model)
    assert bad == 0
    # Conv1D and MaxPool must multiply output position by stride, including stride=2.
    assert "pos * 2 +" in text and "(p0 + pi) * 1 +" in text
    assert "ic0 + lane < 20" in text  # FC non-16B input tail
    bench = generate_kws_bench(model)
    assert "scalar_auto_mismatch+=(uint32_t)nbad" in bench
    assert "py_scalar_mismatch+=(uint32_t)nbad" in bench
    assert "py_auto_mismatch+=(uint32_t)nbad" in bench
    bad, _ = native_generated_check(tmp_path, model, mutate=True)
    assert bad > 0, "corrupted weights must fail full-byte comparison"


def test_kws_four_channel_convolutions_and_classifier(tmp_path):
    model = load_model(ROOT / "tools/autotile/models/kws.json", ROOT)
    selected = search(model.graph)["selected"]
    plan = {name: TileConfig(**cfg) for name, cfg in selected.items()}
    for layer in model.graph.layers:
        if layer.kind in ("conv1d", "fc"):
            plan[layer.name] = TileConfig(lane_pack="oc4_ic4", packing="channel_major")
    bad, _ = native_generated_check(tmp_path, model, plan=plan)
    assert bad == 0


def test_unknown_json_format_fails_instead_of_onnx_fallback(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"nodes": [], "ir_version": 9}))
    with pytest.raises(CompileError, match="no ONNX/fallback"):
        load_model(path, tmp_path)
