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
from tools.autotile.codegen import (generate_api_header, generate_broadcast_relu_c,
                                    generate_expected_header, generate_model_c,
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

    bundle = ROOT / "03_实验与结果/results/bench/kws/wuzhen_50487971_pool2"
    subprocess.run([sys.executable, str(ROOT / "02_验证与工具/tools/train_kws.py"), "export", "--bundle",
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
    model = load_model(ROOT / "03_实验与结果/results/bench/cifar10_int8.json", ROOT)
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
        "layers": model_to_dict(load_model(ROOT / "02_验证与工具/tools/autotile/models/kws.json", ROOT))["graph"]["layers"][:1]
    }))}
    # The project's KWS fixture is the round-trip source; it also covers SAME and channel tails.
    model = load_model(ROOT / "02_验证与工具/tools/autotile/models/kws.json", ROOT)
    restored = model_from_dict(model_to_dict(model))
    assert restored.graph.input_shape == (13, 3)
    assert forward(restored.graph, restored.test_inputs[0]) == forward(model.graph, model.test_inputs[0])


def test_kws_scalar_weights_are_declared_independently_of_packed_weights():
    model = load_model(ROOT / "02_验证与工具/tools/autotile/models/kws.json", ROOT)
    bench = generate_kws_bench(model)
    for layer in model.graph.layers:
        if layer.kind in ("conv1d", "fc"):
            symbol = f"at_kws_smoke_scalar_w_{layer.name}"
            assert f"static const int8_t {symbol}[{len(layer.weights)}]" in bench
            assert bench.count(symbol) == 2  # one definition and one scalar-loop use


def test_search_covers_tiles_packing_reuse_and_tails():
    model = load_model(ROOT / "02_验证与工具/tools/autotile/models/kws.json", ROOT)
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
    model = load_model(ROOT / "02_验证与工具/tools/autotile/models/kws.json", ROOT)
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
#define epv_xmv(rd,vs) memcpy(&(rd),mock_v[vs],4)
static inline void mock_dot(int32_t *rd,int a,int b) { int32_t v=0; for(int j=0;j<16;++j) v+=(int32_t)(int8_t)mock_v[a][j]*(int8_t)mock_v[b][j]; *rd=v; }
#define epv_vdot8(rd,a,b) mock_dot(&(rd),a,b)
static inline void epv_vmac4(int d,int a,int b) { for(int j=0;j<4;++j) { int32_t v=mock_i32(mock_v[d]+4*j); for(int m=0;m<4;++m) v+=(int32_t)(int8_t)mock_v[a][4*j+m]*(int8_t)mock_v[b][4*j+m]; mock_put_i32(mock_v[d]+4*j,v); } }
static inline void epv_vreq4(int d,int a,int b) { for(int j=0;j<4;++j) { int64_t t=((int64_t)mock_i32(mock_v[a]+4*j)*(int64_t)mock_i32(mock_v[b]+4*j)+(1LL<<30))>>31; if(mock_shift) t+=1LL<<(mock_shift-1); t>>=mock_shift; t+=mock_rb; mock_v[d][j]=(uint8_t)(int8_t)(t>127?127:(t< -128?-128:t)); } }
static inline void epv_vrelu8(int d,int a) { for(int j=0;j<16;++j) { int v=(int8_t)mock_v[a][j]; mock_v[d][j]=(uint8_t)(v>0?v:0); } }
static inline void epv_vmax8(int d,int a,int b) { for(int j=0;j<16;++j) { int x=(int8_t)mock_v[a][j],y=(int8_t)mock_v[b][j]; mock_v[d][j]=(uint8_t)(x>y?x:y); } }
#endif
'''


def run_native_check(tmp_path, harness):
    import shutil
    compiler = shutil.which("gcc")
    if compiler is None and Path(r"E:\msys64\ucrt64\bin\gcc.exe").is_file():
        compiler = r"E:\msys64\ucrt64\bin\gcc.exe"
    assert compiler, "native GCC required for generated-code negative tests"
    (tmp_path / "check.c").write_text(harness, encoding="utf-8")
    exe = tmp_path / "check.exe"
    env = dict(os.environ)
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run([compiler, "-std=gnu11", "-O0", "-no-pie", "-Wl,--image-base=0x400000", "-I", str(tmp_path),
                           str(tmp_path / "check.c"), "-o", str(exe)], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr
    return subprocess.run([str(exe)], capture_output=True, text=True, timeout=120, env=env)


def native_generated_check(tmp_path, model, mutate=False, plan=None):
    """Compile generated C against a byte-lane EPV model; require full Python bytes."""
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
    checks.append(f'for(int i=0;i<{math.prod(graph.output_shape)};++i) bad += output[i] != (at_{prefix}_py_{graph.output_name}+s*{math.prod(graph.output_shape)})[i];')
    harness = f'''#include <stdio.h>
#include "model.c"
#include "expected.h"
int main(void) {{ int bad=0; int8_t output[{math.prod(graph.output_shape)}];
for(int s=0;s<{len(model.test_inputs)};++s) {{ at_{prefix}_forward(at_{prefix}_test_inputs+s*{math.prod(graph.input_shape)},output);
{os.linesep.join(checks)} }}
printf("BAD %d\\n",bad); return 0; }}
'''
    proc = run_native_check(tmp_path, harness)
    assert proc.returncode == 0, proc.stderr
    match = re.search(r"BAD (\d+)", proc.stdout)
    assert match, proc.stdout
    return int(match.group(1)), model_c


def test_optional_conv1_wide_tile_is_opt_in_and_pins_long_lived_registers():
    from dataclasses import replace
    from tools.autotile.codegen import LayerEmitter

    model = load_model(ROOT / "03_实验与结果/results/bench/cifar10x10_20261204/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(10, 10, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    compact_graph = replace(graph, input_shape=(10, 10, 3), layers=[compact, *graph.layers[1:]])
    plan = {name: TileConfig(**cfg) for name, cfg in search(compact_graph)["selected"].items()}
    arrays = weight_arrays(compact_graph, plan)
    common = dict(prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
                  convolution="auto", wide_conv2_tile="four-rows", fuse_conv2_requant_relu=True)
    selections = {}
    default = generate_broadcast_relu_c(compact_graph, plan, arrays, "weights.h", selections=selections, **common)
    candidate = generate_broadcast_relu_c(compact_graph, plan, arrays, "weights.h",
                                          selections=selections, conv1_wide_tile=(4, 3), **common)
    assert selections["conv1"] == "wide_rgb-4x3-opt-in"
    assert default != candidate
    conv1 = candidate[candidate.index("static void at_cifar10_int8_op_conv1"):
                      candidate.index("static void at_cifar10_int8_op_conv2")]
    assert "epv_lvb(14," in conv1 and "epv_lvb(15," in conv1
    assert "epv_vmac4s(11," in conv1
    assert "epv_svb(" not in conv1, [line for line in conv1.splitlines() if "epv_svb(" in line]
    candidate4x4 = generate_broadcast_relu_c(compact_graph, plan, arrays, "weights.h",
                                             selections=selections, conv1_wide_tile=(4, 4), **common)
    assert selections["conv1"] == "wide_rgb-4x4-opt-in"
    conv1_4x4 = candidate4x4[candidate4x4.index("static void at_cifar10_int8_op_conv1"):
                            candidate4x4.index("static void at_cifar10_int8_op_conv2")]
    assert "epv_lvb(18," in conv1_4x4 and "epv_lvb(19," in conv1_4x4
    assert "epv_vmac4s(15," in conv1_4x4
    assert "epv_svb(" not in conv1_4x4
    body, report = LayerEmitter(compact_graph, compact, plan["conv1"], arrays).emit(
        fuse_relu=True, prepack_rgb=True, conv1_wide_tile=(4, 3))
    assert report["spills"] == report["reloads"] == 0
    assert max(report["fixed_assignments"].values()) == 15
    body, report = LayerEmitter(compact_graph, compact, plan["conv1"], arrays).emit(
        fuse_relu=True, prepack_rgb=True, conv1_wide_tile=(4, 4))
    assert report["spills"] == report["reloads"] == 0
    assert report["fixed_assignments"]["w_1"] == 18
    assert report["fixed_assignments"]["m_2"] == 19
    assert max(report["fixed_assignments"].values()) == 19
    with pytest.raises(ValueError, match="two pinned registers"):
        LayerEmitter(compact_graph, compact, plan["conv1"], arrays).emit(conv1_wide_tile=(5, 4))
    with pytest.raises(ValueError, match="compact 10x10"):
        LayerEmitter(graph, first, plan["conv1"], arrays).emit(conv1_wide_tile=(4, 3))


def test_optional_conv2_6x2_tile_preserves_default_and_pins_twelve_accumulators():
    import hashlib
    from dataclasses import replace
    from tools.autotile.codegen import LayerEmitter
    from tools.autotile.ir import validate_graph

    model = load_model(ROOT / "03_实验与结果/results/bench/cifar10x10_20261204/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(10, 10, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    graph = validate_graph(replace(graph, input_shape=(10, 10, 3), layers=[compact, *graph.layers[1:]]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    common = dict(prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
                  convolution="auto", fuse_conv2_requant_relu=True)
    selections = {}
    default = generate_broadcast_relu_c(graph, plan, arrays, "weights.h",
                                        selections=selections, wide_conv2_tile="four-rows", **common)
    assert selections["conv2"] == "wide-four-rows"
    candidate = generate_broadcast_relu_c(graph, plan, arrays, "weights.h",
                                          selections=selections, wide_conv2_tile="6x2", **common)
    assert selections["conv2"] == "wide-6x2"
    assert candidate != default
    conv2 = candidate[candidate.index("static void at_cifar10_int8_op_conv2"):]
    assert "for (int y = 0; y < 6; y += 2) for (int x = 0; x < 6; x += 6)" in conv2
    assert "epv_lvb(14," in conv2 and "epv_lvb(15," in conv2
    assert "epv_vmac4s(11," in conv2
    body, report = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(6, 2), requant_relu=True)
    assert report["spills"] == report["reloads"] == 0
    assert max(report["fixed_assignments"].values()) == 15


def test_optional_conv2_four_cols_tile_pins_twelve_accumulators():
    from dataclasses import replace
    from tools.autotile.codegen import LayerEmitter
    from tools.autotile.ir import validate_graph

    model = load_model(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(12, 12, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    graph = validate_graph(replace(graph, input_shape=(12, 12, 3), layers=[compact, *graph.layers[1:]]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    selections = {}
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "weights.h", prepack_rgb=True, rowwise_conv2=True,
        unroll_conv2=True, convolution="auto", wide_conv2_tile="four-cols",
        fuse_conv2_requant_relu=True, selections=selections)
    assert selections["conv2"] == "wide-four-cols"
    conv2 = code[code.index("static void at_cifar10_int8_op_conv2"):]
    assert "for (int y = 0; y < 6; y += 3) for (int x = 0; x < 8; x += 4)" in conv2
    assert "for (int y = 6; y < 8; y += 2) for (int x = 0; x < 6; x += 6)" in conv2
    assert "for (int x = 6; x < 8; x += 2)" in conv2
    body, report = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(4, 3), requant_relu=True)
    assert report["spills"] == report["reloads"] == 0
    assert max(report["fixed_assignments"].values()) == 15


def test_optional_conv2_bias_reuse_pins_v12_and_preserves_default():
    from dataclasses import replace
    from tools.autotile.codegen import LayerEmitter
    from tools.autotile.ir import validate_graph

    model = load_model(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(12, 12, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    graph = validate_graph(replace(graph, input_shape=(12, 12, 3), layers=[compact, *graph.layers[1:]]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    common = dict(prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
                  convolution="auto", wide_conv2_tile="four-rows", fuse_conv2_requant_relu=True)
    default = generate_broadcast_relu_c(graph, plan, arrays, "weights.h", **common)
    selections = {}
    candidate = generate_broadcast_relu_c(graph, plan, arrays, "weights.h", selections=selections,
                                          reuse_wide_conv2_bias=True, **common)
    assert selections["conv2"] == "wide-four-rows-bias-reuse"
    assert candidate != default
    conv2 = candidate[candidate.index("static void at_cifar10_int8_op_conv2"):]
    assert conv2.count("epv_lvb(12, oc * 4, (uint32_t)(uintptr_t)at_cifar10_int8_b_conv2)") == 1
    assert "epv_lvb(0, oc * 4, (uint32_t)(uintptr_t)at_cifar10_int8_b_conv2)" not in conv2
    assert "epv_vmax8(0, 12, 12)" in conv2
    body, report = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(3, 4), requant_relu=True, reuse_wide_bias=True)
    assert report["spills"] == report["reloads"] == 0
    assert max(report["fixed_assignments"].values()) == 15


def test_optional_conv2_four_by_four_uses_eighteen_registers_without_spills():
    import hashlib
    from dataclasses import replace
    from tools.autotile.codegen import LayerEmitter
    from tools.autotile.ir import validate_graph

    model = load_model(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(12, 12, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    graph = validate_graph(replace(graph, input_shape=(12, 12, 3), layers=[compact, *graph.layers[1:]]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    common = dict(prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
                  convolution="auto", fuse_conv2_requant_relu=True)
    selections = {}
    default = generate_broadcast_relu_c(graph, plan, arrays, "weights.h", selections=selections,
                                       wide_conv2_tile="four-rows", **common)
    assert selections["conv2"] == "wide-four-rows"
    candidate = generate_broadcast_relu_c(graph, plan, arrays, "weights.h", selections=selections,
                                         wide_conv2_tile="4x4", **common)
    assert selections["conv2"] == "wide-4x4"
    assert candidate != default
    conv2 = candidate[candidate.index("static void at_cifar10_int8_op_conv2"):]
    assert "for (int y = 0; y < 8; y += 4) for (int x = 0; x < 8; x += 4)" in conv2
    assert conv2.count("epv_lvb(16,") == 9 and conv2.count("epv_lvb(17,") == 1
    assert conv2.count("epv_lvb(0, oc * 4, (uint32_t)(uintptr_t)at_cifar10_int8_b_conv2)") == 1
    for acc in range(16):
        assert f"epv_vmac4s({acc}," in conv2
        assert f"epv_vreq4_relu({acc}, {acc}, 17)" in conv2
    assert "at_spill" not in conv2 and "epv_svb(" not in conv2
    body, report = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(4, 4), requant_relu=True)
    assert report["spills"] == report["reloads"] == 0
    assert report["max_live"] == 18
    assert {report["fixed_assignments"][f"acc_{index}"] for index in range(3, 19)} == set(range(16))
    assert report["fixed_assignments"]["w_1"] == 16
    assert report["fixed_assignments"]["m_2"] == 17
    reused_body, reused = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(4, 4), requant_relu=True, reuse_wide_bias=True)
    assert reused["spills"] == reused["reloads"] == 0
    assert reused["max_live"] == 18
    assert reused["fixed_assignments"]["bias_1"] == 18
    assert reused["fixed_assignments"]["w_2"] == 16
    assert reused["fixed_assignments"]["m_3"] == 17
    reused_code = generate_broadcast_relu_c(
        graph, plan, arrays, "weights.h", selections=selections,
        wide_conv2_tile="4x4", reuse_wide_conv2_bias=True, **common)
    assert selections["conv2"] == "wide-4x4-bias-reuse"
    reused_conv2 = reused_code[reused_code.index("static void at_cifar10_int8_op_conv2"):]
    assert reused_conv2.count("epv_lvb(18, oc * 4, (uint32_t)(uintptr_t)at_cifar10_int8_b_conv2)") == 1
    assert "epv_lvb(0, oc * 4, (uint32_t)(uintptr_t)at_cifar10_int8_b_conv2)" not in reused_conv2
    assert "epv_vmax8(0, 18, 18)" in reused_conv2
    assert "at_spill" not in reused_conv2 and "epv_svb(" not in reused_conv2


def test_optional_conv2_six_by_three_uses_twenty_registers_without_spills():
    from dataclasses import replace
    from tools.autotile.codegen import LayerEmitter
    from tools.autotile.ir import validate_graph

    model = load_model(ROOT / "03_实验与结果/results/bench/cifar10x10_20261204/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(10, 10, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    graph = validate_graph(replace(graph, input_shape=(10, 10, 3), layers=[compact, *graph.layers[1:]]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    common = dict(prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
                  convolution="auto", fuse_conv2_requant_relu=True)
    selections = {}
    default = generate_broadcast_relu_c(graph, plan, arrays, "weights.h", selections=selections,
                                       wide_conv2_tile="four-rows", **common)
    assert selections["conv2"] == "wide-four-rows"
    candidate = generate_broadcast_relu_c(graph, plan, arrays, "weights.h", selections=selections,
                                         wide_conv2_tile="6x3", **common)
    assert selections["conv2"] == "wide-6x3"
    assert candidate != default
    conv2 = candidate[candidate.index("static void at_cifar10_int8_op_conv2"):]
    assert "for (int y = 0; y < 6; y += 3) for (int x = 0; x < 6; x += 6)" in conv2
    assert conv2.count("epv_lvb(18,") == 9 and conv2.count("epv_lvb(19,") == 1
    assert conv2.count("epv_lvb(0, oc * 4, (uint32_t)(uintptr_t)at_cifar10_int8_b_conv2)") == 1
    for acc in range(18):
        assert f"epv_vmac4s({acc}," in conv2
        assert f"epv_vreq4_relu({acc}, {acc}, 19)" in conv2
    assert "at_spill" not in conv2 and "epv_svb(" not in conv2
    body, report = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(6, 3), requant_relu=True)
    assert report["spills"] == report["reloads"] == 0
    assert report["max_live"] == 20 and report["spill_slots"] == 0
    assert {report["fixed_assignments"][f"acc_{index}"] for index in range(3, 21)} == set(range(18))
    assert report["fixed_assignments"]["w_1"] == 18
    assert report["fixed_assignments"]["m_2"] == 19
    with pytest.raises(ValueError, match="three pinned registers"):
        LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
            fuse_relu=True, wide_tile=(6, 3), reuse_wide_bias=True)


def test_optional_conv1_four_by_three_source_remains_byte_identical():
    import hashlib
    from dataclasses import replace
    from tools.autotile.codegen import LayerEmitter

    model = load_model(ROOT / "03_实验与结果/results/bench/cifar10x10_20261204/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(10, 10, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    compact_graph = replace(graph, input_shape=(10, 10, 3), layers=[compact, *graph.layers[1:]])
    plan = {name: TileConfig(**cfg) for name, cfg in search(compact_graph)["selected"].items()}
    arrays = weight_arrays(compact_graph, plan)
    selections = {}
    code = generate_broadcast_relu_c(
        compact_graph, plan, arrays, "autotile_cifar10_int8_weights.h", selections=selections,
        prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True, convolution="auto",
        wide_conv2_tile="four-rows", fuse_conv2_requant_relu=True, conv1_wide_tile=(4, 3))
    assert hashlib.sha256(code.encode("utf-8")).hexdigest() == \
        "95e48f4778fc6003f52ec00da420ee3cf7561fd9bb72d43d2d38a0689c28e28b"
    assert selections["conv1"] == "wide_rgb-4x3-opt-in"


def test_legacy_three_by_four_conv2_source_remains_byte_identical():
    import hashlib
    from dataclasses import replace
    from tools.autotile.ir import validate_graph

    model = load_model(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(12, 12, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    graph = validate_graph(replace(graph, input_shape=(12, 12, 3), layers=[compact, *graph.layers[1:]]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h", prepack_rgb=True,
        rowwise_conv2=True, unroll_conv2=True, convolution="auto",
        wide_conv2_tile="four-cols", fuse_conv2_requant_relu=True)
    assert hashlib.sha256(code.encode("utf-8")).hexdigest() == \
        "87beca44f0f4d2be1121965cc4d674c28f96a3562e2ffc927f56170e17150563"


def test_twelve_pixel_four_rows_default_is_byte_identical():
    import hashlib
    from dataclasses import replace
    from tools.autotile.ir import validate_graph

    model = load_model(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(12, 12, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    graph = validate_graph(replace(graph, input_shape=(12, 12, 3), layers=[compact, *graph.layers[1:]]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h", prepack_rgb=True, rowwise_conv2=True,
        unroll_conv2=True, convolution="auto", wide_conv2_tile="four-rows",
        fuse_conv2_requant_relu=True)
    assert hashlib.sha256(code.encode("utf-8")).hexdigest() == \
        "73bdab59f7dc49ca6b95a143fe8f1b7b6db634ca745d0eebd050be1a837abf0e"


def test_native_generated_cifar_vmac16_and_corruption_negative(tmp_path):
    model = load_model(ROOT / "03_实验与结果/results/bench/cifar10_int8.json", ROOT)
    bad, text = native_generated_check(tmp_path, model)
    assert bad == 0
    conv1 = text[text.index("static void at_cifar10_int8_op_conv1"):text.index("static void at_cifar10_int8_op_relu1")]
    assert "epv_vmac4(4, 0, 1)" in conv1 and "int32_t dot" not in conv1
    bad, _ = native_generated_check(tmp_path, model, mutate=True)
    assert bad > 0, "corrupted weights must fail full-byte comparison"


def test_native_generated_kws_tails_and_corruption_negative(tmp_path):
    from tools.autotile.bench import generate_kws_bench
    model = load_model(ROOT / "02_验证与工具/tools/autotile/models/kws.json", ROOT)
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
    model = load_model(ROOT / "02_验证与工具/tools/autotile/models/kws.json", ROOT)
    selected = search(model.graph)["selected"]
    plan = {name: TileConfig(**cfg) for name, cfg in selected.items()}
    for layer in model.graph.layers:
        if layer.kind in ("conv1d", "fc"):
            plan[layer.name] = TileConfig(lane_pack="oc4_ic4", packing="channel_major")
    bad, _ = native_generated_check(tmp_path, model, plan=plan)
    assert bad == 0


@pytest.mark.parametrize("cin", [4, 5])
def test_generated_depthwise_uses_declared_input(tmp_path, cin):
    # A strided depthwise head reads the same feature tensor as an earlier ReLU head.
    input_shape = [5, cin]
    layer = dict(name="depthwise", kind="depthwise", input_name="features", output_name="filtered",
                 input_shape=input_shape, output_shape=[3, cin], kernel=[3], stride=[2], padding="SAME",
                 weights=[0, 1, 0] * cin, bias=[0] * cin, multiplier=[1 << 30] * cin)
    graph = dict(name="filter", input_name="features", input_shape=input_shape, layers=[
        dict(name="relu", kind="relu", input_name="features", output_name="active",
             input_shape=input_shape, output_shape=input_shape), layer])
    samples = [[-8] * cin + [12] * cin + [-16] * cin + [20] * cin + [-24] * cin]
    expected = [[-4] * cin + [-8] * cin + [-12] * cin]
    model = model_from_dict(dict(format="epv-autotile-v1", graph=graph, test_inputs=samples))
    bad, _ = native_generated_check(tmp_path, model)
    assert bad == 0
    assert forward(model.graph, samples[0]) == expected[0]


@pytest.mark.parametrize("rank", [1, 2])
def test_strided_convolution_matches_exporter_and_generated_c(tmp_path, rank):
    input_shape = [5, 1] if rank == 1 else [5, 5, 1]
    output_shape = [3, 1] if rank == 1 else [3, 3, 1]
    layer = dict(name="sample", kind=f"conv{rank}d", input_name="features", output_name="sampled",
                 input_shape=input_shape, output_shape=output_shape, kernel=[1] * rank,
                 stride=[2] * rank, padding="VALID", weights=[2], bias=[0], multiplier=[1 << 30])
    graph = dict(name="subsample", input_name="features", input_shape=input_shape, layers=[layer])
    sample = list(range(math.prod(input_shape)))
    expected = [0, 2, 4] if rank == 1 else [0, 2, 4, 10, 12, 14, 20, 22, 24]
    model = model_from_dict(dict(format="epv-autotile-v1", graph=graph, test_inputs=[sample],
                                 expected_logits=[expected]))
    bad, _ = native_generated_check(tmp_path, model)
    assert bad == 0


def test_packed_pooling_uses_stride_and_only_pads_outside_input(tmp_path):
    graph = dict(name="pooling", input_name="features", input_shape=[5, 1], layers=[
        dict(name="pool", kind="maxpool", input_name="features", output_name="pooled",
             input_shape=[5, 1], output_shape=[3, 1], kernel=[3], stride=[2],
             padding="SAME", pad_value=0)])
    model = model_from_dict(dict(format="epv-autotile-v1", graph=graph,
                                 test_inputs=[[-2, -4, -6, -8, -10]], expected_logits=[[0, -4, 0]]))
    bad, _ = native_generated_check(tmp_path, model, plan={
        "pool": TileConfig(lane_pack="pixels4_channels4", spatial_tile=4)})
    assert bad == 0


def test_custom_2d_model_scalar_bench_matches_generated_code(tmp_path):
    image, features = [4, 5, 3], [2, 3, 3]
    quant = dict(bias=[0] * 3, multiplier=[1 << 30] * 3)
    layers = [
        dict(name="conv", kind="conv2d", input_name="image", output_name="mixed",
             input_shape=image, output_shape=image, kernel=[1, 1], stride=[1, 1],
             weights=[0, 2, 0, 0, 0, 2, 2, 0, 0], **quant),
        dict(name="filter", kind="depthwise", input_name="mixed", output_name="filtered",
             input_shape=image, output_shape=features, kernel=[3, 3], stride=[2, 2],
             padding="SAME", weights=[0, 0, 0, 0, 2, 0, 0, 0, 0] * 3, **quant),
        dict(name="pool", kind="maxpool", input_name="filtered", output_name="pooled",
             input_shape=features, output_shape=[2, 2, 3], kernel=[2, 2], stride=[1, 2],
             padding="SAME", pad_value=12),
    ]
    doc = dict(format="epv-autotile-v1",
               graph=dict(name="image_filter", input_name="image", input_shape=image, layers=layers),
               test_inputs=[list(range(-100, 20, 2))],
               expected_logits=[[4, 6, 2, 16, 18, 14, 12, 12, 12, 16, 18, 14]])
    path = tmp_path / "image_filter.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    model = load_model(path, ROOT)
    graph = model.graph
    reference = validate_model_reference(model)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    model_c, _ = generate_model_c(graph, plan, arrays, "weights.h")
    (tmp_path / "epv32_hw.h").write_text(MOCK_EPV_H, encoding="utf-8")
    (tmp_path / "weights.h").write_text(generate_weights_header(graph, plan, arrays), encoding="utf-8")
    native_model = model_c.replace("(uint32_t)(uintptr_t)", "(uintptr_t)")
    (tmp_path / "autotile_image_filter.c").write_text(native_model, encoding="utf-8")
    (tmp_path / "autotile_image_filter_expected.h").write_text(
        generate_expected_header(graph, reference, model.test_inputs), encoding="utf-8")
    platform = '''#include <stdio.h>
#include <stdlib.h>
#define epv_exit exit
#define epv_puts(text) fputs((text), stdout)
#define epv_putu(n) printf("%u", (n))
#define epv_puti(n) printf("%d", (n))
#define epv_putu64(n) printf("%llu", (unsigned long long)(n))
#define epv_rd_cycle() 0
#define epv_rd_instret() 0
'''
    proc = run_native_check(tmp_path, platform + generate_kws_bench(model))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MISMATCH 0\nAUTOTILE_KWS_DONE" in proc.stdout


@pytest.mark.parametrize("tile,rows,cols", [((5, 2), [(10, 2)], [(10, 5)]),
                                             ((5, 3), [(9, 3), (10, 1)], [(10, 5)])])
def test_explicit_twelve_pixel_conv1_tiles_cover_ten_by_ten(tile, rows, cols):
    import hashlib
    from dataclasses import replace
    from tools.autotile.codegen import LayerEmitter
    from tools.autotile.ir import validate_graph

    model = load_model(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected/cifar_int8.h", ROOT)
    graph = model.graph
    first = graph.layers[0]
    compact = replace(first, input_shape=(12, 12, 3), weights=[
        value for start in range(0, len(first.weights), 16) for value in first.weights[start:start + 3]])
    graph = validate_graph(replace(graph, input_shape=(12, 12, 3), layers=[compact, *graph.layers[1:]]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    common = dict(prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
                  convolution="auto", wide_conv2_tile="4x4", fuse_conv2_requant_relu=True)
    default = generate_broadcast_relu_c(graph, plan, arrays, "weights.h", **common)
    selections = {}
    candidate = generate_broadcast_relu_c(graph, plan, arrays, "weights.h", selections=selections,
                                          conv1_wide_tile=tile, **common)
    assert selections["conv1"] == f"wide_rgb-{tile[0]}x{tile[1]}-opt-in"
    start, middle = ("static void at_cifar10_int8_op_conv1", "static void at_cifar10_int8_op_conv2")
    legacy_conv1 = default[default.index(start):default.index(middle)]
    assert "epv_lvb(6, 0 + q * 16," in legacy_conv1
    assert "epv_lvb(7, oc * 4," in legacy_conv1
    assert candidate[:candidate.index(start)] == default[:default.index(start)]
    assert candidate[candidate.index(middle):] == default[default.index(middle):]
    conv1 = candidate[candidate.index(start):candidate.index(middle)]
    for bound, step in rows:
        assert f"y < {bound}; y += {step}" in conv1
    for bound, step in cols:
        assert f"x < {bound}; x += {step}" in conv1
    assert "at_spill" not in conv1 and "epv_svb(" not in conv1
    body, report = LayerEmitter(graph, graph.layers[0], plan["conv1"], arrays).emit(
        fuse_relu=True, prepack_rgb=True, conv1_wide_tile=tile)
    assert report["spills"] == report["reloads"] == report["spill_slots"] == 0
    assert {report["fixed_assignments"][f"acc_{index}"] for index in range(3, 3 + tile[0] * tile[1])} == set(range(tile[0] * tile[1]))
    assert report["fixed_assignments"]["w_1"] == 18
    assert report["fixed_assignments"]["m_2"] == 19
    assert hashlib.sha256(default.encode("utf-8")).hexdigest() != hashlib.sha256(candidate.encode("utf-8")).hexdigest()


def test_unknown_json_format_fails_instead_of_onnx_fallback(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"nodes": [], "ir_version": 9}))
    with pytest.raises(CompileError, match="no ONNX/fallback"):
        load_model(path, tmp_path)
