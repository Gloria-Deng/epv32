#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tflite2epv: End-to-end TFLite-Micro subgraph lowering & AutoTile micro-compiler."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "02_验证与工具/流程脚本"),
    str(ROOT / "02_验证与工具/工具脚本"),
    str(ROOT / "02_验证与工具/参考模型"),
]

from atomic_json import write_json_atomic
import check_encoding_consistency as ENC
import epv_iss as ISS_MOD
import iss_compare_epv as ISCO
import toolchain_env as tc_env
from tools.autotile.codegen import (
    generate_api_header,
    generate_model_c,
    generate_weights_header,
    ident,
    weight_arrays,
)
from tools.autotile.ir import Graph, Layer, Model, graph_from_dict, validate_graph
from tools.autotile.parser import load_model
from tools.autotile.reference import requant, validate_model_reference
from tools.autotile.search import TileConfig, search
from tools.autotile.verify_tflm_compat import TfLiteAffineQuantization, map_tflm_to_epv_schedule


@dataclass(frozen=True)
class BitNetTernaryHead:

    name: str
    in_features: int
    out_classes: int
    packed_words: list[int]
    bias: list[int]
    multiplier: list[int]
    shift: int
    zero_point: int = 0
    quadrant_source_hw: tuple[int, int, int] = (4, 4, 16)


def parse_ternary_header_words(header_path: Path) -> BitNetTernaryHead:
    txt = header_path.read_text(encoding="utf-8")
    shift_m = re.search(r"#define\s+REAL_TERN_SHIFT\s+(-?\d+)", txt)
    zp_m = re.search(r"#define\s+REAL_TERN_ZP\s+(-?\d+)", txt)
    if not shift_m or not zp_m:
        raise ValueError(f"Missing shift/zp defines in {header_path}")

    def grab_i32(sym: str) -> list[int]:
        m = re.search(rf"static\s+const\s+int32_t\s+{sym}\[\d+\][^=]*=\s*\{{([^}}]+)\}}", txt, re.S)
        if not m:
            raise ValueError(f"Missing {sym} in {header_path}")
        return [int(tok.strip()) for tok in m.group(1).split(",") if tok.strip()]

    m_w = re.search(r"static\s+const\s+uint32_t\s+real_w_tern\[3\]\[4\]\[4\][^=]*=\s*\{(.*?)\n\};", txt, re.S)
    if not m_w:
        raise ValueError(f"Missing real_w_tern in {header_path}")
    words = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", m_w.group(1))]
    if len(words) != 48:
        raise ValueError(f"Expected 48 packed ternary words, got {len(words)}")
    return BitNetTernaryHead(
        name="bitnet_fc_vdot2t",
        in_features=64,
        out_classes=10,
        packed_words=words,
        bias=grab_i32("real_bias"),
        multiplier=grab_i32("real_mult"),
        shift=int(shift_m.group(1)),
        zero_point=int(zp_m.group(1)),
    )


def model_to_tflite_subgraph(model: Model, *, drop_tail_for_ternary: bool = False,
                             ternary_head: BitNetTernaryHead | None = None,
                             max_samples: int = 2,
                             subgraph_name: str | None = None) -> dict[str, Any]:
    layers = model.graph.layers[:-2] if drop_tail_for_ternary else model.graph.layers
    ops: list[dict[str, Any]] = []
    op_map = {
        "conv2d": "CONV_2D",
        "conv1d": "CONV_1D",
        "depthwise": "DEPTHWISE_CONV_2D",
        "maxpool": "MAX_POOL_2D",
        "relu": "RELU",
        "fc": "FULLY_CONNECTED",
    }
    for layer in layers:
        entry: dict[str, Any] = {
            "name": layer.name,
            "op_code": op_map[layer.kind],
            "input": layer.input_name,
            "output": layer.output_name,
            "input_shape": list(layer.input_shape),
            "output_shape": list(layer.output_shape),
        }
        if layer.kernel:
            entry["kernel"] = list(layer.kernel)
        if layer.stride:
            entry["stride"] = list(layer.stride)
        if layer.pads or layer.padding:
            entry["padding"] = layer.padding if layer.padding else [list(p) for p in layer.pads]
        if layer.global_pool:
            entry["global_pool"] = True
        if layer.kind in ("conv2d", "conv1d", "depthwise", "fc"):
            entry["weights"] = list(layer.weights)
            entry["bias"] = list(layer.bias)
            entry["quantization"] = {
                "type": "TfLiteAffineQuantization",
                "per_channel_multiplier": list(layer.multiplier),
                "per_channel_shift": [-int(layer.shift) for _ in layer.multiplier],
                "output_offset": int(layer.zero_point),
                "activation_min": -128,
                "activation_max": 127,
            }
        ops.append(entry)

    doc: dict[str, Any] = {
        "schema": "tflite-subgraph-v1",
        "name": subgraph_name or (model.graph.name + ("_bitnet_hybrid" if ternary_head else "")),
        "input_name": model.graph.input_name,
        "input_shape": list(model.graph.input_shape),
        "operators": ops,
        "test_inputs": [list(s) for s in model.test_inputs[:max_samples]],
        "labels": list(model.labels[:max_samples]),
    }
    if ternary_head is not None:
        doc["bitnet_ternary_head"] = {
            "op_code": "BITNET_TERNARY_FC",
            "name": ternary_head.name,
            "input": ops[-1]["output"],
            "quadrant_source_hw": list(ternary_head.quadrant_source_hw),
            "in_features": ternary_head.in_features,
            "out_classes_padded": 12,
            "out_classes_active": ternary_head.out_classes,
            "packed_words_u32": list(ternary_head.packed_words),
            "bias": list(ternary_head.bias),
            "quantization": {
                "type": "TfLiteAffineQuantization",
                "per_channel_multiplier": list(ternary_head.multiplier),
                "per_channel_shift": [-int(ternary_head.shift) for _ in ternary_head.multiplier],
                "output_offset": int(ternary_head.zero_point),
                "activation_min": -128,
                "activation_max": 127,
            },
        }
    return doc


def lower_tflite_subgraph(doc: dict[str, Any]) -> tuple[Model, dict[str, Any], BitNetTernaryHead | None]:
    if doc.get("schema") != "tflite-subgraph-v1":
        raise ValueError(f"Unsupported TFLite subgraph schema: {doc.get('schema')!r}")

    rev_map = {
        "CONV_2D": "conv2d",
        "CONV_1D": "conv1d",
        "DEPTHWISE_CONV_2D": "depthwise",
        "MAX_POOL_2D": "maxpool",
        "RELU": "relu",
        "FULLY_CONNECTED": "fc",
    }
    raw_layers: list[dict[str, Any]] = []
    tflm_schedules: list[dict[str, Any]] = []

    for op in doc["operators"]:
        code = op["op_code"]
        if code not in rev_map:
            raise ValueError(f"Unsupported TFLite operator: {code}")
        kind = rev_map[code]
        spec: dict[str, Any] = {
            "name": op["name"],
            "kind": kind,
            "input_name": op["input"],
            "output_name": op["output"],
            "input_shape": op["input_shape"],
            "output_shape": op["output_shape"],
        }
        if "kernel" in op:
            spec["kernel"] = op["kernel"]
        if "stride" in op:
            spec["stride"] = op["stride"]
        if "padding" in op:
            spec["padding"] = op["padding"]
        if op.get("global_pool"):
            spec["global_pool"] = True
        if kind in ("conv2d", "conv1d", "depthwise", "fc"):
            qraw = op["quantization"]
            tq = TfLiteAffineQuantization(
                name=op["name"],
                per_channel_multiplier=tuple(int(v) for v in qraw["per_channel_multiplier"]),
                per_channel_shift=tuple(int(v) for v in qraw["per_channel_shift"]),
                output_offset=int(qraw["output_offset"]),
                activation_min=int(qraw["activation_min"]),
                activation_max=int(qraw["activation_max"]),
            )
            sched = map_tflm_to_epv_schedule(tq)
            tflm_schedules.append({
                "layer": op["name"],
                "op_code": code,
                "epv_insn": sched["epv_insn"],
                "vcfg_hex": sched["vcfg_hex"],
                "right_shift": sched["right_shift"],
                "output_offset": sched["output_offset"],
            })
            spec["weights"] = op["weights"]
            spec["bias"] = op["bias"]
            spec["multiplier"] = list(tq.per_channel_multiplier)
            spec["shift"] = sched["right_shift"]
            spec["zero_point"] = sched["output_offset"]
        raw_layers.append(spec)

    graph = validate_graph(
        graph_from_dict({
            "name": doc["name"],
            "input_name": doc["input_name"],
            "input_shape": doc["input_shape"],
            "layers": raw_layers,
        })
    )
    model = Model(
        graph=graph,
        test_inputs=doc.get("test_inputs", []),
        labels=doc.get("labels", []),
        expected_logits=doc.get("expected_logits", []),
        source={"format": "tflite-subgraph-v1"},
    )

    ternary_head = None
    if "bitnet_ternary_head" in doc and doc["bitnet_ternary_head"] is not None:
        th = doc["bitnet_ternary_head"]
        qraw = th["quantization"]
        tq = TfLiteAffineQuantization(
            name=th["name"],
            per_channel_multiplier=tuple(int(v) for v in qraw["per_channel_multiplier"]),
            per_channel_shift=tuple(int(v) for v in qraw["per_channel_shift"]),
            output_offset=int(qraw["output_offset"]),
            activation_min=int(qraw["activation_min"]),
            activation_max=int(qraw["activation_max"]),
        )
        sched = map_tflm_to_epv_schedule(tq)
        tflm_schedules.append({
            "layer": th["name"],
            "op_code": th["op_code"],
            "epv_insn": f"EPV.VDOT2T + {sched['epv_insn']}",
            "vcfg_hex": sched["vcfg_hex"],
            "right_shift": sched["right_shift"],
            "output_offset": sched["output_offset"],
        })
        ternary_head = BitNetTernaryHead(
            name=th["name"],
            in_features=int(th["in_features"]),
            out_classes=int(th["out_classes_active"]),
            packed_words=[int(v) for v in th["packed_words_u32"]],
            bias=[int(v) for v in th["bias"]],
            multiplier=list(tq.per_channel_multiplier),
            shift=sched["right_shift"],
            zero_point=sched["output_offset"],
            quadrant_source_hw=tuple(int(x) for x in th["quadrant_source_hw"]),
        )
    return model, {"tflm_schedules": tflm_schedules}, ternary_head


def _quadrant_pool_ref(l2_hwc: list[int], h: int, w: int, c: int) -> list[int]:
    feats: list[int] = []
    hy, hx = h // 2, w // 2
    for qy0, qy1 in ((0, hy), (hy, h)):
        for qx0, qx1 in ((0, hx), (hx, w)):
            for ch in range(c):
                best = -128
                for y in range(qy0, qy1):
                    for x in range(qx0, qx1):
                        v = l2_hwc[(y * w + x) * c + ch]
                        if v > best:
                            best = v
                feats.append(best)
    return feats


def _bitnet_fc_ref(feats: list[int], head: BitNetTernaryHead) -> list[int]:
    nblk = head.in_features // 16
    out: list[int] = []
    decode = {0: -1, 1: 0, 2: 1, 3: 0}
    for g in range(3):
        for k in range(4):
            cls_idx = g * 4 + k
            acc = head.bias[cls_idx]
            for b in range(nblk):
                word = head.packed_words[(g * nblk + b) * 4 + k]
                for i in range(16):
                    acc += feats[b * 16 + i] * decode[(word >> (2 * i)) & 3]
            out.append(requant(acc, head.multiplier[cls_idx], head.shift, head.zero_point))
    return out


def _render_driver_c(model: Model, ternary_head: BitNetTernaryHead | None,
                     ref_outputs: list[list[int]]) -> str:
    prefix = ident(model.graph.name)
    in_len = 1
    for d in model.graph.input_shape:
        in_len *= d
    backbone_out_len = 1
    for d in model.graph.output_shape:
        backbone_out_len *= d
    final_len = 12 if ternary_head is not None else backbone_out_len
    n_samples = len(model.test_inputs)

    lines = [
        '#include "epv32_hw.h"',
        f'#include "autotile_{prefix}.h"',
        "",
        "void *memcpy(void *dst, const void *src, __SIZE_TYPE__ n) {",
        "  unsigned char *d = (unsigned char *)dst;",
        "  const unsigned char *s = (const unsigned char *)src;",
        "  for (__SIZE_TYPE__ i = 0; i < n; ++i) d[i] = s[i];",
        "  return dst;",
        "}",
        "",
        f"#define BRIDGE_NSAMP {n_samples}",
        f"#define BRIDGE_IN_BYTES {in_len}",
        f"#define BRIDGE_BACKBONE_OUT {backbone_out_len}",
        f"#define BRIDGE_FINAL_OUT {final_len}",
        "",
        f"static const int8_t bridge_inputs[{n_samples * in_len}] __attribute__((aligned(16))) = {{",
        "  " + ", ".join(str(int(v)) for s in model.test_inputs for v in s),
        "};",
        f"static const int8_t bridge_expected[{n_samples * final_len}] = {{",
        "  " + ", ".join(str(int(v)) for row in ref_outputs for v in row),
        "};",
        "static int8_t bridge_mid[BRIDGE_BACKBONE_OUT + 16] __attribute__((aligned(16)));",
        "static int8_t bridge_out[BRIDGE_FINAL_OUT + 16] __attribute__((aligned(16)));",
        "",
    ]
    if ternary_head is not None:
        h, w, c = ternary_head.quadrant_source_hw
        lines.extend([
            f"static const int32_t th_bias[12] __attribute__((aligned(16))) = {{ {', '.join(map(str, ternary_head.bias))} }};",
            f"static const int32_t th_mult[12] __attribute__((aligned(16))) = {{ {', '.join(map(str, ternary_head.multiplier))} }};",
            "static const uint32_t th_w_tern[3][4][4] __attribute__((aligned(16))) = {",
        ])
        for g in range(3):
            lines.append("  {")
            for b in range(4):
                w4 = ", ".join(f"0x{ternary_head.packed_words[(g * 4 + b) * 4 + k]:08x}u" for k in range(4))
                lines.append(f"    {{ {w4} }},")
            lines.append("  },")
        lines.extend([
            "};",
            "static int8_t th_feat[64] __attribute__((aligned(16)));",
            "static void run_bitnet_quadrant_fc(const int8_t *l2, int8_t *out) {",
            f"  const int H = {h}, W = {w}, C = {c};",
            "  int fi = 0;",
            "  for (int qy = 0; qy < 2; ++qy) {",
            "    int y0 = qy * (H / 2), y1 = y0 + (H / 2);",
            "    for (int qx = 0; qx < 2; ++qx) {",
            "      int x0 = qx * (W / 2), x1 = x0 + (W / 2);",
            "      for (int ch = 0; ch < C; ++ch) {",
            "        int8_t best = -128;",
            "        for (int y = y0; y < y1; ++y)",
            "          for (int x = x0; x < x1; ++x) {",
            "            int8_t v = l2[(y * W + x) * C + ch];",
            "            if (v > best) best = v;",
            "          }",
            "        th_feat[fi++] = best;",
            "      }",
            "    }",
            "  }",
            f"  epv_cfg(VCFG_S({ternary_head.shift}) | VCFG_RND | VCFG_RB({ternary_head.zero_point}));",
            "  epv_lvb(10, 0, (uint32_t)(uintptr_t)&th_mult[0]);",
            "  epv_lvb(11, 0, (uint32_t)(uintptr_t)&th_mult[4]);",
            "  epv_lvb(12, 0, (uint32_t)(uintptr_t)&th_mult[8]);",
            "  epv_lvb(0, 0, (uint32_t)(uintptr_t)&th_bias[0]);",
            "  epv_lvb(1, 0, (uint32_t)(uintptr_t)&th_bias[4]);",
            "  epv_lvb(2, 0, (uint32_t)(uintptr_t)&th_bias[8]);",
            "  for (int b = 0; b < 4; ++b) {",
            "    epv_lvb(4, (uint32_t)(b * 16), (uint32_t)(uintptr_t)th_feat);",
            "    epv_lvb(5, 0, (uint32_t)(uintptr_t)&th_w_tern[0][b][0]);",
            "    epv_vdot2t(0, 4, 5);",
            "    epv_lvb(6, 0, (uint32_t)(uintptr_t)&th_w_tern[1][b][0]);",
            "    epv_vdot2t(1, 4, 6);",
            "    epv_lvb(7, 0, (uint32_t)(uintptr_t)&th_w_tern[2][b][0]);",
            "    epv_vdot2t(2, 4, 7);",
            "  }",
            "  epv_vreq4(3, 0, 10); epv_svb(3, 0, (uint32_t)(uintptr_t)&out[0]);",
            "  epv_vreq4(3, 1, 11); epv_svb(3, 0, (uint32_t)(uintptr_t)&out[4]);",
            "  epv_vreq4(3, 2, 12); epv_svb(3, 0, (uint32_t)(uintptr_t)&out[8]);",
            "}",
            "",
        ])

    lines.extend([
        "int main(void) {",
        "  int mismatches = 0;",
        "  uint64_t total_cyc = 0, total_inst = 0;",
        "  for (int s = 0; s < BRIDGE_NSAMP; ++s) {",
        "    const int8_t *inp = &bridge_inputs[s * BRIDGE_IN_BYTES];",
        "    uint64_t c0 = epv_rd_cycle();",
        "    uint64_t i0 = epv_rd_instret();",
    ])
    if ternary_head is not None:
        lines.extend([
            f"    at_{prefix}_forward(inp, bridge_mid);",
            "    run_bitnet_quadrant_fc(bridge_mid, bridge_out);",
        ])
    else:
        lines.append(f"    at_{prefix}_forward(inp, bridge_out);")
    lines.extend([
        "    uint64_t c1 = epv_rd_cycle();",
        "    uint64_t i1 = epv_rd_instret();",
        "    total_cyc += (c1 - c0);",
        "    total_inst += (i1 - i0);",
        "    for (int i = 0; i < BRIDGE_FINAL_OUT; ++i) {",
        "      if (bridge_out[i] != bridge_expected[s * BRIDGE_FINAL_OUT + i]) ++mismatches;",
        "    }",
        "    if (s == 0) {",
        "      epv_puts(\"SAMPLE0\");",
        "      for (int i = 0; i < BRIDGE_FINAL_OUT; ++i) { epv_putc(' '); epv_puti((int32_t)bridge_out[i]); }",
        "      epv_puts(\"\\n\");",
        "    }",
        "  }",
        "  epv_puts(\"NSAMP \"); epv_putu((uint32_t)BRIDGE_NSAMP);",
        "  epv_puts(\"\\nMISMATCH \"); epv_putu((uint32_t)mismatches);",
        "  epv_puts(\"\\nCYC \"); epv_putu64(total_cyc);",
        "  epv_puts(\"\\nINST \"); epv_putu64(total_inst);",
        "  epv_puts(\"\\n\");",
        "  epv_exit(mismatches ? 10 + mismatches : 0);",
        "  return 0;",
        "}",
    ])
    return "\n".join(lines) + "\n"


def _classify_insn(word: int, tab: dict[tuple[str, int], str]) -> str | None:
    opc = word & 0x7F
    if opc == 0x0B:
        return tab.get(("CUSTOM0", (word >> 12) & 0x7))
    if opc == 0x2B and ((word >> 12) & 0x7) == 0:
        return tab.get(("CUSTOM1", (word >> 25) & 0x7F))
    return None


def compile_and_execute_iss(doc: dict[str, Any], *, inject_bad_ref: bool = False) -> dict[str, Any]:
    model, bridge_info, ternary_head = lower_tflite_subgraph(doc)
    reference = validate_model_reference(model)
    final_name = model.graph.output_name
    stride = len(reference["per_layer"][final_name]) // max(1, len(model.test_inputs))
    ref_outputs: list[list[int]] = []
    for s_idx in range(len(model.test_inputs)):
        chunk = reference["per_layer"][final_name][s_idx * stride : (s_idx + 1) * stride]
        if ternary_head is not None:
            h, w, c = ternary_head.quadrant_source_hw
            feats = _quadrant_pool_ref(chunk, h, w, c)
            ref_outputs.append(_bitnet_fc_ref(feats, ternary_head))
        else:
            ref_outputs.append(chunk)

    if inject_bad_ref:
        ref_outputs[0][0] ^= 1

    search_doc = search(model.graph)
    plan = {name: TileConfig(**cfg) for name, cfg in search_doc["selected"].items()}
    arrays = weight_arrays(model.graph, plan)
    prefix = ident(model.graph.name)
    weights_name = f"autotile_{prefix}_weights.h"
    api_name = f"autotile_{prefix}.h"
    model_name = f"autotile_{prefix}.c"

    model_c, regalloc_reports = generate_model_c(model.graph, plan, arrays, weights_name)
    total_spills = sum(int(r.get("spills", 0)) for r in regalloc_reports.values())
    total_reloads = sum(int(r.get("reloads", 0)) for r in regalloc_reports.values())
    max_live = max((int(r.get("max_live", 0)) for r in regalloc_reports.values()), default=0)

    gcc = tc_env.find_tool("riscv64-unknown-elf-gcc")
    objcopy = tc_env.find_tool("riscv64-unknown-elf-objcopy")
    if not gcc or not objcopy:
        raise RuntimeError("RISC-V bare-metal toolchain not found for tflite2epv compilation")
    env = dict(os.environ)
    env["PATH"] = str(gcc.parent) + os.pathsep + env.get("PATH", "")

    enc_tab = ISCO.decode_table()

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / weights_name).write_text(generate_weights_header(model.graph, plan, arrays), encoding="utf-8")
        (td / api_name).write_text(generate_api_header(model.graph), encoding="utf-8")
        (td / model_name).write_text(model_c, encoding="utf-8")
        main_c = td / "tflite_epv_main.c"
        main_c.write_text(_render_driver_c(model, ternary_head, ref_outputs), encoding="utf-8")

        elf = td / f"{prefix}.elf"
        bin_path = td / f"{prefix}.bin"
        subprocess.run(
            [
                str(gcc), "-march=rv32im_zicsr_zifencei", "-mabi=ilp32", "-msmall-data-limit=0",
                "-O2", "-fno-lto", "-static", "-nostdlib", "-nostartfiles", "-Wl,--no-warn-rwx-segments",
                f"-I{ROOT / '01_设计源码/固件运行库'}", f"-I{td}",
                f"-T{ROOT / '01_设计源码/固件运行库/epv32.ld'}",
                str(ROOT / "01_设计源码/固件运行库/crt0.S"),
                str(ROOT / "01_设计源码/固件运行库/platform.c"),
                str(td / model_name),
                str(main_c),
                "-lgcc", "-o", str(elf),
            ],
            cwd=ROOT, env=env, check=True,
        )
        subprocess.run([str(objcopy), "-O", "binary", "--gap-fill=0", str(elf), str(bin_path)],
                       cwd=ROOT, env=env, check=True)
        img = bin_path.read_bytes()

    iss = ISS_MOD.ISS(ram_words=65536, enable_epv=True, tmac_enable=True, requant_relu_enable=True)
    iss.reset(ISS_MOD.ADDR_RAM_BASE)
    iss.load_image(ISS_MOD.ADDR_RAM_BASE, img)

    epv_counts: dict[str, int] = {}
    commit_value = None
    reason = "max_steps"
    for _ in range(3_000_000):
        pc0 = iss.pc & 0xFFFFFFFF
        off = (pc0 - ISS_MOD.ADDR_RAM_BASE) >> 2
        insn_word = iss.ram.get(off, 0) or 0
        try:
            sr = iss.step()
        except ISS_MOD.SimHalt as h:
            commit_value = h.value
            reason = "commit"
            break
        if sr.trap is not None:
            raise RuntimeError(f"ISS trap during {doc['name']}: cause={sr.trap.mcause} pc=0x{sr.trap.pc:08x}")
        if sr.retired:
            nm = ISCO.classify(insn_word, enc_tab)
            if nm is not None:
                epv_counts[nm] = epv_counts.get(nm, 0) + 1

    uart = bytes(iss.uart_tx).decode("utf-8", errors="replace").replace("\r", "")
    m_mm = re.search(r"(?m)^MISMATCH\s+(\d+)$", uart)
    m_cyc = re.search(r"(?m)^CYC\s+(\d+)$", uart)
    m_inst = re.search(r"(?m)^INST\s+(\d+)$", uart)
    m_ns = re.search(r"(?m)^NSAMP\s+(\d+)$", uart)
    m_s0 = re.search(r"(?m)^SAMPLE0\s+([-\d\s]+)$", uart)
    if not (m_mm and m_cyc and m_inst and m_ns and m_s0):
        raise RuntimeError(f"Incomplete UART output from {doc['name']} on ISS: {uart!r}")

    mismatches = int(m_mm.group(1))
    return {
        "subgraph": doc["name"],
        "input_shape": list(model.graph.input_shape),
        "output_shape": [12 if ternary_head is not None else d for d in model.graph.output_shape],
        "has_bitnet_ternary_head": ternary_head is not None,
        "operators": [op["op_code"] for op in doc["operators"]] + ([ternary_head.name] if ternary_head else []),
        "tflm_schedules": bridge_info["tflm_schedules"],
        "autotile_selected": {
            k: {
                "spatial_tile": v["spatial_tile"],
                "oc_tile": v["oc_tile"],
                "lane_pack": v["lane_pack"],
                "loop_order": v["loop_order"],
                "weight_reuse": v["weight_reuse"],
            }
            for k, v in search_doc["selected"].items()
        },
        "regalloc": {
            "vrf_regs": 20,
            "total_spills": total_spills,
            "total_reloads": total_reloads,
            "max_live": max_live,
        },
        "binary_bytes": len(img),
        "binary_sha256": hashlib.sha256(img).hexdigest(),
        "iss_halt_reason": reason,
        "iss_exit_code": int(commit_value) if commit_value is not None else -1,
        "samples_executed": int(m_ns.group(1)),
        "iss_cycles_total": int(m_cyc.group(1)),
        "iss_instret_total": int(m_inst.group(1)),
        "epv_insns_retired": epv_counts,
        "iss_vs_reference_mismatches": mismatches,
        "sample0_logits": [int(x) for x in m_s0.group(1).split()],
        "expected_sample0_logits": ref_outputs[0],
        "passed": reason == "commit" and commit_value == 0 and mismatches == 0 and total_spills == 0,
    }


def selftest() -> None:
    try:
        TfLiteAffineQuantization("bad_shift", (1 << 30, 1 << 30, 1 << 30, 1 << 30), (-4, -5, -4, -4), 0, 0, 127).validate()
        q = TfLiteAffineQuantization("bad_shift", (1 << 30, 1 << 30, 1 << 30, 1 << 30), (-4, -5, -4, -4), 0, 0, 127)
        map_tflm_to_epv_schedule(q)
        raise AssertionError("selftest failed to reject mixed per-channel shifts")
    except ValueError:
        pass

    cifar8 = load_model(str(ROOT / "03_实验与结果/源码快照/cifar_joint_20261203__cifar_int8.h"), str(ROOT))
    bad_doc = model_to_tflite_subgraph(cifar8, max_samples=1)
    res_bad = compile_and_execute_iss(bad_doc, inject_bad_ref=True)
    if res_bad["passed"] or res_bad["iss_vs_reference_mismatches"] == 0:
        raise AssertionError(f"selftest failed to catch corrupted logits: {res_bad}")
    print("TFLITE_BRIDGE_SELFTEST_OK", flush=True)


def run_suite(out_path: Path | None = None) -> dict[str, Any]:
    cifar8 = load_model(str(ROOT / "03_实验与结果/源码快照/cifar_joint_20261203__cifar_int8.h"), str(ROOT))
    veh12 = load_model(str(ROOT / "03_实验与结果/源码快照/image_pet_rows_20261205__selected__cifar_int8.h"), str(ROOT))
    kws = load_model(str(ROOT / "03_实验与结果/结构化记录/opt__autotile__models__kws_smoke.json"), str(ROOT))
    ternary_head = parse_ternary_header_words(ROOT / "01_设计源码/基准程序/nn_ternary_real_weights.h")

    subgraphs = [
        model_to_tflite_subgraph(cifar8, max_samples=4, subgraph_name="cifar8_int8"),
        model_to_tflite_subgraph(veh12, max_samples=2, subgraph_name="vehicle_selected_12x12_int8"),
        model_to_tflite_subgraph(
            cifar8, drop_tail_for_ternary=True, ternary_head=ternary_head,
            max_samples=2, subgraph_name="cifar8_hybrid_bitnet_vdot2t",
        ),
        model_to_tflite_subgraph(kws, max_samples=3, subgraph_name="kws_conv1d_int8"),
    ]
    reports = [compile_and_execute_iss(doc) for doc in subgraphs]
    summary = {
        "schema": "epv32.tflite_bridge.v1",
        "compiler_pipeline": "tflite-subgraph-v1 (TfLiteAffineQuantization) -> AutoTile IR -> Search + 20-VRF Zero-Spill RegAlloc -> GCC RV32IM_EPV -> Golden ISS",
        "supported_operators": [
            "CONV_2D", "CONV_1D", "DEPTHWISE_CONV_2D", "MAX_POOL_2D", "RELU", "FULLY_CONNECTED", "BITNET_TERNARY_FC"
        ],
        "subgraphs_compiled_and_verified": len(reports),
        "total_samples_executed_on_iss": sum(r["samples_executed"] for r in reports),
        "total_spills": sum(r["regalloc"]["total_spills"] for r in reports),
        "total_mismatches": sum(r["iss_vs_reference_mismatches"] for r in reports),
        "all_passed": all(r["passed"] for r in reports),
        "reports": reports,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(str(out_path), summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "03_实验与结果/结构化记录/finals__graphs.json")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    if args.write or not args.selftest:
        res = run_suite(args.out.resolve() if args.write else None)
        print(
            f"TFLITE_BRIDGE_OK subgraphs={res['subgraphs_compiled_and_verified']} "
            f"samples={res['total_samples_executed_on_iss']} spills={res['total_spills']} "
            f"mismatches={res['total_mismatches']} passed={res['all_passed']}",
            flush=True,
        )
        return 0 if res["all_passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
