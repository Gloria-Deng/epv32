#!/usr/bin/env python3
"""Reproduce the formal C, then compile the opt-in 4x4 conv2 bias-reuse candidate.

Formal parameters: 20 VRF, 12x12 RGB, conv1 5x3, conv2 4x4, no conv2 bias reuse.
The candidate changes only the isolated codegen copy and only conv2: v0..v15
accumulators, v16 weight, v17 multiplier, v18 bias, nineteen registers, no spills.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tools import autotile
autotile.__path__.insert(0, str(STUDY / "research_source/tools/autotile"))
from tools.autotile.codegen import LayerEmitter, generate_broadcast_relu_c, weight_arrays
from tools.autotile.parser import load_model
from tools.autotile.search import TileConfig, search

EXPECTED_BASELINE_SHA256 = "da70ee878d8be7a8e7c798d7e8e804930fd2b5bc0bf27abfb4a37370e7e819ff"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact_graph(model):
    graph = model.graph
    channels = graph.input_shape[-1]
    first, *rest = graph.layers
    if any(value for index, value in enumerate(first.weights) if index % channels >= 3):
        raise ValueError("conv1 has weights outside RGB")
    rgb = [value for start in range(0, len(first.weights), channels)
           for value in first.weights[start:start + 3]]
    shape = graph.input_shape[:2] + (3,)
    return replace(graph, input_shape=shape, layers=[
        replace(first, input_shape=shape, weights=rgb), *rest])


def generate(model, reuse_bias=False):
    graph = compact_graph(model)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    selections = {}
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h",
        prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
        convolution="auto", wide_conv2_tile="4x4", fuse_conv2_requant_relu=True,
        conv1_wide_tile=(5, 3), reuse_wide_conv2_bias=reuse_bias,
        selections=selections)
    return graph, plan, arrays, code, selections


def compile_copy(baseline: Path, out: Path, code: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for item in baseline.iterdir():
        target = out / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    (out / "autotile_cifar10_int8.c").write_text(code, encoding="utf-8", newline="\n")
    defines = (out / "firmware.defines").read_text(encoding="ascii").splitlines()
    sources = ["crt0.S", "platform.c", "epv_selftest.c", "board_demo.c"]
    gcc = Path(r"E:\msys64\ucrt64\bin\riscv64-unknown-elf-gcc.exe")
    objcopy = gcc.with_name("riscv64-unknown-elf-objcopy.exe")
    env = dict(os.environ)
    env["PATH"] = str(gcc.parent) + os.pathsep + env.get("PATH", "")
    subprocess.run([str(gcc), "-march=rv32im_zicsr_zifencei", "-mabi=ilp32", "-msmall-data-limit=0",
                    "-O2", "-static", "-nostdlib", "-nostartfiles", *defines, "-I.",
                    "-Wl,--defsym=__host_feature_bytes=512", "-Tepv32_board.ld", "-Wl,-Map=firmware.map",
                    *sources, "-lgcc", "-o", "firmware.elf"], cwd=out, env=env, check=True)
    subprocess.run([str(objcopy), "-O", "binary", "--gap-fill=0", "firmware.elf", "firmware.bin"],
                   cwd=out, env=env, check=True)
    image = (out / "firmware.bin").read_bytes()
    if len(image) > 48 * 1024:
        raise ValueError(f"firmware exceeds BRAM: {len(image)}")
    padded = image.ljust(48 * 1024, b"\0")
    for name, begin, end in (("lo", 0, 32 * 1024), ("hi", 32 * 1024, 48 * 1024)):
        (out / f"firmware_{name}.mem").write_text(
            "".join(f"{int.from_bytes(padded[i:i+4], 'little'):08x}\n"
                    for i in range(begin, end, 4)), encoding="ascii", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="candidate firmware source directory, normally under E:/codexproject")
    args = parser.parse_args()
    baseline = args.baseline_src.resolve()
    if baseline.name == "src":
        baseline = baseline.parent
    baseline = baseline / "src" if (baseline / "src").is_dir() else baseline
    model = load_model(str(baseline / "cifar_int8.h"), ROOT)
    graph, plan, arrays, baseline_code, baseline_selections = generate(model, False)
    if graph.input_shape != (12, 12, 3) or graph.layers[2].output_shape[:2] != (8, 8):
        raise ValueError("this candidate requires the project's 12x12 -> 8x8 CIFAR model")
    baseline_hash = hashlib.sha256(baseline_code.encode("utf-8")).hexdigest()
    assert baseline_hash == EXPECTED_BASELINE_SHA256
    archived_c = (baseline / "autotile_cifar10_int8.c").read_text(encoding="utf-8")
    assert baseline_code == archived_c
    (STUDY / "baseline_reproduced.c").write_text(baseline_code, encoding="utf-8", newline="\n")
    _, _, _, candidate_code, selections = generate(model, True)
    marker = "static void at_cifar10_int8_op_conv2"
    assert candidate_code[:candidate_code.index(marker)] == baseline_code[:baseline_code.index(marker)]
    assert candidate_code[candidate_code.index(marker):] != baseline_code[baseline_code.index(marker):]
    assert selections["conv2"] == "wide-4x4-bias-reuse"
    _, allocation = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(4, 4), requant_relu=True, reuse_wide_bias=True)
    assert allocation["spills"] == allocation["reloads"] == allocation["spill_slots"] == 0
    # Bias dies after the first accumulator copy, before the first weight load.
    # Nineteen registers are configured and v18 is pinned, but true peak
    # simultaneous liveness is eighteen; do not misreport it as nineteen.
    assert allocation["max_live"] == 18
    assignments = allocation["fixed_assignments"]
    assert {value for key, value in assignments.items() if key.startswith("acc_")} == set(range(16))
    assert assignments["w_2"] == 16 and assignments["m_3"] == 17 and assignments["bias_1"] == 18
    out = args.out.resolve()
    compile_copy(baseline, out, candidate_code)
    conv2 = candidate_code[candidate_code.index(marker):]
    assert "at_spill" not in conv2 and "epv_svb(" not in conv2
    assert conv2.count("epv_lvb(18, oc * 4, (uint32_t)(uintptr_t)at_cifar10_int8_b_conv2)") == 1
    assert "epv_lvb(0, oc * 4, (uint32_t)(uintptr_t)at_cifar10_int8_b_conv2)" not in conv2
    assert conv2.count("epv_lvb(16,") == 9 and conv2.count("epv_lvb(17,") == 1
    for acc in range(16):
        assert f"epv_vmac4s({acc}," in conv2
        assert f"epv_vreq4_relu({acc}, {acc}, 17)" in conv2
    assert conv2.count("epv_vmax8(") == 16
    summary = {
        "conv2_tile": [4, 4], "candidate_selection": selections["conv2"],
        "baseline_selection": baseline_selections["conv2"],
        "formal_parameters": {"vrf_words": 20, "input_shape": [12, 12, 3],
                              "conv1_tile": [5, 3], "conv2_tile": [4, 4],
                              "reuse_wide_conv2_bias_baseline": False},
        "baseline_c_equals_formal_archived_c": True,
        "baseline_c_sha256": baseline_hash,
        "baseline_c_raw_sha256": sha256(baseline / "autotile_cifar10_int8.c"),
        "candidate_c_sha256": hashlib.sha256(candidate_code.encode("utf-8")).hexdigest(),
        "only_conv2_changed": True,
        "weights_header_unchanged": sha256(baseline / "autotile_cifar10_int8_weights.h") == sha256(out / "autotile_cifar10_int8_weights.h"),
        "baseline_firmware_bytes": (baseline / "firmware.bin").stat().st_size,
        "baseline_firmware_sha256": sha256(baseline / "firmware.bin"),
        "candidate_firmware_bytes": (out / "firmware.bin").stat().st_size,
        "candidate_firmware_sha256": sha256(out / "firmware.bin"),
        "allocation": allocation,
        "configured_vrf_words": 19,
        "max_live_note": "v18 is pinned and allocated, but bias dies before the first weight load; allocator peak is 18",
        "conv2_bias_lvb_static": 1,
        "conv2_bias_lvb_expected_dynamic": 4,
        "baseline_conv2_bias_lvb_expected_dynamic": 16,
        "baseline_src": str(baseline), "candidate_src": str(out),
    }
    (STUDY / "candidate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
