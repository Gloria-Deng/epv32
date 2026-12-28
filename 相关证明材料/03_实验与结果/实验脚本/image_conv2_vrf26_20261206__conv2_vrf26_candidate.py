#!/usr/bin/env python3
"""Compile the opt-in 12x12-image conv2 8x3 / twenty-six-register candidate.

The archived 4x4 baseline supplies every non-AutoTile input verbatim.  The
current generator must reproduce the adopted 4x4 C, while the opt-in candidate
changes only conv2 and uses v0..v23/v24/v25 with no spill slots.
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
sys.path.insert(0, str(ROOT))
from tools import autotile

autotile.__path__.insert(0, str(Path(__file__).resolve().parent / "research_source/tools/autotile"))
from tools.autotile.codegen import LayerEmitter, generate_broadcast_relu_c, weight_arrays
from tools.autotile.ir import validate_graph
from tools.autotile.parser import load_model
from tools.autotile.search import TileConfig, search

EXPECTED_FOUR_ROWS_SHA256 = "73bdab59f7dc49ca6b95a143fe8f1b7b6db634ca745d0eebd050be1a837abf0e"
EXPECTED_FOUR_BY_FOUR_SHA256 = "916fcd33a555b9b7cffbb3a475aab7f2d74da6f059db864487b7195040ca4fc0"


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
    return validate_graph(replace(graph, input_shape=shape, layers=[
        replace(first, input_shape=shape, weights=rgb), *rest]))


def generate(model, tile="four-rows"):
    graph = compact_graph(model)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    selections = {}
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h",
        prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
        convolution="auto", wide_conv2_tile=tile, fuse_conv2_requant_relu=True,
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
    # Intrinsic encodings are unchanged; use the current 26-register declaration.
    shutil.copy2(ROOT / "01_设计源码/sw/inc/epv32_hw.h", out / "epv32_hw.h")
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
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline = args.baseline_src.resolve()
    if baseline.name == "src":
        baseline = baseline.parent
    baseline = baseline / "src" if (baseline / "src").is_dir() else baseline
    model = load_model(str(baseline / "cifar_int8.h"), ROOT)
    graph, plan, arrays, default_code, default_selections = generate(model)
    if graph.input_shape != (12, 12, 3) or graph.layers[2].output_shape[:2] != (8, 8):
        raise ValueError("this candidate requires the project's 12x12 -> 8x8 CIFAR model")
    default_hash = hashlib.sha256(default_code.encode("utf-8")).hexdigest()
    assert default_hash == EXPECTED_FOUR_ROWS_SHA256
    _, _, _, baseline_code, baseline_selections = generate(model, "4x4")
    baseline_hash = hashlib.sha256(baseline_code.encode("utf-8")).hexdigest()
    assert baseline_hash == EXPECTED_FOUR_BY_FOUR_SHA256
    assert baseline_code == (baseline / "autotile_cifar10_int8.c").read_text(encoding="utf-8")
    _, _, _, candidate_code, selections = generate(model, "8x3")
    marker = "static void at_cifar10_int8_op_conv2"
    assert candidate_code[:candidate_code.index(marker)] == baseline_code[:baseline_code.index(marker)]
    assert candidate_code[candidate_code.index(marker):] != baseline_code[baseline_code.index(marker):]
    _, allocation = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(8, 3), requant_relu=True)
    assert allocation["spills"] == allocation["reloads"] == 0
    assert allocation["max_live"] == 26 and allocation["spill_slots"] == 0
    assert {allocation["fixed_assignments"][f"acc_{index}"] for index in range(3, 27)} == set(range(24))
    assert allocation["fixed_assignments"]["w_1"] == 24
    assert allocation["fixed_assignments"]["m_2"] == 25
    out = args.out.resolve()
    compile_copy(baseline, out, candidate_code)
    conv2 = candidate_code[candidate_code.index(marker):]
    assert "at_spill" not in conv2 and "epv_svb(" not in conv2
    summary = {
        "conv2_tile": [8, 3], "selection": selections["conv2"],
        "default_selection": default_selections["conv2"],
        "baseline_selection": baseline_selections["conv2"],
        "baseline_4x4_c_equals_archived": True,
        "default_c_sha256": default_hash,
        "baseline_c_sha256": baseline_hash,
        "baseline_c_raw_sha256": sha256(baseline / "autotile_cifar10_int8.c"),
        "candidate_c_sha256": hashlib.sha256(candidate_code.encode("utf-8")).hexdigest(),
        "weights_header_unchanged": sha256(baseline / "autotile_cifar10_int8_weights.h") == sha256(out / "autotile_cifar10_int8_weights.h"),
        "baseline_firmware_bytes": (baseline / "firmware.bin").stat().st_size,
        "baseline_firmware_sha256": sha256(baseline / "firmware.bin"),
        "candidate_firmware_bytes": (out / "firmware.bin").stat().st_size,
        "candidate_firmware_sha256": sha256(out / "firmware.bin"),
        "allocation": allocation,
        "static_conv2_weight_lvb_instructions": conv2.count("epv_lvb(24,"),
        "static_conv2_multiplier_lvb_instructions": conv2.count("epv_lvb(25,"),
        "static_conv2_bias_lvb_instructions": conv2.count("epv_lvb(0, oc * 4,"),
        "baseline_src": str(baseline),
    }
    (out.parent / "candidate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
