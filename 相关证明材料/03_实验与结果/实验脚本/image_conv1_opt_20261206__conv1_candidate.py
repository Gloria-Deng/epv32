#!/usr/bin/env python3
"""Generate/compile the opt-in 4x3 conv1 candidate without editing flow or RTL.

The baseline is built by the unchanged project build flow.  This script copies that
build directory, replaces only AutoTile's generated C with the same graph/plan plus
conv1_wide_tile=(4,3), and repeats the exact recorded compiler/linker invocation.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.autotile.codegen import generate_broadcast_relu_c, weight_arrays
from tools.autotile.ir import validate_graph
from tools.autotile.parser import load_model
from tools.autotile.search import TileConfig, search


def compact_graph(model):
    """Mirror flow.pynq_z2.build.prepare_input for compact RGB (no padded layout)."""
    graph = model.graph
    channels = graph.input_shape[-1]
    first, *rest = graph.layers
    if any(value for i, value in enumerate(first.weights) if i % channels >= 3):
        raise ValueError("CIFAR conv1 has weights outside RGB")
    rgb = [v for start in range(0, len(first.weights), channels) for v in first.weights[start:start + 3]]
    shape = graph.input_shape[:2] + (3,)
    return validate_graph(replace(graph, input_shape=shape, layers=[
        replace(first, input_shape=shape, weights=rgb), *rest]))


def generate(model, conv1_tile=(4, 3)):
    graph = compact_graph(model)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    selections = {}
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h",
        prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
        convolution="auto", selections=selections, wide_conv2_tile="four-rows",
        fuse_conv2_requant_relu=True, conv1_wide_tile=conv1_tile)
    return graph, plan, arrays, code, selections


def compile_copy(baseline: Path, out: Path, code: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for item in baseline.iterdir():
        target = out / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    src = out / "src"
    (src / "autotile_cifar10_int8.c").write_text(code, encoding="utf-8")
    defines = (src / "firmware.defines").read_text(encoding="ascii").splitlines()
    sources = ["crt0.S", "platform.c", "epv_selftest.c", "board_demo.c"]
    gcc = Path(r"E:\msys64\ucrt64\bin\riscv64-unknown-elf-gcc.exe")
    objcopy = gcc.with_name("riscv64-unknown-elf-objcopy.exe")
    import os
    env = dict(os.environ)
    env["PATH"] = str(gcc.parent) + os.pathsep + env.get("PATH", "")
    subprocess.run([str(gcc), "-march=rv32im_zicsr_zifencei", "-mabi=ilp32", "-msmall-data-limit=0",
                    "-O2", "-static", "-nostdlib", "-nostartfiles", *defines, "-I.",
                    "-Wl,--defsym=__host_feature_bytes=512", "-Tepv32_board.ld", "-Wl,-Map=firmware.map",
                    *sources, "-lgcc", "-o", "firmware.elf"], cwd=src, env=env, check=True)
    subprocess.run([str(objcopy), "-O", "binary", "--gap-fill=0", "firmware.elf", "firmware.bin"],
                   cwd=src, env=env, check=True)
    image = (src / "firmware.bin").read_bytes()
    if len(image) > 48 * 1024:
        raise ValueError(f"firmware exceeds BRAM: {len(image)}")
    padded = image.ljust(48 * 1024, b"\0")
    for name, begin, end in (("lo", 0, 32 * 1024), ("hi", 32 * 1024, 48 * 1024)):
        (src / f"firmware_{name}.mem").write_text(
            "".join(f"{int.from_bytes(padded[i:i+4], 'little'):08x}\n" for i in range(begin, end, 4)),
            encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "03_实验与结果/results/bench/cifar10x10_20261204/cifar_int8.h")
    args = parser.parse_args()
    model = load_model(str(args.weights), ROOT)
    graph, plan, arrays, code, selections = generate(model)
    baseline = args.baseline_src
    if baseline.name == "src":
        baseline = baseline.parent
    compile_copy(baseline, args.out, code)
    summary = {"conv1_tile": [4, 3], "selections": selections,
               "firmware_bytes": (args.out / "src/firmware.bin").stat().st_size,
               "baseline_src": str(args.baseline_src.resolve())}
    (args.out / "candidate.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
