#!/usr/bin/env python3
"""Compile the opt-in 12x12 conv2 6x2 candidate beside the adopted baseline.

Only AutoTile's generated C is replaced.  The archived model, weights, board
program, defines, linker script and tool invocation remain those of the supplied
baseline build directory.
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
from tools.autotile.codegen import generate_broadcast_relu_c, weight_arrays
from tools.autotile.ir import validate_graph
from tools.autotile.parser import load_model
from tools.autotile.search import TileConfig, search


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


def generate(model, tile="four-rows", reuse_bias=False):
    graph = compact_graph(model)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    selections = {}
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h",
        prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
        convolution="auto", wide_conv2_tile=tile, fuse_conv2_requant_relu=True,
        reuse_wide_conv2_bias=reuse_bias, selections=selections)
    return graph, plan, arrays, code, selections


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tile", choices=("6x2", "four-cols", "four-rows"), default="6x2")
    parser.add_argument("--reuse-bias", action="store_true")
    args = parser.parse_args()
    if args.reuse_bias and args.tile != "four-rows":
        parser.error("--reuse-bias is isolated to the four-rows candidate")
    baseline = args.baseline_src.resolve()
    if baseline.name == "src":
        baseline = baseline.parent
    baseline = baseline / "src" if (baseline / "src").is_dir() else baseline
    model = load_model(str(baseline / "cifar_int8.h"), ROOT)
    graph, _, _, default_code, default_selections = generate(model, "four-rows")
    if graph.input_shape != (12, 12, 3) or graph.layers[2].output_shape[:2] != (8, 8):
        raise ValueError("this candidate requires the project's 12x12 -> 8x8 CIFAR model")
    baseline_c = baseline / "autotile_cifar10_int8.c"
    if default_code != baseline_c.read_text(encoding="utf-8"):
        raise AssertionError("current default generator no longer reproduces the adopted baseline C")
    _, _, _, candidate_code, selections = generate(model, args.tile, args.reuse_bias)
    out = args.out.resolve()
    compile_copy(baseline, out, candidate_code)
    summary = {
        "conv2_tile": {"6x2": [6, 2], "four-cols": [4, 3], "four-rows": [3, 4]}[args.tile],
        "tile_name": args.tile, "reuse_bias": args.reuse_bias, "selection": selections["conv2"],
        "default_selection": default_selections["conv2"],
        "default_c_equals_baseline": True,
        "default_c_sha256": hashlib.sha256(default_code.encode("utf-8")).hexdigest(),
        "baseline_c_sha256": sha256(baseline_c),
        "candidate_c_sha256": hashlib.sha256(candidate_code.encode("utf-8")).hexdigest(),
        "weights_header_unchanged": sha256(baseline / "autotile_cifar10_int8_weights.h") == sha256(out / "autotile_cifar10_int8_weights.h"),
        "baseline_firmware_bytes": (baseline / "firmware.bin").stat().st_size,
        "baseline_firmware_sha256": sha256(baseline / "firmware.bin"),
        "candidate_firmware_bytes": (out / "firmware.bin").stat().st_size,
        "candidate_firmware_sha256": sha256(out / "firmware.bin"),
        "baseline_src": str(baseline),
    }
    summary_name = "candidate.json" if args.tile == "6x2" else (
        "candidate_bias_reuse.json" if args.reuse_bias else f"candidate_{args.tile}.json")
    (out.parent / summary_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
