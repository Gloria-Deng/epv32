#!/usr/bin/env python3
"""Build the 8x4 conv2 candidate that spills accumulators within nineteen VRF."""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RESEARCH = HERE / "research_source/tools/autotile"
sys.path.insert(0, str(ROOT))
from tools import autotile
autotile.__path__.insert(0, str(RESEARCH))
from tools.autotile.codegen import LayerEmitter, generate_broadcast_relu_c, weight_arrays
from tools.autotile.parser import load_model
from tools.autotile.search import TileConfig, search


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact_graph(model):
    graph = model.graph
    channels = graph.input_shape[-1]
    first, *rest = graph.layers
    rgb = [value for start in range(0, len(first.weights), channels)
           for value in first.weights[start:start + 3]]
    shape = graph.input_shape[:2] + (3,)
    return replace(graph, input_shape=shape, layers=[
        replace(first, input_shape=shape, weights=rgb), *rest])


def generate(model, tile):
    graph = compact_graph(model)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    selections = {}
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h",
        prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
        convolution="auto", wide_conv2_tile=tile, fuse_conv2_requant_relu=True,
        conv1_wide_tile=(5, 3), reuse_wide_conv2_bias=True, selections=selections)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline = args.baseline_src.resolve()
    if baseline.name == "src":
        baseline = baseline.parent
    baseline = baseline / "src" if (baseline / "src").is_dir() else baseline
    model = load_model(str(baseline / "cifar_int8.h"), ROOT)
    graph, plan, arrays, baseline_code, baseline_selections = generate(model, "4x4")
    archived = (baseline / "autotile_cifar10_int8.c").read_text(encoding="utf-8")
    if baseline_code != archived:
        raise ValueError("Research codegen does not reproduce the formal 4x4 C")
    _, _, _, candidate_code, selections = generate(model, "8x4")
    marker = "static void at_cifar10_int8_op_conv2"
    if candidate_code[:candidate_code.index(marker)] != baseline_code[:baseline_code.index(marker)]:
        raise ValueError("Candidate changed code outside conv2")
    _, allocation = LayerEmitter(graph, graph.layers[2], plan["conv2"], arrays).emit(
        fuse_relu=True, wide_tile=(8, 4), requant_relu=True, reuse_wide_bias=True)
    out = args.out.resolve()
    compile_copy(baseline, out, candidate_code)
    conv2 = candidate_code[candidate_code.index(marker):]
    result = dict(
        baseline_src=str(baseline), candidate_src=str(out),
        baseline_c_sha256=hashlib.sha256(baseline_code.encode("utf-8")).hexdigest(),
        candidate_c_sha256=hashlib.sha256(candidate_code.encode("utf-8")).hexdigest(),
        baseline_firmware_sha256=sha(baseline / "firmware.bin"),
        candidate_firmware_sha256=sha(out / "firmware.bin"),
        baseline_firmware_bytes=(baseline / "firmware.bin").stat().st_size,
        candidate_firmware_bytes=(out / "firmware.bin").stat().st_size,
        selection=selections["conv2"], allocation=allocation,
        physical_vrf_words=20, configured_vrf_words=19,
        candidate_conv2_static_input_loads=conv2.count("at_cifar10_int8_load_chunk32"),
        candidate_conv2_static_weight_lvb=conv2.count("epv_lvb(16,"),
        candidate_conv2_static_vmac4s=conv2.count("epv_vmac4s("),
        expected_dynamic_input_reads=1920, expected_dynamic_weight_lvb=288,
        only_conv2_changed=True)
    (HERE / "candidate.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
