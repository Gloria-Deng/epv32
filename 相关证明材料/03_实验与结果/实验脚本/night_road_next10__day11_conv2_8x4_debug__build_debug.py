#!/usr/bin/env python3
"""Reproduce the day-8 8x4 candidate and build read-only layer-dump firmware."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY8 = HERE.parent / "day8_conv2_input_reuse"
RESEARCH = DAY8 / "research_source/tools/autotile"
BASELINE = Path("E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("E:/codexproject/day11_conv2_8x4_debug"))
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)

    builder = load_module("day8_builder", DAY8 / "build_candidate.py")
    from tools.autotile.parser import load_model

    model = load_model(str(BASELINE / "cifar_int8.h"), ROOT)
    graph, plan, arrays, baseline_code, baseline_sel = builder.generate(model, "4x4")
    _, _, _, candidate_code, candidate_sel = builder.generate(model, "8x4")
    if baseline_code != (BASELINE / "autotile_cifar10_int8.c").read_text(encoding="utf-8"):
        raise RuntimeError("baseline C is not reproduced")
    marker = "static void at_cifar10_int8_op_conv2"
    if baseline_code[:baseline_code.index(marker)] != candidate_code[:candidate_code.index(marker)]:
        raise RuntimeError("candidate changed code before conv2")

    # Load formal modules under their real package names, independently of the
    # research modules that build_candidate inserted into tools.autotile.__path__.
    formal_regalloc = load_module("tools.autotile.regalloc", ROOT / "02_验证与工具/tools/autotile/regalloc.py")
    sys.modules["tools.autotile.regalloc"] = formal_regalloc
    formal_codegen = load_module("tools.autotile.formal_codegen", ROOT / "02_验证与工具/tools/autotile/codegen.py")

    # Current formal entry: 8x4 is not a recognized tile and must fail before allocation.
    formal_error = None
    try:
        formal_codegen.generate_broadcast_relu_c(
            graph, plan, arrays, "autotile_cifar10_int8_weights.h",
            prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
            convolution="auto", wide_conv2_tile="8x4", fuse_conv2_requant_relu=True,
            conv1_wide_tile=(5, 3), reuse_wide_conv2_bias=True, selections={})
    except Exception as exc:  # the exact exception is part of the trigger evidence
        formal_error = f"{type(exc).__name__}: {exc}"
    if formal_error is None:
        raise RuntimeError("formal generator unexpectedly accepted 8x4")

    # Formal allocator on the exact research 8x4 vector operations.
    import tools.autotile.codegen as research_codegen
    captured_ops = []
    research_allocate = research_codegen.allocate
    def capture_allocate(ops, nregs=8, spill_base="spill"):
        captured_ops.extend(ops)
        return research_allocate(ops, nregs, spill_base)
    research_codegen.allocate = capture_allocate
    _, research_allocation = builder.LayerEmitter(
        graph, graph.layers[2], plan["conv2"], arrays).emit(
            fuse_relu=True, wide_tile=(8, 4), requant_relu=True, reuse_wide_bias=True)
    research_codegen.allocate = research_allocate
    formal_allocator_error = None
    try:
        formal_regalloc.allocate(captured_ops, 19, "at_spill")
    except Exception as exc:
        formal_allocator_error = f"{type(exc).__name__}: {exc}"
    if formal_allocator_error is None:
        raise RuntimeError("formal allocator unexpectedly accepted research 8x4 ops")

    (HERE / "candidate_original.c").write_text(candidate_code, encoding="utf-8", newline="\n")
    (HERE / "baseline_original.c").write_text(baseline_code, encoding="utf-8", newline="\n")

    original = work / "candidate_original"
    builder.compile_copy(BASELINE, original, candidate_code)
    baseline_debug = work / "baseline_debug"
    candidate_debug = work / "candidate_debug"

    def compile_debug(out: Path, code: str) -> None:
        out.mkdir(parents=True, exist_ok=True)
        for item in BASELINE.iterdir():
            target = out / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
        board = out / "board_demo.c"
        text = board.read_text(encoding="utf-8")
        old = ("IMAGE_BUFFER(l1r, L1_N)\n"
               "IMAGE_BUFFER(l2r, L2_N)\n"
               "IMAGE_BUFFER(pfr, POOL_N)\n")
        new = ("union {\n"
               "  int8_t l1r[L1_N + EPV_SVB_TAIL];\n"
               "  int8_t l2r[L2_N + EPV_SVB_TAIL];\n"
               "  int8_t pfr[POOL_N + EPV_SVB_TAIL];\n"
               "  int32_t at_debug_acc[4][32][5];\n"
               "} at_debug_union __attribute__((aligned(4)));\n"
               "int32_t (*at_debug_acc)[32][5] = at_debug_union.at_debug_acc;\n"
               "_Static_assert(sizeof(at_debug_union.at_debug_acc) >= 2048 + EPV_SVB_TAIL, \"debug tail\");\n"
               "#define l1r at_debug_union.l1r\n"
               "#define l2r at_debug_union.l2r\n"
               "#define pfr at_debug_union.pfr\n")
        if text.count(old) != 1:
            raise RuntimeError("debug buffer anchor missing")
        text = text.replace(old, new)
        mirror_old = "  const int mirror = margin <= mirror_margin;"
        if text.count(mirror_old) != 1:
            raise RuntimeError("mirror anchor missing")
        # Correctness build keeps the original 12x12 pass; cycle measurements use
        # the separate uninstrumented firmware with the normal mirror path.
        text = text.replace(mirror_old, "  const int mirror = 0;")
        board.write_text(text, encoding="utf-8", newline="\n")
        (out / "autotile_cifar10_int8.c").write_text(code, encoding="utf-8", newline="\n")
        defines = (out / "firmware.defines").read_text(encoding="ascii").splitlines()
        sources = ["crt0.S", "platform.c", "epv_selftest.c", "board_demo.c"]
        gcc = Path(r"E:\msys64\ucrt64\bin\riscv64-unknown-elf-gcc.exe")
        objcopy = gcc.with_name("riscv64-unknown-elf-objcopy.exe")
        import os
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

    def instrument(code: str, tile_width: int) -> str:
        prefix = "#include <stdint.h>\nextern int32_t (*at_debug_acc)[32][5];\n"
        start = code.index(marker)
        end = code.index("\n}", start) + 2
        conv = code[start:end]
        lines = conv.splitlines()
        result = []
        for line in lines:
            if "epv_vreq4_relu(" in line:
                # At this point all 32 accumulators are live. Dump each four-lane
                # 32-bit accumulator before requantization, using its assigned VRF.
                import re
                match = re.search(r"epv_vreq4_relu\((\d+),", line)
                if not match:
                    raise RuntimeError(line)
                # Pixel order is the order of vreq4 statements in this tile.
                count = sum("epv_svb(" in item and "at_debug_acc" in item for item in result)
                phys = int(match.group(1))
                # The generated statement order is pixel 0..31 for 8x4 and 0..15 for 4x4.
                if count == 0:
                    # y and x are the current tile origin.
                    result.append(f"  epv_svb({phys}, ((oc / 4) * 32 + (y * 8 + x)) * 16, (uint32_t)(uintptr_t)at_debug_acc);")
                else:
                    # Remaining pixels use the tile origin plus pixel index.
                    dy, dx = divmod(count, tile_width)
                    result.append(f"  epv_svb({phys}, ((oc / 4) * 32 + ((y + {dy}) * 8 + x + {dx})) * 16, (uint32_t)(uintptr_t)at_debug_acc);")
            result.append(line)
        return prefix + code[:start] + "\n".join(result) + code[end:]

    baseline_instrumented = instrument(baseline_code, 4)
    candidate_instrumented = instrument(candidate_code, 8)
    compile_debug(baseline_debug, baseline_instrumented)
    compile_debug(candidate_debug, candidate_instrumented)
    (HERE / "candidate_instrumented.c").write_text(candidate_instrumented, encoding="utf-8", newline="\n")
    (HERE / "baseline_instrumented.c").write_text(baseline_instrumented, encoding="utf-8", newline="\n")

    report = {
        "baseline_src": str(BASELINE),
        "work": str(work),
        "baseline_c_sha256": sha(BASELINE / "autotile_cifar10_int8.c"),
        "baseline_firmware_sha256": sha(BASELINE / "firmware.bin"),
        "candidate_original_c_sha256": sha(HERE / "candidate_original.c"),
        "candidate_original_firmware_sha256": sha(original / "firmware.bin"),
        "candidate_original_firmware_bytes": (original / "firmware.bin").stat().st_size,
        "baseline_firmware_bytes": (BASELINE / "firmware.bin").stat().st_size,
        "baseline_selection": baseline_sel,
        "candidate_selection": candidate_sel,
        "research_allocation": {k: research_allocation[k] for k in
                                ("spills", "reloads", "max_live", "spill_slots", "fixed_assignments")},
        "formal_generator_8x4_error": formal_error,
        "formal_allocator_8x4_error": formal_allocator_error,
        "instrumented_firmware_bytes": {
            "baseline": (baseline_debug / "firmware.bin").stat().st_size,
            "candidate": (candidate_debug / "firmware.bin").stat().st_size},
        "instrumented_firmware_sha256": {
            "baseline": sha(baseline_debug / "firmware.bin"),
            "candidate": sha(candidate_debug / "firmware.bin")},
    }
    (HERE / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
