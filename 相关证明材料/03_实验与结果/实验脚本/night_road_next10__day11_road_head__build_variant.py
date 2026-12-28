#!/usr/bin/env python3
"""Compile generic and explicit-road-mode firmware variants in an isolated build."""
from __future__ import annotations

import difflib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = Path("E:/codexproject/day11_road_head")
sys.path.insert(0, str(ROOT / "02_验证与工具/flow/pynq_z2"))
import build_resident as resident_builder
from build_resident import build_resident


def c_array(name, dtype, values):
    body = ",\n    ".join(", ".join(str(int(v)) for v in values[i:i+16]) for i in range(0, len(values), 16))
    return f"static const {dtype} {name}[{len(values)}] = {{\n    {body}\n}};\n"


def header():
    with np.load(HERE / "road_readout.npz", allow_pickle=False) as data:
        weights, bias = data["weights"], data["bias"]
    text = "#ifndef EPV32_ROAD_READOUT_H\n#define EPV32_ROAD_READOUT_H\n"
    text += c_array("road_w", "int8_t", weights.ravel())
    text += c_array("road_b", "int32_t", bias)
    text += "#endif\n"
    (HERE / "road_head.h").write_text(text, encoding="ascii")


def patch(source):
    text = source.read_text(encoding="utf-8")
    text = text.replace('enum { IMAGE_COMPARE = 30, IMAGE_CLASSIFY = 31 };',
                        'enum { IMAGE_COMPARE = 30, IMAGE_CLASSIFY = 31, IMAGE_CLASSIFY_ROAD = 32 };')
    anchor = 'static inline void classify_epv(const int8_t *pooled, int8_t *scores)\n'
    function = '''#ifdef EPV32_ROAD_HEAD
#include "road_head.h"
static int road_mode;
static int road_shift8(int value)
{
  return value >= 0 ? value / 8 : -(((-value) + 7) / 8);
}
static int road_classify(const int8_t *pooled, int16_t *scores)
{
  int32_t vote[3];
  for (int c = 0; c < 3; ++c) vote[c] = road_b[c];
  for (int i = 0; i < CIF_QUAD_FEATURES; ++i)
    for (int c = 0; c < 3; ++c) vote[c] += (int32_t)pooled[i] * road_w[c * CIF_QUAD_FEATURES + i];
  if (vote[2] > vote[0] && vote[2] > vote[1]) return 10;
  int car_value = scores[1] + road_shift8(vote[0]);
  int truck_value = scores[9] + road_shift8(vote[1]);
  if (car_value > 127) car_value = 127;
  if (car_value < -128) car_value = -128;
  if (truck_value > 127) truck_value = 127;
  if (truck_value < -128) truck_value = -128;
  scores[1] = (int16_t)car_value;
  scores[9] = (int16_t)truck_value;
  int best = 0;
  for (int c = 1; c < CIF_NCLS; ++c) if (scores[c] > scores[best]) best = c;
  return best;
}
#endif

'''
    if text.count(anchor) != 1:
        raise RuntimeError("classify anchor changed")
    text = text.replace(anchor, function + anchor)
    text = text.replace('static void run_adaptive_image(int mirror_margin)\n{\n',
                        'static void run_adaptive_image(int mirror_margin)\n{\n#ifdef EPV32_ROAD_HEAD\n  road_mode = *EPV_SYSC_GPIO == IMAGE_CLASSIFY_ROAD;\n#endif\n')
    anchor = '  IMAGE_EXT_RESULT[0] = (uint32_t)(1 + mirror) | ((uint32_t)margin << 8);'
    replacement = '''#ifdef EPV32_ROAD_HEAD
  const int road = road_mode ? road_classify(pfa, scores) : 0;
  IMAGE_EXT_RESULT[0] = (uint32_t)(1 + mirror) | ((uint32_t)margin << 8) | ((uint32_t)road << 24);
#else
''' + anchor + '\n#endif'
    if text.count(anchor) != 1:
        raise RuntimeError("result anchor changed")
    text = text.replace(anchor, replacement)
    anchor = '  if (sample == IMAGE_CLASSIFY\n'
    replacement = '''#ifdef EPV32_ROAD_HEAD
  if (sample == IMAGE_CLASSIFY_ROAD) {
    road_mode = 1;
    run_adaptive_image(-1);
    return 0;
  }
#endif
''' + anchor
    if text.count(anchor) != 1:
        raise RuntimeError("request anchor changed")
    text = text.replace(anchor, replacement)
    return text


def patch_resident(source):
    text = source.read_text(encoding="utf-8")
    text = text.replace("IMAGE_ACCURATE_BALANCED = 26, KEYWORD = 17", "IMAGE_ACCURATE_BALANCED = 26, IMAGE_ROAD = 32, KEYWORD = 17")
    anchor = "      case KEYWORD:\n"
    replacement = "      case IMAGE_ROAD:\n        epv32_image10_request(-1);\n        break;\n" + anchor
    if text.count(anchor) != 1:
        raise RuntimeError("resident protocol anchor changed")
    return text.replace(anchor, replacement)


def main():
    header()
    build = WORK / "build"
    if not (build / "shared/src").is_dir():
        raise FileNotFoundError("run tools/build_shared_inference.ps1 -PrepareOnly first")
    variants = {}
    original = (build / "image10/src/board_demo.c").read_text(encoding="utf-8")
    candidate = patch(build / "image10/src/board_demo.c")
    resident_original = (ROOT / "01_设计源码/sw/bench/resident_inference.c").read_text(encoding="utf-8")
    resident_candidate = patch_resident(ROOT / "01_设计源码/sw/bench/resident_inference.c")
    (HERE / "road_head.patch").write_text("".join(difflib.unified_diff(
        original.splitlines(keepends=True), candidate.splitlines(keepends=True),
        fromfile="formal/board_demo.c", tofile="road/board_demo.c")) + "".join(difflib.unified_diff(
        resident_original.splitlines(keepends=True), resident_candidate.splitlines(keepends=True),
        fromfile="formal/resident_inference.c", tofile="road/resident_inference.c")), encoding="utf-8")
    for name in ("generic", "road"):
        destination = WORK / f"firmware_{name}"
        if destination.exists():
            shutil.rmtree(destination)
        for part in ("shared", "image10", "speech"):
            shutil.copytree(build / part / "src", destination / part / "src")
        if name == "road":
            (destination / "image10/src/board_demo.c").write_text(candidate, encoding="utf-8")
            (destination / "01_设计源码/sw/bench").mkdir(parents=True, exist_ok=True)
            (destination / "01_设计源码/sw/bench/resident_inference.c").write_text(resident_candidate, encoding="utf-8")
            shutil.copy2(HERE / "road_head.h", destination / "image10/src/road_head.h")
            path = destination / "image10/src/firmware.defines"
            path.write_text(path.read_text(encoding="ascii") + "-DEPV32_ROAD_HEAD\n", encoding="ascii")
        formal_root = resident_builder.ROOT
        if name == "road":
            resident_builder.ROOT = destination
        try:
            build_resident(destination, Path("E:/msys64/ucrt64/bin"))
        finally:
            resident_builder.ROOT = formal_root
        report = (destination / "shared/resident_memory.txt").read_text(encoding="ascii")
        values = {line.split(": ", 1)[0]: int(line.split(": ", 1)[1].split()[0].replace(",", ""))
                  for line in report.strip().splitlines()}
        values["firmware_bin_bytes"] = (destination / "shared/resident.bin").stat().st_size
        variants[name] = values
    variants["delta_road_minus_generic"] = {key: variants["road"][key] - variants["generic"][key]
                                              for key in ("Firmware image", "Available stack")}
    variants["model_parameters"] = {"weights": 3 * 128, "bias": 3, "weight_bytes": 384, "bias_bytes": 12,
                                    "bias10_optional_bytes": 10, "total_candidate_model_bytes": 406}
    variants["calls"] = {"generic_per_image": 1, "road_per_selected_vehicle": 1,
                         "road_request_gpio": 32, "generic_request_gpio_unchanged": 27,
                         "road_result_packed_bits": "24-27 of IMAGE_EXT_RESULT[0]; 10 means other/fallback",
                         "road_head_additional_convolution_passes": 0, "road_head_additional_image_classifications": 0,
                         "no_vehicle": "locator returns a distinct no-vehicle state before classification; 0 classifier calls"}
    (HERE / "resources.json").write_text(json.dumps(variants, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(variants, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
