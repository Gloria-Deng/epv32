#!/usr/bin/env python3
"""Check the built 12x12 conv1 5x2 candidate against naive integer convolution."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BENCH = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "03_实验与结果/results/bench/image_conv1_4x4_20261206")]
from check_conv1_4x4_bytes import MOCK  # noqa: E402
from conv1_4x4_candidate import compact_graph  # noqa: E402
from tools.autotile.codegen import LayerEmitter, generate_broadcast_relu_c, weight_arrays  # noqa: E402
from tools.autotile.ir import validate_graph  # noqa: E402
from tools.autotile.parser import load_model  # noqa: E402
from tools.autotile.reference import evaluate_layer, requant  # noqa: E402
from tools.autotile.search import TileConfig, search  # noqa: E402
from tools.cifar_pixels import area_pixels, quantized_pixels  # noqa: E402
from tools.cifar_quadrants import (load_head, load_pair_refiners, load_pet_amendment,  # noqa: E402
                                   scores_from_features)

MODEL = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
ROAD = Path("E:/codexproject/epv32_diverse_truck_sources_20261205/diverse_holdout_combined.npz")
GCC = Path(r"E:\msys64\ucrt64\bin\gcc.exe")
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(model, tile):
    graph = compact_graph(model)
    if graph.input_shape != (12, 12, 3) or graph.layers[0].output_shape != (10, 10, 16):
        raise ValueError("expected the formal 12x12 -> 10x16 vehicle model")
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    selections = {}
    code = generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h",
        prepack_rgb=True, rowwise_conv2=True, unroll_conv2=True,
        convolution="auto", wide_conv2_tile="4x4", fuse_conv2_requant_relu=True,
        conv1_wide_tile=tile, selections=selections)
    return graph, plan, arrays, code, selections


def naive_layer(layer, src):
    ih, iw, cin = layer.input_shape
    oh, ow, cout = layer.output_shape
    kh, kw = layer.kernel
    result = []
    for oy in range(oh):
        for ox in range(ow):
            for oc in range(cout):
                acc = layer.bias[oc]
                for ky in range(kh):
                    for kx in range(kw):
                        for ic in range(cin):
                            acc += src[((oy + ky) * iw + ox + kx) * cin + ic] * \
                                layer.weights[(oc * kh * kw + ky * kw + kx) * cin + ic]
                result.append(max(0, requant(acc, layer.multiplier[oc], layer.shift, layer.zero_point)))
    return result


def compact_sample(sample):
    return [value for start in range(0, len(sample), 16) for value in sample[start:start + 3]]


def make_samples(model):
    records = []
    for index, sample in enumerate(model.test_inputs):
        records.append({"name": f"vehicle_photo_{index:02d}", "kind": "real_photo",
                        "source": "vehicle_selected/cifar_int8.h test_inputs",
                        "source_index": index, "pixels": compact_sample(sample)})
    with np.load(ROAD, allow_pickle=False) as stored:
        images = stored["images"]
        ids = stored["ids"]
        labels = stored["labels"]
    road_indices = list(range(6)) + list(range(108, 114))
    for index in road_indices:
        pixels = quantized_pixels(area_pixels(images[index:index + 1].transpose(0, 3, 1, 2), 12))[0]
        pixels = pixels.transpose(1, 2, 0)
        records.append({"name": f"road_crop_{index:03d}", "kind": "road_crop",
                        "source": str(ROAD), "source_index": index,
                        "source_id": str(ids[index]), "label": int(labels[index]),
                        "pixels": pixels.astype(np.int8).reshape(-1).tolist()})
    edge_patterns = []
    vertical = np.zeros((12, 12, 3), dtype=np.int8)
    vertical[:, :5] = (-128, -128, -128)
    vertical[:, 5:10] = (127, -128, 127)
    vertical[:, 10:] = (-128, 127, -128)
    edge_patterns.append(("chroma_vertical_tile_edges", vertical))
    horizontal = np.zeros((12, 12, 3), dtype=np.int8)
    horizontal[:2] = (127, -128, -128)
    horizontal[2:4] = (-128, 127, -128)
    horizontal[4:6] = (-128, -128, 127)
    horizontal[6:8] = (127, 127, -128)
    horizontal[8:10] = (-128, 127, 127)
    horizontal[10:] = (127, -128, 127)
    edge_patterns.append(("chroma_horizontal_tile_edges", horizontal))
    checker = np.zeros((12, 12, 3), dtype=np.int8)
    for y in range(12):
        for x in range(12):
            checker[y, x] = (127, -128, 127) if (x // 5 + y // 2) % 2 == 0 else (-128, 127, -128)
    edge_patterns.append(("chroma_checker_tile_edges", checker))
    right_edge = np.zeros((12, 12, 3), dtype=np.int8)
    right_edge[:, :11] = (-128, -128, -128)
    right_edge[:, 11] = (127, 127, 127)
    edge_patterns.append(("chroma_rightmost_column", right_edge))
    for name, pixels in edge_patterns:
        records.append({"name": name, "kind": "edge_chroma", "source": "constructed INT8 edge pattern",
                        "pixels": pixels.reshape(-1).tolist()})
    saturation = [
        ("saturation_all_negative", [-128] * 432),
        ("saturation_all_positive", [127] * 432),
        ("saturation_alternating", [(-128 if i % 2 else 127) for i in range(432)]),
        ("saturation_channel_extremes", [(-128, 127, -128)[i % 3] for i in range(432)]),
        ("saturation_ramps", [max(-128, min(127, (i % 64) * 4 - 128)) for i in range(432)]),
    ]
    for name, pixels in saturation:
        records.append({"name": name, "kind": "saturation", "source": "constructed INT8 saturation pattern",
                        "pixels": pixels})
    for record in records:
        if len(record["pixels"]) != 432 or any(not -128 <= value <= 127 for value in record["pixels"]):
            raise ValueError(f"bad sample {record['name']}")
    return records


def first_byte_difference(got, want, names):
    got = np.asarray(got, dtype=np.int16).reshape(len(names), -1)
    want = np.asarray(want, dtype=np.int16).reshape(len(names), -1)
    for sample, row in enumerate(np.argwhere(got != want)):
        index = int(row[1])
        return {"sample": names[sample], "sample_index": sample, "flat_index": index,
                "oy": index // 160, "ox": (index // 16) % 10, "oc": index % 16,
                "got": int(got[sample, index]), "want": int(want[sample, index])}
    return None


def parse_native(path: Path, count: int):
    raw = np.fromfile(path, dtype=np.int8)
    expected_size = count * (1600 * 2 + 1024 * 2)
    if raw.size != expected_size:
        raise ValueError(f"native output has {raw.size} bytes, expected {expected_size}")
    data = raw.reshape(count, 5248)
    return data[:, :1600], data[:, 1600:3200], data[:, 3200:4224], data[:, 4224:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-src", type=Path, required=True)
    parser.add_argument("--formal-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(str(MODEL / "cifar_int8.h"), ROOT)
    graph, plan, arrays, candidate_code, selections = generate(model, (5, 2))
    _, _, _, formal_code, formal_selections = generate(model, None)
    candidate_raw = (args.candidate_src / "autotile_cifar10_int8.c").read_text(encoding="utf-8")
    formal_raw = (args.formal_src / "autotile_cifar10_int8.c").read_text(encoding="utf-8")
    if candidate_raw != candidate_code:
        raise AssertionError("candidate source differs from current 5x2 generator")
    if formal_raw != formal_code:
        raise AssertionError("formal source differs from current default generator")
    marker1, marker2 = "static void at_cifar10_int8_op_conv1", "static void at_cifar10_int8_op_conv2"
    if candidate_code[:candidate_code.index(marker1)] != formal_code[:formal_code.index(marker1)] or \
       candidate_code[candidate_code.index(marker2):] != formal_code[formal_code.index(marker2):]:
        raise AssertionError("candidate changes code outside conv1")
    candidate_weights = (args.candidate_src / "autotile_cifar10_int8_weights.h").read_text(encoding="utf-8")
    formal_weights = (args.formal_src / "autotile_cifar10_int8_weights.h").read_text(encoding="utf-8")
    if candidate_weights != formal_weights:
        raise AssertionError("candidate and formal weight headers differ")
    samples = make_samples(model)
    names = [record["name"] for record in samples]
    expected_l1 = np.asarray([naive_layer(graph.layers[0], record["pixels"]) for record in samples], dtype=np.int8)
    for record, want in zip(samples, expected_l1, strict=True):
        reference = [max(0, value) for value in evaluate_layer(graph.layers[0], record["pixels"])]
        if reference != want.tolist():
            raise AssertionError(f"naive conv1 disagrees with AutoTile reference for {record['name']}")
    expected_l2 = np.asarray([naive_layer(graph.layers[2], row.tolist()) for row in expected_l1], dtype=np.int8)
    head = load_head(MODEL / "cifar_quadrants.npz")
    expected_scores = scores_from_features(
        expected_l2.reshape(len(samples), 8, 8, 16), head,
        load_pet_amendment(MODEL / "cifar_quadrants.npz"),
        load_pair_refiners(MODEL / "cifar_quadrants.npz")).astype(np.int16)
    (out / "epv32_hw.h").write_text(MOCK, encoding="utf-8")
    (out / "autotile_cifar10_int8_weights.h").write_text(candidate_weights, encoding="utf-8")
    (out / "candidate.c").write_text(candidate_code.replace("(uint32_t)(uintptr_t)", "(uintptr_t)"), encoding="utf-8")
    formal_native = formal_code.replace("(uint32_t)(uintptr_t)", "(uintptr_t)")
    for old, new in (("at_cifar10_int8_op_", "formal_op_"),
                     ("at_cifar10_int8_requant", "formal_requant"),
                     ("at_cifar10_int8_load_chunk32", "formal_load_chunk32")):
        formal_native = formal_native.replace(old, new)
    (out / "formal.c").write_text(formal_native, encoding="utf-8")
    flat_inputs = [value for record in samples for value in record["pixels"]]
    input_array = "static const int8_t probe_input[%d] = {%s};" % (len(flat_inputs), ",".join(map(str, flat_inputs)))
    harness = '#include <stdio.h>\n#include "candidate.c"\n#include "formal.c"\n' + input_array + r'''
int main(int argc, char **argv) {
  if (argc != 2) return 2;
  FILE *fp = fopen(argv[1], "wb");
  if (!fp) return 3;
  int bad = 0;
  for (int s = 0; s < SAMPLES; ++s) {
    int8_t candidate_l1[1600], formal_l1[1600], candidate_l2[1024], formal_l2[1024];
    at_cifar10_int8_op_conv1(probe_input + s * 432, candidate_l1);
    formal_op_conv1(probe_input + s * 432, formal_l1);
    at_cifar10_int8_op_conv2(candidate_l1, candidate_l2);
    formal_op_conv2(formal_l1, formal_l2);
    for (int i = 0; i < 1600; ++i) {
      if (candidate_l1[i] != formal_l1[i]) {
        if (bad < 8) printf("mismatch conv1 sample=%d index=%d got=%d want=%d\n", s, i, candidate_l1[i], formal_l1[i]);
        ++bad;
      }
    }
    for (int i = 0; i < 1024; ++i) {
      if (candidate_l2[i] != formal_l2[i]) {
        if (bad < 8) printf("mismatch conv2 sample=%d index=%d got=%d want=%d\n", s, i, candidate_l2[i], formal_l2[i]);
        ++bad;
      }
    }
    fwrite(candidate_l1, 1, 1600, fp);
    fwrite(formal_l1, 1, 1600, fp);
    fwrite(candidate_l2, 1, 1024, fp);
    fwrite(formal_l2, 1, 1024, fp);
  }
  fclose(fp);
  printf("NATIVE_AB samples=%d conv1_bytes=%d conv2_bytes=%d mismatches=%d\n", SAMPLES, SAMPLES * 1600, SAMPLES * 1024, bad);
  return bad != 0;
}
'''.replace("SAMPLES", str(len(samples)))
    (out / "check.c").write_text(harness, encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = str(GCC.parent) + os.pathsep + env.get("PATH", "")
    compile_command = [str(GCC), "-std=gnu11", "-O0", "-no-pie", "-Wl,--image-base=0x400000",
                       "-I", ".", "check.c", "-o", "check.exe"]
    compiled = subprocess.run(compile_command, cwd=out, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "compile.log").write_text("$ " + " ".join(compile_command) + "\n" + compiled.stdout + compiled.stderr, encoding="utf-8")
    if compiled.returncode:
        raise RuntimeError(compiled.stderr)
    run_command = [str(out / "check.exe"), "native_output.bin"]
    proc = subprocess.run(run_command, cwd=out, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "native_run.log").write_text("$ " + " ".join(run_command) + "\n" + proc.stdout + proc.stderr, encoding="utf-8")
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    if proc.returncode:
        raise RuntimeError("native candidate/formal comparison failed")
    candidate_l1, formal_l1, candidate_l2, formal_l2 = parse_native(out / "native_output.bin", len(samples))
    diffs = {
        "candidate_conv1_vs_naive": first_byte_difference(candidate_l1, expected_l1, names),
        "formal_conv1_vs_naive": first_byte_difference(formal_l1, expected_l1, names),
        "candidate_conv1_vs_formal": first_byte_difference(candidate_l1, formal_l1, names),
        "candidate_conv2_vs_naive": first_byte_difference(candidate_l2, expected_l2, names),
        "formal_conv2_vs_naive": first_byte_difference(formal_l2, expected_l2, names),
        "candidate_conv2_vs_formal": first_byte_difference(candidate_l2, formal_l2, names),
    }
    candidate_scores = scores_from_features(candidate_l2.reshape(len(samples), 8, 8, 16), head,
                                            load_pet_amendment(MODEL / "cifar_quadrants.npz"),
                                            load_pair_refiners(MODEL / "cifar_quadrants.npz")).astype(np.int16)
    formal_scores = scores_from_features(formal_l2.reshape(len(samples), 8, 8, 16), head,
                                         load_pet_amendment(MODEL / "cifar_quadrants.npz"),
                                         load_pair_refiners(MODEL / "cifar_quadrants.npz")).astype(np.int16)
    score_diffs = {}
    for label, got in (("candidate_scores_vs_naive", candidate_scores),
                       ("formal_scores_vs_naive", formal_scores),
                       ("candidate_scores_vs_formal", candidate_scores)):
        want = formal_scores if label == "candidate_scores_vs_formal" else expected_scores
        first = None
        for sample, row in enumerate(np.argwhere(got != want)):
            class_index = int(row[1])
            first = {"sample": names[sample], "sample_index": sample,
                     "class": CLASSES[class_index], "class_index": class_index,
                     "got": int(got[sample, class_index]), "want": int(want[sample, class_index])}
            break
        score_diffs[label] = first
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["sample", "kind", "source", "source_index"]
        for prefix in ("expected", "candidate", "formal"):
            fields += [f"{prefix}_{name}" for name in CLASSES]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, record in enumerate(samples):
            row = {key: record.get(key, "") for key in ("sample", "kind", "source", "source_index")}
            row["sample"] = record["name"]
            for prefix, values in (("expected", expected_scores), ("candidate", candidate_scores), ("formal", formal_scores)):
                row.update({f"{prefix}_{name}": int(values[index, class_index]) for class_index, name in enumerate(CLASSES)})
            writer.writerow(row)
    np.savez_compressed(out / "inputs.npz", pixels=np.asarray([r["pixels"] for r in samples], dtype=np.int8),
                        names=np.asarray(names), kinds=np.asarray([r["kind"] for r in samples]))
    body, allocation = LayerEmitter(graph, graph.layers[0], plan["conv1"], arrays).emit(
        fuse_relu=True, prepack_rgb=True, conv1_wide_tile=(5, 2))
    conv1 = candidate_code[candidate_code.index(marker1):candidate_code.index(marker2)]
    static_checks = {
        "tile_loop_y": "for (int y = 0; y < 10; y += 2)" in conv1,
        "tile_loop_x": "for (int x = 0; x < 10; x += 5)" in conv1,
        "weight_register_18": conv1.count("epv_lvb(18,") == 9,
        "multiplier_register_19": conv1.count("epv_lvb(19,") == 1,
        "accumulator_registers_0_to_9": sorted({int(value) for value in re.findall(r"epv_vmac4s\((\d+),", conv1)}) == list(range(10)),
        "requant_registers_0_to_9": sorted({int(value) for value in re.findall(r"epv_vreq4\((\d+),", conv1)}) == list(range(10)),
        "rightmost_input_row3_col6": "const uint32_t a3_6 = tile[42];" in conv1,
        "rightmost_output_row1_col4": "out + ((y + 1) * 10 + x + 4) * 16 + oc" in conv1,
        "no_spills": allocation["spills"] == allocation["reloads"] == allocation["spill_slots"] == 0,
        "no_vector_stores": "epv_svb(" not in conv1,
        "fixed_weight_18": allocation["fixed_assignments"]["w_1"] == 18,
        "fixed_multiplier_19": allocation["fixed_assignments"]["m_2"] == 19,
    }
    if not all(static_checks.values()):
        raise AssertionError(f"5x2 static checks failed: {static_checks}")
    mismatches = sum(value is not None for value in diffs.values()) + sum(value is not None for value in score_diffs.values())
    report = {
        "method": "naive Python integer conv1/conv2 -> independent native byte-lane EPV model; final ten scores from the unchanged quadrant head",
        "model": str(MODEL), "model_header_sha256": sha256(MODEL / "cifar_int8.h"),
        "candidate_source": str(args.candidate_src), "candidate_c_sha256": sha256(args.candidate_src / "autotile_cifar10_int8.c"),
        "formal_source": str(args.formal_src), "formal_c_sha256": sha256(args.formal_src / "autotile_cifar10_int8.c"),
        "candidate_weights_sha256": sha256(args.candidate_src / "autotile_cifar10_int8_weights.h"),
        "weights_identical": candidate_weights == formal_weights,
        "only_conv1_changed": True,
        "selections": selections, "formal_selections": formal_selections,
        "allocation": allocation,
        "static_conv1_weight_lvb": conv1.count("epv_lvb(18,"),
        "static_conv1_multiplier_lvb": conv1.count("epv_lvb(19,"),
        "static_checks": static_checks,
        "samples": len(samples), "sample_kinds": {kind: sum(r["kind"] == kind for r in samples)
                                                   for kind in sorted({r["kind"] for r in samples})},
        "conv1_bytes_per_sample": 1600, "compared_conv1_bytes": len(samples) * 1600,
        "compared_final_scores": len(samples) * 10,
        "first_differences": diffs, "first_score_differences": score_diffs,
        "mismatch_groups": mismatches,
        "road_source": str(ROAD), "road_source_sha256": sha256(ROAD),
        "input_sha256": hashlib.sha256(np.asarray([r["pixels"] for r in samples], dtype=np.int8).tobytes()).hexdigest(),
        "native_return_code": proc.returncode,
    }
    (out / "byte_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"samples": len(samples), "conv1_bytes": len(samples) * 1600,
                      "final_scores": len(samples) * 10, "mismatch_groups": mismatches,
                      "first_differences": diffs, "first_score_differences": score_diffs}, ensure_ascii=False, indent=2))
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
