#!/usr/bin/env python3
"""Byte-lock the legacy/default AutoTile paths affected by the 8x3 addition."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools import autotile

autotile.__path__.insert(0, str(Path(__file__).resolve().parent / "research_source/tools/autotile"))
from tools.autotile.codegen import generate_broadcast_relu_c, weight_arrays
from tools.autotile.ir import validate_graph
from tools.autotile.parser import load_model
from tools.autotile.search import TileConfig, search

HERE = Path(__file__).resolve().parent


def compact(model, rgb_shape):
    graph = model.graph
    first, *rest = graph.layers
    channels = graph.input_shape[-1]
    rgb = [value for start in range(0, len(first.weights), channels)
           for value in first.weights[start:start + 3]]
    return validate_graph(replace(graph, input_shape=rgb_shape, layers=[
        replace(first, input_shape=rgb_shape, weights=rgb), *rest]))


def generate(model, shape, tile, conv1_tile=None):
    graph = compact(model, shape)
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)["selected"].items()}
    arrays = weight_arrays(graph, plan)
    return generate_broadcast_relu_c(
        graph, plan, arrays, "autotile_cifar10_int8_weights.h", prepack_rgb=True,
        rowwise_conv2=True, unroll_conv2=True, convolution="auto",
        wide_conv2_tile=tile, fuse_conv2_requant_relu=True, conv1_wide_tile=conv1_tile)


def main():
    model12 = load_model(str(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected/cifar_int8.h"), ROOT)
    model10 = load_model(str(ROOT / "03_实验与结果/results/bench/cifar10x10_20261204/cifar_int8.h"), ROOT)
    cases = [
        ("12x12_four_rows_default", generate(model12, (12, 12, 3), "four-rows"),
         Path(r"E:\codexproject\epv32_conv1_adopted_build12_v2_20261206\image10\src\autotile_cifar10_int8.c"),
         "73bdab59f7dc49ca6b95a143fe8f1b7b6db634ca745d0eebd050be1a837abf0e"),
        ("12x12_four_cols_3x4", generate(model12, (12, 12, 3), "four-cols"),
         ROOT / "03_实验与结果/results/bench/image_conv2_6x2_20261206/candidate_four_cols/autotile_cifar10_int8.c",
         "87beca44f0f4d2be1121965cc4d674c28f96a3562e2ffc927f56170e17150563"),
        ("12x12_four_by_four_opt_in", generate(model12, (12, 12, 3), "4x4"),
         ROOT / "03_实验与结果/results/bench/image_conv2_vrf18_20261206/candidate/autotile_cifar10_int8.c",
         "916fcd33a555b9b7cffbb3a475aab7f2d74da6f059db864487b7195040ca4fc0"),
        ("10x10_conv2_6x3_opt_in", generate(model10, (10, 10, 3), "6x3", (4, 3)),
         ROOT / "03_实验与结果/results/bench/image_conv2_vrf20_20261206/candidate/autotile_cifar10_int8.c",
         "ea028c5bc8b7f55135ca74d39d461619b5346b2d88fd3726a9406ed33a2b27f7"),
        ("10x10_conv1_4x3_opt_in", generate(model10, (10, 10, 3), "four-rows", (4, 3)),
         Path(r"E:\codexproject\epv32_conv1_adopted_build10_v2_20261206\image10\src\autotile_cifar10_int8.c"),
         "95e48f4778fc6003f52ec00da420ee3cf7561fd9bb72d43d2d38a0689c28e28b"),
    ]
    report = {}
    for name, text, archived, expected in cases:
        data = text.encode("utf-8")
        archived_data = archived.read_bytes()
        normalized = archived.read_text(encoding="utf-8").encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        row = {"sha256": digest, "expected_sha256": expected,
               "archived_path": str(archived), "archived_raw_sha256": hashlib.sha256(archived_data).hexdigest(),
               "archived_normalized_sha256": hashlib.sha256(normalized).hexdigest(),
               "byte_equal_to_archived_normalized": data == normalized,
               "newline_normalized_equal": text == archived.read_text(encoding="utf-8")}
        assert digest == expected and row["byte_equal_to_archived_normalized"], name
        report[name] = row
    (HERE / "default_path_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
