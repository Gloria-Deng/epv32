#!/usr/bin/env python3
"""Check archived score identity, source counts and C/Python road-kernel parity."""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = Path("E:/codexproject/day11_road_head")
DAY6 = ROOT / "03_实验与结果/results/bench/night_road_next10/day6_int8_candidate"


def main():
    checks = {}
    data = np.load(WORK / "features.npz", allow_pickle=False)
    checks["eight_source_recomputed_scores_match_day6"] = all(json.loads((HERE / "feature_checks.json").read_text()).values())
    with np.load(DAY6 / "integer_results.npz", allow_pickle=False) as archived:
        pairs = (("road_holdout", "road333_all"), ("road_dev", "mio_dev"), ("road_dev", "traffic_dev"))
        for ours, old in pairs:
            if ours == "road_dev":
                continue
            checks[f"{ours}_scores_match_archive"] = bool(np.array_equal(data[f"{ours}_scores"], archived[f"{old}_base_scores"]))
    with np.load(ROOT / "03_实验与结果/results/bench/night_road_next10/day11_vehicle_definitions/integer_scores.npz", allow_pickle=False) as task1:
        checks["explicit_mio_dev_scores_match_task1"] = bool(np.array_equal(data["explicit_mio_dev_scores"], task1["mio_dev_explicit_scope_base_scores"]))
        checks["explicit_traffic_dev_scores_match_task1"] = bool(np.array_equal(data["explicit_traffic_dev_scores"], task1["traffic_dev_explicit_scope_base_scores"]))
        checks["road_dev_scores_match_task1"] = bool(np.array_equal(data["road_dev_scores"], np.concatenate((
            task1["mio_dev_explicit_scope_base_scores"], task1["traffic_dev_explicit_scope_base_scores"]))))
    from build_variant import header
    header()
    dll_path = WORK / "road_kernel.dll"
    kernel_dir = WORK / "kernel"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "road_kernel.c", kernel_dir / "road_kernel.c")
    shutil.copy2(HERE / "road_head.h", kernel_dir / "road_head.h")
    env = os.environ.copy()
    env["PATH"] = "E:/msys64/ucrt64/bin" + os.pathsep + env["PATH"]
    subprocess.run(["E:/msys64/ucrt64/bin/gcc.exe", "-O2", "-shared", str(kernel_dir / "road_kernel.c"),
                    "-o", str(dll_path)], check=True, env=env)
    library = ctypes.CDLL(str(dll_path))
    function = library.road_classify_c
    function.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int16)]
    function.restype = ctypes.c_int
    with np.load(HERE / "road_readout.npz", allow_pickle=False) as head:
        road_weights, road_bias = head["weights"].astype(np.int32), head["bias"].astype(np.int32)
    names = [key[:-9] for key in data.files if key.endswith("_features")]
    total = 0
    for name in names:
        fs, ss = data[f"{name}_features"], data[f"{name}_scores"]
        for feature, score in zip(fs, ss):
            f = np.ascontiguousarray(feature, dtype=np.int8)
            s = np.array(score, dtype=np.int16, copy=True)
            fp = f.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
            sp = s.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
            c_prediction = function(fp, sp)
            vote = feature.astype(np.int32) @ road_weights.T + road_bias
            if vote[2] > max(vote[:2]):
                python_prediction = 10
            else:
                amended = score.astype(np.int16).copy()
                amended[1] = np.clip(int(amended[1]) + int(vote[0] // 8), -128, 127)
                amended[9] = np.clip(int(amended[9]) + int(vote[1] // 8), -128, 127)
                python_prediction = int(amended.argmax())
            if c_prediction != python_prediction:
                raise RuntimeError(f"C/Python mismatch: {name} {c_prediction} != {python_prediction}")
            total += 1
    checks["c_python_road_predictions_equal"] = True
    checks["c_python_rows"] = total
    with np.load(HERE / "predictions.npz", allow_pickle=False) as predictions:
        for name in ("cifar10", "cifar101", "cifar102", "stl10", "coco", "open_images_test", "open_images_validation", "cinic10_imagenet"):
            checks[f"{name}_generic_prediction_unchanged"] = bool(np.array_equal(
                predictions[f"{name}_formal_ten_predictions"], data[f"{name}_scores"].argmax(1)))
    resources = json.loads((HERE / "resources.json").read_text())
    checks["road_firmware_larger_than_generic"] = resources["road"]["firmware_bin_bytes"] > resources["generic"]["firmware_bin_bytes"]
    checks["road_stack_positive"] = resources["road"]["Available stack"] > 0
    checks["no_vehicle_group_available"] = False
    checks["all_passed"] = all(value for key, value in checks.items() if key != "no_vehicle_group_available")
    (HERE / "verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
