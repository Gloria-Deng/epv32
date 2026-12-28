"""Independent executable gate for an EPV-AutoTile archive."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_archive(data: dict, root: str = ROOT, require_sim: bool = True) -> list[str]:
    problems = []
    if data.get("schema") != "epv-autotile-run-v1":
        problems.append("schema is not epv-autotile-run-v1")
    run_dir = data.get("archive_dir")
    if not run_dir:
        problems.append("archive_dir is missing")
        run_dir = "03_实验与结果/results/opt/autotile"
    base = run_dir if os.path.isabs(run_dir) else os.path.join(root, run_dir)
    search = data.get("search", {})
    if search.get("measured") is not False:
        problems.append("search must be explicitly marked measured=false")
    if "NOT" not in str(search.get("cost_model", "")) and "estimate" not in str(search.get("cost_model", "")).lower():
        problems.append("search cost model is not explicitly an estimate")
    if search.get("candidate_count", 0) <= 0:
        problems.append("tiling search has no candidates")
    search_rows = search
    if not search.get("layers") and search.get("archive"):
        search_path = os.path.join(base, search["archive"])
        if not os.path.isfile(search_path):
            problems.append("search archive is missing")
        else:
            if search.get("sha256") != sha256(search_path):
                problems.append("search archive hash mismatch")
            with open(search_path, encoding="utf-8") as handle:
                search_rows = json.load(handle)
    configs = []
    for layer in search_rows.get("layers", []):
        rows = layer.get("candidates", [])
        if not rows:
            problems.append(f"{layer.get('layer')}: empty candidate set")
            continue
        configs.extend(row.get("config", {}) for row in rows)
        if not layer.get("pareto_ids"):
            problems.append(f"{layer.get('layer')}: Pareto front is empty")
        if layer.get("selected_id") not in {row.get("id") for row in rows}:
            problems.append(f"{layer.get('layer')}: selected id is not a candidate")
    if configs:
        if {c.get("packing") for c in configs} != {"pixel_major", "channel_major"}:
            problems.append("search does not cover both spatial/channel loop packings")
        if {c.get("loop_order") for c in configs} != {"k_ic_oc", "oc_k_ic"}:
            problems.append("search does not cover both loop orders")
        if not any(c.get("weight_reuse") for c in configs):
            problems.append("search does not cover weight reuse")
        if not {c.get("output_tail") for c in configs} >= {"vector", "scalar"}:
            problems.append("search does not cover vector/scalar tail groups")
        if not {"nhwc16", "oc4_ic4", "pixels4_channels4"} <= {c.get("lane_pack") for c in configs}:
            problems.append("search does not cover all implemented lane packings")
    for item in data.get("generated_files", []):
        rel = item.get("path")
        if not rel:
            problems.append("generated file record has no path")
            continue
        path = rel if os.path.isabs(rel) else os.path.join(base, rel)
        if not os.path.isfile(path):
            problems.append(f"generated file missing: {rel}")
        elif item.get("sha256") != sha256(path):
            problems.append(f"generated file hash mismatch: {rel}")
    model = data.get("normalized_model", {})
    if model:
        path = model.get("path", "")
        path = path if os.path.isabs(path) else os.path.join(base, path)
        if not os.path.isfile(path) or model.get("sha256") != sha256(path):
            problems.append("normalized model JSON is missing or stale")
    else:
        problems.append("normalized model JSON record is missing")
    for rel in ("generated/autotile_cifar_compare.c", "generated/autotile_kws_bench.c"):
        if not any(item.get("path") == rel for item in data.get("generated_files", [])):
            problems.append(f"required generated bench missing from manifest: {rel}")
    correctness = data.get("correctness", {})
    cifar = correctness.get("cifar", {})
    kws = correctness.get("kws", {})
    if require_sim:
        for tag, row, fields in (
            ("CIFAR", cifar, ("MISMATCH_SCALAR_EPV", "MISMATCH_AUTO_SCALAR", "MISMATCH_AUTO_EPV",
                               "MISMATCH_PY_SCALAR", "MISMATCH_PY_AUTO", "MISMATCH_PY_EPV")),
            ("KWS", kws, ("MISMATCH", "MISMATCH_SCALAR_AUTO", "MISMATCH_PY_SCALAR", "MISMATCH_PY_AUTO")),
        ):
            if row.get("verdict") != "PASS" or row.get("commit_val") != 0:
                problems.append(f"{tag}: simulation verdict/commit is not PASS/0")
            if row.get("samples", 0) <= 0 or row.get("auto_cycles", 0) <= 0:
                problems.append(f"{tag}: sample count or measured auto cycles is invalid")
            for field in fields:
                if row.get(field) != 0:
                    problems.append(f"{tag}: {field}={row.get(field)!r}, bit-exactness was lowered")
            if row.get("auto_cycles", 0) > row.get("total_cycles", 0):
                problems.append(f"{tag}: auto cycles exceed total simulation cycles")
            if row.get("auto_instret", 0) > row.get("total_retired", 0):
                problems.append(f"{tag}: auto instructions exceed total retired")
        if cifar.get("samples") != 24:
            problems.append("CIFAR: expected all 24 exported real test images")
        if kws.get("samples") != 3:
            problems.append("KWS: expected all three callable-interface vectors")
    performance = data.get("performance", {})
    if require_sim and performance.get("basis") != "VERILATOR_CYCLE_MEASURED":
        problems.append("performance is not marked as Verilator-measured")
    tests = data.get("tests", {})
    if tests.get("pytest_returncode") != 0 and not tests.get("skipped"):
        problems.append(f"pytest failed: rc={tests.get('pytest_returncode')}")
    if data.get("gate") != "PASS":
        problems.append("archive gate field is not PASS")
    return problems


def selftest() -> int:
    base = {
        "schema": "epv-autotile-run-v1", "archive_dir": "03_实验与结果/results/opt/autotile",
        "search": {"measured": False, "cost_model": "static estimate NOT cycles", "candidate_count": 2,
                   "layers": [{"layer": "x", "pareto_ids": ["x:0"], "selected_id": "x:0",
                               "candidates": [{"id": "x:0", "config": {"packing": "pixel_major",
                                               "loop_order": "k_ic_oc", "weight_reuse": True,
                                               "output_tail": "vector", "lane_pack": "nhwc16"}}]}]},
        "generated_files": [], "normalized_model": {},
        "correctness": {"cifar": {"verdict": "PASS", "commit_val": 0, "samples": 24,
                                  "auto_cycles": 10, "total_cycles": 20, "auto_instret": 5,
                                  "total_retired": 10},
                        "kws": {"verdict": "PASS", "commit_val": 0, "samples": 3,
                                "auto_cycles": 10, "total_cycles": 20, "auto_instret": 5,
                                "total_retired": 10, "MISMATCH": 0, "MISMATCH_SCALAR_AUTO": 0,
                                "MISMATCH_PY_SCALAR": 0, "MISMATCH_PY_AUTO": 0}},
        "performance": {"basis": "VERILATOR_CYCLE_MEASURED"},
        "tests": {"pytest_returncode": 0}, "gate": "PASS",
    }
    cases = [
        ("search relabelled measured", lambda d: d["search"].update(measured=True), "measured=false"),
        ("bit mismatch hidden", lambda d: d["correctness"]["cifar"].update(MISMATCH_AUTO_EPV=1), "bit-exactness"),
        ("KWS scalar mismatch hidden", lambda d: d["correctness"]["kws"].update(MISMATCH_SCALAR_AUTO=1), "bit-exactness"),
        ("zero samples", lambda d: d["correctness"]["kws"].update(samples=0), "sample count"),
        ("impossible instructions", lambda d: d["correctness"]["kws"].update(auto_instret=99), "exceed total retired"),
        ("estimated cycles called measured", lambda d: d.update(performance={"basis": "COST_MODEL"}), "not marked"),
        ("pytest failure", lambda d: d["tests"].update(pytest_returncode=1), "pytest failed"),
    ]
    bad = 0
    for name, mutate, want in cases:
        row = copy.deepcopy(base)
        mutate(row)
        hit = [p for p in validate_archive(row, require_sim=True) if want in p]
        if not hit:
            bad += 1
            print("AUTOTILE_GATE_SELFTEST_FAIL", name)
        else:
            print("AUTOTILE_GATE_SELFTEST_OK", name, "->", hit[0])
    print(f"AUTOTILE_GATE_SELFTEST cases={len(cases)} failed={bad}")
    return 1 if bad else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", default=os.path.join(ROOT, "03_实验与结果/结构化记录/opt__autotile__run.json"))
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--allow-no-sim", action="store_true")
    parser.add_argument("--pytest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    if not os.path.isfile(args.archive):
        print("AUTOTILE_GATE_FAIL archive missing", args.archive)
        return 2
    with open(args.archive, encoding="utf-8") as handle:
        data = json.load(handle)
    problems = validate_archive(data, ROOT, not args.allow_no_sim)
    if args.pytest and not problems:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "-m", "pytest", os.path.join(ROOT, "02_验证与工具/测试与自检"), "-q"],
                              cwd=ROOT, env=env, capture_output=True, text=True)
        print(proc.stdout)
        if proc.returncode:
            problems.append(f"pytest rc={proc.returncode}")
    print("AUTOTILE_GATE_%s problems=%d" % ("PASS" if not problems else "FAIL", len(problems)))
    for problem in problems:
        print("  PROBLEM:", problem)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
