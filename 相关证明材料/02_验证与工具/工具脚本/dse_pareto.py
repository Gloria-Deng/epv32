#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DSP-neutral DSE 归档汇总与 Pareto 计算。"""
from __future__ import print_function
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class DSEError(ValueError):
    pass


def _median(values):
    return float(statistics.median(values))


def _same_pair(left, right):
    keys = ("source_sha256", "toolchain", "model_sha256",
            "quantization_sha256", "memory_assumption")
    bad = [k for k in keys if left.get(k) != right.get(k)]
    if bad:
        raise DSEError("MIXED-GENERATION " + ",".join(bad))
    if not left.get("source_sha256"):
        raise DSEError("MISSING-SOURCE-HASH")
    if not left.get("toolchain"):
        raise DSEError("MISSING-TOOLCHAIN")


def _resources(seeds):
    if not seeds:
        raise DSEError("NO-SEED")
    names = ("lut", "ff", "dsp", "bram", "io")
    out = {}
    for name in names:
        vals = [s.get("resources", {}).get(name) for s in seeds]
        if any(v is None for v in vals):
            raise DSEError("MISSING-RESOURCE " + name)
        if any(float(v) < 0 for v in vals):
            raise DSEError("NEGATIVE-RESOURCE " + name)
        out[name] = {"median": _median(vals), "min": min(vals), "max": max(vals)}
    return out


def summarize(data):
    arms = data.get("arms")
    if not isinstance(arms, list) or not arms:
        raise DSEError("NO-ARMS")
    base = {k: data.get(k) for k in ("source_sha256", "toolchain", "model_sha256",
                                     "quantization_sha256", "memory_assumption")}
    _same_pair(base, base)
    good, failures = [], []
    seen = set()
    for arm in arms:
        name = arm.get("name")
        if not name or name in seen:
            raise DSEError("BAD-OR-DUPLICATE-ARM " + repr(name))
        seen.add(name)
        _same_pair(base, arm)
        if arm.get("verdict") != "PASS":
            failures.append({"name": name, "verdict": arm.get("verdict"),
                             "reason": arm.get("reason", "未给出失败原因")})
            continue
        cycles = arm.get("cycles")
        if not isinstance(cycles, (int, float)) or cycles <= 0:
            raise DSEError("BAD-CYCLES " + name)
        seeds = arm.get("seeds") or []
        fmax = [s.get("fmax_mhz") for s in seeds]
        if not fmax or any(not isinstance(v, (int, float)) or v <= 0 for v in fmax):
            raise DSEError("BAD-FMAX " + name)
        res = _resources(seeds)
        rec = {
            "name": name,
            "params": arm.get("params") or {},
            "cycles": cycles,
            "instret": arm.get("instret"),
            "macs": arm.get("macs"),
            "cpi": (cycles / arm["instret"]
                    if isinstance(arm.get("instret"), (int, float)) and arm["instret"] > 0 else None),
            "cycles_per_mac": (cycles / arm["macs"]
                               if isinstance(arm.get("macs"), (int, float)) and arm["macs"] > 0 else None),
            "fmax_mhz": {"median": _median(fmax), "min": min(fmax), "max": max(fmax),
                         "samples": len(fmax)},
            "wallclock_us_median": cycles / _median(fmax),
            "wallclock_us_worst": cycles / min(fmax),
            "resources": res,
            "multi_seed": len(fmax) >= 3,
            "energy_mj_per_inference": arm.get("energy_mj_per_inference"),
        }
        if rec["energy_mj_per_inference"] is not None:
            rec["energy_status"] = "measured"
        else:
            rec["energy_status"] = "not_measured"
        good.append(rec)
    if not good:
        raise DSEError("NO-PASSING-ARM")

    def dominates(a, b):
        dims = (("wallclock_us_worst",), ("resources", "lut", "median"),
                ("resources", "dsp", "median"), ("resources", "bram", "median"))
        av, bv = [], []
        for path in dims:
            x, y = a, b
            for key in path:
                x, y = x[key], y[key]
            av.append(float(x)); bv.append(float(y))
        return all(x <= y for x, y in zip(av, bv)) and any(x < y for x, y in zip(av, bv))

    frontier = [a for a in good if not any(dominates(b, a) for b in good if b is not a)]
    frontier.sort(key=lambda a: (a["wallclock_us_worst"],
                                 a["resources"]["lut"]["median"], a["name"]))
    recommended = frontier[0]
    return {
        "schema": "epv32.dse.summary.v1",
        "run_id": data.get("run_id"),
        "same_toolchain": True,
        "same_generation": True,
        "pairing": base,
        "arms_total": len(arms),
        "arms_pass": len(good),
        "arms_failed": len(failures),
        "failures": failures,
        "pareto": frontier,
        "all_passing_arms": good,
        "recommended": recommended["name"],
        "recommendation_basis": "Pareto 前沿内最差 seed 墙钟最小；并列时 LUT 中位数较小",
        "energy_note": "未测能耗保持 null，不得用周期或频率推算能耗",
    }


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def selftest():
    base = {
        "run_id": "fixture",
        "source_sha256": {"epv32_core.v": "a" * 64},
        "toolchain": {"tool": "example", "part": "example", "clock_period_ns": 10},
        "model_sha256": "b" * 64,
        "quantization_sha256": "c" * 64,
        "memory_assumption": "sync_bram_48k",
    }
    def arm(name, cycles, fmax, lut, dsp, bram, verdict="PASS"):
        seeds = [{"seed": i + 1, "fmax_mhz": fmax[i],
                  "resources": {"lut": lut, "ff": 100, "dsp": dsp, "bram": bram, "io": 7}}
                 for i in range(len(fmax))]
        return dict(base, name=name, params={}, verdict=verdict, cycles=cycles,
                    instret=cycles // 2, macs=1000, seeds=seeds,
                    energy_mj_per_inference=None)
    data = dict(base, arms=[
        arm("A16", 1000, [25, 27, 26], 9000, 28, 48),
        arm("S4", 1400, [30, 32, 31], 5000, 7, 48),
        arm("BAD", 900, [40, 41, 42], 1000, 0, 48, verdict="FAIL"),
    ])
    out = summarize(data)
    assert out["arms_pass"] == 2 and out["arms_failed"] == 1
    assert out["pareto"][0]["name"] == "A16"
    assert out["recommended"] == "A16"
    assert all(a["energy_mj_per_inference"] is None for a in out["all_passing_arms"])
    assert out["failures"][0]["name"] == "BAD"

    mixed = json.loads(json.dumps(data))
    mixed["arms"][1]["source_sha256"] = {"epv32_core.v": "d" * 64}
    try:
        summarize(mixed)
    except DSEError as e:
        assert "MIXED-GENERATION" in str(e)
    else:
        raise AssertionError("不同代源码没有判红")

    no_pass = dict(base, arms=[arm("BAD", 1000, [25, 26, 27], 1, 0, 1, verdict="FAIL")])
    try:
        summarize(no_pass)
    except DSEError as e:
        assert "NO-PASSING-ARM" in str(e)
    else:
        raise AssertionError("全失败没有判红")

    one_seed = dict(base, arms=[arm("ONE", 1000, [25], 1, 0, 1)])
    assert summarize(one_seed)["pareto"][0]["multi_seed"] is False
    print("DSE_PARETO_SELFTEST_OK 5/5")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?")
    ap.add_argument("--output")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.input:
        ap.error("需要输入 JSON，或用 --selftest")
    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)
    out = summarize(data)
    if args.output:
        write_json_atomic(args.output, out)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
