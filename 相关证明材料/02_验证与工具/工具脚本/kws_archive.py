#!/usr/bin/env python3
"""Archive the KWS smoke benchmark; null means unmeasured, never zero."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic

SIM = ROOT / "03_实验与结果/results" / "sim" / "kws_bench_kws.json"
OUT = ROOT / "03_实验与结果/results" / "bench" / "kws"
BENCH = OUT / "benchmark.json"
LAYERS = ["conv1", "dw1", "pw1", "dw2", "pw2", "pool", "logits"]
SCALARS = ["NSAMP", "MACS", "WEIGHT_BYTES", "TOP1_REF", "TOP1_EPV", "TARGET_N",
           "TARGET_MISS_REF", "TARGET_MISS_EPV", "NON_TARGET_N",
           "NON_TARGET_FALSE_REF", "NON_TARGET_FALSE_EPV", "ARGMAX_AGREE",
           "LAYER_MISMATCH", "EXPECTED_MISMATCH"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_uart(text):
    kv = {}
    for key in SCALARS:
        m = re.search(r"(?m)^%s (\d+)$" % key, text)
        if not m:
            raise SystemExit("MISSING_FIELD " + key)
        kv[key.lower()] = int(m.group(1))
    rows = []
    for m in re.finditer(r"(?m)^LAYER_SUM (\d+) (\w+) (-?\d+) (-?\d+) bad=(\d+)$", text):
        s, name, ar, be, bad = m.groups()
        rows.append({"sample": int(s), "layer": name, "ref_bytesum": int(ar),
                     "epv_bytesum": int(be), "mismatch": int(bad)})
    samples = []
    for m in re.finditer(r"(?m)^SAMPLE (\d+) label=(\d+) ref=(\d+) epv=(\d+) logitsum=(-?\d+)$", text):
        s, label, ar, ae, ls = m.groups()
        samples.append({"sample": int(s), "label": int(label), "ref_pred": int(ar),
                        "epv_pred": int(ae), "ref_logitsum": int(ls)})
    cycles = {arm: [] for arm in ("ref", "epv")}
    inst = {arm: [] for arm in ("ref", "epv")}
    for arm in ("REF", "EPV"):
        for i in range(7):
            m = re.search(r"(?m)^%s_CYC_%d (\d+)$" % (arm, i), text)
            if not m:
                raise SystemExit("MISSING_FIELD %s_CYC_%d" % (arm, i))
            cycles[arm.lower()].append(int(m.group(1)))
    for arm in ("REF", "EPV"):
        for i in range(7):
            m = re.search(r"(?m)^%s_INST_%d (\d+)$" % (arm, i), text)
            if not m:
                raise SystemExit("MISSING_FIELD %s_INST_%d" % (arm, i))
            inst[arm.lower()].append(int(m.group(1)))
    if "KWS_BENCH_DONE" not in text:
        raise SystemExit("NO_DONE_MARKER")
    kv["layer_rows"] = rows
    kv["samples"] = samples
    kv["ref_cycles_by_layer"], kv["epv_cycles_by_layer"] = cycles["ref"], cycles["epv"]
    kv["ref_instret_by_layer"], kv["epv_instret_by_layer"] = inst["ref"], inst["epv"]
    return kv


def layer_records():
    records = {}
    with np.load(OUT / "layer_outputs.npz", allow_pickle=False) as z:
        for name in LAYERS:
            a = np.asarray(z[name], dtype=np.int8)
            sums = a.astype(np.int64).sum(axis=tuple(range(1, a.ndim))).tolist()
            records[name] = {"shape": list(a.shape), "dtype": "int8",
                             "sha256": hashlib.sha256(a.tobytes(order="C")).hexdigest(),
                             "bytesums": sums, "sample0_first16": a[0].reshape(-1)[:16].tolist()}
    return records


def problems(a):
    p = []
    n = a.get("nsamp", 0)
    if n <= 0:
        p.append("sample denominator is zero")
    if a.get("macs", 0) <= 0:
        p.append("MAC denominator is zero")
    if a.get("verdict") != "PASS":
        p.append("simulation verdict is not PASS")
    if a.get("layer_mismatch", -1) != 0 or a.get("expected_mismatch", -1) != 0:
        p.append("layer/logit outputs are not bit-exact")
    if a.get("argmax_agree") != n:
        p.append("argmax agreement does not cover every sample")
    if len(a.get("layer_rows", [])) != n * len(LAYERS):
        p.append("per-layer output row count is incomplete")
    rc = sum(a.get("ref_cycles_by_layer", []))
    ec = sum(a.get("epv_cycles_by_layer", []))
    if rc <= 0 or ec <= 0:
        p.append("cycle totals are not positive")
    if ec and abs(a.get("speedup", -1) - rc / ec) > 0.001:
        p.append("speedup disagrees with layer-cycle sum")
    if a.get("top1_ref_in_sim") is None or not (0 <= a["top1_ref_in_sim"] <= n):
        p.append("small-sample Top-1 hit count is invalid")
    if a.get("false_alarm_rate") is not None:
        p.append("acoustic false-alarm rate must be null without negative audio")
    if a.get("full_test_top1") is not None:
        p.append("full-test Top-1 must be null because full evaluation was not run")
    if not a.get("replay", {}).get("firmware_compile_verified"):
        p.append("replay firmware compile evidence is missing")
    if not a.get("replay", {}).get("host_dry_run_verified"):
        p.append("host replay dry-run evidence is missing")
    if a.get("autotile_gate") != "PASS":
        p.append("AutoTile JSON/ABI check is not PASS")
    if not a.get("source_generation_match"):
        p.append("simulation sources and current generated sources are not the same generation")
    if a.get("epv_instret", 0) > a.get("total_retired", 0):
        p.append("EPV retired count exceeds total retired count")
    if rc + ec > a.get("total_cycles", 0):
        p.append("timed arms exceed total simulation cycles")
    return p


def ver(exe, *args):
    try:
        p = subprocess.run([exe] + list(args), capture_output=True, timeout=30)
        return p.stdout.decode("utf-8", "replace").splitlines()[0]
    except Exception as e:
        return "UNREADABLE: %r" % e


def build():
    r = json.loads(SIM.read_text(encoding="utf-8"))
    kv = parse_uart(r["uart"].replace("\r", ""))
    recs = layer_records()
    for row in kv["layer_rows"]:
        want = recs[row["layer"]]["bytesums"][row["sample"]]
        if row["ref_bytesum"] != want or row["epv_bytesum"] != want:
            raise SystemExit("NPZ_UART_LAYER_SUM_MISMATCH %s" % row)
    rc = sum(kv["ref_cycles_by_layer"])
    ec = sum(kv["epv_cycles_by_layer"])
    ri = sum(kv["ref_instret_by_layer"])
    ei = sum(kv["epv_instret_by_layer"])
    n = kv["nsamp"]
    card = json.loads((OUT / "model_card.json").read_text(encoding="utf-8"))
    smoke = json.loads((OUT / "smoke_metrics.json").read_text(encoding="utf-8"))
    autotile_check = json.loads((OUT / "autotile_check.json").read_text(encoding="utf-8"))
    replay_elf = ROOT / "build" / "elf" / "kws_replay.elf"
    replay_frame = OUT / "replay_frame.bin"
    replay_meta = OUT / "replay_frame.json"
    replay = {
        "firmware": "01_设计源码/语音程序/kws_replay.c", "host": "02_验证与工具/工具脚本/kws_replay.py",
        "firmware_compile_verified": replay_elf.is_file(),
        "elf_bytes": replay_elf.stat().st_size if replay_elf.is_file() else None,
        "elf_sha256": sha256(replay_elf) if replay_elf.is_file() else None,
        "host_dry_run_verified": replay_frame.is_file() and replay_meta.is_file(),
        "frame_bytes": replay_frame.stat().st_size if replay_frame.is_file() else None,
        "frame_sha256": sha256(replay_frame) if replay_frame.is_file() else None,
        "uart_hardware_tested": False, "led_hardware_tested": False,
        "led_scheme": "external USB-UART DTR/RTS adapter; EPV32 has no GPIO/LED register",
        "microphone": False,
    }
    source_generation_match = all(
        r.get("src_sha256", {}).get(name) == sha256(ROOT / "01_设计源码/sw" / "kws" / name)
        for name in ("kws_int8.c", "kws_runtime.c", "kws_bench.c"))
    a = {
        "schema": "epv32.kws.benchmark.v1", "benchmark": "KWS 1D DS-CNN INT8, 16 public WAV functional smoke",
        "run_archive": SIM.relative_to(ROOT).as_posix(), "verdict": r.get("verdict"),
        "nsamp": n, "macs": kv["macs"], "weight_bytes": kv["weight_bytes"],
        "parameters": card["parameters"], "weights_bin_bytes": (OUT / "weights.bin").stat().st_size,
        "samples_bin_bytes": (OUT / "samples.bin").stat().st_size,
        "elf_bytes": (ROOT / "build" / "elf" / "kws_bench.elf").stat().st_size,
        "image_bytes": r.get("size_bytes"),
        "ref_cycles_by_layer": kv["ref_cycles_by_layer"],
        "epv_cycles_by_layer": kv["epv_cycles_by_layer"],
        "ref_cycles": rc, "epv_cycles": ec,
        "ref_cycles_per_sample": rc / n, "epv_cycles_per_sample": ec / n,
        "ref_instret_by_layer": kv["ref_instret_by_layer"],
        "epv_instret_by_layer": kv["epv_instret_by_layer"],
        "ref_instret": ri, "epv_instret": ei,
        "speedup": round(rc / ec, 3), "cycles_per_mac_ref": rc / kv["macs"],
        "cycles_per_mac_epv": ec / kv["macs"],
        "latency_ms": None, "latency_reason": "this archive records simulation cycles; see the PYNQ WAV run for on-board timing",
        "layer_outputs_file": "03_实验与结果/模型与权重/kws__layer_outputs.npz",
        "layer_outputs_sha256": sha256(OUT / "layer_outputs.npz"), "layer_outputs": recs,
        "layer_rows": kv["layer_rows"], "samples": kv["samples"],
        "bit_exact_ref_vs_epv": kv["layer_mismatch"] == 0,
        "bit_exact_vs_python": kv["expected_mismatch"] == 0,
        "layer_mismatch": kv["layer_mismatch"], "expected_mismatch": kv["expected_mismatch"],
        "argmax_agree": kv["argmax_agree"],
        "top1_ref_in_sim": kv["top1_ref"], "top1_epv_in_sim": kv["top1_epv"],
        "top1_small_sample": smoke["top1_small_sample"],
        "target_samples": kv["target_n"], "misses_ref": kv["target_miss_ref"],
        "misses_epv": kv["target_miss_epv"], "miss_rate": smoke["miss_rate"],
        "non_target_command_samples": kv["non_target_n"],
        "non_target_command_false_triggers_ref": kv["non_target_false_ref"],
        "non_target_command_false_triggers_epv": kv["non_target_false_epv"],
        "non_target_command_false_trigger_rate": smoke["non_target_command_false_trigger_rate"],
        "false_alarm_rate": None, "false_alarm_rate_reason": smoke["false_alarm_rate_reason"],
        "full_test_top1": None, "full_training_done": False, "full_evaluation_done": False,
        "replay": replay, "autotile_gate": autotile_check.get("gate"),
        "source_generation_match": source_generation_match,
        "autotile_check": "03_实验与结果/结构化记录/kws__autotile_check.json",
        "vmac_probe": "03_实验与结果/结构化记录/kws__vmac_accumulator_probe.json",
        "total_cycles": r.get("cycles"), "total_retired": r.get("retired"),
        "epv_instret": ei, "wall_s": r.get("wall_s"),
        "toolchain": {"simulator": ver(str((lambda tc: (tc / "verilator_bin.exe") if tc else Path("verilator_bin"))(__import__("sys").path.insert(0, str(ROOT / "02_验证与工具/流程脚本")) or __import__("toolchain_env").find_toolchain_dir())), "--version"),
                      "cc": ver(str(__import__("toolchain_env").find_tool("riscv64-unknown-elf-gcc") or "riscv64-unknown-elf-gcc"), "--version"),
                      "march": "rv32im_zicsr_zifencei", "mabi": "ilp32", "opt": "-O2 -nostdlib -lgcc"},
        "provenance": {p.relative_to(ROOT).as_posix(): sha256(p) for p in [
            OUT / "weights.bin", OUT / "quant.json", OUT / "samples.bin", OUT / "autotile.json",
            OUT / "samples" / "manifest.json", OUT / "vmac_accumulator_probe.json",
            ROOT / "01_设计源码/sw" / "kws" / "kws_runtime.c",
            ROOT / "01_设计源码/sw" / "kws" / "kws_bench.c", ROOT / "01_设计源码/sw" / "kws" / "kws_int8.c",
            ROOT / "02_验证与工具/工具脚本" / "kws_data.py", ROOT / "02_验证与工具/工具脚本" / "kws_model.py",
            ROOT / "02_验证与工具/工具脚本" / "train_kws.py", ROOT / "02_验证与工具/工具脚本" / "kws_replay.py",
            ROOT / "02_验证与工具/工具脚本" / "kws_autotile_check.py"]},
        "rtl_sha256": r.get("rtl_sha256"), "sim_sha256": r.get("sim_sha256"),
        "caveats": card["limitations"],
    }
    pr = problems(a)
    a["gate_problems"] = pr
    a["gate"] = "PASS" if not pr else "FAIL"
    write_json_atomic(str(BENCH), a)
    card["benchmark"] = {k: a[k] for k in ["gate", "nsamp", "ref_cycles", "epv_cycles", "speedup",
                                           "bit_exact_ref_vs_epv", "top1_small_sample", "miss_rate",
                                           "non_target_command_false_trigger_rate", "false_alarm_rate",
                                           "full_test_top1", "latency_ms"]}
    card["artifacts"]["03_实验与结果/结构化记录/kws__benchmark.json"] = {"bytes": BENCH.stat().st_size,
                                                              "sha256": sha256(BENCH)}
    card["artifacts"]["03_实验与结果/结构化记录/kws__autotile_check.json"] = {
        "bytes": (OUT / "autotile_check.json").stat().st_size,
        "sha256": sha256(OUT / "autotile_check.json")}
    card["artifacts"]["03_实验与结果/结构化记录/kws__vmac_accumulator_probe.json"] = {
        "bytes": (OUT / "vmac_accumulator_probe.json").stat().st_size,
        "sha256": sha256(OUT / "vmac_accumulator_probe.json")}
    write_json_atomic(str(OUT / "model_card.json"), card)
    report = """# EPV32 KWS 可交付报告

来源：Speech Commands v0.02（Pete Warden/Google Brain），CC BY 4.0；官方划分由 validation_list/testing_list 确定。本机仅从官方 mini ZIP 按 Range 取 16 个 WAV，非官方划分。
URL：https://arxiv.org/abs/1804.03209 ；https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz ；https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip ；https://creativecommons.org/licenses/by/4.0/

文件：tools/{{kws_data,kws_model,train_kws,kws_replay,kws_autotile_check,kws_archive}}.py、sw/kws/、results/bench/kws/（INT8 weights/scale/shift/multiplier、样本、逐层输出、AutoTile JSON、模型卡、benchmark）。
复跑仿真用 `python flow/run_kws.py --max-cyc 50000000`。生成报告用 `python tools/kws_archive.py`。训练与完整评测入口见 `02_验证与工具/工具脚本/train_kws.py`。

仿真中 16 条录音的标量 C 与 EPV 输出逐层一致，合计从 {rc:,} 降到 {ec:,} 周期，提速 {sp:.3f} 倍。INT8 权重占 {wb} 字节。该组未训练权重识别正确 {hits}/16 条，用于数值比较。

PYNQ-Z2 的 WAV 重放与分段计时见[板卡使用说明](../../flow/pynq_z2/README.md)。全测试集准确率由训练后的权重评测，长时连续音频另外测量误触发和漏检。

复核原 VMAC4 算例后，第 0 组的两次部分和为 10 和 232，正确结果为 242。同步片上存储仿真读回四组结果 242、178、178、242，与标量计算一致。[复核结果](../bench/kws/vmac4_reference_check.txt)
""".format(rc=rc, ec=ec, sp=rc / ec, wb=kv["weight_bytes"], hits=kv["top1_ref"])
    report_path = ROOT / "03_实验与结果/results" / "opt" / "kws_report.md"
    report_path.write_text(report, encoding="utf-8")
    print("KWS_ARCHIVE_%s speedup=%.3fx ref_cycles=%d epv_cycles=%d top1=%d/%d far=null" %
          (a["gate"], a["speedup"], rc, ec, kv["top1_ref"], n))
    for x in pr:
        print("  PROBLEM:", x)
    print("WROTE", BENCH.relative_to(ROOT).as_posix())
    return 0 if not pr else 1


def selftest():
    base = {"nsamp": 16, "macs": 707584, "verdict": "PASS", "layer_mismatch": 0,
            "expected_mismatch": 0, "argmax_agree": 16, "layer_rows": [0] * 112,
            "ref_cycles_by_layer": [10] * 7, "epv_cycles_by_layer": [5] * 7,
            "speedup": 2.0, "top1_ref_in_sim": 2, "false_alarm_rate": None,
            "full_test_top1": None, "epv_instret": 100, "total_retired": 1000,
            "total_cycles": 1000, "replay": {"firmware_compile_verified": True,
                                             "host_dry_run_verified": True},
            "autotile_gate": "PASS", "source_generation_match": True}
    cases = [("clean", {}, []),
             ("layer mismatch", {"layer_mismatch": 1}, ["bit-exact"]),
             ("argmax gap", {"argmax_agree": 15}, ["argmax"]),
             ("speedup forged", {"speedup": 9.0}, ["speedup"]),
             ("FAR fabricated", {"false_alarm_rate": 0.0}, ["false-alarm"]),
             ("full Top-1 fabricated", {"full_test_top1": 0.9}, ["full-test"]),
             ("retired overflow", {"epv_instret": 1001}, ["retired"]),
             ("timing overflow", {"total_cycles": 100}, ["timed arms"])]
    bad = 0
    for tag, patch, want in cases:
        d = dict(base); d.update(patch)
        pr = problems(d)
        if tag == "clean":
            ok = not pr
        else:
            ok = any(any(w in x for w in want) for x in pr)
        print("KWS_ARCHIVE_SELFTEST_%s %s" % ("OK" if ok else "FAIL", tag))
        bad += not ok
    print("KWS_ARCHIVE_SELFTEST_%s cases=%d injections=%d bad=%d" %
          ("OK" if not bad else "FAIL", len(cases), len(cases) - 1, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else build())
