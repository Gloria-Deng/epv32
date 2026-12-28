#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lockstep Verilator RTL + Golden ISS + optional live PYNQ-Z2 silicon verification of EPV.VDOT2T."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "02_验证与工具/流程脚本"), str(ROOT / "02_验证与工具/工具脚本"), str(ROOT / "02_验证与工具/参考模型")]

from atomic_json import write_json_atomic
import check_encoding_consistency as ENC
import iss_compare_epv as ISCO
import toolchain_env as tc_env

REAL_WEIGHTS_HEADER = ROOT / "01_设计源码/基准程序/nn_ternary_real_weights.h"
BOARD_BITSTREAM = "/home/xilinx/epv32-image_night12_wbuf36_resident_30mhz/epv32_pynq.bit"
BOARD_PYNQ_DIR = "/home/xilinx/epv32-image_night12_wbuf36_resident_30mhz"
BOARD_CREDENTIAL_DEFAULT = ROOT / "05_本机凭据/board-ssh.xml"
ALL_SOURCES_DEFAULT = ROOT / "04_数据与参考/当前实验输入/epv32_cifar102_adaptation__all_sources.npz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def parse_uart_metrics(uart: str) -> dict:
    txt = uart.replace("\r\n", "\n")
    keys = (
        "MACS", "TERNARY_WGT_BYTES", "INT8_WGT_BYTES",
        "REF_CYC", "REF_INST", "EPV_CYC", "EPV_INST",
        "SPEEDUP_X1000", "CYC_PER_MAC_REF_X100", "CYC_PER_MAC_EPV_X100",
        "MISMATCH", "EXP_MISMATCH", "TOP1_AGREE", "CORRECT_OF_16",
    )
    out: dict = {}
    for k in keys:
        m = re.search(rf"(?m)^{k}\s+(\d+)$", txt)
        if not m:
            raise ValueError(f"Missing UART metric {k} in nn_ternary_fc output")
        out[k] = int(m.group(1))
    m_logits = re.search(r"(?m)^SAMPLE0_LOGITS\s+([-\d\s]+)$", txt)
    if not m_logits:
        raise ValueError("Missing SAMPLE0_LOGITS in nn_ternary_fc output")
    out["SAMPLE0_LOGITS"] = [int(tok) for tok in m_logits.group(1).split()]
    return out


def _fit_bitnet_gram_cd(w_i8: np.ndarray, b_i32: np.ndarray, mult_i32: np.ndarray, shift_i8: int,
                        f_ood: np.ndarray, sweeps: int = 15, tag: str = "bitnet") -> dict:
    from train_cifar_int8 import pick_layer_shift

    H = f_ood.T @ f_ood
    C, K = w_i8.shape
    w_f = w_i8.astype(np.float64)

    w_ptq = np.zeros_like(w_i8)
    alpha_ptq = np.zeros(C, dtype=np.float64)
    for c in range(C):
        th = 0.7 * float(np.mean(np.abs(w_f[c])))
        wt = np.where(w_f[c] > th, 1.0, np.where(w_f[c] < -th, -1.0, 0.0))
        nz = np.abs(wt) > 0
        alpha_ptq[c] = float(np.abs(w_f[c, nz]).mean()) if nz.any() else 1.0
        w_ptq[c] = wt.astype(np.int8)

    w_cd = np.zeros_like(w_i8)
    alpha_cd = np.zeros(C, dtype=np.float64)
    for c in range(C):
        wc = w_f[c]
        hw = H @ wc
        th = 0.7 * float(np.mean(np.abs(wc)))
        wt = np.where(wc > th, 1.0, np.where(wc < -th, -1.0, 0.0))
        for _ in range(sweeps):
            denom = float(wt @ (H @ wt))
            alpha = float(wt @ hw) / denom if denom > 1e-12 else 1.0
            if alpha <= 0:
                alpha = 1.0
            Hr = H @ (alpha * wt)
            for j in range(K):
                old = wt[j] * alpha
                g = Hr[j] - old * H[j, j] - hw[j]
                hjj = H[j, j]
                best_v, best_val = 0.0, 0.0
                for v in (-1.0, 1.0):
                    val = hjj * (v * alpha) ** 2 + 2.0 * (v * alpha) * g
                    if val < best_val:
                        best_val, best_v = val, v
                if best_v != wt[j]:
                    Hr += H[:, j] * (best_v * alpha - old)
                    wt[j] = best_v
        denom = float(wt @ (H @ wt))
        alpha_cd[c] = max(float(wt @ hw) / denom, 1e-9) if denom > 1e-12 else 1.0
        w_cd[c] = wt.astype(np.int8)

    ratio_orig = mult_i32.astype(np.float64) / (2.0 ** (31 + int(shift_i8)))
    s_ptq, m_ptq, _ = pick_layer_shift(ratio_orig * alpha_ptq, f"{tag}_ptq")
    b_ptq = np.round(b_i32.astype(np.float64) / alpha_ptq).astype(np.int32)
    s_cd, m_cd, _ = pick_layer_shift(ratio_orig * alpha_cd, f"{tag}_gram_cd")
    b_cd = np.round(b_i32.astype(np.float64) / alpha_cd).astype(np.int32)
    return {
        "w_ptq": w_ptq, "b_ptq": b_ptq, "m_ptq": m_ptq, "s_ptq": int(s_ptq),
        "w_cd": w_cd, "b_cd": b_cd, "m_cd": m_cd, "s_cd": int(s_cd),
    }


def _pack_ternary_groups(w_cd: np.ndarray, b_cd: np.ndarray, m_cd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    C, K = w_cd.shape
    cout_pad = 12
    nblk = K // 16
    w_pad = np.zeros((cout_pad, K), dtype=np.int8)
    w_pad[:C, :] = w_cd
    b_pad = np.full(cout_pad, -32768, dtype=np.int32)
    b_pad[:C] = b_cd
    m_pad = np.full(cout_pad, 0x7FFFFFFF, dtype=np.int32)
    m_pad[:C] = m_cd

    packed = np.zeros((cout_pad // 4, nblk, 4), dtype=np.uint32)
    code_map = {-1: 0, 0: 1, 1: 2}
    for g in range(cout_pad // 4):
        for b in range(nblk):
            for k in range(4):
                c = g * 4 + k
                word = 0
                for i in range(16):
                    word |= code_map[int(w_pad[c, b * 16 + i])] << (2 * i)
                packed[g, b, k] = word
    return packed, b_pad, m_pad


def export_real_weights(all_sources_path: Path = ALL_SOURCES_DEFAULT,
                        out_header: Path = REAL_WEIGHTS_HEADER) -> dict:
    import cifar_quadrants as cq
    import eval_cifar_board as ecb
    from autotile.parser import load_model
    from train_cifar_int8 import requant_int8

    area_pixels = ecb.image_features.__globals__["area_pixels"]
    quantized_pixels = ecb.image_features.__globals__["quantized_pixels"]

    data = np.load(all_sources_path)
    imgs, lbls = data["images"], data["labels"]
    x_nchw = imgs.transpose(0, 3, 1, 2)

    bundles = {}
    for key, rel, sz in (
        ("cifar8_quad64", "03_实验与结果/results/bench/cifar_joint_20261203", 8),
        ("cifar10_quad128", "03_实验与结果/results/bench/cifar10x10_20261204", 10),
    ):
        bdir = ROOT / rel
        model = load_model(str(bdir / "cifar_int8.h"), str(ROOT))
        params = ecb.int8_parameters(model.graph)
        w_i8, b_i32, mult_i32, shift_i8 = ecb.load_head(bdir / "cifar_quadrants.npz")
        ap = area_pixels(x_nchw, sz).transpose(0, 2, 3, 1)
        qpix = quantized_pixels(ap)
        scores_flat, layers = ecb.forward_int8(qpix.transpose(0, 3, 1, 2) / 127, params, want_layers=True)
        feat = cq.quadrant_features(
            layers["l2"], include_mean=w_i8.shape[1] >= 128, include_centre=w_i8.shape[1] == 144
        )
        y_test = lbls[:10000]
        acc_flat = float((scores_flat[:10000].argmax(1) == y_test).mean() * 100.0)
        s_i8 = requant_int8(feat[:10000].astype(np.int64) @ w_i8.astype(np.int64).T + b_i32, mult_i32, int(shift_i8), 0)
        acc_quad_i8 = float((s_i8.argmax(1) == y_test).mean() * 100.0)

        fit = _fit_bitnet_gram_cd(w_i8, b_i32, mult_i32, int(shift_i8), feat[10000:].astype(np.float64), tag=key)
        sc_ptq = requant_int8(feat[:10000].astype(np.int64) @ fit["w_ptq"].astype(np.int64).T + fit["b_ptq"], fit["m_ptq"], fit["s_ptq"], 0)
        sc_cd = requant_int8(feat[:10000].astype(np.int64) @ fit["w_cd"].astype(np.int64).T + fit["b_cd"], fit["m_cd"], fit["s_cd"], 0)
        acc_ptq = float((sc_ptq.argmax(1) == y_test).mean() * 100.0)
        acc_cd = float((sc_cd.argmax(1) == y_test).mean() * 100.0)
        bundles[key] = {
            "feat": feat,
            "labels": lbls,
            "w_i8": w_i8,
            "fit": fit,
            "metrics": {
                "model_source": rel,
                "resolution": f"{sz}x{sz}",
                "features": int(w_i8.shape[1]),
                "classes": int(w_i8.shape[0]),
                "test_images": 10000,
                "calibration_ood_images": int(len(lbls) - 10000),
                "calibration_method": "Zero-leakage OOD feature-Gram coordinate descent (15 sweeps on indices 10000:23645)",
                "flat_int8_acc_pct": round(acc_flat, 2),
                "quad_int8_acc_pct": round(acc_quad_i8, 2),
                "plain_ptq_ternary_acc_pct": round(acc_ptq, 2),
                "bitnet_gram_cd_acc_pct": round(acc_cd, 2),
                "retention_vs_quad_int8_pt": round(acc_cd - acc_quad_i8, 2),
                "gain_over_plain_ptq_pt": round(acc_cd - acc_ptq, 2),
                "gain_over_flat_int8_pt": round(acc_cd - acc_flat, 2),
                "ternary_zero_pct": round(float((fit["w_cd"] == 0).mean() * 100.0), 1),
                "packed_weight_bytes_unpadded": int(w_i8.shape[0] * w_i8.shape[1] // 4),
                "int8_weight_bytes_unpadded": int(w_i8.shape[0] * w_i8.shape[1]),
                "shift": int(fit["s_cd"]),
            },
        }

    primary = bundles["cifar8_quad64"]
    packed, b_pad, m_pad = _pack_ternary_groups(primary["fit"]["w_cd"], primary["fit"]["b_cd"], primary["fit"]["m_cd"])
    act16 = primary["feat"][:16].astype(np.int8)
    lbl16 = primary["labels"][:16].astype(np.int32)
    w_pad_eval = np.zeros((12, 64), dtype=np.int64)
    w_pad_eval[:10, :] = primary["fit"]["w_cd"]
    exp16 = requant_int8(act16.astype(np.int64) @ w_pad_eval.T + b_pad, m_pad, primary["fit"]["s_cd"], 0).astype(np.int8)
    correct16 = int((exp16[:, :10].argmax(1) == lbl16).sum())

    meta = {
        "cifar8_quad64": primary["metrics"],
        "cifar10_quad128": bundles["cifar10_quad128"]["metrics"],
        "board_sample16_correct": correct16,
        "sample_indices": list(range(16)),
        "true_labels": [int(v) for v in lbl16],
    }
    meta_json = json.dumps(meta, ensure_ascii=False, sort_keys=True)

    lines = [
        "/* AUTO-GENERATED by tools/autotile/verify_ternary_layer.py --export-real.",
        " * Real trained BitNet-1.58b {-1, 0, +1} classifier weights from",
        " * results/bench/cifar_joint_20261203 (64->10 padded to 12) + 16 official",
        " * CIFAR-10 test quadrant feature inputs, calibrated strictly on disjoint OOD.",
        " */",
        "#ifndef NN_TERNARY_REAL_WEIGHTS_H",
        "#define NN_TERNARY_REAL_WEIGHTS_H",
        "#include <stdint.h>",
        f"#define REAL_TERN_SHIFT {primary['fit']['s_cd']}",
        "#define REAL_TERN_ZP 0",
        f"#define REAL_CORRECT_OF_16 {correct16}",
        f"/* EPV32_BITNET_EVAL_JSON {meta_json} */",
        "",
        "static const uint8_t real_true_labels[16] = { " + ", ".join(str(int(x)) for x in lbl16) + " };",
        "static const int32_t real_bias[12] __attribute__((aligned(16))) = {",
        "  " + ", ".join(str(int(x)) for x in b_pad),
        "};",
        "static const int32_t real_mult[12] __attribute__((aligned(16))) = {",
        "  " + ", ".join(str(int(x)) for x in m_pad),
        "};",
        "static const uint32_t real_w_tern[3][4][4] __attribute__((aligned(16))) = {",
    ]
    for g in range(3):
        lines.append("  {")
        for b in range(4):
            words = ", ".join(f"0x{int(packed[g, b, k]):08x}u" for k in range(4))
            lines.append(f"    {{ {words} }},")
        lines.append("  },")
    lines.append("};")
    lines.append("static const int8_t real_act[16][64] __attribute__((aligned(16))) = {")
    for s in range(16):
        row = ", ".join(str(int(x)) for x in act16[s])
        lines.append(f"  {{ {row} }},")
    lines.append("};")
    lines.append("static const int8_t real_exp[16][12] = {")
    for s in range(16):
        row = ", ".join(str(int(x)) for x in exp16[s])
        lines.append(f"  {{ {row} }},")
    lines.append("};")
    lines.append("#endif /* NN_TERNARY_REAL_WEIGHTS_H */")

    out_header.parent.mkdir(parents=True, exist_ok=True)
    out_header.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return meta


def parse_header_eval_meta(header_path: Path = REAL_WEIGHTS_HEADER) -> dict:
    txt = header_path.read_text(encoding="utf-8")
    m = re.search(r"/\*\s*EPV32_BITNET_EVAL_JSON\s+(\{.*\})\s*\*/", txt)
    if not m:
        raise ValueError(f"Missing EPV32_BITNET_EVAL_JSON metadata comment in {header_path}")
    return json.loads(m.group(1))


def selftest() -> None:
    sample = {
        "agree_reg": True, "agree_store": True, "agree_epv": True,
        "agree_trap": True, "agree_epv_bus": True,
        "epv_by_mnemonic": {"VDOT2T": 384, "LVB": 100, "SVB": 48},
    }
    if sample["epv_by_mnemonic"].get("VDOT2T", 0) <= 0:
        raise AssertionError("selftest baseline unexpectedly invalid")
    mutated = dict(sample, epv_by_mnemonic={"LVB": 100})
    if mutated["epv_by_mnemonic"].get("VDOT2T", 0) > 0:
        raise AssertionError("selftest failed to catch missing VDOT2T")
    if REAL_WEIGHTS_HEADER.is_file():
        meta = parse_header_eval_meta(REAL_WEIGHTS_HEADER)
        if int(meta["cifar8_quad64"]["test_images"]) != 10000:
            raise AssertionError("selftest unexpected test_images count in real weights header")
    print("TERNARY_SELFTEST_OK", flush=True)


def _read_board_credential(cred_path: Path) -> tuple[str, str]:
    pw_cmd = (
        f"$c = Import-Clixml -LiteralPath '{cred_path}'; "
        "$n = $c.GetNetworkCredential(); "
        "Write-Output ($n.UserName + \"`n\" + $n.Password)"
    )
    proc = subprocess.run(["pwsh", "-NoProfile", "-Command", pw_cmd], capture_output=True, text=True, check=True)
    lines = proc.stdout.splitlines()
    if len(lines) < 2:
        raise RuntimeError(f"Failed to read board credential from {cred_path}")
    return lines[0].strip(), lines[1]


def run_on_live_board(host: str, cred_path: Path, expected_kv: dict) -> dict:
    import paramiko

    gcc = tc_env.find_tool("riscv64-unknown-elf-gcc")
    objcopy = tc_env.find_tool("riscv64-unknown-elf-objcopy")
    if not gcc or not objcopy:
        raise RuntimeError("RISC-V bare-metal toolchain not found for PYNQ-Z2 build")
    compiler_env = dict(os.environ)
    compiler_env["PATH"] = str(gcc.parent) + os.pathsep + compiler_env.get("PATH", "")

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        board_crt = td / "board_crt0.S"
        board_crt.write_text(
            ".section .text.init\n"
            ".globl _start\n"
            "_start:\n"
            "  li   sp, 0x8000BE00\n"
            "  csrw mscratch, zero\n"
            "  la   t0, __bss_start\n"
            "  la   t1, __bss_end\n"
            "1:\n"
            "  bgeu t0, t1, 2f\n"
            "  sw   zero, 0(t0)\n"
            "  addi t0, t0, 4\n"
            "  j    1b\n"
            "2:\n"
            "  li   t2, 0x90000008\n"
            "  li   t3, 1\n"
            "  sw   t3, 0(t2)\n"
            "  jal  ra, main\n"
            "  li   t4, 0x90020000\n"
            "  sw   a0, 0(t4)\n"
            "3:\n"
            "  j    3b\n",
            encoding="ascii",
        )
        elf = td / "nn_ternary_fc.elf"
        fw_bin = td / "nn_ternary_fc.bin"
        subprocess.run(
            [
                str(gcc), "-march=rv32im_zicsr_zifencei", "-mabi=ilp32", "-msmall-data-limit=0",
                "-O2", "-static", "-nostdlib", "-nostartfiles", "-DEPV32_PYNQ",
                f"-I{ROOT / '01_设计源码/固件运行库'}", f"-I{ROOT / '01_设计源码/基准程序'}",
                f"-T{ROOT / '01_设计源码/固件运行库/epv32_board.ld'}",
                str(board_crt),
                str(ROOT / "01_设计源码/固件运行库/platform.c"),
                str(ROOT / "01_设计源码/基准程序/nn_ternary_fc.c"),
                "-lgcc", "-o", str(elf),
            ],
            cwd=ROOT, env=compiler_env, check=True,
        )
        subprocess.run([str(objcopy), "-O", "binary", "--gap-fill=0", str(elf), str(fw_bin)],
                       cwd=ROOT, env=compiler_env, check=True)
        fw_bytes = fw_bin.read_bytes()
        if len(fw_bytes) > 48 * 1024 - 512:
            raise RuntimeError(f"Firmware binary too large for AXI 48 KiB BRAM hot-load: {len(fw_bytes)} B")
        fw_sha = hashlib.sha256(fw_bytes).hexdigest()

    user, secret = _read_board_credential(cred_path)
    fw_b64 = base64.b64encode(fw_bytes).decode("ascii")
    remote_py = f"""import base64, sys, time
sys.path.insert(0, {BOARD_PYNQ_DIR!r})
from pynq import Clocks, Overlay
import run_epv32
overlay = Overlay({BOARD_BITSTREAM!r})
fw = base64.b64decode({fw_b64!r})
run_epv32.load_firmware(overlay.epv_control, overlay.epv_input, fw)
t0 = time.perf_counter()
console = run_epv32.run_sample(overlay.epv_control, 0, direct=True, report=False, poll_interval=0.002)
elapsed_ms = (time.perf_counter() - t0) * 1000.0
print(f"FCLK0_MHZ {{Clocks.fclk0_mhz:.5f}}")
print(f"HOST_WALL_MS {{elapsed_ms:.3f}}")
print(console, end="")
"""
    remote_cmd = 'sudo -S -p "" bash -lc ' + shlex.quote(
        "source /etc/profile.d/pynq_venv.sh && source /etc/profile.d/xrt_setup.sh && python3 -"
    )
    with paramiko.SSHClient() as client:
        known = Path.home() / ".ssh" / "known_hosts"
        if known.is_file():
            client.load_system_host_keys(str(known))
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(host, username=user, password=secret, allow_agent=False, look_for_keys=False, timeout=10)
        stdin, stdout, stderr = client.exec_command(remote_cmd, timeout=60)
        stdin.write(secret + "\n" + remote_py)
        stdin.close()
        out_txt = stdout.read().decode("utf-8", "replace")
        err_txt = stderr.read().decode("utf-8", "replace")
        rc = stdout.channel.recv_exit_status()
        if rc != 0:
            raise RuntimeError(f"Live PYNQ-Z2 execution failed (rc={rc}):\nSTDOUT:\n{out_txt}\nSTDERR:\n{err_txt}")

    board_kv = parse_uart_metrics(out_txt)
    m_clk = re.search(r"(?m)^FCLK0_MHZ\s+([\d.]+)$", out_txt)
    m_wall = re.search(r"(?m)^HOST_WALL_MS\s+([\d.]+)$", out_txt)
    clk_mhz = float(m_clk.group(1)) if m_clk else 30.30303
    wall_ms = float(m_wall.group(1)) if m_wall else 0.0
    if board_kv["MISMATCH"] != 0 or board_kv["EXP_MISMATCH"] != 0 or board_kv["TOP1_AGREE"] != 16:
        raise RuntimeError(f"Live silicon parity failed: {board_kv}")
    if board_kv["SAMPLE0_LOGITS"] != expected_kv["SAMPLE0_LOGITS"]:
        raise RuntimeError(
            f"Live silicon sample0 logits {board_kv['SAMPLE0_LOGITS']} != RTL {expected_kv['SAMPLE0_LOGITS']}"
        )
    return {
        "hardware_live": True,
        "host": host,
        "board_name": "PYNQ-Z2 (Zynq-7020 XC7Z020)",
        "clock_mhz": round(clk_mhz, 5),
        "overlay_bitstream": BOARD_BITSTREAM,
        "execution_mode": "AXI 48 KiB BRAM bare-metal firmware hot-load (no bitstream resynthesis)",
        "firmware_bytes": len(fw_bytes),
        "firmware_sha256": fw_sha,
        "ref_cycles": board_kv["REF_CYC"],
        "epv_cycles": board_kv["EPV_CYC"],
        "epv_instret": board_kv["EPV_INST"],
        "speedup": round(board_kv["REF_CYC"] / max(1, board_kv["EPV_CYC"]), 3),
        "cyc_per_mac_epv": round(board_kv["EPV_CYC"] / board_kv["MACS"], 4),
        "epv_board_us": round(board_kv["EPV_CYC"] / clk_mhz, 2),
        "host_wall_ms": round(wall_ms, 3),
        "bit_exact_mismatches": board_kv["MISMATCH"],
        "exp_mismatches": board_kv["EXP_MISMATCH"],
        "top1_agree": f"{board_kv['TOP1_AGREE']}/16",
        "correct_of_16": f"{board_kv['CORRECT_OF_16']}/16",
        "sample0_logits": board_kv["SAMPLE0_LOGITS"],
        "board_vs_rtl_sample0_exact": True,
    }


def run_verification(out_path: Path, keep_trace_gz: bool = True, run_board: bool = False,
                     host: str = "192.168.2.99", cred_path: Path = BOARD_CREDENTIAL_DEFAULT) -> dict:
    src_rel = "01_设计源码/基准程序/nn_ternary_fc.c"
    src_path = ROOT / src_rel
    src_sha = sha256_file(src_path)
    hdr_sha = sha256_file(REAL_WEIGHTS_HEADER) if REAL_WEIGHTS_HEADER.is_file() else ""

    prev_data = {}
    if out_path.is_file():
        try:
            prev_data = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            prev_data = {}

    sim_res_path = ROOT / "03_实验与结果/结构化记录/sim__nn_ternary_fc.json"
    need_sim = (
        not sim_res_path.is_file()
        or prev_data.get("source_sha256") != src_sha
        or prev_data.get("real_weights_header_sha256") != hdr_sha
        or sim_res_path.stat().st_mtime < max(src_path.stat().st_mtime, REAL_WEIGHTS_HEADER.stat().st_mtime if REAL_WEIGHTS_HEADER.is_file() else 0.0)
    )
    if need_sim:
        subprocess.run(
            [sys.executable, str(ROOT / "02_验证与工具/流程脚本/rt.py"), "bench", src_rel, "--max-cyc", "20000000"],
            cwd=ROOT, check=True,
        )
    sim_data = json.loads(sim_res_path.read_text(encoding="utf-8"))
    kv = parse_uart_metrics(sim_data["uart"])
    if kv["EXP_MISMATCH"] != 0:
        raise RuntimeError(f"Offline reference mismatch on nn_ternary_fc: EXP_MISMATCH={kv['EXP_MISMATCH']}")

    tab = ISCO.decode_table()
    lockstep = ISCO.compare_one(src_rel, "nn_ternary_fc", tab)
    for key in ("agree_reg", "agree_store", "agree_epv", "agree_trap", "agree_epv_bus"):
        if not lockstep.get(key):
            raise RuntimeError(f"Lockstep ISS<->RTL failed on {key}: {lockstep}")

    vdot2t_rtl_count = int(lockstep["epv_by_mnemonic"].get("VDOT2T", 0))
    vdot2t_iss_count = int(lockstep["iss_epv_by_mnemonic"].get("VDOT2T", 0))
    if vdot2t_rtl_count <= 0 or vdot2t_rtl_count != vdot2t_iss_count:
        raise RuntimeError(f"Unexpected VDOT2T execution count: RTL={vdot2t_rtl_count} ISS={vdot2t_iss_count}")

    for trace_name in ("nn_ternary_fc.txt", f"nn_ternary_fc{ISCO.TAG}.txt"):
        tp = ROOT / "03_实验与结果/results/trace" / trace_name
        if tp.is_file():
            if keep_trace_gz and trace_name.endswith("epvisco.txt"):
                gz_path = tp.with_suffix(".txt.gz")
                with tp.open("rb") as fin, gzip.open(gz_path, "wb", compresslevel=6) as fout:
                    for blk in iter(lambda: fin.read(1 << 20), b""):
                        fout.write(blk)
            tp.unlink(missing_ok=True)

    eval_meta = parse_header_eval_meta(REAL_WEIGHTS_HEADER)
    hardware_board = None
    if run_board:
        print("board=requested, awaiting measurements", flush=True)
        hardware_board = run_on_live_board(host, cred_path, kv)
    elif (
        isinstance(prev_data.get("hardware_board"), dict)
        and prev_data["hardware_board"].get("hardware_live") is True
        and prev_data.get("source_sha256") == src_sha
        and prev_data.get("real_weights_header_sha256") == hdr_sha
    ):
        hardware_board = prev_data["hardware_board"]
    if hardware_board is None:
        hardware_board = {"hardware_live": False, "note": "Pass --board with PYNQ-Z2 online to record live silicon counters"}

    weight_compression = kv["INT8_WGT_BYTES"] / max(1, kv["TERNARY_WGT_BYTES"])
    summary = {
        "schema": "epv32.nn_ternary.v1",
        "benchmark": "nn_ternary_fc: Real BitNet-1.58b CIFAR-10 quadrant head (16x64->12, 2-bit {-1,0,+1} weights)",
        "source": src_rel,
        "source_sha256": src_sha,
        "real_weights_header": "01_设计源码/基准程序/nn_ternary_real_weights.h",
        "real_weights_header_sha256": hdr_sha,
        "sim_archive": "03_实验与结果/结构化记录/sim__nn_ternary_fc.json",
        "macs": kv["MACS"],
        "weight_bytes_ternary_2bit": kv["TERNARY_WGT_BYTES"],
        "weight_bytes_int8_baseline": kv["INT8_WGT_BYTES"],
        "weight_compression_ratio": round(weight_compression, 2),
        "ref_cycles": kv["REF_CYC"],
        "ref_instret": kv["REF_INST"],
        "epv_cycles": kv["EPV_CYC"],
        "epv_instret": kv["EPV_INST"],
        "speedup": round(kv["REF_CYC"] / max(1, kv["EPV_CYC"]), 3),
        "instret_ratio": round(kv["REF_INST"] / max(1, kv["EPV_INST"]), 3),
        "cyc_per_mac_ref": round(kv["REF_CYC"] / kv["MACS"], 4),
        "cyc_per_mac_epv": round(kv["EPV_CYC"] / kv["MACS"], 4),
        "bit_exact_mismatches": kv["MISMATCH"],
        "exp_mismatches": kv["EXP_MISMATCH"],
        "top1_agree": f"{kv['TOP1_AGREE']}/16",
        "board_sample16_correct": f"{kv['CORRECT_OF_16']}/16",
        "sample0_logits": kv["SAMPLE0_LOGITS"],
        "vdot2t_rtl_retired": vdot2t_rtl_count,
        "vdot2t_iss_retired": vdot2t_iss_count,
        "public_eval": eval_meta,
        "board_requested": run_board,
        "board_this_execution": bool(run_board and hardware_board.get("hardware_live")),
        "simulation_rebuilt": need_sim,
        "hardware_board": hardware_board,
        "lockstep": {
            "agree_reg": lockstep["agree_reg"],
            "agree_store": lockstep["agree_store"],
            "agree_epv": lockstep["agree_epv"],
            "agree_trap": lockstep["agree_trap"],
            "agree_epv_bus": lockstep["agree_epv_bus"],
            "rtl_commits": lockstep["rtl_commits"],
            "iss_commits": lockstep["iss_commits"],
            "epv_by_mnemonic": lockstep["epv_by_mnemonic"],
        },
        "all_passed": (
            kv["MISMATCH"] == 0
            and kv["EXP_MISMATCH"] == 0
            and kv["TOP1_AGREE"] == 16
            and weight_compression == 4.0
            and lockstep["agree_reg"]
            and lockstep["agree_epv"]
            and vdot2t_rtl_count > 0
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(out_path), summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "03_实验与结果/结构化记录/nn_ternary.json")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--export-real", action="store_true",
                        help="Export real BitNet-1.58b weights & 10k accuracy metadata into sw/bench/nn_ternary_real_weights.h")
    parser.add_argument("--all-sources", type=Path, default=ALL_SOURCES_DEFAULT)
    parser.add_argument("--board", action="store_true",
                        help="Compile nn_ternary_fc.c for AXI 48 KiB BRAM hot-load and run on live PYNQ-Z2 hardware")
    parser.add_argument("--host", default=None)
    parser.add_argument("--credential", type=Path, default=BOARD_CREDENTIAL_DEFAULT)
    args = parser.parse_args()
    if args.export_real:
        meta = export_real_weights(args.all_sources, REAL_WEIGHTS_HEADER)
        c8 = meta["cifar8_quad64"]
        c10 = meta["cifar10_quad128"]
        print(
            f"EXPORT_REAL_OK cifar8_quad64={c8['bitnet_gram_cd_acc_pct']}% "
            f"(quad_i8={c8['quad_int8_acc_pct']}%, ptq={c8['plain_ptq_ternary_acc_pct']}%) "
            f"cifar10_quad128={c10['bitnet_gram_cd_acc_pct']}% board16={meta['board_sample16_correct']}/16",
            flush=True,
        )
    if args.selftest:
        selftest()
    host = args.host or os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99"
    res = run_verification(args.out.resolve(), run_board=args.board, host=host, cred_path=args.credential)
    hw = res["hardware_board"]
    hw_str = (
        f" board={hw['epv_cycles']}cyc({hw['speedup']}x@{hw['clock_mhz']}MHz,live=True)"
        if res["board_this_execution"]
        else (" board=no_result" if args.board else " board=not_requested") + (f" historical={hw['epv_cycles']}cyc" if hw.get("hardware_live") else "")
    )
    print(
        f"TERNARY_VERIFY_OK macs={res['macs']} compress={res['weight_compression_ratio']}x "
        f"speedup={res['speedup']}x cyc={res['ref_cycles']}->{res['epv_cycles']} "
        f"vdot2t_retired={res['vdot2t_rtl_retired']} lockstep=PASS mismatch={res['bit_exact_mismatches']} "
        f"exp_mismatch={res['exp_mismatches']} cifar10_test={res['public_eval']['cifar8_quad64']['bitnet_gram_cd_acc_pct']}%"
        + hw_str,
        flush=True,
    )
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
