#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TFLite-Micro / CMSIS-NN per-channel quantization compatibility probe for EPV32."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "02_验证与工具/流程脚本"), str(ROOT / "02_验证与工具/参考模型")]

from atomic_json import write_json_atomic
import epv_iss as ISS_MOD


@dataclass(frozen=True)
class TfLiteAffineQuantization:

    name: str
    per_channel_multiplier: tuple[int, ...]
    per_channel_shift: tuple[int, ...]
    output_offset: int
    activation_min: int
    activation_max: int

    def validate(self) -> None:
        if len(self.per_channel_multiplier) != len(self.per_channel_shift) or not self.per_channel_multiplier:
            raise ValueError(f"{self.name}: multiplier and shift must share non-zero length")
        if not (-128 <= self.output_offset <= 127):
            raise ValueError(f"{self.name}: output_offset out of int8 range: {self.output_offset}")
        if (self.activation_min, self.activation_max) not in ((0, 127), (-128, 127)):
            raise ValueError(f"{self.name}: unsupported activation clamp ({self.activation_min}, {self.activation_max})")
        for idx, sh in enumerate(self.per_channel_shift):
            if not (-31 <= sh <= 0):
                raise ValueError(f"{self.name}[{idx}]: TFLM quantized right-shift must be in [-31, 0], got {sh}")


def tflm_rounding_divide_by_pot(x: int, exponent: int) -> int:
    if exponent == 0:
        return x
    mask = (1 << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    result = x >> exponent
    if remainder > threshold:
        result += 1
    return result


def tflm_multiply_by_quantized_multiplier_ref(acc: int, q_mult: int, tflm_shift: int) -> int:
    right_shift = -tflm_shift

    if acc == q_mult == -0x8000_0000:
        hi = 0x7FFF_FFFF
    else:
        nudge = (1 << 30) if (acc * q_mult >= 0) else (1 - (1 << 30))

        ab = acc * q_mult
        hi = (ab + (1 << 30)) >> 31 if ab >= 0 else -((-ab + (1 << 30) - 1) >> 31)

    return tflm_rounding_divide_by_pot(hi, right_shift)


def tflm_requant_channel_std(acc: int, q_mult: int, tflm_shift: int, rb: int, act_min: int, act_max: int) -> int:
    scaled = tflm_multiply_by_quantized_multiplier_ref(acc, q_mult, tflm_shift) + rb
    return max(act_min, min(act_max, scaled))


def epv_vreq4_formula(acc: int, q_mult: int, right_shift: int, rb: int, relu: bool) -> int:
    prd = ISS_MOD.s64(acc * q_mult)
    hi = ISS_MOD.s64(prd + (1 << 30)) >> 31
    bias = (1 << (right_shift - 1)) if right_shift > 0 else 0
    out = (ISS_MOD.s64(hi + bias) >> right_shift) + rb
    if relu and out < 0:
        out = 0
    return max(-128, min(127, out))


def map_tflm_to_epv_schedule(q: TfLiteAffineQuantization) -> dict:
    q.validate()
    if len(set(q.per_channel_shift)) != 1:
        raise ValueError(f"{q.name}: hardware single-issue VCFG expects uniform layer shift, got {q.per_channel_shift}")
    right_shift = -q.per_channel_shift[0]
    rb_u8 = q.output_offset & 0xFF
    vcfg_word = (right_shift & 0x1F) | (rb_u8 << 8) | (1 << 16) | (1 << 17)
    use_relu = q.activation_min == 0 and q.activation_max == 127
    return {
        "layer": q.name,
        "channels": len(q.per_channel_multiplier),
        "right_shift": right_shift,
        "output_offset": q.output_offset,
        "vcfg_hex": f"0x{vcfg_word:08x}",
        "vcfg_word": vcfg_word,
        "epv_insn": "EPV.VREQ4.RELU" if use_relu else "EPV.VREQ4",
        "use_relu": use_relu,
        "groups_4ch": [
            list(q.per_channel_multiplier[i : i + 4]) + [0] * max(0, 4 - len(q.per_channel_multiplier[i : i + 4]))
            for i in range(0, len(q.per_channel_multiplier), 4)
        ],
    }


def _poke(iss: ISS_MOD.ISS, addr: int, val: int) -> None:
    iss.ram[((addr & ISS_MOD.MASK32) >> 2) & 0xFFFF] = ISS_MOD.u32(val)


def run_on_golden_iss(accs: list[int], mults: list[int], vcfg_word: int, use_relu: bool) -> list[int]:
    iss = ISS_MOD.ISS(ram_words=65536, enable_epv=True, tmac_enable=True, requant_relu_enable=True)
    ram_base = ISS_MOD.ADDR_RAM_BASE
    data_addr = ram_base + 0x2400
    f7 = ISS_MOD.EPV_F7_VREQ4_RELU if use_relu else ISS_MOD.EPV_F7_VREQ4

    results: list[int] = []
    for base in range(0, len(accs), 4):
        iss.reset(ram_base)
        iss.requant_relu_enable = True
        chunk_acc = (accs[base : base + 4] + [0, 0, 0, 0])[:4]
        chunk_m = (mults[base : base + 4] + [0, 0, 0, 0])[:4]
        for lane in range(4):
            _poke(iss, data_addr + 4 * lane, chunk_acc[lane])
            _poke(iss, data_addr + 16 + 4 * lane, chunk_m[lane])
        iss.regs[8] = vcfg_word
        iss.regs[9] = data_addr
        iss.regs[10] = data_addr + 16
        program = [
            ISS_MOD.epv_c0(ISS_MOD.EPV_F3_LVB, 0, 9, 0, rs2=1),
            ISS_MOD.epv_c0(ISS_MOD.EPV_F3_LVB, 0, 10, 0, rs2=2),
            ISS_MOD.epv_c0(ISS_MOD.EPV_F3_CFG, 0, 8, 0),
            ISS_MOD.epv_c1(f7, 3, 1, 2),
        ]
        for idx, insn in enumerate(program):
            _poke(iss, ram_base + 4 * idx, insn)
        for _ in range(len(program)):
            sr = iss.step()
            if sr.trap is not None:
                raise RuntimeError(f"Unexpected trap {sr.trap} at pc=0x{sr.pc:08x}")
        vec = iss.vregs[3]
        valid = min(4, len(accs) - base)
        for lane in range(valid):
            results.append(ISS_MOD.v_lane_i8(vec, lane))
    return results


def load_vehicle_selected_tflm_layers(header_path: Path) -> list[TfLiteAffineQuantization]:
    text = header_path.read_text(encoding="utf-8")

    def grab_define(name: str) -> int:
        m = re.search(rf"#define\s+{name}\s+(-?\d+)", text)
        if not m:
            raise ValueError(f"Missing #define {name} in {header_path}")
        return int(m.group(1))

    def grab_array(name: str) -> tuple[int, ...]:
        m = re.search(rf"static\s+const\s+int32_t\s+{name}\[\d+\]\s*=\s*\{{([^}}]+)\}}", text)
        if not m:
            raise ValueError(f"Missing array {name} in {header_path}")
        return tuple(int(tok.strip()) for tok in m.group(1).split(",") if tok.strip())

    rb = grab_define("CIF_RB")
    return [
        TfLiteAffineQuantization(
            name="vehicle_selected.conv1",
            per_channel_multiplier=grab_array("cif_m1"),
            per_channel_shift=tuple(-grab_define("CIF_S1") for _ in range(16)),
            output_offset=rb,
            activation_min=0,
            activation_max=127,
        ),
        TfLiteAffineQuantization(
            name="vehicle_selected.conv2",
            per_channel_multiplier=grab_array("cif_m2"),
            per_channel_shift=tuple(-grab_define("CIF_S2") for _ in range(16)),
            output_offset=rb,
            activation_min=0,
            activation_max=127,
        ),
        TfLiteAffineQuantization(
            name="vehicle_selected.fc",
            per_channel_multiplier=grab_array("cif_mf"),
            per_channel_shift=tuple(-grab_define("CIF_SF") for _ in range(10)),
            output_offset=rb,
            activation_min=-128,
            activation_max=127,
        ),
    ]


def verify_suite(suite_name: str, quant: TfLiteAffineQuantization, acc_vectors: list[int]) -> dict:
    sched = map_tflm_to_epv_schedule(quant)
    mults = list(quant.per_channel_multiplier)
    ch = len(mults)
    accs: list[int] = []
    expanded_mults: list[int] = []
    for sample_acc in acc_vectors:
        accs.append(sample_acc)
        expanded_mults.append(mults[len(accs) - 1] if len(accs) <= ch else mults[(len(accs) - 1) % ch])

    iss_outputs = run_on_golden_iss(accs, expanded_mults, sched["vcfg_word"], sched["use_relu"])
    epv_ref_outputs = [
        epv_vreq4_formula(a, m, sched["right_shift"], quant.output_offset, sched["use_relu"])
        for a, m in zip(accs, expanded_mults, strict=True)
    ]
    tflm_ref_outputs = [
        tflm_requant_channel_std(a, m, -sched["right_shift"], quant.output_offset, quant.activation_min, quant.activation_max)
        for a, m in zip(accs, expanded_mults, strict=True)
    ]

    iss_mismatches = sum(1 for x, y in zip(iss_outputs, epv_ref_outputs, strict=True) if x != y)
    differences = []
    shift = sched["right_shift"]
    for a, m, x, y in zip(accs, expanded_mults, iss_outputs, tflm_ref_outputs, strict=True):
        if x == y:
            continue
        hi = (a*m + (1 << 30)) >> 31
        tie = shift > 0 and hi < 0 and hi % (1 << shift) == (1 << (shift-1))
        differences.append(dict(acc=a, multiplier=m, high=hi, shift=shift, epv=x, tflm=y,
                                negative_half=bool(tie and x-y == 1)))
    tflm_non_tie_mismatches = sum(not d["negative_half"] for d in differences)
    tflm_exact_diffs = sum(1 for x, y in zip(iss_outputs, tflm_ref_outputs, strict=True) if x != y)
    return {
        "layer": quant.name,
        "suite": suite_name,
        "epv_insn": sched["epv_insn"],
        "vcfg_hex": sched["vcfg_hex"],
        "channels": ch,
        "vectors_tested": len(accs),
        "iss_vs_epv_formula_mismatches": iss_mismatches,
        "iss_vs_tflm_sym_exact_diffs_1lsb_neg_ties": tflm_exact_diffs - tflm_non_tie_mismatches,
        "other_differences": tflm_non_tie_mismatches,
        "examples": differences[:3],
        "max_abs_diff_vs_tflm": max(abs(x - y) for x, y in zip(iss_outputs, tflm_ref_outputs, strict=True)),
        "passed": iss_mismatches == 0 and tflm_non_tie_mismatches == 0,
    }


def run_probe(out_path: Path | None = None) -> dict:
    header = ROOT / "03_实验与结果/源码快照/image_pet_rows_20261205__selected__cifar_int8.h"
    layers = load_vehicle_selected_tflm_layers(header)


    edge_accs = [
        0, 1, -1, 127, -128, 255, -256, 1024, -1024, 16384, -16384,
        65535, -65535, 131072, -131072, 1 << 20, -(1 << 20),
        0x7FFF_FFFF, -0x8000_0000,
    ]
    prng = 0x1357_9BDF
    rand_accs = []
    for _ in range(128):
        prng = (1664525 * prng + 1013904223) & 0xFFFF_FFFF
        val = (prng ^ 0x8000_0000) - 0x8000_0000

        rand_accs.append((val >> 10) if len(rand_accs) % 2 == 0 else val)

    prod_reports = []
    for layer in layers:
        ch = len(layer.per_channel_multiplier)
        stim = (edge_accs + rand_accs)[: max(ch * 8, 64)]
        prod_reports.append(verify_suite("production_header", layer, stim))


    synth_layers = [
        TfLiteAffineQuantization(
            name="synthetic.signed_zp_neg37_relu",
            per_channel_multiplier=(1073741824, 1451329024, 1891234567, 536870912),
            per_channel_shift=(-4, -4, -4, -4),
            output_offset=-37,
            activation_min=0,
            activation_max=127,
        ),
        TfLiteAffineQuantization(
            name="synthetic.signed_zp_pos42_linear",
            per_channel_multiplier=(1073741824, 1610612736, 2000000000, 750000000),
            per_channel_shift=(-8, -8, -8, -8),
            output_offset=42,
            activation_min=-128,
            activation_max=127,
        ),
        TfLiteAffineQuantization(
            name="synthetic.shift0_sat_corner",
            per_channel_multiplier=(1073741824, 1073741824, 1073741824, 1073741824),
            per_channel_shift=(0, 0, 0, 0),
            output_offset=-1,
            activation_min=-128,
            activation_max=127,
        ),
    ]
    synth_reports = [verify_suite("synthetic_tflm_corners", sl, edge_accs + rand_accs[:32]) for sl in synth_layers]

    all_reports = prod_reports + synth_reports
    total_vectors = sum(r["vectors_tested"] for r in all_reports)
    total_iss_mismatch = sum(r["iss_vs_epv_formula_mismatches"] for r in all_reports)
    summary = {
        "schema": "epv32.tflm_compat.v1",
        "source_header": str(header.relative_to(ROOT).as_posix()),
        "source_header_sha256": hashlib.sha256(header.read_bytes()).hexdigest(),
        "negative_half_example": {
            "acc": -2, "multiplier": 1 << 30, "shift": 1,
            "epv": epv_vreq4_formula(-2, 1 << 30, 1, 0, False),
            "tflm": tflm_multiply_by_quantized_multiplier_ref(-2, 1 << 30, -1)},
        "total_layers_verified": len(all_reports),
        "total_vectors_executed_on_iss": total_vectors,
        "iss_mismatch_count": total_iss_mismatch,
        "rounding_contract_note": (
            "EPV32 VREQ4/VREQ4.RELU matches TFLite-Micro `MultiplyByQuantizedMultiplier` exactly across "
            "positive accumulators and ReLU>0 outputs, using arithmetic floor rounding `(hi + 2^(S-1)) >>> S` "
            "(RTL round-half-up) vs gemmlowp symmetric negative midpoint tie-breaking (`<= 1 LSB` only on exact "
            "negative odd-half ties)."
        ),
        "all_passed": all(r["passed"] for r in all_reports) and total_iss_mismatch == 0,
        "layers": all_reports,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(str(out_path), summary)
    return summary


def selftest() -> None:
    q = TfLiteAffineQuantization("selftest", (1073741824, 1073741824, 1073741824, 1073741824), (-4, -4, -4, -4), 10, 0, 127)
    sched = map_tflm_to_epv_schedule(q)
    accs = [100, 200, -500, 400]
    good = run_on_golden_iss(accs, list(q.per_channel_multiplier), sched["vcfg_word"], True)
    bad = [epv_vreq4_formula(a, m, 4, 11, True) for a, m in zip(accs, q.per_channel_multiplier)]
    if good == bad:
        raise AssertionError(f"selftest expected RB mutation to change ISS output: {good} == {bad}")
    print("TFLM_COMPAT_SELFTEST_OK", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "03_实验与结果/结构化记录/opt__autotile__tflm_compat.json")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    summary = run_probe(args.out.resolve())
    print(f"TFLM_COMPAT_OK layers={summary['total_layers_verified']} vectors={summary['total_vectors_executed_on_iss']} "
          f"mismatches={summary['iss_mismatch_count']} passed={summary['all_passed']}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
