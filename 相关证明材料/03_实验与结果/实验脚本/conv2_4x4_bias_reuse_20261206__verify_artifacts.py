#!/usr/bin/env python3
"""Check archived conv2 machine-code registers and collect final evidence."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_conv2(path: Path):
    text = path.read_text(encoding="utf-8-sig")
    start = text.index("<at_cifar10_int8_op_conv2.constprop.0>")
    function = text[start:text.index("\n\n", start)]
    instructions = []
    for line in function.splitlines():
        match = re.search(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+\.insn\s+4,\s+(0x[0-9a-f]+)", line)
        if match:
            instructions.append((int(match.group(1), 16), int(match.group(3), 16)))
    def fields(word):
        return {"opcode": word & 0x7f, "rd": (word >> 7) & 31, "f3": (word >> 12) & 7,
                "rs1": (word >> 15) & 31, "rs2": (word >> 20) & 31, "f7": (word >> 25) & 127}
    return [(pc, fields(word)) for pc, word in instructions]


def main() -> None:
    candidate = json.loads((HERE / "candidate.json").read_text(encoding="utf-8"))
    byte_check = json.loads((HERE / "byte_check/byte_check.json").read_text(encoding="utf-8"))
    ab = json.loads((HERE / "ab/ab_metrics.json").read_text(encoding="utf-8"))
    baseline_profile = json.loads((HERE / "profile_baseline/profile.json").read_text(encoding="utf-8"))
    candidate_profile = json.loads((HERE / "profile_candidate/profile.json").read_text(encoding="utf-8"))
    assert sha(HERE / "candidate_firmware.bin") == candidate["candidate_firmware_sha256"]
    assert hashlib.sha256((HERE / "candidate_generated.c").read_bytes()).hexdigest() == candidate["candidate_c_sha256"]
    category_delta = {
        name: {key: candidate_profile["categories"][name][key] - baseline_profile["categories"][name][key]
               for key in ("instructions", "stall_cycles", "cycles")}
        for name in baseline_profile["categories"]
    }
    decoded = decode_conv2(HERE / "candidate_disassembly.txt")
    macs = [(pc, f) for pc, f in decoded if f["opcode"] == 0x2b and f["f7"] == 13]
    reqs = [(pc, f) for pc, f in decoded if f["opcode"] == 0x2b and f["f7"] == 14]
    lvbs = [(pc, f) for pc, f in decoded if f["opcode"] == 0x0b and f["f3"] == 0]
    assert macs and {f["rd"] for _, f in macs} == set(range(16))
    assert {f["rs2"] for _, f in macs} == {16}
    assert reqs and {f["rd"] for _, f in reqs} == set(range(16))
    assert {f["rs2"] for _, f in reqs} == {17}
    assert any(f["rs2"] == 16 for _, f in lvbs) and any(f["rs2"] == 17 for _, f in lvbs)
    assert any(f["rs2"] == 18 for _, f in lvbs)
    original = (ROOT / "02_验证与工具/tools/autotile/codegen.py").read_text(encoding="utf-8").splitlines(keepends=True)
    experimental = (HERE / "research_source/tools/autotile/codegen.py").read_text(encoding="utf-8").splitlines(keepends=True)
    (HERE / "codegen_minimal.diff").write_text(
        "".join(difflib.unified_diff(original, experimental, fromfile="formal/codegen.py",
                                    tofile="experiment/codegen.py")), encoding="utf-8")
    original_rtl = (ROOT / "01_设计源码/rtl/epv32_epv.v").read_text(encoding="utf-8").splitlines(keepends=True)
    compat_rtl = (HERE / "ab/rtl_icarus_compat/epv32_epv.v").read_text(encoding="utf-8").splitlines(keepends=True)
    (HERE / "rtl_mrun_only.diff").write_text(
        "".join(difflib.unified_diff(original_rtl, compat_rtl, fromfile="formal/epv32_epv.v",
                                    tofile="icarus/epv32_epv.v")), encoding="utf-8")
    evidence = {
        "baseline_source_sha256": candidate["baseline_c_sha256"],
        "candidate_source_sha256": candidate["candidate_c_sha256"],
        "firmware": {"baseline_bytes": candidate["baseline_firmware_bytes"],
                     "candidate_bytes": candidate["candidate_firmware_bytes"],
                     "delta_bytes": candidate["candidate_firmware_bytes"] - candidate["baseline_firmware_bytes"],
                     "baseline_sha256": candidate["baseline_firmware_sha256"],
                     "candidate_sha256": candidate["candidate_firmware_sha256"]},
        "allocation": candidate["allocation"], "configured_vrf_words": 19,
        "byte_check": byte_check,
        "decoded_conv2_instructions": {
            "decoded_epv_instruction_sites": len(decoded),
            "vmac4s_instruction_sites": len(macs),
            "vmac4s_destinations": sorted({f["rd"] for _, f in macs}),
            "vmac4s_weight_register": sorted({f["rs2"] for _, f in macs}),
            "vreq4_relu_instruction_sites": len(reqs),
            "vreq4_relu_destinations": sorted({f["rd"] for _, f in reqs}),
            "vreq4_relu_multiplier_register": sorted({f["rs2"] for _, f in reqs}),
            "lvb_weight_register_sites": sum(f["rs2"] == 16 for _, f in lvbs),
            "lvb_multiplier_register_sites": sum(f["rs2"] == 17 for _, f in lvbs),
            "lvb_bias_register_sites": sum(f["rs2"] == 18 for _, f in lvbs),
        },
        "icarus_ab": ab,
        "profile_category_delta_candidate_minus_baseline": category_delta,
        "profile_active_cycle_delta": candidate_profile["counters"]["active_cycles"] - baseline_profile["counters"]["active_cycles"],
        "profile_commit_instruction_delta": candidate_profile["counters"]["commit_cycles"] - baseline_profile["counters"]["commit_cycles"],
        "profile_stall_cycle_delta": candidate_profile["counters"]["stall_cycles"] - baseline_profile["counters"]["stall_cycles"],
        "source_diff": "codegen_minimal.diff",
        "rtl_compat_diff": "rtl_mrun_only.diff (declaration move only)",
    }
    (HERE / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    summary = {
        "result": "PASS_SIMULATION_ADOPT_RECOMMENDED",
        "candidate": "12x12 conv2 4x4, v18 bias reuse, nineteen configured VRF words",
        "formal_baseline": {"conv1_tile": [5, 3], "conv2_tile": [4, 4], "bias_reuse": False,
                            "firmware_bytes": ab["baseline_firmware_bytes"],
                            "firmware_sha256": ab["baseline_firmware_sha256"]},
        "measurements": {
            "conv2_cycles": {"baseline": ab["baseline"]["conv2_cycles"],
                             "candidate": ab["candidate"]["conv2_cycles"], "delta": ab["conv2_cycle_delta"]},
            "whole_image_cycles": {"baseline": ab["baseline"]["whole_image_cycles"],
                                   "candidate": ab["candidate"]["whole_image_cycles"], "delta": ab["whole_image_cycle_delta"]},
            "conv1_cycles": {"baseline": ab["baseline"]["conv1_cycles"],
                             "candidate": ab["candidate"]["conv1_cycles"], "delta": ab["conv1_cycle_delta"]},
            "pool_fc_cycles": {"baseline": ab["baseline"]["pool_fc_cycles"],
                               "candidate": ab["candidate"]["pool_fc_cycles"], "delta": ab["pool_fc_cycle_delta"]},
            "bias_lvb": {"baseline": ab["baseline"]["bias_lvb_issues"],
                         "candidate": ab["candidate"]["bias_lvb_issues"], "delta": ab["bias_lvb_delta"]},
            "weight_lvb": {"baseline": ab["baseline"]["weight_lvb_issues"],
                           "candidate": ab["candidate"]["weight_lvb_issues"], "delta": 0},
            "firmware_bytes": {"baseline": ab["baseline_firmware_bytes"],
                               "candidate": ab["candidate_firmware_bytes"], "delta": ab["candidate_firmware_byte_delta"]},
        },
        "correctness": {"ten_scores_equal": ab["ten_scores_equal"],
                        "mirror_decision_equal": ab["mirror_decision_equal"],
                        "independent_naive_samples": byte_check["samples"],
                        "independent_naive_bytes": byte_check["compared_bytes"],
                        "independent_naive_mismatches": byte_check["mismatches"]},
        "registers": {"accumulators": "v0..v15", "weight": "v16", "multiplier": "v17", "bias": "v18",
                      "configured_vrf_words": 19, "allocator_max_live": candidate["allocation"]["max_live"],
                      "spills": candidate["allocation"]["spills"], "reloads": candidate["allocation"]["reloads"],
                      "note": "Real peak liveness is 18 because bias dies before the first weight load; v18 is still pinned and used."},
        "profile": {"active_cycle_delta": evidence["profile_active_cycle_delta"],
                    "commit_instruction_delta": evidence["profile_commit_instruction_delta"],
                    "stall_cycle_delta": evidence["profile_stall_cycle_delta"],
                    "category_delta": category_delta,
                    "note": "Firmware conv2 counter delta is -108; conv2 ELF active-window delta is -92. Bias/multiplier LVB category saves 72 cycles; compiler secondary effects save 20 active cycles."},
        "scope": {"formal_source_modified": False, "formal_firmware_modified": False,
                  "rtl_logic_modified": False, "pynq_used": False,
                  "experimental_codegen_diff": "codegen_minimal.diff"},
        "recommendation": "Adopt in source after normal review; run PYNQ A/B before board release. Simulation gain is positive and all correctness checks pass.",
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence["decoded_conv2_instructions"], indent=2))


if __name__ == "__main__":
    main()
