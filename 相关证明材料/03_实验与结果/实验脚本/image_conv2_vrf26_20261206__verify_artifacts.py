#!/usr/bin/env python3
"""Collect and verify the 8x3 candidate's source, byte, firmware and RTL evidence."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OBJDUMP = Path(r"E:\msys64\ucrt64\bin\riscv64-unknown-elf-objdump.exe")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def main() -> None:
    candidate = load("candidate.json")
    byte_check = load("byte_check/byte_check.json")
    defaults = load("default_path_check.json")
    ab = load("ab_8x3/ab_metrics.json")
    assert candidate["allocation"]["spills"] == candidate["allocation"]["reloads"] == 0
    assert candidate["allocation"]["spill_slots"] == 0
    assert candidate["allocation"]["max_live"] == 26
    assert byte_check["mismatches"] == 0 and byte_check["compared_bytes"] == 64512
    assert len(defaults) == 5 and all(row["byte_equal_to_archived_normalized"] for row in defaults.values())
    assert "39 passed" in (HERE / "autotile_regression.txt").read_text(encoding="utf-8")
    assert ab["scores_and_mirror_equal"]
    assert ab["previous"]["decision"] == ab["candidate"]["decision"]
    assert ab["previous"]["mirror_cycles"] == ab["candidate"]["mirror_cycles"]
    assert ab["candidate"]["weight_lvb_issues"] == 432
    assert ab["candidate_firmware_bytes"] == candidate["candidate_firmware_bytes"]

    elf = HERE / "candidate/firmware.elf"
    output = subprocess.check_output(
        [str(OBJDUMP), "-d", "--disassemble=at_cifar10_int8_op_conv2.constprop.0", str(elf)], text=True)
    (HERE / "candidate_disassembly.txt").write_text(output, encoding="utf-8", newline="\n")
    words = [int(value, 16) for value in re.findall(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s", output, re.M)]
    lvb, mac, requant = [], [], []
    for word in words:
        opcode = word & 0x7f
        funct3 = (word >> 12) & 7
        if opcode == 0x0b and funct3 == 0:
            lvb.append((word >> 20) & 31)
        if opcode == 0x2b:
            funct7 = (word >> 25) & 0x7f
            if funct7 == 13:
                mac.append(((word >> 7) & 31, (word >> 20) & 31))
            if funct7 == 14:
                requant.append(((word >> 7) & 31, (word >> 15) & 31, (word >> 20) & 31))
    assert set(destination for destination, _ in mac) == set(range(24))
    assert set(source for _, source in mac) == {24}
    assert set(destination for destination, _, _ in requant) == set(range(24))
    assert set(multiplier for _, _, multiplier in requant) == {25}
    assert lvb.count(24) == 18 and lvb.count(25) == 1

    formal = (HERE / "research_source/rtl/epv32_epv.v").read_text(encoding="utf-8").splitlines(keepends=True)
    compat = (HERE / "ab_8x3/rtl_icarus_compat/epv32_epv.v").read_text(encoding="utf-8").splitlines(keepends=True)
    diff = "".join(difflib.unified_diff(formal, compat, fromfile="01_设计源码/rtl/epv32_epv.v",
                                      tofile="ab_8x3/rtl_icarus_compat/epv32_epv.v"))
    (HERE / "rtl_mrun_only.diff").write_text(diff, encoding="utf-8", newline="\n")
    removed = [line for line in diff.splitlines() if line.startswith("-") and not line.startswith("---")]
    added = [line for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert removed == ["-  reg          mrun;"] and added == ["+  reg          mrun;"]

    evidence = {
        "machine_code": {
            "function": "at_cifar10_int8_op_conv2.constprop.0",
            "decoded_word_count": len(words),
            "vmac4s_static_instructions": len(mac),
            "vmac4s_destinations": sorted(set(destination for destination, _ in mac)),
            "vmac4s_weight_sources": sorted(set(source for _, source in mac)),
            "vreq4_relu_static_instructions": len(requant),
            "vreq4_relu_destinations": sorted(set(destination for destination, _, _ in requant)),
            "vreq4_relu_multiplier_sources": sorted(set(multiplier for _, _, multiplier in requant)),
            "weight_lvb_static_instructions": lvb.count(24),
            "multiplier_lvb_static_instructions": lvb.count(25),
        },
        "firmware": {
            "baseline_bytes": ab["previous_firmware_bytes"],
            "candidate_bytes": ab["candidate_firmware_bytes"],
            "delta_bytes": ab["candidate_firmware_bytes"] - ab["previous_firmware_bytes"],
            "delta_percent": round(100 * (ab["candidate_firmware_bytes"] - ab["previous_firmware_bytes"]) / ab["previous_firmware_bytes"], 4),
            "baseline_sha256": ab["previous_firmware_sha256"],
            "candidate_sha256": ab["candidate_firmware_sha256"],
        },
        "rtl_compatibility_diff": {"removed": removed, "added": added},
        "source_sha256": {
            "candidate_c": candidate["candidate_c_sha256"],
            "candidate_elf": sha256(elf),
            "candidate_bin": sha256(HERE / "candidate/firmware.bin"),
        },
    }
    (HERE / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    before, after = ab["previous"], ab["candidate"]
    summary = {
        "status": "IMPLEMENTED_AND_VERIFIED_NOT_ADOPTED",
        "tile": [8, 3],
        "registers": {"accumulators": "v0..v23", "weight": "v24", "multiplier": "v25"},
        "allocation": {"spills": 0, "reloads": 0, "spill_slots": 0, "max_live": 26},
        "correctness": {
            "autotile_tests_passed": 39,
            "independent_naive_python_samples": byte_check["samples"],
            "independent_naive_python_bytes": byte_check["compared_bytes"],
            "independent_naive_python_mismatches": byte_check["mismatches"],
            "protected_default_paths_byte_equal": len(defaults),
            "whole_firmware_scores_equal": ab["scores_and_mirror_equal"],
            "mirror_decision": after["decision"],
            "mirror_cycles": after["mirror_cycles"],
        },
        "performance": {
            "conv2_cycles": [before["conv2_cycles"], after["conv2_cycles"]],
            "conv2_cycle_delta": ab["conv2_cycle_delta"],
            "conv2_cycle_percent": ab["conv2_cycle_percent"],
            "whole_image_cycles": [before["whole_image_cycles"], after["whole_image_cycles"]],
            "whole_image_cycle_delta": ab["whole_image_cycle_delta"],
            "whole_image_cycle_percent": ab["whole_image_cycle_percent"],
            "conv1_cycles": [before["conv1_cycles"], after["conv1_cycles"]],
            "pool_fc_cycles": [before["pool_fc_cycles"], after["pool_fc_cycles"]],
            "weight_lvb_issues": [before["weight_lvb_issues"], after["weight_lvb_issues"]],
            "weight_words": [before["weight_words"], after["weight_words"]],
            "bias_lvb_issues": [before["bias_lvb_issues"], after["bias_lvb_issues"]],
            "multiplier_lvb_issues": [before["multiplier_lvb_issues"], after["multiplier_lvb_issues"]],
            "conv2_active_scalar_reads": [before["scalar_reads"], after["scalar_reads"]],
        },
        "firmware": evidence["firmware"],
        "recommendation": "Do not replace the 4x4 default: the whole-image gain is only 70 cycles while firmware grows by 828 bytes and conv2 scalar reads increase.",
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
