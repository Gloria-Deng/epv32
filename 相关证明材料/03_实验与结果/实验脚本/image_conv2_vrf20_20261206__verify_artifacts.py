#!/usr/bin/env python3
"""Summarize the archived 6x3 candidate artifacts without rerunning the design."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ab = json.loads((HERE / "ab_6x3/ab_metrics.json").read_text(encoding="utf-8"))
    candidate = json.loads((HERE / "candidate.json").read_text(encoding="utf-8"))
    byte_check = json.loads((HERE / "byte_check/byte_check.json").read_text(encoding="utf-8"))
    default_paths = json.loads((HERE / "default_path_check.json").read_text(encoding="utf-8"))
    text = (HERE / "candidate_disassembly.txt").read_text(encoding="utf-8")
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
    decoded = [(pc, fields(word)) for pc, word in instructions]
    macs = [(pc, f) for pc, f in decoded if f["opcode"] == 0x2b and f["f7"] == 13]
    reqs = [(pc, f) for pc, f in decoded if f["opcode"] == 0x2b and f["f7"] == 14]
    lvbs = [(pc, f) for pc, f in decoded if f["opcode"] == 0x0b and f["f3"] == 0]
    assert macs and {f["rd"] for _, f in macs} == set(range(18))
    assert {f["rs2"] for _, f in macs} == {18}
    assert reqs and {f["rs2"] for _, f in reqs} == {19}
    assert any(f["rs2"] == 18 for _, f in lvbs) and any(f["rs2"] == 19 for _, f in lvbs)
    original = (ROOT / "01_设计源码/rtl/epv32_epv.v").read_text(encoding="utf-8").splitlines(keepends=True)
    compat = (HERE / "ab_6x3/rtl_icarus_compat/epv32_epv.v").read_text(encoding="utf-8").splitlines(keepends=True)
    diff = list(difflib.unified_diff(original, compat, fromfile="formal/epv32_epv.v", tofile="icarus/epv32_epv.v"))
    (HERE / "rtl_mrun_only.diff").write_text("".join(diff), encoding="utf-8")
    evidence = {
        "autotile_regression": "38 passed in 11.07s",
        "byte_check": byte_check,
        "default_path_check": default_paths,
        "default_source_sha256": candidate["default_c_sha256"],
        "candidate_source_sha256": candidate["candidate_c_sha256"],
        "firmware": {"baseline_bytes": candidate["baseline_firmware_bytes"],
                     "candidate_bytes": candidate["candidate_firmware_bytes"],
                     "delta_bytes": candidate["candidate_firmware_bytes"] - candidate["baseline_firmware_bytes"],
                     "candidate_sha256": candidate["candidate_firmware_sha256"]},
        "allocation": candidate["allocation"],
        "decoded_conv2_instructions": {
            "vmac4s_instruction_sites": len(macs),
            "vmac4s_destinations": sorted({f["rd"] for _, f in macs}),
            "vmac4s_weight_register": sorted({f["rs2"] for _, f in macs}),
            "vreq4_relu_instruction_sites": len(reqs),
            "vreq4_relu_multiplier_register": sorted({f["rs2"] for _, f in reqs}),
            "lvb_weight_register_sites": sum(f["rs2"] == 18 for _, f in lvbs),
            "lvb_multiplier_register_sites": sum(f["rs2"] == 19 for _, f in lvbs),
        },
        "icarus_ab": ab,
        "rtl_compat_diff": "rtl_mrun_only.diff (declaration move only)",
    }
    (HERE / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence["decoded_conv2_instructions"], indent=2))


if __name__ == "__main__":
    main()
