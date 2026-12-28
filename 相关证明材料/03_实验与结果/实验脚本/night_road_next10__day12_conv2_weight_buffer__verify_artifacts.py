#!/usr/bin/env python3
"""Verify day12 simulation, storage inference, timing, and source isolation."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
DAY11 = HERE.parent / "day11_conv2_weight_buffer"
ROOT = HERE.parents[3]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    checks = {}
    sim = load(HERE / "sim/comparison.json")
    base, cand = sim["baseline"], sim["candidate"]
    checks["same_firmware"] = sim["same_firmware"]
    checks["same_input"] = sim["same_input"]
    checks["firmware_sha256"] = sim["firmware_sha256"] == "153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b"
    checks["input_sha256"] = sim["input_sha256"] == "a780b433bbc7f19e3f787888528b7d55593d8cb3129c80ed10dea1791544b38a"
    checks["conv1_13123"] = cand["results"]["conv1_cycles"] == 13123
    checks["conv2_17395"] = cand["results"]["conv2_cycles"] == 17395
    checks["whole_34776"] = cand["results"]["whole_image_cycles"] == 34776
    checks["hits_432"] = cand["buffer"]["hits"] == 432
    checks["misses_144"] = cand["buffer"]["misses"] == 144
    checks["fills_144"] = cand["buffer"]["fills"] == 144
    checks["weight_words_576"] = cand["issues"]["weight_words"] == 576
    checks["stack_96"] = cand["stack_frame"]["bytes"] == 96
    checks["l1a_equal"] = sim["layer_comparison"]["l1a"]["equal"] and sim["layer_comparison"]["l1a"]["bytes"] == 1616
    checks["l2a_equal"] = sim["layer_comparison"]["l2a"]["equal"] and sim["layer_comparison"]["l2a"]["bytes"] == 1040
    checks["ten_scores_equal"] = sim["final_ten_scores_equal"]
    checks["scores_exact"] = cand["final_ten_signed_scores"] == [23, 53, -26, -53, -52, -71, -72, -56, 33, 37]
    checks["all_candidate_checks"] = all(cand["checks"].values())
    checks["all_baseline_checks"] = all(base["checks"].values())
    module_util = (HERE / "reports/module_synth/utilization_synth.rpt").read_text(encoding="utf-8")
    module_log = (HERE / "reports/module_synth/vivado-module-synth.txt").read_text(encoding="utf-8")
    checks["module_lutram_172"] = bool(re.search(r"\|\s*LUT as Distributed RAM\s*\|\s*172\b", module_util))
    checks["module_ff_229"] = bool(re.search(r"\|\s*Slice Registers\s*\|\s*229\b", module_util))
    checks["module_bram_0"] = bool(re.search(r"\|\s*Block RAM Tile\s*\|\s*0\b", module_util))
    checks["module_ram64m_43"] = "RAM64M x 43" in module_log and bool(re.search(r"\|\s*RAM64M\s*\|\s*43\b", module_log))
    checks["module_synth_success"] = "synth_design completed successfully" in module_log and "0 Errors encountered" in module_log
    copied = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
              "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh",
              "board/epv32_pynq_top.v", "epv32_wbuf36.v")
    checks["only_buffer_changed"] = all(
        ((HERE / "research_rtl" / name).read_bytes() == (DAY11 / "research_rtl" / name).read_bytes())
        for name in copied if name not in ("epv32_wbuf36.v",)
    ) and (HERE / "research_rtl/epv32_wbuf36.v").read_bytes() != (DAY11 / "research_rtl/epv32_wbuf36.v").read_bytes()
    checks["formal_core_unchanged_from_day11"] = (
        (ROOT / "01_设计源码/rtl/epv32_core.v").read_bytes() == (HERE / "research_rtl/epv32_core.v").read_bytes()
    )
    if (HERE / "vivado/summary.json").is_file():
        viv = load(HERE / "vivado/summary.json")
        c = viv["candidate"]
        checks["candidate_period_33ns"] = c["clock_period_ns"] == 33.0
        checks["candidate_30p303mhz"] = c["clock_mhz"] == 30.303
        checks["candidate_setup_met"] = c["wns_ns"] >= 0
        checks["candidate_hold_met"] = c["whs_ns"] >= 0
        checks["candidate_lutram_increased"] = c["lut_as_distributed_ram"] > viv["baseline"]["lut_as_distributed_ram"]
        checks["candidate_ff_reduced_vs_day11"] = c["slice_registers"] < load(DAY11 / "vivado/summary.json")["candidate"]["slice_registers"]
    report = {"all_passed": all(checks.values()), "checks": checks}
    (HERE / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
