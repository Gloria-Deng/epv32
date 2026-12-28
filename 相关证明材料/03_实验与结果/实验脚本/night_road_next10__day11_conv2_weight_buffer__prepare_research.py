#!/usr/bin/env python3
"""Create the isolated RTL/codegen copy and patch only the research EPV."""
from __future__ import annotations

import difflib
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RTL = HERE / "research_rtl"
CODEGEN = HERE / "research_source/tools/autotile"

MODULES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
           "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh")


def main() -> None:
    RTL.mkdir(parents=True, exist_ok=True)
    (RTL / "board").mkdir(exist_ok=True)
    for name in MODULES:
        shutil.copy2(ROOT / "rtl" / name, RTL / name)
    shutil.copy2(ROOT / "01_设计源码/rtl/board/epv32_pynq_top.v", RTL / "board/epv32_pynq_top.v")
    # The hand-written buffer is already inside research_rtl; the copy loop
    # never touches it because it is not in MODULES.

    path = RTL / "epv32_epv.v"
    text = path.read_text(encoding="utf-8")
    # Icarus 13 needs the declaration before its first use.  This is the same
    # declaration-only compatibility edit used by the archived formal runs.
    old = "  reg          mrun;\n"
    anchor = "  wire [4:0]   mv_n    = i_rs2f;\n"
    if text.count(old) != 1 or text.count(anchor) != 1:
        raise RuntimeError("mrun compatibility anchors changed")
    text = text.replace(old, "").replace(anchor, old + anchor)

    anchor = "  assign o_mem_req   = mem_ph;\n"
    insertion = r'''`ifdef EPV_WBUF36_ENABLE
  // Research-only transparent LVB buffer.  The first request cycle is after
  // the core's normal address/PMP precheck, so a hit cannot bypass a fault.
  wire [127:0] wbuf_data;
  wire         wbuf_hit;
  wire         wbuf_group_change;
  wire [31:0]  wbuf_hits, wbuf_misses, wbuf_fills;
  wire [31:0]  wbuf_group_changes, wbuf_invalidations;
  wire         wbuf_request = c0_lvb && mem_ph && !mrun && (base[3:0] == 4'hc);
  wire         wbuf_fill = c0_lvb && mem_fin && !wbuf_hit && (base[3:0] == 4'hc);
  epv32_wbuf36 u_wbuf36 (
    .clk(clk), .rst_n(rst_n), .enable(1'b1),
    .request(wbuf_request), .address(base),
    // Any vector store may reload model data.  Invalidating all 36 entries is
    // conservative and keeps ordinary SVB semantics unchanged.
    .invalidate(c0_svb && mem_start_raw),
    .fill(wbuf_fill), .fill_address(base), .fill_data(macc_nxt),
    .hit(wbuf_hit), .data(wbuf_data), .group_change(wbuf_group_change),
    .hits(wbuf_hits), .misses(wbuf_misses), .fills(wbuf_fills),
    .group_changes(wbuf_group_changes), .invalidations(wbuf_invalidations));
`else
  wire         wbuf_hit = 1'b0;
  wire [127:0] wbuf_data = 128'b0;
  wire         wbuf_group_change = 1'b0;
  wire [31:0]  wbuf_hits = 0, wbuf_misses = 0, wbuf_fills = 0;
  wire [31:0]  wbuf_group_changes = 0, wbuf_invalidations = 0;
`endif

'''
    if text.count(anchor) != 1:
        raise RuntimeError("o_mem_req anchor changed")
    text = text.replace(anchor, insertion + "  assign o_mem_req   = mem_ph && !wbuf_hit;\n")
    text = text.replace("    assign mem_fin  = word_av && (wc_d == 2'd3);",
                        "    assign mem_fin  = (word_av && (wc_d == 2'd3)) || wbuf_hit;")
    text = text.replace("    assign mem_fin  = granted && (wc == 2'd3);",
                        "    assign mem_fin  = (granted && (wc == 2'd3)) || wbuf_hit;")
    text = text.replace("      c0_lvb   ? macc_nxt\n",
                        "      c0_lvb   ? (wbuf_hit ? wbuf_data : macc_nxt)\n")
    text = text.replace("      if (o_vrf_wr && c0_lvb)     vrf[mv_n] <= macc_nxt;",
                        "      if (o_vrf_wr && c0_lvb)     vrf[mv_n] <= wbuf_hit ? wbuf_data : macc_nxt;")
    path.write_text(text, encoding="utf-8", newline="\n")

    CODEGEN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "02_验证与工具/tools/autotile/codegen.py", CODEGEN / "codegen.py")
    original = (ROOT / "01_设计源码/rtl/epv32_epv.v").read_text(encoding="utf-8").splitlines(keepends=True)
    candidate = text.splitlines(keepends=True)
    (HERE / "epv32_epv.diff").write_text("".join(difflib.unified_diff(
        original, candidate, fromfile="formal/epv32_epv.v",
        tofile="research/epv32_epv.v")), encoding="utf-8")
    original_codegen = (ROOT / "02_验证与工具/tools/autotile/codegen.py").read_text(encoding="utf-8").splitlines(keepends=True)
    candidate_codegen = (CODEGEN / "codegen.py").read_text(encoding="utf-8").splitlines(keepends=True)
    (HERE / "codegen.diff").write_text("".join(difflib.unified_diff(
        original_codegen, candidate_codegen, fromfile="formal/codegen.py",
        tofile="research/codegen.py")), encoding="utf-8")
    (HERE / "research_rtl/COMPAT_NOTE.txt").write_text(
        "Research copy of the formal RTL. epv32_epv.v moves the mrun declaration for Icarus 13 and adds the compile-time EPV_WBUF36_ENABLE buffer. epv32_core.v and codegen.py are byte-identical to the formal sources.\n",
        encoding="utf-8")
    print(f"prepared {RTL}")
    print(f"prepared {CODEGEN}")


if __name__ == "__main__":
    main()
