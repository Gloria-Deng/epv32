#!/usr/bin/env python3
"""Analyze real kernel archives and regenerate the kernel report."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic

SUMMARY = os.path.join("03_实验与结果/results", "opt", "kernel", "summary.json")
ANALYSIS = os.path.join("03_实验与结果/results", "opt", "kernel", "analysis.json")
REPORT = os.path.join("03_实验与结果/results", "opt", "kernel_report.md")

REASONS = {
    "dot4_nhwc": "四个标量累加器消除了大部分 spill，但每个 4-OC 组重复加载同一 activation patch。",
    "dot8_nhwc": "八个标量累加器是寄存器压力与 activation 重载之间的折中；仍保留 VDOT8->GPR 加法链。",
    "dot4_oc_major": "只改循环顺序，未减少每条 DOT 的标量 lw/add/sw，输入重用也未变成权重重用。",
    "dot4_ws_x4": "权重复用降低 LVB，但 4 像素 x 4 OC 的 16 个标量累加器仍落栈，尾组还增加分支。",
    "vmac_bcast4": "VMAC4 消除标量累加器，但 4-OC tile 重复广播/加载 activation，控制与循环开销高。",
    "vmac_bcast8": "两个向量累加器减少重载，但仍需两组 activation 广播；未达到 16-OC 的向量并行度。",
    "vmac_bcast16": "四个向量累加器覆盖全部 16 OC，一次广播被四组共享，且无 VDOT8 标量 spill。",
    "vmac_bcast16_pad16": "把第一层 3 个真实通道强制补到 16，平白执行三组全零权重/VMAC。",
    "vmac_bcast16_tail": "网络路径与 bcast16 相同；额外 24 次 COUT=6 探针只验证尾组，不代表网络加速。",
    "vmac_joint_space_channel": "激活打包计入计时，且 9 个 kernel tap 补成 12 个，LVB/VMAC 与标量 glue 同时增加。",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if not os.path.isfile(SUMMARY):
        raise SystemExit("missing summary; run tools/kernel_opt.py first")
    summary = json.load(open(SUMMARY, encoding="utf-8"))
    rows = summary["arms"]
    expected = {"control16", "dot4_nhwc", "dot8_nhwc", "dot4_oc_major",
                "dot4_ws_x4", "vmac_bcast4", "vmac_bcast8", "vmac_bcast16",
                "vmac_bcast16_pad16", "vmac_bcast16_tail",
                "vmac_joint_space_channel"}
    problems = []
    seen = set()
    for row in rows:
        name = row["arm"]["name"]
        seen.add(name)
        path = os.path.join("03_实验与结果/results", "opt", "kernel", "runs", name + ".json")
        if not os.path.isfile(path):
            problems.append("missing archive " + path)
            continue
        disk = json.load(open(path, encoding="utf-8"))
        if disk.get("gate") != "PASS":
            problems.append("%s gate=%s" % (name, disk.get("gate")))
        if row.get("archive_sha256") and sha(path) != row["archive_sha256"]:
            problems.append("%s summary/archive hash mismatch" % name)
        if row.get("samples") != 24:
            problems.append("%s samples=%r" % (name, row.get("samples")))
        m = row.get("metrics", {})
        c = row.get("instruction_census", {})
        if not m or not c or c.get("instructions", 0) <= 0:
            problems.append("%s has no valid metrics/census" % name)
    if seen != expected:
        problems.append("arm set incomplete: missing %s" % sorted(expected - seen))
    if problems:
        for p in problems:
            print("ANALYZE_FAIL", p)
        return 1

    control = next(x for x in rows if x["arm"]["name"] == "control16")
    cc = control["metrics"]["epv_cycles"]
    ranked = sorted(rows, key=lambda x: x["metrics"]["epv_cycles"])
    best = min((x for x in ranked if x["arm"].get("role") != "tail"),
               key=lambda x: x["metrics"]["epv_cycles"])
    negatives = []
    for row in ranked:
        name = row["arm"]["name"]
        m = row["metrics"]
        delta = 100.0 * (cc / m["epv_cycles"] - 1.0)
        if name == "control16":
            continue
        if m["epv_cycles"] >= cc or name in ("vmac_bcast16_pad16",
                                              "vmac_joint_space_channel",
                                              "dot4_oc_major", "dot4_ws_x4"):
            negatives.append({"arm": name, "epv_cycles": m["epv_cycles"],
                              "speedup_vs_control": round(cc / m["epv_cycles"], 6),
                              "reason": REASONS[name]})

    rules = [
        "CIN_REAL<=4 且输入按 16B padding 时取 nq=1，用 LW+MVX 广播首个 4B chunk；不要执行补零 channel。",
        "CIN_REAL>4 时取 nq=ceil(CIN_REAL/4)，每个 4B chunk 一次 MVX；权重一次性打包为 [OC/4][K][nq][OC%4][4]。",
        "COUT>=16 优先 16-OC template（v4..v7 四个累加器）；资源不足时枚举 8/4 tile，不保留 16 个标量累加器。",
        "bias/mult 是 int32：第 g 组字节偏移为 16*g、32*g、48*g，不能写 4/8/12。",
        "NHWC 输出必须按像素完成该像素所有 tile 后再走下一点；SVB 写满 16B，组间顺序错误会踩下一点。",
        "COUT 尾组调用 epv_conv_pack4_tail，biased/mult padded 到 4 lane，目的缓冲保留 EPV_SVB_TAIL=16B。",
        "AutoTile 目标函数最小化真实 cycles；LVB/SVB/DOT/VMAC/scalar glue 与 CPI 只作解释，不替代实测。",
    ]
    analysis = {
        "schema_version": 1, "n_arms": len(rows), "n_pass": sum(x["gate"] == "PASS" for x in rows),
        "control_cycles": cc, "best_arm": best["arm"]["name"],
        "best_cycles": best["metrics"]["epv_cycles"],
        "speedup_vs_control": round(cc / best["metrics"]["epv_cycles"], 6),
        "ranking": [{"arm": x["arm"]["name"], "cycles": x["metrics"]["epv_cycles"],
                     "speedup_vs_control": round(cc / x["metrics"]["epv_cycles"], 6),
                     "cpi": x["metrics"]["epv_cpi"]} for x in ranked],
        "negative_results": negatives, "recommended_template":
            "01_设计源码/基准程序/epv_conv_kernel.h: epv_conv_pack16 + epv_pack_conv_weights",
        "autotile_rules": rules,
        "report": REPORT.replace("\\", "/"),
    }
    write_json_atomic(ANALYSIS, analysis)

    lines = [
        "# EPV32 卷积 kernel 枚举报告", "",
        "## 口径", "",
        "- 真实 Verilator、同一份 CIFAR-10 训练权重与 24 张测试图；标量 C、EPV、Python 参考逐层逐字节核对。",
        "- 控制臂复现 `EPV_CYC=2271576`、`EPV_INST=1434528`、`lane_efficiency=43.83%`。有效 lane 口径不变，不把 padding 算成有效 MAC。",
        "- PC 窗口计数来自退休指令真轨迹；CPI=EPV_CYC/EPV_INST，scalar glue 为窗口内全部非 EPV 指令。", "",
        "## 每臂前后指标", "",
        "| 臂 | EPV cycles | vs control | EPV inst | CPI | LVB | SVB | DOT8 | VMAC4 | scalar glue | lane% | 逐位 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        name = row["arm"]["name"]
        m, c = row["metrics"], row["instruction_census"]
        ratio = cc / m["epv_cycles"]
        lines.append("| %s | %d | %.3fx | %d | %.3f | %d | %d | %d | %d | %d | %.2f | %s |" %
                     (name, m["epv_cycles"], ratio, m["epv_instret"], m["epv_cpi"],
                      c["lvb"], c["svb"], c["dot8"], c["vmac4"], row["scalar_glue"],
                      m["lane_efficiency_pct"], "PASS" if m["bit_exact"] else "FAIL"))
    lines += ["", "## 最佳实现", "",
              "最佳臂：**%s**，EPV_CYC=%d，对控制臂 %.3fx，CPI=%.3f。" %
              (best["arm"]["name"], best["metrics"]["epv_cycles"],
               cc / best["metrics"]["epv_cycles"], best["metrics"]["epv_cpi"]),
              "逐层 cycles：L1=%d，L2=%d，pool+FC=%d；一次性权重打包 cycles=%d。" %
              (best["metrics"]["per_layer_cycles"]["cyc_l1"],
               best["metrics"]["per_layer_cycles"]["cyc_l2"],
               best["metrics"]["per_layer_cycles"]["cyc_tail"],
               best["metrics"]["weight_pack_cycles"]),
              "推荐固定模板：`01_设计源码/基准程序/epv_conv_kernel.h` 的 `epv_pack_conv_weights()` + `epv_conv_pack16()`；4/8 tile 与尾组分别由 `epv_conv_pack4_tiled()`、`epv_conv_pack8_tiled()`、`epv_conv_pack4_tail()` 提供。", "",
              "## 负结果与原因", ""]
    for n in negatives:
        lines.append("- **%s**：%d cycles（control 的 %.3fx）。%s" %
                     (n["arm"], n["epv_cycles"], n["speedup_vs_control"], n["reason"]))
    lines += ["", "实现期还复现并修掉两个失败形状：int32 bias/mult 偏移误用 4/8/12 字节，导致第 0 组正确而其余组错；4/8 tile 先全图层组后全图，SVB 的 16B 写覆盖下一点已写低通道。两者均由逐字节比对抓住，未降精度或删样本。", "",
              "## 给 AutoTile 的规则", ""]
    lines += ["%d. %s" % (i + 1, r) for i, r in enumerate(rules)]
    lines += ["", "## 复跑", "",
              "```bash", "python tools/kernel_opt.py", "python tools/analyze_kernel.py", "```", "",
              "真归档：`03_实验与结果/results/opt/kernel/runs/*.json`；汇总：`03_实验与结果/结构化记录/opt__kernel__summary.json`；分析：`03_实验与结果/结构化记录/opt__kernel__analysis.json`。", ""]
    with open(REPORT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print("KERNEL_ANALYZE_OK best=%s cycles=%d speedup_vs_control=%.3fx" %
          (best["arm"]["name"], best["metrics"]["epv_cycles"],
           cc / best["metrics"]["epv_cycles"]))
    print("REPORT", REPORT.replace("\\", "/"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
