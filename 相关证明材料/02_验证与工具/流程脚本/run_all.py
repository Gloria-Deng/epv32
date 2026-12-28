#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02_验证与工具/流程脚本/run_all.py -- EPV32 的一键认证矩阵。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import hashlib
from atomic_json import write_json_atomic
import rt as RT
import sim_fingerprint
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "02_验证与工具/流程脚本"))
import toolchain_env as tc_env
PY = sys.executable
_tc_dir = tc_env.find_toolchain_dir()
TC = str(_tc_dir) if _tc_dir else ""
try:
    BASH = str(tc_env.find_bash())
except FileNotFoundError:
    BASH = "bash"
REPORT = os.path.join("docs", "参赛项目设计报告.md")


def run(cmd, timeout=1800, extra_env=None):
    env = tc_env.build_subprocess_env(extra_env, include_verilator=True)
    p = subprocess.run(cmd, env=env, capture_output=True, timeout=timeout)
    out = p.stdout.decode("utf-8", "replace")


    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace").strip()
        if err:
            out = out + "\n[RUN-STDERR] " + err[-2000:]
    return p.returncode, out


def jload(p):
    with io.open(p, encoding="utf-8") as f:
        return json.load(f)


def s_lint(ctx):
    rc, out = run([BASH, "02_验证与工具/流程脚本/lint_rtl.sh", "--quiet"])
    m = dict(re.findall(r"(LINT_CORE_RC|LINT_NOEPV_RC)=(\d+)", out))
    assert m.get("LINT_CORE_RC") == "0", "lint core rc=%r out=%s" % (m.get("LINT_CORE_RC"), out[-400:])
    assert m.get("LINT_NOEPV_RC") == "0", "lint noepv rc=%r" % m.get("LINT_NOEPV_RC")
    return m


def s_build(ctx):
    exe = os.path.join("build", "sim", "epv32sim.exe")
    rc, out = run([BASH, "02_验证与工具/流程脚本/build_sim.sh"], timeout=1800,
                  extra_env={"FORCE": "1"})
    assert os.path.isfile(exe), "仿真器产物不存在 rc=%d" % rc

    assert "BUILD_SIM_OK" in out, "构建没有打印 BUILD_SIM_OK 末行 rc=%d out=%s" % (
        rc, out[-500:])
    rec = sim_fingerprint.write_sidecar("cert")
    pl = sim_fingerprint.plan("cert")
    assert not pl["stale"], "记完仍不合: %s recorded=%s now=%s" % (
        pl["reasons"], str(pl["recorded"])[:12], pl["fingerprint"][:12])
    assert rec["exe_sha256"] == pl["exe_sha256"], "侧车与盘上 exe 不是同一颗"
    assert pl["n_sources"] >= 5 and rec["n_sources"] == pl["n_sources"], \
        "输入源集合只有 %s 份，本步会无条件通过" % pl["n_sources"]
    return {"n_sources": pl["n_sources"],
            "fp12": pl["fingerprint"][:12],
            "clean_rebuild": True,
            "sim_sha16": pl["exe_sha256"][:16],
            "exe_mtime": int(os.path.getmtime(exe))}


def _bench(ctx, src, need_fields=()):
    name = os.path.splitext(os.path.basename(src))[0]
    p = os.path.join("03_实验与结果/results", "sim", name + ".json")
    before = os.path.getmtime(p) if os.path.isfile(p) else 0.0
    rc, out = run([PY, "02_验证与工具/流程脚本/rt.py", "bench", src, "--max-cyc", "4000000"])


    assert rc == 0, "%s 运行失败 rc=%d out=%s" % (name, rc, out[-700:])
    assert os.path.isfile(p), "%s 没有产出归档 (rc=%d)" % (name, rc)
    assert os.path.getmtime(p) > before, \
        "%s 的归档没被这一趟写过（mtime %s 未前进）—— 读它等于读上一趟" % (name, before)
    r = jload(p)
    assert r["retired"] > 100, "%s 退休指令数=%r, 程序没真跑" % (name, r.get("retired"))
    assert r["verdict"] == "PASS", "%s verdict=%r code=%r uart=%r" % (
        name, r["verdict"], r.get("commit_val"), r.get("uart", "")[:160])
    rel = src.replace(os.sep, "/")
    rec = (r.get("build_inputs") or {}).get(rel)
    cur = RT.sha16(src)
    assert rec == cur, ("%s 归档里的源码指纹与当前工作树不符: 归档 %r 当前 %r —— "
                        "这份证据不是现在这份代码产出的" % (name, rec, cur))
    for k in need_fields:
        assert r.get(k) not in (None, ""), "%s 缺字段 %s" % (name, k)
    return {"cycles": r["cycles"], "retired": r["retired"], "verdict": r["verdict"],
            "src_sha": cur}


def s_iss(ctx):
    iss = os.path.join("02_验证与工具/仿真平台", "golden", "epv_iss.py")
    rc, out = run([PY, iss, "--selftest"], timeout=600)
    assert rc == 0, "ISS 自检 rc=%d out=%s" % (rc, out[-600:])
    m = re.search(r"self test: (\d+) assertions passed, (\d+) failed", out)
    assert m, "ISS 自检没打印预期的读数行, 本门无从判断: %s" % out[-300:]
    n, failed = int(m.group(1)), int(m.group(2))
    assert failed == 0 and n > 0, "ISS 自检 failed=%d n=%d" % (failed, n)
    d = os.path.join("03_实验与结果/results", "iss")
    if not os.path.isdir(d):
        os.makedirs(d)
    write_json_atomic(os.path.join(d, "selftest.json"),
        {"assertions": n, "failed": failed, "rc": rc,
         "source": iss.replace(os.sep, "/"),
         "source_sha256_head": hashlib.sha256(
             open(iss, "rb").read()).hexdigest()[:16]})
    return {"assertions": n, "failed": failed}


def isco_fresh(d):
    src = d.get("sources") or {}
    cur = rtl_hashes()
    assert src.get("rtl_sha256") == cur, \
        ("轨迹比对归档的核侧哈希与当前工作树不符 (归档记 epv32_core.v=%s, 现在=%s) "
         "—— 重跑 python flow/iss_compare.py <suite>"
         % (str((src.get("rtl_sha256") or {}).get("epv32_core.v", ""))[:12],
            cur["epv32_core.v"][:12]))
    iss = os.path.join("02_验证与工具/仿真平台", "golden", "epv_iss.py")
    now = hashlib.sha256(open(iss, "rb").read()).hexdigest()
    assert src.get("golden_iss_sha256") == now, \
        "轨迹比对归档里的黄金模型哈希过期了"
    return True


def s_isco(ctx):
    rc, trace = run([PY, os.path.join("02_验证与工具/流程脚本", "iss_compare.py"), "rv32ui", "--one", "add"], timeout=900)
    if rc:
        raise RuntimeError(trace[-500:])
    rc0, out0 = run([PY, os.path.join("02_验证与工具/流程脚本", "iss_compare.py"), "--selftest"],
                    timeout=900)
    assert rc0 == 0 and "ISCO_SELFTEST_OK" in out0, \
        "轨迹比对器的注入自检没报红/没报成: 它对分歧是盲的. %s" % out0[-500:]
    read, tot, names = {}, 0, []
    for suite in ("rv32um", "rv32ui", "rv32mi"):
        run([PY, os.path.join("02_验证与工具/流程脚本", "iss_compare.py"), suite], timeout=3600)
        d = jload(os.path.join("03_实验与结果/results", "isco", suite + ".json"))
        comp = jload(os.path.join("03_实验与结果/results", "compliance", suite + ".json"))
        assert d["n_tests"] == comp["n_tests"] and d["n_tests"] > 0, \
            "%s: 轨迹比对跑了 %d 个程序, 合规跑的是 %d —— 分母不一样" % (
                suite, d["n_tests"], comp["n_tests"])
        isco_fresh(d)
        bad = {r["test"] for r in d["rows"] if not r["agree"]}


        exp = ISCO_KNOWN_DIVERGE.get(suite, set())
        assert bad == exp, "%s: 分歧集合与清单不符 新增=%s 已修好未销账=%s" % (
            suite, sorted(bad - exp), sorted(exp - bad))
        assert d["n_agree"] == d["n_tests"] - len(exp), \
            "%s: 一致数 %d 与 分母-清单 %d 不符" % (
                suite, d["n_agree"], d["n_tests"] - len(exp))

        stale = json.loads(json.dumps(d))
        h = stale["sources"]["rtl_sha256"]["epv32_core.v"]
        stale["sources"]["rtl_sha256"]["epv32_core.v"] = \
            h[:-1] + ("1" if h[-1] != "1" else "2")
        try:
            isco_fresh(stale)
        except AssertionError:
            pass
        else:
            raise AssertionError("%s: 扰动过的归档仍然通过新鲜度核对 —— 键不咬" % suite)
        tot += sum(r["rtl_commits"] for r in d["rows"])
        read[suite] = "%d/%d" % (d["n_agree"], d["n_tests"])
        names += [r["test"] for r in d["rows"]]
    assert len(set(names)) == sum(int(v.split("/")[1]) for v in read.values()), \
        "各套件的程序名有重叠, 分母是假的"
    return {"suites": read, "compared_commits": tot,
            "diverging": sorted({t for s in ISCO_KNOWN_DIVERGE
                                 for t in ISCO_KNOWN_DIVERGE[s]}),
            "inject": "3 条 (wdata 扰动 / 少一条退休 / 正对照) + 1 条哈希扰动 A/B"}


def net_problems(n):
    p = []
    if n.get("verdict") != "PASS":
        p.append("运行判决不是 PASS: %r" % n.get("verdict"))
    if n.get("commit_val") != 0:
        p.append("用例返回码非 0: %r" % n.get("commit_val"))
    if n.get("layer_mismatches") != 0 or n.get("logit_mismatches") != 0:
        p.append("两份 int8 实现没有逐层逐位相同 (层 %r / logits %r)"
                 % (n.get("layer_mismatches"), n.get("logit_mismatches")))
    if not n.get("bit_exact_per_layer"):
        p.append("归档自己说没做到逐位相同")
    if n.get("samples", 0) <= 0:
        p.append("样本数为 %r —— 分母不能为零" % n.get("samples"))
    if n.get("argmax_int8_vs_epv") != n.get("samples"):
        p.append("两份 int8 的 argmax 有样本不一致 (%r/%r)"
                 % (n.get("argmax_int8_vs_epv"), n.get("samples")))
    pl = n.get("per_layer_cycles", {})
    rs = sum(v.get("ref", 0) for v in pl.values())
    es = sum(v.get("epv", 0) for v in pl.values())
    if rs != n.get("ref_cycles"):
        p.append("基线整网周期 %r != 三层之和 %r" % (n.get("ref_cycles"), rs))
    if es != n.get("epv_cycles"):
        p.append("EPV 整网周期 %r != 三层之和 %r" % (n.get("epv_cycles"), es))
    if n.get("macs_total") != n.get("macs_per_sample", 0) * n.get("samples", 0):
        p.append("MAC 总数与「每样本 × 样本数」不符")
    sp = round(n.get("speedup_x1000", 0) / 1000.0, 3)
    if abs(sp - n.get("speedup", -1)) > 0.001:
        p.append("加速比 %r 与定点读数 %r 不一致" % (n.get("speedup"), sp))
    rec = n.get("ref_cycles", 0) / float(n.get("epv_cycles", 1) or 1)
    if abs(rec - n.get("speedup", -1)) > 0.01:
        p.append("加速比 %r 与两侧周期现算 %r 差太多" % (n.get("speedup"), rec))
    if n.get("self_consistency", {}).get("ref_total_equals_layer_sum") is not True:
        p.append("归档自己的自洽核对没通过")
    return p


def s_nnnet(ctx):
    rc, out = run([PY, os.path.join("02_验证与工具/流程脚本", "rt.py"), "bench",
                   os.path.join("01_设计源码/sw", "bench", "nn_net.c"),
                   "--max-cyc", "12000000"], timeout=1800)
    assert rc == 0, "网络级用例没跑成: %s" % out[-400:]
    rc2, out2 = run([PY, os.path.join("02_验证与工具/工具脚本", "net_archive.py")], timeout=300)
    assert rc2 == 0 and "NET_ARCHIVE_OK" in out2, \
        "网络读数汇综失败: %s" % out2[-400:]
    n = jload(os.path.join("03_实验与结果/results", "bench", "nn_net.json"))
    problems = net_problems(n)
    assert not problems, "网络级归档不过: %s" % problems
    assert n["rtl_sha256"] == rtl_hashes(), \
        "网络归档不是当前 RTL 跑的 (记 epv32_core.v=%s, 现在=%s)" % (
            n["rtl_sha256"]["epv32_core.v"][:12], rtl_hashes()["epv32_core.v"][:12])
    rc3, out3 = run([PY, os.path.join("02_验证与工具/工具脚本", "net_archive.py"), "--selftest"],
                    timeout=600)
    assert rc3 == 0 and "NET_ARCHIVE_SELFTEST_OK" in out3, \
        "汇综工具的自洽核对不会被注入咬红 —— 那三条等式是装饰: %s" % out3[-300:]

    bad = json.loads(json.dumps(n))
    bad["layer_mismatches"] = 3
    assert any("逐层" in x for x in net_problems(bad)), \
        "逐位相同这条判据不咬: 改坏了归档却没人报红"
    bad2 = json.loads(json.dumps(n))
    bad2["samples"] = 0
    assert any("样本数" in x for x in net_problems(bad2)), \
        "分母为 0 的归档能被采信"
    return {"speedup": n["speedup"], "bit_exact_per_layer": n["bit_exact_per_layer"],
            "samples": n["samples"], "macs": n["macs_total"],
            "cyc_per_mac": [n["cyc_per_mac_ref"], n["cyc_per_mac_epv"]]}


def s_cifar(ctx):
    rc, out = run([PY, os.path.join("02_验证与工具/流程脚本", "rt.py"), "bench",
                   os.path.join("01_设计源码/sw", "bench", "nn_cifar.c"),
                   "--max-cyc", "80000000"], timeout=2400)
    assert rc == 0, "CIFAR-10 在环用例没跑成: %s" % out[-400:]
    rc2, out2 = run([PY, os.path.join("02_验证与工具/工具脚本", "cifar_archive.py")], timeout=600)
    c = jload(os.path.join("03_实验与结果/results", "bench", "cifar10_net.json"))
    assert "CIFAR_ARCHIVE_OK" in out2, "CIFAR 读数汇综失败: %s" % out2[-400:]
    assert c["gate"] == "PASS", "CIFAR 归档不过: %s" % c["gate_problems"]
    assert c["rtl_sha256"] == rtl_hashes(), \
        "CIFAR 归档不是当前 RTL 跑的 (记 %s, 现在 %s)" % (
            c["rtl_sha256"]["epv32_core.v"][:12], rtl_hashes()["epv32_core.v"][:12])

    assert c.get("epv_instret", 0) <= c.get("total_retired", -1), \
        "EPV 指令数大于退休总数: 越界类缺陷回来了"
    rc3, out3 = run([PY, os.path.join("02_验证与工具/工具脚本", "cifar_archive.py"), "--selftest"],
                    timeout=600)
    assert rc3 == 0 and "CIFAR_ARCHIVE_SELFTEST_OK" in out3, \
        "CIFAR 汇综的注入自检不咬: %s" % out3[-300:]
    return {"speedup": c["speedup"], "nsamp": c["nsamp"],
            "top1_in_sim": [c["top1_ref_in_sim"], c["top1_epv_in_sim"]],
            "lane_efficiency_pct": c["lane_efficiency_pct"],
            "bit_exact_three_ways": bool(c["bit_exact_ref_vs_epv"]
                                          and c["bit_exact_ref_vs_python"]),
            "test_set_top1": (c.get("test_set_accuracy") or {}).get("top1_int8")}


def s_memsens(ctx):
    rc, out = run([PY, os.path.join("02_验证与工具/工具脚本", "mem_sensitivity.py")], timeout=1800)
    m = jload(os.path.join("03_实验与结果/results", "bench", "mem_sensitivity.json"))
    assert "MEMSENS gate=" in out, "敏感性工具没出判决行: %s" % out[-400:]
    assert rc == 0 and m["gate"] == "PASS", "敏感性曲线不过: %s" % m["gate_problems"]
    assert m["gate_cases"] >= 1, "一条曲线都没有: 分母为零的 PASS 不算数"
    assert m["unavailable"], "两条切碎窗口的用例本该报不可用却没报: %s" % m["unavailable"]
    c = m["cases"][0]
    assert c["zero_point_ok"], "W=0 那点没对上归档加速比: 模型一上来就先错"
    rc2, out2 = run([PY, os.path.join("02_验证与工具/工具脚本", "mem_sensitivity.py"), "--selftest"],
                    timeout=600)
    assert rc2 == 0 and "MEMSENS_SELFTEST_OK" in out2, \
        "敏感性判据的注入自检不咬: %s" % out2[-300:]
    pes = dict((r["wait_states"], r["speedup_pessimistic"])
               for r in c["curve_data_only"])
    return {"case": c["case"], "words_ref_data": c["words_ref_data"],
            "words_epv_data_range": c["words_epv_data"],
            "speedup_w0": c["curve_data_only"][0]["speedup_at_epv_lo"],
            "pessimistic_w4_w16": [pes[4], pes[16]],
            "curves": len(m["cases"]), "unavailable": len(m["unavailable"])}


def step_claims(doc):
    out = []


    spans = []
    for pat, kind in ((u"前\\s*(\\d+)\\s*步", u"前"), (u"第\\s*(\\d+)\\s*步", u"序")):
        for m in re.finditer(pat, doc):
            out.append((int(m.group(1)), kind))
            spans.append(m.span())
    masked = list(doc)
    for a, b in spans:
        for i in range(a, b):
            masked[i] = u"#"
    md = u"".join(masked)
    for m in re.finditer(u"(\\d+)\\s*步(?:认证矩阵|全绿|自动跑|产证据)", md):
        out.append((int(m.group(1)), u"全绿"))
    for m in re.finditer(u"(?:跑完|整表|共)\\s*(\\d+)\\s*步", doc):
        out.append((int(m.group(1)), u"全绿"))
    return out


def s_bisect(ctx):
    return _bench(ctx, os.path.join("01_设计源码/sw", "bench", "epv_bisect.c"))


def s_selftest(ctx):
    return _bench(ctx, os.path.join("01_设计源码/sw", "bench", "epv_selftest.c"),
                  need_fields=("uart",))


def _profile_metrics(u):
    return {k: int(v) for k, v in re.findall(
        r"(PROFILE_[A-Z_]+)\s+(\d+)", u or "")}


def _profile_problems(u):
    m = _profile_metrics(u)
    want = {"PROFILE_MEM_WORDS": 20, "PROFILE_DOT_OPS": 1,
            "PROFILE_MAC_OPS": 1, "PROFILE_ACTIVE_LANES": 17,
            "PROFILE_TOTAL_LANES": 32, "PROFILE_TRAPS": 1}
    bad = ["missing-PROFILE_OK"] if "PROFILE_OK" not in (u or "") else []
    bad += ["%s=%r!=%d" % (k, m.get(k), v) for k, v in want.items()
            if m.get(k) != v]
    if m.get("PROFILE_STALL_CYCLES", 0) <= 0:
        bad.append("PROFILE_STALL_CYCLES<=0")
    return bad


def s_epv_profile(ctx):

    good = ("PROFILE_MEM_WORDS 20\nPROFILE_DOT_OPS 1\nPROFILE_MAC_OPS 1\n"
            "PROFILE_ACTIVE_LANES 17\nPROFILE_TOTAL_LANES 32\n"
            "PROFILE_STALL_CYCLES 7\nPROFILE_TRAPS 1\nPROFILE_OK\n")
    assert not _profile_problems(good), "profile 正对照自身报红"
    mutants = [good.replace("PROFILE_OK\n", ""),
               good.replace("PROFILE_ACTIVE_LANES 17", "PROFILE_ACTIVE_LANES 18"),
               good.replace("PROFILE_STALL_CYCLES 7", "PROFILE_STALL_CYCLES 0"),
               good.replace("PROFILE_TRAPS 1", "PROFILE_TRAPS 0")]
    assert all(_profile_problems(x) for x in mutants), "profile 负向注入有漏网"
    ev = _bench(ctx, os.path.join("01_设计源码/sw", "bench", "epv_profile.c"),
                need_fields=("uart",))
    p = os.path.join("03_实验与结果/results", "sim", "epv_profile.json")
    u = jload(p).get("uart", "")
    bad = _profile_problems(u)
    assert not bad, "profile 自检未通过: %r uart=%s" % (bad, u[-500:])
    m = _profile_metrics(u)
    ev.update(profile=m, lane_fill=m["PROFILE_TOTAL_LANES"] -
              m["PROFILE_ACTIVE_LANES"], negative_injections=4)
    return ev


def s_micro(ctx):
    return _bench(ctx, os.path.join("01_设计源码/sw", "bench", "micro_bisect.c"),
                  need_fields=("uart",))


def s_nnbench(ctx):
    ev = _bench(ctx, os.path.join("01_设计源码/sw", "bench", "nn_bench.c"))
    rc, out = run([PY, "02_验证与工具/工具脚本/bench_archive.py"])
    assert "WROTE" in out, "bench_archive 没写文件: %s" % out[-300:]
    b = jload(os.path.join("03_实验与结果/results", "bench", "nn_bench.json"))
    assert b["bit_exact"] is True, "逐位比对失败 MISMATCH=%r" % b.get("bit_exact_mismatches")
    assert b["macs"] > 0 and b["epv_cycles"] > 0, "基准计数为空"
    assert b["speedup"] > 1.0, "加速比不 >1: %r" % b["speedup"]
    ctx["bench"] = b


    return {"speedup": b["speedup"], "mismatch": b["bit_exact_mismatches"],
            "ref_cyc": b["ref_cycles"], "epv_cyc": b["epv_cycles"],
            "src_sha": ev["src_sha"]}


def _suite(ctx, suite):
    rc, out = run([PY, "02_验证与工具/流程脚本/rt.py", "riscv", suite])
    p = os.path.join("03_实验与结果/results", "compliance", suite + ".json")
    assert os.path.isfile(p), "%s 无归档 rc=%d" % (suite, rc)
    d = jload(p)
    assert d["n_tests"] > 0, "%s 分母为 0" % suite
    ctx.setdefault("compliance", {})[suite] = d
    return {"suite": suite, "pass": d["n_pass"], "of": d["n_tests"]}


KNOWN_FAILING = {"rv32ui": set(), "rv32um": set(),


                 "rv32mi": set()}


ISCO_KNOWN_DIVERGE = {}


def _check_suite(ctx, suite):
    r = _suite(ctx, suite)
    d = ctx["compliance"][suite]
    got = {x["test"] for x in d["rows"] if x["verdict"] != "PASS"}
    exp = KNOWN_FAILING[suite]
    assert got == exp, "%s 失败集合与清单不符: 新增失败=%s 已修好但清单未更新=%s" % (
        suite, sorted(got - exp), sorted(exp - got))
    assert r["pass"] == r["of"] - len(exp), "%s 通过数 %d 与 分母-清单 %d 不符" % (
        suite, r["pass"], r["of"] - len(exp))
    r["known_failing"] = sorted(exp)
    return r


def s_rv32ui(ctx):
    return _check_suite(ctx, "rv32ui")


def s_rv32um(ctx):
    return _check_suite(ctx, "rv32um")


def s_rv32mi(ctx):
    return _check_suite(ctx, "rv32mi")


def s_randtrace(ctx):
    gate = os.path.join("02_验证与工具/流程脚本", "rand_trace.py")
    rc, out = run([PY, gate])
    m = re.search(r"RAND_TRACE_(OK|FAIL) programs=(\d+) agree=(\d+) diverging=(\d+) "
                  r"retired=(\d+) problems=(\d+)", out)
    assert rc == 0 and m and m.group(1) == "OK", \
        "随机/角例差分与黄金模型不一致 rc=%d out=%s" % (rc, out[-900:])
    vals = {"programs": int(m.group(2)), "agree": int(m.group(3)),
            "diverging": int(m.group(4)), "retired": int(m.group(5)),
            "problems": int(m.group(6))}
    assert vals["programs"] >= 2 and vals["retired"] > 0, \
        "分母塌了（%s 则 / 退休 %d 条），不能读成『零分歧』" % (
            vals["programs"], vals["retired"])
    assert vals["agree"] == vals["programs"] and vals["diverging"] == 0, \
        "判决行自称 OK 而逐键不等: %s" % vals
    rc2, out2 = run([PY, gate, "--selftest"])
    fx = re.search(r"RAND_TRACE_SELFTEST (?:OK|FAIL) (\d+)/(\d+)", out2)
    assert rc2 == 0 and fx and fx.group(1) == fx.group(2), \
        "随机差分门自己的夹具没全过 rc=%d out=%s" % (rc2, out2[-600:])
    return dict(vals, programs_total=vals["programs"],
                fixtures="%s/%s" % (fx.group(1), fx.group(2)), gate_rc=rc)


def s_synthesis(ctx):
    YS = r"D:\yosys_build\bucrt\yosys.exe"
    jobs = [("03_实验与结果/文本与日志/synth__core_epv.txt",
             [YS, "-s", "02_验证与工具/流程脚本/synth_core_epv.ys"], "epv32_core_epv"),
            ("03_实验与结果/文本与日志/synth__core_noepv.txt",
             [YS, "-s", "02_验证与工具/流程脚本/synth_core_noepv.ys"], "epv32_core_noepv"),
            ("03_实验与结果/文本与日志/synth__epv_only.txt",
             [YS, "-s", "02_验证与工具/流程脚本/synth_epv.ys"], "epv32_epv")]
    rtl_newest = max(os.path.getmtime(os.path.join("01_设计源码/处理器RTL", f))
                     for f in os.listdir("01_设计源码/处理器RTL") if f.endswith((".v", ".vh")))
    for log, cmd, mod in jobs:
        if not os.path.isfile(cmd[-1]):
            raise AssertionError("综合脚本不存在: %s" % cmd[-1])
        rc, out = run(cmd)
        assert rc == 0, "%s 综合失败 rc=%d" % (mod, rc)


        with io.open(log, "w", encoding="utf-8") as f:
            f.write(out)
        assert os.path.getmtime(log) >= rtl_newest, \
            "%s 比 RTL 还老, 读它等于读上一趟的结论" % log
        t = io.open(log, encoding="utf-8", errors="replace").read()
        assert ("=== %s ===" % mod) in t, "%s 没打印统计表" % mod
        cells = re.search(r"=== %s ===[\s\S]*?\n\s+(\d+) cells" % mod, t)
        assert cells and int(cells.group(1)) > 50, \
            "%s 单元数可疑(%s) —— 空统计往往是整块逻辑被当死代码删了" % (
                mod, cells.group(1) if cells else "None")
    rc, out = run([PY, "02_验证与工具/工具脚本/synth_archive.py"])
    assert "WROTE" in out, "synth_archive 未写文件: %s" % out[-300:]
    s = jload(os.path.join("03_实验与结果/results", "synth", "summary.json"))
    ctx["synth"] = s
    assert s["arms"]["core_with_epv"]["cells"] > s["arms"]["core_no_epv"]["cells"], \
        "含扩展的核不比基线大, 说明扩展根本没进综合"
    assert s["cross_check"]["unit_cells_lte_net_overhead"], "EPV 单独面积 > 净开销, 两档不是同一份 RTL"
    return {"core_epv": s["arms"]["core_with_epv"]["cells"],
            "core_noepv": s["arms"]["core_no_epv"]["cells"],
            "overhead": s["epv_net_overhead_cells"]}


def s_encgate(ctx):
    rc, out = run([PY, "02_验证与工具/工具脚本/check_encoding_consistency.py"])

    assert rc == 0, "编码门 rc=%d: %s" % (rc, out[-500:])
    assert "ENCODING_GATE_OK" in out, "编码门未过: %s" % out[-500:]
    rc2, out2 = run([PY, "02_验证与工具/工具脚本/check_encoding_consistency.py", "--selftest"])
    assert rc2 != 0 and "ENCODING_GATE_FAIL" in out2, \
        "注入自检没有报红 —— 这道门是装饰: %s" % out2[-300:]
    return {"injected_rc": rc2}


def rtl_hashes():
    out = {}
    for fn in sorted(os.listdir("01_设计源码/处理器RTL")):
        if fn.endswith((".v", ".vh")):
            out[fn] = hashlib.sha256(
                open(os.path.join("01_设计源码/处理器RTL", fn), "rb").read()).hexdigest()
    assert out, "01_设计源码/处理器RTL/ 里没有源文件"
    return out


def doc_check(txt, anchors):
    norm = txt.replace(",", "")
    lines = [ln.replace(",", "") for ln in txt.split("\n")]
    bad = []
    for label, val, ctx in anchors:
        v = val.replace(",", "")
        if ctx is None:
            if v not in norm:
                bad.append((label, val, "全局"))
        elif not any(v in ln and ctx in ln for ln in lines):
            bad.append((label, val, "行级(语境词 %r 与数字不同行)" % ctx))
    return bad


def bump(val):
    ds = [i for i, ch in enumerate(val) if ch.isdigit()]
    if not ds:
        return None
    i = ds[-1]
    return val[:i] + str((int(val[i]) + 1) % 10) + val[i + 1:]


HEADLINE = ("加速比", "基线周期", "EPV周期", "MAC 数",
            "核含扩展单元数", "核基线单元数", "扩展净开销",
            "网络加速比", "网络基线周期", "网络EPV周期", "网络MAC数",
            "rv32ui 通过数", "rv32um 通过数", "ISS 自身断言数")


def readme_drift(anchors, rd):
    rdn = rd.replace(",", "")
    return [(lab, val) for lab, val, _ in anchors
            if lab in HEADLINE and val.replace(",", "") not in rdn]


DOC_PATH_RE = re.compile(u"03_实验与结果/results/[A-Za-z0-9_./\\-*?]+")
GLOB_CHARS = ("*", "?", "[")


DOC_TOPS = ("flow", "tools", "rtl", "sw", "tb", "docs", "demo", "refs",
            "legacy", "figures", "results")
CITED_PATH_RE = re.compile(u"`((?:%s)/[^`\\s]*)`" % "|".join(DOC_TOPS))


def doc_paths(text):
    return sorted({q.rstrip(".,;:/") for q in DOC_PATH_RE.findall(text)})


def cited_paths(text):
    return sorted(set(CITED_PATH_RE.findall(text)))


def unresolved_paths(refs, root="."):
    bad = []
    for q in refs:
        if any(c in q for c in GLOB_CHARS):
            if not glob.glob(os.path.join(root, q)):
                bad.append(q + u" (glob 命中 0 个)")
            continue
        p = os.path.join(root, q)
        if os.path.isfile(p) or os.path.isdir(p):
            continue
        if os.path.isfile(p + ".gz") and os.path.isfile(p + ".gz.json"):
            continue


        if u":" in q:
            fp = os.path.join(root, q.split(u":")[0])
            if os.path.isfile(fp):
                continue
        bad.append(q)
    return bad


def doc_path_resolver_selfcheck():
    box = tempfile.mkdtemp(prefix="docpath_selfcheck_")
    fails = []
    try:
        os.makedirs(os.path.join(box, "03_实验与结果/results", "dir_ok"))
        for nm in ("a.json", "logs_run1.log", "logs_run2.log",
                   "big.vcd.gz", "big.vcd.gz.json", "orphan.vcd.gz"):
            with io.open(os.path.join(box, "03_实验与结果/results", nm), "w",
                         encoding="utf-8") as f:
                f.write("x\n")
        cases = [
            (u"目录算可解析", ["03_实验与结果/results/dir_ok"], []),
            (u"文件算可解析", ["03_实验与结果/results/a.json"], []),
            (u"glob 命中 2 个算可解析", ["03_实验与结果/results/logs_run*.log"], []),
            (u"glob 命中 0 个必须判红", ["03_实验与结果/results/nothing_run*.log"],
             ["03_实验与结果/results/nothing_run*.log (glob 命中 0 个)"]),
            (u"凭空造的路径必须判红", ["03_实验与结果/results/fake_archive.json"],
             ["03_实验与结果/results/fake_archive.json"]),
            (u"明文已收成压缩件（带收条）算可解析", ["03_实验与结果/results/big.vcd"], []),
            (u"压缩件在而收条不在，不许当证据", ["03_实验与结果/results/orphan.vcd"],
             ["03_实验与结果/results/orphan.vcd"]),
        ]
        for why, refs, want in cases:
            got = unresolved_paths(refs, root=box)
            if got != want:
                fails.append("%s: 判出 %r，应为 %r" % (why, got, want))


        shape = doc_paths(u"看 `03_实验与结果/results/wave/06_wave.vcd.gz` 与 "
                          u"`03_实验与结果/results/wave/demo_video.mp4`，目录 `03_实验与结果/results/wave/`，"
                          u"数法见 `03_实验与结果/results/logs/matrix_run*.log`。")
        for want in (u"03_实验与结果/results/wave/06_wave.vcd.gz",
                     u"03_实验与结果/results/wave/demo_video.mp4", u"03_实验与结果/results/wave",
                     u"03_实验与结果/results/logs/matrix_run*.log"):
            if want not in shape:
                fails.append("形状判据没收全: 缺 %s（实到 %r）" % (want, shape))
        if u"03_实验与结果/results/wave/06_wave.vcd" in shape:
            fails.append("形状判据又把 .vcd.gz 截断成 .vcd 了")
        if u"03_实验与结果/results/logs/matrix_run" in shape:
            fails.append("形状判据把 glob 的 * 截掉了")

        cited = cited_paths(u"见 `02_验证与工具/流程脚本/zz_nope.py`、`03_实验与结果/results/` 与本文件 "
                            u"`02_验证与工具/流程脚本/run_all.py`；缩进树里的 refs/xx.md 不算。")
        if u"02_验证与工具/流程脚本/zz_nope.py" not in cited or u"02_验证与工具/流程脚本/run_all.py" not in cited:
            fails.append("反引号点名普查收漏: %r" % (cited,))
        if any(c.startswith("`") or c.endswith("`") for c in cited):
            fails.append("反引号被当成路径的一部分收进来了: %r" % (cited,))
        if unresolved_paths([u"02_验证与工具/流程脚本/zz_nope.py"], root=box) != [u"02_验证与工具/流程脚本/zz_nope.py"]:
            fails.append("点名的脚本不存在却没判红")
    finally:
        shutil.rmtree(box, ignore_errors=True)
    return fails


def s_clobber(ctx):
    rc, out = run([PY, os.path.join("02_验证与工具/工具脚本", "check_archive_clobber.py")])
    m = re.search(r"ARCHIVE_CLOBBER_FAIL: (\d+) violation", out)
    assert rc == 0, "归档与矩阵不同源 rc=%d out=%s" % (rc, out[-1200:])
    return {"violations": int(m.group(1)) if m else 0, "gate_rc": rc,
            "checked": "epv_bisect,epv_selftest,nn_bench"}


STEPS = [("lint", s_lint), ("build_sim", s_build), ("iss_selftest", s_iss),
         ("epv_bisect", s_bisect), ("epv_selftest", s_selftest),
         ("epv_profile", s_epv_profile),
         ("nn_bench", s_nnbench), ("nn_net", s_nnnet), ("cifar10_net", s_cifar),
         ("mem_sensitivity", s_memsens),
         ("rv32ui", s_rv32ui), ("rv32um", s_rv32um), ("rv32mi", s_rv32mi),
         ("micro_bisect", s_micro),

         ("isco_trace", s_isco),
         ("rand_trace", s_randtrace),
         ("synthesis", s_synthesis), ("encoding_gate", s_encgate)]


def s_compact(ctx):
    gate = os.path.join("02_验证与工具/流程脚本", "compact_traces.py")
    rc, out = run([PY, gate, "--apply"])
    m = re.search(r"TRACE-COMPACT_OK files=(\d+) bytes_saved=(\d+)", out)
    assert rc == 0 and m, "轨迹收成失败 rc=%d out=%s" % (rc, out[-2000:])
    rc2, out2 = run([PY, gate, "--selftest"])
    fx = re.search(r"FIXTURES cases=(\d+) failed=(\d+)", out2)
    assert rc2 == 0 and fx and fx.group(2) == "0", \
        "收成器自带夹具判红 rc=%d out=%s" % (rc2, out2[-2000:])
    return {"compacted_files": int(m.group(1)), "bytes_saved": int(m.group(2)),
            "gate_rc": rc, "fixture_cases": int(fx.group(1)),
            "threshold_bytes": 4 * 1024 * 1024}


def s_tableshape(ctx):
    gate = os.path.join("02_验证与工具/流程脚本", "check_table_shape.py")
    rc, out = run([PY, gate])
    m = re.search(r"TABLE_SHAPE tables=(\d+) body_rows=(\d+) files=(\d+) problems=(\d+)",
                  out)
    assert rc == 0 and m and m.group(4) == "0", \
        "有表格形状不对的文件 rc=%d out=%s" % (rc, out[-1200:])
    assert m and int(m.group(2)) >= 100, \
        "表体只读到 %s 行：解析面塌了，不能读成「没有缺陷」" % (m.group(2) if m else "?")
    rc2, out2 = run([PY, gate, "--selftest"])
    fx = re.search(r"TABLE_SHAPE_SELFTEST_OK (\d+)/(\d+)", out2)
    assert rc2 == 0 and fx and fx.group(1) == fx.group(2), \
        "形状门的夹具没全过 rc=%d out=%s" % (rc2, out2[-1200:])
    return {"tables": int(m.group(1)), "body_rows": int(m.group(2)),
            "problems": int(m.group(4)),
            "fixtures": "%s/%s" % (fx.group(1), fx.group(2)), "gate_rc": rc}


POST_STEPS = [("archive_clobber", s_clobber), ("compact_traces", s_compact),
              ("table_shape", s_tableshape)]
N_TOTAL = len(STEPS) + len(POST_STEPS)


def emit(started, rows, only):
    nfail = sum(1 for r in rows if r["status"] == "FAIL")
    nskip = sum(1 for r in rows if r["status"] == "SKIP")
    out = {}
    if only:


        out["_warning"] = (
            "PROBE_NOT_A_VERDICT: 这一份是只跑子集的探针产物。未跑的步在这里记 SKIP, "
            "所以 all_green 必然为 false —— 那不是矩阵崩了。整表结论只看 "
            "03_实验与结果/结构化记录/matrix.json。本次过滤的步名: %s" % ",".join(sorted(only)))
    out.update({"started_utc": started, "steps": len(rows),
           "n_pass": sum(1 for r in rows if r["status"] == "PASS"),
           "failed": nfail, "skipped": nskip,
           "n_total_in_table": N_TOTAL,
           "all_green": nfail == 0 and nskip == 0 and len(rows) == N_TOTAL,
           "ran_subset": bool(only), "rows": rows,
           "rtl_sha256_head": hashlib.sha256(
               open(os.path.join("01_设计源码/处理器RTL", "epv32_core.v"), "rb").read()).hexdigest()[:16]})
    os.makedirs("03_实验与结果/results", exist_ok=True)
    write_json_atomic(os.path.join("03_实验与结果/results", matrix_path(only)), out)
    return out


def matrix_path(only):
    return "matrix.json" if not only else "_probe_subset_NOT_A_VERDICT.json"


def parse_args(argv):
    if "--list" in argv:
        return True, None
    bad = [a for a in argv if a.startswith("-")]
    if bad:
        raise SystemExit("未知开关 %s ; 本表认识的只有 --list 与步名。%s"
                         % (" ".join(bad), " ".join("run_all.py --list 看全集")))
    known = set(n for n, _f in STEPS)
    unknown = [a for a in argv if a not in known]
    if unknown:
        raise SystemExit("未知步名 %s ; 本表只有 %s"
                         % (" ".join(unknown), " ".join(sorted(known))))
    return False, (set(argv) if argv else None)


def main():
    list_only, only = parse_args(sys.argv[1:])
    if list_only:
        for i, (name, _fn) in enumerate(STEPS, 1):
            print("%2d  %s" % (i, name))
        for i, (name, _fn) in enumerate(POST_STEPS, len(STEPS) + 1):
            print("%2d  %s" % (i, name))
        print("N_TOTAL=%d (前 %d 步产证据)" % (N_TOTAL, len(STEPS)))
        return 0
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ctx, rows = {}, []
    for name, fn in STEPS:
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            ev = fn(ctx)
            rows.append({"step": name, "status": "PASS",
                         "wall_s": round(time.time() - t0, 1), "evidence": ev})
            print("PASS  %-16s %s" % (name, json.dumps(ev, ensure_ascii=False)),
                  flush=True)
        except Exception as e:
            rows.append({"step": name, "status": "FAIL",
                         "wall_s": round(time.time() - t0, 1), "error": str(e)[:2400]})
            print("FAIL  %-16s %s" % (name, str(e)[:220]), flush=True)


    out = emit(started, rows, only)
    print("--- %s 已落盘(%d/%d), 跑后置同源核对 ---"
          % ("03_实验与结果/results/" + matrix_path(only), out["n_pass"], out["steps"]))
    for name, fn in POST_STEPS:
        t0 = time.time()
        if only:
            rows.append({"step": name, "status": "SKIP", "wall_s": 0.0,
                         "reason": "只跑了子集, 本趟结论在 results/%s 而不是 matrix.json"
                                   % matrix_path(only)})
            print("SKIP  %-16s ran_subset" % name, flush=True)
            continue
        try:
            ev = fn(ctx)
            rows.append({"step": name, "status": "PASS",
                         "wall_s": round(time.time() - t0, 1), "evidence": ev})
            print("PASS  %-16s %s" % (name, json.dumps(ev, ensure_ascii=False)),
                  flush=True)
        except Exception as e:
            rows.append({"step": name, "status": "FAIL",
                         "wall_s": round(time.time() - t0, 1), "error": str(e)[:2400]})
            print("FAIL  %-16s %s" % (name, str(e)[:220]), flush=True)
    out = emit(started, rows, only)
    print("MATRIX  %d/%d  all_green=%s  -> results/%s"
          % (out["n_pass"], out["steps"], out["all_green"], matrix_path(only)), flush=True)
    if only:
        print("NOTE    这一趟只跑了子集, %s 没被本次运行改过。"
              % os.path.join("03_实验与结果/results", "matrix.json"))
    return 0 if out["all_green"] else 1


if __name__ == "__main__":
    sys.exit(main())
