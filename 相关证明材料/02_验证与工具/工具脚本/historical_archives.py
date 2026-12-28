# -*- coding: utf-8 -*-
"""给「results/ 里这份读数到底是当前树复现的，还是旧代取到之后没再取的」补一个**类别**。"""
from __future__ import print_function

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REGISTRY = "03_实验与结果/结构化记录/HISTORICAL_ARCHIVES.json"
DETAIL = os.path.join("03_实验与结果/results", "logs", "historical_archives.txt")
MIN_REASON = 12
MIN_HEAD = 12
STRONG_HEAD = 16


def die(msg):
    raise SystemExit("HIST_ARCHIVE_FAIL: " + msg)


def _here_for_sys_path():
    for p in (HERE, os.path.join(ROOT, "02_验证与工具/流程脚本")):
        if p not in sys.path:
            sys.path.insert(0, p)


def current_tree():
    _here_for_sys_path()
    from run_all import rtl_hashes
    return rtl_hashes()


REF_RE = re.compile(r"03_实验与结果/results/[A-Za-z0-9_./\-\u4e00-\u9fff]+\.(?:json|log|vcd|vcd\.gz|gz|txt)")
STEP_ROW = re.compile(r'\(\s*"([a-z0-9_]+)"\s*,\s*s_[a-z0-9_]+\s*\)')


def deliverable_corpus():
    texts = []
    for rel in ("README.md", "03_实验与结果/说明与报告/README__ba7954001.md", "02_验证与工具/流程脚本/README.md", "02_验证与工具/工具脚本/README.md",
                "04_数据与参考/许可证与来源/refs__README.md", "03_实验与结果/说明与报告/README.md", "04_数据与参考/数据说明/data__README.md"):
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            texts.append((rel, io.open(p, encoding="utf-8").read()))
    if len(texts) < 4:
        die("工程 README 语料只装配出 %d 份 —— 解析面塌了, 不宣布零缺口" % len(texts))
    return texts


def cited_paths(corpus=None):
    cite = {}
    for name, t in (corpus if corpus is not None else deliverable_corpus()):
        for m in REF_RE.finditer(t):
            rel = m.group(0).rstrip(".,;:")
            parts = rel.split("/")
            if len(parts) < 2 or parts[0] != "results":
                continue
            cite.setdefault(rel, []).append(name)
    if not cite:
        die("交付正文一条 results/ 产物都没引用 —— 这条判据是空的")
    return cite


def step_names():
    src = io.open(os.path.join(ROOT, "02_验证与工具/流程脚本", "run_all.py"), encoding="utf-8").read()
    names = [m.group(1) for m in STEP_ROW.finditer(src)]
    if len(names) < 5:
        die("run_all.py 步表解析不出步骤名 (got %d) —— 解析面塌了" % len(names))
    return names


def producer_exists(st, steps):
    if st in steps:
        return True
    for pre in ("", "02_验证与工具/流程脚本/", "02_验证与工具/工具脚本/"):
        if os.path.isfile(os.path.join(ROOT, (pre + st).replace("/", os.sep))):
            return True
    return False


_SCRIPT_CORPUS = None


def producer_scripts_naming(basename):
    global _SCRIPT_CORPUS
    if _SCRIPT_CORPUS is None:
        corpus = []
        roots = (os.path.join(ROOT, "02_验证与工具/流程脚本"), os.path.join(ROOT, "02_验证与工具/工具脚本"),
                 os.path.join(ROOT, "03_实验与结果/results", "bench"))
        for base in roots:
            if not os.path.isdir(base):
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames
                                     if d not in ("__pycache__", "research_source"))
                for fn in sorted(filenames):
                    if not fn.endswith(".py"):
                        continue
                    try:
                        t = io.open(os.path.join(dirpath, fn),
                                    encoding="utf-8", errors="replace").read()
                    except Exception:
                        continue
                    corpus.append((fn, t))
        _SCRIPT_CORPUS = corpus
    return [fn for fn, t in _SCRIPT_CORPUS if basename in t]


def _name_from_key(key):
    for pre in ("rtl_sha256", "rtl_sha"):
        if key.startswith(pre):
            return key[len(pre):].lstrip("_") or None
    return None


def fingerprint_leaves(obj):
    out = []

    def emit(kp, fn, val):
        s = val.strip().lower()
        shape = "hex" if re.match(r"^[0-9a-f]+$", s) else "not-hex"
        out.append((kp, fn, s, len(s), shape))

    def collect(o, pre):
        if isinstance(o, dict):
            for k, v in o.items():
                kp = (pre + "." + k) if pre else k
                if isinstance(v, (dict, list)):
                    collect(v, kp)
                elif isinstance(v, str):
                    emit(kp, k, v)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                collect(v, "%s[%d]" % (pre, i))

    def rec(o, pre):
        if isinstance(o, dict):
            for k, v in o.items():
                kp = (pre + "." + k) if pre else k
                if "rtl_sha" in k.lower():
                    if isinstance(v, str):
                        emit(kp, _name_from_key(k), v)
                    else:
                        collect(v, kp)
                elif isinstance(v, (dict, list)):
                    rec(v, kp)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                rec(v, "%s[%d]" % (pre, i))

    rec(obj, "")
    return out


def classify_payload(payload, cur):
    leaves = fingerprint_leaves(payload)
    if not leaves:
        return "unsigned", None, [], 0
    bad, core_heads, weak = [], set(), 0
    for kp, fn, val, n, shape in leaves:
        if shape != "hex" or n < MIN_HEAD:
            bad.append("%s(位数=%d,形态=%s)" % (kp, n, shape))
            continue
        if n < STRONG_HEAD:
            weak += 1
        name = fn if (fn and fn in cur) else None
        if name is None:
            hits = [f for f in cur if cur[f].startswith(val)]
            if len(hits) != 1:
                bad.append("%s(位数=%d,前缀命中%d个当前rtl文件)" % (kp, n, len(hits)))
                continue
            name = hits[0]
        if not cur[name].startswith(val):
            bad.append("%s:%s" % (kp, name))
        elif name == "epv32_core.v":
            core_heads.add(val[:STRONG_HEAD].ljust(STRONG_HEAD, "0")[:STRONG_HEAD])
    if bad:
        head = None
        for kp, fn, val, n, shape in leaves:
            if fn == "epv32_core.v" and shape == "hex" and n >= MIN_HEAD:
                head = (val + "0" * STRONG_HEAD)[:STRONG_HEAD]
        if head is None and core_heads:
            head = sorted(core_heads)[0]
        return "historical", head, sorted(bad), weak
    return "current", (sorted(core_heads)[0] if core_heads else None), [], weak


def load_payloads():
    out = {}
    base = os.path.join(ROOT, "03_实验与结果/results")
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__", "backup")]
        for fn in filenames:
            if not fn.endswith(".json"):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, ROOT).replace("\\", "/")
            if rel == REGISTRY or rel == DETAIL.replace("\\", "/"):
                continue
            try:
                out[rel] = json.load(io.open(full, encoding="utf-8"))
            except Exception:
                out[rel] = None
    return out


def census(payloads, cur):
    res = {}
    for rel, payload in sorted(payloads.items()):
        if payload is None:
            res[rel] = {"class": "unreadable", "head": None, "bad": ["json 解不出来"], "weak": 0}
            continue
        cls, head, bad, weak = classify_payload(payload, cur)
        res[rel] = {"class": cls, "head": head, "bad": bad, "weak": weak}
    return res


def needs_registration(objs, cite):
    need = {}
    for rel, info in sorted(objs.items()):
        if info["class"] == "historical":
            need[rel] = ("historical", info["head"])
        elif info["class"] == "unsigned" and rel in cite:
            need[rel] = ("unsigned", None)
        elif info["class"] == "unreadable":
            need[rel] = ("unreadable", None)
    return need


def audit(reg, objs, cite, steps, producers, path_exists):
    stats = {
        "objects": len(objs),
        "current": sum(1 for v in objs.values() if v["class"] == "current"),
        "historical": sum(1 for v in objs.values() if v["class"] == "historical"),
        "unsigned": sum(1 for v in objs.values() if v["class"] == "unsigned"),
        "unreadable": sum(1 for v in objs.values() if v["class"] == "unreadable"),
        "cited_unsigned": sum(1 for r, v in objs.items() if v["class"] == "unsigned" and r in cite),
        "weak_heads": sum(v["weak"] for v in objs.values()),
        "registered": len((reg or {}).get("entries", [])),
        "corpus_refs": len(cite),
        "need": len(needs_registration(objs, cite)),
    }
    if not objs:
        return ["census 里一个归档对象都没有 (解析面塌了)"], stats
    if reg is None:
        return ["缺登记表 %s —— 历史类与无指纹类归档没有类别可查" % REGISTRY], stats
    problems = []
    entries = {}
    for e in reg.get("entries", []):
        p = e.get("path")
        if not p:
            problems.append("REGISTRY 有条目不带 path")
            continue
        if p in entries:
            problems.append("REGISTRY 重复登记 %s" % p)
        entries[p] = e
    need = needs_registration(objs, cite)
    for rel, (cls, head) in sorted(need.items()):
        e = entries.get(rel)
        if e is None:
            problems.append("UNREGISTERED %s 类=%s 代=%s" % (rel, cls, head or "-"))
            continue
        if len((e.get("reason") or "").strip()) < MIN_REASON:
            problems.append("THIN-REASON %s 理由短于 %d 字符" % (rel, MIN_REASON))
        if e.get("class") != cls:
            problems.append("CLASS %s 登记成 %s 而走查判它是 %s" % (rel, e.get("class"), cls))
        elif cls == "historical":
            got = (e.get("generation_head") or "").lower()
            if got != (head or "").lower():
                problems.append("GEN %s 登记的代=%s 与归档自己记的 %s 对不上"
                                % (rel, got or "-", head or "-"))
        elif cls == "unsigned":
            st = e.get("produced_by")
            sup = e.get("supersedes")
            if not st and not sup:
                problems.append("NO-TRACE %s 无指纹又被正文引用, 既没写谁产出它, 也没写它被哪份现役归档取代" % rel)
                continue
            if st and not producer_exists(st, steps):
                problems.append("BAD-PRODUCER %s 的 produced_by=%r 既不是 run_all 步表里的步骤, "
                                "也不是包内真的存在的脚本" % (rel, st))
            if sup:
                info = objs.get(sup)
                if info is None and not path_exists(sup):
                    problems.append("SUPERSEDES-GHOST %s 说它被 %s 取代, 那份归档盘上没有" % (rel, sup))
                elif info is not None and info["class"] != "current":
                    problems.append("SUPERSEDES-STALE %s 说它被 %s 取代, 可后者自己也判为 %s 而不是当前树读数"
                                    % (rel, sup, info["class"]))
            if st and not producers.get(rel):
                problems.append("NO-SCRIPT %s 在 flow/ 与 tools/ 下找不到任何写这个文件名的脚本" % rel)
    for p, e in sorted(entries.items()):
        info = objs.get(p)
        if info is None:
            if not path_exists(p):
                problems.append("GHOST %s 登记了盘上不存在的归档" % p)
        elif info["class"] == "current":
            problems.append("BOGUS %s 是当前树复现的读数, 却被登记成历史/无指纹 —— "
                            "这一格每一代都会翻一次（跑了昂贵臂它就翻回当前），"
                            "修法是重跑 python tools/historical_archives.py --write-registry，"
                            "不许手改登记表" % p)
    return problems, stats


REASONS = {
    "03_实验与结果/结构化记录/profiler__verified__verified_telemetry.json": u"从保留的 verified_telemetry.bin 解码的历史仿真记录，供演示读取，本次没有重新采集。",
    "03_实验与结果/结构化记录/opt__dse__simulation.json": u"保存 A16 等内存与处理器配置的仿真结果，由 tools/run_dse.py 生成",


    "03_实验与结果/结构化记录/sim__epv_bisect_epvisco.json": u"EPV 二分定位过程的历史读数;定位完成后这一臂不再进矩阵,是过程证据不是结论",
    "03_实验与结果/结构化记录/sim__epv_bisect_wave2.json": u"EPV 二分定位的第二发波形;定位完成后不再复跑,留档只为那条分叉可回看",
    "03_实验与结果/结构化记录/sim__epv_bisect_wavegen.json": u"EPV 二分定位的波形生成件,一次性过程产物,矩阵不复跑",
    "03_实验与结果/结构化记录/sim__epv_selftest_epvisco.json": u"自测程序在 isco 上的旧代读数;现役自测走另一臂,这份只作历史对照",
    "03_实验与结果/结构化记录/sim__nn_bench_epvisco.json": u"bench 在 isco 平台上的旧代读数;同一网络的现役结论由 results/bench/nn_bench.json 承担",
    "03_实验与结果/结构化记录/sim__nn_net_epvisco.json": u"合成网络在 isco 平台上的旧代读数;现役结论由 results/bench/nn_net.json 承担",
    "03_实验与结果/结构化记录/isco_probe__epv.json": u"isco 兼容性探针的旧代读数;探针按一次性运行设计,矩阵不为当前树重跑它",
    "03_实验与结果/结构化记录/compliance__rv32ui.json": u"合规套件读数:本身不记逐文件 rtl 全串,由 rv32ui 步骤产出并随矩阵刷新",
    "03_实验与结果/结构化记录/compliance__rv32um.json": u"合规套件读数:本身不记逐文件 rtl 全串,由 rv32um 步骤产出并随矩阵刷新",
    "03_实验与结果/结构化记录/compliance__rv32mi.json": u"合规套件读数:本身不记逐文件 rtl 全串,由 rv32mi 步骤产出并随矩阵刷新",
    "03_实验与结果/结构化记录/cifar10_int8.json": u"真实数据集口径读数:新鲜度由它自己记的数据集/浮点权重哈希与 torch/numpy 版本保证,增量写入者内容未变时不重写",
    "03_实验与结果/结构化记录/mem_sensitivity.json": u"访存敏感性读数:新鲜度由它记的被扫镜像与所引归档哈希保证,由 mem_sensitivity 步骤产出",
    "03_实验与结果/结构化记录/iss__selftest.json": u"ISS 自测读数:记 ISS 源文件哈希头,由 iss_selftest 步骤产出并随矩阵刷新",
    "03_实验与结果/结构化记录/asserts__mutation_proof.json": u"断言门的注入证明判决件：由 flow/assert_selfcheck.py 在改断言臂时产出，矩阵这一代没有再跑它（mtime 停在 09-26 16:55），所以它记的是本轮改 muldiv.v 之前那一代；要拿它当现役证据得复跑那一步",
    "03_实验与结果/结构化记录/cov__summary.json": u"覆盖率臂的汇总读数：那是第三条构建目录（build/sim_cov），矩阵只在开关变化时重跑；这份停在 09-26 20:04，与当前树唯一的差是本轮改掉的 rtl/epv32_muldiv.v，故属旧代",
    "03_实验与结果/结构化记录/rand_trace__prefix_divzero_summary.json": u"rand_trace 除零那一格的 A/B 判决件：反例臂把 muldiv.v 退回旧行为，所以它记的指纹属改前那一代；现役随机流结论由 results/rand_trace/summary.json 承担",
    "03_实验与结果/结构化记录/kws__benchmark.json": u"旧代读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__automation_health.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__autotile__cifar_sim.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__autotile__kws_sim.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__autotile__run.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__baseline.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__baseline_v2.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__full_prompt_audit.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__kernel__ablation.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__kernel__runs__control16.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__dot4_nhwc.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__dot4_oc_major.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__dot4_ws_x4.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__dot8_nhwc.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__vmac_bcast16.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__vmac_bcast16_pad16.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__vmac_bcast16_tail.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__vmac_bcast4.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__vmac_bcast8.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__runs__vmac_joint_space_channel.json": u"kernel 枚举某一臂的旧代运行读数;汇总由 results/opt/kernel/summary.json 承担,这份是逐臂过程证据",
    "03_实验与结果/结构化记录/opt__kernel__summary.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__verify__formal_summary.json": u"优化轮的旧代审计/分析读数留档;代际由 rtl 指纹判,矩阵不为当前树重取",
    "03_实验与结果/结构化记录/opt__autotile__cifar_sim.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/opt__autotile__kws_sim.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_bisect.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_bisect_wave.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_directed_epvisco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_fallback_dbg.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_fallback_dbg2.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_fallback_dbg3.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_fallback_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_fallback_dbg5.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_fallback_native.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_fallback_noepv.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_mem_traps_epvisco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_profile.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_selftest.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/epv_selftest_asyncbd.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/epv_selftest_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/epv_selftest_dbg5.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_selftest_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_selftest_memsync0.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_selftest_postgen.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_selftest_randcheck.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/epv_selftest_syncbd.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/epv_selftest_syncdbg.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/epv_selftest_syncwave.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_control16.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_dot4_nhwc.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_dot4_oc_major.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_dot4_ws_x4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_dot8_nhwc.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_vmac_bcast16.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_vmac_bcast16_pad16.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_vmac_bcast16_tail.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_vmac_bcast4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_vmac_bcast8.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kernel_vmac_joint_space_channel.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__micro_bisect.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__misalign_bisect.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__nn_bench.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__nn_bench_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__nn_cifar.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/nn_cifar_asyncref.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__nn_net.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__corner_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p00_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p01_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p02_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p03_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p04_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p05_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p06_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p07_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p08_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p09_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p10_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rand__p11_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__breakpoint.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__breakpoint_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__breakpoint_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__csr.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__csr_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__csr_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__illegal.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__illegal_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__illegal_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__instret_overflow.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__instret_overflow_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__instret_overflow_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__lh-misaligned.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__lh-misaligned_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__lh-misaligned_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__lw-misaligned.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__lw-misaligned_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__lw-misaligned_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__ma_addr.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__ma_addr_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__ma_addr_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__ma_fetch.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__ma_fetch_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__ma_fetch_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__mcsr.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__mcsr_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__mcsr_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__pmpaddr.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__pmpaddr_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__pmpaddr_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sbreak.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sbreak_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sbreak_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__scall.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__scall_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__scall_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sh-misaligned.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sh-misaligned_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sh-misaligned_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__shamt.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__shamt_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__shamt_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sw-misaligned.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sw-misaligned_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__sw-misaligned_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__zicntr.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__zicntr_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32mi__zicntr_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__add.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__add_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__add_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__add_memsync0.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__add_postgen.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__addi.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__addi_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__addi_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__and.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__and_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__and_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__and_memsync0.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__andi.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__andi_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__andi_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__auipc.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__auipc_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__auipc_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__beq.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__beq_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__beq_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__beq_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__beq_memsync0.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bge_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bge_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bgeu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bgeu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bgeu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__blt.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__blt_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__blt_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bltu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bltu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bltu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bne.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bne_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__bne_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__fence_i.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__fence_i_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__fence_i_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__jal.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__jal_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__jal_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__jal_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__jal_memsync0.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__jal_postgen.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__jalr.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__jalr_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__jalr_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lb.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lb_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lb_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lb_memsync0.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lbu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lbu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lbu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ld_st.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__ld_st_dbg3.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__ld_st_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ld_st_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ld_st_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lh.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lh_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lh_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lhu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lhu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lhu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lui.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lui_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lui_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lw.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__lw_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lw_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__lw_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ma_data.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ma_data_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ma_data_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__or.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__or_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__or_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ori.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ori_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__ori_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sb.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__sb_dbg2.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__sb_dbg3.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__sb_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sb_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sb_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sb_memsync0.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sb_postgen.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sh.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__sh_dbg3.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__sh_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sh_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sh_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__simple.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__simple_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__simple_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sll.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sll_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sll_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slli.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slli_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slli_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slt.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slt_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slt_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slti.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slti_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__slti_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sltiu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sltiu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sltiu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sltu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sltu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sltu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sra.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sra_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sra_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srai.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srai_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srai_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srl.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srl_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srl_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srli.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srli_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__srli_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__st_ld.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__st_ld_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__st_ld_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sub.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sub_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sub_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sw.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__sw_dbg3.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/results/sim/rv32ui__sw_dbg4.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sw_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sw_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__sw_memsync0.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__xor.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__xor_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__xor_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__xori.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__xori_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32ui__xori_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__div.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__div_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__div_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__divu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__divu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__divu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mul.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mul_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mul_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulh.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulh_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulh_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulhsu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulhsu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulhsu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulhu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulhu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__mulhu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__rem.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__rem_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__rem_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__remu.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__remu_isco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__rv32um__remu_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__tmac_directed_epvisco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__tmac_directed_mainmerge.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__conv2_check_new.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__conv2_check_old.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_vmac4s_selftest.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_vmac4s_selftest_epvisco.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_vrf18_selftest.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__epv_vrf20_selftest.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__hi_test.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__kws_bench_kws.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/sim__nn_cifar_bcast16.json": u"旧代逐用例仿真读数留档(带它当时的 rtl 指纹);同代现役读数由矩阵重跑的 results/sim/ 无后缀归档或 bench/ 承担,这份只作历史对照与追溯",
    "03_实验与结果/结构化记录/night_road_next10__day12_vreq4_relu__production_epv_timeout_8m.json": u"第 12 天超时对比基线归档(带旧代 rtl 指纹);现役生产验证由 day12_vreq4_relu/summary.json 与 production_epv.json 承担",
    "03_实验与结果/结构化记录/delivery_completeness_20261206__acceptance_summary.json": u"12 月 6 日交付完备性验收摘要快照,后续已被第 13/14 天现役板端汇总取代",
    "03_实验与结果/结构化记录/night_road_next10__day12_vreq4_relu__summary.json": u"第 12 天 20 条扩展指令与 VREQ4.RELU 联合验证汇总,由 run_vreq4_relu.py 产出",
    "03_实验与结果/结构化记录/night_road_next10__day12_conv2_weight_buffer__summary.json": u"第 12 天 36 项只读权重缓冲验证汇总,由 make_report.py 产出",
    "03_实验与结果/结构化记录/night_road_next10__day14_resident_weight_buffer__summary.json": u"第 14 天常驻只读权重缓冲集成实测汇总,由 make_report.py 产出",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__timing__results__summary.json": u"第 15 天八来源 23,645 图物理实板周期汇总,由 measure_eight_sources.py 产出",
    "03_实验与结果/结构化记录/night_road_next10__day18_pipelined_road__summary.json": u"第 18 天 33 帧连续夜间实板双缓冲流水线实测汇总,由 pipelined_road_runner.py 产出",
    "03_实验与结果/结构化记录/nn_ternary.json": u"EPV.VDOT2T 真权重 BitNet-1.58b 分类头 10k 公测 + Verilator-ISS 锁步 + PYNQ-Z2 实板上硅读数,由 verify_ternary_layer.py 产出",
    "03_实验与结果/结构化记录/opt__autotile__tflm_compat.json": u"第 18 天 TFLite-Micro 逐通道量化参数零失配 ISS 验证读数,由 verify_tflm_compat.py 产出",
    "03_实验与结果/结构化记录/finals__graphs.json": u"tflite2epv 端到端微编译链 4 子图 11 样本 0 溢出 0 失配黄金 ISS 验证报告,由 tflite_bridge.py 产出",
    "03_实验与结果/结构化记录/night_road_next10__day19_night_lowlight_study__summary.json": u"夜间暗光定位前置拉伸 84 帧开发集 10 臂严谨消融门控定论(淘汰不污染量产,未触独立集),由 evaluate_lowlight.py 产出",
    "03_实验与结果/结构化记录/image_conv1_4x4_20261206__ab_4x4__ab_metrics.json": u"12 月 6 日 conv1 4x4 A/B 实板对比快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv1_4x4_20261206__byte_check__byte_check.json": u"12 月 6 日 conv1 4x4 字节一致性实测快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv1_4x4_20261206__candidate.json": u"12 月 6 日 conv1 4x4 候选生成与验证快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv1_opt_20261206__adopted_build_rebuild.json": u"12 月 6 日 conv1 4x3 采纳重建比对快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv1_opt_20261206__board_resident_cycle_summary.json": u"12 月 6 日 conv1 4x3 常驻板端周期汇总快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv1_opt_20261206__evidence__byte_check.json": u"12 月 6 日 conv1 4x3 字节一致性证据快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_6x2_20261206__adopted_build_rebuild.json": u"12 月 6 日 conv2 bias 复用采纳重建比对快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_6x2_20261206__board_cycle_summary.json": u"12 月 6 日 conv2 bias 复用板端周期汇总快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_6x2_20261206__board_vehicle333_bias_reuse_compare.json": u"12 月 6 日 333 车目标 bias 复用对比快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_6x2_20261206__byte_check_bias_reuse__byte_check.json": u"12 月 6 日 bias 复用字节校验快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_vrf18_20261206__board_batch_10x10_compat_standalone_compare.json": u"12 月 6 日 18-VRF 兼容实板批量对比快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_vrf18_20261206__board_vehicle333_4x4_compare.json": u"12 月 6 日 18-VRF 333 车目标对比快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_vrf18_20261206__byte_check__byte_check.json": u"12 月 6 日 18-VRF 字节一致性校验快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_vrf20_20261206__board_batch_12x12_compat_compare.json": u"12 月 6 日 20-VRF 12x12 兼容实板批量对比快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_vrf20_20261206__byte_check__byte_check.json": u"12 月 6 日 20-VRF 字节一致性校验快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_conv2_vrf26_20261206__ab_8x3__ab_metrics.json": u"12 月 6 日 26-VRF 8x3 试探对比快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_host_prep_20261206__cold_comparison.json": u"12 月 6 日主机图像准备冷对比实测快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_host_prep_20261206__entry_smoke.json": u"12 月 6 日主机入口冒烟实测快照,由 test_entry_cache.py 生成",
    "03_实验与结果/结构化记录/image_host_prep_20261206__paired_comparison.json": u"12 月 6 日主机图像准备配对实测快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_host_prep_20261206__task12_cold.json": u"12 月 6 日 Task12 冷对比实测快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_host_prep_20261206__task12_paired.json": u"12 月 6 日 Task12 配对对比实测快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_host_prep_20261206__task13_cold_n61.json": u"12 月 6 日 Task13 61 样本冷对比实测快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_host_prep_20261206__task13_paired.json": u"12 月 6 日 Task13 配对对比实测快照,已被第 13/14 天现役实板验证取代",
    "03_实验与结果/结构化记录/image_host_prep_20261206__validation.json": u"12 月 6 日主机图像准备验证汇总,由 validate_host_prep.py 生成",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__joint_measurement__results__summary.json": u"第 15 天 12 张 NAT 图三档 180 次连续请求联合实测耗时汇总,由 measure.py 生成",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__request_optimization__results__paired_analysis.json": u"第 15 天逐请求配对与有效框统计读数,由 analyze_requests.py 生成",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__request_optimization__results__summary.json": u"第 15 天多请求与连续不同图实板耗时汇总,由 summarize_performance.py 生成",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__request_optimization__results__output_validation.json": u"第 15 天请求协议选框与中文状态一致性核对结果,由 validate_outputs.py 生成",
}


FAMILY = (
    ("03_实验与结果/results/sim/shrink__",
     u"09-26 那轮缩例探针（把复现程序逐条删到最小）的逐发读数，由 flow/rt.py bench --tag 产出；"
     u"与当前树唯一的差是本轮改掉的 rtl/epv32_muldiv.v，故属旧代。矩阵不为当前树重跑这些"
     u"探针，现役结论由同名的无 tag 归档承担"),
    ("03_实验与结果/results/sim/signab__",
     u"09-26 有符号除法 A/B 两臂的逐发读数（把商与余数的符号处理退回旧行为那一臂），由"
     u" flow/rt.py bench --tag 产出；与当前树唯一的差是本轮改掉的 rtl/epv32_muldiv.v，故属旧代"),
    ("03_实验与结果/results/sim/rem2__",
     u"09-26 rem 除零那一格的 A/B 逐发读数（反例臂把 REM 退回返回 |被除数|），由 flow/rt.py"
     u" bench --tag 产出；与当前树唯一的差是本轮改掉的 rtl/epv32_muldiv.v，故属旧代"),
    ("03_实验与结果/results/sim/chainab__",
     u"09-26 链式 A/B（一次改动多臂对照）留下的逐发读数，由 flow/rt.py bench --tag 产出；"
     u"与当前树唯一的差是本轮改掉的 rtl/epv32_muldiv.v，故属旧代"),
    ("03_实验与结果/results/sim/minimal__",
     u"09-26 最小复现程序的一发读数（定位过程证据，不是结论），由 flow/rt.py bench --tag 产出；"
     u"与当前树唯一的差是本轮改掉的 rtl/epv32_muldiv.v，故属旧代"),
)


def reason_for(rel):

    if rel in REASONS:
        return REASONS[rel]
    for pre, why in FAMILY:
        if rel.startswith(pre):
            return why
    return None

PRODUCED_BY = {
    "03_实验与结果/结构化记录/profiler__verified__verified_telemetry.json": "02_验证与工具/性能分析Profiler/export_verified_streams.py",
    "03_实验与结果/结构化记录/opt__dse__simulation.json": "02_验证与工具/工具脚本/run_dse.py",
    "03_实验与结果/结构化记录/compliance__rv32ui.json": "rv32ui",
    "03_实验与结果/结构化记录/compliance__rv32um.json": "rv32um",
    "03_实验与结果/结构化记录/compliance__rv32mi.json": "rv32mi",
    "03_实验与结果/结构化记录/cifar10_int8.json": "cifar10_net",
    "03_实验与结果/结构化记录/mem_sensitivity.json": "mem_sensitivity",
    "03_实验与结果/结构化记录/iss__selftest.json": "iss_selftest",
    "03_实验与结果/结构化记录/opt__automation_health.json": "02_验证与工具/工具脚本/check_automation_health.py",
    "03_实验与结果/结构化记录/opt__autotile__run.json": "02_验证与工具/编译器AutoTile/runner.py",
    "03_实验与结果/结构化记录/opt__verify__formal_summary.json": "02_验证与工具/流程脚本/run_epv_formal.py",
    "03_实验与结果/结构化记录/night_road_next10__day12_vreq4_relu__summary.json": "03_实验与结果/实验脚本/night_road_next10__day12_vreq4_relu__run_vreq4_relu.py",
    "03_实验与结果/结构化记录/night_road_next10__day12_conv2_weight_buffer__summary.json": "03_实验与结果/实验脚本/night_road_next10__day12_conv2_weight_buffer__make_report.py",
    "03_实验与结果/结构化记录/night_road_next10__day14_resident_weight_buffer__summary.json": "03_实验与结果/实验脚本/night_road_next10__day14_resident_weight_buffer__make_report.py",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__timing__results__summary.json": "03_实验与结果/实验脚本/night_road_next10__day15_release__timing__measure_eight_sources.py",
    "03_实验与结果/结构化记录/night_road_next10__day18_pipelined_road__summary.json": "02_验证与工具/工具脚本/pipelined_road_runner.py",
    "03_实验与结果/结构化记录/nn_ternary.json": "02_验证与工具/编译器AutoTile/verify_ternary_layer.py",
    "03_实验与结果/结构化记录/opt__autotile__tflm_compat.json": "02_验证与工具/编译器AutoTile/verify_tflm_compat.py",
    "03_实验与结果/结构化记录/finals__graphs.json": "02_验证与工具/编译器AutoTile/tflite_bridge.py",
    "03_实验与结果/结构化记录/night_road_next10__day19_night_lowlight_study__summary.json": "03_实验与结果/实验脚本/night_road_next10__day19_night_lowlight_study__evaluate_lowlight.py",
    "03_实验与结果/结构化记录/image_host_prep_20261206__entry_smoke.json": "03_实验与结果/实验脚本/image_host_prep_20261206__test_entry_cache.py",
    "03_实验与结果/结构化记录/image_host_prep_20261206__validation.json": "03_实验与结果/实验脚本/image_host_prep_20261206__validate_host_prep.py",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__joint_measurement__results__summary.json": "03_实验与结果/实验脚本/night_road_next10__day15_release__joint_measurement__measure.py",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__request_optimization__results__paired_analysis.json": "03_实验与结果/实验脚本/night_road_next10__day15_release__request_optimization__analyze_requests.py",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__request_optimization__results__summary.json": "03_实验与结果/实验脚本/night_road_next10__day15_release__request_optimization__summarize_performance.py",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__request_optimization__results__output_validation.json": "03_实验与结果/实验脚本/night_road_next10__day15_release__request_optimization__validate_outputs.py",
}


_DAY13_CUR = "03_实验与结果/结构化记录/night_road_next10__day13_board_validation__board_run_summary.json"
FROZEN = {
    "03_实验与结果/结构化记录/delivery_completeness_20261206__acceptance_summary.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv1_4x4_20261206__ab_4x4__ab_metrics.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv1_4x4_20261206__byte_check__byte_check.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv1_4x4_20261206__candidate.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv1_opt_20261206__adopted_build_rebuild.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv1_opt_20261206__board_resident_cycle_summary.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv1_opt_20261206__evidence__byte_check.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_6x2_20261206__adopted_build_rebuild.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_6x2_20261206__board_cycle_summary.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_6x2_20261206__board_vehicle333_bias_reuse_compare.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_6x2_20261206__byte_check_bias_reuse__byte_check.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_vrf18_20261206__board_batch_10x10_compat_standalone_compare.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_vrf18_20261206__board_vehicle333_4x4_compare.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_vrf18_20261206__byte_check__byte_check.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_vrf20_20261206__board_batch_12x12_compat_compare.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_vrf20_20261206__byte_check__byte_check.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_conv2_vrf26_20261206__ab_8x3__ab_metrics.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_host_prep_20261206__cold_comparison.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_host_prep_20261206__paired_comparison.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_host_prep_20261206__task12_cold.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_host_prep_20261206__task12_paired.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_host_prep_20261206__task13_cold_n61.json": _DAY13_CUR,
    "03_实验与结果/结构化记录/image_host_prep_20261206__task13_paired.json": _DAY13_CUR,
}


def write_registry():
    cur = current_tree()
    objs = census(load_payloads(), cur)
    cite = cited_paths()
    steps = step_names()
    need = needs_registration(objs, cite)
    no_reason = [r for r in need if reason_for(r) is None]
    if no_reason:
        die("有 %d 份需要登记的归档在 REASONS 里没有我写的理由: %s"
            % (len(no_reason), ", ".join(no_reason[:8])))
    entries = []
    for rel, (cls, head) in sorted(need.items()):
        e = {"path": rel, "class": cls, "reason": reason_for(rel),
             "cited_by": sorted(set(cite.get(rel, [])))[:5]}
        if cls == "historical":
            e["generation_head"] = head
        elif cls == "unsigned":
            if rel in FROZEN:
                e["supersedes"] = FROZEN[rel]
                entries.append(e)
                continue
            st = PRODUCED_BY.get(rel, "")
            if not producer_exists(st, steps):
                die("无指纹归档 %s 的 PRODUCED_BY 给 produced_by=%r, 但它既不在 run_all 步表里, "
                    u"也不是包内真的存在的脚本 —— 这句话要么是我编的, 要么步骤/脚本改过名" % (rel, st))
            e["produced_by"] = st
        entries.append(e)
    doc = {"schema": "epv32.historical_archives.v1",
           "note": (u"03_实验与结果/results/ 归档的读数类别登记表。historical=旧代取到、矩阵不为当前树重取；"
                    u"unsigned=不记逐文件 rtl 全串、新鲜度由别的键或别的步骤保证。"
                    u"类别/代前缀/produced_by 一律由 tools/historical_archives.py 现填并复核，不要手改本文件。"),
           "current_tree_head": cur["epv32_core.v"][:STRONG_HEAD],
           "entries": entries}
    with io.open(os.path.join(ROOT, REGISTRY), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print("HIST_REGISTRY_WROTE entries=%d historical=%d unsigned=%d unreadable=%d current_tree_head=%s -> %s"
          % (len(entries), sum(1 for e in entries if e["class"] == "historical"),
             sum(1 for e in entries if e["class"] == "unsigned"),
             sum(1 for e in entries if e["class"] == "unreadable"),
             doc["current_tree_head"], REGISTRY))
    return 0


CASES = ["positive_control", "unregistered_historical", "class_swapped",
         "entry_for_current_is_bogus", "thin_reason", "bad_produced_step",
         "no_producer_field", "unsigned_without_producer_script",
         "cited_unsigned_unregistered", "registry_absent", "empty_census_denominator",
         "ghost_entry", "duplicate_entry", "wrong_generation_head",
         "head_form_matches_current", "head_form_mismatch_is_historical",
         "prefix_too_short_is_historical", "unreadable_must_be_registered",
         "frozen_supersedes_current_ok", "frozen_supersedes_not_current", "frozen_supersedes_ghost"]


def selftest():
    cur = {"epv32_core.v": "ab" * 32, "epv32_alu.v": "cd" * 32}
    OLD = "dd" * 32
    p_cur = {"rtl_sha256": {"epv32_core.v": cur["epv32_core.v"], "epv32_alu.v": cur["epv32_alu.v"]}}
    p_old = {"rtl_sha256": {"epv32_core.v": OLD, "epv32_alu.v": cur["epv32_alu.v"]}}
    p_plain = {"suite": "rv32ui", "all_pass": True, "n_tests": 42}
    p_head_ok = {"rtl_sha256_head": cur["epv32_core.v"][:16]}
    p_head_bad = {"rtl_sha256_head": "ee" * 16}
    p_short = {"rtl_sha256_head": "ababab"}
    payloads = {"03_实验与结果/results/cur.json": p_cur, "03_实验与结果/results/hist.json": p_old, "03_实验与结果/results/plain.json": p_plain}
    objs = census(payloads, cur)
    cite = {"03_实验与结果/results/cur.json": ["README.md"], "03_实验与结果/results/hist.json": [u"附件A.md"],
            "03_实验与结果/results/plain.json": ["README.md"]}
    steps = ["rv32ui", "doc_gate"]
    producers = {"03_实验与结果/results/plain.json": ["rt.py"], "03_实验与结果/results/hist.json": [], "03_实验与结果/results/cur.json": []}

    def ent(path, cls, reason, head=None, by=None):
        e = {"path": path, "class": cls, "reason": reason}
        if head:
            e["generation_head"] = head
        if by:
            e["produced_by"] = by
        return e

    good = {"entries": [
        ent("03_实验与结果/results/hist.json", "historical", u"旧代二分定位读数,矩阵不为当前树重取它", head="dd" * 8),
        ent("03_实验与结果/results/plain.json", "unsigned", u"由 rv32ui 步骤产出并随矩阵刷新", by="rv32ui")]}
    exists = lambda p: p not in ("03_实验与结果/results/nope.json", "03_实验与结果/results/nowhere.json")

    def run(pl, registry, cs=None, pr=producers, ob=None):
        o = ob if ob is not None else census(pl, cur)
        return audit(registry, o, cs if cs is not None else cite, steps, pr, exists)

    probes = []

    def add(name, probs, cond, dbg):
        probes.append((name, bool(cond) and not any(x.startswith("内部错误") for x in probs), dbg))

    p, s = run(payloads, good)
    add("positive_control", p, p == [], p)
    p, s = run(payloads, {"entries": [good["entries"][1]]})
    add("unregistered_historical", p, any(x.startswith("UNREGISTERED results/hist.json") for x in p), p)
    swapped = {"entries": [ent("03_实验与结果/results/hist.json", "unsigned", u"旧代二分定位读数,矩阵不为当前树重取它", by="rv32ui"),
                           good["entries"][1]]}
    p, s = run(payloads, swapped)
    add("class_swapped", p, any(x.startswith("CLASS results/hist.json") for x in p), p)
    p, s = run(payloads, {"entries": good["entries"] + [ent("03_实验与结果/results/cur.json", "historical", u"拿当前树的读数盖一个历史章, 这句够长", head="dd" * 8)]})
    add("entry_for_current_is_bogus", p, any(x.startswith("BOGUS results/cur.json") for x in p), p)
    p, s = run(payloads, {"entries": [ent("03_实验与结果/results/hist.json", "historical", u"TODO", head="dd" * 8), good["entries"][1]]})
    add("thin_reason", p, any(x.startswith("THIN-REASON") for x in p), p)
    p, s = run(payloads, {"entries": [good["entries"][0], ent("03_实验与结果/results/plain.json", "unsigned", u"由某步骤产出并随矩阵刷新", by="no_such_step")]})
    add("bad_produced_step", p, any("BAD-PRODUCER" in x and "no_such_step" in x for x in p), p)
    p, s = run(payloads, {"entries": [good["entries"][0], ent("03_实验与结果/results/plain.json", "unsigned", u"由某步骤产出并随矩阵刷新")]})
    add("no_producer_field", p, any(x.startswith("NO-TRACE") for x in p), p)
    frozen_ok = {"entries": [good["entries"][0],
                             dict(ent("03_实验与结果/results/plain.json", "unsigned", u"这一份没人重写, 由现役归档取代"),
                                  supersedes="03_实验与结果/results/cur.json")]}
    p, s = run(payloads, frozen_ok)
    add("frozen_supersedes_current_ok", p, p == [], p)
    frozen_bad = {"entries": [good["entries"][0],
                              dict(ent("03_实验与结果/results/plain.json", "unsigned", u"这一份没人重写, 由现役归档取代"),
                                   supersedes="03_实验与结果/results/hist.json")]}
    p, s = run(payloads, frozen_bad)
    add("frozen_supersedes_not_current", p, any("SUPERSEDES-STALE" in x for x in p), p)
    frozen_ghost = {"entries": [good["entries"][0],
                                dict(ent("03_实验与结果/results/plain.json", "unsigned", u"这一份没人重写, 由现役归档取代"),
                                     supersedes="03_实验与结果/results/nowhere.json")]}
    p, s = run(payloads, frozen_ghost)
    add("frozen_supersedes_ghost", p, any("SUPERSEDES-GHOST" in x for x in p), p)
    p, s = run(payloads, good, pr={})
    add("unsigned_without_producer_script", p, any(x.startswith("NO-SCRIPT") for x in p), p)
    p, s = run(payloads, {"entries": [good["entries"][0]]})
    add("cited_unsigned_unregistered", p, any(x.startswith("UNREGISTERED results/plain.json") for x in p), p)
    p, s = run(payloads, None)
    add("registry_absent", p, any("缺登记表" in x for x in p), p)
    p, s = run({}, {"entries": []}, cs={})
    add("empty_census_denominator", p, any("解析面塌了" in x for x in p), p)
    p, s = run(payloads, {"entries": good["entries"] + [ent("03_实验与结果/results/nope.json", "historical", u"盘上根本没有的一份", head="dd" * 8)]})
    add("ghost_entry", p, any(x.startswith("GHOST results/nope.json") for x in p), p)
    dup = good["entries"] + [dict(good["entries"][0])]
    p, s = run(payloads, {"entries": dup})
    add("duplicate_entry", p, any("重复登记" in x for x in p), p)
    p, s = run(payloads, {"entries": [ent("03_实验与结果/results/hist.json", "historical", u"旧代二分定位读数,矩阵不为当前树重取它", head="ee" * 8), good["entries"][1]]})
    add("wrong_generation_head", p, any(x.startswith("GEN results/hist.json") for x in p), p)
    p, s = run({"03_实验与结果/results/h.json": p_head_ok}, {"entries": []}, cs={})
    add("head_form_matches_current", p, s.get("current") == 1 and p == [], (p, s))
    p, s = run({"03_实验与结果/results/h.json": p_head_bad}, {"entries": []}, cs={})
    add("head_form_mismatch_is_historical", p, s.get("historical") == 1, (p, s))
    p, s = run({"03_实验与结果/results/h.json": p_short}, {"entries": []}, cs={})
    add("prefix_too_short_is_historical", p, s.get("historical") == 1, (p, s))
    pl2 = dict(payloads)
    pl2["03_实验与结果/results/broken.json"] = None
    p, s = run(pl2, good)
    add("unreadable_must_be_registered", p, any(x.startswith("UNREGISTERED results/broken.json") for x in p), p)

    names = set(n for n, _, _ in probes)
    missing = [c for c in CASES if c not in names]
    fails = [n for n, hit, _ in probes if not hit] + ["declared_not_run:" + c for c in missing]
    for n, hit, dbg in probes:
        print("[fixture] %-34s %s" % (n, "bites as expected" if hit else "FAIL %s" % (dbg,)))
    for c in missing:
        print("[fixture] %-34s FAIL 这一条声明了但根本没跑到" % c)
    total = len(probes)
    if fails:
        print("HIST_ARCHIVE_SELFTEST FAIL fails=%d/%d %s" % (len(fails), total, ",".join(fails)))
        return 1
    print("HIST_ARCHIVE_SELFTEST OK %d/%d" % (total, total))
    return 0


def main(argv):
    if "--selftest" in argv:
        return selftest()
    if "--write-registry" in argv:
        rc = write_registry()
        if rc:
            return rc
    cur = current_tree()
    payloads = load_payloads()
    objs = census(payloads, cur)
    reg = None
    rp = os.path.join(ROOT, REGISTRY)
    if os.path.isfile(rp):
        reg = json.load(io.open(rp, encoding="utf-8"))
    cite = cited_paths()
    steps = step_names()
    producers = {rel: producer_scripts_naming(os.path.basename(rel))
                 for rel, info in objs.items() if info["class"] == "unsigned"}
    problems, stats = audit(reg, objs, cite, steps, producers,
                            lambda p: os.path.isfile(os.path.join(ROOT, p)))
    detail = io.open(os.path.join(ROOT, DETAIL), "w", encoding="utf-8")
    detail.write(u"current_tree_head=%s\n" % cur["epv32_core.v"][:STRONG_HEAD])
    detail.write(u"stats=%s\n\n== 登记在案的每一条 ==\n" % json.dumps(stats, sort_keys=True))
    for e in (reg or {}).get("entries", []):
        detail.write(u"%-42s %-11s gen=%-16s produced_by=%-16s cited_by=%s\n  理由: %s\n" % (
            e.get("path"), e.get("class"), e.get("generation_head", "-"),
            e.get("produced_by", "-"), ",".join(e.get("cited_by", []) or ["-"]), e.get("reason")))
    detail.write(u"\n== 走查判 historical 的每一份与它记的代 ==\n")
    for rel, info in sorted(objs.items()):
        if info["class"] == "historical":
            detail.write(u"%-42s gen=%-16s %s\n" % (rel, info["head"], "; ".join(info["bad"])))
    detail.write(u"\n== 无指纹归档各自被哪些脚本命名 ==\n")
    for rel, hits in sorted(producers.items()):
        detail.write(u"%-42s %s\n" % (rel, ",".join(hits) if hits else "(没有脚本写这个名字)"))
    verdict = ("HIST_ARCHIVE_%s objects=%d current=%d historical=%d unsigned=%d "
               "cited_unsigned=%d weak_heads=%d registered=%d unregistered=%d bogus=%d problems=%d" % (
        "OK" if not problems else "FAIL",
        stats.get("objects", 0), stats.get("current", 0), stats.get("historical", 0),
        stats.get("unsigned", 0), stats.get("cited_unsigned", 0), stats.get("weak_heads", 0),
        stats.get("registered", 0),
        sum(1 for p in problems if p.startswith("UNREGISTERED")),
        sum(1 for p in problems if p.startswith(("BOGUS", "GHOST", "CLASS", "GEN", "THIN",
                                                 "NO-TRACE", "NO-SCRIPT", "BAD-PRODUCER",
                                                 "SUPERSEDES-GHOST", "SUPERSEDES-STALE", "REGISTRY"))),
        len(problems)))
    if problems:
        detail.write(u"\n== 问题 ==\n")
        for p in problems:
            detail.write(u"PROBLEM " + p + u"\n")


    detail.write(u"\n== 判决 ==\n" + verdict + u"\n")
    detail.close()
    for p in problems[:15]:
        sys.stderr.write(p + "\n")
    print(verdict)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
