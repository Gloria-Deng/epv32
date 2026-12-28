#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第三方许可证收编门（评审 P2-18）：把随包分发的每个第三方组件的许可证**全文**。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join("04_数据与参考/许可证与来源", "THIRD_PARTY_LICENSES")
MSYS = r"E:\msys64\ucrt64\share\licenses"


COMPONENTS = [
    {"name": "yosys", "role": "综合与等价核对", "spdx": "ISC",
     "dir": os.path.join(MSYS, "yosys"), "files": ["LICENSE"]},
    {"name": "verilator", "role": "周期精确仿真台（tb/sim_main.cpp 的宿主）",
     "spdx": "随包这份是 LGPL-3.0 全文（上游另列 Artistic-2.0 为可选许可，"
             "但本机安装树里只有 LGPL 那一份 → 未随包）",
     "dir": os.path.join(MSYS, "verilator"), "files": ["LICENSE"]},
    {"name": "binutils", "role": "交叉汇编与链接（as/ld，rv32im 目标）",
     "spdx": "GPL 系四份全文（COPYING=GPL-2.0、COPYING3=GPL-3.0 及两份 "
             "LGPL 版本），以随包文本为准",
     "dir": os.path.join(MSYS, "binutils"),
     "files": ["COPYING", "COPYING3", "COPYING.LIB", "COPYING3.LIB"]},
    {"name": "gcc", "role": "交叉 C 编译器与 libgcc",
     "spdx": "GPL-3.0 + GCC Runtime Library Exception 3.1（两份都随包）",
     "dir": os.path.join(MSYS, "gcc"),
     "files": ["COPYING3", "COPYING.RUNTIME"]},
    {"name": "mingw-crt", "role": "本机宿主侧运行时（Verilator 产物的 C 运行时）",
     "spdx": "ZPL-2.1（文件自陈：其中被显著标注为 Public Domain / BSD / LGPL "
             "的部分按各自许可）",
     "dir": os.path.join(MSYS, "crt"), "files": ["COPYING"]},
    {"name": "riscv-tests", "role": "官方合规套件（ISA 三套件用例来源）",
     "spdx": "BSD-3-Clause（UC Berkeley Regents 文本，三条条件齐全）",
     "dir": os.path.join(ROOT, "04_数据与参考/许可证与来源", "riscv-tests"), "files": ["LICENSE"]},
    {"name": "newlib", "role": "裸机 libc（-nostdlib 下仍取它的头与启动件）",
     "spdx": "newlib/libgloss 多许可文本（BSD 风格、GPL/LGPL 与厂商特款，以随包全文为准）",


     "dir": os.path.join(ROOT, "04_数据与参考/许可证与来源", "license_sources", "newlib-4.6.0"),
     "files": ["COPYING", "COPYING.LIB", "COPYING.LIBGLOSS",
               "COPYING.NEWLIB", "COPYING3", "COPYING3.LIB"],
     "source_url": "https://github.com/cygwin/cygwin",
     "source_commit": "ca212ac67a4fb08d168dd7c431ef16e1968e0903",
     "source_version": "newlib 4.6.0"},
    {"name": "speech-commands", "role": "KWS 的 Speech Commands v0.02 音频数据",
     "spdx": "CC-BY-4.0",
     "dir": os.path.join(ROOT, "04_数据与参考/许可证与来源", "license_sources", "speech-commands"),
     "files": ["CC-BY-4.0.txt"],
     "source_url": "https://creativecommons.org/licenses/by/4.0/legalcode.txt",
     "source_version": "CC BY 4.0 International"},
]


UNAVAILABLE_OK = {}

MANIFEST_NAME = "manifest.json"


FIXTURE_NAMES = ("positive-control", "missing", "undeclared", "stray-declaration",
                 "corrupt", "denominator", "zero-copied", "real-tree")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def audit(root, write=True, expected_override=None):
    recs, problems = [], []
    out_dir = os.path.join(root, OUT_DIR)
    for comp in COMPONENTS:
        for fn in comp["files"]:
            src = os.path.join(comp["dir"], fn)
            dst = os.path.join(out_dir, comp["name"], fn)
            rel_src = src.replace("\\", "/")
            rec = {"component": comp["name"], "file": fn, "source": rel_src,
                   "delivered": os.path.join(OUT_DIR, comp["name"], fn).replace("\\", "/")}
            for key in ("source_url", "source_commit", "source_version"):
                if comp.get(key):
                    rec[key] = comp[key]
            if not os.path.isfile(src):
                reason = UNAVAILABLE_OK.get(comp["name"])
                if reason and reason.strip():
                    rec["status"] = "DECLARED_UNAVAILABLE"
                    rec["reason"] = reason

                    if os.path.isfile(dst):
                        problems.append(
                            "[STALE-COPY] %s 已声明拿不到全文, 但包内仍留有 %s"
                            % (comp["name"], rec["delivered"]))
                elif comp["name"] in UNAVAILABLE_OK:
                    rec["status"] = "UNDECLARED"
                    problems.append(
                        "[UNDECLARED] %s 在 UNAVAILABLE_OK 里列了名但理由为空 —— "
                        "豁免必须带一句可反驳的理由" % comp["name"])
                else:
                    rec["status"] = "MISSING"
                    problems.append("[MISSING] 安装树里找不到 %s" % rel_src)
                recs.append(rec)
                continue
            if comp["name"] in UNAVAILABLE_OK:


                problems.append(
                    "[STRAY-DECLARATION] %s 在 UNAVAILABLE_OK 里声明拿不到，但源其实"
                    "在 %s —— 要么删掉这条声明，要么解释为什么仍不随包" %
                    (comp["name"], rel_src))
            if write:
                if not os.path.isdir(os.path.dirname(dst)):
                    os.makedirs(os.path.dirname(dst))
                shutil.copyfile(src, dst)
            s_sha, d_sha = sha(src), (sha(dst) if os.path.isfile(dst) else None)
            s_sz, d_sz = os.path.getsize(src), (os.path.getsize(dst)
                                                if os.path.isfile(dst) else -1)
            rec["sha256"] = s_sha
            rec["bytes"] = s_sz
            if not os.path.isfile(dst):


                rec["status"] = "NOT-DELIVERED"
                problems.append("[NOT-DELIVERED] %s 在包内缺失（跑一次不带 --check 的"
                                "收编即可）: %s" % (comp["name"], rec["delivered"]))
            elif s_sha != d_sha or s_sz != d_sz:
                rec["status"] = "CORRUPT"
                problems.append(
                    "[CORRUPT] %s 两侧不一致 src=%s/%d dst=%s/%d"
                    % (comp["name"], (d_sha or "")[:12], s_sz,
                       (d_sha or "")[:12], d_sz))
            else:
                rec["status"] = "COPIED" if write else "VERIFIED"
            recs.append(rec)
    expected = (sum(len(c["files"]) for c in COMPONENTS)
                if expected_override is None else expected_override)
    if len(recs) != expected:
        problems.append("[DENOMINATOR] 声明 %d 条但只记录 %d 条"
                        % (expected, len(recs)))
    got = [r for r in recs if r["status"] in ("COPIED", "VERIFIED")]
    if not got:
        problems.append("[ZERO-COPIED] 一个许可证全文都没收到 —— 不许判绿"
                        "（这是登记簿塌了，不是本包合规）")
    return recs, problems


def orphan_scan(root):
    out_dir = os.path.join(root, OUT_DIR)
    listed = set()


    for comp in COMPONENTS:
        for fn in comp["files"]:
            listed.add(os.path.join(OUT_DIR, comp["name"], fn).replace("\\", "/"))
    orphans = []
    for dirpath, _dirs, files in os.walk(out_dir):
        for fn in files:
            rel = os.path.relpath(os.path.join(dirpath, fn), root).replace("\\", "/")
            if rel not in listed and fn != MANIFEST_NAME and not fn.endswith(".md"):
                orphans.append(rel)
    return sorted(orphans)


def write_outputs(root, recs):
    counts = {}
    for r in recs:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    man = {"counting_basis": "本次运行逐条现算; 期望条数由 COMPONENTS 的 files 求和",
           "components_declared": len(COMPONENTS),
           "files_expected": sum(len(c["files"]) for c in COMPONENTS),
           "files_recorded": len(recs),
           "status_counts": counts,
           "entries": recs}
    out_dir = os.path.join(root, OUT_DIR)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    io.open(os.path.join(out_dir, MANIFEST_NAME), "w", encoding="utf-8",
            newline="\n").write(json.dumps(man, ensure_ascii=False, indent=1))


    L = [u"# 第三方组件许可证随包情况", "",
         u"本目录由 `python tools/third_party_licenses.py` 生成，登记表是 "
         + "`%s`。这里的每一份文本都从本机安装树或随包保存的上游固定快照逐字节复制，" % MANIFEST_NAME,
         u"复制后立刻比对两侧 sha256 与字节数；不一致即判 `CORRUPT`，",
         u"本机确实没有全文的组件走 `DECLARED_UNAVAILABLE` 并**必须带一句理由** —— "
         u"没有任何一份文本是凭记忆写的。", "",
         u"| 组件 | 用途 | 许可证标识 | 状态 | 随包文件 | 字节 | sha256 前 12 位 |",
         u"|---|---|---|---|---|---|---|"]
    by_name = {}
    for r in recs:
        by_name.setdefault(r["component"], []).append(r)
    for comp in COMPONENTS:
        rs = by_name.get(comp["name"], [])
        st = rs[0]["status"] if rs else "NOT-RECORDED"
        for k, r in enumerate(rs):
            L.append(u"| %s | %s | %s | %s | `%s` | %s | %s |" % (
                comp["name"] if k == 0 else u"〃",
                comp["role"] if k == 0 else u"〃",
                (comp["spdx"] if k == 0 else u"〃").replace(u"|", u"\\|"),
                r["status"], r["delivered"],
                r.get("bytes", u"—"), (r.get("sha256") or u"—")[:12]))
        if st == "DECLARED_UNAVAILABLE":
            L.append(u"|  |  |  |  |  |  | 理由：%s |" % rs[0]["reason"])
    L += [u"", u"复跑与核验：", "",
          u"```",
          u"python tools/third_party_licenses.py            # 收编并自证",
          u"python tools/third_party_licenses.py --check     # 只核, 不复写",


          u"python tools/third_party_licenses.py --selftest  # 跑 %d 条夹具"
          u"（含双向注入）, 末行 LICENSE_SELFTEST_OK N/N" % len(FIXTURE_NAMES),
          u"```", ""]
    io.open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8",
            newline="\n").write(u"\n".join(L))
    return counts


def selftest():
    global COMPONENTS, UNAVAILABLE_OK
    fails, ran = [], set()
    box = tempfile.mkdtemp(prefix="lic_selftest_")
    saved = (COMPONENTS, UNAVAILABLE_OK)
    try:
        good_dir = os.path.join(box, "src", "good")
        stray_dir = os.path.join(box, "src", "stray")
        os.makedirs(good_dir)
        os.makedirs(stray_dir)
        io.open(os.path.join(good_dir, "LICENSE"), "w",
                encoding="utf-8").write("ISC license text\n")
        io.open(os.path.join(stray_dir, "LICENSE"), "w",
                encoding="utf-8").write("actually on disk\n")
        COMPONENTS = [
            {"name": "good", "role": "正对照", "spdx": "ISC",
             "dir": good_dir, "files": ["LICENSE"]},
            {"name": "absent", "role": "源不存在且没声明", "spdx": "X",
             "dir": os.path.join(box, "src", "absent"), "files": ["LICENSE"]},
            {"name": "declared", "role": "列名但理由为空", "spdx": "Y",
             "dir": os.path.join(box, "src", "declared"), "files": ["LICENSE"]},
            {"name": "stray", "role": "声明拿不到但源在", "spdx": "Z",
             "dir": stray_dir, "files": ["LICENSE"]},
        ]
        UNAVAILABLE_OK = {"declared": "   ", "stray": "本机拿不到（其实拿得到）"}
        recs, probs = audit(box, write=True)
        st = {r["component"]: r["status"] for r in recs}
        if st.get("good") not in ("COPIED", "VERIFIED"):
            fails.append("正对照没收到全文: %r" % st)
        else:
            ran.add("positive-control")
        if not any(p.startswith("[MISSING]") for p in probs):
            fails.append("源不存在却没判 MISSING: %r" % probs[:3])
        else:
            ran.add("missing")
        if not any(p.startswith("[UNDECLARED]") for p in probs):
            fails.append("列名而理由为空却没开火: %r" % probs[:3])
        else:
            ran.add("undeclared")
        if not any(p.startswith("[STRAY-DECLARATION]") for p in probs):
            fails.append("声明过期（源其实在）却没开火: %r" % probs[:3])
        else:
            ran.add("stray-declaration")

        gp = os.path.join(box, OUT_DIR, "good", "LICENSE")
        io.open(gp, "w", encoding="utf-8").write("ISC license texk\n")
        _r2, p2 = audit(box, write=False)
        if not any(p.startswith("[CORRUPT]") for p in p2):
            fails.append("包内副本被改一字节而只核模式没判 CORRUPT")
        else:
            ran.add("corrupt")

        _r3, p3 = audit(box, write=False, expected_override=99)
        if not any(p.startswith("[DENOMINATOR]") for p in p3):
            fails.append("分母守卫没开火（记录数 != 声明数）")
        else:
            ran.add("denominator")

        COMPONENTS = []
        _r4, p4 = audit(box, write=False)
        if not any(p.startswith("[ZERO-COPIED]") for p in p4):
            fails.append("一条全文都没收到却判成了绿")
        else:
            ran.add("zero-copied")
    finally:
        COMPONENTS, UNAVAILABLE_OK = saved
        shutil.rmtree(box, ignore_errors=True)

    recs3, probs3 = audit(ROOT, write=False)
    n_real = sum(1 for r in recs3 if r["status"] == "VERIFIED")
    if n_real == 0:
        fails.append("真实树一条 VERIFIED 都没有: %r" % [r["status"] for r in recs3])
    elif any(p.startswith("[ZERO-COPIED]") for p in probs3):
        fails.append("真实树被判 ZERO-COPIED —— 安装树没装全")
    else:
        ran.add("real-tree")
    never = sorted(set(FIXTURE_NAMES) - ran)
    if never:
        fails.append("这些夹具根本没跑到（等于这条判据是潜伏版）: %s" % never)
    print("FIXTURES ran=%d expected=%d real_verified=%d" % (
        len(ran), len(FIXTURE_NAMES), n_real))
    for f in fails:
        print("LICENSE-SELFTEST-FAIL %s" % f)
    if fails:
        return 1
    print("LICENSE_SELFTEST_OK %d/%d (%s)"
          % (len(ran), len(FIXTURE_NAMES), ", ".join(FIXTURE_NAMES)))
    return 0


def main():
    os.chdir(ROOT)
    if "--selftest" in sys.argv:
        return selftest()
    check = "--check" in sys.argv
    recs, probs = audit(ROOT, write=not check)
    counts = {} if check else write_outputs(ROOT, recs)
    orphans = orphan_scan(ROOT)
    for r in recs:
        print("LIC %-22s %-8s bytes=%-8s %s" % (
            r["component"] + "/" + r["file"], r["status"],
            r.get("bytes", "-"), (r.get("sha256") or "-")[:12]))
    for p in probs:
        print("LIC-PROBLEM %s" % p)
    for o in orphans:
        print("LIC-ORPHAN %s (在包内但不在登记表)" % o)
    n_ok = sum(1 for r in recs if r["status"] in ("COPIED", "VERIFIED"))
    n_dec = sum(1 for r in recs if r["status"] == "DECLARED_UNAVAILABLE")
    tail = ("checked" if check else "copied")
    if probs or orphans:
        print("LICENSE_GATE_FAILED %s=%d declared_unavailable=%d problems=%d "
              "orphans=%d" % (tail, n_ok, n_dec, len(probs), len(orphans)))
        return 1
    print("LICENSE_GATE_OK %s=%d declared_unavailable=%d problems=0 orphans=0 "
          "expected=%d" % (tail, n_ok, n_dec,
                           sum(len(c["files"]) for c in COMPONENTS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
