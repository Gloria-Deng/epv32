# -*- coding: utf-8 -*-
"""把「门禁自己印的夹具条数是不是它自己清单算出来的」收成一条门。"""
from __future__ import print_function

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DETAIL = os.path.join("03_实验与结果/results", "logs", "fixture_claims.txt")

LIST_RE = re.compile(r"^(?P<name>[A-Z][A-Z0-9_]{2,})\s*=\s*[\[(](?P<body>.*?)[\])]",
                     re.M | re.S)
LIST_NAME_OK = re.compile(r"NAMES|CASES|FIXTURE")
STR_RE = re.compile(r'"[^"]+"')
PRINT_RE = re.compile(r'print\(\s*"([A-Z][A-Z0-9_]{4,})[^"]*?'
                     r'(\d+|%d|%s|\(?\w+\)s)\s*/\s*(\d+|%d|%s|\(?\w+\)s)')
OK_MARKER = re.compile(r"SELFTEST|SELF_TEST|FIXTURES_OK")
MIN_REASON = 12


DECLARED_LITERAL = {
    "02_验证与工具/流程脚本/check_table_shape.py":
        u"它的夹具是函数体内一条条 print 的分支, 没有一份模块级具名清单可数; 换现算要先重构它自测的写法",
    "02_验证与工具/流程脚本/compress_artifact.py":
        u"只有两条夹具且是压缩工具的内部自测, 不在矩阵判决链上; 排在本族下一批",
    "02_验证与工具/工具脚本/official_coverage.py":
        u"清单是 selftest 里的局部变量而不是模块级具名清单; 本族下一批把它提成模块级 FIXTURE_NAMES",
    "02_验证与工具/工具脚本/check_video_limits.py":
        u"末行分母是容器格式的两条硬上限(秒数/MB)写死的赛题规定值, 不是夹具数量; 转现算无意义",
    "02_验证与工具/工具脚本/dse_pareto.py":
        u"末行分母是 DSE 臂形状数(乘法档位×lane 组合), 由调用方 --arms 参数定, 自测里是固定枚举; 转现算要先重构参数面",
}


FIXTURE_CLAIM_CASES = ["classify_literal", "classify_computed", "list_is_countable",
                       "undeclared_literal_fires", "declared_literal_is_silent",
                       "stale_declaration_fires", "declared_reasons_are_not_empty"]


def die(msg):
    raise SystemExit("FIXTURE_CLAIMS_FAIL: " + msg)


def scan(text):
    lists = {}
    for m in LIST_RE.finditer(text):
        if LIST_NAME_OK.search(m.group("name")):
            lists[m.group("name")] = len(STR_RE.findall(m.group("body")))
    hits = []
    for m in PRINT_RE.finditer(text):
        marker = m.group(1)
        if not OK_MARKER.search(marker):
            continue
        a, b = m.group(2), m.group(3)
        hits.append((marker, a, b, bool(a.isdigit() and b.isdigit())))
    if not hits:
        return None
    kinds = set("literal" if h[3] else "computed" for h in hits)
    return {"kind": "literal" if kinds == {"literal"} else "computed",
            "hits": hits, "lists": lists}


def candidates():
    out = []
    for d in ("flow", "tools"):
        for fn in sorted(os.listdir(os.path.join(ROOT, d))):
            if not fn.endswith(".py"):
                continue
            rel = d + "/" + fn
            text = io.open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace").read()
            info = scan(text)
            if info:
                out.append((rel, info, text))
    return out


def run_denominator(rel):
    p = subprocess.run([sys.executable, os.path.join(ROOT, rel.replace("/", os.sep)), "--selftest"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT)
    got = None
    for line in p.stdout.decode("utf-8", "replace").splitlines():
        m = re.search(r"([A-Z][A-Z0-9_]{3,}?(?:_OK| OK| FAIL))\s*\s*(\d+)\s*/\s*(\d+)", line)
        if m and OK_MARKER.search(m.group(1)):
            got = (int(m.group(2)), int(m.group(3)), line.strip())
    return got


def verdict_for(rel, kind):
    if kind == "literal":
        return [] if rel in DECLARED_LITERAL else ["UNDECLARED-LITERAL %s 末行分母是写死的字面量, 且没登记理由" % rel]
    return ["STALE-DECLARATION %s 分母已改为现算, 豁免该撤" % rel] if rel in DECLARED_LITERAL else []


def audit(cands):
    problems, detail = [], []
    computed, declared, undeclared, stale = [], [], [], []
    for rel, info, text in cands:
        ps = verdict_for(rel, info["kind"])
        problems.extend(ps)
        if any(p.startswith("UNDECLARED") for p in ps):
            undeclared.append(rel)
        if any(p.startswith("STALE") for p in ps):
            stale.append(rel)
        if info["kind"] == "literal":
            if rel in DECLARED_LITERAL:
                declared.append(rel)
            detail.append("%-32s %-8s 登记理由 %d 字符" % (
                rel, "literal", len((DECLARED_LITERAL.get(rel) or u"").strip())))
        else:
            computed.append(rel)
    runtime_bad = 0
    for rel, info, text in cands:
        if rel not in computed:
            continue
        want = max(info["lists"].values()) if info["lists"] else None
        got = run_denominator(rel)
        if got is None:
            problems.append("NO-VERDICT %s --selftest 没印出可解析的夹具判决行" % rel)
            runtime_bad += 1
            continue
        n, m, line = got
        if want is None:
            problems.append("NO-LIST %s 判它现算, 但读不到模块级具名夹具清单, 交叉核对做不成" % rel)
            runtime_bad += 1
        elif m != want or n != m:
            problems.append("MISMATCH %s 末行 %d/%d 而它自己清单是 %d 条 (%s)" % (rel, n, m, want, line))
            runtime_bad += 1
        detail.append("%-32s %-8s 末行=%d/%d 清单=%-4s %s" % (
            rel, "computed", n, m, want,
            "|".join("%s:%d" % kv for kv in sorted(info["lists"].items()))))
    stats = {"scripts": len(cands), "computed": len(computed), "literal_declared": len(declared),
             "undeclared": len(undeclared), "stale": len(stale), "runtime_bad": runtime_bad}
    return problems, stats, detail


def selftest():
    lit = u'    print("FOO_SELFTEST_OK 3/3")\n'
    cmp_ = (u'FOO_FIXTURE_NAMES = ["a", "b"]\n'
            u'    print("FOO_SELFTEST_OK %d/%d" % (len(FOO_FIXTURE_NAMES), len(FOO_FIXTURE_NAMES)))\n')
    s_lit, s_cmp = scan(lit), scan(cmp_)
    known = sorted(DECLARED_LITERAL)[0]
    probes = [
        ("classify_literal", bool(s_lit) and s_lit["kind"] == "literal"),
        ("classify_computed", bool(s_cmp) and s_cmp["kind"] == "computed"),
        ("list_is_countable", bool(s_cmp["lists"]) and max(s_cmp["lists"].values()) == 2),
        ("undeclared_literal_fires",
         any(x.startswith("UNDECLARED-LITERAL") for x in verdict_for("02_验证与工具/流程脚本/zzz_unlisted.py", "literal"))),
        ("declared_literal_is_silent", verdict_for(known, "literal") == []),
        ("stale_declaration_fires", any(x.startswith("STALE-DECLARATION") for x in verdict_for(known, "computed"))),
        ("declared_reasons_are_not_empty",
         all(len(v.strip()) >= MIN_REASON for v in DECLARED_LITERAL.values())),
    ]
    names = [n for n, _ in probes]
    missing = [c for c in FIXTURE_CLAIM_CASES if c not in set(names)]
    fails = [n for n, hit in probes if not hit] + ["declared_not_run:" + m for m in missing]
    for n, hit in probes:
        print("[fixture] %-32s %s" % (n, "bites as expected" if hit else "FAIL"))
    for m in missing:
        print("[fixture] %-32s FAIL 声明了但根本没跑到" % m)
    total = len(FIXTURE_CLAIM_CASES)
    if fails:
        print("FIXTURE_CLAIMS_SELFTEST FAIL fails=%d/%d %s" % (len(fails), total, ",".join(fails)))
        return 1
    print("FIXTURE_CLAIMS_SELFTEST OK %d/%d" % (total, total))
    return 0


def main(argv):
    if "--selftest" in argv:
        return selftest()
    cands = candidates()
    if not cands:
        die("一支带夹具判决行的脚本都没扫到 —— 解析面塌了, 不宣布零缺口")
    problems, stats, detail = audit(cands)
    d = os.path.join(ROOT, DETAIL)
    if not os.path.isdir(os.path.dirname(d)):
        os.makedirs(os.path.dirname(d))
    verdict = ("FIXTURE_CLAIMS_%s scripts=%d computed=%d literal_declared=%d "
               "undeclared=%d stale_declarations=%d runtime_mismatch=%d problems=%d" % (
        "OK" if not problems else "FAIL", stats["scripts"], stats["computed"],
        stats["literal_declared"], stats["undeclared"], stats["stale"],
        stats["runtime_bad"], len(problems)))
    with io.open(d, "w", encoding="utf-8") as f:
        f.write(u"scripts=%d computed=%d literal_declared=%d\n\n" % (
            stats["scripts"], stats["computed"], stats["literal_declared"]))
        for line in detail:
            f.write(line + "\n")
        if problems:
            f.write(u"\n== 问题 ==\n")
            for p in problems:
                f.write("PROBLEM " + p + "\n")


        f.write(u"\n== 判决 ==\n" + verdict + "\n")
    sys.stderr.write(("\n".join(problems[:10]) + "\n") if problems else "")
    print(verdict)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
