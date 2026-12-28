#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""02_验证与工具/流程脚本/check_table_shape.py -- Markdown 表格**形状**核对（一格一列，不许拼行/裂行）"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import io
import os
import re
import shutil
import sys
import tempfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLIT = re.compile(r"(?<!\\)\|")
FENCE = re.compile(r"^\s*(```|~~~)")

MUST_HAVE_TABLES = (
    os.path.join("docs", u"参赛项目设计报告.md"),
    os.path.join("docs", u"附件A_缺陷与门禁台账.md"),
    "README.md",
    os.path.join("三方评审", u"收口表_本轮逐条裁决与复现入口_20260926.md"),


    os.path.join("三方评审", u"收口表_逐条裁决与复现入口_20260926_v2.md"),


    os.path.join("三方评审", u"收口表_R3逐条裁决与复现入口_20260926.md"),


    os.path.join("三方评审", u"收口表_R4逐条裁决与复现入口_20260927.md"),


    os.path.join("docs", "04_数据与参考/许可证与来源", "SOURCES.md"),
    "02_验证与工具/流程脚本/README.md",
)


def audit(path):
    bad = []
    tables = 0
    body_rows = 0
    header = None
    in_fence = False
    lineno_of_header = 0
    for n, raw in enumerate(io.open(path, encoding="utf-8").read().splitlines(), 1):
        if FENCE.match(raw):
            in_fence = not in_fence
            header = None
            continue
        if in_fence:
            continue
        s = raw.strip()
        if not s.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in SPLIT.split(s.strip("|"))]
        if not "".join(cells).strip():
            header = None
            continue
        if set("".join(cells).replace(" ", "")) <= set("-:"):
            continue
        if header is None:
            header = len(cells)
            tables += 1
            lineno_of_header = n
            continue
        body_rows += 1
        if len(cells) != header:
            bad.append("%s:%d 这行 %d 格，而本表表头（第 %d 行）是 %d 格；首格=%r"
                       % (os.path.basename(path), n, len(cells),
                          lineno_of_header, header, cells[0][:24]))
    return tables, body_rows, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("files", nargs="*", help="默认查四份交付件与收口表")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    targets = a.files or [os.path.join(ROOT, p) for p in MUST_HAVE_TABLES
                          if os.path.isfile(os.path.join(ROOT, p))]
    optional_missing = [p for p in MUST_HAVE_TABLES
                        if not os.path.isfile(os.path.join(ROOT, p))]
    problems = []
    ntab = nrow = 0
    for p in targets:
        if not os.path.isfile(p):
            problems.append("要查的文件不在盘上: %s" % p)
            continue
        t, r, bad = audit(p)
        ntab += t
        nrow += r
        problems += bad
        if t == 0 and os.path.relpath(p, ROOT).replace("\\", "/") in \
                [m.replace("\\", "/") for m in MUST_HAVE_TABLES]:
            problems.append("%s 一张表都没扫到（解析面塌了，不许读成「没有缺陷」）"
                            % os.path.basename(p))
    for msg in problems[:12]:
        print("TABLE_SHAPE_PROBLEM " + msg)
    if len(problems) > 12:
        print("   …另外 %d 条" % (len(problems) - 12))
    print("TABLE_SHAPE tables=%d body_rows=%d files=%d problems=%d optional_missing=%d"
          % (ntab, nrow, len(targets), len(problems), len(optional_missing)))
    if nrow == 0:
        print("TABLE_SHAPE_FAILED 分母为 0：一行表体都没读到，判红而不是判绿")
        return 1
    return 1 if problems else 0


def selftest():
    box = tempfile.mkdtemp(prefix="tableshape_")
    fails = []
    try:
        good = (u"# t\n\n| A | B | C |\n| --- | --- | --- |\n"
                u"| 1 | 2 | 3 |\n| 4 | 5 | 6 |\n")
        wide = good.replace(u"| 4 | 5 | 6 |", u"| 4 | 5 | 6 | 7 |")
        narrow = good.replace(u"| 4 | 5 | 6 |", u"| 4 | 5 |")
        escaped = (u"# t\n\n| A | B |\n| --- | --- |\n"
                   u"| shell 的 `a \\|\\| b` | 值 |\n| 另一行 | 值 |\n")
        fenced = (u"# t\n\n```\n| 这不是 | 表格 |\n| --- | --- |\n| a | b |\n```\n"
                  + good)

        def run(name, text, want_problems, want_rows):
            p = os.path.join(box, name + ".md")
            io.open(p, "w", encoding="utf-8").write(text)
            _t, r, bad = audit(p)
            if len(bad) != want_problems or r != want_rows:
                fails.append("%s: 读到 rows=%d problems=%d，应为 rows=%d problems=%d "
                             "(%s)" % (name, r, len(bad), want_rows, want_problems,
                                       bad[:1]))
            else:
                print("[selftest] %-10s rows=%d problems=%d" % (name, r, len(bad)))

        run("good", good, 0, 2)
        run("wide", wide, 1, 2)
        run("narrow", narrow, 1, 2)
        run("escaped", escaped, 0, 2)
        run("fenced", fenced, 0, 2)

        empty = os.path.join(box, "empty.md")
        io.open(empty, "w", encoding="utf-8").write(u"# 没有表格\n\n正文一行。\n")
        _t, r, _bad = audit(empty)
        if r != 0:
            fails.append("guard: 无表文件的 rows=%d，应为 0" % r)
        else:
            print("[selftest] guard      rows=0（分母守卫看的是这个数）")
    finally:
        shutil.rmtree(box, ignore_errors=True)
    for f in fails:
        print("TABLE_SHAPE_SELFTEST_FAIL " + f)
    if fails:
        return 1
    print("TABLE_SHAPE_SELFTEST_OK 5/5 + 分母守卫（含「转义竖线不许假红」这一条）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
