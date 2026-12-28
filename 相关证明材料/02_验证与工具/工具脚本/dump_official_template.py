#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""02_验证与工具/工具脚本/dump_official_template.py -- 把官方模板附件的正文转写成一份可读、可 grep 的文本。"""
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
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OFFICIAL_DIR = os.path.join("赛题", "附件")
OUT_REL = os.path.join("赛题", "官方模板全文.md")
MIN_PARAS = 30


FIXTURE_NAMES = ("writer", "positive", "dropped_paragraph", "reworded",
                 "missing_template")
HEAD = u"# 官方模板附件正文转写\n"


def find_template(root=ROOT):
    d = os.path.join(root, OFFICIAL_DIR)
    if not os.path.isdir(d):
        return None
    cand = [f for f in sorted(os.listdir(d))
            if f.lower().endswith(".docx") and u"设计报告" in f]
    if len(cand) != 1:
        return None
    return os.path.join(d, cand[0])


def para_texts(path):
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8", "replace")
    out = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
        t = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, re.S))
        for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
                     ("&quot;", '"'), ("&apos;", "'")):
            t = t.replace(a, b)
        t = t.strip()
        if t:
            out.append(t)
    return out


def render(src):
    return HEAD + u"\n" + u"\n".join(src) + u"\n"


def readback(path):
    if not os.path.isfile(path):
        return []
    return [l.strip() for l in io.open(path, encoding="utf-8").read().split("\n")
            if l.strip() and not l.startswith("#")]


def check(write=False, root=ROOT):
    tpl = find_template(root)
    if tpl is None:
        print("TRANSCRIPT_SETUP_FAIL official template not found or ambiguous")
        return 2
    src = para_texts(tpl)
    if len(src) < MIN_PARAS:
        print("TRANSCRIPT_SETUP_FAIL paragraphs=%d below_min=%d" % (len(src), MIN_PARAS))
        return 2
    out = os.path.join(root, OUT_REL)
    want = render(src)
    if write:
        tmp = out + ".tmp"
        with io.open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(want)
        os.replace(tmp, out)
    got = io.open(out, encoding="utf-8").read() if os.path.isfile(out) else None
    if got is None:
        print("TRANSCRIPT_MISSING %s (run with --write)"
              % OUT_REL.replace(os.sep, "/"))
        return 1
    if got != want:

        rt = readback(out)
        mism = sum(1 for a, b in zip(src, rt) if a != b) + abs(len(src) - len(rt))
        print("TRANSCRIPT_DRIFT paras=%d mismatch=%d" % (len(src), mism))
        return 1
    rt = readback(out)
    mism = sum(1 for a, b in zip(src, rt) if a != b)
    len_diff = len(src) - len(rt)
    if mism or len_diff:
        print("TRANSCRIPT_MISMATCH paras=%d readback=%d mismatch=%d len_diff=%d"
              % (len(src), len(rt), mism, len_diff))
        return 1
    print("TEMPLATE_TRANSCRIPT_OK paras=%d mismatch=0 len_diff=%d" % (len(src), 0))
    return 0


def selftest():
    import shutil
    import tempfile
    box = tempfile.mkdtemp(prefix="tmpl_ss_")
    try:
        ad = os.path.join(box, OFFICIAL_DIR)
        os.makedirs(ad)
        tpl = find_template(ROOT)
        dst = os.path.join(ad, os.path.basename(tpl))
        shutil.copyfile(tpl, dst)
        ran, fails = [], []
        if check(write=True, root=box) != 0:
            fails.append("write 分支没成功")
        ran.append("writer")
        if check(root=box) != 0:
            fails.append("正对照: 刚写完就该 OK")
        ran.append("positive")

        p = os.path.join(box, OUT_REL)
        lines = io.open(p, encoding="utf-8").read().split("\n")
        io.open(p, "w", encoding="utf-8", newline="\n").write(
            "\n".join(lines[:3] + lines[5:]))
        if check(root=box) == 0:
            fails.append("删掉两段后仍判 OK —— 往返比对是摆设")
        ran.append("dropped_paragraph")

        check(write=True, root=box)
        t = io.open(p, encoding="utf-8").read().replace(u"注意事项", u"注意义", 1)
        io.open(p, "w", encoding="utf-8", newline="\n").write(t)
        if check(root=box) == 0:
            fails.append("改字后仍判 OK —— 逐段比对没咬内容")
        ran.append("reworded")

        os.remove(dst)
        if check(root=box) != 2:
            fails.append("原件缺失没报 SETUP-FAIL")
        ran.append("missing_template")

        never = [n for n in FIXTURE_NAMES if n not in ran]
        if never:
            fails.append("具名清单里有 %d 条从未被执行: %s" % (len(never), never))
        extra = [n for n in ran if n not in FIXTURE_NAMES]
        if extra:
            fails.append("跑到了 %d 个不在清单上的名字: %s" % (len(extra), extra))
        print("TEMPLATE_SELFTEST_OK %d/%d" % (len(FIXTURE_NAMES) - len(fails),
                                              len(FIXTURE_NAMES)))
        for f in fails:
            print("TEMPLATE_FIXTURE_FAIL", f)
        return 1 if fails else 0
    finally:
        shutil.rmtree(box, ignore_errors=True)


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return check(write="--write" in argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
