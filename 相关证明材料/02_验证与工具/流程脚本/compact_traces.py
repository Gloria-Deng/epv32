# -*- coding: utf-8 -*-
"""把逐周期轨迹文本收成 .gz + 摘要 (矩阵后置格)。"""
from __future__ import print_function

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRACE_DIR = os.path.join(ROOT, "03_实验与结果/results", "trace")
ARCHIVE = os.path.join(ROOT, "03_实验与结果/results", "traces", "compact.json")
THRESHOLD = 4 * 1024 * 1024
HEAD_TAIL = 40
RERUN = "python flow/run_all.py nn_cifar nn_net nn_bench"
SKIP_NAMES = ()

ok = True


def sha_and_lines(path, decompressed=False):
    h = hashlib.sha256()
    n = 0
    opener = gzip.open if decompressed else io.open
    with opener(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += chunk.count(b"\n")
    return h.hexdigest(), n


def first_and_last(path, k):
    head, tail = [], []
    with io.open(path, "rb") as f:
        for line in f:
            if len(head) < k:
                head.append(line)
            else:
                tail.append(line)
                if len(tail) > k * 8:
                    tail = tail[-k:]
    return head, (tail[-k:] if tail else head[-k:])


def audit(archive_path=ARCHIVE, trace_dir=TRACE_DIR):
    problems = []
    if not os.path.isfile(archive_path):
        return ["compact.json 不存在: %s" % archive_path], 0, 0
    a = json.load(io.open(archive_path, encoding="utf-8"))
    rows = a.get("files", [])
    if not rows:
        return ["compact.json 的 files 为空, 无从核对"], 0, 0
    for r in rows:
        gz = os.path.join(trace_dir, r["file"] + ".gz")
        if not os.path.isfile(gz):
            problems.append("MISSING-GZ %s" % r["file"])
            continue
        h, _ = sha_and_lines(gz)
        if h != r["gz_sha256"]:
            problems.append("GZ-HASH %s 记=%s 现=%s" % (r["file"], r["gz_sha256"][:12], h[:12]))
        summ = os.path.join(trace_dir, r["file"] + ".summary.txt")
        if not os.path.isfile(summ):
            problems.append("MISSING-SUMMARY %s" % r["file"])
        elif r["uncompressed_sha256"] not in io.open(summ, encoding="utf-8",
                                                     errors="replace").read():
            problems.append("SUMMARY-NO-HASH %s" % r["file"])
    return problems, len(rows), int(a.get("bytes_saved", 0))


def compact(dry=True, archive_path=ARCHIVE, trace_dir=TRACE_DIR):
    big = []
    for name in sorted(os.listdir(trace_dir)):
        p = os.path.join(trace_dir, name)
        if not name.endswith(".txt") or not os.path.isfile(p):
            continue
        if os.path.getsize(p) < THRESHOLD:
            continue
        if any(s in name for s in SKIP_NAMES):
            continue
        big.append((name, p))
    if not big:

        if os.path.isfile(archive_path):
            probs, n, saved = audit(archive_path, trace_dir)
            if probs:
                for x in probs:
                    print("PROBLEM " + x.encode("unicode_escape").decode("ascii"))
                print("TRACE-COMPACT_FAILED files=%d problems=%d" % (n, len(probs)))
                return 1
            print("bytes_saved=%d files=%d mode=idempotent" % (saved, n))
            print("TRACE-COMPACT_OK files=%d bytes_saved=%d" % (n, saved))
            return 0
        print("SETUP-FAIL 没有超阈值轨迹且无归档 —— 分母为空")
        print("TRACE-COMPACT_FAILED files=0 problems=1")
        return 1

    rows = []
    total_before = total_after = 0
    for name, path in big:
        base = name[:-4]
        gz = os.path.join(trace_dir, base + ".txt.gz")
        summ = os.path.join(trace_dir, base + ".txt.summary.txt")
        sha_raw, lines = sha_and_lines(path)
        head, tail = first_and_last(path, HEAD_TAIL)
        if dry:
            total_before += os.path.getsize(path)
            print("DRY %s bytes=%d lines=%d" % (name, os.path.getsize(path), lines))
            continue
        with io.open(path, "rb") as fin, gzip.open(gz + ".tmp", "wb", compresslevel=9) as fout:
            shutil.copyfileobj(fin, fout, 1 << 20)
            fout.flush()
            os.fsync(fout.fileno())


        os.replace(gz + ".tmp", gz)
        rt_sha, rt_lines = sha_and_lines(gz, decompressed=True)
        if rt_sha != sha_raw or rt_lines != lines:
            os.remove(gz)
            raise AssertionError("round-trip 不符, 原文保留: %s sha %s/%s lines %d/%d"
                                 % (name, sha_raw[:12], rt_sha[:12], lines, rt_lines))
        with io.open(summ, "w", encoding="utf-8", newline="\n") as f:
            f.write(u"# %s 的摘要 (原文已收成 %s.txt.gz)\n" % (name, base))
            f.write(u"uncompressed_sha256=%s\n" % sha_raw)
            f.write(u"uncompressed_bytes=%d\n" % os.path.getsize(path))
            f.write(u"lines=%d\n" % lines)
            f.write(u"复跑: %s\n" % RERUN)
            f.write(u"前 %d 行:\n" % HEAD_TAIL)
            for l in head:
                f.write(l.decode("utf-8", "replace"))
            f.write(u"后 %d 行:\n" % HEAD_TAIL)
            for l in tail:
                f.write(l.decode("utf-8", "replace"))
        gz_sha, _n = sha_and_lines(gz)
        before, after = os.path.getsize(path), os.path.getsize(gz)


        rel_summ = os.path.basename(summ)
        total_before += before
        total_after += after
        os.remove(path)
        rows.append({"file": base + ".txt", "uncompressed_sha256": sha_raw,
                     "gz_sha256": gz_sha, "bytes": before, "gz_bytes": after,
                     "lines": lines, "summary": rel_summ,
                     "rerun": RERUN})
        print("COMPACTED %s %d -> %d bytes" % (name, before, after))
    if dry:
        print("mode=dry files=%d bytes=%d" % (len(big), total_before))
        print("TRACE-COMPACT_DRY files=%d" % len(big))
        return 0
    os.makedirs(os.path.dirname(archive_path), exist_ok=True)
    out = {"files": rows, "threshold_bytes": THRESHOLD, "head_tail": HEAD_TAIL,
           "bytes_before": total_before, "bytes_after": total_after,
           "bytes_saved": total_before - total_after,
           "produced_by": "02_验证与工具/流程脚本/compact_traces.py"}
    tmp = archive_path + ".tmp"
    with io.open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, archive_path)
    probs, n, saved = audit(archive_path, trace_dir)
    for x in probs:
        print("PROBLEM " + x.encode("unicode_escape").decode("ascii"))
    if probs or n != len(rows):
        print("TRACE-COMPACT_FAILED files=%d problems=%d" % (n, len(probs)))
        return 1
    print("TRACE-COMPACT_OK files=%d bytes_saved=%d" % (n, saved))
    return 0


def selftest():
    import tempfile
    fails = []
    tmp = tempfile.mkdtemp(prefix="epvct_")
    td = os.path.join(tmp, "trace")
    os.makedirs(td)
    body = b"".join(b"%08d pc=%08x instr=%08x\n" % (i, i * 4, 0x0004800b + i)
                    for i in range(300000))
    p = os.path.join(td, "fake_case.txt")
    with io.open(p, "wb") as f:
        f.write(body)
    ap = os.path.join(tmp, "compact.json")
    rc = compact(dry=False, archive_path=ap, trace_dir=td)
    if rc != 0:
        fails.append("SETUP: 正常臂没跑通 rc=%d" % rc)
    if os.path.exists(p):
        fails.append("BLIND: 压完原文还在, 体积没省下来")
    probs, n, saved = audit(ap, td)
    if probs or n != 1 or saved <= 0:
        fails.append("BLIND: 复核判据对正常产物报了问题 %s" % probs[:2])

    os.remove(os.path.join(td, "fake_case.txt.gz"))
    probs, _n, _s = audit(ap, td)
    if not any("MISSING-GZ" in x for x in probs):
        fails.append("BLIND: .gz 不见了却没判红")

    with io.open(os.path.join(td, "fake_case.txt"), "wb") as f:
        f.write(body + b"x")
    with io.open(os.path.join(td, "fake_case.txt"), "rb") as fin, \
            gzip.open(os.path.join(td, "fake_case.txt.gz"), "wb") as fout:
        shutil.copyfileobj(fin, fout)
    probs, _n, _s = audit(ap, td)
    if not any("GZ-HASH" in x for x in probs):
        fails.append("BLIND: 解出来的内容变了却没过哈希核对")

    with io.open(os.path.join(td, "fake_case.txt.summary.txt"), "w",
                 encoding="utf-8") as f:
        f.write(u"nothing here\n")
    probs, _n, _s = audit(ap, td)
    if not any("SUMMARY-NO-HASH" in x for x in probs):
        fails.append("BLIND: 摘要丢了全量哈希却没判红")
    shutil.rmtree(tmp, ignore_errors=True)
    for f in fails:
        print("FIXTURE-FAIL " + f.encode("unicode_escape").decode("ascii"))
    print("FIXTURES cases=3 failed=%d" % len(fails))
    return 0 if not fails else 1


def main():
    if "--selftest" in sys.argv:
        rc = selftest()
        print(("TRACE-COMPACT-SELFTEST_PASS" if rc == 0
               else "TRACE-COMPACT-SELFTEST_FAILED"))
        return rc
    return compact(dry="--apply" not in sys.argv)


if __name__ == "__main__":
    sys.exit(main())
