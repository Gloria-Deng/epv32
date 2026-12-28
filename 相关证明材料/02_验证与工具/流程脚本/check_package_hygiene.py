#!/usr/bin/env python3
"""包卫生门：交付包里不许留着编译中间件、字节码目录和临时件。"""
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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


EXCLUDE_DIRS = (os.path.join("04_数据与参考/第三方代码", ""), os.path.join("04_数据与参考/许可证与来源", ""), os.path.join(".git", ""))


NESTED_PACKAGE = "submission"


def in_nested_package(rel_dir):
    return rel_dir == NESTED_PACKAGE or rel_dir.startswith(NESTED_PACKAGE + "/")


BAD_SUFFIX = (".o", ".pyc", ".pyo", ".obj", ".a", ".gch", ".d")
BAD_NAME_PREFIX = ("tmp_",)

BAD_DIR_NAMES = ("__pycache__", ".pytest_cache", ".mypy_cache")


def census(root):
    hits, scanned = [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace("\\", "/")
        if rel_dir == ".":
            rel_dir = ""
        if any(rel_dir.startswith(e.replace("\\", "/")) for e in EXCLUDE_DIRS) \
                or in_nested_package(rel_dir):
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames
                       if not (os.path.join(rel_dir, d).replace("\\", "/")
                               .startswith(tuple(e.replace("\\", "/")
                                                 for e in EXCLUDE_DIRS)))]


        keep = []
        for d in dirnames:
            rel_d = (rel_dir + "/" + d) if rel_dir else d
            if d in BAD_DIR_NAMES:
                hits.append(rel_d + "/")
                continue
            keep.append(d)
        dirnames[:] = keep
        for fn in filenames:
            rel = (rel_dir + "/" + fn) if rel_dir else fn
            scanned += 1
            if fn.endswith(BAD_SUFFIX):
                hits.append(rel)
            elif fn.startswith(BAD_NAME_PREFIX) and fn.endswith((".json", ".log")):
                hits.append(rel)
    return sorted(hits), scanned


BIG_BYTES = 10 * 1024 * 1024


COMPRESSED_SUFFIX = (".gz", ".zip", ".xz", ".bz2")
VIDEO_SUFFIX = (".mp4",)

BIG_FILE_WHITELIST = {
    "03_实验与结果/图表与数据表格/night_road_next10__day11_road_head__per_sample.csv":
        "7a10192628bfab2dbc79a86fbe631c35715ee2b093efef86dfdd852637a7020c",
    "03_实验与结果/图表与数据表格/night_road_next10__day11_vehicle_definitions__per_sample_results.csv":
        "50187156d1e16e3eb63fd2f79b4d3553361d62f2aac39f82d0523c1169093df1",
    "03_实验与结果/结构化记录/night_road_next10__day15_release__timing__results__raw_receipts.jsonl":
        "8632241724281592b107fac13f39de1e07488015aa72cf26cee661bd5218969c",
}


def big_files(root):
    import hashlib
    big, packed, movie = [], [], []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace("\\", "/")
        if rel_dir == ".":
            rel_dir = ""
        if rel_dir.startswith("04_数据与参考/许可证与来源/") or rel_dir.startswith(".git") \
                or "/bitstream_rebuild/work" in ("/" + rel_dir) \
                or in_nested_package(rel_dir):
            dirnames[:] = []
            continue
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            if sz <= BIG_BYTES:
                continue
            rel = (rel_dir + "/" + fn) if rel_dir else fn
            if fn.endswith(VIDEO_SUFFIX):
                movie.append((rel, sz))
            elif fn.endswith(COMPRESSED_SUFFIX):
                packed.append((rel, sz))
            elif rel in BIG_FILE_WHITELIST:
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                if h == BIG_FILE_WHITELIST[rel]:
                    continue
                big.append((rel, sz))
            else:
                big.append((rel, sz))
    return (sorted(big), sorted(packed), sorted(movie))


R_DOC_SUFFIX = (".md", ".docx", ".pptx")
R_BACKUP_REL = "03_实验与结果/results/backup"


R_TEXT_SUFFIX = (".md", ".py", ".sh", ".json", ".txt", ".log")
R_MAX_BYTES = 8 << 20


R_OUTSIDE_PACKAGE = (".git", "refs", u"三方评审", NESTED_PACKAGE)
R_SCRATCH_PREFIX = "scratch_"

R_SELF = os.path.realpath(os.path.abspath(__file__))


LEAK_TOKEN_TOOLDIR = u".qoder-cn"
LEAK_TOKENS_EVIDENCE = (u"三方评审", u"收口表")


_B = chr(92)
LEAK_HOST_RE = re.compile("C:" + _B * 2 + "Users" + _B * 2 +
                          "[^" + _B * 2 + "]+", re.IGNORECASE)


def _rel(root, path):
    return os.path.relpath(path, root).replace("\\", "/")


def doc_copies_in_backup(root):
    hits = []
    bdir = os.path.join(root, *R_BACKUP_REL.split("/"))
    if not os.path.isdir(bdir):
        return hits
    for dirpath, _dn, filenames in os.walk(bdir):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in R_DOC_SUFFIX:
                hits.append(_rel(root, os.path.join(dirpath, fn)))
    return sorted(hits)


def _is_evidence_path(rel):
    if rel.startswith(R_BACKUP_REL + "/") or rel.startswith("03_实验与结果/results/logs/"):
        return True
    if not rel.startswith("03_实验与结果/results/"):
        return False
    return os.path.splitext(rel)[1].lower() in (".json", ".log", ".txt")


def text_corpus(root):
    files, skipped = [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = _rel(root, dirpath)
        if rel_dir == ".":
            rel_dir = ""
        top = rel_dir.split("/")[0]
        if top in R_OUTSIDE_PACKAGE:
            dirnames[:] = []
            continue
        keep = []
        for d in dirnames:
            if d in BAD_DIR_NAMES:
                continue
            keep.append(d)
        dirnames[:] = keep
        for fn in filenames:
            if not fn.endswith(R_TEXT_SUFFIX):
                continue
            rel = (rel_dir + "/" + fn) if rel_dir else fn
            if rel_dir == "" and fn.startswith(R_SCRATCH_PREFIX):
                continue
            p = os.path.join(dirpath, fn)
            if os.path.realpath(p) == R_SELF:
                continue
            try:
                if os.path.getsize(p) > R_MAX_BYTES:
                    skipped += 1
                    continue
            except OSError:
                continue
            files.append(rel)
    return sorted(files), skipped


def leak_tokens(root):
    files, skipped = text_corpus(root)
    hard, note = [], []
    for rel in files:
        p = os.path.join(root, *rel.split("/"))
        with io.open(p, "rb") as fh:
            text = fh.read().decode("utf-8", errors="replace")


        if LEAK_TOKEN_TOOLDIR in text:
            hard.append("%s tool-dir" % rel)
        found = []
        for tok in LEAK_TOKENS_EVIDENCE:
            if tok in text:
                found.append("review-token")
        if LEAK_HOST_RE.search(text):
            found.append("host-path")
        if not found:
            continue
        item = "%s %s" % (rel, ",".join(sorted(set(found))))
        (hard if _is_evidence_path(rel) else note).append(item)
    return sorted(hard), sorted(note), len(files), skipped


REFS_INDEX_REL = "04_数据与参考/许可证与来源/refs__README.md"
REFS_PATH_RE = re.compile(r"04_数据与参考/(?:第三方代码|许可证与来源)/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]*)?")
REFS_TRAIL = "）)、。，;:,./*"


def refs_index_dangling(root):
    p = os.path.join(root, *REFS_INDEX_REL.split("/"))
    if not os.path.isfile(p):
        return [u"%s 找不到，索引无法核对" % REFS_INDEX_REL], 0
    with io.open(p, "rb") as fh:
        text = fh.read().decode("utf-8", errors="replace")
    cands = set()
    for m in REFS_PATH_RE.finditer(text):
        c = m.group(0).rstrip(REFS_TRAIL)
        if c == "refs":
            continue
        cands.add(c)
    if not cands:
        return [u"%s 里一条 refs/ 路径都没解析出来（解析面塌了，不是干净）"
                % REFS_INDEX_REL], 0
    missing = []
    for c in sorted(cands):
        if not os.path.exists(os.path.join(root, *c.split("/"))):
            missing.append("%s -> %s 盘上不存在" % (REFS_INDEX_REL, c))
    return missing, len(cands)


def audit_rules(root):
    problems = []
    for rel in doc_copies_in_backup(root):
        problems.append("[R-a] %s 交付稿/演示文稿的副本住在证据归档里（只许 .md/.docx/.pptx"
                        " 之外的事物待在这里）" % rel)
    hard, note, nscan, nskip = leak_tokens(root)
    for h in hard:
        problems.append("[R-b] 证据层文件泄露内部路径: %s" % h)
    missing, nrefs = refs_index_dangling(root)
    for m in missing:
        problems.append("[R-c] %s" % m)
    counts = {"rb_scanned": nscan, "rb_skipped": nskip,
              "rb_note": len(note), "rc_refs_paths": nrefs}
    return problems, ["[R-b/note] %s" % n for n in note], counts


FIXTURE_NAMES = ["positive_control", "denominator_guard", "clean_counterexample",
                 "third_party_exempt", "size_exempt", "empty_cache_dir",
                 "all_fails_are_printed", "declared_but_not_run",
                 "r_a_backup_doc_copy", "r_b_evidence_leak",
                 "r_b_tooldir_package_wide", "r_c_refs_dangling",
                 "live_state_clean"]


def _touch(box, rel, text="x"):
    p = os.path.join(box, *rel.split("/"))
    if not os.path.isdir(os.path.dirname(p)):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    io.open(p, "w", encoding="utf-8").write(text)
    return p


def _host_path():
    b = chr(92)
    return "C:" + b + "Users" + b + "someone" + b + "work"


def report(fails, ran, declared_names):
    lines = list(fails)
    missing = [n for n in declared_names if n not in set(ran)]
    for n in missing:
        lines.append("这条夹具声明了但根本没跑到: %s" % n)
    out = ["HYGIENE-SELFTEST-FAIL %s" % l for l in lines]
    return out, (1 if lines else 0), len(lines)


def selftest():
    import shutil
    import tempfile
    box = tempfile.mkdtemp(prefix="hygiene_selftest_")
    fails = []
    ran = []
    try:
        os.makedirs(os.path.join(box, "02_验证与工具/流程脚本", "__pycache__"))
        for rel in ("02_验证与工具/流程脚本/__pycache__/x.pyc", "build/y.o",
                    "03_实验与结果/results/tmp_wl.json", "docs/报告.md"):
            p = os.path.join(box, *rel.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            io.open(p, "w", encoding="utf-8").write("x")
        hits, scanned = census(box)
        ran.append("positive_control")

        want = {"02_验证与工具/流程脚本/__pycache__/", "build/y.o", "03_实验与结果/results/tmp_wl.json"}
        got = set(hits)
        if got != want:
            fails.append("正对照应命中 %r 实际 %r" % (sorted(want), sorted(got)))
        if scanned != 3:
            fails.append("分母应为 3 个文件（缓存目录内的已剪枝）, 实际 %d" % scanned)
        ran.append("denominator_guard")


        干净 = os.path.join(box, "clean")
        os.makedirs(os.path.join(干净, "docs"))
        io.open(os.path.join(干净, "docs", "a.md"), "w",
                encoding="utf-8").write("x")
        h2, s2 = census(干净)
        ran.append("clean_counterexample")
        if h2 or s2 != 1:
            fails.append("反对照应 0 命中/1 文件, 实际 %r/%d" % (h2, s2))

        os.makedirs(os.path.join(box, "04_数据与参考/许可证与来源", "riscv-tests"))
        io.open(os.path.join(box, "04_数据与参考/许可证与来源", "riscv-tests", "upstream.o"), "w",
                encoding="utf-8").write("x")
        h3, _ = census(box)
        ran.append("third_party_exempt")
        if any(r.startswith("04_数据与参考/许可证与来源/") for r in h3):
            fails.append("04_数据与参考/许可证与来源/ 里的第三方 .o 被误计: %r" % h3)


        for nm in ("big_raw.vcd", "big_packed.gz"):
            with io.open(os.path.join(box, nm), "wb") as fh:
                fh.write(b"\0" * (11 << 20))
        b1, p1, m1 = big_files(box)
        ran.append("size_exempt")
        if [x[0] for x in b1] != ["big_raw.vcd"]:
            fails.append("尺寸正对照应只抓 big_raw.vcd, 实际 %r" % (b1,))
        if [x[0] for x in p1] != ["big_packed.gz"]:
            fails.append("已压缩件没被豁免: %r" % (p1,))
        if m1:
            fails.append("沙箱里没有 mp4, 却有 video 豁免项: %r" % (m1,))
        if len(b1) == 1 and len(p1) == 1:
            print("[fixture] size   11MB 明文被抓 / 11MB .gz 豁免")


        cache_only = os.path.join(box, "cache_only")
        os.makedirs(os.path.join(cache_only, "02_验证与工具", "参考模型", "__pycache__"))
        io.open(os.path.join(cache_only, "02_验证与工具", "参考模型", "epv_iss.py"), "w",
                encoding="utf-8").write("x")
        h6, s6 = census(cache_only)
        ran.append("empty_cache_dir")
        if h6 != ["02_验证与工具/参考模型/__pycache__/"]:
            fails.append("空 __pycache__ 目录应被抓为唯一命中, 实际 %r" % (h6,))
        if s6 != 1:
            fails.append("缓存目录内部不该进分母, 应为 1 实际 %d" % s6)
        if not h6 and s6 == 1:
            fails.append("缓存目录判据没开火: 命中 0 而分母 1")
        else:
            print("[fixture] dirname 空 __pycache__ 被抓 / 其内部不计分母")


        _lines, _rc, _n = report(["甲", "乙"], [], FIXTURE_NAMES[:0])
        if _n != 2 or _rc != 1 or not all("HYGIENE-SELFTEST-FAIL" in x for x in _lines):
            fails.append("失败报告只讲了 %d 条(应有 2 条): %r" % (_n, _lines))
        if [x for x in _lines if "乙" in x] == []:
            fails.append("第二条 FAIL 被吞掉了: %r" % (_lines,))
        ran.append("all_fails_are_printed")

        _l2, _rc2, _ = report([], ["positive_control"], ["positive_control", "never_ran"])
        if _rc2 != 1 or not any("根本没跑到" in x and "never_ran" in x for x in _l2):
            fails.append("没跑到的夹具没被抓: %r" % (_l2,))
        ran.append("declared_but_not_run")


        ra = os.path.join(box, "r_a")
        _touch(ra, "03_实验与结果/results/backup/preX/nn_bench.json")
        _touch(ra, "03_实验与结果/results/backup/epv32_core.v.pre_misaligned")
        h0 = doc_copies_in_backup(ra)
        ran.append("r_a_backup_doc_copy")
        if h0:
            fails.append("[R-a] 正对照(归档只有读侧输入)应 0 命中, 实际 %r" % (h0,))
        for nm in (u"报告.md", u"报告.docx", u"答辩.pptx"):
            _touch(ra, "03_实验与结果/results/backup/preX/" + nm)
        h1 = doc_copies_in_backup(ra)
        if len(h1) != 3 or not all(x.startswith("03_实验与结果/results/backup/") for x in h1):
            fails.append("[R-a] 三种稿件后缀应全被抓: %r" % (h1,))
        pa, _na, _ca = audit_rules(ra)
        if not any(x.startswith("[R-a]") for x in pa):
            fails.append("[R-a] 红因没点名是哪条规则开的火: %r" % (pa,))
        else:
            print("[fixture] r_a    md/docx/pptx 各咬一次 / 只读输入正对照 0 命中")


        rb = os.path.join(box, "r_b")
        _touch(rb, "03_实验与结果/results/logs/step_a.log", "MATRIX 3/5 all_green=True\n")
        _touch(rb, "03_实验与结果/结构化记录/matrix.json", '{"all_green": true}\n')
        _touch(rb, "02_验证与工具/流程脚本/driver.py", "print('ok')\n")
        hard0, note0, ns0, sk0 = leak_tokens(rb)
        ran.append("r_b_evidence_leak")
        if hard0 or note0 or ns0 != 3:
            fails.append("[R-b] 正对照应 0 红/0 提示/3 件, 实际 %r/%r/%d"
                         % (hard0, note0, ns0))
        _touch(rb, "03_实验与结果/results/logs/step_b.log", u"见 " + LEAK_TOKENS_EVIDENCE[0] + u"\n")
        _touch(rb, "03_实验与结果/results/sim/x.json", '{"p": "' + _host_path() + u'"}\n')
        _touch(rb, "02_验证与工具/流程脚本/tool.py", u"# " + LEAK_TOKENS_EVIDENCE[1] + u"\n")
        hard1, note1, _n1, _s1 = leak_tokens(rb)
        problems_b, _n2, _c2 = audit_rules(rb)
        if not any("review-token" in x and x.startswith("03_实验与结果/results/logs/") for x in hard1):
            fails.append("[R-b] 证据层点名内部评审目录没被抓: %r" % (hard1,))
        if not any("host-path" in x and x.startswith("03_实验与结果/results/sim/") for x in hard1):
            fails.append("[R-b] 证据层主机绝对路径没被抓: %r" % (hard1,))
        if not any(x.startswith("[R-b]") for x in problems_b):
            fails.append("[R-b] 红因没点名规则: %r" % (problems_b,))

        if any("02_验证与工具/流程脚本/tool.py" in x for x in hard1):
            fails.append("[R-b] 源层命中被判红了(分档守卫失效): %r" % (hard1,))
        if not any("02_验证与工具/流程脚本/tool.py" in x for x in note1):
            fails.append("[R-b] 源层命中没进提示档: %r" % (note1,))
        else:
            print("[fixture] r_b    证据层 review-token/host-path 判红 / 源层只记提示")


        rc2 = os.path.join(box, "r_b2")
        _touch(rc2, "02_验证与工具/流程脚本/tool.py", "print(1)\n")
        _touch(rc2, "03_实验与结果/results/logs/a.log", "ok\n")
        h3, n3, _a3, _b3 = leak_tokens(rc2)
        ran.append("r_b_tooldir_package_wide")
        if h3 or n3:
            fails.append("[R-b] 工具状态目录正对照应 0 命中: %r/%r" % (h3, n3))
        _touch(rc2, "docs/spec.md", u"见 " + LEAK_TOKEN_TOOLDIR + u"\n")
        _touch(rc2, u"三方评审" + u"/note.md", LEAK_TOKENS_EVIDENCE[0] + u"\n")
        _touch(rc2, "scratch_probe.py", LEAK_TOKEN_TOOLDIR + u"\n")
        h4, n4, _a4, _b4 = leak_tokens(rc2)
        if not any("docs/spec.md" in x and "tool-dir" in x for x in h4):
            fails.append("[R-b] 源层出现工具状态目录必须判红: %r" % (h4,))
        if any(x.split(" ")[0].startswith(u"三方评审/") for x in h4 + n4):
            fails.append("[R-b] 包外的评审工作区被算进包内账: %r" % (h4 + n4,))
        if any(x.split(" ")[0].startswith("scratch_") for x in h4 + n4):
            fails.append("[R-b] 包外 scratch 被算进包内账: %r" % (h4 + n4,))
        else:
            print("[fixture] r_b2   tool-dir 包级判红 / 包外两区不开火")


        rd = os.path.join(box, "r_c")
        _touch(rd, "04_数据与参考/第三方代码/riscv-tests/env/encoding.b")
        _touch(rd, "04_数据与参考/许可证与来源/refs__rt.tar.gz")
        _touch(rd, "04_数据与参考/许可证与来源/refs__README.md",
               u"# refs index\n- `04_数据与参考/第三方代码/riscv-tests/` upstream\n- `04_数据与参考/许可证与来源/refs__rt.tar.gz` src\n")
        miss0, n0 = refs_index_dangling(rd)
        ran.append("r_c_refs_dangling")
        if n0 != 2:
            fails.append("[R-c] 应解析到 2 条 refs/ 路径, 实际 %d (%r)" % (n0, miss0))
        if miss0:
            fails.append("[R-c] 正对照(每条都指得到)应 0 缺口: %r" % (miss0,))
        _touch(rd, "04_数据与参考/许可证与来源/refs__README.md",
               u"# refs index\n- `04_数据与参考/第三方代码/riscv-tests/`\n- `04_数据与参考/许可证与来源/refs__rt.tar.gz`\n"
               u"- `04_数据与参考/许可证与来源/absent_ref.md` <- run_all.py\n")
        miss1, n1 = refs_index_dangling(rd)
        if not (n1 == 3 and len(miss1) == 1 and "absent_ref" in miss1[0]):
            fails.append("[R-c] 指向盘上不存在的那一条没被抓: %r (解析到 %d 条)"
                         % (miss1, n1))
        _touch(rd, "04_数据与参考/许可证与来源/refs__README.md", u"# index\nnothing here\n")
        miss2, n2 = refs_index_dangling(rd)
        if n2 != 0 or not miss2:
            fails.append("[R-c] 空解析面被当成干净(n=%d miss=%r)" % (n2, miss2))
        pc, _n3, _c3 = audit_rules(rd)
        if not any(x.startswith("[R-c]") for x in pc):
            fails.append("[R-c] 红因没点名规则: %r" % (pc,))
        else:
            print("[fixture] r_c    缺口被抓 / 空解析面单独判红(不当干净)")


        lp, ln, lc = audit_rules(ROOT)
        ran.append("live_state_clean")
        ra_now = [x for x in lp if x.startswith("[R-a]")]
        rb_now = [x for x in lp if x.startswith("[R-b]")]
        if ra_now or rb_now:
            fails.append("现役包 R-a/R-b 硬判据不为零(清理没做干净): R-a=%r R-b=%r"
                         % (ra_now[:3], rb_now[:3]))
        if lc["rb_scanned"] < 50:
            fails.append("R-b 语料只扫到 %d 个文本件, 明显不全, 拒绝判绿"
                         % lc["rb_scanned"])


        nest = os.path.join(box, "nest")
        _touch(nest, NESTED_PACKAGE + "/build/o.a")
        _touch(nest, NESTED_PACKAGE + "/x.py", u"y = %r\n" % LEAK_TOKEN_TOOLDIR)
        os.makedirs(os.path.join(nest, NESTED_PACKAGE, "__pycache__"))
        hn, sn = census(nest)
        fn_, _sk = text_corpus(nest)
        bn, _pn, _mn = big_files(nest)
        hardn, _noten, _an, _bn = leak_tokens(nest)
        _touch(nest, "pkg2/build/o.a")
        _touch(nest, "pkg2/x.py", u"y = %r\n" % LEAK_TOKEN_TOOLDIR)
        os.makedirs(os.path.join(nest, "pkg2", "__pycache__"))
        h2, s2b = census(nest)
        f2, _sk2 = text_corpus(nest)
        hard2, _no2, _a2, _b2 = leak_tokens(nest)
        want2 = set(["pkg2/build/o.a", "pkg2/__pycache__/"])
        if hn or fn_ or bn or hardn or sn != 0:
            fails.append("[nested] 嵌套包不该进本包账: census=%r text=%d big=%d hard=%r scanned=%d"
                         % (hn, len(fn_), len(bn), hardn, sn))
        if set(h2) != want2 or "pkg2/x.py" not in f2 or not hard2:
            fails.append("[nested] 同形状东西换了目录名必须照样被抓: hits=%r text=%r hard=%r"
                         % (sorted(set(h2) ^ want2), f2, hard2))
        if any(in_nested_package(x.split(" ")[0]) for x in h2 + hard2):
            fails.append("[nested] 排除之外的命中里出现了嵌套包路径: %r" % (h2 + hard2,))
        print("[fixture] nested 嵌套包 0 账 / 换目录名同形状 3 样全被抓")
        print("[fixture] live   hard R-a=0 R-b=0 note=%d rb_scanned=%d skipped_big=%d"
              " rc_parsed=%d rc_dangling=%d"
              % (len(ln), lc["rb_scanned"], lc["rb_skipped"], lc["rc_refs_paths"],
                 len([x for x in lp if x.startswith("[R-c]")])))
    finally:
        shutil.rmtree(box, ignore_errors=True)
    lines, rc, nfail = report(fails, ran, FIXTURE_NAMES)
    for line in lines:
        print(line)
    if rc:


        print("HYGIENE_SELFTEST_FAILED ran=%d declared=%d fails=%d"
              % (len(ran), len(FIXTURE_NAMES), nfail))
        return 1
    print("HYGIENE_SELFTEST_OK %d/%d (denominator computed from FIXTURE_NAMES;"
          " do not copy that count into prose)" % (len(ran), len(FIXTURE_NAMES)))
    return 0


def clean(dry):
    hits, _ = census(ROOT)
    removed = []
    for rel in hits:


        removed.append(rel)
        if not dry:
            p = os.path.join(ROOT, rel)
            if rel.endswith("/"):
                import shutil
                shutil.rmtree(p, ignore_errors=True)
            else:
                os.remove(p)
    return removed


def check_zip(zip_path):
    import zipfile
    hits, big = [], []
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = [i for i in zf.infolist() if not i.is_dir()]
        scanned = len(entries)
        for info in entries:
            rel = info.filename.replace("\\", "/")
            parts = rel.split("/")
            if rel.startswith("04_数据与参考/许可证与来源/"):
                continue
            if any(p in BAD_DIR_NAMES for p in parts[:-1]) or "/obj/" in ("/" + rel) or "/bitstream_rebuild/work/" in rel:
                hits.append(rel)
                continue
            fn = parts[-1]
            if fn.endswith(BAD_SUFFIX) or (fn.startswith(BAD_NAME_PREFIX) and fn.endswith((".json", ".log"))):
                hits.append(rel)
                continue
            if info.file_size > 30 * 1024 * 1024 and not fn.endswith(COMPRESSED_SUFFIX + VIDEO_SUFFIX):
                big.append((rel, info.file_size))
    for h in hits[:30]:
        print("HYGIENE-ZIP-HIT %s" % h)
    for rel, sz in big[:20]:
        print("HYGIENE-ZIP-BIG %s bytes=%d" % (rel, sz))
    if hits or big:
        first = (hits + [b[0] + " big-bytes" for b in big])[0]
        print("HYGIENE_ZIP_FAIL scanned=%d hits=%d big=%d first=%s" % (scanned, len(hits), len(big), first))
        return 1
    print("HYGIENE_ZIP_OK scanned=%d hits=0 big=0 archive=%s" % (scanned, os.path.basename(zip_path)))
    return 0


def main():
    os.chdir(ROOT)
    if "--zip" in sys.argv:
        idx = sys.argv.index("--zip")
        if idx + 1 >= len(sys.argv):
            print("HYGIENE_ZIP_FAIL missing path after --zip")
            return 2
        return check_zip(sys.argv[idx + 1])
    if "--selftest" in sys.argv:
        return selftest()
    if "--clean" in sys.argv:
        removed = clean(dry="--dry" in sys.argv)
        hits2, scanned2 = census(ROOT)
        for r in removed:
            print("HYGIENE-REMOVED %s" % r)
        if hits2:
            print("HYGIENE_CLEAN_INCOMPLETE removed=%d remaining=%d %s"
                  % (len(removed), len(hits2), hits2[:5]))
            return 1
        print("HYGIENE_CLEAN_OK removed=%d remaining=0 scanned=%d"
              % (len(removed), scanned2))
        return 0
    hits, scanned = census(ROOT)
    big, packed, movie = big_files(ROOT)
    if scanned < 50:
        print("HYGIENE_FAIL corpus=%d reason=SCANNED-TOO-FEW (corpus looks truncated,"
              " refusing to call it green)" % scanned)
        return 2
    problems, notes, counts = audit_rules(ROOT)
    for h in hits:
        print("HYGIENE-HIT %s" % h)
    for rel, sz in big:
        print("HYGIENE-BIG %s bytes=%d  (>10MB 明文产物；用 "
              "python flow/compress_artifact.py 压，回读验过才删原件)" % (rel, sz))
    for rel, sz in packed:
        print("HYGIENE-PACKED-EXEMPT %s bytes=%d (已是压缩形态)" % (rel, sz))
    for rel, sz in movie:
        print("HYGIENE-VIDEO-EXEMPT %s bytes=%d (Demo 成片本体，受 100MB 上限门管)"
              % (rel, sz))
    for n in notes:

        print("HYGIENE-RULE-NOTE %s" % n)
    for m in problems:

        print("HYGIENE-RULE-FAIL %s" % m)
    if hits or big or problems:


        first = (hits + [b[0] + " big-bytes" for b in big] + list(problems) + ["(无)"])[0]
        print("HYGIENE_FAIL hits=%d big=%d rules=%d scanned=%d note=%d 首例=%s"
              " (remove/compress the middleware, or list non-regenerable ones"
              " in the whitelist with a reason)"
              % (len(hits), len(big), len(problems), scanned, len(notes),
                 first[:150]))
        return 1
    print("HYGIENE_OK scanned=%d hits=0 big=0 packed=%d video=%d rules=0 note=%d"
          " rb_scanned=%d rb_skipped=%d rc_paths=%d"
          % (scanned, len(packed), len(movie), len(notes),
             counts["rb_scanned"], counts["rb_skipped"], counts["rc_refs_paths"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
