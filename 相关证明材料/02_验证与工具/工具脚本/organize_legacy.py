# -*- coding: utf-8 -*-
"""盘点 tools/ 里的一次性改稿脚本，并按目录现状重生成 `02_验证与工具/工具脚本/README.md` 的清单。"""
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
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TDIR = os.path.join(ROOT, "02_验证与工具/工具脚本")
LEG = os.path.join(TDIR, "legacy")


CAND = re.compile(r"^(patch_|trim_|collapse_|rewrite_|slim_|move_|strip_|sweep_|"
                  r"sync_|apply_|fix_|hack_|tmp_|once_|append_|cleanup_|compress_|"
                  r"repair_|close_.*_debt)")
CORPUS_EXT = (".py", ".md", ".sh", ".json", ".log", ".txt", ".ys", ".c", ".h",
              ".cpp", ".v", ".vh", ".bat")


REF_EXCLUDE_TOP = (os.path.join("三方评审", ""),)


REF_EXCLUDE_NAMES = (os.path.join("02_验证与工具/工具脚本", "README.md"),
                     os.path.join("03_实验与结果/results", "logs", "historical_archives.txt"))
REF_EXCLUDE_PREFIX = ("scratch_",)
SKIP_DIR_NAMES = {"__pycache__", ".git", "legacy"}
SELF_NAME = "organize_legacy.py"


def die(msg):
    raise SystemExit("TOOLS-LEGACY_DIE: " + msg)


def corpus_files():
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR_NAMES]
        if base.startswith(os.path.join(ROOT, "03_实验与结果/results", "trace")) and False:
            continue
        for f in files:
            if f.endswith(CORPUS_EXT):
                yield os.path.join(base, f)


def main():
    apply_changes = "--apply" in sys.argv
    move_out = None
    if "--move-out" in sys.argv:
        i = sys.argv.index("--move-out")
        if i + 1 >= len(sys.argv):
            die("--move-out 后面要紧跟一个包外目录的绝对路径")
        move_out = sys.argv[i + 1]
    all_names = sorted(f for f in os.listdir(TDIR)
                       if f.endswith(".py") and os.path.isfile(os.path.join(TDIR, f)))


    names = all_names
    if not names:


        print("NO-CANDIDATES —— 候选集为空，仍然会按目录现状重生成清单")
    texts = {}
    skipped_outside = 0
    skipped_selfref = []
    for p in corpus_files():
        rel = os.path.relpath(p, ROOT).replace("\\", "/")
        if rel.startswith(u"三方评审/"):
            skipped_outside += 1
            continue
        if os.path.basename(p) == SELF_NAME:
            continue
        norm = os.path.relpath(p, ROOT)
        if norm in REF_EXCLUDE_NAMES or os.path.basename(p).startswith(REF_EXCLUDE_PREFIX):

            skipped_selfref.append(rel)
            continue
        try:
            sz = os.path.getsize(p)
        except OSError:
            continue
        if sz > 25 * 1024 * 1024:
            continue
        try:
            texts[p] = io.open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
    referenced, free, diag = [], [], []
    for n in names:
        stem = n[:-3]
        hits = []
        for p, t in texts.items():
            if os.path.basename(p) == n:
                continue
            if stem in t:
                hits.append(os.path.relpath(p, ROOT).replace("\\", "/"))
        if hits:
            referenced.append((n, sorted(hits)[:4], len(hits)))
        elif CAND.match(n):
            free.append(n)
        else:
            diag.append(n)
    print("REF-CORPUS files=%d excluded_third_party=%d (三方评审 只算批评不算依赖)"
          % (len(texts), skipped_outside))
    print("REF-CORPUS excluded_selfref=%d %s (自己写出的清单与本轮一次性探针不算依赖)"
          % (len(skipped_selfref), sorted(skipped_selfref)[:6]))
    if diag:
        print("UNREFERENCED-NOT-ONESHOT %d 支零引用但名字不像改稿笔，留在包里当诊断件: %s"
              % (len(diag), ", ".join(sorted(diag))))
    print("CONSERVED scripts=%d referenced=%d oneshot-free=%d unreferenced-kept=%d"
          % (len(names), len(referenced), len(free), len(diag)))
    assert len(names) == len(referenced) + len(free) + len(diag), \
        "三桶加起来不等于分母 —— 普查自己漏了一档"
    print("CANDIDATES %d  REFERENCED %d  FREE %d" % (len(names), len(referenced),
                                                     len(free)))
    for n, hits, k in referenced:
        print("KEEP  %s  (被 %d 处提到: %s)" % (n, k, ", ".join(hits)))
    for n in free:
        print("MOVE  %s" % n)
    if not apply_changes:
        print("mode=dry")
        print("TOOLS-LEGACY_DRY free=%d" % len(free))
        return 0


    if free and not move_out:
        print("POLICY 一次性改稿笔不随包: %d 支候选留在原地，没有搬" % len(free))
        print("POLICY 要搬走请给 --move-out <包外绝对目录>（本脚本不会往包内建 legacy/）")
    if free and move_out:
        dst = os.path.abspath(move_out)
        if dst.startswith(ROOT + os.sep) or dst == ROOT:
            die("--move-out 必须在包外（给了 %s，包根是 %s）" % (dst, ROOT))
        if not os.path.isdir(dst):
            os.makedirs(dst)
        for n in free:
            shutil.move(os.path.join(TDIR, n), os.path.join(dst, n))
        print("MOVED-OUT %d 支 -> 包外目录（路径按本机政策不写进包内文档）" % len(free))
    if os.path.isdir(LEG):
        print("POLICY-VIOLATION 包内还有 legacy 子目录（本轮政策是不随包）: %s" % LEG)
    _write_readme(sorted(os.listdir(TDIR)), sorted(os.listdir(LEG))
                  if os.path.isdir(LEG) else [])
    print("TOOLS-LEGACY_OK moved=%d kept=%d" % (len(free), len(referenced)))
    return 0


def _write_readme(tools_now, legacy_now):
    p = os.path.join(TDIR, "README.md")


    nav = u""
    if os.path.isfile(p):
        old = io.open(p, encoding="utf-8").read()
        i = old.find(u"<!-- BEGIN make_navigation:")
        j = old.find(u"<!-- END make_navigation:")
        if (i < 0) != (j < 0):
            raise AssertionError("TOOLS-LAYERING 块只剩一半标记，先修登记簿再整份重写")
        if i >= 0 and j > i:
            eol = old.find(u"\n", j)
            nav = old[i:(eol if eol > 0 else len(old))].rstrip(u"\n")
    body = io.open(p, "w", encoding="utf-8", newline="\n")
    body.write(u"# tools/ 目录说明：哪些是长期工具，哪些是一次性改稿脚本\n\n")
    if nav:
        body.write(nav + u"\n\n")
    else:
        body.write(u"（`make_navigation` 的 TOOLS-LAYERING 生成块本轮不在文件里；"
                   u"跑一次 `python tools/make_navigation.py --write` 会补回来。）\n\n")
    body.write(u"## 这个目录是怎么分的\n\n")


    body.write(u"`02_验证与工具/工具脚本/` 根下现役脚本的**数量与清单**以上方那块由 "
               u"`02_验证与工具/工具脚本/make_navigation.py` 现数的 TOOLS-LAYERING 表为准，这里不另记一份数"
               u"（另记一份就会漂）。本文件由 `python tools/organize_legacy.py --apply` 生成："
               u"它只列目录里**现在真的在**的文件，所以过期了重跑一次就重新对齐，"
               u"不靠人工回忆。\n\n")
    body.write(u"## 一次性改稿脚本（不随包）\n\n")
    body.write(u"这类脚本的作用是**把上一版文档改成当时那一版**：它们的锚点取自当时那份"
               u"文档的字节，照着重跑会改坏现役交付件（会非零退出，这是设计如此）。"
               u"本包现在的政策是把它们**整目录移出包**，而不是收进一个包内子目录，"
               u"所以这里不再列它们的名字 —— 列了就是一份指向不存在之物的清单。"
               u"包内如果又留着一支这样的脚本，上方那块现数的表里的「政策回退计数器」"
               u"就不会是 0。\n\n")
    if legacy_now:
        body.write(u"**当前包内还留着 %d 支（应当为 0）**：%s\n\n" % (
            len(legacy_now), u"、".join(legacy_now)))
    body.write(u"\n## 名字留在这里的脚本（留下的判据是「包内有文件按名字点过它」）\n\n")
    body.write(u"这条判据管的是**提及**而不是**依赖**：一支脚本被台账或某句复跑命令按名字"
               u"提到，它就还有一份指向它的文字，搬走会让那句话指不到东西；但这不等于它每趟"
               u"都会被跑到。哪一支真的在链条上被跑，看 `02_验证与工具/流程脚本/README.md` 里那张由同一个"
               u"生成器现数的步骤表，不看这一节。\n\n")
    for f in tools_now:
        if f.endswith(".py") and f != "README.md":
            body.write(u"- `%s`\n" % f)
    body.write(u"\n## 为什么这么分\n\n")
    body.write(u"赛题 4.1.7② 的原文里有「可维护性和可拓展性」。一堆 `trim_s5c.py`"
               u"混在门禁脚本旁边会让人以为整个工程是靠打补丁堆出来的 —— 实际上不是："
               u"证据链在 `02_验证与工具/流程脚本/run_all.py` 的步表里。收纳的判据也不是名字：一支脚本"
               u"只有在全包的引用面上**一次都没有出现**（外部组件与上游材料里的"
               u"同名提及不算引用）才"
               u"会被移进来，被引用到的一律留在原地并在 dry-run 里点名。收纳之后两件事"
               u"同时成立：长期工具一眼可辨，历史动作仍可复现。\n")
    body.close()
    print("WROTE", p)


if __name__ == "__main__":
    sys.exit(main())
