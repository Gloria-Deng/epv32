#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only worktree delta inventory for single-point integration."""
from __future__ import print_function
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def sha(path):
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_lines(path, args):
    p = subprocess.run(["git"] + args, cwd=str(path), capture_output=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError((p.stdout + p.stderr).decode("utf-8", errors="replace"))
    return (p.stdout + p.stderr).decode("utf-8", errors="replace").splitlines()


def inventory(path):
    path = Path(path).resolve()
    rows = []
    for line in git_lines(path, ["-c", "core.quotePath=false", "status", "--porcelain=v1"]):
        if not line:
            continue
        status = line[:2]
        rel = line[3:].replace("\\", "/")
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        src = path / rel
        dst = ROOT / rel
        src_sha = sha(src)
        dst_sha = sha(dst)
        if not src.is_file():
            state = "DELETED"
        elif not dst.is_file():
            state = "NEW"
        elif src_sha == dst_sha:
            state = "SAME"
        else:
            state = "DIFF"
        rows.append({"status": status, "path": rel, "state": state,
                     "worktree_sha256": src_sha, "main_sha256": dst_sha,
                     "shared_rtl": rel.startswith("01_设计源码/处理器RTL/") and rel.endswith((".v", ".vh", ".sv"))})
    return {"worktree": str(path), "branch": git_lines(path, ["branch", "--show-current"])[0],
            "head": git_lines(path, ["rev-parse", "HEAD"])[0], "files": rows,
            "n_files": len(rows), "n_diff": sum(r["state"] == "DIFF" for r in rows),
            "n_new": sum(r["state"] == "NEW" for r in rows),
            "shared_rtl_conflicts": [r["path"] for r in rows if r["shared_rtl"] and r["state"] == "DIFF"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("worktrees", nargs="*")
    ap.add_argument("--write")
    args = ap.parse_args()
    paths = args.worktrees or [str(ROOT.parent / "_worktrees" / n) for n in
             ("integration", "autotile2", "ecosystem", "demo", "profiler",
              "verify2", "os", "timing", "tmac", "cifar32")]
    out = {"schema": "epv32.worktree_delta.v1", "main": str(ROOT), "worktrees": []}
    for path in paths:
        if not Path(path).is_dir():
            out["worktrees"].append({"worktree": path, "error": "missing"})
            continue
        out["worktrees"].append(inventory(path))
    if args.write:
        dest = Path(args.write)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
