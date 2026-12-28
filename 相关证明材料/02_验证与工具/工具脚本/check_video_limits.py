#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check arbitrary Demo video files against the official 10min/100MB limits."""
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
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent.parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def measure_container(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frames <= 0:
            return None
        return {"fps": fps, "frames": frames, "duration_s": frames / fps}
    finally:
        cap.release()


def evaluate(path, max_seconds=600.0, max_bytes=100 * 1048576, measured=None):
    p = Path(path)
    if not p.is_file() or p.stat().st_size <= 0:
        return {"schema": "epv32.video_limits.v1", "file": str(p), "verdict": "FAIL",
                "problems": ["missing or empty file"]}
    m = measured if measured is not None else measure_container(p)
    problems = []
    if not m:
        problems.append("container unreadable or has no positive fps/frame count")
    size = p.stat().st_size
    if size > max_bytes:
        problems.append("size %d exceeds %d" % (size, max_bytes))
    if m and m.get("duration_s", 1e99) > max_seconds:
        problems.append("duration %.3f exceeds %.3f" % (m["duration_s"], max_seconds))
    return {"schema": "epv32.video_limits.v1", "file": str(p), "verdict": "PASS" if not problems else "FAIL",
            "sha256": sha256(p), "size_bytes": size, "limit_size_bytes": max_bytes,
            "container": m, "duration_s": m.get("duration_s") if m else None,
            "limit_duration_s": max_seconds, "problems": problems,
            "official_rule": "Demo <=10 minutes and <=100 MB; content confidentiality still requires human review"}


def selftest():
    with tempfile.TemporaryDirectory(prefix="epv32_video_") as td:
        p = Path(td) / "demo.mp4"
        p.write_bytes(b"fixture")
        good = {"fps": 10.0, "frames": 6000, "duration_s": 600.0}
        assert evaluate(p, measured=good)["verdict"] == "PASS"
        long = dict(good, frames=6001, duration_s=600.1)
        assert "duration" in " ".join(evaluate(p, measured=long)["problems"])
        bad = evaluate(p, max_bytes=1, measured=good)
        assert "size" in " ".join(bad["problems"])
        with mock.patch.object(sys.modules[__name__], "measure_container", return_value=None):
            assert evaluate(p)["verdict"] == "FAIL"
        assert evaluate(Path(td) / "missing.mp4", measured=good)["verdict"] == "FAIL"
    print("VIDEO_LIMITS_SELFTEST_OK 5/5")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.file:
        ap.error("需要视频文件路径")
    out = evaluate(args.file)
    if args.write:
        dest = Path(args.write)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
