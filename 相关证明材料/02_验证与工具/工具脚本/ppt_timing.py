#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the rehearsal schedule for the slides, live board demo and questions."""
from __future__ import print_function
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
EXPECTED_PAGES = 33
TALK_PAGES = [
    (1, 35), (2, 25), (3, 35), (4, 35), (5, 45),
    (6, 35), (7, 35), (8, 50), (9, 65), (10, 55),
    (19, 75), (22, 35), (24, 45), (25, 35), (31, 45),
    (32, 25), (33, 45),
]
LIVE_DEMO_SECONDS = 300
QUESTION_SECONDS = 120
LIMIT_SECONDS = 1200


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    src = ROOT / "docs/答辩PPT.md"
    text = src.read_text(encoding="utf-8")
    slides = []
    for m in re.finditer(r"^## 第\s*(\d+)\s*页\s*·\s*(.+)$", text, re.M):
        slides.append({"page": int(m.group(1)), "title": m.group(2).strip()})
    if len(slides) != EXPECTED_PAGES:
        raise SystemExit("PPT_TIMING_SHAPE_CHANGED pages=%d expected=%d; update TALK_PAGES" %
                         (len(slides), EXPECTED_PAGES))
    if [s["page"] for s in slides] != list(range(1, len(slides) + 1)):
        raise SystemExit("PPT_TIMING_PAGE_GAP")
    elapsed = 0
    live_slides = []
    for page, sec in TALK_PAGES:
        slide = slides[page - 1]
        slide["seconds"] = sec
        slide["start_s"] = elapsed
        elapsed += sec
        slide["end_s"] = elapsed
        live_slides.append(slide)
    demo_end = elapsed + LIVE_DEMO_SECONDS
    total = demo_end + QUESTION_SECONDS
    out = {
        "schema": "epv32.ppt.timing.v1",
        "source": "docs/答辩PPT.md",
        "source_sha256": sha(src),
        "official_limit_minutes": LIMIT_SECONDS // 60,
        "target_seconds": total,
        "total_seconds": total,
        "total_minutes": round(total / 60.0, 3),
        "contingency_seconds": LIMIT_SECONDS - total,
        "slides": live_slides,
        "live_demo": {"start_s": elapsed, "end_s": demo_end, "seconds": LIVE_DEMO_SECONDS},
        "questions": {"start_s": demo_end, "end_s": total, "seconds": QUESTION_SECONDS},
        "appendix_pages": [page["page"] for page in slides if page not in live_slides],
    }
    dest = ROOT / "03_实验与结果/results/ppt/timing.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("PPT_TIMING_OK slides=%d total=%ds contingency=%ds" %
          (len(live_slides), total, out["contingency_seconds"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
