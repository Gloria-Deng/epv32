#!/usr/bin/env python3
"""Record hashes for the day-13 deliverables and preserved formal inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FORMAL = ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz/epv32_pynq.bit"
PRODUCTION = ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    files = []
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and path.name != "manifest.json" and "__pycache__" not in path.parts:
            files.append({"path": str(path.relative_to(HERE)), "bytes": path.stat().st_size, "sha256": sha(path)})
    result = {
        "deliverables": files,
        "preserved_formal": {
            "bitstream": str(FORMAL), "bytes": FORMAL.stat().st_size, "sha256": sha(FORMAL),
            "overlay_files": {path.name: sha(path) for path in sorted(PRODUCTION.iterdir()) if path.is_file()},
        },
        "production_rtl_hashes": {
            str(path.relative_to(ROOT)): sha(path)
            for folder in (ROOT / "rtl", ROOT / "sw")
            if folder.exists()
            for path in sorted(folder.rglob("*"))
            if path.is_file() and path.suffix.lower() in (".v", ".vh", ".c", ".h", ".s")
        },
    }
    (HERE / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {len(files)} deliverables")


if __name__ == "__main__":
    main()
