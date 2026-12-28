#!/usr/bin/env python3
"""Publish the three accepted weight-buffer overlays and refresh four-tier resident firmware."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY = HERE.parent
CONFIGS = ("current12", "legacy12", "current10", "preceding5x3")
BASE_OVERLAYS = {
    "current12": "image_night12_conv2_bias_reuse_30mhz",
    "legacy12": "image_night12_vrf20_compat_30mhz",
    "current10": "image10_conv1_4x4_30mhz",
    "preceding5x3": "image_night12_conv1_5x3_30mhz",
}
TARGETS = {
    "image_night12_wbuf36_resident_30mhz": ("current12", "resident", True),
    "image_night12_wbuf36_independent_30mhz": ("current12", "independent", False),
    "image10_wbuf36_resident_30mhz": ("current10", "current10_resident", True),
}
RELEASE_REFERENCES = {
    "current12": ("03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected", 12),
    "current10": ("03_实验与结果/results/bench/cifar10x10_20261204", 10),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-root", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    rebuild = args.rebuild_root.resolve()
    hardware = ROOT / "03_实验与结果/results/pynq_z2"
    candidate = DAY / "day14_resident_weight_buffer"
    summary = json.loads((candidate / "summary.json").read_text(encoding="utf-8"))
    if not summary.get("all_passed"):
        raise SystemExit("Refusing to publish: candidate summary is not all_passed")

    for config in CONFIGS:
        shared = rebuild / config / "shared"
        base = hardware / BASE_OVERLAYS[config]
        for name in ("image.bin", "image10.bin", "kws.bin", "kws_events.bin"):
            if sha(shared / name) != sha(base / name):
                raise SystemExit(f"Rebuilt {config}/{name} differs from its packaged base")
        for name in ("resident.bin", "resident_memory.txt", "resident_weight_layout.json"):
            copy(shared / name, base / name)

    for target, (config, bit_target, prefer_resident) in TARGETS.items():
        destination = hardware / target
        if destination.exists():
            if not args.force:
                raise SystemExit(f"Target already exists: {destination}; use --force")
            resolved = destination.resolve()
            if resolved.parent != hardware.resolve() or resolved.name != target:
                raise SystemExit(f"Refusing to replace unexpected path: {resolved}")
            shutil.rmtree(resolved)
        base = hardware / BASE_OVERLAYS[config]
        shared = rebuild / config / "shared"
        destination.mkdir(parents=True)
        for name in ("cifar_input.txt", "cifar_input10.txt", "image.bin", "image10.bin", "kws.bin",
                     "kws_events.bin", "resident.bin", "resident_memory.txt", "resident_weight_layout.json"):
            copy(shared / name if name.startswith("resident") else base / name, destination / name)
        bit_dir = candidate / "bitstream" / bit_target
        for name in ("epv32_pynq.bit", "epv32_pynq.hwh"):
            copy(bit_dir / name, destination / name)
        report_dir = candidate / "vivado" / bit_target
        for name in ("utilization_placed.rpt", "timing_summary_routed.rpt"):
            copy(report_dir / name, destination / name)
        build = summary["vivado"]["targets"][bit_target]
        reference_model, input_size = RELEASE_REFERENCES[config]
        metadata = {
            "target": target,
            "weight_buffer_target": bit_target,
            "prefer_resident": prefer_resident,
            "input_size": input_size,
            "reference_model": reference_model,
            "image_model": "image10",
            "ranges": build["ranges"],
            "bit_sha256": sha(destination / "epv32_pynq.bit"),
            "resident_sha256": sha(destination / "resident.bin"),
            "source_summary": "03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/summary.json",
        }
        (destination / "weight_buffer.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
