#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export CRC16-protected telemetry and VRF activity streams from verified archives."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from codec import Frame, StreamDecoder, encode, load_activity, load_json, records_json, sha256_file, write_json_atomic
from tools.autotile.parser import load_model


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _prov(path: Path, provenance_mode: str) -> dict:
    digest = sha256_file(path)
    if provenance_mode == "relative":
        try:
            label = path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            label = str(path.resolve())
    else:
        label = str(path.resolve())
    return {"path": label, "sha256": digest}


def _parse_uart_int(uart: str, key: str) -> int:
    match = re.search(rf"{re.escape(key)}\s+(-?\d+)", uart)
    if not match:
        raise ValueError(f"Missing {key} in UART log")
    return int(match.group(1))


def build_verified_frames() -> tuple[list[Frame], list[dict]]:
    nn_bench = _load("03_实验与结果/结构化记录/nn_bench.json")
    kernel = _load("03_实验与结果/结构化记录/opt__kernel__summary.json")
    profile = _load("03_实验与结果/结构化记录/sim__epv_profile.json")
    wbuf = _load("03_实验与结果/结构化记录/night_road_next10__day12_conv2_weight_buffer__summary.json")
    timing = _load("03_实验与结果/结构化记录/night_road_next10__day15_release__timing__results__summary.json")

    arms = {arm["arm"]["name"]: arm for arm in kernel["arms"]}
    samples = int(kernel["samples_required"])
    ctrl = arms["control16"]
    macs_per_cifar = int(ctrl["metrics"]["macs_info"]) // samples

    def arm_frame(seq: int, layer: int, name: str) -> Frame:
        arm = arms[name]
        m = arm["metrics"]
        ic = arm["instruction_census"]
        return Frame(
            mode=1,
            layer=layer,
            seq=seq,
            hardware_live=False,
            synthetic=False,
            activity_valid=True,
            metrics={
                "cycles": int(m["epv_cycles"]) // samples,
                "instret": int(m["epv_instret"]) // samples,
                "epv_mem_cycles": (int(ic["lvb"]) + int(ic["svb"])) // samples,
                "mac_ops": macs_per_cifar,
                "active_lanes": max(1, min(16, round(16 * float(m["lane_efficiency_pct"]) / 100.0))),
                "total_lanes": 16,
                "top1": int(m["top1_epv"]),
            },
        )

    uart = profile["uart"]
    logits4 = [int(v) for v in wbuf["day12_simulation"]["final_ten_signed_scores"][:4]]
    scores10 = [int(v) for v in wbuf["day12_simulation"]["final_ten_signed_scores"]]
    top1_ten = max(range(len(scores10)), key=scores10.__getitem__)
    full_timing = timing["full_new_resident"]

    frames = [

        Frame(
            mode=0, layer=1, seq=0, hardware_live=False, synthetic=False, activity_valid=True,
            metrics={
                "cycles": int(nn_bench["ref_cycles"]),
                "instret": int(nn_bench["ref_instret"]),
                "mac_ops": int(nn_bench["macs"]),
                "active_lanes": 1,
                "total_lanes": 16,
            },
        ),

        Frame(
            mode=1, layer=1, seq=1, hardware_live=False, synthetic=False, activity_valid=True,
            metrics={
                "cycles": int(nn_bench["epv_cycles"]),
                "instret": int(nn_bench["epv_instret"]),
                "mac_ops": int(nn_bench["macs"]),
                "active_lanes": 16,
                "total_lanes": 16,
            },
        ),

        Frame(
            mode=0, layer=2, seq=2, hardware_live=False, synthetic=False, activity_valid=True,
            metrics={
                "cycles": int(ctrl["metrics"]["ref_cycles"]) // samples,
                "instret": int(ctrl["metrics"]["ref_instret"]) // samples,
                "mac_ops": macs_per_cifar,
                "active_lanes": 1,
                "total_lanes": 16,
                "top1": int(ctrl["metrics"]["top1_ref"]),
            },
        ),

        arm_frame(3, 2, "control16"),
        arm_frame(4, 2, "dot8_nhwc"),
        arm_frame(5, 2, "vmac_bcast4"),
        arm_frame(6, 2, "vmac_bcast8"),
        arm_frame(7, 2, "vmac_bcast16_tail"),

        Frame(
            mode=2, layer=3, seq=8, hardware_live=False, synthetic=False, activity_valid=True,
            metrics={
                "cycles": int(profile["cycles"]),
                "instret": int(profile["retired"]),
                "epv_mem_cycles": _parse_uart_int(uart, "PROFILE_MEM_WORDS"),
                "mac_ops": _parse_uart_int(uart, "PROFILE_MAC_OPS"),
                "stall_cycles": _parse_uart_int(uart, "PROFILE_STALL_CYCLES"),
                "active_lanes": _parse_uart_int(uart, "PROFILE_ACTIVE_LANES"),
                "total_lanes": _parse_uart_int(uart, "PROFILE_TOTAL_LANES"),
            },
        ),

        Frame(
            mode=1, layer=4, seq=9, hardware_live=False, synthetic=False, activity_valid=True,
            metrics={
                "cycles": round(float(full_timing["conv1_cycles"]["mean"])),
                "active_lanes": 16,
                "total_lanes": 16,
            },
        ),

        Frame(
            mode=1, layer=5, seq=10, hardware_live=False, synthetic=False, activity_valid=True,
            metrics={
                "cycles": round(float(full_timing["conv2_cycles"]["mean"])),
                "epv_mem_cycles": int(wbuf["day12_simulation"]["buffer"]["misses"]),
                "mac_ops": 147456,
                "active_lanes": 16,
                "total_lanes": 16,
                "top1": top1_ten,
                "logits": logits4,
            },
        ),

        Frame(
            mode=1, layer=6, seq=11, hardware_live=False, synthetic=False, activity_valid=True,
            metrics={
                "cycles": round(float(full_timing["image_cycles"]["mean"])),
                "active_lanes": 16,
                "total_lanes": 16,
                "top1": top1_ten,
                "logits": logits4,
            },
        ),
    ]

    archive_refs = [
        {"path": rel, "sha256": sha256_file(ROOT / rel)}
        for rel in (
            "03_实验与结果/结构化记录/nn_bench.json",
            "03_实验与结果/结构化记录/opt__kernel__summary.json",
            "03_实验与结果/结构化记录/sim__epv_profile.json",
            "03_实验与结果/结构化记录/night_road_next10__day12_conv2_weight_buffer__summary.json",
            "03_实验与结果/结构化记录/night_road_next10__day15_release__timing__results__summary.json",
        )
    ]
    return frames, archive_refs


def build_verified_activity(stream_path: Path, provenance_mode: str) -> dict:
    ir_rel = "03_实验与结果/结构化记录/opt__autotile__models__cifar10_int8.json"
    ir_path = ROOT / ir_rel
    model = load_model(str(ir_path), str(ROOT))
    layers = []
    for index, layer in enumerate(model.graph.layers):
        weights = layer.weights
        registers = []
        for reg in range(min(20, max(1, (len(weights) + 15) // 16))):
            chunk = [max(-128, min(127, int(x))) for x in weights[reg * 16:(reg + 1) * 16]]
            chunk += [0] * (16 - len(chunk))
            registers.append({"reg": reg, "lanes": chunk})
        layers.append({"layer": index + 1, "name": layer.name, "registers": registers})
    return {
        "schema": "epv-vrf-activity-v1",
        "source": _prov(stream_path, provenance_mode),
        "ir_source": _prov(ir_path, provenance_mode),
        "synthetic": False,
        "hardware_live": False,
        "status": "VERIFIED AUTOTILE IR & ARCHIVE TELEMETRY MAP; HARDWARE_LIVE FALSE",
        "source_kind": "verified-archive-and-autotile-ir",
        "layers": layers,
    }


def export_verified(out_dir: Path, provenance_mode: str = "relative") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, archive_refs = build_verified_frames()
    stream_path = out_dir / "verified_telemetry.bin"
    json_path = out_dir / "verified_telemetry.json"
    activity_path = out_dir / "verified_vrf_activity.json"
    summary_path = out_dir / "verified_provenance.json"

    raw = b"".join(encode(frame) for frame in frames)
    stream_path.write_bytes(raw)
    decoder = StreamDecoder()
    decoded = decoder.feed(raw)
    decoder.finish()
    if decoded != frames:
        raise RuntimeError("Verified telemetry stream codec round-trip failed")

    source = _prov(stream_path, provenance_mode)
    telemetry_doc = records_json(frames, source)
    write_json_atomic(json_path, telemetry_doc)

    activity_doc = build_verified_activity(stream_path, provenance_mode)
    write_json_atomic(activity_path, activity_doc)


    load_json(json_path)
    load_activity(activity_path)

    write_json_atomic(
        summary_path,
        {
            "schema": "epv32-verified-telemetry-provenance-v1",
            "synthetic": False,
            "hardware_live": False,
            "activity_valid": True,
            "frames": len(frames),
            "bytes": len(raw),
            "binary": _prov(stream_path, provenance_mode),
            "json": _prov(json_path, provenance_mode),
            "activity": _prov(activity_path, provenance_mode),
            "archive_sources": archive_refs,
        },
    )
    return {
        "frames": len(frames),
        "bytes": len(raw),
        "stream": str(stream_path),
        "json": str(json_path),
        "activity": str(activity_path),
        "summary": str(summary_path),
        "sha256": source["sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "03_实验与结果/results/profiler/verified")
    parser.add_argument("--provenance-mode", choices=("relative", "resolved"), default="relative")
    args = parser.parse_args()
    result = export_verified(args.out, provenance_mode=args.provenance_mode)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
