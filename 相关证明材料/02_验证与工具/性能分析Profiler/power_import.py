#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""USB-C / DC power-meter CSV importer and idle/active differential energy calculator."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "02_验证与工具/流程脚本"), str(ROOT / "02_验证与工具/工具脚本"), str(ROOT / "02_验证与工具/性能分析Profiler")]

from atomic_json import write_json_atomic
import codec


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def parse_power_csv(csv_path: Path, *, include_idle_times=False):
    idle_ts = []
    idle_mw: list[float] = []
    active_mw: list[float] = []
    active_ts: list[float] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            phase = (row.get("phase") or "").strip().lower()
            ts = float(row["timestamp_s"])
            if "power_mw" in row and row["power_mw"] not in ("", None):
                p_mw = float(row["power_mw"])
            else:
                v = float(row["voltage_v"])
                a = float(row["current_a"])
                if v <= 0 or a < 0:
                    raise ValueError(f"Invalid physical sample V={v}, A={a} in {csv_path}")
                p_mw = v * a * 1000.0
            if phase == "idle":
                idle_mw.append(p_mw)
                idle_ts.append(ts)
            elif phase == "active":
                active_mw.append(p_mw)
                active_ts.append(ts)

    if not idle_mw or not active_mw:
        raise ValueError(f"{csv_path}: require non-empty 'idle' and 'active' power samples")
    if include_idle_times:
        return idle_mw, active_mw, active_ts, idle_ts
    return idle_mw, active_mw, active_ts


def compute_differential_energy(
    csv_path: Path,
    *,
    frames_in_window: int,
    synthetic: bool,
    hardware_live: bool,
) -> dict:
    if frames_in_window <= 0:
        raise ValueError("frames_in_window must be positive")
    idle_mw, active_mw, active_ts, idle_ts = parse_power_csv(csv_path, include_idle_times=True)
    def time_mean(values, stamps):
        if len(stamps) < 2:
            raise ValueError("Each phase needs at least two timed readings")
        intervals = [b-a for a,b in zip(stamps, stamps[1:])]
        if min(intervals) <= 0:
            raise ValueError("Measurement timestamps must increase within each phase")
        return sum((a+b)*dt/2 for a,b,dt in zip(values, values[1:], intervals))/sum(intervals)
    p_idle = time_mean(idle_mw, idle_ts)
    p_active = time_mean(active_mw, active_ts)
    delta_p = p_active - p_idle
    dt = active_ts[-1] - active_ts[0]
    avg_frame_s = dt / frames_in_window
    total_mj_per_frame = p_active * avg_frame_s
    dynamic_uj_per_frame = delta_p * avg_frame_s * 1000.0
    return {
        "schema": "epv32.power_diff.v1",
        "synthetic": synthetic,
        "hardware_live": hardware_live,
        "measurement_status": (
            "CALIBRATION_FIXTURE_NOT_BOARD_MEASUREMENT"
            if synthetic
            else "PHYSICAL_METER_IMPORTED"
        ),
        "power_csv_source": {
            "path": str(csv_path.resolve()),
            "sha256": sha256_file(csv_path),
        },
        "idle_samples": len(idle_mw),
        "active_samples": len(active_mw),
        "frames_in_window": frames_in_window,
        "active_interval_s": [active_ts[0], active_ts[-1]],
        "active_window_s": round(dt, 4),
        "p_idle_mw": round(p_idle, 2),
        "p_active_mean_mw": round(p_active, 2),
        "delta_p_dynamic_mw": round(delta_p, 2),
        "power_mw_uint32": round(p_active),
        "mj_per_frame_total": round(total_mj_per_frame, 4),
        "uj_per_frame_dynamic": round(dynamic_uj_per_frame, 2),
    }


def inject_power_into_telemetry(
    telemetry_json: Path,
    out_bin: Path,
    out_json: Path,
    power_mw_val: int,
    *,
    synthetic: bool,
    hardware_live: bool,
    active_interval_s=None,
) -> dict:
    src_obj = json.loads(telemetry_json.read_text(encoding="utf-8"))
    new_frames = []
    for rec in src_obj["records"]:
        metrics = dict(rec["metrics"])
        if rec["mode"] == 1:
            metrics["power_mw"] = int(power_mw_val)
        new_frames.append(
            codec.Frame(
                mode=int(rec["mode"]),
                layer=int(rec["layer"]),
                seq=int(rec["seq"]),
                metrics=metrics,
                hardware_live=rec["hardware_live"],
                synthetic=rec["synthetic"],
                activity_valid=bool(rec.get("activity_valid", True)),
            )
        )
    encoded = b"".join(codec.encode(f) for f in new_frames)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(encoded)
    decoded = codec.decode_stream(encoded)
    if len(decoded) != len(new_frames):
        raise AssertionError("70-byte CRC16 round-trip frame count mismatch")
    payload = {
        "schema": codec.JSON_SCHEMA,
        "source": {
            "path": str(out_bin.resolve()),
            "sha256": codec.sha256_bytes(encoded),
        },
        "synthetic": src_obj["synthetic"],
        "hardware_live": src_obj["hardware_live"],
        "power_source": {"hardware_live": hardware_live, "synthetic": synthetic, "phase": "active", "mode": 1, "interval_s": active_interval_s},
        "records": [
            {
                "seq": f.seq, "hardware_live": f.hardware_live, "synthetic": f.synthetic,
                "mode": f.mode,
                "layer": f.layer,
                "metrics": f.metrics,
                "activity_valid": f.activity_valid,
            }
            for f in decoded
        ],
    }
    write_json_atomic(str(out_json), payload)
    return payload


def selftest() -> int:
    verified_tel = ROOT / "03_实验与结果/结构化记录/profiler__verified__verified_telemetry.json"
    with tempfile.TemporaryDirectory(prefix="epv32_pwr_") as td:
        tmp = Path(td)
        csv_p = tmp / "fixture_meter.csv"
        lines = ["timestamp_s,voltage_v,current_a,phase\n"]

        for idx in range(5):
            lines.append(f"{idx * 0.1:.2f},5.05,0.420,idle\n")
        for idx in range(11):
            lines.append(f"{1.0 + idx * 0.1:.2f},5.05,0.500,active\n")
        csv_p.write_text("".join(lines), encoding="utf-8")

        summary = compute_differential_energy(
            csv_p, frames_in_window=50, synthetic=True, hardware_live=False
        )
        assert abs(summary["p_idle_mw"] - 2121.0) < 0.1
        assert abs(summary["p_active_mean_mw"] - 2525.0) < 0.1
        assert abs(summary["delta_p_dynamic_mw"] - 404.0) < 0.1
        assert abs(summary["uj_per_frame_dynamic"] - 8080.0) < 1.0

        out_bin = tmp / "power_tel.bin"
        out_json = tmp / "power_tel.json"
        doc = inject_power_into_telemetry(
            verified_tel, out_bin, out_json, summary["power_mw_uint32"],
            synthetic=True, hardware_live=False,
        )
        epv_frames = [r for r in doc["records"] if r["mode"] == 1]
        assert epv_frames and epv_frames[-1]["metrics"]["power_mw"] == 2525
        assert doc["power_source"]["synthetic"] is True and doc["hardware_live"] is False


        bad_csv = tmp / "bad_meter.csv"
        bad_csv.write_text("timestamp_s,voltage_v,current_a,phase\n0.0,-5.0,0.4,idle\n0.1,5.0,0.5,active\n", encoding="utf-8")
        try:
            parse_power_csv(bad_csv)
            raise AssertionError("Expected negative voltage to be rejected")
        except ValueError:
            pass

    print("POWER_IMPORT_SELFTEST_OK synthetic=True hardware_live=False delta_p=404.0mW metric_bit=9 crc16=PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--power-csv", type=Path, help="External USB-C/DC meter CSV (timestamp_s,voltage_v,current_a,phase)")
    parser.add_argument("--frames", type=int, default=50, help="Number of inferences during the active CSV window")
    parser.add_argument("--telemetry-in", type=Path, default=ROOT / "03_实验与结果/结构化记录/profiler__verified__verified_telemetry.json")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--hardware-live", action="store_true", help="Assert input CSV comes from live connected hardware meter")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if not args.power_csv or not args.out_dir:
        parser.error("--power-csv and --out-dir are required unless --selftest is used")

    summary = compute_differential_energy(
        args.power_csv, frames_in_window=args.frames,
        synthetic=not args.hardware_live, hardware_live=args.hardware_live,
    )
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(out_dir / "power_summary.json"), summary)
    inject_power_into_telemetry(
        args.telemetry_in.resolve(),
        out_dir / "telemetry_with_power.bin",
        out_dir / "telemetry_with_power.json",
        summary["power_mw_uint32"],
        synthetic=not args.hardware_live,
        active_interval_s=summary["active_interval_s"],
        hardware_live=args.hardware_live,
    )
    print(f"POWER_IMPORT_OK p_idle={summary['p_idle_mw']}mW p_active={summary['p_active_mean_mw']}mW "
          f"delta={summary['delta_p_dynamic_mw']}mW uj_per_frame={summary['uj_per_frame_dynamic']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
