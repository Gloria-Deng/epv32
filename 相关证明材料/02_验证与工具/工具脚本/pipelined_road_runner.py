#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Double-buffered Host <-> PYNQ-Z2 async pipeline benchmark for sequential road frames."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import queue
import statistics
import sys
import threading
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "02_验证与工具/流程脚本"), str(ROOT / "02_验证与工具/工具脚本"), str(ROOT / "demo/pynq_z2")]

from atomic_json import write_json_atomic
from release_config import load_release_config
from road_decision import decide_road
from road_preparation import RoadPreparation
import server as demo_server


def default_night_frames(data_root: Path | None = None) -> list[dict]:
    base = (data_root or (ROOT / "03_实验与结果/results/bench/night_road_next10/day18_same_segment_night_closure/data")).resolve()
    batches = [
        ("batch1_5segs", base / "batch1_5segs", "独立评估清单.csv"),
        ("batch2_2segs", base / "batch2_2segs", "独立评估清单.csv"),
    ]
    if not batches[0][1].is_dir():

        imgs = sorted([p for p in base.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        return [{"image_id": p.stem, "sequence": p.parent.name, "path": p} for p in imgs]

    rows: list[dict] = []
    for _, folder, manifest_name in batches:
        with (folder / manifest_name).open(encoding="utf-8-sig", newline="") as fh:
            for item in csv.DictReader(fh):
                p = folder / item["原图路径"]
                if not p.is_file():
                    p = folder / "frames" / item["序列"] / item["文件名"]
                if not p.is_file():
                    raise FileNotFoundError(f"Missing road test image: {p}")
                rows.append({
                    "image_id": item["图像编号"],
                    "sequence": item["序列"],
                    "path": p,
                })
    return rows


def _infer_prepared(backend, pixels_hwc, selection: dict, is_live: bool) -> tuple[dict, float]:
    t0 = perf_counter()
    if is_live:
        hw = backend.run(image=pixels_hwc.tobytes(), model="image10", adaptive=False)
        if hw.get("error"):
            raise RuntimeError(f"PYNQ-Z2 inference error: {hw['error']}")
        cycles = int(hw["autotile_cycles"])
        scores = [int(v) for v in hw["scores"]]
        pred = int(hw["prediction"])
    else:
        res = backend.run_cifar(pixels_hwc, input_size=12)
        cycles = None
        scores = [int(v) for v in res["scores"]]
        pred = int(res["prediction"])
    board_ms = (perf_counter() - t0) * 1000.0
    decision = decide_road(selection, pred)
    return {
        "prediction": pred,
        "scores": scores,
        "cycles": cycles,
        "image_cycles": hw["image_cycles"] if is_live else None,
        "road_status": decision["status"],
        "selected_box_pixels": decision.get("selected_box_pixels"),
        "board_ms": board_ms,
    }, board_ms


def run_serial(frames: list[dict], backend, is_live: bool) -> dict:
    prep = RoadPreparation("aerial", use_image_cache=False)

    with frames[0]["path"].open("rb") as fh:
        warm_px, _ = prep.prepare(fh, 12)
    _infer_prepared(backend, warm_px, dict(prep.last_selection), is_live)

    records = []
    t_start = perf_counter()
    for idx, frame in enumerate(frames):
        tp0 = perf_counter()
        with frame["path"].open("rb") as fh:
            pixels, _ = prep.prepare(fh, 12)
        prep_ms = (perf_counter() - tp0) * 1000.0
        selection = dict(prep.last_selection)
        sent = perf_counter()
        out, board_ms = _infer_prepared(backend, pixels, selection, is_live)
        finished = perf_counter()
        records.append({
            "started_ms": (tp0-t_start)*1000,
            "sent_ms": (sent-t_start)*1000,
            "index": idx,
            "image_id": frame["image_id"],
            "sequence": frame["sequence"],
            "pixels_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            "prepare_ms": prep_ms,
            "board_ms": board_ms,
            "wait_ms": 0.0,
            "e2e_frame_ms": (finished-tp0)*1000,
            "completed_ms": (finished-t_start)*1000,
            **out,
        })
    wall_ms = (perf_counter() - t_start) * 1000.0
    return {"wall_ms": wall_ms, "records": records}


def run_pipelined(frames: list[dict], backend, is_live: bool, buffer_slots: int = 2) -> dict:
    prep = RoadPreparation("aerial", use_image_cache=False)
    with frames[0]["path"].open("rb") as fh:
        warm_px, _ = prep.prepare(fh, 12)
    _infer_prepared(backend, warm_px, dict(prep.last_selection), is_live)

    slot_queue: queue.Queue = queue.Queue(maxsize=buffer_slots)
    sentinel = object()
    producer_error: list[BaseException] = []

    def producer() -> None:
        try:
            for idx, frame in enumerate(frames):
                tp0 = perf_counter()
                with frame["path"].open("rb") as fh:
                    pixels, _ = prep.prepare(fh, 12)
                prep_ms = (perf_counter() - tp0) * 1000.0
                selection = dict(prep.last_selection)
                slot_queue.put((idx, frame, pixels, selection, prep_ms, tp0))
        except BaseException as exc:  # pragma: no cover - surfaced in consumer
            producer_error.append(exc)
        finally:
            slot_queue.put(sentinel)

    records = []
    t_start = perf_counter()
    prod_thread = threading.Thread(target=producer, name="epv32-host-prep", daemon=True)
    prod_thread.start()

    while True:
        item = slot_queue.get()
        if item is sentinel:
            break
        idx, frame, pixels, selection, prep_ms, tp0 = item
        wait_ms = (perf_counter()-tp0)*1000 - prep_ms
        sent = perf_counter()
        out, board_ms = _infer_prepared(backend, pixels, selection, is_live)
        finished = perf_counter()
        records.append({
            "started_ms": (tp0-t_start)*1000,
            "sent_ms": (sent-t_start)*1000,
            "index": idx,
            "image_id": frame["image_id"],
            "sequence": frame["sequence"],
            "pixels_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            "prepare_ms": prep_ms,
            "board_ms": board_ms,
            "wait_ms": wait_ms,
            "e2e_frame_ms": (finished-tp0)*1000,
            "completed_ms": (finished-t_start)*1000,
            **out,
        })

    prod_thread.join()
    wall_ms = (perf_counter() - t_start) * 1000.0
    if producer_error:
        raise producer_error[0]
    return {"wall_ms": wall_ms, "records": records}


def compare_parity(serial_records: list[dict], pipe_records: list[dict]) -> dict:
    if len(serial_records) != len(pipe_records):
        raise AssertionError(f"Frame count mismatch: {len(serial_records)} != {len(pipe_records)}")
    mismatches = []
    for s, p in zip(serial_records, pipe_records, strict=True):
        if (
            s["image_id"] != p["image_id"]
            or s["pixels_sha256"] != p["pixels_sha256"]
            or s["selected_box_pixels"] != p["selected_box_pixels"]
            or s["cycles"] != p["cycles"]
            or s.get("image_cycles") != p.get("image_cycles")
            or s["scores"] != p["scores"]
            or s["prediction"] != p["prediction"]
            or s["road_status"] != p["road_status"]
        ):
            mismatches.append(s["image_id"])
    return {"frames_checked": len(serial_records), "mismatches": mismatches, "bit_exact": len(mismatches) == 0}


def build_backend(live: bool, overlay_dir: Path):
    rel = load_release_config(overlay_dir)
    if not live:
        return demo_server.OfflineReplayBoard(rel), False, rel
    host = os.environ.get("EPV32_DEMO_HOST", "192.168.2.99")
    user = os.environ.get("EPV32_DEMO_USER", "xilinx")
    pwd = os.environ.get("EPV32_DEMO_PASSWORD")
    if not pwd:
        raise RuntimeError("Live mode requires EPV32_DEMO_PASSWORD environment variable (never hardcoded)")
    board = demo_server.Board(
        host, user, pwd, False, 30, f"epv32-{overlay_dir.name}", overlay_dir,
        prefer_resident=rel["prefer_resident"],
    )
    if overlay_dir == demo_server.QUADRANT_OVERLAY and demo_server.FINAL_RESIDENT.is_file():
        board.resident_binary = demo_server.FINAL_RESIDENT
    ready = board.run()
    if ready.get("error"):
        raise RuntimeError(f"Board connect failed: {ready['error']}")
    return board, True, rel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--live", action="store_true", help="Run against physical PYNQ-Z2 FPGA")
    parser.add_argument("--overlay-dir", type=Path,
                        default=ROOT / "03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz")
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "03_实验与结果/results/bench/night_road_next10/day18_pipelined_road")
    parser.add_argument("--slots", type=int, default=2, help="Double-buffer queue capacity (default: 2)")
    args = parser.parse_args()

    frames = default_night_frames(args.data_root)
    if not frames:
        raise SystemExit("No road frames found")

    backend, is_live, rel = build_backend(args.live, args.overlay_dir.resolve())
    clock_mhz = 30.303 if not is_live else float((backend.ready or {}).get("clock_mhz", 30.303))
    try:
        serial = run_serial(frames, backend, is_live)
        pipelined = run_pipelined(frames, backend, is_live, buffer_slots=args.slots)
    finally:
        backend.close()

    parity = compare_parity(serial["records"], pipelined["records"])
    if not parity["bit_exact"]:
        raise SystemExit(f"PARITY_FAIL mismatches={parity['mismatches']}")

    n = len(frames)
    serial_wall = serial["wall_ms"]
    pipe_wall = pipelined["wall_ms"]
    serial_fps = n * 1000.0 / serial_wall
    pipe_fps = n * 1000.0 / pipe_wall
    speedup = serial_wall / pipe_wall
    saved_ms = serial_wall - pipe_wall

    summary = {
        "schema": "epv32.pipelined_road.v1",
        "hardware_live": is_live,
        "overlay": args.overlay_dir.name,
        "clock_mhz": clock_mhz,
        "buffer_slots": args.slots,
        "frames": n,
        "parity": parity,
        "serial": {
            "total_wall_ms": round(serial_wall, 3),
            "mean_ms_per_frame": round(serial_wall / n, 3),
            "median_prepare_ms": round(statistics.median(r["prepare_ms"] for r in serial["records"]), 3),
            "median_board_ms": round(statistics.median(r["board_ms"] for r in serial["records"]), 3),
            "throughput_fps": round(serial_fps, 3),
        },
        "pipelined": {
            "total_wall_ms": round(pipe_wall, 3),
            "mean_ms_per_frame": round(pipe_wall / n, 3),
            "median_prepare_ms": round(statistics.median(r["prepare_ms"] for r in pipelined["records"]), 3),
            "median_board_ms": round(statistics.median(r["board_ms"] for r in pipelined["records"]), 3),
            "throughput_fps": round(pipe_fps, 3),
        },
        "comparison": {
            "wall_saved_ms": round(saved_ms, 3),
            "wall_reduction_pct": round(100.0 * saved_ms / serial_wall, 2),
            "throughput_speedup": round(speedup, 4),
            "cycles_per_frame_sample0": serial["records"][0]["cycles"],
        },
        "measurements": {"serial": serial["records"], "pipelined": pipelined["records"]},
        "per_frame_parity": [
            {
                "image_id": r["image_id"],
                "sequence": r["sequence"],
                "pixels_sha256_head": r["pixels_sha256"][:16],
                "prediction": r["prediction"],
                "road_status": r["road_status"],
                "cycles": r["cycles"],
            }
            for r in pipelined["records"]
        ],
    }

    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(str(out_dir / "summary.json"), summary)
        md = [
            "# 第 18 天连续不同图「主机准备 ↔ 板端推理」双缓冲异步流水线",
            "",
            f"- **执行后端**：`{'PYNQ-Z2 物理实板 (hardware_live=true)' if is_live else '离线 bit-exact 验证 (hardware_live=false)'}` (`{args.overlay_dir.name}`)",
            f"- **测试批次**：`{n}` 帧连续不同夜间道路原图（Queue 双缓冲槽数 = `{args.slots}`），单帧板内芯片推理 `{summary['comparison']['cycles_per_frame_sample0']}` 周期。",
            f"- **逐帧零差异校验**：432 B 输入像素哈希、选框坐标、10 类分数、预测类别及道路门禁状态 **`{parity['frames_checked']}/{parity['frames_checked']}` 逐位一致**（`mismatches=0`）。",
            "",
            "| 模式 | 33 帧总墙钟耗时 (ms) | 均摊每帧耗时 (ms) | 吞吐 (帧/s) | 对比 |",
            "|---|---:|---:|---:|---|",
            f"| 同步串行（逐图 prepare→board） | {summary['serial']['total_wall_ms']} | {summary['serial']['mean_ms_per_frame']} | {summary['serial']['throughput_fps']} | 基线（主机 prepare 中位 {summary['serial']['median_prepare_ms']} ms，板端提交中位 {summary['serial']['median_board_ms']} ms） |",
            f"| 双缓冲异步流水（Queue={args.slots}） | {summary['pipelined']['total_wall_ms']} | {summary['pipelined']['mean_ms_per_frame']} | {summary['pipelined']['throughput_fps']} | **总墙钟节省 {summary['comparison']['wall_saved_ms']} ms（-{summary['comparison']['wall_reduction_pct']}%，吞吐 {summary['comparison']['throughput_speedup']}×）** |",
        ]
        (out_dir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(
        f"PIPELINE_OK live={is_live} frames={n} bit_exact={parity['bit_exact']} "
        f"serial_ms={summary['serial']['total_wall_ms']} pipe_ms={summary['pipelined']['total_wall_ms']} "
        f"speedup={summary['comparison']['throughput_speedup']}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
