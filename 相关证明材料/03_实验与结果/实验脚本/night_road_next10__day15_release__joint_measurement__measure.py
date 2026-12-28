#!/usr/bin/env python3
"""Compare three night overlays through the normal road preparation path."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
WORKSPACE = HERE.parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "demo/pynq_z2")]
from eval_cifar_flip import CLASSES, image_reference
from release_config import load_release_config
from road_decision import decide_road
from road_preparation import RoadPreparation
from server import Board

SAMPLES = ROOT / "03_实验与结果/results/bench/night_road_next10/day14_uav_samples"
REFERENCE = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"
CONFIGS = {
    "old_night_independent": {
        "overlay": ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz",
        "prefer_resident": False,
        "description": "上一版夜间独立位流，image10.bin",
    },
    "new_night_independent": {
        "overlay": ROOT / "03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz",
        "prefer_resident": False,
        "description": "新权重缓冲夜间独立位流，image10.bin",
    },
    "new_night_resident": {
        "overlay": ROOT / "03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz",
        "prefer_resident": True,
        "description": "新权重缓冲夜间常驻位流，resident.bin",
    },
}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_image(row: dict, workspace: Path, data_root: Path | None) -> Path:
    if data_root is None:
        return workspace / row["local_image"]
    nested = data_root / row["local_image"]
    return nested if nested.is_file() else data_root / Path(row["local_image"]).name


def stats(rows: list[dict], key: str) -> dict:
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    if not values:
        return {"samples": 0}
    return {"samples": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "min": min(values), "max": max(values)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--config", choices=tuple(CONFIGS), action="append")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--summarize-only", action="store_true",
                        help="recompute timing summaries from an existing per_request.csv")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        rows = read_csv(args.out / "per_request.csv")
        for row in rows:
            row["board_compute_ms"] = int(row["image_cycles"]) / float(row["clock_mhz"]) / 1000
        write_csv(args.out / "per_request.csv", rows)
        summary_path = args.out / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for config_id, config in summary["configs"].items():
            selected = [row for row in rows if row["config"] == config_id]
            for key in ("image_cycles", "conv2_cycles", "board_compute_ms", "prepare_ms", "prepare_locate_ms",
                        "board_request_ms", "axi_upload_ms", "arm_wait_ms", "axi_read_ms", "whole_request_ms"):
                config[key] = stats(selected, key)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary["configs"], ensure_ascii=False, indent=2))
        return
    workspace = args.workspace.resolve()
    frames = read_csv(SAMPLES / "frames.csv")
    selected = args.config or list(CONFIGS)
    password = os.environ.get("EPV32_DEMO_PASSWORD")
    if not password:
        raise RuntimeError("EPV32_DEMO_PASSWORD is not set; use run_measurement.ps1")
    all_rows, connections, errors, first_requests = [], [], [], []
    raw_path = args.out / "raw_receipts.jsonl"
    raw_path.unlink(missing_ok=True)

    def raw(value: dict) -> None:
        with raw_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")

    for config_id in selected:
        definition = CONFIGS[config_id]
        release = load_release_config(definition["overlay"], default_input_size=12,
                                      default_reference_model=REFERENCE,
                                      default_prefer_resident=definition["prefer_resident"])
        overlay = release["overlay_dir"]
        size = release["input_size"]
        reference_size, reference = image_reference(release["reference_model"], True)
        if reference_size != size:
            raise RuntimeError(f"{config_id}: reference {reference_size}, configured {size}")
        preparation = RoadPreparation("aerial", locator_model=LOCATOR)
        board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                      os.environ.get("EPV32_DEMO_USER") or "xilinx", password,
                      live_image_clock=30.303, live_image_folder=f"epv32-day15-{config_id}",
                      overlay_dir=overlay, shared=True, prefer_resident=release["prefer_resident"])
        connect_started = perf_counter()
        try:
            ready = board.run()
            connect_ms = (perf_counter() - connect_started) * 1000
            if ready.get("error"):
                raise RuntimeError(ready["error"])
            if ready["image_sizes"].get("image10") != size:
                raise RuntimeError(f"{config_id}: configured {size}, board {ready['image_sizes']}")
            connection = {"config": config_id, "description": definition["description"],
                          "configured": release["configured"], "input_size": size,
                          "reference_model": str(release["reference_model"]),
                          "prefer_resident": release["prefer_resident"], "connect_ms": connect_ms,
                          "bit_sha256": sha256(overlay / "epv32_pynq.bit"),
                          "image10_sha256": sha256(overlay / "image10.bin"),
                          "resident_sha256": sha256(overlay / "resident.bin") if (overlay / "resident.bin").is_file() else "",
                          "ready": ready}
            connections.append(connection)
            raw({"event": "connected", "config": config_id, "receipt": ready,
                 "bit_sha256": connection["bit_sha256"]})
            print(f"{config_id}: size={size}, resident={release['prefer_resident']}, "
                  f"clock={ready['clock_mhz']:.5f} MHz, connect={connect_ms:.1f} ms", flush=True)
            warmup_started = perf_counter()
            with resolve_image(frames[0], workspace, args.data_root).open("rb") as stream:
                warmup_pixels, _ = preparation.prepare(stream, size)
            warmup_receipt = board.run(image=warmup_pixels.tobytes(), adaptive=False, model="image10")
            if warmup_receipt.get("error"):
                raise RuntimeError(warmup_receipt["error"])
            first_requests.append({"config": config_id, "image_id": frames[0]["image_id"],
                                   "whole_request_ms": (perf_counter() - warmup_started) * 1000,
                                   "receipt": warmup_receipt})
            raw({"event": "warmup", "config": config_id, "image_id": frames[0]["image_id"],
                 "receipt": warmup_receipt})
            print(f"{config_id}: warmup complete, firmware_written="
                  f"{warmup_receipt.get('switch', {}).get('firmware_written')}", flush=True)
            for repeat in range(args.repeats):
                for index, frame in enumerate(frames, 1):
                    path = resolve_image(frame, workspace, args.data_root)
                    request_started = perf_counter()
                    with path.open("rb") as stream:
                        pixels, _ = preparation.prepare(stream, size)
                    prepare_done = perf_counter()
                    expected = reference(pixels[None])[0].astype(np.int16)
                    board_started = perf_counter()
                    receipt = board.run(image=pixels.tobytes(), adaptive=False, model="image10")
                    board_done = perf_counter()
                    raw({"event": "inference", "config": config_id, "repeat": repeat,
                         "image_id": frame["image_id"], "receipt": receipt})
                    if receipt.get("error"):
                        raise RuntimeError(receipt["error"])
                    scores = np.asarray(receipt["final_scores"], dtype=np.int16)
                    if not np.array_equal(scores, expected):
                        raise RuntimeError(f"{config_id} {frame['image_id']}: board/reference mismatch")
                    prediction = int(scores.argmax())
                    selection = preparation.last_selection
                    chosen = selection["chosen_pixels"]
                    road = decide_road(selection, prediction)
                    timings = preparation.last_timings
                    cycles = int(receipt["image_cycles"])
                    clock = float(receipt["clock_mhz"])
                    row = {
                        "config": config_id, "repeat": repeat, "image_id": frame["image_id"],
                        "official_sequence_id": frame["official_sequence_id"],
                        "vehicle_status": frame["vehicle_status"], "input_size": size,
                        "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                        "locator_found": int(selection["found"]),
                        "candidate_count": len(selection["candidate_pixels"]),
                        "chosen_left": chosen[0], "chosen_top": chosen[1],
                        "chosen_width": chosen[2], "chosen_height": chosen[3],
                        "chosen_confidence": selection["chosen"][4],
                        "prediction": prediction, "predicted_class_name": CLASSES[prediction],
                        "road_status": road["status"], "reported_vehicle": int(road["report_vehicle"]),
                        "image_cycles": cycles,
                        "conv2_cycles": receipt.get("autotile_layers", [None, None])[1],
                        "clock_mhz": clock, "board_compute_ms": cycles / clock / 1000,
                        "prepare_ms": (prepare_done - request_started) * 1000,
                        "board_request_ms": (board_done - board_started) * 1000,
                        "whole_request_ms": (prepare_done - request_started) * 1000
                                            + (board_done - board_started) * 1000,
                        "axi_upload_ms": receipt.get("axi_upload_ms", ""),
                        "arm_wait_ms": receipt.get("arm_wait_ms", ""),
                        "axi_read_ms": receipt.get("axi_read_ms", ""),
                        "firmware_load_ms": receipt.get("switch", {}).get("load_ms", 0),
                        "firmware_written": int(bool(receipt.get("switch", {}).get("firmware_written"))),
                        "resident_firmware": int(bool(receipt.get("switch", {}).get("resident_firmware"))),
                        **{f"score_{name}": int(value) for name, value in zip(CLASSES, scores)},
                        **{f"prepare_{key}": value for key, value in timings.items()},
                    }
                    all_rows.append(row)
                    print(f"{config_id} {repeat + 1}/{args.repeats} {index}/{len(frames)} "
                          f"{frame['image_id']} cycles={cycles} report={row['reported_vehicle']} "
                          f"whole={row['whole_request_ms']:.3f} ms", flush=True)
        except Exception as exc:
            error = {"config": config_id, "type": type(exc).__name__, "error": str(exc)}
            errors.append(error)
            raw({"event": "error", **error})
            print(f"ERROR {error}", flush=True)
        finally:
            board.close()

    write_csv(args.out / "per_request.csv", all_rows)
    summary = {"frames": len(frames), "sequences": len({row["official_sequence_id"] for row in frames}),
               "repeats": args.repeats, "configs": {}, "connections": connections, "errors": errors,
               "first_requests": first_requests,
               "timing_scope": "prepare includes read/decode/locate/crop/quantize; board stages are board worker timings; "
                               "whole_request_ms is host prepare plus board.run and excludes host reference validation; "
                               "one explicit warmup per overlay is excluded from repeated-request statistics",
               "all_passed": not errors and len(all_rows) == len(selected) * args.repeats * len(frames)}
    for config_id in selected:
        rows = [row for row in all_rows if row["config"] == config_id]
        if not rows:
            continue
        summary["configs"][config_id] = {
            "requests": len(rows), "unique_images": len({row["image_id"] for row in rows}),
            "image_cycles": stats(rows, "image_cycles"),
            "board_compute_ms": stats(rows, "board_compute_ms"),
            "prepare_ms": stats(rows, "prepare_ms"),
            "locate_ms": stats(rows, "prepare_locate_ms"),
            "board_request_ms": stats(rows, "board_request_ms"),
            "axi_upload_ms": stats(rows, "axi_upload_ms"),
            "arm_wait_ms": stats(rows, "arm_wait_ms"),
            "axi_read_ms": stats(rows, "axi_read_ms"),
            "whole_request_ms": stats(rows, "whole_request_ms"),
            "resident_firmware_values": sorted({row["resident_firmware"] for row in rows}),
            "firmware_loads_after_warmup": sum(row["firmware_written"] for row in rows),
        }
    first_rows = [row for row in all_rows if row["repeat"] == 0]
    by_image = {}
    for row in first_rows:
        by_image.setdefault(row["image_id"], []).append(row)
    comparisons = []
    for image_id, rows in by_image.items():
        if len(rows) != len(selected):
            continue
        comparisons.append({
            "image_id": image_id,
            "same_pixels": len({row["pixel_sha256"] for row in rows}) == 1,
            "same_box": len({(row["chosen_left"], row["chosen_top"], row["chosen_width"], row["chosen_height"]) for row in rows}) == 1,
            "same_scores": len({tuple(row[f"score_{name}"] for name in CLASSES) for row in rows}) == 1,
            "same_road_status": len({row["road_status"] for row in rows}) == 1,
            "cycles": {row["config"]: row["image_cycles"] for row in rows},
        })
    summary["comparisons"] = comparisons
    summary["comparison_all_passed"] = bool(comparisons) and all(
        row["same_pixels"] and row["same_box"] and row["same_scores"] and row["same_road_status"] for row in comparisons)
    expected_resident = {"old_night_independent": 0, "new_night_independent": 0, "new_night_resident": 1}
    summary["firmware_selection_all_passed"] = all(
        config["resident_firmware_values"] == [expected_resident[config_id]]
        and config["firmware_loads_after_warmup"] == 0
        for config_id, config in summary["configs"].items())
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not summary["all_passed"] or not summary["comparison_all_passed"] or not summary["firmware_selection_all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
