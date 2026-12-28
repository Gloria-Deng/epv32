#!/usr/bin/env python3
"""Measure paired sequential and batch road requests on one PYNQ-Z2 connection."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from time import perf_counter
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "demo/pynq_z2")]
from eval_cifar_flip import image_reference
from kws_data import features_from_wav
from road_decision import decide_road
from road_preparation import RoadPreparation
from server import Board

OVERLAY = ROOT / "03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz"
REFERENCE = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"
WAV = ROOT / "03_实验与结果/results/bench/kws/samples/demo_replay.wav"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SIGNATURE_FIELDS = ("pixels_sha256", "selected_box_pixels", "selected_box",
                    "scores", "prediction", "road_status")
CACHE_COUNTERS = ("hits", "misses", "locator_hits", "locator_misses",
                  "ordinary_hits", "ordinary_misses")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover_images(data_root):
    """Return a stable order from an external image directory or its frames.csv."""
    data_root = data_root.resolve()
    if not data_root.is_dir():
        raise ValueError(f"--data-root is not a directory: {data_root}")
    images = sorted((path for path in data_root.rglob("*")
                     if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
                    key=lambda path: path.relative_to(data_root).as_posix().casefold())
    if not images:
        raise ValueError(f"No original images found under --data-root: {data_root}")
    manifest = data_root / "frames.csv"
    if not manifest.is_file():
        return images
    by_name = {}
    for path in images:
        by_name.setdefault(path.name, []).append(path)
    ordered = []
    for row in read_csv(manifest):
        relative = Path(row["local_image"])
        direct = data_root / relative
        if direct.is_file():
            ordered.append(direct)
            continue
        matches = by_name.get(relative.name, [])
        if len(matches) != 1:
            raise ValueError(f"Cannot resolve {row['local_image']} under {data_root}")
        ordered.append(matches[0])
    return ordered


def old_preparation(archive):
    with ZipFile(archive) as packed:
        source = packed.read("02_验证与工具/tools/road_preparation.py")
    module = types.ModuleType("day15_road_preparation")
    module.__file__ = str(ROOT / "02_验证与工具/tools/road_preparation.py")
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module.RoadPreparation


def stats(values):
    values = [float(value) for value in values]
    if not values:
        return {"samples": 0}
    return {"samples": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "min": min(values), "max": max(values)}


def reset_candidates(preparation):
    preparation._candidate_cache_key = None
    preparation._candidate_cache_value = None


def cache_counter(preparation, key):
    return int(getattr(getattr(preparation, "image_cache", None), key, 0))


def request(board, preparation, path, image, size, reference, submit, max_objects,
            workload, variant, round_id, repeat_index=0):
    """Time one normal request and retain every crop's output signature."""
    forwards_before = preparation.forward_calls
    hits_before = getattr(preparation, "candidate_cache_hits", 0)
    misses_before = getattr(preparation, "candidate_cache_misses", 0)
    cache_before = {key: cache_counter(preparation, key) for key in CACHE_COUNTERS}
    started = perf_counter()
    with path.open("rb") as stream:
        if max_objects == 1:
            pixels, _ = preparation.prepare(stream, size)
            items = [{"pixels": pixels, "selection": preparation.last_selection}]
        else:
            items = preparation.prepare_objects(stream, size)
    prepare_done = perf_counter()
    board_started = perf_counter()
    if submit == "batch":
        replies = board.run_images([item["pixels"].tobytes() for item in items],
                                   adaptive=False, model="image10")
    else:
        replies = []
        for item in items:
            reply_started = perf_counter()
            result = board.run(image=item["pixels"].tobytes(), adaptive=False, model="image10")
            replies.append((result, (perf_counter() - reply_started) * 1000))
    board_done = perf_counter()
    results = [response for response, _ in replies]
    signatures, passes = [], []
    for object_index, (item, result) in enumerate(zip(items, results, strict=True)):
        if result.get("error"):
            raise RuntimeError(result["error"])
        expected = reference(item["pixels"][None])[0].astype(np.int16)
        if result["final_scores"] != expected.tolist():
            raise RuntimeError(f"Board/reference mismatch for {image} object {object_index}")
        if result["prediction"] != int(expected.argmax()):
            raise RuntimeError(f"Board prediction mismatch for {image} object {object_index}")
        passes.append(int(result.get("inference_count", 0)))
        if passes[-1] != 1:
            raise RuntimeError(f"Expected one classification pass for {image} object {object_index}")
        road = decide_road(item["selection"], result["prediction"])
        signatures.append({
            "object_index": object_index,
            "pixels_sha256": hashlib.sha256(item["pixels"].tobytes()).hexdigest(),
            "scores": result["final_scores"], "prediction": result["prediction"],
            "road_status": road["status"], "selected_box_pixels": road["selected_box_pixels"],
            "selected_box": road["selected_box"],
        })
    row = {
        "workload": workload, "variant": variant, "round": round_id,
        "repeat_index": repeat_index, "image": image, "source_image": str(path),
        "max_objects": max_objects, "actual_crop_count": len(items), "submit": submit,
        "classification_calls": len(items), "classification_passes": sum(passes),
        "locator_forwards": preparation.forward_calls - forwards_before,
        "candidate_cache_hits": getattr(preparation, "candidate_cache_hits", 0) - hits_before,
        "candidate_cache_misses": getattr(preparation, "candidate_cache_misses", 0) - misses_before,
        "prepare_ms": (prepare_done - started) * 1000,
        "board_submit_ms": (board_done - board_started) * 1000,
        "whole_request_ms": (board_done - started) * 1000,
        "firmware_loads": sum(bool(result.get("switch", {}).get("firmware_written")) for result in results),
        "board_reply_times_ms": json.dumps([reply_ms for _, reply_ms in replies]),
        "signature": json.dumps(signatures, sort_keys=True),
    }
    for key, before in cache_before.items():
        row[f"image_cache_{key}"] = cache_counter(preparation, key) - before
    row.update({f"prepare_{key}": value for key, value in preparation.last_timings.items()})
    return row


def compare_outputs(rows):
    grouped = {}
    for row in rows:
        key = (row["workload"], row["image"], row["round"], row["repeat_index"])
        grouped.setdefault(key, []).append(row)
    comparisons = []
    for key, group in sorted(grouped.items()):
        signatures = [json.loads(row["signature"]) for row in group]
        mismatches = []
        for object_index in range(max(map(len, signatures))):
            for field in SIGNATURE_FIELDS:
                values = [items[object_index].get(field) if object_index < len(items) else None
                          for items in signatures]
                if any(value != values[0] for value in values[1:]):
                    mismatches.append({"object_index": object_index, "field": field,
                                       "values": values})
        order_equal = all([item["object_index"] for item in items] == list(range(len(items)))
                          for items in signatures)
        score_mismatches = [item for item in mismatches if item["field"] in {"scores", "prediction"}]
        comparisons.append({
            "workload": key[0], "image": key[1], "round": key[2], "repeat_index": key[3],
            "variants": [row["variant"] for row in group],
            "object_counts": [len(items) for items in signatures],
            "order_equal": order_equal, "mismatches": mismatches,
            "score_mismatches": score_mismatches, "all_scores_equal": not score_mismatches,
            "all_outputs_equal": order_equal and not mismatches,
        })
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="external directory containing the original images")
    parser.add_argument("--out", type=Path, required=True, help="directory for this run's CSV and JSON")
    parser.add_argument("--archive", type=Path,
                        help="optional day-15 archive for a separate old-to-new comparison")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--multi-rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--clock", type=float, default=30.303)
    args = parser.parse_args()
    if args.rounds < 1 or args.multi_rounds < 1:
        parser.error("--rounds and --multi-rounds must be positive")
    data_root = args.data_root.resolve()
    ordered = discover_images(data_root)
    labels = {path: path.relative_to(data_root).as_posix() for path in ordered}
    args.out.mkdir(parents=True, exist_ok=True)
    preparations = {
        "new_sequential": RoadPreparation("aerial", locator_model=LOCATOR, max_objects=3,
                                          threads=args.threads),
        "new_batch": RoadPreparation("aerial", locator_model=LOCATOR, max_objects=3,
                                     threads=args.threads),
    }
    old_class = old_preparation(args.archive) if args.archive else None
    size, reference = image_reference(REFERENCE, True)
    password = os.environ.get("EPV32_DEMO_PASSWORD")
    if not password:
        raise RuntimeError("EPV32_DEMO_PASSWORD is not set; use the board PowerShell entry")
    board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                  os.environ.get("EPV32_DEMO_USER") or "xilinx", password,
                  live_image_clock=args.clock, live_image_folder="epv32-day15-request-optimization",
                  overlay_dir=OVERLAY, shared=True, prefer_resident=True)
    rows, first_requests, errors = [], [], []
    connect_ms = None
    try:
        started = perf_counter()
        ready = board.run()
        connect_ms = (perf_counter() - started) * 1000
        if ready.get("error"):
            raise RuntimeError(ready["error"])
        if abs(float(ready["clock_mhz"]) - args.clock) > .01:
            raise RuntimeError(f"Clock differs: requested {args.clock}, got {ready['clock_mhz']}")
        if ready["image_sizes"].get("image10") != size:
            raise RuntimeError("Overlay image10 input size differs from the reference model")
        print(f"Connected in {connect_ms:.3f} ms; clock={ready['clock_mhz']:.5f} MHz", flush=True)
        for name, preparation in preparations.items():
            submit = name.split("_", 1)[1]
            first_requests.append(request(board, preparation, ordered[0], labels[ordered[0]],
                                          size, reference, submit, 3, "warmup", name, 0))
            reset_candidates(preparation)
            print(f"Warmed {name} with its own RoadPreparation object", flush=True)
        for round_id in range(args.rounds):
            shift = round_id % 2
            order = ("new_sequential", "new_batch")[shift:] + ("new_sequential", "new_batch")[:shift]
            for path in ordered:
                for variant in order:
                    rows.append(request(board, preparations[variant], path, labels[path], size, reference,
                                        variant.split("_", 1)[1], 1, "different_images", variant, round_id))
            for path in ordered:
                for repeat_index in range(2):
                    for variant in order:
                        rows.append(request(board, preparations[variant], path, labels[path], size, reference,
                                            variant.split("_", 1)[1], 1, "repeated_image", variant,
                                            round_id, repeat_index))
            write_csv(args.out / "per_request.csv", rows)
            print(f"Round {round_id + 1}/{args.rounds}: single-crop workloads complete", flush=True)
        for round_id in range(args.multi_rounds):
            shift = round_id % 2
            order = ("new_sequential", "new_batch")[shift:] + ("new_sequential", "new_batch")[:shift]
            for path in ordered:
                for variant in order:
                    rows.append(request(board, preparations[variant], path, labels[path], size, reference,
                                        variant.split("_", 1)[1], 3, "multi_object", variant, round_id))
            write_csv(args.out / "per_request.csv", rows)
            print(f"Round {round_id + 1}/{args.multi_rounds}: multi-object workloads complete", flush=True)
        keyword = board.run_keyword(features_from_wav(WAV).tobytes(), model="kws")
        if keyword.get("error"):
            raise RuntimeError(keyword["error"])
        path = ordered[min(5, len(ordered) - 1)]
        for variant in ("new_sequential", "new_batch"):
            rows.append(request(board, preparations[variant], path, labels[path], size, reference,
                                variant.split("_", 1)[1], 3, "after_keyword", variant, 0))
        if old_class is not None:
            preparations["old_sequential"] = old_class("aerial", locator_model=LOCATOR,
                                                        max_objects=3, threads=args.threads)
            first_requests.append(request(board, preparations["old_sequential"], ordered[0],
                                          labels[ordered[0]], size, reference, "sequential", 3,
                                          "warmup", "old_sequential", 0))
            reset_candidates(preparations["old_sequential"])
            for round_id in range(args.multi_rounds):
                order = (("old_sequential", "new_sequential") if round_id % 2 == 0
                         else ("new_sequential", "old_sequential"))
                for path in ordered:
                    for variant in order:
                        rows.append(request(board, preparations[variant], path, labels[path], size, reference,
                                            "sequential", 3, "historical_multi_object", variant, round_id))
            print("Historical old/new sequential comparison complete", flush=True)
        comparisons = compare_outputs(rows)
        summary = {
            "measured_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_root": str(args.data_root.resolve()),
            "image_order": [path.relative_to(args.data_root.resolve()).as_posix() for path in ordered],
            "out": str(args.out.resolve()),
            "board_host": board.host, "overlay": str(OVERLAY),
            "bit_sha256": sha256_file(OVERLAY / "epv32_pynq.bit"),
            "image10_sha256": sha256_file(OVERLAY / "image10.bin"),
            "resident_sha256": sha256_file(OVERLAY / "resident.bin"),
            "reference_model": str(REFERENCE), "locator": str(LOCATOR),
            "locator_sha256": sha256_file(LOCATOR),
            "requested_clock_mhz": args.clock, "measured_clock_mhz": ready["clock_mhz"],
            "threads": args.threads, "connections": 1, "connect_ms": connect_ms,
            "power_scheme": subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip(),
            "timing_scope": "whole_request_ms starts before opening the photo and ends after the last board reply; "
                            "host reference verification is outside the timed interval",
            "warmup": "one three-crop request per preparation object before measured rows; candidate cache reset afterwards",
            "rounds": args.rounds, "multi_rounds": args.multi_rounds,
            "preparation_objects": [{"variant": name, "object_id": id(preparation),
                                     "max_objects": preparation.max_objects, "threads": args.threads}
                                    for name, preparation in preparations.items()],
            "independent_preparation_objects": len({id(item) for item in preparations.values()}) == len(preparations),
            "first_requests": first_requests, "errors": errors, "comparisons": comparisons,
            "all_scores_equal": all(not any(mismatch["field"] in {"scores", "prediction"}
                                            for mismatch in item["mismatches"])
                                    for item in comparisons),
            "all_outputs_equal": all(item["all_outputs_equal"] for item in comparisons),
            "historical_archive": str(args.archive.resolve()) if args.archive else None,
            "configs": {},
        }
        for workload, variant in sorted({(row["workload"], row["variant"]) for row in rows}):
            selected = [row for row in rows if row["workload"] == workload and row["variant"] == variant]
            summary["configs"][f"{workload}/{variant}"] = {
                "requests": len(selected), "images": len({row["image"] for row in selected}),
                "actual_crop_counts": {str(count): sum(row["actual_crop_count"] == count for row in selected)
                                       for count in (1, 2, 3)},
                "classification_calls": sum(row["classification_calls"] for row in selected),
                "classification_passes": sum(row["classification_passes"] for row in selected),
                "locator_forwards": sum(row["locator_forwards"] for row in selected),
                "candidate_cache_hits": sum(row["candidate_cache_hits"] for row in selected),
                "firmware_loads": sum(row["firmware_loads"] for row in selected),
                **{key: stats(row[key] for row in selected) for key in
                   ("prepare_ms", "board_submit_ms", "whole_request_ms", "prepare_locate_ms")},
            }
        summary["all_passed"] = summary["all_outputs_equal"] and not errors
        write_csv(args.out / "per_request.csv", rows)
        (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if not summary["all_passed"]:
            raise SystemExit(1)
    except Exception as exc:
        errors.append({"type": type(exc).__name__, "error": str(exc)})
        raise
    finally:
        board.close()
        (args.out / "errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
