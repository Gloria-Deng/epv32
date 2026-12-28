#!/usr/bin/env python3
"""Measure the new resident overlay on the frozen 23,645-image input."""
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
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "demo/pynq_z2")]
from eval_cifar_board import request_images
from eval_cifar_flip import CLASSES, image_batches
from release_config import load_release_config
from server import Board

ARCHIVE = ROOT / "03_实验与结果/results/bench/conv2_4x4_bias_reuse_20261206/board_23645.csv"
OVERLAYS = {
    "old_independent": ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz",
    "new_independent": ROOT / "03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz",
    "new_resident": ROOT / "03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz",
}
RANGES = (("CIFAR-10", 0, 10000), ("CIFAR-10.1", 10000, 12000), ("CIFAR-10.2", 12000, 14000),
          ("STL-10", 14000, 21200), ("COCO", 21200, 21469), ("Open Images test", 21469, 21981),
          ("Open Images validation", 21981, 22365), ("CINIC-10 ImageNet", 22365, 23645))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scores(row: dict) -> list[int]:
    return [int(row[f"final_{name}"]) for name in CLASSES]


def stats(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {"samples": len(array), "mean": float(array.mean()), "median": float(np.median(array)),
            "p95": float(np.percentile(array, 95)), "min": float(array.min()), "max": float(array.max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="frozen all_sources.npz with images and labels")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--paired-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.paired_samples < 1:
        parser.error("batch-size and paired-samples must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    password = os.environ.get("EPV32_DEMO_PASSWORD")
    if not password:
        raise RuntimeError("EPV32_DEMO_PASSWORD is not set; use run_eight_sources.ps1")
    with np.load(args.data, allow_pickle=False) as dataset:
        images, labels = dataset["images"], dataset["labels"]
    if images.shape != (23645, 32, 32, 3) or labels.shape != (23645,) or images.dtype != np.uint8:
        raise ValueError(f"Unexpected eight-source arrays: {images.shape}, {labels.shape}, {images.dtype}")
    baseline = read_csv(ARCHIVE)
    if len(baseline) != len(images):
        raise ValueError("Archived baseline row count differs from input")
    if any(int(row["index"]) != index or int(row["label"]) != int(labels[index]) for index, row in enumerate(baseline)):
        raise ValueError("Archived baseline order or labels differ from input")
    raw_path = args.out / "raw_receipts.jsonl"
    raw_path.unlink(missing_ok=True)

    def connect(config_id: str):
        release = load_release_config(OVERLAYS[config_id], default_input_size=12,
                                      default_reference_model=ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected",
                                      default_prefer_resident=config_id == "new_resident")
        board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                      os.environ.get("EPV32_DEMO_USER") or "xilinx", password,
                      live_image_clock=30.303, live_image_folder=f"epv32-day15-eight-{config_id}",
                      overlay_dir=release["overlay_dir"], shared=True,
                      prefer_resident=release["prefer_resident"])
        started = perf_counter()
        ready = board.run()
        if ready.get("error"):
            raise RuntimeError(ready["error"])
        if ready["image_sizes"].get("image10") != 12:
            raise RuntimeError("Selected overlay does not provide 12-by-12 image10")
        selected = board.select_model("image10")
        if selected.get("error"):
            raise RuntimeError(selected["error"])
        if selected["image_size"] != 12:
            raise RuntimeError("Selected image10 firmware is not 12-by-12")
        connection = {"config": config_id, "connect_ms": (perf_counter() - started) * 1000,
                      "bit_sha256": sha256(release["overlay_dir"] / "epv32_pynq.bit"),
                      "ready": ready, "selected": selected}
        with raw_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "connected", **connection}, ensure_ascii=False) + "\n")
        print(f"connected {config_id}: {connection['connect_ms']:.1f} ms", flush=True)
        return board, connection

    def run_pixels(board, config_id: str, pixels: np.ndarray, indices, phase: str):
        rows = []
        started = perf_counter()
        replies = list(request_images(board, [image.tobytes() for image in pixels], args.batch_size, False))
        batch_ms = (perf_counter() - started) * 1000
        for offset, (reply, _) in enumerate(replies):
            index = int(indices[offset])
            if reply.get("error"):
                raise RuntimeError(f"{config_id} image {index}: {reply['error']}")
            expected = baseline[index]
            if reply["final_scores"] != scores(expected) or reply["inference_count"] != 1:
                raise RuntimeError(f"{config_id} image {index}: scores or pass count differ from archive")
            worker_ms = reply["axi_upload_ms"] + reply["arm_wait_ms"] + reply["axi_read_ms"]
            rows.append({"config": config_id, "phase": phase, "index": index, "label": int(labels[index]),
                         "prediction": reply["prediction"], "image_cycles": reply["image_cycles"],
                         "conv1_cycles": reply["autotile_layers"][0], "conv2_cycles": reply["autotile_layers"][1],
                         "pool_fc_cycles": reply["autotile_layers"][2], "clock_mhz": reply["clock_mhz"],
                         "board_worker_ms": worker_ms, "batch_elapsed_ms": batch_ms,
                         "batch_size": len(pixels),
                         "resident_firmware": int(bool(reply.get("switch", {}).get(
                             "resident_firmware", board.ready.get("resident_firmware")))),
                         **{f"score_{name}": value for name, value in zip(CLASSES, reply["final_scores"])}})
        with raw_path.open("a", encoding="utf-8") as stream:
            for offset, (reply, _) in enumerate(replies):
                stream.write(json.dumps({"event": "inference", "config": config_id, "phase": phase,
                                         "index": index, "receipt": reply}, ensure_ascii=False) + "\n")
        return rows

    paired_rows, connections = [], []
    paired_indices = np.linspace(0, len(images) - 1, min(args.paired_samples, len(images)), dtype=int)
    for start in range(0, len(paired_indices), args.batch_size):
        indices = paired_indices[start:start + args.batch_size]
        pixels = np.stack([images[index] for index in indices]).transpose(0, 3, 1, 2)
        from cifar_pixels import area_pixels, quantized_pixels
        pixels = quantized_pixels(area_pixels(pixels, 12)).transpose(0, 2, 3, 1)
        for config_id in ("old_independent", "new_independent"):
            board, connection = connect(config_id)
            connections.append(connection)
            try:
                paired_rows.extend(run_pixels(board, config_id, pixels, indices, "paired"))
            finally:
                board.close()
        print(f"paired block {start // args.batch_size + 1}: {len(indices)} images", flush=True)
    write_csv(args.out / "paired.csv", paired_rows)

    board, connection = connect("new_resident")
    connections.append(connection)
    full_rows = []
    try:
        offset = 0
        for pixels, batch_labels in image_batches(args.data, args.limit, 12):
            if np.asarray(batch_labels).tolist() != labels[offset:offset + len(pixels)].tolist():
                raise RuntimeError("Dataset batch labels changed")
            full_rows.extend(run_pixels(board, "new_resident", pixels, range(offset, offset + len(pixels)), "full"))
            offset += len(pixels)
            print(f"full new resident: {offset}/{args.limit or len(images)}", flush=True)
    finally:
        board.close()
    write_csv(args.out / "full_new_resident.csv", full_rows)
    if len(full_rows) != (args.limit or len(images)):
        raise RuntimeError("Incomplete full run")

    by_source = []
    for name, begin, end in RANGES:
        rows = full_rows[begin:end]
        if not rows:
            continue
        by_source.append({"source": name, "images": len(rows),
                          "correct": sum(row["prediction"] == row["label"] for row in rows),
                          **{key: stats([row[key] for row in rows]) for key in ("image_cycles", "conv2_cycles", "board_worker_ms")}})
    paired_by_index = {}
    for row in paired_rows:
        paired_by_index.setdefault(row["index"], {})[row["config"]] = row
    paired_deltas = [group["old_independent"]["image_cycles"] - group["new_independent"]["image_cycles"]
                     for group in paired_by_index.values()]
    old_cycles = [int(row["image_cycles"]) for row in baseline[:len(full_rows)]]
    summary = {
        "all_passed": True, "data": str(args.data.resolve()), "data_sha256": sha256(args.data),
        "images": len(images), "full_rows": len(full_rows), "batch_size": args.batch_size,
        "policy": "single pass, adaptive=False, 12-by-12, same frozen arrays and archived score order",
        "full_new_resident": {
            "correct": sum(row["prediction"] == row["label"] for row in full_rows),
            "score_mismatches": 0,
            **{key: stats([row[key] for row in full_rows]) for key in
               ("image_cycles", "conv1_cycles", "conv2_cycles", "pool_fc_cycles", "board_worker_ms")},
            "resident_firmware_values": sorted({row["resident_firmware"] for row in full_rows}),
        },
        "archived_old": {"rows": len(baseline), "correct": sum(int(row["label"]) == int(row["final_prediction"]) for row in baseline),
                         "image_cycles": stats(old_cycles), "conv2_cycles": stats([int(row["conv2_cycles"]) for row in baseline])},
        "paired_old_new_independent": {"images": len(paired_by_index), "cycle_delta": stats(paired_deltas),
                                       "score_mismatches": 0},
        "by_source": by_source, "connections": connections,
        "timing_note": "board_worker_ms is the board process upload plus wait plus read; batch_elapsed_ms is host time for a whole batch and is not a single-request latency",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
